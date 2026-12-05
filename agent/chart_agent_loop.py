"""自定义 verl AgentLoopBase：复用 verl 0.10.0 官方 ToolRegistry 与 ToolParser（严格模式，无回退）.

本模块严格对接 verl 0.10.0 官方接口：
- 通过 `verl.tools.tool_registry.initialize_tools_from_config` 读取 `configs/tool_config.yaml`
- 通过 `verl.experimental.agent_loop.tool_parser.ToolParser` 读取 `multi_turn.format`（如 hermes）
- 若配置缺失、工具未注册或依赖不存在，直接显式报错，不做静默回退。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.tool_registry import initialize_tools_from_config


@register("sci_chart_agent")
class ChartAgentLoop(AgentLoopBase):
    """论文数据图迭代优化的自定义多轮 AgentLoop."""

    def __init__(self, *args: Any, tools: Any = None, **kwargs: Any):
        super().__init__(*args, **kwargs)

        mt_cfg = self.rollout_config.multi_turn
        self.max_assistant_turns: int = int(mt_cfg.max_assistant_turns)
        self.max_response_length: int = int(self.rollout_config.response_length)

        # 1. 优先复用 verl 注入的 ToolListWrap；否则严格从 tool_config_path 加载，缺失直接报错
        if tools is not None and getattr(tools, "tools", None):
            tool_list = tools.tools
        else:
            tool_config_path = mt_cfg.tool_config_path
            if not tool_config_path or not Path(tool_config_path).is_file():
                raise FileNotFoundError(
                    f"Invalid actor_rollout_ref.rollout.multi_turn.tool_config_path: {tool_config_path!r}"
                )
            tool_list = initialize_tools_from_config(tool_config_path)

        if not tool_list:
            raise ValueError("No tools were loaded for ChartAgentLoop.")
        self.tools: dict[str, Any] = {tool.name: tool for tool in tool_list}

        # 2. 严格按 multi_turn.format（如 hermes）加载 verl 工具调用解析器
        tool_format = mt_cfg.format
        if not tool_format:
            raise ValueError("actor_rollout_ref.rollout.multi_turn.format must be specified.")
        self.tool_parser = ToolParser.get_tool_parser(tool_format, self.tokenizer)

    def _encode_messages(self, messages: list[dict[str, Any]], add_generation_prompt: bool) -> list[int]:
        """用 tokenizer/processor 的 chat_template 把消息编码成 token_ids."""
        if self.processor is not None and hasattr(self.processor, "apply_chat_template"):
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            return self.tokenizer.encode(text, add_special_tokens=False)

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )

    def _encode_tool_observation(self, obs_text: str, turn_images: list[Any]) -> list[int]:
        """把工具返回的文本（及可选渲染图）编码成一轮 <tool_response> token_ids."""
        if turn_images:
            img_tags = "\n".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in turn_images)
            body = f"<tool_response>\n{obs_text}\n{img_tags}\n</tool_response>"
            formatted = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
            model_inputs = self.processor(
                text=[formatted],
                images=turn_images,
                add_special_tokens=False,
            )
            return list(model_inputs["input_ids"][0])

        body = f"<tool_response>\n{obs_text}\n</tool_response>"
        formatted = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
        return self.tokenizer.encode(formatted, add_special_tokens=False)

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> AgentLoopOutput:
        """执行单条轨迹的多轮交互，显式维护 response_ids、response_mask 与多模态图像列表."""
        messages: list[dict[str, Any]] = list(kwargs["raw_prompt"])
        ground_truth: str = str(kwargs.get("ground_truth", ""))

        # 第 0 轮 Prompt（不进 response_ids，等价于 loss_mask = 0）
        prompt_ids: list[int] = self._encode_messages(messages, add_generation_prompt=True)

        response_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        images: list[Any] = list(kwargs.get("images", []) or [])

        request_id = uuid4().hex
        active_instances: dict[str, str] = {}
        assistant_turns = 0
        tool_calls_count = 0
        step_versions: list[int] = []

        try:
            while assistant_turns < self.max_assistant_turns:
                assistant_turns += 1

                # 1. 模型生成本轮回复（撞到 <|im_end|> 停止）
                gen_out = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids + response_ids,
                    sampling_params=sampling_params,
                    image_data=images if images else None,
                )
                step_ver = getattr(gen_out, "global_steps", None)
                if step_ver is None:
                    step_ver = kwargs.get("global_steps", 0)
                step_versions.append(int(step_ver or 0))
                turn_ids: list[int] = list(gen_out.token_ids)

                # 模型自己生成的 token -> response_mask 标 1（参与梯度更新）
                response_ids.extend(turn_ids)
                response_mask.extend([1] * len(turn_ids))
                if gen_out.log_probs:
                    response_logprobs.extend(gen_out.log_probs)
                else:
                    response_logprobs.extend([0.0] * len(turn_ids))

                if len(response_ids) >= self.max_response_length:
                    break

                # 2. 用 verl 官方 ToolParser 解析本轮的工具调用
                _, tool_calls = await self.tool_parser.extract_tool_calls(turn_ids)
                if not tool_calls:
                    # 没有发起工具调用 -> 模型交卷，结束循环
                    break

                # 3. 动态分发到 tool_config.yaml 中注册的对应工具执行
                obs_texts: list[str] = []
                turn_images: list[Any] = []
                for call in tool_calls:
                    tool_calls_count += 1
                    tool_name = call.name
                    if tool_name not in self.tools:
                        obs_texts.append(f"Error: unknown tool '{tool_name}'. Available tools: {list(self.tools)}")
                        continue

                    tool = self.tools[tool_name]
                    if tool_name not in active_instances:
                        inst_id, _ = await tool.create(ground_truth=ground_truth)
                        active_instances[tool_name] = inst_id

                    raw_args = call.arguments
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError as exc:
                            obs_texts.append(f"Error: invalid JSON arguments for '{tool_name}': {exc}")
                            continue
                    else:
                        parsed_args = raw_args or {}

                    tool_resp, _, _ = await tool.execute(
                        instance_id=active_instances[tool_name],
                        parameters=parsed_args,
                    )
                    if tool_resp.text:
                        obs_texts.append(tool_resp.text)
                    if tool_resp.image:
                        turn_images.extend(tool_resp.image)

                # 4. 工具返回的 token -> response_mask 标 0（环境反馈，不参与梯度更新）
                obs_ids = self._encode_tool_observation("\n".join(obs_texts), turn_images=turn_images)
                if len(response_ids) + len(obs_ids) > self.max_response_length:
                    # 剩余长度装不下完整的多模态工具返回，直接结束轨迹，避免截断 <|image_pad|> 导致 tokens != features
                    break

                if turn_images:
                    images.extend(turn_images)
                response_ids.extend(obs_ids)
                response_mask.extend([0] * len(obs_ids))
                response_logprobs.extend([0.0] * len(obs_ids))
        finally:
            for tool_name, inst_id in active_instances.items():
                await self.tools[tool_name].release(inst_id)

        response_ids = response_ids[: self.max_response_length]
        response_mask = response_mask[: self.max_response_length]
        response_logprobs = response_logprobs[: self.max_response_length]

        min_step = min(step_versions) if step_versions else 0
        max_step = max(step_versions) if step_versions else 0

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            multi_modal_data={"images": images} if images else None,
            num_turns=assistant_turns,
            metrics=AgentLoopMetrics(),
            extra_fields={
                "tool_calls": tool_calls_count,
                "num_images": len(images),
                "min_global_steps": min_step,
                "max_global_steps": max_step,
            },
        )
