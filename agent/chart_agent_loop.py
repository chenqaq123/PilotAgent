"""自定义 verl AgentLoopBase：复用 verl 官方 ToolRegistry 与 ToolParser（严格模式，无回退）.

本模块严格对接 verl 官方接口：
- 通过 `verl.tools.utils.tool_registry.initialize_tools_from_config` 读取 `configs/tool_config.yaml`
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
    AgentLoopOutput,
    register,
)
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.utils.tool_registry import initialize_tools_from_config


@register("sci_chart_agent")
class ChartAgentLoop(AgentLoopBase):
    """论文数据图迭代优化的自定义多轮 AgentLoop."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

        rollout_cfg = self.config.actor_rollout_ref.rollout
        mt_cfg = rollout_cfg.multi_turn

        self.max_assistant_turns: int = int(mt_cfg.max_assistant_turns)
        self.max_response_length: int = int(rollout_cfg.response_length)

        # 1. 严格从 run_grpo.sh 指定的 tool_config_path 加载工具，缺失直接报错
        tool_config_path = mt_cfg.tool_config_path
        if not tool_config_path or not Path(tool_config_path).is_file():
            raise FileNotFoundError(
                f"Invalid actor_rollout_ref.rollout.multi_turn.tool_config_path: {tool_config_path!r}"
            )

        tool_list = initialize_tools_from_config(tool_config_path)
        if not tool_list:
            raise ValueError(f"No tools were loaded from {tool_config_path!r}.")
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

    def _encode_tool_observation(self, obs_text: str, has_image: bool) -> list[int]:
        """把工具返回的文本（及可选图像占位符）编码成一轮 <tool_response> token_ids."""
        if has_image:
            body = f"<tool_response>\n{obs_text}\n<|vision_start|><|image_pad|><|vision_end|>\n</tool_response>"
        else:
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
        images: list[Any] = list(kwargs.get("images", []) or [])

        request_id = uuid4().hex
        # 记录本条轨迹已创建实例的工具，结束时统一 release
        active_instances: dict[str, str] = {}
        assistant_turns = 0
        tool_calls_count = 0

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
                turn_ids: list[int] = list(gen_out.token_ids)

                # 模型自己生成的 token -> response_mask 标 1（参与梯度更新）
                response_ids.extend(turn_ids)
                response_mask.extend([1] * len(turn_ids))

                if len(response_ids) >= self.max_response_length:
                    break

                # 2. 用 verl 官方 ToolParser 解析本轮的工具调用
                _, tool_calls = await self.tool_parser.extract_tool_calls(turn_ids)
                if not tool_calls:
                    # 没有发起工具调用 -> 模型交卷，结束循环
                    break

                # 3. 动态分发到 tool_config.yaml 中注册的对应工具执行
                obs_texts: list[str] = []
                turn_has_image = False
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
                        images.extend(tool_resp.image)
                        turn_has_image = True

                # 4. 工具返回的 token -> response_mask 标 0（环境反馈，不参与梯度更新）
                obs_ids = self._encode_tool_observation("\n".join(obs_texts), has_image=turn_has_image)
                response_ids.extend(obs_ids)
                response_mask.extend([0] * len(obs_ids))

                if len(response_ids) >= self.max_response_length:
                    break
        finally:
            # 清理本条轨迹创建过的所有工具实例（如临时渲染目录）
            for tool_name, inst_id in active_instances.items():
                await self.tools[tool_name].release(inst_id)

        response_ids = response_ids[: self.max_response_length]
        response_mask = response_mask[: self.max_response_length]

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            multi_modal_data={"image": images} if images else {},
            num_turns=assistant_turns,
            metrics={"tool_calls": tool_calls_count, "num_images": len(images)},
        )
