"""verl 多轮 Agentic Tool 适配层 (Step 4).

把 Step 1 的 `render_python_code` 包装成 verl 标准的 `BaseTool` 子类，
用于在多轮 rollout 期间接收模型的 `<tool_call>`，执行 Python 绘图代码，
并将渲染出的 PNG 图片（或报错文本）作为 `<tool_response>` 返回给 Qwen2.5-VL。

在 `configs/tool_config.yaml` 中通过以下路径注册：
  class_name: "tools.verl_render_tool.RenderCodeTool"
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from typing import Any
from uuid import uuid4

from tools.python_renderer import render_python_code

# 兼容两种环境：
# - 在已安装 verl 的 GPU 训练机上：直接继承 verl 官方 BaseTool / ToolResponse
# - 在未安装 verl 的本地开发机上：使用轻量同名占位基类，方便本地单测
try:
    from verl.tools.base_tool import BaseTool  # type: ignore
    from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse  # type: ignore
except ImportError:

    @dataclass
    class ToolResponse:  # type: ignore[no-redef]
        text: str | None = None
        image: list[Any] | None = None
        video: list[Any] | None = None

    OpenAIFunctionToolSchema = Any  # type: ignore[misc, assignment]

    class BaseTool:  # type: ignore[no-redef]
        def __init__(self, config: dict, tool_schema: Any):
            self.config = config
            self.tool_schema = tool_schema


def _load_pil_image(image_path: str, max_side: int = 1024) -> Any:
    """返回缩放后的 PIL.Image（防止超高分辨率吃爆上下文 token）；无 PIL 时回退为路径字符串."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_side, max_side))
            return rgb
    except ImportError:
        return image_path


class RenderCodeTool(BaseTool):
    """供 verl multi-turn rollout 调用的 Python 绘图渲染工具."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.timeout: int = int(config.get("timeout", 15))
        self.python_executable: str | None = config.get("python_executable")
        # 按 rollout 轨迹 instance_id 隔离保存每条轨迹的临时目录和历史状态
        self._instances: dict[str, dict[str, Any]] = {}

    async def create(
        self,
        instance_id: str | None = None,
        ground_truth: str | None = None,
        **kwargs: Any,
    ) -> tuple[str, ToolResponse]:
        """为一条新的 rollout 轨迹初始化独立的沙箱工作目录."""
        if instance_id is None:
            instance_id = str(uuid4())
        work_dir = Path(tempfile.mkdtemp(prefix=f"verl_traj_{instance_id[:8]}_"))
        self._instances[instance_id] = {
            "work_dir": work_dir,
            "ground_truth": ground_truth,
            "turn_idx": 0,
            "last_image_path": None,
            "last_code": None,
        }
        return instance_id, ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[ToolResponse, float, dict[str, Any]]:
        """执行模型本轮传入的 Python 绘图代码，返回渲染图或报错文本."""
        if instance_id not in self._instances:
            await self.create(instance_id=instance_id)

        state = self._instances[instance_id]
        state["turn_idx"] += 1
        turn_idx = state["turn_idx"]

        code = str(parameters.get("code", "")).strip()
        if not code:
            return (
                ToolResponse(text="Render failed: `code` argument is empty."),
                0.0,
                {"render_success": False, "turn_idx": turn_idx},
            )

        out_png = state["work_dir"] / f"turn_{turn_idx}.png"

        # 在线程池中运行阻塞的子进程沙箱，避免卡住 verl 的异步 rollout 事件循环
        result = await asyncio.to_thread(
            render_python_code,
            code,
            out_png,
            self.timeout,
            self.python_executable,
        )

        if result.success and result.image_path:
            state["last_image_path"] = result.image_path
            state["last_code"] = code
            img_obj = _load_pil_image(result.image_path)
            return (
                ToolResponse(text=result.to_observation_text(), image=[img_obj]),
                0.0,  # 过程步先不给中间奖励，轨迹结束后由 custom_reward.py 统一给终局 VLM 评审分
                {"render_success": True, "turn_idx": turn_idx, "image_path": result.image_path},
            )

        return (
            ToolResponse(text=result.to_observation_text()),
            0.0,
            {"render_success": False, "turn_idx": turn_idx},
        )

    async def calc_reward(self, instance_id: str, **kwargs: Any) -> float:
        """轨迹结束时的工具侧奖励钩子（主评审由 rewards/custom_reward.py 统一完成）."""
        return 0.0

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        """轨迹结束后清理该轨迹占用的临时图片目录."""
        state = self._instances.pop(instance_id, None)
        if state is not None:
            work_dir: Path = state["work_dir"]
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    # 本地异步生命周期自测：create -> 报错轮 -> 成功出图轮 -> release 清理
    async def _selftest() -> None:
        tool = RenderCodeTool(config={"timeout": 10}, tool_schema={})
        inst_id, _ = await tool.create(ground_truth="{}")

        # 第 1 轮：模拟模型写错代码，收到报错反馈
        resp1, _, meta1 = await tool.execute(inst_id, {"code": "x = 1 / 0"})
        assert not meta1["render_success"]
        assert "ZeroDivisionError" in (resp1.text or "")

        # 第 2 轮：模拟模型修复代码并产出合法 PNG，收到包含图片对象的 ToolResponse
        minimal_png_code = (
            "import zlib, struct\n"
            "def chunk(t, d):\n"
            "    return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)\n"
            "png = (b'\\x89PNG\\r\\n\\x1a\\n'\n"
            "       + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))\n"
            "       + chunk(b'IDAT', zlib.compress(b'\\x00\\xff\\x00\\x00'))\n"
            "       + chunk(b'IEND', b''))\n"
            "open('output.png', 'wb').write(png)\n"
        )
        resp2, _, meta2 = await tool.execute(inst_id, {"code": minimal_png_code})
        assert meta2["render_success"]
        assert resp2.image and len(resp2.image) == 1

        work_dir = tool._instances[inst_id]["work_dir"]
        await tool.release(inst_id)
        assert not work_dir.exists()
        print("verl_render_tool.py async self-test passed (create -> fail -> render -> release).")

    asyncio.run(_selftest())
