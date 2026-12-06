"""Python 绘图沙箱渲染工具 (Step 1).

负责把模型生成的 Python 绘图代码在独立子进程中执行，返回：
- 成功：渲染出的 PNG 图片路径
- 失败：精简后的报错信息（用于喂回给模型做下一轮迭代修复）
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@dataclass
class RenderResult:
    """单次代码执行与渲染的结构化结果."""

    success: bool
    image_path: str | None = None
    stdout: str = ""
    stderr: str = ""
    error_message: str | None = None

    def to_observation_text(self) -> str:
        """转成喂给模型下一轮 <tool_response> 的文本反馈."""
        if self.success:
            return (
                "Render succeeded. Inspect the rendered figure carefully for "
                "publication quality (typography, layout, overlaps, color palette, "
                "labels, legend, margins) and refine the code if needed."
            )
        detail = self.error_message or self.stderr or "Unknown execution error."
        return f"Render failed.\nError:\n{detail}\nPlease fix the code and try again."


def _truncate(text: str, max_chars: int = 1200) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]..."


def _is_valid_png(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < len(PNG_MAGIC):
        return False
    with path.open("rb") as f:
        return f.read(len(PNG_MAGIC)) == PNG_MAGIC


def _build_runner_script(user_code_path: str, target_png_path: str) -> str:
    """构造包装脚本：强制无头渲染、拦截 plt.show()、并在需要时自动 savefig."""
    return textwrap.dedent(
        f"""\
        import os
        import runpy

        os.environ["MPLBACKEND"] = "Agg"

        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            # 在无微软 Times New Roman 的 Linux 服务器上，优先回退到等宽衬线体 Liberation Serif / STIXGeneral
            plt.rcParams["font.serif"] = [
                "Times New Roman",
                "Liberation Serif",
                "STIXGeneral",
                "DejaVu Serif",
            ]
            plt.rcParams["mathtext.fontset"] = "stix"
            plt.show = lambda *args, **kwargs: None
        except Exception:
            plt = None

        runpy.run_path({user_code_path!r}, run_name="__main__")

        target_path = {target_png_path!r}
        if plt is not None and not os.path.exists(target_path):
            fignums = plt.get_fignums()
            if fignums:
                plt.figure(fignums[-1])
                plt.savefig(target_path, dpi=200, bbox_inches="tight")
        """
    )


def render_python_code(
    code: str,
    output_path: str | Path,
    timeout: int = 15,
    python_executable: str | None = None,
) -> RenderResult:
    """在隔离的临时目录与子进程中执行 Python 绘图代码.

    Args:
        code: 模型生成的 Python 源码
        output_path: 期望保存的最终 PNG 路径
        timeout: 子进程超时时间（秒），防止死循环阻塞 rollout
        python_executable: 指定执行代码用的 Python 解释器路径，默认当前 sys.executable
    """
    final_output = Path(output_path).resolve()
    final_output.parent.mkdir(parents=True, exist_ok=True)
    py_bin = python_executable or sys.executable

    with tempfile.TemporaryDirectory(prefix="verl_plot_sandbox_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        user_script = tmp_path / "user_plot.py"
        runner_script = tmp_path / "runner.py"
        sandbox_png = tmp_path / "output.png"

        user_script.write_text(code, encoding="utf-8")
        runner_script.write_text(
            _build_runner_script(str(user_script), str(sandbox_png)),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"

        try:
            proc = subprocess.run(
                [py_bin, str(runner_script)],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return RenderResult(
                success=False,
                error_message=f"Execution timed out after {timeout} seconds.",
            )

        stdout = _truncate(proc.stdout)
        stderr = _truncate(proc.stderr)

        if proc.returncode != 0:
            return RenderResult(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error_message=stderr or f"Process exited with code {proc.returncode}.",
            )

        # 优先取 output.png；如果模型自己起了别的文件名，则取临时目录里最新生成的 .png
        candidate_png = sandbox_png
        if not candidate_png.exists():
            png_files = sorted(
                tmp_path.glob("*.png"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if png_files:
                candidate_png = png_files[0]

        if not _is_valid_png(candidate_png):
            return RenderResult(
                success=False,
                stdout=stdout,
                stderr=stderr,
                error_message=(
                    "Code ran without errors, but no valid PNG image was produced. "
                    "Make sure to create a figure or call plt.savefig('output.png')."
                ),
            )

        shutil.copy2(candidate_png, final_output)
        return RenderResult(
            success=True,
            image_path=str(final_output),
            stdout=stdout,
            stderr=stderr,
        )


if __name__ == "__main__":
    # 本地自测：1) 捕获语法/运行报错; 2) 捕获超时; 3) 正常产出 PNG (仅用标准库写最小合法 PNG 验证沙箱通道)
    out_dir = Path("/tmp/verl_renderer_selftest")

    # Test 1: 运行报错
    res_err = render_python_code("x = 1 / 0", out_dir / "err.png")
    assert not res_err.success and "ZeroDivisionError" in (res_err.error_message or "")

    # Test 2: 超时保护
    res_timeout = render_python_code("import time; time.sleep(3)", out_dir / "timeout.png", timeout=1)
    assert not res_timeout.success and "timed out" in (res_timeout.error_message or "")

    # Test 3: 未生成图片
    res_empty = render_python_code("print('hello')", out_dir / "empty.png")
    assert not res_empty.success and "no valid PNG" in (res_empty.error_message or "")

    # Test 4: 正常生成 PNG（不依赖 matplotlib 也能验证沙箱出图通道）
    minimal_png_code = (
        "import zlib, struct\n"
        "def chunk(t, d):\n"
        "    return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)\n"
        "png = (b'\\x89PNG\\r\\n\\x1a\\n'\n"
        "       + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))\n"
        "       + chunk(b'IDAT', zlib.compress(b'\\x00\\xff\\x00\\x00'))\n"
        "       + chunk(b'IEND', b''))\n"
        "open('my_chart.png', 'wb').write(png)\n"
    )
    res_ok = render_python_code(minimal_png_code, out_dir / "ok.png")
    assert res_ok.success and Path(res_ok.image_path).is_file()

    print("python_renderer.py self-test passed (4/4).")
