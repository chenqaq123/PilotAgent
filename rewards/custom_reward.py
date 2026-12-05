"""论文风格数据可视化 Reward 函数：规则校验 + VLM-as-a-Judge (Step 3).

打分结构（总分范围 0.0 ~ 1.0）：
1. 格式分 (0.10)：包含 <think> 思考过程，且能提取出完整 Python 代码
2. 执行分 (0.20)：代码在沙箱中无报错运行，且产出合法 PNG 图片
3. 视觉评审分 (0.70)：正式调用 VLM-as-a-Judge（OpenAI 兼容接口）同时审阅“渲染图 + 原始数据 JSON”：
   - data_fidelity (0~10): 数据忠实度（数值、类别、单位、图例是否准确）
   - layout_clarity (0~10): 排版清晰度（无文字重叠、无裁切、字号可读）
   - aesthetics (0~10): 论文出版级美学（配色、留白、网格边框克制、视觉层次）
   * 防 Reward Hacking 门控：若 data_fidelity < 4，则视觉分封顶 <= 0.2。

接口配置见项目根目录的 .env 文件：
- VLM_JUDGE_BASE_URL
- VLM_JUDGE_API_KEY
- VLM_JUDGE_MODEL
- VLM_JUDGE_TIMEOUT
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request

# 确保无论从项目根目录还是 rewards/ 目录直接运行都能导入 tools
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.python_renderer import render_python_code


def _load_dotenv(env_path: Path) -> None:
    """零依赖读取项目根目录 .env（不覆盖已存在的系统环境变量）."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


JUDGE_SYSTEM_PROMPT = """You are a strict scientific visualization reviewer for top venues (Nature, ICML, NeurIPS).
You will receive:
1. The original task instruction and ground-truth JSON data.
2. A rendered PNG chart produced by a candidate Python script.

Evaluate the chart on three 0-10 integer scales:
- data_fidelity: Are all data values, categories, series names, axes, and units faithful to the JSON data? (0 = fabricated/wrong data, 10 = completely accurate)
- layout_clarity: Is the chart free of overlapping text, clipped labels, occluded legends, or tiny unreadable fonts? (0 = broken/unreadable, 10 = crystal clear)
- aesthetics: Does it achieve publication-quality visual design (harmonious colorblind-safe palette, clean spines/grid, balanced margins, visual hierarchy)? (0 = default ugly matplotlib, 10 = publication-ready)

Return ONLY a valid JSON object with keys: "data_fidelity", "layout_clarity", "aesthetics", "brief_reason"."""


def extract_final_code(solution_str: str) -> str | None:
    """从整条模型回复/轨迹中提取最终 Python 代码.

    优先级：
    1. 最后一个 ```python ... ``` 代码块（模型完成迭代后的最终输出）
    2. 最后一个 <tool_call>...</tool_call> 中 render_code 的 arguments.code（兜底）
    """
    code_blocks = re.findall(r"```python\s*(.*?)```", solution_str, flags=re.DOTALL | re.IGNORECASE)
    if code_blocks:
        code = code_blocks[-1].strip()
        if code:
            return code

    tool_calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", solution_str, flags=re.DOTALL)
    for raw_call in reversed(tool_calls):
        try:
            parsed = json.loads(raw_call)
            if parsed.get("name") == "render_code":
                code = str(parsed.get("arguments", {}).get("code", "")).strip()
                if code:
                    return code
        except json.JSONDecodeError:
            continue

    return None


def _has_think_block(solution_str: str) -> bool:
    return bool(re.search(r"<think>.*?</think>", solution_str, flags=re.DOTALL))


def _parse_judge_json(text: str) -> dict | None:
    """从裁判 VLM 的回复中稳健提取 JSON 对象."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    for key in ("data_fidelity", "layout_clarity", "aesthetics"):
        if key not in data:
            return None
    return data


def _clamp_0_10(value: object) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(10.0, v))


def call_vlm_judge(image_path: str, ground_truth: str) -> dict:
    """正式调用 OpenAI 兼容的 VLM-as-a-Judge 接口."""
    base_url = os.environ.get("VLM_JUDGE_BASE_URL", "").strip().rstrip("/")
    api_key = os.environ.get("VLM_JUDGE_API_KEY", "").strip()
    model = os.environ.get("VLM_JUDGE_MODEL", "").strip()
    timeout = int(os.environ.get("VLM_JUDGE_TIMEOUT", "30"))

    if not base_url or not model:
        raise RuntimeError(
            "VLM Judge 未配置：请在项目根目录的 .env 中填写 "
            "VLM_JUDGE_BASE_URL、VLM_JUDGE_API_KEY 和 VLM_JUDGE_MODEL。"
        )

    img_bytes = Path(image_path).read_bytes()
    img_b64 = base64.b64encode(img_bytes).decode("ascii")

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Task & Ground-Truth Data:\n{ground_truth}\n\nPlease evaluate the rendered figure below.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ],
            },
        ],
    }

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url=f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return {
            "data_fidelity": 0.0,
            "layout_clarity": 0.0,
            "aesthetics": 0.0,
            "brief_reason": f"VLM judge request failed: {exc}",
        }

    parsed = _parse_judge_json(content)
    if parsed is None:
        return {
            "data_fidelity": 0.0,
            "layout_clarity": 0.0,
            "aesthetics": 0.0,
            "brief_reason": f"Failed to parse VLM judge JSON: {content[:200]}",
        }
    return parsed


def aggregate_visual_score(judge_result: dict) -> tuple[float, float, float, float]:
    """把 0~10 的三维评审分合成为 0.0~1.0 的视觉综合分（带防 Reward Hacking 门控）."""
    fidelity = _clamp_0_10(judge_result.get("data_fidelity", 0.0)) / 10.0
    clarity = _clamp_0_10(judge_result.get("layout_clarity", 0.0)) / 10.0
    aesthetics = _clamp_0_10(judge_result.get("aesthetics", 0.0)) / 10.0

    # 权重：数据忠实度 40%，排版清晰度 30%，论文美学 30%
    raw_visual = 0.40 * fidelity + 0.30 * clarity + 0.30 * aesthetics

    # 门控：如果数据明显画错/造假 (data_fidelity < 4/10)，视觉总分最高不超过 0.2
    if fidelity < 0.4:
        raw_visual = min(raw_visual, 0.2)

    return raw_visual, fidelity, clarity, aesthetics


def _append_reward_log(record: dict) -> None:
    """将每次打分明细追加写入 outputs/reward_history.jsonl，方便追踪训练期间 Reward 变化."""
    log_path = Path(os.environ.get("REWARD_LOG_PATH", str(PROJECT_ROOT / "outputs" / "reward_history.jsonl")))
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ts": round(time.time(), 3), **record}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except OSError:
        pass


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, float]:
    """verl 标准自定义打分接口.

    Returns:
        包含 "score"（主奖励，0.0~1.0）及各子项指标的字典，verl 会自动记录这些指标。
    """
    extra_info = extra_info or {}

    # 1. 格式与代码提取 (0.10)
    code = extract_final_code(solution_str)
    has_think = _has_think_block(solution_str)
    if code is None:
        res = {
            "score": 0.0,
            "format_score": 0.0,
            "exec_score": 0.0,
            "fidelity_score": 0.0,
            "clarity_score": 0.0,
            "aesthetic_score": 0.0,
        }
        _append_reward_log({"data_source": data_source, **res, "brief_reason": "no_code"})
        return res
    format_score = 1.0 if has_think else 0.5

    # 2. 代码执行与渲染校验 (0.20)
    existing_img = extra_info.get("final_image_path")
    temp_dir_ctx = None
    image_path: str | None = None

    if existing_img and Path(existing_img).is_file():
        image_path = str(existing_img)
    else:
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="verl_reward_render_")
        render_out = Path(temp_dir_ctx.name) / "final.png"
        render_res = render_python_code(code, render_out, timeout=15)
        if render_res.success and render_res.image_path:
            image_path = render_res.image_path

    try:
        if image_path is None:
            res = {
                "score": round(0.10 * format_score, 4),
                "format_score": format_score,
                "exec_score": 0.0,
                "fidelity_score": 0.0,
                "clarity_score": 0.0,
                "aesthetic_score": 0.0,
            }
            _append_reward_log({"data_source": data_source, **res, "brief_reason": "render_failed"})
            return res

        exec_score = 1.0

        # 3. 正式调用 VLM-as-a-Judge 视觉评审 (0.70)
        judge_result = call_vlm_judge(image_path, ground_truth)
        visual_score, fidelity, clarity, aesthetics = aggregate_visual_score(judge_result)
        total_score = 0.10 * format_score + 0.20 * exec_score + 0.70 * visual_score

        res = {
            "score": round(total_score, 4),
            "format_score": round(format_score, 4),
            "exec_score": round(exec_score, 4),
            "fidelity_score": round(fidelity, 4),
            "clarity_score": round(clarity, 4),
            "aesthetic_score": round(aesthetics, 4),
        }
        _append_reward_log(
            {
                "data_source": data_source,
                **res,
                "brief_reason": str(judge_result.get("brief_reason", ""))[:200],
            }
        )
        return res
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


if __name__ == "__main__":
    # 本地规则与解析逻辑自测（不依赖网络）
    r1 = compute_score("sci_chart_aesthetic", "<think>hmm</think> I cannot do this.", "{}")
    assert r1["score"] == 0.0, r1

    r2 = compute_score(
        "sci_chart_aesthetic",
        "<think>try</think>\n```python\n1 / 0\n```",
        "{}",
    )
    assert r2["score"] == 0.1 and r2["exec_score"] == 0.0, r2

    parsed = _parse_judge_json(
        '```json\n{"data_fidelity": 9, "layout_clarity": 8, "aesthetics": 8, "brief_reason": "clean"}\n```'
    )
    assert parsed is not None and parsed["data_fidelity"] == 9

    vis_hacked, _, _, _ = aggregate_visual_score(
        {"data_fidelity": 2, "layout_clarity": 10, "aesthetics": 10}
    )
    assert vis_hacked <= 0.2, vis_hacked

    print("custom_reward.py local checks passed (4/4).")
    if os.environ.get("VLM_JUDGE_BASE_URL") and os.environ.get("VLM_JUDGE_MODEL"):
        print("Detected VLM Judge config in .env -> ready for live API calls.")
    else:
        print("Tip: 填好 .env 中的 VLM_JUDGE_BASE_URL / VLM_JUDGE_API_KEY / VLM_JUDGE_MODEL 即可发起真实 VLM 评审请求。")
