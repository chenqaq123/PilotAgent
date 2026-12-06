"""Origin (OriginPro) 科研风格数据可视化 Reward 函数：规则硬检 + VLM Checklist 严审.

总分结构（范围 0.0 ~ 1.0）：
1. 交互与格式分 (0.10)：
   - 提取出有效 Python 代码（0.4）+ 包含非空 <think>...</think> 推理链（0.3）+ 至少调用过一次 render_code 看图反思（0.3）
2. 沙箱可执行分 (0.15)：
   - 代码在无头沙箱中无报错运行并产出合法 PNG
3. Origin 硬规范分 (0.15，毫秒级零幻觉规则检查)：
   - 图内无主标题 (不调用 set_title / plt.title / suptitle)
   - 使用 Times New Roman 衬线字体配置
   - 刻度朝内 (direction='in')
   - 启用次刻度 (minorticks_on / MinorLocator)
   - 清晰高分输出与紧凑布局 (dpi>=200 / bbox_inches='tight' / tight_layout)
   - 图像尺寸与非空白健康检查
4. VLM-as-a-Judge Checklist 严审分 (0.60，每项 0 / 1 / 2 三档严格锚点)：
   - data_fidelity          (25%): 数据值、类别、坐标轴与单位 100% 忠实于原 JSON
   - no_clipping            (18%): 所有气泡/数据点/误差棒/文字/图例 100% 在框内无裁切
   - no_overlap             (17%): 零文字重叠、零标注碰撞、零图例遮挡数据
   - origin_axes_style      (12%): Origin 经典四边框 + 朝内刻度 + 克制/无重网格
   - typography_readability (10%): 字体字号层次清晰、单位规范、高对比度
   - color_and_markers      (10%): 科研低饱和配色、无撞色、标记/线型区分明确
   - legend_and_balance     ( 8%): 图例完整无遗漏、置于空白区、留白均衡

防 Reward Hacking 门控：
- 若 data_fidelity == 0（数据造假/明显画错），视觉总分封顶 <= 0.15；
- 若 no_clipping == 0 或 no_overlap == 0（严重裁切或文字重叠），视觉总分封顶 <= 0.55。
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request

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


CHECKLIST_KEYS = (
    "data_fidelity",
    "no_clipping",
    "no_overlap",
    "origin_axes_style",
    "typography_readability",
    "color_and_markers",
    "legend_and_balance",
)

CHECKLIST_WEIGHTS = {
    "data_fidelity": 0.25,
    "no_clipping": 0.18,
    "no_overlap": 0.17,
    "origin_axes_style": 0.12,
    "typography_readability": 0.10,
    "color_and_markers": 0.10,
    "legend_and_balance": 0.08,
}

JUDGE_SYSTEM_PROMPT = """You are a strict scientific figure reviewer specializing in Origin (OriginPro) publication-quality figures for Nature, Science, and top engineering journals.
You will receive:
1. The original task instruction and ground-truth JSON data.
2. A rendered PNG figure produced by a candidate Python script.

Inspect the image carefully and score EACH of the following 7 checklist items strictly on a 0, 1, or 2 integer scale (0 = clear failure/defect, 1 = acceptable with noticeable flaw, 2 = flawless Origin publication standard):

- data_fidelity:
  0 = wrong/missing/fabricated numbers, categories, series, or axes;
  1 = minor formatting issue in units/titles but data mostly right;
  2 = all values, error bars, series names, and axis labels match the JSON 100%.

- no_clipping:
  0 = ANY bubble, bar, error bar, marker, title, label, or legend is cut off or clipped by the axes frame or image edge;
  1 = very tight margin near the border (almost touching);
  2 = every visual element sits comfortably inside the frame with clean breathing room.

- no_overlap:
  0 = ANY overlapping text labels, colliding numbers, or legend covering data points/bars/lines;
  1 = slightly cramped labels that remain barely readable;
  2 = zero overlap anywhere; every label is crisp and well-separated.

- origin_axes_style:
  0 = default raw matplotlib look (outward ticks, clutter, heavy gridlines) OR includes a large main title at the top of the figure;
  1 = clean axes with no main title, but missing classic OriginPro traits (boxed frame / inward ticks);
  2 = unmistakable OriginPro publication look (NO main figure title, crisp black axes box, inward major/minor ticks, clean minimal or no grid).

- typography_readability:
  0 = tiny unreadable text, low-contrast text on dark shapes, missing axis units, or clearly non-serif default font;
  1 = readable serif font but inconsistent font sizes or mediocre contrast;
  2 = clean Times New Roman serif typography, clear font hierarchy, proper units/symbols, high contrast everywhere.

- color_and_markers:
  0 = duplicate/confusing colors for different series (e.g. two nearly identical greens) or harsh neon defaults;
  1 = distinguishable colors but unrefined palette or weak emphasis;
  2 = restrained, harmonious, colorblind-safe scientific palette with distinct markers/linestyles/emphasis.

- legend_and_balance:
  0 = missing legend entries (e.g., forgetting Pareto line/fitted curve) or poorly placed legend;
  1 = complete legend but slightly awkward placement or uneven whitespace;
  2 = complete legend neatly placed in whitespace with balanced composition.

Be strict—do NOT give 2 unless the item is genuinely defect-free.
Return ONLY a valid JSON object with keys: "data_fidelity", "no_clipping", "no_overlap", "origin_axes_style", "typography_readability", "color_and_markers", "legend_and_balance", "brief_reason"."""


def extract_final_code(solution_str: str) -> str | None:
    """从整条轨迹中提取最终 Python 代码（优先最后一个 ```python 块，兜底最后一个 <tool_call>）."""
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


def _count_render_tool_calls(solution_str: str) -> int:
    return len(re.findall(r"<tool_call>\s*\{[^}]*\"name\"\s*:\s*\"render_code\"", solution_str, flags=re.DOTALL))


def _has_nonempty_think(solution_str: str) -> bool:
    matches = re.findall(r"<think>(.*?)</think>", solution_str, flags=re.DOTALL)
    return any(m.strip() for m in matches)


def _read_png_dimensions(image_path: str) -> tuple[int, int]:
    """零依赖从 PNG 文件头 IHDR 读取图像宽高 (width, height)."""
    try:
        with Path(image_path).open("rb") as f:
            header = f.read(24)
        if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", header[16:24])
            return int(w), int(h)
    except OSError:
        pass
    return 0, 0


def evaluate_origin_rules(code: str, image_path: str) -> tuple[float, dict[str, float]]:
    """毫秒级、零幻觉的 Origin 风格硬规则检查（总分 0.0 ~ 1.0）."""
    # 1. 图内无主标题（不调用 set_title / plt.title / suptitle）
    has_no_title = not bool(
        re.search(r"(?:\.|^|\s)(?:set_title|suptitle)\s*\(|plt\.title\s*\(", code)
    )

    # 2. 使用 Times New Roman 衬线字体配置
    has_times_font = bool(
        re.search(r"Times New Roman", code, flags=re.IGNORECASE)
    )

    # 3. 刻度朝内 (direction='in')
    has_inward_ticks = bool(
        re.search(r"direction\s*=\s*['\"]in['\"]", code)
        or re.search(r"tick\.direction['\"]\s*\]\s*=\s*['\"]in['\"]", code)
        or re.search(r"['\"][xy]tick\.direction['\"]\s*:\s*['\"]in['\"]", code)
    )

    # 4. 启用次刻度 (minorticks_on / MinorLocator / which='minor')
    has_minor_ticks = bool(
        re.search(r"minorticks_on\s*\(|AutoMinorLocator|MultipleLocator|which\s*=\s*['\"]minor['\"]", code)
    )

    # 5. 高清导出与防裁切紧凑布局 (dpi >= 200 且 bbox_inches='tight' 或 tight_layout)
    dpi_matches = [int(m) for m in re.findall(r"dpi\s*=\s*(\d+)", code)]
    has_high_dpi = any(d >= 200 for d in dpi_matches)
    has_tight_layout = bool(
        re.search(r"bbox_inches\s*=\s*['\"]tight['\"]|tight_layout|constrained_layout", code)
    )
    export_score = (0.5 if has_high_dpi else 0.0) + (0.5 if has_tight_layout else 0.0)

    # 6. 图像基础健康度（宽高 >= 400px 且文件体积 > 5KB，排除空画布/损坏图）
    w, h = _read_png_dimensions(image_path)
    file_size = Path(image_path).stat().st_size if Path(image_path).is_file() else 0
    image_healthy = (w >= 400 and h >= 300 and file_size >= 5000)

    detail = {
        "rule_no_title": 1.0 if has_no_title else 0.0,
        "rule_times_font": 1.0 if has_times_font else 0.0,
        "rule_inward_ticks": 1.0 if has_inward_ticks else 0.0,
        "rule_minor_ticks": 1.0 if has_minor_ticks else 0.0,
        "rule_export_quality": export_score,
        "rule_image_healthy": 1.0 if image_healthy else 0.0,
    }
    origin_rule_score = (
        0.20 * detail["rule_no_title"]
        + 0.20 * detail["rule_times_font"]
        + 0.20 * detail["rule_inward_ticks"]
        + 0.15 * detail["rule_minor_ticks"]
        + 0.15 * detail["rule_export_quality"]
        + 0.10 * detail["rule_image_healthy"]
    )
    return origin_rule_score, detail


def _parse_judge_json(text: str) -> dict | None:
    """从裁判 VLM 回复中稳健提取 JSON 对象."""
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

    if not all(k in data for k in CHECKLIST_KEYS):
        return None
    return data


def _clamp_0_2(value: object) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(2.0, v))


def _encode_image_for_judge(image_path: str, max_side: int = 1280) -> str:
    """将图片编码为 base64（若装有 PIL 且尺寸过大则先缩放，防止超出 VLM Judge 上下文长度）."""
    try:
        from PIL import Image  # type: ignore
        import io

        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def call_vlm_judge(image_path: str, ground_truth: str) -> dict:
    """正式调用 OpenAI 兼容的 VLM-as-a-Judge 接口."""
    base_url = os.environ.get("VLM_JUDGE_BASE_URL", "").strip().rstrip("/")
    api_key = os.environ.get("VLM_JUDGE_API_KEY", "").strip()
    model = os.environ.get("VLM_JUDGE_MODEL", "").strip()
    timeout = int(os.environ.get("VLM_JUDGE_TIMEOUT", "60"))

    if not base_url or not model:
        raise RuntimeError(
            "VLM Judge 未配置：请在项目根目录的 .env 中填写 "
            "VLM_JUDGE_BASE_URL、VLM_JUDGE_API_KEY 和 VLM_JUDGE_MODEL。"
        )

    img_b64 = _encode_image_for_judge(image_path)

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 384,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Task & Ground-Truth Data:\n{ground_truth}\n\nInspect the rendered Origin-style figure below and return the strict 0/1/2 checklist JSON.",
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

    zero_fallback = {k: 0 for k in CHECKLIST_KEYS}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return {**zero_fallback, "brief_reason": f"VLM judge request failed: {exc}"}

    parsed = _parse_judge_json(content)
    if parsed is None:
        return {**zero_fallback, "brief_reason": f"Failed to parse VLM judge JSON: {content[:200]}"}
    return parsed


def aggregate_checklist_score(judge_result: dict) -> tuple[float, dict[str, float]]:
    """将 7 项 0/1/2 Checklist 合成为 0.0~1.0 视觉总分（含防作弊与硬伤门控）."""
    norm: dict[str, float] = {}
    for k in CHECKLIST_KEYS:
        norm[k] = _clamp_0_2(judge_result.get(k, 0.0)) / 2.0

    visual_score = sum(CHECKLIST_WEIGHTS[k] * norm[k] for k in CHECKLIST_KEYS)

    # 门控 1：数据明显画错/造假 (data_fidelity == 0) -> 视觉分封顶 0.15
    if norm["data_fidelity"] == 0.0:
        visual_score = min(visual_score, 0.15)
    # 门控 2：严重边框裁切或文字重叠 (no_clipping == 0 或 no_overlap == 0) -> 视觉分封顶 0.55
    elif norm["no_clipping"] == 0.0 or norm["no_overlap"] == 0.0:
        visual_score = min(visual_score, 0.55)

    return visual_score, norm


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


def _empty_metrics() -> dict[str, float]:
    return {
        "score": 0.0,
        "format_score": 0.0,
        "exec_score": 0.0,
        "origin_rule_score": 0.0,
        "fidelity_score": 0.0,
        "clarity_score": 0.0,
        "aesthetic_score": 0.0,
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, float]:
    """verl 标准自定义打分接口."""
    extra_info = extra_info or {}

    # 1. 交互与格式分 (0.10)：有效代码 (0.4) + <think> 视觉反思 (0.3) + 至少调过 1 次 render_code (0.3)
    code = extract_final_code(solution_str)
    if code is None:
        res = _empty_metrics()
        _append_reward_log({"data_source": data_source, **res, "brief_reason": "no_code"})
        return res

    has_think = _has_nonempty_think(solution_str)
    used_tool = _count_render_tool_calls(solution_str) > 0
    format_score = 0.4 + (0.3 if has_think else 0.0) + (0.3 if used_tool else 0.0)

    # 2. 沙箱可执行分 (0.15)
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
            res = _empty_metrics()
            res["format_score"] = round(format_score, 4)
            res["score"] = round(0.10 * format_score, 4)
            _append_reward_log({"data_source": data_source, **res, "brief_reason": "render_failed"})
            return res

        exec_score = 1.0

        # 3. Origin 硬规范检查 (0.15)
        origin_rule_score, rule_detail = evaluate_origin_rules(code, image_path)

        # 4. VLM-as-a-Judge 7 项 Checklist 严审 (0.60)
        judge_result = call_vlm_judge(image_path, ground_truth)
        visual_score, norm = aggregate_checklist_score(judge_result)

        total_score = (
            0.10 * format_score
            + 0.15 * exec_score
            + 0.15 * origin_rule_score
            + 0.60 * visual_score
        )

        # 保持与绘图脚本兼容的核心聚合维度，方便观察趋势
        clarity_score = 0.5 * norm["no_clipping"] + 0.5 * norm["no_overlap"]
        aesthetic_score = (
            0.35 * norm["origin_axes_style"]
            + 0.25 * norm["typography_readability"]
            + 0.25 * norm["color_and_markers"]
            + 0.15 * norm["legend_and_balance"]
        )

        res = {
            "score": round(total_score, 4),
            "format_score": round(format_score, 4),
            "exec_score": round(exec_score, 4),
            "origin_rule_score": round(origin_rule_score, 4),
            "fidelity_score": round(norm["data_fidelity"], 4),
            "clarity_score": round(clarity_score, 4),
            "aesthetic_score": round(aesthetic_score, 4),
        }
        _append_reward_log(
            {
                "data_source": data_source,
                **res,
                "checklist": {k: judge_result.get(k) for k in CHECKLIST_KEYS},
                "rules": rule_detail,
                "brief_reason": str(judge_result.get("brief_reason", ""))[:240],
            }
        )
        return res
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


if __name__ == "__main__":
    # 本地离线自测（校验规则检查、JSON 解析、双门控压分逻辑）
    # 1. 无代码 -> 0.0
    r1 = compute_score("sci_chart_aesthetic", "I cannot do this.", "{}")
    assert r1["score"] == 0.0, r1

    # 2. 代码执行报错（含 <think>） -> 仅拿格式分 0.10 * (0.4 + 0.3) = 0.07
    r2 = compute_score("sci_chart_aesthetic", "<think>try</think>\n```python\n1 / 0\n```", "{}")
    assert r2["score"] == 0.07 and r2["exec_score"] == 0.0, r2

    # 3. Origin 硬规则检查（无 title + Times New Roman + 朝内刻度 + 次刻度 + 高清导出）
    origin_code = (
        "plt.rcParams['font.family'] = 'serif'\n"
        "plt.rcParams['font.serif'] = ['Times New Roman', 'Liberation Serif']\n"
        "ax.tick_params(direction='in', which='both', top=True, right=True)\n"
        "ax.minorticks_on()\n"
        "plt.savefig('output.png', dpi=300, bbox_inches='tight')\n"
    )
    s_origin, d_origin = evaluate_origin_rules(origin_code, "/nonexistent.png")
    assert d_origin["rule_no_title"] == 1.0 and d_origin["rule_times_font"] == 1.0 and abs(s_origin - 0.9) < 1e-6, (s_origin, d_origin)

    # 带 title 应被扣分
    _, d_with_title = evaluate_origin_rules(origin_code + "ax.set_title('Bad')\n", "/nonexistent.png")
    assert d_with_title["rule_no_title"] == 0.0, d_with_title

    # 4. Checklist 门控测试：数据造假 -> <= 0.15；气泡被裁切 -> <= 0.55；满分 -> 1.0
    v_fake, _ = aggregate_checklist_score({k: 2 for k in CHECKLIST_KEYS} | {"data_fidelity": 0})
    assert v_fake <= 0.15, v_fake

    v_clip, _ = aggregate_checklist_score({k: 2 for k in CHECKLIST_KEYS} | {"no_clipping": 0})
    assert v_clip <= 0.55, v_clip

    v_perfect, _ = aggregate_checklist_score({k: 2 for k in CHECKLIST_KEYS})
    assert abs(v_perfect - 1.0) < 1e-6, v_perfect

    # 5. Checklist JSON 解析测试
    parsed = _parse_judge_json(
        '```json\n{"data_fidelity": 2, "no_clipping": 0, "no_overlap": 1, "origin_axes_style": 1, "typography_readability": 2, "color_and_markers": 2, "legend_and_balance": 2, "brief_reason": "bubble clipped"}\n```'
    )
    assert parsed is not None and parsed["no_clipping"] == 0

    print("Origin-style custom_reward.py local checks passed (5/5).")
