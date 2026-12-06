"""构建 Origin (OriginPro) 科研风格数据可视化 Agentic RL 混合数据集 (第二档规模).

数据组成（约 3,000 条 train + 160 条 val）：
1. 真实跨学科表格数据（来自 InternScience/ChartX）：
   - 从 data/raw/chartx/ChartX_annotation_val.json 筛选适合 OriginPro 2D 科研绘图的表格 -> 训练集 (~2,200 条)
   - 从 data/raw/chartx/ChartX_annotation_test.json 筛选独立真实表格 -> 验证集 (~120 条)
2. OriginPro 顶刊专项科研图谱（程序合成，补齐 ChartX 缺少的高阶科研元素）：
   - 误差棒分组柱状图 + 显著性标注 (*, **, ***)
   - 多曲线 + ±1 std 阴影置信带
   - 散点 + 线性拟合 + 95% 置信带 + R² 方程标注
   - 双 Y 轴图（左柱右线，不同量纲）
   - 箱线图 + 抖动散点叠加（Origin 经典款）
   - 效率-精度帕累托气泡图（防裁切专项）
   - 带数值标注与色条的消融/相关性热力图
   - 1×2 双子图 (a)/(b) 组合图
   -> 训练集 800 条 + 验证集 40 条
"""

from __future__ import annotations

import json
from pathlib import Path
import random


TOOL_SCHEMA = {
    "name": "render_code",
    "description": (
        "Execute Python plotting code (matplotlib/seaborn/numpy) in a headless "
        "sandbox and return the rendered PNG figure or any execution error."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Complete, runnable Python script that generates the figure.",
            }
        },
        "required": ["code"],
    },
}

SYSTEM_PROMPT = f"""You are a scientific data visualization assistant. Write Python code to produce Origin (OriginPro) publication-quality figures (no main title inside the figure, Times New Roman font).

# Tools
<tools>
{json.dumps(TOOL_SCHEMA, ensure_ascii=False)}
</tools>

# Interaction Protocol
1. In each turn, reason inside `<think>...</think>`.
2. Call `render_code` inside `<tool_call>{{"name": "render_code", "arguments": {{"code": "..."}}}}</tool_call>` to render and visually inspect your figure.
3. Refine the figure across turns based on what you see until it reaches OriginPro publication quality, then stop calling tools and output the final Python script inside a ```python ... ``` block."""


# 从 ChartX 中保留最适合 OriginPro 2D 科研绘图的图表类型
CHARTX_ORIGIN_TYPES = {
    "bar_chart": "grouped or vertical bar chart",
    "bar_chart_num": "bar chart with crisp numeric value labels",
    "line_chart": "multi-series line plot with distinct geometric markers",
    "line_chart_num": "multi-series line plot with clean data point value labels",
    "area_chart": "clean layered/stacked area chart with semi-transparent fills",
    "box": "box plot showing distribution quartiles, medians, and outliers",
    "bubble": "annotated bubble/scatter plot with proportional marker sizes and generous axis margins",
    "heatmap": "annotated heatmap with perceptually uniform colormap and cleanly labeled colorbar",
    "histogram": "clean distribution histogram with optional KDE/mean reference line",
    "multi-axes": "dual-axis scientific plot with color-coded left and right y-axes",
}


def _clean_chartx_csv(raw_csv: str) -> str | None:
    """将 ChartX 里带字面 \\t / \\n 的表格清洗为标准多行制表符表格."""
    if not raw_csv or not isinstance(raw_csv, str):
        return None
    text = raw_csv.replace("\\t", "\t").replace("\\n", "\n").strip()
    lines = ["\t".join(cell.strip() for cell in line.split("\t")) for line in text.splitlines() if line.strip()]
    if len(lines) < 3 or len(lines) > 35:
        return None
    joined = "\n".join(lines)
    if len(joined) > 2200:
        return None
    return joined


# 多样化用户问法模板（中英文混合，覆盖正式论文口吻、简洁指令、口语化需求）
CHARTX_PROMPT_TEMPLATES = [
    "Create an OriginPro-style publication-quality {chart_desc} for this {topic} dataset (context: '{title}'). No main title inside the figure; use Times New Roman font.",
    "Visualize the following {topic} table as a clean Origin-style {chart_desc} suitable for a journal paper (background: {title}). Omit the in-figure title and use Times New Roman.",
    "Plot this {topic} dataset ({title}) as a publication-ready {chart_desc} in OriginPro aesthetic style (Times New Roman, no figure title).",
    "Turn the table below into a journal-grade {chart_desc} for a {topic} manuscript (about: {title}). Follow OriginPro style with Times New Roman and no top title.",
    "请将下面这组{topic}数据（背景：{title}）绘制成 Origin 科研论文风格的 {chart_desc}，要求图内不加主标题，字体用 Times New Roman。",
    "帮我把这份{topic}实验表格画成适合放进顶刊论文的 {chart_desc}（数据背景：{title}），采用 OriginPro 风格、Times New Roman 字体、不要图内主标题。",
    "这里有一份关于「{title}」的{topic}数据，请用 Python 画一张出版级 Origin 风格的 {chart_desc}（无图内标题，Times New Roman）。",
    "I need a crisp, publication-quality {chart_desc} in OriginPro style for my {topic} paper ({title}). Keep it title-free inside the plot and set the font to Times New Roman.",
]

SYNTH_USER_WRAPPERS = [
    "Task:\n{instruction}\n\nData (JSON):\n```json\n{data_json}\n```\n\nThink inside <think>...</think>, render via `render_code`, and iterate until it reaches OriginPro publication quality.",
    "Please plot the following scientific data in OriginPro style (no main title, Times New Roman):\n\nRequirement: {instruction}\n\n```json\n{data_json}\n```",
    "请把下面这组科研数据画成 OriginPro 论文风格配图（无图内主标题、Times New Roman 字体）：\n\n绘图要求：{instruction}\n\n```json\n{data_json}\n```",
    "帮我把这份实验结果用 Python 画成顶刊 Origin 风格图（不要主标题，用 Times New Roman）：\n{instruction}\n\n```json\n{data_json}\n```",
]


def load_chartx_records(json_path: Path, split: str, max_samples: int, seed: int) -> list[dict]:
    if not json_path.is_file():
        return []
    raw_items = json.loads(json_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(raw_items)

    records: list[dict] = []
    for item in raw_items:
        ctype = str(item.get("chart_type", "")).strip()
        if ctype not in CHARTX_ORIGIN_TYPES:
            continue
        csv_table = _clean_chartx_csv(item.get("csv", ""))
        if csv_table is None:
            continue

        title = str(item.get("title", "")).strip() or f"{item.get('topic', 'Scientific')} Data"
        topic = str(item.get("topic", "Science")).strip()
        chart_desc = CHARTX_ORIGIN_TYPES[ctype]

        template = rng.choice(CHARTX_PROMPT_TEMPLATES)
        instruction = template.format(chart_desc=chart_desc, topic=topic, title=title)

        user_prompt = (
            f"{instruction}\n\n"
            f"Data (TSV):\n```tsv\n{csv_table}\n```"
        )

        gt_obj = {
            "source": "chartx",
            "chart_type": ctype,
            "topic": topic,
            "title": title,
            "instruction": instruction,
            "data_tsv": csv_table,
        }

        records.append(
            {
                "data_source": "sci_chart_aesthetic",
                "agent_name": "sci_chart_agent",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "ability": "data_visualization",
                "reward_model": {
                    "style": "vlm_judge",
                    "ground_truth": json.dumps(gt_obj, ensure_ascii=False),
                },
                "extra_info": {
                    "split": split,
                    "source": "chartx",
                    "chart_type": ctype,
                    "max_turns": 4,
                },
            }
        )
        if len(records) >= max_samples:
            break

    return records


# ==================== 8 类 OriginPro 顶刊专项科研图谱生成器 ====================

def _make_grouped_bar_sig_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    domains = [
        (["MMLU", "GSM8K", "HumanEval", "MATH"], ["Base-8B", "SFT-8B", "DPO-8B", "Ours (GRPO)"], "Accuracy (%)"),
        (["0 h", "12 h", "24 h", "48 h"], ["Control", "Drug-A", "Drug-B", "Combo"], "Cell Viability (%)"),
        (["300 K", "400 K", "500 K", "600 K"], ["Pristine", "Doped-1%", "Doped-3%", "Doped-5%"], "Conductivity (S/cm)"),
    ]
    cats, methods, y_label = domains[idx % len(domains)]
    means, stds = {}, {}
    for m_idx, m in enumerate(methods):
        base = 48.0 + m_idx * 8.0
        means[m] = [round(base + rng.uniform(-5.0, 7.0), 1) for _ in cats]
        stds[m] = [round(rng.uniform(0.6, 2.4), 1) for _ in cats]

    payload = {
        "chart_type": "origin_grouped_bar_sig",
        "title": f"Performance Comparison Across Conditions (Exp #{idx + 1})",
        "x_categories": cats,
        "y_label": y_label,
        "series_mean": means,
        "series_std": stds,
        "significance_note": f"{methods[-1]} vs {methods[0]}: p < 0.001 (***) on last two groups",
    }
    instruction = (
        "Create an OriginPro-style grouped bar chart with error bars and significance brackets (***) "
        f"highlighting '{methods[-1]}' with a distinct scientific accent color. Ensure inward major/minor ticks, "
        "closed black frame, crisp non-overlapping value labels, and generous y-axis headroom."
    )
    return payload, instruction


def _make_line_ci_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    steps = [0, 100, 200, 300, 400, 500, 600]
    methods = ["Baseline", "Ablation-A", "Ablation-B", "Ours"]
    means, stds = {}, {}
    for m_idx, m in enumerate(methods):
        start = round(rng.uniform(22.0, 30.0), 1)
        gain = 20.0 + m_idx * 9.0
        vals, errs = [], []
        for s_i in range(len(steps)):
            v = round(start + gain * (1.0 - 0.65 ** s_i) + rng.uniform(-1.5, 1.5), 1)
            vals.append(v)
            errs.append(round(rng.uniform(0.9, 2.5), 1))
        means[m] = vals
        stds[m] = errs

    payload = {
        "chart_type": "origin_line_shaded_ci",
        "title": f"Training Dynamics with Confidence Bands (Run #{idx + 1})",
        "x_label": "Optimization Steps",
        "y_label": "Score (%)",
        "x_values": steps,
        "series_mean": means,
        "series_std": stds,
    }
    instruction = (
        "Create an OriginPro-style multi-curve line plot with ±1 std shaded confidence bands, "
        "distinct geometric markers (circle, square, triangle, diamond), boxed axes with inward major/minor ticks, "
        "and a clean legend placed in empty space."
    )
    return payload, instruction


def _make_scatter_fit_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    slope = round(rng.uniform(1.2, 3.2), 2)
    intercept = round(rng.uniform(5.0, 15.0), 2)
    xs = [round(1.0 + i * 0.8, 1) for i in range(12)]
    ys = [round(slope * x + intercept + rng.uniform(-2.2, 2.2), 2) for x in xs]
    payload = {
        "chart_type": "origin_scatter_linear_fit",
        "title": f"Linear Regression Calibration Curve (Batch #{idx + 1})",
        "x_label": "Concentration (mmol/L)",
        "y_label": "Absorbance Intensity (a.u.)",
        "x": xs,
        "y": ys,
    }
    instruction = (
        "Create an OriginPro-style calibration scatter plot with a fitted linear regression line, "
        "95% confidence band, and an inset text box displaying the fitted equation (y = ax + b) and R² value. "
        "Use boxed axes with inward major/minor ticks and ensure no point or text is clipped."
    )
    return payload, instruction


def _make_dual_yaxis_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    temps = [200, 300, 400, 500, 600, 700]
    yield_pct = [round(45 + 7 * i - 0.8 * (i - 2.5) ** 2 + rng.uniform(-2, 2), 1) for i in range(len(temps))]
    selectivity = [round(96 - 3.5 * i + rng.uniform(-1.5, 1.5), 1) for i in range(len(temps))]
    payload = {
        "chart_type": "origin_dual_yaxis",
        "title": f"Conversion Yield and Selectivity vs. Temperature (Catalyst #{idx + 1})",
        "x_label": "Reaction Temperature (°C)",
        "x_values": temps,
        "left_y_label": "Conversion Yield (%)",
        "left_y_values": yield_pct,
        "right_y_label": "Product Selectivity (%)",
        "right_y_values": selectivity,
    }
    instruction = (
        "Create an OriginPro-style dual y-axis plot (bars or blue curve on left y-axis, red/orange marker curve on right y-axis). "
        "Color-code the left and right axis labels/ticks to match their respective series, use inward major/minor ticks, "
        "and combine both series into a single clean legend without overlap."
    )
    return payload, instruction


def _make_box_jitter_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    groups = ["WT", "KO-1", "KO-2", "Rescue"]
    data = {}
    for g_i, g in enumerate(groups):
        center = 12.0 + g_i * 4.5 if g_i != 3 else 13.0
        data[g] = [round(center + rng.gauss(0, 2.1), 2) for _ in range(14)]
    payload = {
        "chart_type": "origin_box_jitter",
        "title": f"Expression Distribution Across Genotypes (Assay #{idx + 1})",
        "x_label": "Experimental Group",
        "y_label": "Normalized Expression (a.u.)",
        "group_samples": data,
    }
    instruction = (
        "Create a classic OriginPro box plot overlaid with individual jittered scatter data points and mean markers. "
        "Use a soft, restrained scientific palette, boxed axes with inward major/minor ticks, and generous y-axis margins."
    )
    return payload, instruction


def _make_pareto_bubble_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    models = [
        ("Model-A", "Open", 18, 61.5, 1.5),
        ("Model-B", "Open", 28, 67.2, 3.0),
        ("Model-C", "Open", 44, 72.8, 7.0),
        ("Model-D", "Closed", 58, 76.4, 14.0),
        ("Model-E", "Closed", 82, 79.8, 32.0),
        ("Ours-Fast", "Ours", 22, 74.1, 3.0),
        ("Ours-Pro", "Ours", 39, 81.2, 8.0),
    ]
    points = [
        {
            "model": name,
            "family": fam,
            "latency_ms": round(lat + rng.uniform(-2.0, 2.5), 1),
            "accuracy": round(acc + rng.uniform(-1.0, 1.0), 1),
            "params_B": sz,
        }
        for name, fam, lat, acc, sz in models
    ]
    payload = {
        "chart_type": "origin_pareto_bubble",
        "title": f"Accuracy vs. Latency Pareto Frontier (Study #{idx + 1})",
        "x_label": "Inference Latency (ms, lower is better)",
        "y_label": "Accuracy (%)",
        "points": points,
    }
    instruction = (
        "Create an OriginPro-style Pareto bubble scatter plot (bubble area modestly scaled to params_B so NO bubble "
        "touches or gets clipped by the top/right axes border). Include a dashed Pareto frontier line in the legend, "
        "crisp non-overlapping model annotations, and boxed axes with inward major/minor ticks."
    )
    return payload, instruction


def _make_heatmap_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    lrs = ["5e-7", "1e-6", "2e-6", "5e-6"]
    kls = ["0.000", "0.001", "0.010", "0.050"]
    matrix = [
        [round(79.0 - abs(i - 1.3) * 3.4 - abs(j - 1.4) * 2.9 + rng.uniform(-1.5, 1.5), 1) for j in range(len(kls))]
        for i in range(len(lrs))
    ]
    payload = {
        "chart_type": "origin_annotated_heatmap",
        "title": f"Hyperparameter Sensitivity Matrix (Ablation #{idx + 1})",
        "row_label": "Learning Rate",
        "col_label": "KL Loss Coefficient",
        "row_names": lrs,
        "col_names": kls,
        "metric": "Validation Score (%)",
        "values": matrix,
    }
    instruction = (
        "Create an OriginPro-style annotated heatmap with a perceptually uniform colormap (e.g., viridis/cividis/YlGnBu), "
        "adaptive high-contrast cell text (white on dark, black on light), cleanly labeled colorbar, and a highlighted border "
        "around the best cell."
    )
    return payload, instruction


def _make_two_panel_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    xs = [1, 2, 4, 8, 16]
    panel_a = {
        "x_label": "Batch Size (x16)",
        "y_label": "Throughput (samples/s)",
        "x": xs,
        "Method-A": [round(12 * x ** 0.72 + rng.uniform(-1, 1), 1) for x in xs],
        "Ours": [round(16 * x ** 0.80 + rng.uniform(-1, 1), 1) for x in xs],
    }
    panel_b = {
        "x_label": "Batch Size (x16)",
        "y_label": "Peak Memory (GB)",
        "x": xs,
        "Method-A": [round(18 + 3.8 * x + rng.uniform(-1, 1), 1) for x in xs],
        "Ours": [round(15 + 2.4 * x + rng.uniform(-1, 1), 1) for x in xs],
    }
    payload = {
        "chart_type": "origin_two_panel_ab",
        "title": f"Scaling Efficiency Comparison (Benchmark #{idx + 1})",
        "panel_a": panel_a,
        "panel_b": panel_b,
    }
    instruction = (
        "Create a 1x2 OriginPro-style multi-panel figure labeled '(a)' and '(b)' at the top-left of each subplot, "
        "with consistent scientific colors/markers, inward major/minor ticks on both panels, a shared or non-overlapping legend, "
        "and balanced spacing between panels."
    )
    return payload, instruction


SYNTH_BUILDERS = [
    _make_grouped_bar_sig_task,
    _make_line_ci_task,
    _make_scatter_fit_task,
    _make_dual_yaxis_task,
    _make_box_jitter_task,
    _make_pareto_bubble_task,
    _make_heatmap_task,
    _make_two_panel_task,
]


def make_synthetic_origin_records(num_samples: int, split: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []
    for idx in range(num_samples):
        builder = SYNTH_BUILDERS[idx % len(SYNTH_BUILDERS)]
        data_payload, instruction = builder(rng, idx)
        data_json_str = json.dumps(data_payload, indent=2, ensure_ascii=False)
        wrapper = rng.choice(SYNTH_USER_WRAPPERS)
        user_prompt = wrapper.format(instruction=instruction, data_json=data_json_str)

        records.append(
            {
                "data_source": "sci_chart_aesthetic",
                "agent_name": "sci_chart_agent",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "ability": "data_visualization",
                "reward_model": {
                    "style": "vlm_judge",
                    "ground_truth": json.dumps(
                        {
                            "source": "origin_synth",
                            "chart_type": data_payload["chart_type"],
                            "instruction": instruction,
                            "data": data_payload,
                        },
                        ensure_ascii=False,
                    ),
                },
                "extra_info": {
                    "split": split,
                    "source": "origin_synth",
                    "chart_type": data_payload["chart_type"],
                    "max_turns": 4,
                },
            }
        )
    return records


def save_records(records: list[dict], output_dir: Path, split: str) -> None:
    jsonl_path = output_dir / f"{split}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {split} JSONL   ({len(records)} rows) -> {jsonl_path}")

    try:
        import pandas as pd  # type: ignore

        parquet_path = output_dir / f"{split}.parquet"
        pd.DataFrame(records).to_parquet(parquet_path, index=False)
        print(f"Saved {split} Parquet ({len(records)} rows) -> {parquet_path}")
    except ImportError:
        print(
            f"[Info] pandas/pyarrow not installed in current Python; skipped {split}.parquet "
            "(run again in your verl GPU env to emit Parquet)."
        )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    raw_chartx_dir = base_dir / "raw" / "chartx"
    output_dir = base_dir / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载真实 ChartX 表格（若存在）
    chartx_train = load_chartx_records(raw_chartx_dir / "ChartX_annotation_val.json", "train", max_samples=2200, seed=42)
    chartx_val = load_chartx_records(raw_chartx_dir / "ChartX_annotation_test.json", "val", max_samples=120, seed=123)

    # 2. 生成 OriginPro 顶刊专项科研图谱
    synth_train = make_synthetic_origin_records(num_samples=800, split="train", seed=42)
    synth_val = make_synthetic_origin_records(num_samples=40, split="val", seed=123)

    train_records = chartx_train + synth_train
    val_records = chartx_val + synth_val

    # 打乱训练集并统一写入 index
    random.Random(2026).shuffle(train_records)
    for i, r in enumerate(train_records):
        r["extra_info"]["index"] = i
    for i, r in enumerate(val_records):
        r["extra_info"]["index"] = i

    print(f"Dataset summary: train={len(train_records)} (chartx={len(chartx_train)}, synth={len(synth_train)}) | "
          f"val={len(val_records)} (chartx={len(chartx_val)}, synth={len(synth_val)})")

    save_records(train_records, output_dir, "train")
    save_records(val_records, output_dir, "val")


if __name__ == "__main__":
    main()
