"""生成论文风格数据可视化 Agentic RL 训练/验证集 (Step 2, 模式 A).

任务设定（模式 A）：
- 第 0 轮输入：用户给定原始结构化数据 + 论文级绘图要求（无初始图片）
- 模型通过多轮调用 `render_code` 工具执行 Python 绘图代码、查看渲染图、迭代美化
- 最终由规则校验 + VLM-as-a-Judge 结合 `reward_model.ground_truth`（原始数据与任务要求）打分

输出格式：
- 始终导出 train.jsonl / val.jsonl（便于本地检查和调试）
- 若环境已安装 pandas + pyarrow，同时导出 verl 直接读取的 train.parquet / val.parquet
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

SYSTEM_PROMPT = f"""You are an expert scientific data visualization assistant.
Your goal is to write clean Python code (using matplotlib / seaborn / numpy) to produce publication-quality figures (Nature / ICML / NeurIPS aesthetic style) from the user's data.

# Tools
You can call the following tool to render your code and visually inspect the result:
<tools>
{json.dumps(TOOL_SCHEMA, ensure_ascii=False)}
</tools>

# Interaction Protocol
1. In every turn, first reason inside <think>...</think>.
2. To render and inspect your figure, emit a tool call inside <tool_call>...</tool_call>, e.g.:
<tool_call>
{{"name": "render_code", "arguments": {{"code": "import matplotlib.pyplot as plt\\n..."}}}}
</tool_call>
3. After seeing the rendered image in <tool_response>, critically inspect it for:
   - Data fidelity (exact values, axes, units, legends)
   - Visual clarity (no overlapping text, no clipped labels, readable font sizes)
   - Publication aesthetics (harmonious colorblind-safe palette, clean spines/grid, balanced margins, informative title/annotations)
4. Refine the code across turns until the figure meets publication standards. When satisfied, stop calling tools and output the final Python code inside a ```python ... ``` block."""


def _make_grouped_bar_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    benchmarks = ["MMLU", "GSM8K", "HumanEval", "MATH"]
    methods = ["Base-3B", "SFT-3B", "DPO-3B", "Ours (GRPO)"]
    means = {}
    stds = {}
    for m_idx, method in enumerate(methods):
        base = 52.0 + m_idx * 6.5
        means[method] = [round(base + rng.uniform(-4.0, 6.0), 1) for _ in benchmarks]
        stds[method] = [round(rng.uniform(0.4, 1.8), 1) for _ in benchmarks]

    data_payload = {
        "chart_type": "grouped_bar_with_error_bars",
        "title_hint": f"Benchmark Comparison Across Methods (Exp #{idx + 1})",
        "x_categories": benchmarks,
        "y_label": "Accuracy (%)",
        "series_mean": means,
        "series_std": stds,
    }
    instruction = (
        "Create a publication-quality grouped bar chart with error bars comparing "
        "the four methods across all benchmarks. Highlight 'Ours (GRPO)' subtly, "
        "include crisp value labels without overlap, clean top/right spines, and "
        "a well-placed legend."
    )
    return data_payload, instruction


def _make_line_curve_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    steps = [0, 200, 400, 600, 800, 1000]
    methods = ["Vanilla PPO", "GRPO (No KL)", "GRPO (Ours)"]
    curves = {}
    stds = {}
    for m_idx, method in enumerate(methods):
        start = round(rng.uniform(28.0, 34.0), 1)
        gain = 18.0 + m_idx * 7.5
        vals = []
        errs = []
        for s_idx in range(len(steps)):
            progress = 1.0 - (0.62 ** s_idx)
            v = round(start + gain * progress + rng.uniform(-1.2, 1.2), 1)
            vals.append(v)
            errs.append(round(rng.uniform(0.8, 2.2), 1))
        curves[method] = vals
        stds[method] = errs

    data_payload = {
        "chart_type": "line_plot_with_shaded_std",
        "title_hint": f"Validation Reward Curve Over Training Steps (Run #{idx + 1})",
        "x_label": "Training Steps",
        "y_label": "Pass@1 Accuracy (%)",
        "x_values": steps,
        "series_mean": curves,
        "series_std": stds,
    }
    instruction = (
        "Create a publication-quality multi-line plot with shaded ±1 std confidence "
        "bands. Use distinct markers/linestyles, a colorblind-friendly palette, "
        "subtle horizontal gridlines, and clear end-point or legend labeling."
    )
    return data_payload, instruction


def _make_pareto_scatter_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    models = [
        ("Model-A", "Open", 18, 61.2, 1.5),
        ("Model-B", "Open", 26, 67.8, 3.0),
        ("Model-C", "Open", 42, 72.4, 7.0),
        ("Model-D", "Closed", 55, 76.1, 14.0),
        ("Model-E", "Closed", 85, 79.5, 32.0),
        ("Ours-Fast", "Ours", 22, 73.6, 3.0),
        ("Ours-Pro", "Ours", 38, 80.2, 7.0),
    ]
    points = []
    for name, family, lat, acc, size_b in models:
        points.append(
            {
                "model": name,
                "family": family,
                "latency_ms": round(lat + rng.uniform(-2.0, 3.0), 1),
                "accuracy": round(acc + rng.uniform(-1.0, 1.0), 1),
                "params_B": size_b,
            }
        )

    data_payload = {
        "chart_type": "pareto_scatter_annotated",
        "title_hint": f"Accuracy vs. Inference Latency Trade-off (Study #{idx + 1})",
        "x_label": "Inference Latency (ms, lower is better)",
        "y_label": "Accuracy (%)",
        "points": points,
    }
    instruction = (
        "Create a publication-quality scatter/bubble plot showing accuracy vs. "
        "inference latency (bubble size mapped to parameter count params_B, color "
        "mapped to family). Draw the Pareto frontier dashed line and ensure every "
        "model label is clearly readable with zero overlap."
    )
    return data_payload, instruction


def _make_heatmap_task(rng: random.Random, idx: int) -> tuple[dict, str]:
    lrs = ["5e-7", "1e-6", "2e-6", "5e-6"]
    kl_coefs = ["0.000", "0.001", "0.010", "0.050"]
    matrix = []
    for i in range(len(lrs)):
        row = []
        for j in range(len(kl_coefs)):
            # 让中间区域 (lr=1e-6/2e-6, kl=0.001/0.01) 略高，模拟真实消融实验
            peak = 78.0 - abs(i - 1.3) * 3.5 - abs(j - 1.4) * 3.0
            row.append(round(peak + rng.uniform(-1.5, 1.5), 1))
        matrix.append(row)

    data_payload = {
        "chart_type": "annotated_heatmap",
        "title_hint": f"Hyperparameter Sensitivity: LR vs. KL Coef (Ablation #{idx + 1})",
        "row_label": "Learning Rate",
        "col_label": "KL Loss Coefficient",
        "row_names": lrs,
        "col_names": kl_coefs,
        "metric": "Validation Score (%)",
        "values": matrix,
    }
    instruction = (
        "Create a publication-quality annotated heatmap for this hyperparameter "
        "ablation matrix. Choose a perceptually uniform colormap, adapt cell text "
        "color (white/black) for high contrast, include a cleanly labeled colorbar, "
        "and highlight the best-performing cell."
    )
    return data_payload, instruction


TASK_BUILDERS = [
    _make_grouped_bar_task,
    _make_line_curve_task,
    _make_pareto_scatter_task,
    _make_heatmap_task,
]


def make_dataset(num_samples: int, split: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for idx in range(num_samples):
        builder = TASK_BUILDERS[idx % len(TASK_BUILDERS)]
        data_payload, instruction = builder(rng, idx)
        data_json_str = json.dumps(data_payload, indent=2, ensure_ascii=False)

        user_prompt = (
            f"Task:\n{instruction}\n\n"
            f"Data (JSON):\n```json\n{data_json_str}\n```\n\n"
            "Write Python code to render this figure, inspect the rendered PNG via "
            "`render_code`, and iterate until it reaches publication quality."
        )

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
                            "chart_type": data_payload["chart_type"],
                            "instruction": instruction,
                            "data": data_payload,
                        },
                        ensure_ascii=False,
                    ),
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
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
    output_dir = Path(__file__).resolve().parent / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = make_dataset(num_samples=64, split="train", seed=42)
    val_records = make_dataset(num_samples=16, split="val", seed=123)

    save_records(train_records, output_dir, "train")
    save_records(val_records, output_dir, "val")


if __name__ == "__main__":
    main()
