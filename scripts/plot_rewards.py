"""将 outputs/reward_history.jsonl 绘制成训练 Reward 变化曲线 (PNG)."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> None:
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/reward_history.jsonl")
    out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/reward_curve.png")

    if not log_path.is_file():
        raise FileNotFoundError(f"Reward log not found: {log_path}")

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("Reward log is empty.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(rows)
    window = max(1, min(16, len(df) // 5 or 1))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col, label in [
        ("score", "Total Reward"),
        ("exec_score", "Exec Success"),
        ("origin_rule_score", "Origin Rules"),
        ("fidelity_score", "Data Fidelity"),
        ("clarity_score", "Clarity (No Clip/Overlap)"),
        ("aesthetic_score", "Origin Aesthetics"),
    ]:
        if col in df.columns:
            ax.plot(df[col].rolling(window, min_periods=1).mean(), label=label, linewidth=2)

    ax.set_xlabel("Scored Rollout Samples")
    ax.set_ylabel("Score (0 - 1)")
    ax.set_title(f"Training Reward Progression (n={len(df)}, rolling={window})")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"Saved reward curve ({len(df)} samples) -> {out_png}")


if __name__ == "__main__":
    main()
