"""将本地/b300 生成的 Origin 风格 Parquet 数据集上传到 HuggingFace Hub.

用法示例:
    python3 scripts/upload_dataset_hf.py --repo_id <你的HF用户名>/PilotAgent-OriginCharts
    python3 scripts/upload_dataset_hf.py --repo_id <你的HF用户名>/PilotAgent-OriginCharts --private

认证方式（二选一）:
1. 先执行 `huggingface-cli login`（或 `hf auth login`）
2. 在项目根目录 .env 中填写 HF_TOKEN=hf_xxx（需 Write 权限）
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


DATASET_CARD = """---
task_categories:
  - text-generation
language:
  - en
  - zh
tags:
  - verl
  - rl
  - agentic-rl
  - data-visualization
  - originpro
---

# PilotAgent-OriginCharts

A multi-turn Agentic RL dataset in `verl` Parquet format for training VLMs to write Python (`matplotlib`/`seaborn`) code and iteratively refine scientific figures toward **Origin (OriginPro)** publication style (no in-figure main title, Times New Roman serif typography, inward major/minor ticks, zero clipping/overlap).

## Splits
- `train`: 3,000 samples (2,200 filtered real multi-domain tables from `InternScience/ChartX` + 800 synthetic OriginPro scientific chart tasks)
- `validation`: 160 samples (120 unseen `ChartX` test tables + 40 synthetic OriginPro tasks)
"""


def main() -> None:
    _load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo_id",
        default=os.environ.get("HF_DATASET_REPO", "").strip(),
        help="Target HF dataset repo (default: HF_DATASET_REPO from .env)",
    )
    default_private = os.environ.get("HF_DATASET_PRIVATE", "false").strip().lower() in ("1", "true", "yes")
    parser.add_argument("--private", action="store_true", default=default_private, help="Create as a private dataset repo")
    parser.add_argument("--data_dir", default=str(PROJECT_ROOT / "data" / "processed"))
    args = parser.parse_args()

    if not args.repo_id:
        raise ValueError("Missing repo_id: 请在 .env 填写 HF_DATASET_REPO 或通过 --repo_id 传入。")

    token = os.environ.get("HF_TOKEN", "").strip() or None
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')}")

    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)

    data_dir = Path(args.data_dir)
    train_pq = data_dir / "train.parquet"
    val_pq = data_dir / "val.parquet"
    if not train_pq.is_file() or not val_pq.is_file():
        raise FileNotFoundError(f"Parquet files not found in {data_dir}. Run `python3 data/prepare_data.py` first.")

    api.upload_file(
        path_or_fileobj=str(train_pq),
        path_in_repo="data/train-00000-of-00001.parquet",
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Upload train split (3,000 OriginPro chart tasks)",
    )
    api.upload_file(
        path_or_fileobj=str(val_pq),
        path_in_repo="data/validation-00000-of-00001.parquet",
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Upload validation split (160 OriginPro chart tasks)",
    )
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Add dataset card",
    )
    print(f"Done! Dataset uploaded to: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
