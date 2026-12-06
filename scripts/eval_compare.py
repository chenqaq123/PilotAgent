"""对比微调前 (Base) 与微调后 (GRPO) 在相同验证集题目上的多轮出图效果."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from rewards.custom_reward import compute_score, extract_final_code
from tools.python_renderer import render_python_code

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)


def parse_render_code(text: str) -> str | None:
    for raw in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw)
            if obj.get("name") == "render_code":
                code = str(obj.get("arguments", {}).get("code", "")).strip()
                if code:
                    return code
        except json.JSONDecodeError:
            continue
    return None


def run_multiturn_sample(
    model,
    processor,
    sample: dict,
    out_dir: Path,
    tag: str,
    sample_idx: int,
    max_turns: int = 3,
) -> dict:
    messages = [dict(m) for m in sample["prompt"]]
    images: list[Image.Image] = []
    full_response_parts: list[str] = []
    last_png: Path | None = None

    for turn in range(1, max_turns + 1):
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if images:
            inputs = processor(text=[prompt_text], images=images, return_tensors="pt").to(model.device)
        else:
            inputs = processor(text=[prompt_text], return_tensors="pt").to(model.device)

        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=1536,
                do_sample=False,
            )
        new_ids = gen_ids[0, inputs["input_ids"].shape[1] :]
        reply = processor.decode(new_ids, skip_special_tokens=True).strip()
        full_response_parts.append(reply)
        messages.append({"role": "assistant", "content": reply})

        tool_code = parse_render_code(reply)
        if not tool_code:
            break

        turn_png = out_dir / f"{tag}_val{sample_idx}_turn{turn}.png"
        res = render_python_code(tool_code, turn_png, timeout=15)
        if res.success and res.image_path:
            last_png = Path(res.image_path)
            with Image.open(last_png) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((1024, 1024))
                images.append(rgb)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"<tool_response>\n{res.to_observation_text()}"},
                        {"type": "image"},
                        {"type": "text", "text": "</tool_response>"},
                    ],
                }
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": f"<tool_response>\n{res.to_observation_text()}\n</tool_response>",
                }
            )

    full_text = "\n".join(full_response_parts)
    final_code = extract_final_code(full_text)
    final_png = out_dir / f"{tag}_val{sample_idx}_final.png"

    if final_code:
        res = render_python_code(final_code, final_png, timeout=15)
        if res.success and res.image_path:
            last_png = Path(res.image_path)
    elif last_png is not None:
        final_png.write_bytes(last_png.read_bytes())

    score_dict = compute_score(
        sample["data_source"],
        full_text,
        sample["reward_model"]["ground_truth"],
        extra_info={"final_image_path": str(last_png)} if last_png else None,
    )
    return {
        "tag": tag,
        "val_idx": sample_idx,
        "chart_type": sample["extra_info"]["chart_type"],
        "turns": len(full_response_parts),
        "final_png": str(last_png) if last_png else None,
        "scores": score_dict,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--tag", required=True, choices=["before", "after"])
    parser.add_argument("--indices", default="0,2")
    parser.add_argument("--out_dir", default="outputs/compare")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_rows = [json.loads(l) for l in Path("data/processed/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    indices = [int(x) for x in args.indices.split(",")]

    print(f"[{args.tag}] Loading {args.model_path} ...")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
    ).eval()

    results = []
    for idx in indices:
        r = run_multiturn_sample(model, processor, val_rows[idx], out_dir, args.tag, idx)
        print(f"[{args.tag}] val#{idx} ({r['chart_type']}): turns={r['turns']} scores={r['scores']} png={r['final_png']}")
        results.append(r)

    (out_dir / f"summary_{args.tag}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
