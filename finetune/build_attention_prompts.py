"""
build_attention_prompts.py — pulls a sample of comparative-reasoning
questions straight out of your synthetic dataset (test split) and writes
them in the {"id", "prompt"} format attention_analysis.py expects.

By default takes up to N examples per template_kind (transitive, two_compare,
two_yesno, ...) so the attention analysis covers each reasoning type, not
just whichever kind happens to be most common.

Usage:
    python build_attention_prompts.py --config config.yaml --model L --per_kind 5
    python build_attention_prompts.py --config config.yaml --model all --per_kind 5
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from common import load_config, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default="all", help="H, L, or all — which model's test_file to pull from")
    ap.add_argument("--per_kind", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    rng = random.Random(args.seed)
    model_keys = list(cfg["models"].keys()) if args.model == "all" else [args.model]

    out_path = Path(cfg["attention_analysis"]["prompt_set_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = []
    for model_key in model_keys:
        mcfg = cfg["models"][model_key]
        rows = read_jsonl(mcfg["test_file"])

        by_kind: dict[str, list[dict]] = {}
        for row in rows:
            by_kind.setdefault(row.get("template_kind", "unknown"), []).append(row)

        for kind, kind_rows in by_kind.items():
            sample = rng.sample(kind_rows, min(args.per_kind, len(kind_rows)))
            for row in sample:
                written.append({
                    "id": f"{model_key}_{row['id']}",
                    "prompt": row["question"],
                    "template_kind": kind,
                    "language": mcfg["language"],
                })

    with open(out_path, "w", encoding="utf-8") as f:
        for row in written:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(written)} prompts to {out_path}")


if __name__ == "__main__":
    main()
