"""
check_label_frequency.py — for each template_kind, counts how often each
distinct answer string appears in the training data, to check whether one
label (e.g. the tie-word) dominates as the single most frequent individual
class even though it's the objectively-correct answer only a minority of
the time (this is what would explain a model collapsing to always
predicting it).

Usage:
    python check_label_frequency.py --config config.yaml --model L
"""
from __future__ import annotations

import argparse
from collections import Counter

from common import load_config, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True, help="H or L")
    ap.add_argument("--top_n", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg = cfg["models"][args.model]
    rows = read_jsonl(mcfg["train_file"])

    by_kind: dict[str, Counter] = {}
    for row in rows:
        kind = row.get("template_kind", "unknown")
        by_kind.setdefault(kind, Counter())[row["answer"]] += 1

    for kind, counter in by_kind.items():
        total = sum(counter.values())
        print(f"\n=== {kind} (n={total}) ===")
        for answer, count in counter.most_common(args.top_n):
            print(f"  {answer!r}: {count} ({count/total:.1%})")
        print(f"  ... {len(counter)} distinct answer strings total")


if __name__ == "__main__":
    main()