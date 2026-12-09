"""
evaluate.py — Section 3.1 protocol: pretrained vs. finetuned accuracy (exact
match) on the synthetic test set, qualitative successes/failures, and a
Model H (Telugu) vs Model L (Nepali) comparison.

Usage:
    python evaluate.py --config config.yaml
Writes:
    outputs/evaluation_report.json
    outputs/evaluation_report.md
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch

from common import get_device, load_checkpoint, load_config, load_tokenizer, read_jsonl, set_seed


def normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    # strip trailing sentence-final punctuation across scripts: Latin '.', '!', '?', ',',
    # and Devanagari danda '।' / double danda '॥' (which the model may legitimately
    # produce right after a short answer, e.g. "होइन।" for target "होइन").
    text = re.sub(r"[.\!\?,।॥\s]+$", "", text)
    return text


@torch.no_grad()
def generate_ids(model, prefix_ids: list[int], max_new_tokens: int, max_seq_len: int, device, eos_id: int) -> list[int]:
    """Greedy decoding, matching your evaluation script's generate_ids, with
    an early stop once eos is produced. Kept for reference / any use case
    where eos_id IS reliably set; evaluate_checkpoint below uses
    generate_short_answer instead, since eos_id is -1 (unset) for at least
    the Nepali tokenizer."""
    ids = list(prefix_ids)
    for _ in range(max_new_tokens):
        context = ids[-max_seq_len:]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        logits, _ = model(x)
        next_id = torch.argmax(logits[0, -1, :]).item()
        ids.append(next_id)
        if eos_id is not None and eos_id >= 0 and next_id == eos_id:
            break
    return ids


_SENTENCE_PUNCT = {"।", ".", "?", "!", ",", "।\u200c"}


@torch.no_grad()
def generate_short_answer(model, tokenizer, prefix_ids: list[int], max_new_tokens: int, max_seq_len: int, device, eos_id: int) -> list[int]:
    """Greedy decoding with a word/punctuation-boundary stop, for datasets
    like this one where answers are always a single short word (an entity
    name, or hो/होइन) and the tokenizer has no usable eos_id (-1).

    Stops as soon as:
      - eos_id is produced (if eos_id is actually set), or
      - a second SentencePiece word-start token ('▁'-prefixed) appears
        (i.e. generation has moved on to a second word — we stop BEFORE
        appending it, keeping only the first word's subword pieces), or
      - a sentence-final punctuation piece is produced after at least one
        word-start token has already appeared, or
      - max_new_tokens is exhausted (fallback, same as before).
    """
    ids = list(prefix_ids)
    generated: list[int] = []
    seen_word_start = False

    for _ in range(max_new_tokens):
        context = ids[-max_seq_len:]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        logits, _ = model(x)
        next_id = torch.argmax(logits[0, -1, :]).item()

        if eos_id is not None and eos_id >= 0 and next_id == eos_id:
            break

        piece = tokenizer.id_to_piece(next_id)
        is_word_start = piece.startswith("\u2581")  # SentencePiece '▁'

        if is_word_start:
            if seen_word_start:
                break  # start of a second word: stop, don't consume it
            seen_word_start = True

        ids.append(next_id)
        generated.append(next_id)

        if piece.strip("\u2581") in _SENTENCE_PUNCT and seen_word_start:
            break

    return generated


def evaluate_checkpoint(checkpoint_path: str, tokenizer, test_rows: list[dict], max_new_tokens: int, device) -> dict:
    model, config, _ = load_checkpoint(checkpoint_path, device)
    model.eval()

    eos_id = tokenizer.eos_id()
    results = []
    correct = 0

    for row in test_rows:
        prefix_ids = tokenizer.encode(row["question"], out_type=int)
        continuation_ids = generate_short_answer(model, tokenizer, prefix_ids, max_new_tokens, config["max_seq_len"], device, eos_id)
        prediction = tokenizer.decode(continuation_ids)

        is_correct = normalize(prediction) == normalize(row["answer"])
        correct += int(is_correct)
        results.append({
            "id": row.get("id"),
            "template_kind": row.get("template_kind"),
            "attribute": row.get("attribute"),
            "question": row["question"],
            "answer": row["answer"],
            "prediction": prediction,
            "correct": is_correct,
        })

    accuracy = correct / len(test_rows) if test_rows else 0.0

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"accuracy_exact_match": accuracy, "n": len(test_rows), "examples": results}


def accuracy_by_template_kind(results: list[dict]) -> dict:
    """Stratified accuracy — useful here since the synthetic set labels each
    example's reasoning type (transitive / two_compare / two_yesno / ...),
    so H vs L or pretrained vs finetuned can be compared per reasoning type,
    not just in aggregate."""
    by_kind: dict[str, list[bool]] = {}
    for r in results:
        kind = r.get("template_kind") or "unknown"
        by_kind.setdefault(kind, []).append(r["correct"])

    return {
        kind: {"accuracy": sum(flags) / len(flags), "n": len(flags)}
        for kind, flags in by_kind.items()
    }


def pick_qualitative(results: list[dict], n: int, seed: int) -> dict:
    rng = random.Random(seed)
    successes = [r for r in results if r["correct"]]
    failures = [r for r in results if not r["correct"]]
    return {
        "successes": rng.sample(successes, min(n, len(successes))),
        "failures": rng.sample(failures, min(n, len(failures))),
    }


def run(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    ecfg = cfg["evaluation"]
    device = get_device()

    report = {}
    for model_key, mcfg in cfg["models"].items():
        print(f"== {mcfg['label']} ==")
        tokenizer = load_tokenizer(mcfg["tokenizer"])
        test_rows = read_jsonl(mcfg["test_file"])

        print(f"[{model_key}] pretrained")
        pre = evaluate_checkpoint(mcfg["pretrained_checkpoint"], tokenizer, test_rows, ecfg["max_new_tokens"], device)

        finetuned_path = f"{cfg['finetune']['output_dir']}/{model_key}_final.pt"
        print(f"[{model_key}] finetuned ({finetuned_path})")
        fin = evaluate_checkpoint(finetuned_path, tokenizer, test_rows, ecfg["max_new_tokens"], device)

        qual = pick_qualitative(fin["examples"], ecfg["num_qualitative_examples"], cfg["seed"])

        report[model_key] = {
            "label": mcfg["label"],
            "language": mcfg["language"],
            "pretrained_accuracy": pre["accuracy_exact_match"],
            "finetuned_accuracy": fin["accuracy_exact_match"],
            "delta": fin["accuracy_exact_match"] - pre["accuracy_exact_match"],
            "n_test": pre["n"],
            "pretrained_by_template_kind": accuracy_by_template_kind(pre["examples"]),
            "finetuned_by_template_kind": accuracy_by_template_kind(fin["examples"]),
            "qualitative_successes": qual["successes"],
            "qualitative_failures": qual["failures"],
        }

    if "H" in report and "L" in report:
        report["H_vs_L"] = {
            "pretrained_gap_H_minus_L": report["H"]["pretrained_accuracy"] - report["L"]["pretrained_accuracy"],
            "finetuned_gap_H_minus_L": report["H"]["finetuned_accuracy"] - report["L"]["finetuned_accuracy"],
        }

    return report


def to_markdown(report: dict) -> str:
    lines = ["# Evaluation Report\n", "## Pretrained vs. Finetuned Accuracy (exact match)\n"]
    lines.append("| Model | Language | Pretrained | Finetuned | Delta | N |")
    lines.append("|---|---|---|---|---|---|")
    for key, m in report.items():
        if key == "H_vs_L":
            continue
        lines.append(
            f"| {m['label']} | {m['language']} | {m['pretrained_accuracy']:.3f} | "
            f"{m['finetuned_accuracy']:.3f} | {m['delta']:+.3f} | {m['n_test']} |"
        )

    if "H_vs_L" in report:
        g = report["H_vs_L"]
        lines.append("\n## Model H (Telugu) vs Model L (Nepali)\n")
        lines.append(f"- Pretrained gap (H − L): **{g['pretrained_gap_H_minus_L']:+.3f}**")
        lines.append(f"- Finetuned gap (H − L): **{g['finetuned_gap_H_minus_L']:+.3f}**")

    lines.append("\n## Accuracy by reasoning type (template_kind)\n")
    all_kinds = sorted({
        kind
        for key, m in report.items() if key != "H_vs_L"
        for kind in m["finetuned_by_template_kind"]
    })
    lines.append("| Model | " + " | ".join(f"{k} (pre → fin)" for k in all_kinds) + " |")
    lines.append("|---|" + "---|" * len(all_kinds))
    for key, m in report.items():
        if key == "H_vs_L":
            continue
        cells = []
        for k in all_kinds:
            pre_k = m["pretrained_by_template_kind"].get(k)
            fin_k = m["finetuned_by_template_kind"].get(k)
            if pre_k and fin_k:
                cells.append(f"{pre_k['accuracy']:.2f} → {fin_k['accuracy']:.2f} (n={fin_k['n']})")
            else:
                cells.append("—")
        lines.append(f"| {m['label']} | " + " | ".join(cells) + " |")

    lines.append("\n## Qualitative Examples (finetuned models)\n")
    for key, m in report.items():
        if key == "H_vs_L":
            continue
        lines.append(f"### {m['label']}\n")
        lines.append("**Successes**")
        for ex in m["qualitative_successes"]:
            lines.append(f"- [{ex.get('template_kind')}] `{ex['question']}` → predicted `{ex['prediction']}` (answer `{ex['answer']}`)")
        lines.append("\n**Failures**")
        for ex in m["qualitative_failures"]:
            lines.append(f"- [{ex.get('template_kind')}] `{ex['question']}` → predicted `{ex['prediction']}` (answer `{ex['answer']}`)")
        lines.append("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    report = run(cfg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(out_dir / "evaluation_report.md", "w", encoding="utf-8") as f:
        f.write(to_markdown(report))

    print(f"Wrote {out_dir/'evaluation_report.json'} and {out_dir/'evaluation_report.md'}")


if __name__ == "__main__":
    main()
