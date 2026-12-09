"""
debug_predictions.py — prints raw, unfiltered predictions for a handful of
examples per model (pretrained AND finetuned), plus tokenizer eos_id and a
checksum of each checkpoint's weights. Use this to see WHAT the model is
actually generating, rather than just whether it matched.

Usage:
    python debug_predictions.py --config config.yaml --model L --n 8
    python debug_predictions.py --config config.yaml --model H --n 8
"""
from __future__ import annotations

import argparse
import hashlib

import torch

from common import get_device, load_checkpoint, load_config, load_tokenizer, read_jsonl
from evaluate import generate_ids, generate_short_answer, normalize


def state_dict_checksum(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True, help="H or L")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--kind", default=None, help="filter to one template_kind, e.g. two_compare or three_order")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg = cfg["models"][args.model]
    device = get_device()

    tokenizer = load_tokenizer(mcfg["tokenizer"])
    print(f"[{args.model}] tokenizer: {mcfg['tokenizer']}")
    print(f"  vocab_size={tokenizer.vocab_size()}  eos_id={tokenizer.eos_id()}  "
          f"pad_id={tokenizer.pad_id()}  unk_id={tokenizer.unk_id()}  bos_id={tokenizer.bos_id()}")
    if tokenizer.eos_id() < 0:
        print("  !! eos_id is unset (-1) — generation will NOT stop early and will "
              "run the full max_new_tokens every time, which will rarely exact-match "
              "a short answer. This is a likely root cause if accuracy is stuck at 0.")

    test_rows = read_jsonl(mcfg["test_file"])
    if args.kind:
        test_rows = [r for r in test_rows if r.get("template_kind") == args.kind]
        print(f"[{args.model}] filtered to template_kind={args.kind!r}: {len(test_rows)} rows")
    test_rows = test_rows[: args.n]

    finetuned_path = f"{cfg['finetune']['output_dir']}/{args.model}_final.pt"
    for tag, path in [("PRETRAINED", mcfg["pretrained_checkpoint"]), ("FINETUNED", finetuned_path)]:
        print(f"\n=== {tag}: {path} ===")
        model, config, raw_ckpt = load_checkpoint(path, device)
        model.eval()
        print(f"  weight checksum: {state_dict_checksum(model)}"
              f"  (if PRETRAINED and FINETUNED checksums match, finetuning did not change the weights)")
        if "step" in raw_ckpt:
            print(f"  checkpoint step={raw_ckpt.get('step')} epoch={raw_ckpt.get('epoch')}")

        eos_id = tokenizer.eos_id()
        for row in test_rows:
            prefix_ids = tokenizer.encode(row["question"], out_type=int)

            full_generated = generate_ids(model, prefix_ids, cfg["evaluation"]["max_new_tokens"], config["max_seq_len"], device, eos_id)
            raw_continuation_ids = full_generated[len(prefix_ids):]
            raw_prediction = tokenizer.decode(raw_continuation_ids)

            short_continuation_ids = generate_short_answer(model, tokenizer, prefix_ids, cfg["evaluation"]["max_new_tokens"], config["max_seq_len"], device, eos_id)
            short_prediction = tokenizer.decode(short_continuation_ids)
            correct = normalize(short_prediction) == normalize(row["answer"])

            print(f"  id={row.get('id')} kind={row.get('template_kind')}")
            print(f"    question:    {row['question']}")
            print(f"    answer:      {row['answer']!r}")
            print(f"    raw (old):   {raw_prediction!r}  (len={len(raw_continuation_ids)})")
            print(f"    short (new): {short_prediction!r}  (len={len(short_continuation_ids)}, correct={correct})")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()