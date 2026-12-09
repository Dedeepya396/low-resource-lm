"""
finetune.py — Section 3.1 protocol, for the custom LanguageModel / SentencePiece
setup (Model H = Telugu, Model L = Nepali).

For the chosen model:
  1. Load its own pretrained .pt checkpoint (config + model_state_dict) — never
     a different model's checkpoint, never a from-scratch init.
  2. Load its SentencePiece tokenizer and never touch it again (no retraining,
     no vocab resizing) — enforced with a vocab-size assertion against the
     checkpoint's config["vocab_size"].
  3. Finetune with a plain AdamW + warmup/cosine loop, computing loss only on
     the target span of each example (prompt tokens are masked with -100,
     exactly like your model's built-in ignore_index=-100).
  4. Save checkpoints in the SAME {"config", "model_state_dict"} format as
     pretraining, with optimizer/scheduler/step added so runs can resume.
  5. Dump exact hyperparameters used.

Usage:
    python finetune.py --config config.yaml --model H
    python finetune.py --config config.yaml --model L
    python finetune.py --config config.yaml --model all
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from common import (
    dump_hyperparameters,
    find_latest_finetune_checkpoint,
    get_device,
    load_checkpoint,
    load_config,
    load_tokenizer,
    pad_id_of,
    read_jsonl,
    save_checkpoint,
    set_seed,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_examples(path: str, tokenizer, max_seq_len: int) -> list[dict]:
    """Each row is a synthetic reasoning example, e.g.:
        {"question": "...", "answer": "...", "template_kind": "transitive", ...}
    Builds (x, y) for next-token prediction: x = seq[:-1], y = seq[1:], with
    y positions inside the prompt masked to -100 so loss is computed only on
    the answer span (same convention as the model's ignore_index=-100).
    Only "question" and "answer" are used for training; the other metadata
    fields (template_kind, attribute, entities, reasoning, ...) are ignored
    here but used for the stratified breakdown in evaluate.py."""
    rows = read_jsonl(path)
    eos_id = tokenizer.eos_id()

    examples = []
    for row in rows:
        input_ids = tokenizer.encode(row["question"], out_type=int)
        target_ids = tokenizer.encode(row["answer"], out_type=int)
        if eos_id is not None and eos_id >= 0:
            target_ids = target_ids + [eos_id]

        full = input_ids + target_ids
        if len(full) > max_seq_len + 1:
            # truncate from the left of the *prompt* only, keep the full target
            overflow = len(full) - (max_seq_len + 1)
            if overflow >= len(input_ids):
                continue  # target alone is already too long; skip example
            input_ids = input_ids[overflow:]
            full = input_ids + target_ids

        x = full[:-1]
        y = full[1:]
        prompt_len_in_y = max(len(input_ids) - 1, 0)  # y indices before this are prompt-only
        y = [-100] * prompt_len_in_y + y[prompt_len_in_y:]

        examples.append({"x": x, "y": y})

    return examples


def collate(batch: list[dict], pad_id: int, device: torch.device):
    max_len = max(len(ex["x"]) for ex in batch)
    bs = len(batch)

    x = torch.full((bs, max_len), pad_id, dtype=torch.long)
    y = torch.full((bs, max_len), -100, dtype=torch.long)

    for i, ex in enumerate(batch):
        L = len(ex["x"])
        x[i, :L] = torch.tensor(ex["x"], dtype=torch.long)
        y[i, :L] = torch.tensor(ex["y"], dtype=torch.long)

    return x.to(device), y.to(device)


def make_batches(examples: list[dict], batch_size: int, shuffle: bool):
    idx = list(range(len(examples)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), batch_size):
        chunk_idx = idx[i : i + batch_size]
        yield [examples[j] for j in chunk_idx]


# ---------------------------------------------------------------------------
# LR schedule: linear warmup, cosine decay
# ---------------------------------------------------------------------------

def make_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def finetune_one(cfg: dict, model_key: str, fresh: bool = False) -> None:
    set_seed(cfg["seed"])
    device = get_device()
    mcfg = cfg["models"][model_key]
    fcfg = cfg["finetune"]
    out_dir = fcfg["output_dir"]

    print(f"[{model_key}] loading pretrained checkpoint: {mcfg['pretrained_checkpoint']}")
    model, config, _ = load_checkpoint(mcfg["pretrained_checkpoint"], device)

    tokenizer = load_tokenizer(mcfg["tokenizer"])
    assert tokenizer.vocab_size() == config["vocab_size"], (
        f"[{model_key}] tokenizer vocab_size={tokenizer.vocab_size()} != "
        f"checkpoint config vocab_size={config['vocab_size']}. "
        "Tokenizer must stay fixed and must match the checkpoint it came with."
    )
    pad_id = pad_id_of(tokenizer)

    max_seq_len = fcfg["max_seq_len_override"] or config["max_seq_len"]
    train_examples = build_examples(mcfg["train_file"], tokenizer, max_seq_len)
    print(f"[{model_key}] {len(train_examples)} training examples")

    optimizer = AdamW(model.parameters(), lr=fcfg["learning_rate"], weight_decay=fcfg["weight_decay"])

    steps_per_epoch = math.ceil(len(train_examples) / (fcfg["batch_size"] * fcfg["grad_accum_steps"]))
    total_steps = steps_per_epoch * fcfg["num_epochs"]
    warmup_steps = max(1, int(total_steps * fcfg["warmup_ratio"]))
    scheduler = make_scheduler(optimizer, warmup_steps, total_steps)

    global_step = 0
    start_epoch = 0

    if fcfg.get("resume", True) and not fresh:
        latest = find_latest_finetune_checkpoint(out_dir, model_key)
        if latest:
            print(f"[{model_key}] resuming from {latest}")
            ckpt = torch.load(latest, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            global_step = ckpt.get("step", 0)
            start_epoch = ckpt.get("epoch", 0)

            if start_epoch >= fcfg["num_epochs"]:
                print(
                    f"[{model_key}] !! resumed checkpoint is already at epoch "
                    f"{start_epoch}/{fcfg['num_epochs']} — training will NOT run, "
                    f"and finetune.py will just re-save these same weights as "
                    f"'{model_key}_final.pt'. If you changed the training data "
                    f"(e.g. regenerated it) and want to actually retrain, delete "
                    f"'{out_dir}/{model_key}_step_*.pt' and '{out_dir}/{model_key}_final.pt' "
                    f"first, or pass --fresh to this script."
                )

    model.train()
    for epoch in range(start_epoch, fcfg["num_epochs"]):
        optimizer.zero_grad()
        accum = 0
        for batch_i, batch in enumerate(make_batches(train_examples, fcfg["batch_size"], shuffle=True)):
            x, y = collate(batch, pad_id, device)
            _, loss = model(x, y)
            (loss / fcfg["grad_accum_steps"]).backward()
            accum += 1

            if accum == fcfg["grad_accum_steps"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), fcfg["grad_clip_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum = 0
                global_step += 1

                if global_step % fcfg["log_every_steps"] == 0:
                    lr = scheduler.get_last_lr()[0]
                    print(f"[{model_key}] epoch {epoch} step {global_step}/{total_steps} loss {loss.item():.4f} lr {lr:.2e}")

                if global_step % fcfg["save_every_steps"] == 0:
                    path = f"{out_dir}/{model_key}_step_{global_step}.pt"
                    save_checkpoint(path, model, config, optimizer, scheduler, global_step, epoch)

        # always checkpoint at epoch boundary too
        path = f"{out_dir}/{model_key}_step_{global_step}.pt"
        save_checkpoint(path, model, config, optimizer, scheduler, global_step, epoch + 1)
        print(f"[{model_key}] epoch {epoch} complete, saved {path}")

    # final checkpoint: this is what evaluate.py / attention_analysis.py load
    final_path = f"{out_dir}/{model_key}_final.pt"
    save_checkpoint(final_path, model, config, optimizer, scheduler, global_step, fcfg["num_epochs"])
    print(f"[{model_key}] finetuning complete. final checkpoint: {final_path}")

    hp_path = dump_hyperparameters(cfg, model_key, extra={"final_checkpoint": final_path, "total_steps": total_steps})
    print(f"[{model_key}] hyperparameters logged to {hp_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default="all", help="H, L, or all")
    ap.add_argument("--fresh", action="store_true",
                     help="ignore any existing checkpoint under output_dir and start finetuning "
                          "from the pretrained checkpoint again (use this after changing the "
                          "training data, e.g. after regenerating a fixed dataset)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_keys = list(cfg["models"].keys()) if args.model == "all" else [args.model]

    for model_key in model_keys:
        finetune_one(cfg, model_key, fresh=args.fresh)


if __name__ == "__main__":
    main()