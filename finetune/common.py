"""
common.py — shared helpers for the custom .pt / SentencePiece pipeline.

Checkpoint format (matches your existing checkpoints, e.g.
checkpoints/nepali_step_30600.pt):
    {
      "config": {vocab_size, max_seq_len, d_model, n_heads, n_layers, dropout, ...},
      "model_state_dict": {...},
      # finetune.py additionally writes, for resuming:
      "optimizer_state_dict": {...},
      "scheduler_state_dict": {...},
      "step": int,
      "epoch": int,
    }
Any code (yours or this pipeline's) that only reads "config" and
"model_state_dict" keeps working unchanged — the extra keys are additive.
"""
from __future__ import annotations

import glob
import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import sentencepiece as spm
import yaml

from model import LanguageModel


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def load_checkpoint(checkpoint_path: str, device: torch.device):
    """Load a .pt checkpoint into a LanguageModel. Mirrors your load_model():
    builds the model from checkpoint['config'], strips 'module.' prefixes
    (in case it was saved from a DataParallel/DDP-wrapped model), and loads
    strict=True so any architecture mismatch fails loudly rather than
    silently loading a partial model."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]

    model = LanguageModel(
        vocab_size=config["vocab_size"],
        max_seq_len=config["max_seq_len"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        pad_id=None,
    )

    state_dict = checkpoint["model_state_dict"]
    cleaned = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=True)
    model.to(device)

    return model, config, checkpoint


def save_checkpoint(
    path: str,
    model,
    config: dict,
    optimizer=None,
    scheduler=None,
    step: int = 0,
    epoch: int = 0,
) -> None:
    """Save in the SAME format as pretraining ('config' + 'model_state_dict'),
    with optimizer/scheduler/step added so training can resume exactly."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config,
        "model_state_dict": model.state_dict(),
        "step": step,
        "epoch": epoch,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, path)


def find_latest_finetune_checkpoint(output_dir: str, model_key: str) -> Optional[str]:
    """Looks for '{output_dir}/{model_key}_step_*.pt' and returns the
    highest-step one, for --resume."""
    pattern = os.path.join(output_dir, f"{model_key}_step_*.pt")
    candidates = glob.glob(pattern)
    if not candidates:
        return None

    def step_of(p):
        try:
            return int(Path(p).stem.split("_step_")[-1])
        except ValueError:
            return -1

    candidates.sort(key=step_of)
    return candidates[-1]


# ---------------------------------------------------------------------------
# Tokenizer (SentencePiece)
# ---------------------------------------------------------------------------

def load_tokenizer(path: str) -> spm.SentencePieceProcessor:
    tokenizer = spm.SentencePieceProcessor()
    if not tokenizer.load(path):
        raise RuntimeError(f"Could not load SentencePiece tokenizer: {path}")
    return tokenizer


def pad_id_of(tokenizer: spm.SentencePieceProcessor) -> int:
    """SentencePiece returns -1 for pad_id()/unk_id() etc. when unset.
    Fall back sensibly so padding never collides with a real token id you
    care about: pad_id -> eos_id -> unk_id -> 0."""
    for candidate in (tokenizer.pad_id(), tokenizer.eos_id(), tokenizer.unk_id()):
        if candidate is not None and candidate >= 0:
            return candidate
    return 0


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dump_hyperparameters(cfg: dict, model_key: str, extra: Optional[dict] = None) -> Path:
    """Write the exact hyperparameters used for this finetuning run — the
    protocol requires every finetuned checkpoint to be self-documenting."""
    mcfg = cfg["models"][model_key]
    out_dir = Path(cfg["finetune"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "model": mcfg["label"],
        "language": mcfg["language"],
        "pretrained_checkpoint": mcfg["pretrained_checkpoint"],
        "tokenizer": mcfg["tokenizer"] + " (fixed — loaded once, never retrained or resized)",
        "hyperparameters": cfg["finetune"],
        "seed": cfg["seed"],
    }
    if extra:
        record.update(extra)

    path = out_dir / f"{model_key}_hyperparameters.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return path
