import os
import time
import traceback
from datetime import timedelta
from contextlib import nullcontext

os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import IterableDataset, DataLoader

import pandas as pd
import sentencepiece as spm


# ============================================================
# CONFIG
# ============================================================

DATA_FILE = "train.csv"
TOKENIZER_FILE = "bpe_7000.model"
LOSS_LOG_FILE = "nepali_no_pos_loss.csv"
MAX_SEQ_LEN = 256
D_MODEL = 448
N_HEADS = 7
N_LAYERS = 8
DROPOUT = 0.1

BATCH_SIZE = 2
GRAD_ACCUMULATION = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01

CHUNK_SIZE = 10000
LOG_EVERY = 100
SAVE_EVERY = 5000
VAL_EVERY = 1000
VAL_STEPS = 50

# ------------------------------------------------------------
# ABLATION SWITCH
# ------------------------------------------------------------
# This is the only architectural change vs. the standard model:
# the token stream is fed to the transformer with NO positional
# signal at all. Every position sees the same token embedding it
# would see at any other position, so self-attention has no way
# to tell "token 3 of the sequence" apart from "token 200 of the
# sequence" except via whatever it can infer from the tokens
# themselves. This is expected to hurt anything that depends on
# word order (syntax, agreement, coherent multi-sentence structure)
# while leaving local co-occurrence statistics roughly intact.
USE_POSITIONAL_EMBEDDING = False

# Removing/adding the positional embedding table changes the
# state_dict, so this ablation cannot resume from a checkpoint
# trained with positional embeddings -> always start fresh.
RESUME_CHECKPOINT = None

# Separate checkpoint directory so this run never collides with,
# or overwrites, your standard model's checkpoints.
CHECKPOINT_DIR = "checkpoints_nepali_no_pos"

NUM_GPUS = 4
MASTER_ADDR = "127.0.0.1"
MASTER_PORT = "29502"  # different port so this can run alongside the main job

# Train to the same step budget as the standard model so the two
# are comparable at the same amount of optimizer updates / tokens seen.
MAX_STEPS = 30600



# ============================================================
# MODEL
# ============================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class LanguageModel(nn.Module):
    """
    Same as the standard model, except the positional embedding table
    is entirely optional. When use_positional_embedding=False, no
    position information is added anywhere in the forward pass -
    the model only ever sees token identities, never token order.
    """

    def __init__(self, vocab_size, max_seq_len, d_model, n_heads, n_layers,
                 dropout, pad_id, use_positional_embedding=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_positional_embedding = use_positional_embedding

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        if self.use_positional_embedding:
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
        else:
            self.position_embedding = None

        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        if T > self.max_seq_len:
            raise ValueError(f"Sequence length {T} > max_seq_len {self.max_seq_len}")

        x = self.token_embedding(input_ids)

        if self.use_positional_embedding:
            positions = torch.arange(T, device=input_ids.device)
            x = x + self.position_embedding(positions)
        # else: no positional signal is added at all - every timestep's
        # input to the first block is purely a function of its own token id.

        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss


import csv
# ============================================================
# DATASET  (packed - no per-sentence padding)
# ============================================================
# Unchanged from the standard model's training script - the ablation
# is purely architectural, so data handling must stay identical to
# keep the comparison fair.

class nepaliDataset(IterableDataset):
    def __init__(self, csv_file, tokenizer_file, max_seq_len, chunk_size, rank, world_size):
        super().__init__()
        self.csv_file = csv_file
        self.tokenizer_file = tokenizer_file
        self.max_seq_len = max_seq_len
        self.chunk_size = chunk_size
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        tokenizer = spm.SentencePieceProcessor()
        tokenizer.load(self.tokenizer_file)

        eos_id = tokenizer.eos_id()
        if eos_id < 0:
            eos_id = None

        block_len = self.max_seq_len + 1
        buffer = []
        global_index = 0

        with open(
            self.csv_file,
            "r",
            encoding="utf-8",
            errors="replace",
            newline=""
        ) as f:

            reader = csv.reader(
                f,
                quotechar='"',
                doublequote=True
            )

            # Skip header: sentence,sourcee
            next(reader, None)

            while True:
                try:
                    row = next(reader)
                except csv.Error:
                    global_index += 1
                    continue
                except StopIteration:
                    break

                if len(row) < 1:
                    continue

                sentence = row[0]

                idx = global_index
                global_index += 1

                if idx % self.world_size != self.rank:
                    continue

                if not sentence:
                    continue

                sentence = str(sentence).strip()

                if not sentence:
                    continue

                try:
                    tokens = tokenizer.encode(
                        sentence,
                        out_type=int
                    )
                except Exception:
                    continue

                if not tokens:
                    continue

                buffer.extend(tokens)

                if eos_id is not None:
                    buffer.append(eos_id)

                while len(buffer) >= block_len:
                    chunk = buffer[:block_len]
                    buffer = buffer[block_len:]

                    yield (
                        torch.tensor(
                            chunk[:-1],
                            dtype=torch.long
                        ),
                        torch.tensor(
                            chunk[1:],
                            dtype=torch.long
                        )
                    )        # Leftover tokens (< block_len) at the very end of the dataset don't
        # form a full block - drop them. With 500M+ tokens this is a
        # negligible fraction and not worth reintroducing padding for.


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(model, loader, device, steps):
    model.eval()
    total_loss = 0.0
    data_iter = iter(loader)
    for _ in range(steps):
        try:
            input_ids, targets = next(data_iter)
        except StopIteration:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        _, loss = model(input_ids, targets)
        total_loss += loss.item()
    model.train()
    return total_loss / max(1, steps)


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(model, optimizer, scheduler, epoch, step, loss, val_loss, total_tokens):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    path = os.path.join(CHECKPOINT_DIR, f"nepali_no_pos_step_{step}.pt")

    state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()

    checkpoint = {
        "model_state_dict": state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
        "loss": loss,
        "val_loss": val_loss,
        "total_tokens": total_tokens,

        # Model configuration
        "config": {
            "vocab_size": state_dict["token_embedding.weight"].shape[0],
            "max_seq_len": MAX_SEQ_LEN,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "n_layers": N_LAYERS,
            "dropout": DROPOUT,
            "batch_size": BATCH_SIZE,
            "grad_accumulation": GRAD_ACCUMULATION,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_steps": MAX_STEPS,
            "use_positional_embedding": USE_POSITIONAL_EMBEDDING,
        }
    }

    torch.save(checkpoint, path)

    print(f"Checkpoint saved: {path}", flush=True)

# ============================================================
# DDP SETUP / TEARDOWN
# ============================================================

def setup_ddp(rank, world_size):
    os.environ["MASTER_ADDR"] = MASTER_ADDR
    os.environ["MASTER_PORT"] = MASTER_PORT
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=2)
    )


def get_global_loss(local_loss, device, world_size):
    t = torch.tensor([local_loss], dtype=torch.float32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / world_size).item()

def log_loss(step, loss, tokens):
    file_exists = os.path.isfile(LOSS_LOG_FILE)

    with open(LOSS_LOG_FILE, "a") as f:
        if not file_exists:
            f.write("step,loss,tokens\n")
        f.write(f"{step},{loss:.6f},{tokens}\n")

# ============================================================
# TRAIN
# ============================================================

def train(rank, world_size):
    setup_ddp(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    try:
        tokenizer = spm.SentencePieceProcessor()
        tokenizer.load(TOKENIZER_FILE)
        vocab_size = tokenizer.get_piece_size()
        embedding_pad_id = tokenizer.pad_id() if tokenizer.pad_id() >= 0 else None

        model = LanguageModel(
            vocab_size=vocab_size, max_seq_len=MAX_SEQ_LEN, d_model=D_MODEL,
            n_heads=N_HEADS, n_layers=N_LAYERS, dropout=DROPOUT, pad_id=embedding_pad_id,
            use_positional_embedding=USE_POSITIONAL_EMBEDDING,
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        if rank == 0:
            print(f"\n[ABLATION] use_positional_embedding = {USE_POSITIONAL_EMBEDDING}", flush=True)
            print(f"Model parameters: {total_params:,} total "
                  f"({total_params / 1e6:.2f}M) | "
                  f"{trainable_params:,} trainable\n", flush=True)

        model = DDP(model, device_ids=[rank], output_device=rank,
                     find_unused_parameters=False, broadcast_buffers=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_STEPS)

        global_step = 0
        total_tokens = 0
        epoch = 0
        val_loss = 0.0

        if RESUME_CHECKPOINT and os.path.isfile(RESUME_CHECKPOINT):
            ckpt = torch.load(RESUME_CHECKPOINT, map_location=device)
            model.module.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            global_step = ckpt.get("step", 0)
            total_tokens = ckpt.get("total_tokens", 0)
            epoch = ckpt.get("epoch", 0)
            if rank == 0:
                print(f"Resumed from {RESUME_CHECKPOINT} at step {global_step}", flush=True)
        else:
            if rank == 0:
                print("Starting ablation run from scratch (fresh init, no resume).", flush=True)

        dataset = nepaliDataset(DATA_FILE, TOKENIZER_FILE, MAX_SEQ_LEN, CHUNK_SIZE, rank, world_size)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(
            nepaliDataset("heldout.csv", TOKENIZER_FILE, MAX_SEQ_LEN, CHUNK_SIZE, rank, world_size),
            batch_size=BATCH_SIZE, num_workers=0, pin_memory=True, drop_last=True
        )

        if rank == 0:
            print(f"\nMax steps: {MAX_STEPS} | starting from step {global_step}\n", flush=True)

        dist.barrier()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        start_time = time.time()
        data_iter = iter(loader)
        last_saved_step = -1  # avoid writing the same step twice

        while global_step < MAX_STEPS:
            accumulation_loss = 0.0
            reached_end = False

            for micro_step in range(GRAD_ACCUMULATION):
                try:
                    input_ids, targets = next(data_iter)
                except StopIteration:
                    reached_end = True
                    break

                input_ids = input_ids.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                sync_ctx = nullcontext() if micro_step == GRAD_ACCUMULATION - 1 else model.no_sync()
                with sync_ctx:
                    _, loss = model(input_ids, targets)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Rank {rank}: non-finite loss at step {global_step}: {loss.item()}")
                    (loss / GRAD_ACCUMULATION).backward()

                accumulation_loss += loss.detach().item()

            end_tensor = torch.tensor([1 if reached_end else 0], device=device, dtype=torch.int)
            dist.all_reduce(end_tensor, op=dist.ReduceOp.MAX)
            if end_tensor.item() == 1:
                optimizer.zero_grad(set_to_none=True)
                if rank == 0:
                    print("Dataset exhausted on at least one rank. Stopping all ranks.", flush=True)
                break

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            average_local_loss = accumulation_loss / GRAD_ACCUMULATION
            total_tokens += BATCH_SIZE * MAX_SEQ_LEN * world_size * GRAD_ACCUMULATION

            if global_step % VAL_EVERY == 0:
                val_loss = validate(model, val_loader, device, VAL_STEPS)
                val_tensor = torch.tensor([val_loss], device=device)
                dist.all_reduce(val_tensor, op=dist.ReduceOp.SUM)
                val_loss = (val_tensor / world_size).item()

            if global_step % LOG_EVERY == 0:
                global_loss = get_global_loss(average_local_loss, device, world_size)
                if rank == 0:
                    elapsed = time.time() - start_time
                    tps = total_tokens / max(elapsed, 1.0)
                    print(f"Step {global_step} | Loss {global_loss:.4f} | "
                          f"Tokens {total_tokens:,} | Tok/s {tps:,.0f}", flush=True)
                    log_loss(global_step, global_loss, total_tokens)
            if global_step % SAVE_EVERY == 0:
                dist.barrier()
                if rank == 0:
                    save_checkpoint(model, optimizer, scheduler, epoch, global_step, average_local_loss, val_loss, total_tokens)
                    last_saved_step = global_step
                dist.barrier()

        # Final checkpoint - only if we haven't already saved at this exact step
        dist.barrier()
        if rank == 0 and global_step != last_saved_step:
            save_checkpoint(
                model, optimizer, scheduler, epoch, global_step,
                average_local_loss if "average_local_loss" in locals() else 0.0,
                val_loss, total_tokens,
            )
        dist.barrier()

        if rank == 0:
            print(f"Training finished at step {global_step}.", flush=True)

    except Exception:
        print(f"Rank {rank}: exception during training:\n{traceback.format_exc()}", flush=True)
        raise

    finally:
        # This ALWAYS runs, even if an exception was raised above,
        # so we never leak the process group / hit the SIGTERM problem again.
        if dist.is_initialized():
            dist.destroy_process_group()
        print(f"Rank {rank}: process group destroyed, exiting cleanly.", flush=True)


# ============================================================
# MAIN
# ============================================================

def main():
    available_gpus = torch.cuda.device_count()
    print(f"Found {available_gpus} GPUs.", flush=True)
    if available_gpus < NUM_GPUS:
        raise RuntimeError(f"Need {NUM_GPUS} GPUs, but only {available_gpus} available.")
    mp.spawn(train, args=(NUM_GPUS,), nprocs=NUM_GPUS, join=True)


if __name__ == "__main__":
    main()