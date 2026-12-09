"""
attention_toolkit.py — attention extraction/analysis for the custom
LanguageModel, adapted from the hook-based approach in your evaluation
script's analyze_attention(). Recomputes q/k/v inside a forward hook on each
CausalSelfAttention module so we get the exact per-layer, per-head attention
weights without modifying the model's forward() (state_dict stays untouched).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def get_all_layer_attentions(model, token_ids: list[int], device) -> dict[int, torch.Tensor]:
    """Runs one forward pass and captures attention weights [1, n_heads, T, T]
    for every layer via forward hooks on block.attention."""
    layer_attentions: dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_idx):
        def hook(module, inputs, output):
            x_layer = inputs[0]
            B, T, C = x_layer.shape

            q = module.q_proj(x_layer).view(B, T, module.n_heads, module.head_dim).transpose(1, 2)
            k = module.k_proj(x_layer).view(B, T, module.n_heads, module.head_dim).transpose(1, 2)

            scores = (q @ k.transpose(-2, -1)) / (module.head_dim ** 0.5)
            mask = torch.triu(torch.ones(T, T, device=x_layer.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)

            layer_attentions[layer_idx] = attn.detach().cpu()

        return hook

    for layer_idx, block in enumerate(model.blocks):
        hooks.append(block.attention.register_forward_hook(make_hook(layer_idx)))

    x = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    model(x)

    for h in hooks:
        h.remove()

    return layer_attentions


def get_attentions_for_layers(model, tokenizer, prompt: str, layers: list[int], device, max_seq_len: int) -> dict:
    """Convenience wrapper: tokenizes prompt, runs get_all_layer_attentions,
    and returns just the requested layers plus decoded tokens for plotting."""
    token_ids = tokenizer.encode(prompt, out_type=int)[:max_seq_len]
    all_layers = get_all_layer_attentions(model, token_ids, device)
    tokens = [tokenizer.id_to_piece(int(t)) for t in token_ids]

    selected = {li: all_layers[li] for li in layers if li in all_layers}
    return {"tokens": tokens, "layers": selected}  # each value: [1, n_heads, T, T] tensor


def plot_heatmap(attn_matrix: np.ndarray, tokens: list[str], title: str, out_path: str) -> None:
    """attn_matrix: 2D [T, T] (already head-averaged or a single head)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    max_tokens = min(len(tokens), 60)
    attn_matrix = attn_matrix[:max_tokens, :max_tokens]
    tokens = tokens[:max_tokens]

    fig, ax = plt.subplots(figsize=(max(6, len(tokens) * 0.35), max(5, len(tokens) * 0.35)))
    im = ax.imshow(attn_matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticklabels(tokens, fontsize=7)
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def locality_score(attn_matrix: np.ndarray, local_window: int = 3) -> dict:
    """Fraction of each query's attention mass within `local_window` tokens
    (local) vs. outside it (long-range), averaged over query positions."""
    seq = attn_matrix.shape[-1]
    idx = np.arange(seq)
    dist = np.abs(idx[:, None] - idx[None, :])
    local_mask = dist <= local_window

    local_mass = (attn_matrix * local_mask).sum(axis=-1)
    total_mass = attn_matrix.sum(axis=-1) + 1e-12
    local_frac = float((local_mass / total_mass).mean())
    return {"local_frac": local_frac, "long_range_frac": 1.0 - local_frac}


def head_specialization(layer_heads: np.ndarray) -> dict:
    """layer_heads: [n_heads, T, T]. Entropy per head (low = peaky/specialized,
    high = diffuse) — same signal as compute_attention_entropy in your script."""
    eps = 1e-12
    p = layer_heads + eps
    p = p / p.sum(axis=-1, keepdims=True)
    entropy = -(p * np.log(p)).sum(axis=-1).mean(axis=-1)  # -> [n_heads]
    return {
        "head_entropy": entropy.tolist(),
        "most_specialized_head": int(np.argmin(entropy)),
        "most_diffuse_head": int(np.argmax(entropy)),
    }


def mean_attention_distance(layer_heads: np.ndarray) -> list[float]:
    """Same metric as compute_attention_distance in your script: average
    |query_pos - key_pos| weighted by attention, per head."""
    H, Q, K = layer_heads.shape
    qpos = np.arange(Q).reshape(Q, 1)
    kpos = np.arange(K).reshape(1, K)
    dist = np.abs(qpos - kpos).astype(np.float32)
    weighted = (layer_heads * dist).sum(axis=-1)  # [H, Q]
    return weighted.mean(axis=-1).tolist()  # [H]
