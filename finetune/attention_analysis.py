"""
attention_analysis.py — Section 3.2 protocol: post-finetune attention analysis.

For Model H (Telugu) and Model L (Nepali), compares pretrained vs. finetuned
attention heatmaps for at least one early and one late layer, on
comparative-reasoning prompts, and reports whether finetuning shifted
local-vs-long-range attention or head specialization.

Usage:
    python attention_analysis.py --config config.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import get_device, load_checkpoint, load_config, load_tokenizer, read_jsonl
from attention_toolkit import (
    get_attentions_for_layers,
    head_specialization,
    locality_score,
    mean_attention_distance,
    plot_heatmap,
)


def pick_layers(n_layers: int, spec) -> list[int]:
    if spec == "auto":
        return sorted({0, n_layers - 1})
    return list(spec)


def analyze_checkpoint(checkpoint_path, tokenizer, prompt_rows, layers_spec, heads_to_plot, out_dir, tag, device):
    model, config, _ = load_checkpoint(checkpoint_path, device)
    model.eval()
    n_layers = config["n_layers"]
    layers = pick_layers(n_layers, layers_spec)

    per_prompt = {}
    for row in prompt_rows:
        pid = row.get("id", row["prompt"][:30])
        result = get_attentions_for_layers(model, tokenizer, row["prompt"], layers, device, config["max_seq_len"])
        tokens = result["tokens"]

        per_layer = {}
        for layer_idx, attn in result["layers"].items():
            heads_np = attn[0].numpy()  # [n_heads, T, T]
            avg_np = heads_np.mean(axis=0)  # [T, T]

            avg_png = out_dir / f"{tag}_{pid}_layer{layer_idx}_avg.png"
            plot_heatmap(avg_np, tokens, f"{tag} — {pid} — layer {layer_idx} (head-avg)", str(avg_png))

            head_pngs = []
            for h in heads_to_plot:
                if h < heads_np.shape[0]:
                    p = out_dir / f"{tag}_{pid}_layer{layer_idx}_head{h}.png"
                    plot_heatmap(heads_np[h], tokens, f"{tag} — {pid} — layer {layer_idx} — head {h}", str(p))
                    head_pngs.append(str(p))

            per_layer[layer_idx] = {
                "heatmap_avg_png": str(avg_png),
                "head_pngs": head_pngs,
                "locality": locality_score(avg_np),
                "head_specialization": head_specialization(heads_np),
                "mean_attention_distance_per_head": mean_attention_distance(heads_np),
            }

        per_prompt[pid] = {"prompt": row["prompt"], "tokens": tokens, "layers": per_layer}

    del model
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()

    return {"n_layers": n_layers, "prompts": per_prompt}


def run(cfg: dict) -> dict:
    acfg = cfg["attention_analysis"]
    out_dir = Path(acfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    prompt_rows = read_jsonl(acfg["prompt_set_file"])

    report = {}
    for model_key, mcfg in cfg["models"].items():
        tokenizer = load_tokenizer(mcfg["tokenizer"])
        finetuned_path = f"{cfg['finetune']['output_dir']}/{model_key}_final.pt"

        print(f"[{model_key}] attention analysis: pretrained")
        pre = analyze_checkpoint(
            mcfg["pretrained_checkpoint"], tokenizer, prompt_rows,
            acfg["layers"], acfg["heads_to_plot"], out_dir, f"{model_key}_pretrained", device,
        )

        print(f"[{model_key}] attention analysis: finetuned")
        fin = analyze_checkpoint(
            finetuned_path, tokenizer, prompt_rows,
            acfg["layers"], acfg["heads_to_plot"], out_dir, f"{model_key}_finetuned", device,
        )

        report[model_key] = {"label": mcfg["label"], "pretrained": pre, "finetuned": fin}

    return report


def summarize(report: dict) -> str:
    lines = ["# Attention Analysis (post-finetune)\n"]

    for model_key, m in report.items():
        lines.append(f"## {m['label']}\n")
        pre_prompts = m["pretrained"]["prompts"]
        fin_prompts = m["finetuned"]["prompts"]

        for pid, pre_p in pre_prompts.items():
            fin_p = fin_prompts.get(pid)
            if fin_p is None:
                continue
            lines.append(f"**Prompt `{pid}`:** {pre_p['prompt']}\n")

            for layer_idx in sorted(pre_p["layers"].keys()):
                pre_l = pre_p["layers"][layer_idx]
                fin_l = fin_p["layers"].get(layer_idx)
                if fin_l is None:
                    continue

                pre_loc = pre_l["locality"]["local_frac"]
                fin_loc = fin_l["locality"]["local_frac"]
                shift = fin_loc - pre_loc
                direction = "more local" if shift > 0.02 else ("more long-range" if shift < -0.02 else "roughly unchanged")

                pre_spec = pre_l["head_specialization"]
                fin_spec = fin_l["head_specialization"]

                layer_label = "early" if layer_idx == 0 else ("late" if layer_idx == max(pre_p["layers"].keys()) else "mid")

                lines.append(
                    f"- Layer {layer_idx} ({layer_label}): local-attention fraction "
                    f"{pre_loc:.3f} → {fin_loc:.3f} ({direction}). "
                    f"Most-specialized head {pre_spec['most_specialized_head']} (pretrained) "
                    f"→ {fin_spec['most_specialized_head']} (finetuned); "
                    f"most-diffuse head {pre_spec['most_diffuse_head']} → {fin_spec['most_diffuse_head']}."
                )
                lines.append(
                    f"  - heatmaps: `{pre_l['heatmap_avg_png']}` vs `{fin_l['heatmap_avg_png']}`"
                )
            lines.append("")

    if "H" in report and "L" in report:
        lines.append("## Model H (Telugu) vs Model L (Nepali) — attention shift comparison\n")
        lines.append(
            "Compare the per-layer local-attention-fraction deltas and head-specialization "
            "changes above between the two models' sections to see whether finetuning on "
            "comparative-reasoning prompts shifted attention similarly across languages, "
            "or diverged (e.g. one model localizing more while the other stays diffuse)."
        )

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    report = run(cfg)

    out_dir = Path(cfg["attention_analysis"]["output_dir"])
    with open(out_dir / "attention_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(out_dir / "attention_report.md", "w", encoding="utf-8") as f:
        f.write(summarize(report))

    print(f"Wrote {out_dir/'attention_report.json'} and {out_dir/'attention_report.md'}")


if __name__ == "__main__":
    main()
