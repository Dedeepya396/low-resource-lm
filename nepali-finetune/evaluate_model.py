import os
import math
import csv
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm

from rouge_score import rouge_scorer
import sacrebleu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

csv.field_size_limit(10**9)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_CHECKPOINT = "checkpoints_nepali_no_pos/nepali_no_pos_step_30600.pt"
MODEL_TOKENIZER = "bpe_7000.model"
HELDOUT_FILE = "heldout.csv"

OUTPUT_DIR = "evaluation_results_no_pos"

BATCH_SIZE = 8

GEN_LENGTH = 128
NUM_GENERATION_EXAMPLES = 100

TEMPERATURES = [0.5, 1.0, 1.5]

DECODING_CONDITIONS = [("greedy", None)] + [
    (f"T={t}", t) for t in TEMPERATURES
]

NUM_ATTENTION_EXAMPLES = 3
ATTENTION_HEADS = [0, 1, 2, 3]

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


# ============================================================
# MODEL
# ============================================================
# Same as the standard evaluator's model, except the positional
# embedding table is optional (use_positional_embedding flag),
# matching the ablated training script. Everything else -
# attention, FFN, block structure - is unchanged, so any
# differences in behavior trace back to the missing position
# signal alone.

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

        q = self.q_proj(x).view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        scores = (
            q @ k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        mask = torch.triu(
            torch.ones(
                T,
                T,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        attn = F.softmax(scores, dim=-1)

        attn = self.dropout(attn)

        out = attn @ v

        out = out.transpose(1, 2).contiguous().view(
            B, T, C
        )

        return self.out_proj(out)


class FeedForward(nn.Module):

    def __init__(self, d_model, dropout):
        super().__init__()

        self.fc1 = nn.Linear(
            d_model,
            4 * d_model
        )

        self.fc2 = nn.Linear(
            4 * d_model,
            d_model
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        return self.dropout(
            self.fc2(
                F.gelu(
                    self.fc1(x)
                )
            )
        )


class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.attention = CausalSelfAttention(
            d_model,
            n_heads,
            dropout
        )

        self.ffn = FeedForward(
            d_model,
            dropout
        )

    def forward(self, x):

        x = x + self.attention(
            self.ln1(x)
        )

        x = x + self.ffn(
            self.ln2(x)
        )

        return x


class LanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        d_model,
        n_heads,
        n_layers,
        dropout,
        pad_id,
        use_positional_embedding=True
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_positional_embedding = use_positional_embedding

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id
        )

        if self.use_positional_embedding:
            self.position_embedding = nn.Embedding(
                max_seq_len,
                d_model
            )
        else:
            self.position_embedding = None

        self.embedding_dropout = nn.Dropout(
            dropout
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    dropout
                )
                for _ in range(n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.padding_idx is not None:

                with torch.no_grad():

                    module.weight[
                        module.padding_idx
                    ].zero_()

    def forward(
        self,
        input_ids,
        targets=None
    ):

        B, T = input_ids.shape

        if T > self.max_seq_len:

            raise ValueError(
                f"Sequence length {T} > "
                f"max_seq_len {self.max_seq_len}"
            )

        x = self.token_embedding(input_ids)

        if self.use_positional_embedding:

            positions = torch.arange(
                T,
                device=input_ids.device
            )

            x = x + self.position_embedding(positions)

        # else: no position signal added - x is purely a function
        # of token identity at every timestep.

        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.vocab_size
                ),
                targets.reshape(-1),
                ignore_index=-100
            )

        return logits, loss


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer(path):

    tokenizer = spm.SentencePieceProcessor()

    if not tokenizer.load(path):

        raise RuntimeError(
            f"Could not load tokenizer: {path}"
        )

    return tokenizer


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(checkpoint_path):

    print(
        f"\nLoading checkpoint: "
        f"{checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    config = checkpoint["config"]

    print("\nCheckpoint config:")

    for key, value in config.items():

        print(
            f"  {key}: {value}"
        )

    # Older checkpoints (from the standard/positional run) won't have
    # this key at all - default to True so this evaluator still works
    # on both your standard model and this ablation.
    use_positional_embedding = config.get(
        "use_positional_embedding", True
    )

    model = LanguageModel(
        vocab_size=config["vocab_size"],
        max_seq_len=config["max_seq_len"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        pad_id=None,
        use_positional_embedding=use_positional_embedding
    )

    state_dict = checkpoint[
        "model_state_dict"
    ]

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):

            key = key[len("module."):]

        cleaned_state_dict[key] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    print(
        f"Loaded successfully. "
        f"use_positional_embedding={use_positional_embedding} | "
        f"Parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    return model, config


# ============================================================
# HELDOUT CSV
# ============================================================

def load_heldout_csv(path):

    sentences = []

    print(
        f"\nLoading held-out file: {path}"
    )

    with open(
        path,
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

        header = next(reader, None)

        print(
            f"Header: {header}"
        )

        for row in reader:

            if not row:
                continue

            sentence = row[0].strip()

            if sentence:
                sentences.append(sentence)

    print(
        f"Held-out sentences: "
        f"{len(sentences):,}"
    )

    return sentences


# ============================================================
# TOKEN COUNT
# ============================================================

def count_tokens(sentences, tokenizer):

    eos_id = tokenizer.eos_id()

    total = 0

    for sentence in sentences:

        ids = tokenizer.encode(
            sentence,
            out_type=int
        )

        total += len(ids)

        if eos_id >= 0:
            total += 1

    return total


# ============================================================
# BATCHED VALIDATION LOSS
# ============================================================

@torch.no_grad()
def evaluate_loss(
    model,
    sentences,
    tokenizer,
    max_seq_len,
    batch_size=8
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    eos_id = tokenizer.eos_id()

    batch_x = []
    batch_y = []

    total_sentences = len(sentences)

    # --------------------------------------------------------
    # Process one real batch
    # --------------------------------------------------------

    def process_batch():

        nonlocal total_loss
        nonlocal total_tokens

        if not batch_x:
            return

        bs = len(batch_x)

        max_len = max(
            len(x)
            for x in batch_x
        )

        x = torch.zeros(
            bs,
            max_len,
            dtype=torch.long,
            device=DEVICE
        )

        y = torch.zeros(
            bs,
            max_len,
            dtype=torch.long,
            device=DEVICE
        )

        valid_mask = torch.zeros(
            bs,
            max_len,
            dtype=torch.bool,
            device=DEVICE
        )

        for i, (x_ids, y_ids) in enumerate(
            zip(batch_x, batch_y)
        ):

            length = len(x_ids)

            x[i, :length] = torch.tensor(
                x_ids,
                dtype=torch.long,
                device=DEVICE
            )

            y[i, :length] = torch.tensor(
                y_ids,
                dtype=torch.long,
                device=DEVICE
            )

            valid_mask[i, :length] = True

        logits, _ = model(x, y)

        loss = F.cross_entropy(
            logits[valid_mask],
            y[valid_mask],
            reduction="sum"
        )

        total_loss += loss.item()

        total_tokens += (
            valid_mask.sum().item()
        )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Keep a continuous token stream exactly like the
    # ORIGINAL evaluator.
    #
    # This means the evaluation behavior is preserved while
    # avoiding the giant 166M-token Python list.
    # --------------------------------------------------------

    token_buffer = []

    for sentence_idx, sentence in enumerate(sentences):

        ids = tokenizer.encode(
            sentence,
            out_type=int
        )

        if eos_id >= 0:
            ids.append(eos_id)

        token_buffer.extend(ids)

        # ----------------------------------------------------
        # Make max_seq_len chunks from continuous stream
        # ----------------------------------------------------

        while len(token_buffer) > max_seq_len:

            x_ids = token_buffer[
                :max_seq_len
            ]

            y_ids = token_buffer[
                1:max_seq_len + 1
            ]

            batch_x.append(x_ids)
            batch_y.append(y_ids)

            del token_buffer[
                :max_seq_len
            ]

            if len(batch_x) == batch_size:

                process_batch()

                batch_x.clear()
                batch_y.clear()

        if sentence_idx % 1000 == 0:

            print(
                f"\rValidation: "
                f"{sentence_idx:,}/"
                f"{total_sentences:,}",
                end="",
                flush=True
            )

    # --------------------------------------------------------
    # Final remaining tokens
    # --------------------------------------------------------

    if len(token_buffer) >= 2:

        x_ids = token_buffer[:-1]
        y_ids = token_buffer[1:]

        batch_x.append(x_ids)
        batch_y.append(y_ids)

    if batch_x:

        process_batch()

    print()

    if total_tokens == 0:

        return None, None, 0

    cross_entropy = (
        total_loss / total_tokens
    )

    perplexity = math.exp(
        min(cross_entropy, 20)
    )

    return (
        cross_entropy,
        perplexity,
        total_tokens
    )


# ============================================================
# BPB
# ============================================================

def calculate_bpb(
    cross_entropy,
    token_count,
    sentences
):

    bits_per_token = (
        cross_entropy / math.log(2)
    )

    total_bits = (
        bits_per_token * token_count
    )

    total_bytes = 0

    for sentence in sentences:

        total_bytes += len(
            sentence.encode("utf-8")
        )

    if total_bytes == 0:

        return float("inf")

    return total_bits / total_bytes


# ============================================================
# FERTILITY
# ============================================================

def calculate_fertility(
    sentences,
    token_count
):

    words = sum(
        len(sentence.split())
        for sentence in sentences
    )

    if words == 0:
        return 0

    return token_count / words


# ============================================================
# GENERATION PAIRS
# ============================================================

def get_generation_pairs(
    sentences,
    tokenizer,
    num_examples,
    prefix_tokens=64,
    reference_tokens=64
):

    candidates = []

    for sentence in sentences:

        ids = tokenizer.encode(
            sentence,
            out_type=int
        )

        if len(ids) >= (
            prefix_tokens + reference_tokens
        ):

            candidates.append(ids)

    if not candidates:

        raise RuntimeError(
            "No held-out sentences are "
            "long enough for generation."
        )

    pairs = []

    for _ in range(num_examples):

        ids = random.choice(
            candidates
        )

        start = random.randint(
            0,
            len(ids)
            - prefix_tokens
            - reference_tokens
        )

        prefix = ids[
            start:start + prefix_tokens
        ]

        reference = ids[
            start + prefix_tokens:
            start + prefix_tokens + reference_tokens
        ]

        pairs.append(
            (prefix, reference)
        )

    return pairs


# ============================================================
# GENERATION
# ============================================================

@torch.no_grad()
def generate_ids(
    model,
    prefix_ids,
    max_new_tokens,
    temperature,
    max_seq_len
):

    greedy = temperature is None

    ids = list(prefix_ids)

    for _ in range(max_new_tokens):

        context = ids[
            -max_seq_len:
        ]

        x = torch.tensor(
            context,
            dtype=torch.long,
            device=DEVICE
        ).unsqueeze(0)

        logits, _ = model(x)

        next_logits = logits[
            0,
            -1,
            :
        ]

        if greedy:

            next_id = torch.argmax(
                next_logits
            ).item()

        else:

            next_logits = (
                next_logits / temperature
            )

            probabilities = torch.softmax(
                next_logits,
                dim=-1
            )

            next_id = torch.multinomial(
                probabilities,
                1
            ).item()

        ids.append(next_id)

    return ids


# ============================================================
# GENERATION METRICS
# ============================================================

def calculate_bleu(
    references,
    hypotheses
):

    if not hypotheses:
        return 0.0

    result = sacrebleu.corpus_bleu(
        hypotheses,
        [references],
        smooth_method="exp",
        force=False
    )

    return result.score


def calculate_chrf(
    references,
    hypotheses
):

    if not hypotheses:
        return 0.0

    result = sacrebleu.corpus_chrf(
        hypotheses,
        [references]
    )

    return result.score


def calculate_rouge_l(
    references,
    hypotheses
):

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=False
    )

    scores = []

    for ref, hyp in zip(
        references,
        hypotheses
    ):

        score = scorer.score(
            ref,
            hyp
        )

        scores.append(
            score["rougeL"].fmeasure
        )

    return (
        np.mean(scores)
        if scores
        else 0.0
    )


# ============================================================
# N-GRAMS
# ============================================================

def get_ngrams(tokens, n):

    if len(tokens) < n:
        return []

    return [
        tuple(
            tokens[i:i + n]
        )
        for i in range(
            len(tokens) - n + 1
        )
    ]


def repetition_rate(tokens, n=2):

    ngrams = get_ngrams(
        tokens,
        n
    )

    if not ngrams:
        return 0.0

    counts = Counter(ngrams)

    repeated = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )

    return repeated / len(ngrams)


def distinct_n(
    all_tokens,
    n
):

    ngrams = get_ngrams(
        all_tokens,
        n
    )

    if not ngrams:
        return 0.0

    return (
        len(set(ngrams))
        / len(ngrams)
    )


# ============================================================
# GENERATION EVALUATION
# ============================================================

def evaluate_generation(
    model,
    tokenizer,
    sentences,
    config,
    model_name
):

    print(
        f"\nGeneration evaluation: "
        f"{model_name}"
    )

    pairs = get_generation_pairs(
        sentences,
        tokenizer,
        NUM_GENERATION_EXAMPLES
    )

    all_results = []

    output_file = os.path.join(
        OUTPUT_DIR,
        f"{model_name}_generations.txt"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        for label, temperature in DECODING_CONDITIONS:

            references = []
            hypotheses = []

            all_generated_tokens = []

            for example_idx, (
                prefix_ids,
                reference_ids
            ) in enumerate(pairs):

                generated_ids = generate_ids(
                    model,
                    prefix_ids,
                    GEN_LENGTH,
                    temperature,
                    config["max_seq_len"]
                )

                continuation_ids = (
                    generated_ids[
                        len(prefix_ids):
                    ]
                )

                prefix_text = tokenizer.decode(
                    prefix_ids
                )

                reference_text = tokenizer.decode(
                    reference_ids
                )

                generated_text = tokenizer.decode(
                    continuation_ids
                )

                references.append(
                    reference_text
                )

                hypotheses.append(
                    generated_text
                )

                all_generated_tokens.extend(
                    continuation_ids
                )

                f.write(
                    "\n" + "=" * 80 + "\n"
                )

                f.write(
                    f"MODEL: {model_name}\n"
                )

                f.write(
                    f"DECODING: {label}\n"
                )

                f.write(
                    f"EXAMPLE: {example_idx}\n\n"
                )

                f.write(
                    "PREFIX:\n"
                )

                f.write(
                    prefix_text + "\n\n"
                )

                f.write(
                    "REFERENCE:\n"
                )

                f.write(
                    reference_text + "\n\n"
                )

                f.write(
                    "GENERATED:\n"
                )

                f.write(
                    generated_text + "\n"
                )

            bleu = calculate_bleu(
                references,
                hypotheses
            )

            chrf = calculate_chrf(
                references,
                hypotheses
            )

            rouge_l = calculate_rouge_l(
                references,
                hypotheses
            )

            repetition = np.mean(
                [
                    repetition_rate(
                        tokenizer.encode(
                            h,
                            out_type=int
                        ),
                        2
                    )
                    for h in hypotheses
                ]
            )

            distinct1 = distinct_n(
                all_generated_tokens,
                1
            )

            distinct2 = distinct_n(
                all_generated_tokens,
                2
            )

            result = {
                "model": model_name,
                "decoding": label,
                "temperature": (
                    0.0
                    if temperature is None
                    else temperature
                ),
                "BLEU-4": bleu,
                "chrF": chrf,
                "ROUGE-L": rouge_l,
                "repetition_rate": repetition,
                "Distinct-1": distinct1,
                "Distinct-2": distinct2
            }

            all_results.append(
                result
            )

            print(
                f"{label:<8} | "
                f"BLEU-4={bleu:.4f} | "
                f"chrF={chrf:.4f} | "
                f"ROUGE-L={rouge_l:.4f} | "
                f"Rep={repetition:.4f} | "
                f"D1={distinct1:.4f} | "
                f"D2={distinct2:.4f}"
            )

    return all_results


# ============================================================
# ATTENTION METRICS
# ============================================================

def compute_attention_entropy(
    attention
):

    eps = 1e-12

    entropy = -(
        attention
        * torch.log(attention + eps)
    ).sum(dim=-1)

    entropy = entropy.mean(
        dim=(0, 2)
    )

    return entropy.numpy()


def compute_attention_distance(
    attention
):

    B, H, Q, K = attention.shape

    query_positions = torch.arange(
        Q
    ).view(Q, 1)

    key_positions = torch.arange(
        K
    ).view(1, K)

    distance = torch.abs(
        query_positions
        - key_positions
    ).float()

    weighted_distance = (
        attention * distance
    ).sum(dim=-1)

    result = weighted_distance.mean(
        dim=(0, 2)
    )

    return result.numpy()


# ============================================================
# ATTENTION HEATMAP
# ============================================================

def save_attention_heatmap(
    attention,
    tokenizer,
    token_ids,
    model_name,
    example_id,
    layer,
    head
):

    matrix = attention[
        0,
        head
    ].numpy()

    tokens = [
        tokenizer.id_to_piece(
            int(token_id)
        )
        for token_id in token_ids
    ]

    max_tokens = min(
        len(tokens),
        50
    )

    matrix = matrix[
        :max_tokens,
        :max_tokens
    ]

    tokens = tokens[
        :max_tokens
    ]

    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(
        matrix,
        aspect="auto"
    )

    plt.xlabel(
        "Key position"
    )

    plt.ylabel(
        "Query position"
    )

    plt.title(
        f"{model_name} | "
        f"Example {example_id} | "
        f"Layer {layer} | "
        f"Head {head}"
    )

    plt.xticks(
        range(len(tokens)),
        tokens,
        rotation=90,
        fontsize=7
    )

    plt.yticks(
        range(len(tokens)),
        tokens,
        fontsize=7
    )

    plt.colorbar(
        label="Attention weight"
    )

    plt.tight_layout()

    filename = os.path.join(
        OUTPUT_DIR,
        f"{model_name}_"
        f"example{example_id}_"
        f"layer{layer}_"
        f"head{head}.png"
    )

    plt.savefig(
        filename,
        dpi=200
    )

    plt.close()


# ============================================================
# ATTENTION GRID
# ============================================================

def plot_layer_head_grid(
    rows,
    value_key,
    config,
    model_name,
    title,
    filename
):

    n_layers = config[
        "n_layers"
    ]

    n_heads = config[
        "n_heads"
    ]

    matrix = np.zeros(
        (
            n_layers,
            n_heads
        )
    )

    counts = np.zeros(
        (
            n_layers,
            n_heads
        )
    )

    for row in rows:

        layer = row["layer"]
        head = row["head"]

        matrix[
            layer,
            head
        ] += row[value_key]

        counts[
            layer,
            head
        ] += 1

    counts[
        counts == 0
    ] = 1

    matrix = matrix / counts

    plt.figure(
        figsize=(
            max(6, n_heads * 1.2),
            max(4, n_layers * 0.6)
        )
    )

    plt.imshow(
        matrix,
        aspect="auto",
        cmap="viridis"
    )

    plt.colorbar(
        label=value_key
    )

    plt.xlabel(
        "Head"
    )

    plt.ylabel(
        "Layer"
    )

    plt.xticks(
        range(n_heads)
    )

    plt.yticks(
        range(n_layers)
    )

    plt.title(
        f"{model_name}: {title}"
    )

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        path,
        dpi=200
    )

    plt.close()


# ============================================================
# ATTENTION ANALYSIS
# ============================================================

def analyze_attention(
    model,
    tokenizer,
    sentences,
    config,
    model_name
):

    print(
        f"\nAttention analysis: "
        f"{model_name}"
    )

    entropy_rows = []
    distance_rows = []

    valid_sentences = []

    for sentence in sentences:

        ids = tokenizer.encode(
            sentence,
            out_type=int
        )

        if len(ids) >= 10:

            valid_sentences.append(
                (sentence, ids)
            )

    random.shuffle(
        valid_sentences
    )

    valid_sentences = (
        valid_sentences[
            :NUM_ATTENTION_EXAMPLES
        ]
    )

    num_layers = config[
        "n_layers"
    ]

    early_layer = 0

    middle_layer = (
        num_layers // 2
    )

    late_layer = (
        num_layers - 1
    )

    selected_layers = [
        early_layer,
        middle_layer,
        late_layer
    ]

    for example_id, (
        sentence,
        token_ids
    ) in enumerate(valid_sentences):

        token_ids = token_ids[
            :config["max_seq_len"]
        ]

        x = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=DEVICE
        ).unsqueeze(0)

        layer_attentions = {}
        layer_hooks = []

        def make_hook(layer_idx):

            def hook(
                module,
                inputs,
                output
            ):

                x_layer = inputs[0]

                B, T, C = x_layer.shape

                q = module.q_proj(
                    x_layer
                ).view(
                    B,
                    T,
                    module.n_heads,
                    module.head_dim
                ).transpose(1, 2)

                k = module.k_proj(
                    x_layer
                ).view(
                    B,
                    T,
                    module.n_heads,
                    module.head_dim
                ).transpose(1, 2)

                scores = (
                    q @ k.transpose(-2, -1)
                ) / (
                    module.head_dim ** 0.5
                )

                mask = torch.triu(
                    torch.ones(
                        T,
                        T,
                        device=x_layer.device,
                        dtype=torch.bool
                    ),
                    diagonal=1
                )

                scores = scores.masked_fill(
                    mask,
                    float("-inf")
                )

                attn = F.softmax(
                    scores,
                    dim=-1
                )

                layer_attentions[
                    layer_idx
                ] = attn.detach().cpu()

            return hook

        for layer_idx, block in enumerate(
            model.blocks
        ):

            h = (
                block.attention
                .register_forward_hook(
                    make_hook(layer_idx)
                )
            )

            layer_hooks.append(h)

        with torch.no_grad():

            model(x)

        for h in layer_hooks:

            h.remove()

        # ----------------------------------------------------
        # Heatmaps
        # ----------------------------------------------------

        for layer_idx in selected_layers:

            attention = layer_attentions[
                layer_idx
            ]

            for head in ATTENTION_HEADS:

                if head >= attention.shape[1]:
                    continue

                save_attention_heatmap(
                    attention,
                    tokenizer,
                    token_ids,
                    model_name,
                    example_id,
                    layer_idx,
                    head
                )

        # ----------------------------------------------------
        # Entropy + distance
        # ----------------------------------------------------

        for layer_idx in range(
            num_layers
        ):

            attention = layer_attentions[
                layer_idx
            ]

            entropy = (
                compute_attention_entropy(
                    attention
                )
            )

            distance = (
                compute_attention_distance(
                    attention
                )
            )

            for head in range(
                config["n_heads"]
            ):

                entropy_rows.append(
                    {
                        "model": model_name,
                        "example": example_id,
                        "layer": layer_idx,
                        "head": head,
                        "entropy": float(
                            entropy[head]
                        )
                    }
                )

                distance_rows.append(
                    {
                        "model": model_name,
                        "example": example_id,
                        "layer": layer_idx,
                        "head": head,
                        "mean_attention_distance":
                            float(
                                distance[head]
                            )
                    }
                )

    # ========================================================
    # SAVE ENTROPY CSV
    # ========================================================

    entropy_path = os.path.join(
        OUTPUT_DIR,
        f"{model_name}_attention_entropy.csv"
    )

    with open(
        entropy_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "example",
                "layer",
                "head",
                "entropy"
            ]
        )

        writer.writeheader()

        writer.writerows(
            entropy_rows
        )

    # ========================================================
    # SAVE DISTANCE CSV
    # ========================================================

    distance_path = os.path.join(
        OUTPUT_DIR,
        f"{model_name}_attention_distance.csv"
    )

    with open(
        distance_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "example",
                "layer",
                "head",
                "mean_attention_distance"
            ]
        )

        writer.writeheader()

        writer.writerows(
            distance_rows
        )

    # ========================================================
    # GRIDS
    # ========================================================

    plot_layer_head_grid(
        entropy_rows,
        "entropy",
        config,
        model_name,
        "Attention entropy (layer x head)",
        f"{model_name}_entropy_grid.png"
    )

    plot_layer_head_grid(
        distance_rows,
        "mean_attention_distance",
        config,
        model_name,
        "Mean attention distance (layer x head)",
        f"{model_name}_distance_grid.png"
    )

    print(
        "Attention analysis complete."
    )

    return (
        entropy_rows,
        distance_rows
    )


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    checkpoint_path,
    tokenizer_path,
    heldout_path
):

    print(
        "\n" + "=" * 80
    )

    print(
        f"MODEL: {model_name}"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    model, config = load_model(
        checkpoint_path
    )

    tokenizer = load_tokenizer(
        tokenizer_path
    )

    sentences = load_heldout_csv(
        heldout_path
    )

    # --------------------------------------------------------
    # Total tokens
    # --------------------------------------------------------

    print(
        "\nCounting tokens..."
    )

    total_token_count = count_tokens(
        sentences,
        tokenizer
    )

    print(
        f"Total tokens: "
        f"{total_token_count:,}"
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print(
        "\nCalculating validation "
        "cross-entropy..."
    )

    ce, ppl, evaluated_tokens = evaluate_loss(
        model,
        sentences,
        tokenizer,
        config["max_seq_len"],
        batch_size=BATCH_SIZE
    )

    # --------------------------------------------------------
    # BPB
    # --------------------------------------------------------

    bpb = calculate_bpb(
        ce,
        evaluated_tokens,
        sentences
    )

    # --------------------------------------------------------
    # Fertility
    # --------------------------------------------------------

    fertility = calculate_fertility(
        sentences,
        total_token_count
    )

    print(
        f"\nCross Entropy : {ce:.6f}"
    )

    print(
        f"Perplexity    : {ppl:.6f}"
    )

    print(
        f"BPB           : {bpb:.6f}"
    )

    print(
        f"Fertility     : {fertility:.4f}"
    )

    print(
        f"Evaluated tokens: "
        f"{evaluated_tokens:,}"
    )

    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    generation_results = (
        evaluate_generation(
            model,
            tokenizer,
            sentences,
            config,
            model_name
        )
    )

    # --------------------------------------------------------
    # Attention
    # --------------------------------------------------------

    entropy_rows, distance_rows = (
        analyze_attention(
            model,
            tokenizer,
            sentences,
            config,
            model_name
        )
    )

    return {
        "model": model_name,
        "cross_entropy": ce,
        "perplexity": ppl,
        "BPB": bpb,
        "tokenizer_fertility": fertility,
        "generation": generation_results,
        "entropy_rows": entropy_rows,
        "distance_rows": distance_rows,
        "config": config
    }


# ============================================================
# SAVE GENERATION METRICS
# ============================================================

def save_generation_metrics(
    all_results
):

    path = os.path.join(
        OUTPUT_DIR,
        "generation_metrics.csv"
    )

    if not all_results:
        return

    fields = [
        "model",
        "decoding",
        "temperature",
        "BLEU-4",
        "chrF",
        "ROUGE-L",
        "repetition_rate",
        "Distinct-1",
        "Distinct-2"
    ]

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(
            all_results
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        f"Device: {DEVICE}"
    )

    all_generation_results = []

    results_no_pos = evaluate_model(
        model_name="Nepali_NoPos",
        checkpoint_path=MODEL_CHECKPOINT,
        tokenizer_path=MODEL_TOKENIZER,
        heldout_path=HELDOUT_FILE
    )

    all_generation_results.extend(
        results_no_pos["generation"]
    )
    save_generation_metrics(
        all_generation_results
    )

    print(
        "\nGeneration metrics saved to:"
    )

    print(
        f"{OUTPUT_DIR}/"
        "generation_metrics.csv"
    )

    print(
        "\nALL EVALUATION COMPLETE."
    )


if __name__ == "__main__":
    main()