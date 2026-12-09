import json
import random
from dataclasses import dataclass, field
from pathlib import Path

OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)

SEED = 20260911
SPLIT_SIZES = {"train": 5000, "val": 500, "test": 500}
NAME_SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
TEMPLATE_SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# --------------------------------------------------------------------------
# 1. ATTRIBUTE DEFINITIONS (language-agnostic value model)
# --------------------------------------------------------------------------
ATTRIBUTES = {
    "height_cm": (120, 200),
    "age_years": (4, 85),
    "price_rs": (15, 5000),
    "weight_kg": (2, 120),
    "distance_km": (1, 900),
}

# --------------------------------------------------------------------------
# 2. NAME POOLS (native script). Kept flat; split into train/val/test below.
# --------------------------------------------------------------------------
TELUGU_NAMES = [
    "రాము", "సీత", "కృష్ణ", "లక్ష్మి", "వెంకటేష్", "పద్మ", "రాజు", "గీత",
    "అర్జున్", "మాధురి", "సురేష్", "కావ్య", "రవి", "అనిత", "గోపాల్", "శ్రీదేవి",
    "నరేష్", "స్వాతి", "మహేష్", "ప్రియ", "సతీష్", "దీప", "రామకృష్ణ", "హరిత",
    "విజయ్", "సునీత", "కిరణ్", "రేఖ", "భాస్కర్", "ఇందిర", "శంకర్", "వసంత",
    "ప్రసాద్", "అనూష", "రామయ్య", "జ్యోతి", "నాగరాజు", "పల్లవి", "శ్రీను", "మంజుల",
]

NEPALI_NAMES = [
    "राम", "सीता", "कृष्ण", "गीता", "हरि", "सुनिता", "विष्णु", "रमा",
    "विकास", "अनिता", "प्रकाश", "सरिता", "दिपक", "माया", "सन्तोष", "कमला",
    "विनोद", "रेखा", "मोहन", "पार्वती", "सुरेश", "बिमला", "नारायण", "शोभा",
    "गोपाल", "सावित्री", "केशव", "इन्दिरा", "यादव", "चन्द्र", "पदम", "सुजाता",
    "दामोदर", "कल्पना", "रमेश", "ज्योति", "भक्त", "सरस्वती", "टेक", "मीना",
]

# --------------------------------------------------------------------------
# 3. TEMPLATE REGISTRIES
# --------------------------------------------------------------------------
UNIT_TE = {
    "height_cm": "సెం.మీ.", "age_years": "సంవత్సరాలు",
    "price_rs": "రూపాయలు", "weight_kg": "కిలోలు", "distance_km": "కి.మీ.",
}
UNIT_NE = {
    "height_cm": "सेन्टिमिटर", "age_years": "वर्ष",
    "price_rs": "रुपैयाँ", "weight_kg": "किलोग्राम", "distance_km": "किलोमिटर",
}

ATTR_LABEL_TE = {
    "height_cm": "ఎత్తు", "age_years": "వయస్సు", "price_rs": "ధర",
    "weight_kg": "బరువు", "distance_km": "దూరం",
}
ATTR_LABEL_NE = {
    "height_cm": "उचाइ", "age_years": "उमेर", "price_rs": "मूल्य",
    "weight_kg": "तौल", "distance_km": "दूरी",
}

# Per-language word for the tie/equal case in two_compare answers.
# (two_yesno already handled this correctly via answer_two_yesno's `yes`/`no`
# lang branch -- this dict fixes the equivalent gap in answer_two_compare.)
EQUAL_WORD = {
    "te": "సమానం",
    "ne": "बराबर",
}


def build_templates_te():
    T = []
    tid = 0

    def add(arity, attr, kind, ask, text):
        nonlocal tid
        tid += 1
        T.append(dict(id=f"te_{tid:03d}", arity=arity, attribute=attr,
                       kind=kind, ask=ask, text=text))

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_TE[attr]
        u = UNIT_TE[attr]
        add(2, attr, "two_compare", "max",
            "{A} " + lab + " " + "{va} " + u + ", {B} " + lab + " {vb} " + u +
            ". వీరిద్దరిలో ఎవరికి " + lab + " ఎక్కువ?")
        add(2, attr, "two_compare", "max",
            lab.capitalize() + " పరంగా చూస్తే, {A}కి {va} " + u + ", {B}కి {vb} " + u +
            " ఉంది. ఎక్కువ " + lab + " ఉన్నది ఎవరు?")
        add(2, attr, "two_compare", "min",
            "{A} " + lab + " {va} " + u + ", {B} " + lab + " {vb} " + u +
            ". వీరిద్దరిలో ఎవరికి " + lab + " తక్కువ?")
        add(2, attr, "two_compare", "min",
            "{A}కి {va} " + u + " " + lab + ", {B}కి {vb} " + u + " " + lab +
            " ఉంటే, తక్కువ " + lab + " ఉన్నవారు ఎవరు?")

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_TE[attr]
        u = UNIT_TE[attr]
        add(2, attr, "two_yesno", "a_gt_b",
            "{A} " + lab + " {va} " + u + ", {B} " + lab + " {vb} " + u +
            ". {A}, {B} కంటే " + lab + "లో ఎక్కువగా ఉన్నారా? అవును/కాదు చెప్పండి.")
        add(2, attr, "two_yesno", "a_eq_b",
            "{A} " + lab + " {va} " + u + ", {B} " + lab + " {vb} " + u +
            ". {A} మరియు {B} ఇద్దరికీ " + lab + " సమానంగా ఉందా? అవును/కాదు చెప్పండి.")

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_TE[attr]
        u = UNIT_TE[attr]
        add(3, attr, "three_order", "max",
            "{A} " + lab + " {va} " + u + ", {B} " + lab + " {vb} " + u +
            ", {C} " + lab + " {vc} " + u + ". ముగ్గురిలో అందరికంటే ఎక్కువ " + lab +
            " ఉన్నవారు ఎవరు?")
        add(3, attr, "three_order", "min",
            "{A} " + lab + " {va} " + u + ", {B} " + lab + " {vb} " + u +
            ", {C} " + lab + " {vc} " + u + ". ముగ్గురిలో అందరికంటే తక్కువ " + lab +
            " ఉన్నవారు ఎవరు?")
        add(3, attr, "three_order", "middle",
            "{A}కి {va} " + u + ", {B}కి {vb} " + u + ", {C}కి {vc} " + u +
            " " + lab + " ఉంది. ఈ ముగ్గురిలో మధ్యస్థంగా ఉన్నవారు ఎవరు?")

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_TE[attr]
        add(3, attr, "transitive", "max",
            "{B} కంటే {A} " + lab + "లో ఎక్కువ. {C} కంటే {B} " + lab + "లో ఎక్కువ. " +
            "అయితే {A}, {B}, {C} ముగ్గురిలో అందరికంటే ఎక్కువ " + lab + " ఉన్నవారు ఎవరు?")
        add(3, attr, "transitive", "min",
            "{B} కంటే {A} " + lab + "లో ఎక్కువ. {C} కంటే {B} " + lab + "లో ఎక్కువ. " +
            "అయితే {A}, {B}, {C} ముగ్గురిలో అందరికంటే తక్కువ " + lab + " ఉన్నవారు ఎవరు?")
        add(3, attr, "transitive", "compare_ends",
            "{B} కంటే {A} " + lab + "లో ఎక్కువ. {C} కంటే {B} " + lab + "లో ఎక్కువ. " +
            "{A} మరియు {C}లలో ఎవరికి " + lab + " ఎక్కువ?")
    return T


def build_templates_ne():
    T = []
    tid = 0

    def add(arity, attr, kind, ask, text):
        nonlocal tid
        tid += 1
        T.append(dict(id=f"ne_{tid:03d}", arity=arity, attribute=attr,
                       kind=kind, ask=ask, text=text))

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_NE[attr]
        u = UNIT_NE[attr]
        add(2, attr, "two_compare", "max",
            "{A} को " + lab + " {va} " + u + " छ, {B} को " + lab + " {vb} " + u +
            " छ। यी दुई मध्ये कसको " + lab + " बढी छ?")
        add(2, attr, "two_compare", "max",
            lab.capitalize() + " हेर्ने हो भने, {A} को {va} " + u + " र {B} को {vb} " + u +
            " छ। बढी " + lab + " भएको को हो?")
        add(2, attr, "two_compare", "min",
            "{A} को " + lab + " {va} " + u + " छ, {B} को " + lab + " {vb} " + u +
            " छ। यी दुई मध्ये कसको " + lab + " कम छ?")
        add(2, attr, "two_compare", "min",
            "{A} लाई {va} " + u + " र {B} लाई {vb} " + u + " " + lab + " छ भने, " +
            "कम " + lab + " भएको को हो?")

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_NE[attr]
        u = UNIT_NE[attr]
        add(2, attr, "two_yesno", "a_gt_b",
            "{A} को " + lab + " {va} " + u + " छ, {B} को " + lab + " {vb} " + u +
            " छ। के {A} को " + lab + " {B} भन्दा बढी छ? हो/होइन भन्नुहोस्।")
        add(2, attr, "two_yesno", "a_eq_b",
            "{A} को " + lab + " {va} " + u + " छ, {B} को " + lab + " {vb} " + u +
            " छ। के {A} र {B} दुवैको " + lab + " बराबर छ? हो/होइन भन्नुहोस्।")

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_NE[attr]
        u = UNIT_NE[attr]
        add(3, attr, "three_order", "max",
            "{A} को " + lab + " {va} " + u + ", {B} को " + lab + " {vb} " + u +
            ", {C} को " + lab + " {vc} " + u + " छ। तीन मध्ये सबैभन्दा बढी " + lab +
            " कसको छ?")
        add(3, attr, "three_order", "min",
            "{A} को " + lab + " {va} " + u + ", {B} को " + lab + " {vb} " + u +
            ", {C} को " + lab + " {vc} " + u + " छ। तीन मध्ये सबैभन्दा कम " + lab +
            " कसको छ?")
        add(3, attr, "three_order", "middle",
            "{A} लाई {va} " + u + ", {B} लाई {vb} " + u + ", {C} लाई {vc} " + u +
            " " + lab + " छ। यी तीन मध्ये बीचको " + lab + " भएको को हो?")

    for attr in ATTRIBUTES:
        lab = ATTR_LABEL_NE[attr]
        add(3, attr, "transitive", "max",
            "{B} भन्दा {A} को " + lab + " बढी छ। {C} भन्दा {B} को " + lab + " बढी छ। " +
            "त्यसोभए {A}, {B}, {C} मध्ये सबैभन्दा बढी " + lab + " कसको छ?")
        add(3, attr, "transitive", "min",
            "{B} भन्दा {A} को " + lab + " बढी छ। {C} भन्दा {B} को " + lab + " बढी छ। " +
            "त्यसोभए {A}, {B}, {C} मध्ये सबैभन्दा कम " + lab + " कसको छ?")
        add(3, attr, "transitive", "compare_ends",
            "{B} भन्दा {A} को " + lab + " बढी छ। {C} भन्दा {B} को " + lab + " बढी छ। " +
            "{A} र {C} मध्ये कसको " + lab + " बढी छ?")
    return T


# --------------------------------------------------------------------------
# 4. POOL SPLITTING  (structural leakage prevention)
# --------------------------------------------------------------------------
def split_pool(items, fractions, rng):
    items = items[:]
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * fractions["train"])
    n_val = int(n * fractions["val"])
    return {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }


# --------------------------------------------------------------------------
# 5. VALUE GENERATION + ANSWER LOGIC
# --------------------------------------------------------------------------
def sample_values(attr, n, rng, allow_equal_prob=0.0):
    lo, hi = ATTRIBUTES[attr]
    if n == 2 and rng.random() < allow_equal_prob:
        v = rng.randint(lo, hi)
        return [v, v]
    vals = rng.sample(range(lo, hi + 1), n)
    return vals


def answer_two_compare(ask, names, vals, lang):
    """FIXED: tie-case answer now uses the correct per-language word for
    'equal' (EQUAL_WORD[lang]) instead of a hardcoded Telugu string."""
    a, b = names
    va, vb = vals
    eq_word = EQUAL_WORD[lang]
    if ask == "max":
        return a if va > vb else (b if vb > va else eq_word)
    else:  # min
        return a if va < vb else (b if vb < va else eq_word)


def answer_two_yesno(ask, vals, lang):
    va, vb = vals
    yes = "అవును" if lang == "te" else "हो"
    no = "కాదు" if lang == "te" else "होइन"
    if ask == "a_gt_b":
        return yes if va > vb else no
    else:  # a_eq_b
        return yes if va == vb else no


def answer_three_order(ask, names, vals):
    order = sorted(zip(vals, names), reverse=True)  # desc by value
    if ask == "max":
        return order[0][1]
    elif ask == "min":
        return order[-1][1]
    else:  # middle
        return order[1][1]


def answer_transitive(ask, names, ranked_desc):
    top, mid, bottom = ranked_desc
    if ask == "max":
        return top
    elif ask == "min":
        return bottom
    else:  # compare_ends
        return top


# --------------------------------------------------------------------------
# 6. EXAMPLE GENERATION
# --------------------------------------------------------------------------
@dataclass
class Example:
    uid: str
    lang: str
    split: str
    template_id: str
    kind: str
    attribute: str
    entities: list
    values: list
    question: str
    answer: str
    reasoning: str


def make_reasoning_te(kind, ask, names, vals, attr, lab):
    if kind == "two_compare":
        a, b = names; va, vb = vals
        cmp = ">" if va > vb else ("<" if va < vb else "=")
        return f"{a} = {va}, {b} = {vb}. {va} {cmp} {vb}."
    if kind == "two_yesno":
        a, b = names; va, vb = vals
        return f"{a} = {va}, {b} = {vb}."
    if kind == "three_order":
        parts = ", ".join(f"{n} = {v}" for n, v in zip(names, vals))
        order = sorted(zip(vals, names), reverse=True)
        chain = " > ".join(f"{n}({v})" for v, n in order)
        return f"{parts}. క్రమం: {chain}."
    if kind == "transitive":
        top, mid, bottom = names
        return f"{top} > {mid} మరియు {mid} > {bottom} కాబట్టి {top} > {mid} > {bottom}."
    return ""


def make_reasoning_ne(kind, ask, names, vals, attr, lab):
    if kind == "two_compare":
        a, b = names; va, vb = vals
        cmp = ">" if va > vb else ("<" if va < vb else "=")
        return f"{a} = {va}, {b} = {vb}. {va} {cmp} {vb}।"
    if kind == "two_yesno":
        a, b = names; va, vb = vals
        return f"{a} = {va}, {b} = {vb}।"
    if kind == "three_order":
        parts = ", ".join(f"{n} = {v}" for n, v in zip(names, vals))
        order = sorted(zip(vals, names), reverse=True)
        chain = " > ".join(f"{n}({v})" for v, n in order)
        return f"{parts}। क्रम: {chain}।"
    if kind == "transitive":
        top, mid, bottom = names
        return f"{top} > {mid} र {mid} > {bottom} भएकाले {top} > {mid} > {bottom}।"
    return ""


def generate_example(lang, split, template, names_pool, rng, counter):
    attr = template["attribute"]
    kind = template["kind"]
    ask = template["ask"]
    lab = (ATTR_LABEL_TE if lang == "te" else ATTR_LABEL_NE)[attr]

    if kind in ("two_compare", "two_yesno"):
        names = rng.sample(names_pool, 2)
        allow_eq = 0.15 if kind in ("two_compare", "two_yesno") else 0.0
        vals = sample_values(attr, 2, rng, allow_equal_prob=allow_eq)
        text = template["text"].format(A=names[0], B=names[1], va=vals[0], vb=vals[1])
        if kind == "two_compare":
            ans = answer_two_compare(ask, names, vals, lang)
        else:
            ans = answer_two_yesno(ask, vals, lang)
        reasoning = (make_reasoning_te if lang == "te" else make_reasoning_ne)(
            kind, ask, names, vals, attr, lab)

    elif kind == "three_order":
        names = rng.sample(names_pool, 3)
        vals = sample_values(attr, 3, rng)
        text = template["text"].format(A=names[0], B=names[1], C=names[2],
                                        va=vals[0], vb=vals[1], vc=vals[2])
        ans = answer_three_order(ask, names, vals)
        reasoning = (make_reasoning_te if lang == "te" else make_reasoning_ne)(
            kind, ask, names, vals, attr, lab)

    elif kind == "transitive":
        names = rng.sample(names_pool, 3)
        A, B, C = names
        text = template["text"].format(A=A, B=B, C=C)
        if ask == "max":
            ans = A
        elif ask == "min":
            ans = C
        else:  # compare_ends: A vs C -> A is greater since A>B>C
            ans = A
        reasoning = (make_reasoning_te if lang == "te" else make_reasoning_ne)(
            kind, ask, (A, B, C), None, attr, lab)
        vals = None
        names = [A, B, C]
    else:
        raise ValueError(kind)

    counter[0] += 1
    uid = f"{lang}-{split}-{counter[0]:06d}"
    return Example(
        uid=uid, lang=lang, split=split, template_id=template["id"], kind=kind,
        attribute=attr, entities=names, values=vals, question=text,
        answer=ans, reasoning=reasoning,
    )


# --------------------------------------------------------------------------
# 7. DRIVER
# --------------------------------------------------------------------------
def build_corpus(lang, names_all, templates_all, rng, sizes):
    name_splits = split_pool(names_all, NAME_SPLIT_FRACTIONS, random.Random(rng.random()))
    tmpl_splits = split_pool(templates_all, TEMPLATE_SPLIT_FRACTIONS, random.Random(rng.random()))

    corpus = {"train": [], "val": [], "test": []}
    seen_keys = set()
    counter = [0]

    for split, n_target in sizes.items():
        names_pool = name_splits[split]
        templates_pool = tmpl_splits[split]
        attempts = 0
        while len(corpus[split]) < n_target and attempts < n_target * 20:
            attempts += 1
            template = rng.choice(templates_pool)
            ex = generate_example(lang, split, template, names_pool, rng, counter)
            key = (ex.template_id, tuple(ex.entities), tuple(ex.values) if ex.values else None)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            corpus[split].append(ex)

    meta = {
        "name_splits": {k: v for k, v in name_splits.items()},
        "template_splits": {k: [t["id"] for t in v] for k, v in tmpl_splits.items()},
    }
    return corpus, meta


def write_jsonl(path, examples):
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            row = {
                "id": ex.uid,
                "language": ex.lang,
                "split": ex.split,
                "template_id": ex.template_id,
                "template_kind": ex.kind,
                "attribute": ex.attribute,
                "entities": ex.entities,
                "values": ex.values,
                "question": ex.question,
                "answer": ex.answer,
                "reasoning": ex.reasoning,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    master_rng = random.Random(SEED)

    templates_te = build_templates_te()
    templates_ne = build_templates_ne()

    corpus_te, meta_te = build_corpus("te", TELUGU_NAMES, templates_te,
                                       random.Random(SEED + 1), SPLIT_SIZES)
    corpus_ne, meta_ne = build_corpus("ne", NEPALI_NAMES, templates_ne,
                                       random.Random(SEED + 2), SPLIT_SIZES)

    for lang, corpus in (("te", corpus_te), ("ne", corpus_ne)):
        for split, examples in corpus.items():
            write_jsonl(OUT_DIR / f"{lang}_{split}.jsonl", examples)

    # ---- stats / leakage report ----
    report = {}
    for lang, corpus, templates, meta, names_all in (
        ("te", corpus_te, templates_te, meta_te, TELUGU_NAMES),
        ("ne", corpus_ne, templates_ne, meta_ne, NEPALI_NAMES),
    ):
        sizes = {s: len(v) for s, v in corpus.items()}
        kind_counts = {}
        for s, exs in corpus.items():
            for ex in exs:
                kind_counts.setdefault(s, {}).setdefault(ex.kind, 0)
                kind_counts[s][ex.kind] += 1

        name_overlap_train_test = set(meta["name_splits"]["train"]) & set(meta["name_splits"]["test"])
        tmpl_overlap_train_test = set(meta["template_splits"]["train"]) & set(meta["template_splits"]["test"])

        train_q = set(ex.question for ex in corpus["train"])
        test_q = set(ex.question for ex in corpus["test"])
        q_overlap = train_q & test_q

        # NEW: report how many tie-case (equal-word) answers exist per split,
        # so you can see the corrected token actually being used.
        equal_word = EQUAL_WORD[lang]
        equal_answer_counts = {
            s: sum(1 for ex in exs if ex.kind == "two_compare" and ex.answer == equal_word)
            for s, exs in corpus.items()
        }

        report[lang] = {
            "total_templates": len(templates),
            "template_split_counts": {s: len(v) for s, v in meta["template_splits"].items()},
            "name_pool_size": len(names_all),
            "name_split_counts": {s: len(v) for s, v in meta["name_splits"].items()},
            "example_counts": sizes,
            "kind_counts": kind_counts,
            "name_overlap_train_test": sorted(name_overlap_train_test),
            "template_overlap_train_test": sorted(tmpl_overlap_train_test),
            "exact_question_overlap_train_test": len(q_overlap),
            "two_compare_tie_answer_counts": equal_answer_counts,
        }

    with open(OUT_DIR / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()