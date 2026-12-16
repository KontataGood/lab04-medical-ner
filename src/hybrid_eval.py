"""
Hybrid Regex + RuBERT evaluation for Lab 04.
Run from project root:
    python src/hybrid_eval.py

Uses only the synthetic challenge set defined in challenge_eval.py.
The hybrid prediction is the union of model and regex spans, prioritizing recall.
Overlapping predictions are retained for strict evaluation and counted separately;
resolve them before using the result for production masking.
"""
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from challenge_eval import build_rows, extract_entities
from rules_baseline import PATTERNS

MODEL_DIR = Path("outputs/rubert")
OUT_DIR = Path("reports")
MAX_LENGTH = 128

# rules_baseline.py contains these patterns in this order:
# email, phone, identifier. Map by position so this script is robust
# even if the terminal displays Cyrillic labels with a wrong code page.
REGEX_TYPES = ["ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР"]


def regex_entities(text):
    found = set()
    for (old_label, pattern), entity_type in zip(PATTERNS.items(), REGEX_TYPES):
        for match in pattern.finditer(text):
            found.add((match.start(), match.end(), entity_type))
    return found


def metrics(gold, pred, all_types):
    gold, pred = set(gold), set(pred)
    tp, fp, fn = len(gold & pred), len(pred - gold), len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_class = {}
    for typ in all_types:
        g = {x for x in gold if x[2] == typ}
        p = {x for x in pred if x[2] == typ}
        ctp, cfp, cfn = len(g & p), len(p - g), len(g - p)
        cp = ctp / (ctp + cfp) if ctp + cfp else 0.0
        cr = ctp / (ctp + cfn) if ctp + cfn else 0.0
        cf = 2 * cp * cr / (cp + cr) if cp + cr else 0.0
        per_class[typ] = {
            "tp": ctp, "fp": cfp, "fn": cfn,
            "precision": cp, "recall": cr, "f1": cf,
        }
    macro_f1 = sum(x["f1"] for x in per_class.values()) / len(per_class) if per_class else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "micro_precision": precision, "micro_recall": recall,
        "micro_f1": f1, "macro_f1": macro_f1,
        "per_class": per_class,
    }


def count_overlaps(spans):
    spans = sorted(spans)
    return sum(
        1 for i, a in enumerate(spans)
        for b in spans[i + 1:]
        if a[0] < b[1] and b[0] < a[1]
    )


def main():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    entity_types = sorted({
        label.split("-", 1)[1]
        for label in model.config.id2label.values()
        if label != "O" and "-" in label
    })

    rows = build_rows()
    all_gold, all_regex, all_model, all_hybrid = set(), set(), set(), set()
    # Metrics are accumulated per record, not globally across records,
    # because identical offsets in different texts are different entities.
    totals = {
        name: {"tp": 0, "fp": 0, "fn": 0}
        for name in ("regex", "rubert", "hybrid")
    }
    per_class_totals = {
        name: {t: {"tp": 0, "fp": 0, "fn": 0} for t in entity_types}
        for name in totals
    }
    errors = []
    overlap_records = 0
    overlap_spans = 0

    for row in rows:
        text = row["text"]
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        regex_pred = regex_entities(text)

        enc = tokenizer(
            text, return_offsets_mapping=True, truncation=True,
            max_length=MAX_LENGTH, return_tensors="pt"
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            pred_ids = model(**enc).logits.argmax(-1)[0].cpu().tolist()
        model_pred = extract_entities(pred_ids, offsets, id2label)

        # Recall-oriented union: preserve every entity found by either method.
        hybrid_pred = set(regex_pred) | set(model_pred)
        overlap_count = count_overlaps(hybrid_pred)
        if overlap_count:
            overlap_records += 1
            overlap_spans += overlap_count

        for name, pred in (
            ("regex", regex_pred),
            ("rubert", model_pred),
            ("hybrid", hybrid_pred),
        ):
            tp = len(gold & pred)
            fp = len(pred - gold)
            fn = len(gold - pred)
            totals[name]["tp"] += tp
            totals[name]["fp"] += fp
            totals[name]["fn"] += fn
            for typ in entity_types:
                g = {x for x in gold if x[2] == typ}
                p = {x for x in pred if x[2] == typ}
                c = per_class_totals[name][typ]
                c["tp"] += len(g & p)
                c["fp"] += len(p - g)
                c["fn"] += len(g - p)

        if hybrid_pred != gold:
            errors.append({
                "id": row["id"],
                "text": text,
                "gold": [
                    {"start": a, "end": b, "type": t, "text": text[a:b]}
                    for a, b, t in sorted(gold)
                ],
                "regex": [
                    {"start": a, "end": b, "type": t, "text": text[a:b]}
                    for a, b, t in sorted(regex_pred)
                ],
                "rubert": [
                    {"start": a, "end": b, "type": t, "text": text[a:b]}
                    for a, b, t in sorted(model_pred)
                ],
                "hybrid": [
                    {"start": a, "end": b, "type": t, "text": text[a:b]}
                    for a, b, t in sorted(hybrid_pred)
                ],
            })

    results = {}
    for name in totals:
        t = totals[name]
        p = t["tp"] / (t["tp"] + t["fp"]) if t["tp"] + t["fp"] else 0.0
        r = t["tp"] / (t["tp"] + t["fn"]) if t["tp"] + t["fn"] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per_class = {}
        for typ, c in per_class_totals[name].items():
            cp = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
            cr = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
            cf = 2 * cp * cr / (cp + cr) if cp + cr else 0.0
            per_class[typ] = {**c, "precision": cp, "recall": cr, "f1": cf}
        macro = sum(x["f1"] for x in per_class.values()) / len(per_class) if per_class else 0.0
        results[name] = {
            **t, "micro_precision": p, "micro_recall": r,
            "micro_f1": f, "macro_f1": macro, "per_class": per_class,
        }

    output = {
        "experiment": "recall_oriented_union_regex_rubert",
        "device": str(device),
        "records": len(rows),
        "positive_records": sum(bool(r["entities"]) for r in rows),
        "negative_records": sum(not r["entities"] for r in rows),
        "results": results,
        "hybrid_overlap_records": overlap_records,
        "hybrid_overlapping_span_pairs": overlap_spans,
        "error_count": len(errors),
        "note": (
            "Synthetic challenge evaluation only. Hybrid is a recall-oriented union. "
            "Overlapping spans are retained for evaluation and must be resolved "
            "before masking; results are not clinical validation."
        ),
    }
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "hybrid_results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "hybrid_errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print("Saved: reports/hybrid_results.json")
    print("Saved: reports/hybrid_errors.json")


if __name__ == "__main__":
    main()
