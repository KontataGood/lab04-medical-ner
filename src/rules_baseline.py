import json, re
from pathlib import Path
PATTERNS = {
 "ПОЧТА": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
 "ТЕЛЕФОН": re.compile(r"\+7\s?9\d{2}\s?\d{3}-\d{2}-\d{2}"),
 "ИДЕНТИФИКАТОР": re.compile(r"\bMED-\d{6}\b"),
}
def main():
    gold_total = pred_total = correct = 0
    for line in Path("data/synthetic.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        gold = {(e["start"],e["end"],e["type"]) for e in row["entities"]}
        pred = set()
        for typ, pat in PATTERNS.items():
            pred.update((m.start(),m.end(),typ) for m in pat.finditer(row["text"]))
        gold_total += len(gold); pred_total += len(pred); correct += len(gold & pred)
    p = correct/pred_total if pred_total else 0
    r = correct/gold_total if gold_total else 0
    f = 2*p*r/(p+r) if p+r else 0
    print(f"Entity strict P={p:.4f} R={r:.4f} F1={f:.4f}")
if __name__ == "__main__": main()
