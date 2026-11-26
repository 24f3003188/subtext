"""Score every results_vision_*.json (and the OCR leak test) in an out dir.
Usage: python score2.py out2"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def norm(s, typ):
    s = str(s).lower().strip()
    if typ == "set":
        return frozenset(re.sub(r"[^a-z0-9]", "", p) for p in re.split(r"[,;&]|\band\b", s) if p.strip())
    if typ == "number":
        return re.sub(r"[^0-9]", "", s.split(".")[0])
    s = re.sub(r"\b(inr|rs|item|no|number|line)\b\.?", "", s)
    return re.sub(r"[^a-z0-9\-]", "", s)


def ok(pred, g):
    if g["answer"] == "CANNOT_DETERMINE":
        return "cannot" in str(pred).lower()
    return norm(pred, g["type"]) == norm(g["answer"], g["type"])


def summarise(name, gold, preds, extra=None):
    by = defaultdict(dict)
    for g in gold:
        by[(g["pid"], g["level"])][g["twin"]] = ok(preds.get(g["id"], {}).get("answer", ""), g)
    qids = sorted({q for q, _ in by}, key=lambda q: int(q[1:]))
    print(f"\n=== {name} ===")
    line1 = "      " + " ".join(f"{q:>5}" for q in qids)
    print(line1)
    tot = {}
    for lvl in ("clean", "fax"):
        cells, tc, pc = [], 0, 0
        for q in qids:
            a, b = by[(q, lvl)]["A"], by[(q, lvl)]["B"]
            tc += a + b; pc += a and b
            cells.append(("✓" if a else "✗") + ("✓" if b else "✗"))
        n = len(qids)
        tot[lvl] = (tc / (2 * n), pc / n)
        print(f"{lvl:5} " + " ".join(f"{c:>5}" for c in cells) +
              f"   item {tc}/{2*n}={tc/(2*n):.0%}  pair {pc}/{n}={pc/n:.0%}")
    return tot


def main():
    out = HERE / (sys.argv[1] if len(sys.argv) > 1 else "out2")
    gold = json.loads((out / "answers_private.json").read_text())
    gmap = {g["id"]: g for g in gold}
    print("Questions: " + "; ".join(sorted({f"{g['pid']}={g['reasoning']}" for g in gold}, key=lambda s: int(s[1:s.index('=')]))))
    for f in sorted(out.glob("results_vision_*.json")):
        preds = {p["id"]: p for p in json.loads(f.read_text())}
        summarise(f.stem.replace("results_vision_", "vision: "), gold, preds)
        for i, p in preds.items():
            g = gmap.get(i)
            if g and not ok(p.get("answer", ""), g):
                print(f"   ✗ {g['pid']}{g['twin']} {g['level']:5} said {p.get('answer')!r:28} conf {p.get('confidence')}  gold {g['answer']!r}")
    f = out / "results_ocr_leak.json"
    if f.exists():
        tg = json.loads((out / "ocr_texts_private.json").read_text())
        preds = {p["id"]: p for p in json.loads(f.read_text())}
        summarise("text-only on OCR (leak test; lower = better)", tg, preds)


if __name__ == "__main__":
    main()
