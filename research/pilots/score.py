"""Score blind results against private answers. Usage: python pilot/score.py"""
import json, re
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent / "out"


def norm(s):
    s = str(s).lower().strip()
    if "," in s and not re.fullmatch(r"[\d,\.]+", s):          # set answer
        return frozenset(p.strip() for p in s.split(",") if p.strip())
    s = re.sub(r"(inr|rs\.?|₹|line|item|no\.?|number)", "", s)
    s = re.sub(r"[^a-z0-9\-]", "", s)
    return s


def correct(pred, gold):
    return norm(pred) == norm(gold)


def table(rows, key_fn, label):
    by = defaultdict(dict)
    for r in rows:
        by[(r["pid"], r["level"])][r["twin"]] = r
    pids = sorted({p for p, _ in by}, key=lambda p: int(p[1:]))
    print(f"\n=== {label} ===")
    print(f"{'pair':5} {'clean A/B':10} {'fax A/B':10}")
    tot = defaultdict(lambda: [0, 0, 0])  # level -> [twin_correct, pair_correct, n_pairs]
    for p in pids:
        line = f"{p:5} "
        for lvl in ("clean", "fax"):
            a, b = by[(p, lvl)].get("A"), by[(p, lvl)].get("B")
            ca, cb = key_fn(a), key_fn(b)
            tot[lvl][0] += ca + cb; tot[lvl][1] += ca and cb; tot[lvl][2] += 1
            line += f"{'✓' if ca else '✗'}/{'✓' if cb else '✗'}        "
        print(line)
    for lvl, (tc, pc, n) in tot.items():
        print(f"{lvl:6} item acc {tc}/{2*n} = {tc/(2*n):.0%}   pair acc {pc}/{n} = {pc/n:.0%}")


def main():
    gold = {g["image"]: g for g in json.loads((OUT / "answers_private.json").read_text())}
    for name in ("results_vision_default", "results_vision_haiku"):
        f = OUT / f"{name}.json"
        if not f.exists():
            print(f"(missing {f.name})"); continue
        preds = {p["image"]: p for p in json.loads(f.read_text())}
        rows = []
        for img, g in gold.items():
            p = preds.get(img, {"answer": "", "confidence": 0})
            rows.append({**g, "pred": p["answer"], "conf": p.get("confidence")})
        table(rows, lambda r: correct(r["pred"], r["answer"]), name)
        wrong = [r for r in rows if not correct(r["pred"], r["answer"])]
        for r in wrong:
            print(f"   ✗ {r['pid']}{r['twin']} {r['level']}: said {r['pred']!r} (conf {r['conf']}), gold {r['answer']!r}")

    f = OUT / "results_ocr_leak.json"
    if f.exists():
        gold_t = {t["id"]: t for t in json.loads((OUT / "ocr_texts_private.json").read_text())}
        preds = {p["id"]: p for p in json.loads(f.read_text())}
        rows = [{**t, "pred": preds[i]["answer"], "det": preds[i].get("determinable"),
                 "ev": preds[i].get("evidence")} for i, t in gold_t.items() if i in preds]
        table(rows, lambda r: correct(r["pred"], r["answer"]), "OCR-text-only (leak test)")
        leaks = [r for r in rows if r["det"] and correct(r["pred"], r["answer"])]
        print(f"   claimed-determinable AND correct: {len(leaks)}/{len(rows)}")
        for r in leaks:
            print(f"   LEAK? {r['pid']}{r['twin']} {r['level']}: {r['pred']!r} via {r['ev']!r}")


if __name__ == "__main__":
    main()
