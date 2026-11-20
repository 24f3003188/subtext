"""Score claim-file families: per-item accuracy AND worst-case family accuracy (DynaMath-style:
a family/question counts only if EVERY variant is right). Usage: python score3.py out3"""
import json, sys
from collections import defaultdict
from pathlib import Path

from score2 import ok

HERE = Path(__file__).parent


def main():
    out = HERE / (sys.argv[1] if len(sys.argv) > 1 else "out3")
    gold = json.loads((out / "answers_private.json").read_text())
    groups = defaultdict(dict)       # merge sharded runs: results_vision_<model>_A.json + _B.json
    for f in sorted(out.glob("results_vision_*.json")):
        name = f.stem.replace("results_vision_", "")
        if name[-2:] in ("_A", "_B", "_C", "_D"):
            name = name[:-2]
        groups[name].update({p["id"]: p for p in json.loads(f.read_text())})
    for name, preds in groups.items():
        print(f"\n=== {name}  ({sum(g['id'] in preds for g in gold)}/{len(gold)} answered) ===")
        fam = defaultdict(list)      # (qkey, family) -> [bool]
        per_q = defaultdict(list)
        for g in gold:
            if g["id"] not in preds:
                continue
            c = ok(preds[g["id"]].get("answer", ""), g)
            fam[(g["qkey"], g["family"])].append(c)
            per_q[g["qkey"]].append(c)
        print(f"{'question':12} {'item acc':>10} {'worst-case (family)':>22}")
        all_items, all_fams = [], []
        for q in dict.fromkeys(g["qkey"] for g in gold):
            fams = [all(v) for (k, _), v in fam.items() if k == q]
            items = per_q[q]
            all_items += items; all_fams += fams
            print(f"{q:12} {sum(items):>3}/{len(items):<3} {sum(items)/max(len(items),1):>4.0%}"
                  f"   {sum(fams):>3}/{len(fams):<3} {sum(fams)/max(len(fams),1):>4.0%}")
        print(f"{'ALL':12} {sum(all_items):>3}/{len(all_items):<3} {sum(all_items)/max(len(all_items),1):>4.0%}"
              f"   {sum(all_fams):>3}/{len(all_fams):<3} {sum(all_fams)/max(len(all_fams),1):>4.0%}")
        for g in gold:
            p = preds.get(g["id"])
            if p and not ok(p.get("answer", ""), g):
                print(f"   ✗ {g['file']} {g['family']}/{g['variant']} {g['qkey']:10} said {str(p.get('answer'))[:40]!r:44}"
                      f" gold {g['answer']!r}")


if __name__ == "__main__":
    main()
