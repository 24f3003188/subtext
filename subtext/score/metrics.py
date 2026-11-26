"""Scores per model: item accuracy, worst-case family accuracy, breakdowns, abstention, bootstrap CIs.

Worst-case (DynaMath-style): a (family, template, capture) cell counts as solved only if the model is right
on EVERY variant of that family - twins differ only in their marks, so guessing or ignoring marks fails here.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .checkers import check


def load_tasks(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]


def load_results(run: Path) -> dict[str, dict[str, dict]]:
    out = {}
    for f in sorted((run / "results").glob("*.jsonl")):
        out[f.stem] = {r["id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}
    return out


def _acc(rows) -> dict:
    n = len(rows)
    return {"n": n, "acc": round(sum(r["correct"] for r in rows) / n, 4) if n else None}


def _bootstrap(rows, key="file_id", iters=1000, seed=0) -> list[float]:
    """95% CI of item accuracy, resampling whole claim files (questions within a file are correlated)."""
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r["correct"])
    files = list(by)
    if len(files) < 2:
        return [None, None]
    rng = random.Random(seed)
    stats = []
    for _ in range(iters):
        pick = [c for f in rng.choices(files, k=len(files)) for c in by[f]]
        stats.append(sum(pick) / len(pick))
    stats.sort()
    return [round(stats[int(0.025 * iters)], 4), round(stats[int(0.975 * iters)], 4)]


def score_model(tasks: list[dict], results: dict[str, dict], specs: dict | None = None) -> dict:
    """specs: file_id -> ClaimFile (enables counterfactual error attribution of wrong answers)."""
    from subtext.rules.solver import load_pack
    from subtext.score.attribution import attribute, total_consistency

    rows = []
    for t in tasks:
        r = results.get(t["id"])
        if r is None:
            continue
        v = check(r.get("answer"), t["answer"], t["answer_type"], t.get("options"))
        rows.append(
            {
                **{
                    k: t[k]
                    for k in (
                        "id",
                        "file_id",
                        "family",
                        "variant",
                        "template",
                        "answer_type",
                        "reasoning",
                        "relabelled",
                    )
                },
                "capture": f"{t['capture']['profile']}{t['capture']['strength']:g}",
                "channels": t["channels"],
                "gold": t["answer"],
                "pred": r.get("answer"),
                "kind": v.kind,
                "correct": v.correct,
                "jaccard": v.jaccard,
                "error": r.get("error"),
                "pack": t["pack"],
                "attribution": [],
            }
        )
    if specs:  # explain every wrong answer
        by_doc = defaultdict(dict)
        for row in rows:
            by_doc[(row["file_id"], row["capture"])][row["template"]] = row
        for row in rows:
            cf = specs.get(row["file_id"])
            if cf is None or row["kind"] != "wrong" or row["relabelled"]:
                continue
            row["attribution"] = attribute(cf, load_pack(row["pack"]), row["template"], row["pred"] or "")
            if row["template"] == "total_admissible":
                own = by_doc[(row["file_id"], row["capture"])].get("disallowed_lines")
                if own:
                    tc = total_consistency(cf, row["pred"] or "", own["pred"] or "")
                    if tc:
                        row["attribution"].append(tc)
    if not rows:
        return {"answered": 0}

    def by(field):
        g = defaultdict(list)
        for r in rows:
            for k in r[field] if isinstance(r[field], list) else [r[field]]:
                g[k].append(r)
        return {k: _acc(v) for k, v in sorted(g.items())}

    cells = defaultdict(list)
    for r in rows:
        cells[(r["family"], r["template"], r["capture"])].append(r["correct"])
    wc_rows = [{"capture": c, "template": t, "solved": all(v)} for (f, t, c), v in cells.items() if len(v) > 1]

    def wc(group):
        g = defaultdict(list)
        for w in wc_rows:
            g[w[group]].append(w["solved"])
        return {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(g.items())}

    kinds = defaultdict(int)
    for r in rows:
        kinds[r["kind"]] += 1
    sets = [r["jaccard"] for r in rows if r["jaccard"] is not None]
    relab = [r for r in rows if r["relabelled"]]
    return {
        "answered": len(rows),
        "item": {**_acc(rows), "ci95": _bootstrap(rows)},
        "worst_case": {
            "n": len(wc_rows),
            "acc": round(sum(w["solved"] for w in wc_rows) / len(wc_rows), 4) if wc_rows else None,
            "by_capture": wc("capture"),
            "by_template": wc("template"),
        },
        "by_template": by("template"),
        "by_capture": by("capture"),
        "by_channel": by("channels"),
        "by_reasoning": by("reasoning"),
        "verdicts": dict(kinds),
        "set_mean_jaccard": round(sum(sets) / len(sets), 4) if sets else None,
        "abstention": {
            "cannot_determine_items": len(relab),
            "correct_abstentions": sum(r["correct"] for r in relab),
            "false_abstentions": kinds.get("abstain", 0),
        },
        "api_errors": sum(1 for r in rows if r["error"] and r["error"] != "parse"),
        "error_modes": _error_modes(rows),
        "rows": rows,
    }


def _error_modes(rows) -> dict:
    """Counts of attribution labels among wrong answers, grouped by template."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for lab in r.get("attribution", []):
            out[r["template"]][lab] += 1
    return {t: dict(sorted(v.items(), key=lambda kv: -kv[1])) for t, v in sorted(out.items())}


def load_specs(run: Path) -> dict:
    from subtext.spec.models import ClaimFile

    d = run / "private" / "specs"
    return (
        {f.stem: ClaimFile.model_validate_json(f.read_text(encoding="utf-8")) for f in d.glob("*.json")}
        if d.exists()
        else {}
    )


def score_run(run: Path) -> dict:
    run = Path(run)
    tasks = load_tasks(run)
    specs = load_specs(run)
    out = {m: score_model(tasks, res, specs) for m, res in load_results(run).items()}
    (run / "findings").mkdir(exist_ok=True)
    slim = {m: {k: v for k, v in s.items() if k != "rows"} for m, s in out.items()}
    (run / "findings" / "scores.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")
    (run / "findings" / "verdicts.jsonl").write_text(
        "".join(json.dumps({"model": m, **r}) + "\n" for m, s in out.items() for r in s.get("rows", [])),
        encoding="utf-8",
    )
    return out
