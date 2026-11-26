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
    from subtext.score.attribution import attribute, line_errors, summarise_line_errors, total_consistency

    rows = []
    for t in tasks:
        r = results.get(t["id"])
        # no reply at all (network/rate-limit/API error) is not the model's answer: leave it out. An unreadable
        # reply ("parse") is the model's fault and is scored as wrong.
        if r is None or (r.get("error") and r.get("error") != "parse"):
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
                "line_errors": [],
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
            pack = load_pack(row["pack"])
            row["attribution"] = attribute(cf, pack, row["template"], row["pred"] or "")
            row["line_errors"] = line_errors(cf, pack, row["template"], row["pred"] or "")
            if row["attribution"] == ["unexplained"]:
                coarse = summarise_line_errors(row["line_errors"])
                if coarse:
                    row["attribution"] = [coarse]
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
        "mark_recall": _mark_recall(rows, specs) if specs else {},
        "rows": rows,
    }


def _error_modes(rows) -> dict:
    """Counts of attribution labels among wrong answers, grouped by template."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for lab in r.get("attribution", []):
            out[r["template"]][lab] += 1
    return {t: dict(sorted(v.items(), key=lambda kv: -kv[1])) for t, v in sorted(out.items())}


def _mark_recall(rows, specs) -> dict:
    """Per mark kind: of the lines that mark made disallowed/queried, how many the model listed.
    Uses the set questions (disallowed_lines, queried_lines), where every line is judged on its own."""
    from subtext.rules import solver as S
    from subtext.rules.solver import load_pack
    from subtext.score.attribution import _decisive_kind
    from subtext.score.checkers import norm_set

    hits: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["template"] not in ("disallowed_lines", "queried_lines") or r["relabelled"]:
            continue
        cf = specs.get(r["file_id"])
        s = norm_set(r["pred"] or "")
        if cf is None or s is None:
            continue
        pred = {int(x) for x in s if x.isdigit()}
        pack = load_pack(r["pack"])
        solve = S.solve_disallowed if r["template"] == "disallowed_lines" else S.solve_queried
        for sl in solve(cf, pack).detail["sls"]:
            kind = _decisive_kind(cf.variant.bill_marks[sl], pack)
            hits[kind]["all"].append(sl in pred)
            hits[kind][r["capture"]].append(sl in pred)
    return {
        k: {c: {"n": len(v), "recall": round(sum(v) / len(v), 4)} for c, v in sorted(d.items())}
        for k, d in sorted(hits.items())
    }


def load_specs(run: Path) -> dict:
    from subtext.spec.models import ClaimFile

    d = run / "private" / "specs"
    return (
        {f.stem: ClaimFile.model_validate_json(f.read_text(encoding="utf-8")) for f in d.glob("*.json")}
        if d.exists()
        else {}
    )


def shared_subsets(out: dict) -> list[dict]:
    """Fair comparisons when models answered different amounts (e.g. a pricier model on a sample): for every
    model that covered fewer questions than the widest one, score all models on exactly that model's questions."""
    sets = {m: {r["id"] for r in s.get("rows", [])} for m, s in out.items() if s.get("rows")}
    real = {m: v for m, v in sets.items() if not m.startswith("~")}
    if not real:
        return []
    widest = max(len(v) for v in real.values())
    res, seen = [], set()
    for basis, ids in sorted(real.items(), key=lambda kv: len(kv[1])):
        if len(ids) == widest or frozenset(ids) in seen:
            continue
        seen.add(frozenset(ids))
        scores = {}
        for m, v in sets.items():
            if ids <= v:
                rows = [r for r in out[m]["rows"] if r["id"] in ids]
                caps = defaultdict(list)
                for r in rows:
                    caps[r["capture"]].append(r["correct"])
                scores[m] = {
                    **_acc(rows),
                    "ci95": _bootstrap(rows),
                    "by_capture": {c: round(sum(x) / len(x), 4) for c, x in sorted(caps.items())},
                }
        res.append({"basis": basis, "items": len(ids), "scores": scores})
    return res


def score_run(run: Path) -> dict:
    run = Path(run)
    tasks = load_tasks(run)
    specs = load_specs(run)
    results = load_results(run)
    out = {m: score_model(tasks, res, specs) for m, res in results.items()}
    if specs and results:  # G5 blind baselines (free, deterministic) on the same questions the models answered
        from subtext.validate.baselines import baseline_results

        answered = {i for res in results.values() for i in res}
        same = [t for t in tasks if t["id"] in answered]
        # majority answers come from the WHOLE package; scored only on the questions the models answered
        for name, res in baseline_results(tasks, specs).items():
            out[name] = score_model(same, {i: r for i, r in res.items() if i in answered}, specs)
    (run / "findings").mkdir(exist_ok=True)
    (run / "findings" / "shared_subsets.json").write_text(json.dumps(shared_subsets(out), indent=1), encoding="utf-8")
    slim = {m: {k: v for k, v in s.items() if k != "rows"} for m, s in out.items()}
    (run / "findings" / "scores.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")
    (run / "findings" / "verdicts.jsonl").write_text(
        "".join(json.dumps({"model": m, **r}) + "\n" for m, s in out.items() for r in s.get("rows", [])),
        encoding="utf-8",
    )
    return out
