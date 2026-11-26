"""G5 blind baselines: how far can you get WITHOUT reading the reviewer's ink? Costs nothing, calls no model.

printed-only   a perfect reader of everything except the variant (annotation) layer: it reads every printed
               word and every pre-filled handwritten entry exactly, but sees no ticks, strikes, stamps, NME notes,
               circles, margin marks or insured/witness signatures. It answers with the same solver as the gold.
majority       always gives the most common gold answer for that question template across the package.

If a model barely beats these, it is not reading the marks. Questions the printed-only reader gets right are
reported as not requiring the annotation layer (handwriting/printed consistency questions are expected there).
"""

from __future__ import annotations

from collections import Counter, defaultdict

from subtext.questions.templates import TEMPLATES
from subtext.rules.solver import load_pack
from subtext.spec.models import ClaimFile, FormAnswer

BASELINES = ("~printed-only", "~majority")


def strip_annotations(cf: ClaimFile) -> ClaimFile:
    """The claim file as seen by a reader blind to the variant ink layer."""
    c = cf.model_copy(deep=True)
    v = c.variant
    v.bill_marks, v.pharmacy_marks, v.mark_style = {}, {}, {}
    v.form = {k: FormAnswer() for k in v.form}
    v.insured_signed = v.witness_signed = False
    v.docs_ticked = []
    return c


def printed_only_answer(cf: ClaimFile, template: str, pack_id: str) -> str:
    return TEMPLATES[template].solve(strip_annotations(cf), load_pack(pack_id)).value


def baseline_results(tasks: list[dict], specs: dict[str, ClaimFile]) -> dict[str, dict[str, dict]]:
    """Result dicts shaped like a model's (id -> {'id', 'answer'}), one per baseline."""
    printed, majority = {}, {}
    modes: dict[str, Counter] = defaultdict(Counter)
    for t in tasks:
        if not t["relabelled"]:
            modes[t["template"]][t["answer"]] += 1
    cache: dict[tuple, str] = {}
    for t in tasks:
        cf = specs.get(t["file_id"])
        if cf is not None:
            key = (t["file_id"], t["template"], t["pack"])
            if key not in cache:
                cache[key] = printed_only_answer(cf, t["template"], t["pack"])
            printed[t["id"]] = {"id": t["id"], "answer": cache[key]}
        m = modes.get(t["template"])
        if m:
            majority[t["id"]] = {"id": t["id"], "answer": m.most_common(1)[0][0]}
    return {"~printed-only": printed, "~majority": majority}


def necessity(tasks: list[dict], specs: dict[str, ClaimFile]) -> dict:
    """Share of questions per template whose answer the printed-only reader gets exactly right (lower = the
    annotation layer is more necessary). Uses the same deterministic checkers as model scoring."""
    from subtext.score.checkers import check

    res = baseline_results(tasks, specs)["~printed-only"]
    by: dict[str, list[bool]] = defaultdict(list)
    for t in tasks:
        r = res.get(t["id"])
        if r is not None and not t["relabelled"]:
            by[t["template"]].append(check(r["answer"], t["answer"], t["answer_type"], t.get("options")).correct)
    out = {k: {"n": len(v), "printed_only_acc": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())}
    allv = [x for v in by.values() for x in v]
    out["_all"] = {"n": len(allv), "printed_only_acc": round(sum(allv) / len(allv), 4) if allv else None}
    return out
