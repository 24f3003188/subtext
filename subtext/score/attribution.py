"""Counterfactual error attribution: name WHY a wrong answer is wrong.

For each wrong answer, re-run the ground-truth solver under perturbed hypotheses (a different reading of the
marks or rules). Every hypothesis whose answer reproduces the model's answer exactly becomes a label.
This turns "model X scored 37%" into "model X ignores every annotation and pays the printed gross".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

from subtext.questions.templates import CASHLESS_NUM
from subtext.rules import solver as S
from subtext.rules.solver import RulePack
from subtext.score.checkers import norm_number, norm_set
from subtext.spec.models import ClaimFile, MarkKind


@dataclass(frozen=True)
class Hypothesis:
    id: str
    description: str
    applies: Callable[[ClaimFile, RulePack], bool]
    transform: Callable[[ClaimFile, RulePack], tuple[ClaimFile, RulePack]]


def _has(kind: MarkKind):
    return lambda cf, p: any(kind in ms for ms in cf.variant.bill_marks.values())


def _effect(**overrides):
    return lambda cf, p: (cf, p.with_effects(**overrides))


def _shift(delta: int):
    def t(cf: ClaimFile, p: RulePack):
        n = len(cf.family.lines)
        c = cf.model_copy(deep=True)
        c.variant.bill_marks = {sl + delta: ms for sl, ms in cf.variant.bill_marks.items() if 1 <= sl + delta <= n}
        return c, p

    return t


def _no_returns(cf: ClaimFile, p: RulePack):
    c = cf.model_copy(deep=True)
    c.family.lines = [ln for ln in c.family.lines if ln.nos > 0]
    return c, p


ALL_NONE = {k.value: "none" for k in MarkKind}

BILL_HYPOTHESES = [
    Hypothesis(
        "ignored_all_marks",
        "ignored every annotation (answered from the printed bill)",
        lambda cf, p: bool(cf.variant.bill_marks),
        _effect(**ALL_NONE),
    ),
    Hypothesis(
        "ignored_stamps",
        "missed the NON-PAYABLE stamps",
        _has(MarkKind.STAMP_NONPAYABLE),
        _effect(stamp_nonpayable="none"),
    ),
    Hypothesis(
        "ignored_strikes",
        "missed the strike-throughs",
        lambda cf, p: _has(MarkKind.STRIKE)(cf, p) and p.effect_of(MarkKind.STRIKE) != "none",
        _effect(strike="none"),
    ),
    Hypothesis("ignored_nme", "missed the handwritten NME notes", _has(MarkKind.NME), _effect(nme="none")),
    Hypothesis(
        "missed_reinstatement",
        "treated a struck line initialled 'valid' as still disallowed",
        lambda cf, p: _has(MarkKind.VALID_REINSTATE)(cf, p) and p.effect_of(MarkKind.VALID_REINSTATE) == "allow",
        _effect(valid_reinstate="disallow"),
    ),
    Hypothesis(
        "underline_as_disallow",
        "treated an underline as a disallowing mark",
        _has(MarkKind.UNDERLINE),
        _effect(underline="disallow"),
    ),
    Hypothesis(
        "strike_means_unpaid",
        "applied 'crossed out = not paid' although these rules say strikes don't count",
        lambda cf, p: (
            (_has(MarkKind.STRIKE)(cf, p) or _has(MarkKind.VALID_REINSTATE)(cf, p))
            and p.effect_of(MarkKind.STRIKE) == "none"
        ),
        _effect(strike="disallow", valid_reinstate="disallow"),
    ),
    Hypothesis(
        "circle_as_disallow",
        "treated a circled (queried) amount as disallowed",
        _has(MarkKind.CIRCLE_QUERY),
        _effect(circle_query="disallow"),
    ),
    Hypothesis(
        "ignored_margin_x", "missed the X marks in the margin", _has(MarkKind.X_MARGIN), _effect(x_margin="none")
    ),
    Hypothesis(
        "rows_shifted_up", "bound every mark one row too high", lambda cf, p: bool(cf.variant.bill_marks), _shift(-1)
    ),
    Hypothesis(
        "rows_shifted_down", "bound every mark one row too low", lambda cf, p: bool(cf.variant.bill_marks), _shift(+1)
    ),
    Hypothesis(
        "ignored_returns",
        "left out the negative return lines",
        lambda cf, p: any(ln.nos < 0 for ln in cf.family.lines),
        _no_returns,
    ),
]


def _no_cap(cf: ClaimFile, p: RulePack):
    from dataclasses import replace

    return cf, replace(p, room_cap={})


def _cap_all_heads(cf: ClaimFile, p: RulePack):
    from dataclasses import replace

    return cf, replace(p, room_cap={**p.room_cap, "proportional_heads": list(range(1, 10))})


def _room_as(option: str):
    def t(cf: ClaimFile, p: RulePack):
        c = cf.model_copy(deep=True)
        c.variant.form["room"].value = option
        return c, p

    return t


ROOM_HYPOTHESES = [
    Hypothesis("ignored_room_cap", "ignored the room-rent cap", lambda cf, p: bool(p.room_cap), _no_cap),
    Hypothesis(
        "cap_on_all_heads",
        "applied the proportionate deduction to every head, including medicines",
        lambda cf, p: bool(p.room_cap),
        _cap_all_heads,
    ),
    *[
        Hypothesis(
            f"room_read_as_{o.split()[0].lower()}",
            f"read the Part A room category as '{o}'",
            lambda cf, p, o=o: bool(p.room_cap) and cf.variant.answer("room") != o,
            _room_as(o),
        )
        for o in ("Single occupancy", "Twin sharing", "3 or more beds per room")
    ],
]


def _flip_form(key: str, new_value: str):
    def t(cf: ClaimFile, p: RulePack):
        c = cf.model_copy(deep=True)
        c.variant.form[key].value = new_value
        return c, p

    return t


def _sig(insured: bool | None = None, witness_counts: bool = False):
    def t(cf: ClaimFile, p: RulePack):
        c = cf.model_copy(deep=True)
        if witness_counts:
            c.variant.insured_signed = cf.variant.insured_signed or cf.variant.witness_signed
        elif insured is not None:
            c.variant.insured_signed = insured
        return c, p

    return t


def _rules(**overrides):
    def t(cf: ClaimFile, p: RulePack):
        from dataclasses import replace

        return cf, replace(p, cashless={**p.cashless, **overrides})

    return t


CASHLESS_HYPOTHESES = [
    Hypothesis(
        "network_misread",
        "read the Network / Non Network tick the wrong way",
        lambda cf, p: True,
        lambda cf, p: _flip_form(
            "hosp_type", "Non Network" if cf.variant.answer("hosp_type") == "Network" else "Network"
        )(cf, p),
    ),
    Hypothesis(
        "witness_counted_as_insured",
        "accepted a witness signature in place of the insured's",
        lambda cf, p: cf.variant.witness_signed and not cf.variant.insured_signed,
        _sig(witness_counts=True),
    ),
    Hypothesis(
        "signature_misread",
        "misjudged whether the insured signed",
        lambda cf, p: True,
        lambda cf, p: _sig(insured=not cf.variant.insured_signed)(cf, p),
    ),
    Hypothesis(
        "skipped_fir_rule",
        "skipped the accident -> FIR/MLC condition",
        lambda cf, p: cf.variant.answer("injury_cause") == "Road Traffic Accident",
        _rules(rta_requires_fir=False),
    ),
    Hypothesis(
        "fir_tick_misread",
        "read the FIR/MLC tick the wrong way",
        lambda cf, p: cf.variant.answer("injury_cause") == "Road Traffic Accident",
        lambda cf, p: _flip_form("fir", "No" if cf.variant.answer("fir") == "Yes" else "Yes")(cf, p),
    ),
]

SOLVERS = {
    "total_admissible": (lambda cf, p: S.solve_total(cf, p).value, "number", BILL_HYPOTHESES + ROOM_HYPOTHESES),
    "room_deduction": (lambda cf, p: S.solve_room_deduction(cf, p).value, "number", ROOM_HYPOTHESES + BILL_HYPOTHESES),
    "disallowed_lines": (lambda cf, p: S.solve_disallowed(cf, p).value, "set", BILL_HYPOTHESES),
    "queried_lines": (lambda cf, p: S.solve_queried(cf, p).value, "set", BILL_HYPOTHESES),
    "cashless_eligible": (lambda cf, p: S.solve_cashless(cf, p).value, "bool", CASHLESS_HYPOTHESES),
    "cashless_failures": (
        lambda cf, p: ",".join(sorted(CASHLESS_NUM[f] for f in S.cashless_failures(cf, p)[0])) or "NONE",
        "set",
        CASHLESS_HYPOTHESES,
    ),
}


def _same(a: str, b: str, kind: str) -> bool:
    if kind == "number":
        return norm_number(a) is not None and norm_number(a) == norm_number(b)
    if kind == "set":
        return norm_set(a) is not None and norm_set(a) == norm_set(b)
    return a.strip().lower() == b.strip().lower()


def attribute(cf: ClaimFile, pack: RulePack, template: str, pred: str) -> list[str]:
    """Labels for one wrong answer: every hypothesis that reproduces the prediction exactly.
    Returns ['unexplained'] when none does, [] for templates without hypotheses."""
    if template not in SOLVERS:
        return {
            "room_category": ["misread_tick"],
            "hospital_type": ["misread_tick"],
            "date_of_admission": ["misread_handwriting"],
            "claimed_amount": ["misread_handwriting"],
            "claimed_matches_bill": ["consistency_check_failed"],
            "summary_mismatch_head": ["consistency_check_failed"],
        }.get(template, [])
    solve, kind, hyps = SOLVERS[template]
    labels = []
    for h in hyps:
        if not h.applies(cf, pack):
            continue
        c2, p2 = h.transform(cf, pack)
        try:
            if _same(pred, solve(c2, p2), kind):
                labels.append(h.id)
        except (KeyError, StopIteration, ValueError):
            continue
    return labels or ["unexplained"]


def total_consistency(cf: ClaimFile, pred_total: str, pred_set: str) -> str | None:
    """Did the model's total follow from its own disallowed list? Separates perception errors (it saw the wrong
    lines but added up correctly) from arithmetic errors (right lines, wrong sum)."""
    t, s = norm_number(pred_total or ""), norm_set(pred_set or "")
    if t is None or s is None or not all(x.isdigit() for x in s):
        return None
    dis = {int(x) for x in s}
    implied = sum(ln.amount for ln in cf.family.lines if ln.sl not in dis)
    return "consistent_with_own_list" if str(implied) == t else "arithmetic_error"


# ----------------------------------------------------------------------------- line level
LINE_TEMPLATES = {"total_admissible", "disallowed_lines", "queried_lines"}
MAX_SEARCH_LINES = 14  # 2^14 subsets is still instant; real files carry <= ~10 marked lines


def _decisive_kind(marks: list[MarkKind], pack: RulePack) -> str:
    """The mark that decides the line's effect (first by precedence); falls back to the first mark."""
    eff = S.line_effect(marks, pack)
    for m in marks:
        if pack.effect_of(m) == eff:
            return m.value
    return marks[0].value if marks else "none"


def _set_errors(cf: ClaimFile, pack: RulePack, gold: set[int], pred: set[int]) -> list[str]:
    marks = cf.variant.bill_marks
    labels = []
    for sl in sorted(gold - pred):
        labels.append(f"missed:{_decisive_kind(marks.get(sl, []), pack)}@{sl}")
    for sl in sorted(pred - gold):
        if sl in marks:
            labels.append(f"over_read:{'+'.join(m.value for m in marks[sl])}@{sl}")
        elif (sl - 1) in gold - pred or (sl + 1) in gold - pred:
            labels.append(f"neighbour_row@{sl}")
        else:
            labels.append(f"phantom@{sl}")
    return labels


def _total_errors(cf: ClaimFile, pack: RulePack, pred_total: int) -> list[str]:
    """Smallest set of marked lines whose admissibility, flipped, reproduces the model's total exactly."""
    gold_dis = set(S.solve_disallowed(cf, pack).detail["sls"])
    if pred_total == S.total_for(cf, pack, gold_dis):
        return []
    cands = sorted(cf.variant.bill_marks)[:MAX_SEARCH_LINES]
    best: list[tuple[int, ...]] = []
    for size in range(1, len(cands) + 1):
        best = [c for c in combinations(cands, size) if S.total_for(cf, pack, gold_dis ^ set(c)) == pred_total]
        if best:
            break
    if not best:
        return []
    if len(best) > 1:
        return ["line_ambiguous"]
    flipped = set(best[0])
    pred_dis = (gold_dis - flipped) | (flipped - gold_dis)
    return _set_errors(cf, pack, gold_dis, pred_dis)


def line_errors(cf: ClaimFile, pack: RulePack, template: str, pred: str) -> list[str]:
    """Which specific marked lines a wrong bill answer got wrong, e.g. ['missed:stamp_nonpayable@6'].

    Set questions are compared line by line. For the total, search subsets of the marked lines for the smallest
    one whose flip reproduces the model's number; [] if none does, ['line_ambiguous'] if several tie."""
    if template not in LINE_TEMPLATES:
        return []
    if template == "total_admissible":
        t = norm_number(pred)
        return _total_errors(cf, pack, int(t)) if t is not None and t.lstrip("-").isdigit() else []
    s = norm_set(pred)
    if s is None:
        return []
    if s == {"NONE"} or s == set():
        p: set[int] = set()
    elif all(x.isdigit() for x in s):
        p = {int(x) for x in s}
    else:
        return []
    gold = set((S.solve_disallowed if template == "disallowed_lines" else S.solve_queried)(cf, pack).detail["sls"])
    return _set_errors(cf, pack, gold, p)


def summarise_line_errors(labels: list[str]) -> str | None:
    """Coarse label replacing 'unexplained' when line-level errors were found."""
    kinds = {lab.split(":")[0].split("@")[0] for lab in labels if lab != "line_ambiguous"}
    if not kinds:
        return None
    if kinds == {"missed"}:
        return "missed_some_marks"
    if kinds <= {"over_read", "phantom", "neighbour_row"}:
        return "over_read_some_lines"
    return "mixed_line_errors"
