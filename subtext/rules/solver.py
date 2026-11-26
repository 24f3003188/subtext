"""Ground-truth solver. Pure functions of (ClaimFile, RulePack) -> Answer(value, trace).

`trace` lists the semantic targets that determine the answer (e.g. "bill:12:stamp_nonpayable",
"form:hosp_type", "sig:insured"). Gates use it to check that exactly those marks survive capture;
error attribution re-runs these same functions on perturbed packs/files.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import resources

import yaml

from subtext.spec.models import ClaimFile, MarkKind

EFFECTS = ("disallow", "allow", "query", "none")
CASHLESS_CONDITIONS = ("network", "insured_signature", "fir_for_rta", "admission_in_period")


@dataclass(frozen=True)
class RulePack:
    id: str
    version: int
    bill_marks: dict  # MarkKind value -> effect
    precedence: tuple
    bill_prompt: str
    cashless: dict
    cashless_prompt: str
    sha: str = ""
    room_cap: dict = field(default_factory=dict)  # {room_code, caps: {room option: INR/day}, proportional_heads}

    def effect_of(self, kind: MarkKind) -> str:
        return self.bill_marks.get(kind.value, "none")

    def with_effects(self, **overrides: str) -> RulePack:
        """Perturbed copy (used by counterfactual attribution), e.g. with_effects(stamp_nonpayable='none')."""
        return replace(self, bill_marks={**self.bill_marks, **overrides}, id=f"{self.id}*", sha="")


@lru_cache(maxsize=16)
def load_pack(pack_id: str) -> RulePack:
    text = resources.files("subtext.rules").joinpath(f"packs/{pack_id}.yaml").read_text(encoding="utf-8")
    d = yaml.safe_load(text)
    for k, v in d["bill_marks"].items():
        if v not in EFFECTS or k not in {m.value for m in MarkKind}:
            raise ValueError(f"{pack_id}: bad bill_marks entry {k}: {v}")
    return RulePack(
        id=d["id"],
        version=d["version"],
        bill_marks=dict(d["bill_marks"]),
        precedence=tuple(d["precedence"]),
        bill_prompt=" ".join(d["bill_prompt"].split()),
        cashless=dict(d["cashless"]),
        cashless_prompt=" ".join(d["cashless_prompt"].split()),
        sha=hashlib.sha256(text.encode()).hexdigest()[:12],
        room_cap=dict(d.get("room_cap") or {}),
    )


@dataclass
class Answer:
    value: str
    trace: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- bill
def line_effect(marks: list[MarkKind], pack: RulePack) -> str:
    effects = {pack.effect_of(m) for m in marks}
    for e in pack.precedence:
        if e in effects:
            return e
    return "none"


def bill_effects(cf: ClaimFile, pack: RulePack) -> dict[int, str]:
    return {sl: line_effect(marks, pack) for sl, marks in cf.variant.bill_marks.items()}


def _decisive_trace(cf: ClaimFile, pack: RulePack) -> list[str]:
    """Marks whose meaning changes the money: anything with a non-'none' effect."""
    return [
        f"bill:{sl}:{m.value}"
        for sl, marks in sorted(cf.variant.bill_marks.items())
        for m in marks
        if pack.effect_of(m) != "none"
    ]


def solve_disallowed(cf: ClaimFile, pack: RulePack) -> Answer:
    dis = sorted(sl for sl, e in bill_effects(cf, pack).items() if e == "disallow")
    return Answer(",".join(map(str, dis)), _decisive_trace(cf, pack), {"sls": dis})


def solve_queried(cf: ClaimFile, pack: RulePack) -> Answer:
    q = sorted(sl for sl, e in bill_effects(cf, pack).items() if e == "query")
    return Answer(",".join(map(str, q)) if q else "NONE", _decisive_trace(cf, pack), {"sls": q})


def room_rent(cf: ClaimFile, pack: RulePack) -> int | None:
    """Printed room charge per day (rate of the room line), or None if the pack has no room cap."""
    code = pack.room_cap.get("room_code")
    return next((ln.rate for ln in cf.family.lines if ln.code == code and ln.nos > 0), None) if code else None


def room_deduction(cf: ClaimFile, pack: RulePack, disallowed: set[int]) -> int:
    """Proportionate deduction: when the room actually charged costs more per day than the cap for the room
    category ticked in Part A, every admissible line under the proportional heads is paid at cap/rent.
    Returns the deducted rupees, rounded half-up on the summed deduction."""
    rc = pack.room_cap
    rent = room_rent(cf, pack)
    cap = rc.get("caps", {}).get(cf.variant.answer("room") or "")
    if not rent or cap is None or rent <= cap:
        return 0
    heads = set(rc.get("proportional_heads", []))
    base = sum(ln.amount for ln in cf.family.lines if ln.head in heads and ln.sl not in disallowed)
    num = base * (rent - cap)
    return (2 * num + rent) // (2 * rent)  # round half up, integer-exact


def total_for(cf: ClaimFile, pack: RulePack, disallowed: set[int]) -> int:
    return sum(ln.amount for ln in cf.family.lines if ln.sl not in disallowed) - room_deduction(cf, pack, disallowed)


def solve_total(cf: ClaimFile, pack: RulePack) -> Answer:
    dis = set(solve_disallowed(cf, pack).detail["sls"])
    trace = _decisive_trace(cf, pack) + (["form:room"] if pack.room_cap else [])
    ded = room_deduction(cf, pack, dis)
    return Answer(
        str(total_for(cf, pack, dis)),
        trace,
        {"gross": cf.family.gross, "disallowed": sorted(dis), "room_deduction": ded},
    )


def solve_room_deduction(cf: ClaimFile, pack: RulePack) -> Answer:
    dis = set(solve_disallowed(cf, pack).detail["sls"])
    return Answer(str(room_deduction(cf, pack, dis)), ["form:room"] + _decisive_trace(cf, pack))


# ----------------------------------------------------------------------------- forms
def cashless_failures(cf: ClaimFile, pack: RulePack) -> tuple[list[str], list[str]]:
    v, fam, rules = cf.variant, cf.family, pack.cashless
    fails, trace = [], []
    if rules.get("require_network"):
        trace.append("form:hosp_type")
        if v.answer("hosp_type") != "Network":
            fails.append("network")
    if rules.get("require_insured_signature"):
        trace += ["sig:insured", "sig:witness"]
        if not v.insured_signed:
            fails.append("insured_signature")
    if rules.get("rta_requires_fir"):
        trace.append("form:cause")
        if v.answer("cause") == "Injury":
            trace.append("form:injury_cause")
            if v.answer("injury_cause") == "Road Traffic Accident":
                trace.append("form:fir")
                if v.answer("fir") != "Yes":
                    fails.append("fir_for_rta")
    if rules.get("require_admission_in_period"):
        trace.append("printed:doa")
        if not (fam.policy_start <= fam.doa <= fam.policy_end):
            fails.append("admission_in_period")
    return fails, trace


def solve_cashless(cf: ClaimFile, pack: RulePack) -> Answer:
    fails, trace = cashless_failures(cf, pack)
    return Answer("No" if fails else "Yes", trace, {"failures": fails})


def solve_cashless_failures(cf: ClaimFile, pack: RulePack) -> Answer:
    fails, trace = cashless_failures(cf, pack)
    return Answer(",".join(fails) if fails else "NONE", trace, {"failures": fails})


def solve_form_choice(cf: ClaimFile, key: str) -> Answer:
    return Answer(cf.variant.answer(key) or "NONE", [f"form:{key}"])


def solve_doa(cf: ClaimFile) -> Answer:
    return Answer(cf.family.doa.strftime("%d/%m/%y"), ["hand:doa"])


def solve_claimed_amount(cf: ClaimFile) -> Answer:
    """Total claimed, as handwritten in Part A (E) and Part B (m) - the printed gross."""
    return Answer(str(cf.family.claimed), ["hand:claimed"])


def solve_pharmacy_admissible(cf: ClaimFile, pack: RulePack) -> Answer:
    """Total of the pharmacy memo items that the pack's marks leave payable."""
    marks = cf.variant.pharmacy_marks
    dis = {i for i, ms in marks.items() if line_effect(ms, pack) == "disallow"}
    total = sum(it.amount for i, it in enumerate(cf.family.pharmacy or [], 1) if i not in dis)
    trace = [f"pharm:{i}:{m.value}" for i, ms in sorted(marks.items()) for m in ms if pack.effect_of(m) != "none"]
    return Answer(str(total), trace + ["hand:pharm_items"], {"disallowed": sorted(dis)})


def solve_pharmacy_total(cf: ClaimFile) -> Answer:
    return Answer(str(cf.family.pharmacy_total), ["hand:pharm_total"])


def solve_claimed_matches(cf: ClaimFile) -> Answer:
    """R5: does the handwritten claimed total (Part B m) equal the summary bill's Total Bill Amount?"""
    return Answer("Yes" if cf.family.claimed == cf.family.gross else "No", ["hand:claimed", "printed:summary_total"])


def solve_summary_mismatch(cf: ClaimFile) -> Answer:
    """R5: which head on the summary bill disagrees with the sum of its break-up lines (or NONE)."""
    from subtext.spec.models import HEADS

    bad = [h for h in range(1, len(HEADS) + 1) if cf.family.summary_amount(h) != cf.family.head_total(h)]
    return Answer(HEADS[bad[0] - 1] if bad else "NONE", ["printed:summary", "printed:breakup"])
