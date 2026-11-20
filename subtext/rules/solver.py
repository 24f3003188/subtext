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


def solve_total(cf: ClaimFile, pack: RulePack) -> Answer:
    dis = set(solve_disallowed(cf, pack).detail["sls"])
    total = sum(ln.amount for ln in cf.family.lines if ln.sl not in dis)
    return Answer(str(total), _decisive_trace(cf, pack), {"gross": cf.family.gross, "disallowed": sorted(dis)})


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
    return Answer(str(cf.family.gross), ["hand:claimed"])
