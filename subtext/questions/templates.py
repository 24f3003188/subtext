"""Typed question templates. The answer always comes from the solver; the text never contains it.

answer_type:  number | set | bool | enum | date
reasoning:    R1 read · R2 bind (set) · R3 aggregate · R4 multi-hop rule · R5 consistency · R6 abstain
channels:     C1 tick · C2 edit (strike/reinstate) · C3 overlay (stamp/NME/signature)
              C4 row binding · H handwriting · T printed tables (cross-page)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from subtext.rules import solver as S
from subtext.rules.solver import RulePack
from subtext.spec.models import HEADS, ROOM_OPTS, ClaimFile
from subtext.spec.sampler import rng_for

CASHLESS_NUM = {"network": "1", "insured_signature": "2", "fir_for_rta": "3", "admission_in_period": "4"}


@dataclass(frozen=True)
class Template:
    id: str
    answer_type: str
    reasoning: str
    channels: tuple[str, ...]
    prompt: str  # "bill" | "cashless" | "none": which pack prompt is prepended
    phrasings: tuple[str, ...]
    solve: Callable[[ClaimFile, RulePack], S.Answer]
    applies: Callable[[RulePack], bool] = lambda p: True
    options: tuple[str, ...] = ()
    needs: Callable[[ClaimFile], bool] = lambda cf: True  # e.g. only files that have a pharmacy memo


def _cashless_nums(cf: ClaimFile, p: RulePack) -> S.Answer:
    a = S.solve_cashless_failures(cf, p)
    nums = sorted(CASHLESS_NUM[f] for f in a.detail["failures"])
    return S.Answer(",".join(nums) if nums else "NONE", a.trace, a.detail)


TEMPLATES: dict[str, Template] = {
    t.id: t
    for t in [
        Template(
            "total_admissible",
            "number",
            "R3",
            ("C2", "C3", "C4"),
            "bill",
            (
                "What is the total admissible amount in INR?",
                "After applying these conventions to the detailed bill, how much is payable in INR?",
                "Compute the admissible bill total in INR.",
            ),
            S.solve_total,
        ),
        Template(
            "disallowed_lines",
            "set",
            "R2",
            ("C2", "C3", "C4"),
            "bill",
            (
                "List the Sl No of every disallowed line, comma-separated.",
                "Which Sl Nos on the detailed bill are disallowed? Give a comma-separated list.",
                "Give the serial numbers (Sl No) of all disallowed lines.",
            ),
            S.solve_disallowed,
        ),
        Template(
            "queried_lines",
            "set",
            "R2",
            ("C3", "C4"),
            "bill",
            (
                "List the Sl No of every queried line, comma-separated, or NONE.",
                "Which Sl Nos are queried? Comma-separated, or NONE.",
            ),
            S.solve_queried,
            applies=lambda p: "query" in p.bill_marks.values(),
        ),
        Template(
            "cashless_eligible",
            "bool",
            "R4",
            ("C1", "C3"),
            "cashless",
            (
                "Is this claim eligible for cashless processing? Answer Yes or No.",
                "Under these rules, can this claim be processed cashless? Answer Yes or No.",
            ),
            S.solve_cashless,
        ),
        Template(
            "cashless_failures",
            "set",
            "R4",
            ("C1", "C3"),
            "cashless",
            (
                "Which of the conditions (1)-(4) fail? Answer with the condition numbers, comma-separated, or NONE.",
                "List the numbers of the cashless conditions that are NOT met, or NONE if all are met.",
            ),
            _cashless_nums,
        ),
        Template(
            "room_category",
            "enum",
            "R1",
            ("C1",),
            "none",
            (
                "According to Part A, which room category was occupied? Answer with the option label exactly.",
                "Which room category is ticked in Part A? Use the option label exactly.",
            ),
            lambda cf, p: S.solve_form_choice(cf, "room"),
            options=tuple(ROOM_OPTS),
        ),
        Template(
            "hospital_type",
            "enum",
            "R1",
            ("C1",),
            "none",
            (
                "In Part B, is the hospital marked as Network or Non Network?",
                "What type of hospital is ticked in Part B: Network or Non Network?",
            ),
            lambda cf, p: S.solve_form_choice(cf, "hosp_type"),
            options=("Network", "Non Network"),
        ),
        Template(
            "date_of_admission",
            "date",
            "R1",
            ("H",),
            "none",
            (
                "What date of admission is handwritten in Part A? Answer as DD/MM/YY.",
                "Read the date of admission from the Part A boxes. Answer as DD/MM/YY.",
            ),
            lambda cf, p: S.solve_doa(cf),
        ),
        Template(
            "claimed_amount",
            "number",
            "R1",
            ("H",),
            "none",
            (
                "What total claimed amount (INR) is handwritten in Part B?",
                "Read the handwritten 'Total claimed amount' in Part B, in INR.",
            ),
            lambda cf, p: S.solve_claimed_amount(cf),
        ),
        Template(
            "room_deduction",
            "number",
            "R4",
            ("C1", "C4"),
            "bill",
            (
                "What is the proportionate deduction for the room-rent cap, in INR? "
                "If no deduction applies, answer zero.",
                "Under the room-rent cap, how many rupees are deducted proportionately? Answer zero if none.",
            ),
            S.solve_room_deduction,
            applies=lambda p: bool(p.room_cap),
        ),
        Template(
            "claimed_matches_bill",
            "bool",
            "R5",
            ("H", "T"),
            "none",
            (
                "Does the total claimed amount handwritten in Part B equal the 'Total Bill Amount' printed on the "
                "summary bill? Answer Yes or No.",
                "Is the handwritten 'Total claimed amount' in Part B the same as the summary bill's Total Bill "
                "Amount? Answer Yes or No.",
            ),
            lambda cf, p: S.solve_claimed_matches(cf),
        ),
        Template(
            "summary_mismatch_head",
            "enum",
            "R5",
            ("T",),
            "none",
            (
                "Which head on the summary bill shows an amount that does not equal the total of that head's lines "
                "in the detailed break-up? Answer with the head name exactly, or NONE.",
                "Cross-check the summary bill against the detailed break-up: which head's amount is inconsistent? "
                "Give the head name exactly, or NONE.",
            ),
            lambda cf, p: S.solve_summary_mismatch(cf),
            options=(*HEADS, "NONE"),
        ),
        Template(
            "pharmacy_total",
            "number",
            "R1",
            ("H",),
            "none",
            (
                "What grand total (INR) is handwritten at the bottom of the pharmacy cash memo?",
                "Read the handwritten total on the pharmacy cash memo, in INR.",
            ),
            lambda cf, p: S.solve_pharmacy_total(cf),
            needs=lambda cf: bool(cf.family.pharmacy),
        ),
        Template(
            "pharmacy_admissible",
            "number",
            "R3",
            ("H", "C2", "C3"),
            "bill",
            (
                "Apply the same conventions to the handwritten pharmacy cash memo: what is the admissible pharmacy "
                "amount in INR?",
                "Using these conventions on the pharmacy cash memo's items, how much of it is payable in INR?",
            ),
            S.solve_pharmacy_admissible,
            needs=lambda cf: bool(cf.family.pharmacy),
        ),
    ]
}

DEFAULT_SET = (
    "total_admissible",
    "disallowed_lines",
    "cashless_eligible",
    "cashless_failures",
    "room_category",
    "date_of_admission",
)


def make_questions(cf: ClaimFile, pack: RulePack, template_ids=DEFAULT_SET) -> list[dict]:
    """Questions for one claim file. Phrasing is chosen deterministically from the variant seed."""
    out = []
    for tid in template_ids:
        t = TEMPLATES[tid]
        if not t.applies(pack) or not t.needs(cf):
            continue
        r = rng_for(cf.variant.seed, cf.file_key, tid)
        prefix = {"bill": pack.bill_prompt, "cashless": pack.cashless_prompt, "none": ""}[t.prompt]
        ans = t.solve(cf, pack)
        out.append(
            {
                "template": tid,
                "answer_type": t.answer_type,
                "reasoning": t.reasoning,
                "channels": list(t.channels),
                "pack": pack.id,
                "pack_sha": pack.sha,
                "question": (prefix + " " + r.choice(t.phrasings)).strip(),
                "answer": ans.value,
                "trace": ans.trace,
                "options": list(t.options),
            }
        )
    return out
