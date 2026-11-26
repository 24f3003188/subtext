"""Seeded sampling of families (printed layer) and variants (annotation layer).

Determinism: every random draw comes from `rng_for(seed, *parts)`, a crc32-derived stream, so the same
(seed, family id, variant id) always yields the same claim file on any machine.
"""

from __future__ import annotations

import csv
import random
import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from importlib import resources

from .models import (
    CAUSE_OPTS,
    DOCS,
    HOSP_TYPE_OPTS,
    INJURY_OPTS,
    ROOM_OPTS,
    YES_NO,
    BillLine,
    ClaimFile,
    Family,
    FormAnswer,
    Hospital,
    MarkKind,
    Person,
    PharmItem,
    Variant,
)

# All entities are fictional. Pages also carry a "SYNTHETIC SPECIMEN" footer (render layer).
INSURERS = ["Nirmal General Insurance", "Sahyog Health Insurance", "Prabhat General Insurance"]
HOSPITALS = [
    ("Sahyadri Care Hospital", "Plot 14, MIDC Road, Pune 411019"),
    ("Godavari Multispeciality Hospital", "22 Station Road, Nashik 422001"),
    ("Kaveri Lifeline Hospital", "8 Ring Road, Mysuru 570023"),
    ("Narmada Medicity", "41 Vijay Nagar, Indore 452010"),
    ("Brahmaputra Care Centre", "17 GS Road, Guwahati 781005"),
    ("Konark Superspeciality Hospital", "5 Jaydev Vihar, Bhubaneswar 751013"),
]
PATIENTS = [
    ("Rajesh Kulkarni", "M"),
    ("Anita Deshmukh", "F"),
    ("Farhan Shaikh", "M"),
    ("Meera Nair", "F"),
    ("Gurpreet Singh", "M"),
    ("Lakshmi Iyer", "F"),
    ("Arjun Mehta", "M"),
    ("Sunita Das", "F"),
    ("Vikram Rathore", "M"),
    ("Priya Banerjee", "F"),
]
DOCTORS = ["Dr. S. Patil", "Dr. A. Rao", "Dr. N. Joshi", "Dr. R. Menon", "Dr. K. Bose"]

DEFAULT_MARK_MIX = {
    MarkKind.STRIKE: 2,
    MarkKind.STAMP_NONPAYABLE: 2,
    MarkKind.NME: 2,
    MarkKind.VALID_REINSTATE: 1,
    MarkKind.UNDERLINE: 2,
}


def rng_for(seed: int, *parts) -> random.Random:
    return random.Random(zlib.crc32("/".join(map(str, (seed, *parts))).encode()))


@dataclass(frozen=True)
class CatalogueItem:
    code: str
    particulars: str
    head: int
    rate: tuple[int, int]
    nos: tuple[int, int]
    per_day: bool
    nme_typical: bool


@lru_cache(maxsize=1)
def catalogue() -> tuple[CatalogueItem, ...]:
    text = resources.files("subtext.data").joinpath("bill_items.csv").read_text(encoding="utf-8")
    rows = csv.DictReader(text.splitlines())
    return tuple(
        CatalogueItem(
            r["code"],
            r["particulars"],
            int(r["head"]),
            (int(r["rate_lo"]), int(r["rate_hi"])),
            (int(r["nos_lo"]), int(r["nos_hi"])),
            r["per_day"] == "1",
            r["nme_typical"] == "1",
        )
        for r in rows
    )


@dataclass
class FamilyKnobs:
    min_lines: int = 30
    max_lines: int = 48
    return_rate: float = 0.18  # chance a pharmacy item gets a return line
    stay_days: tuple[int, int] = (3, 5)
    p_claimed_mismatch: float = 0.35  # handwritten claimed amount differs from the bill total
    p_summary_mismatch: float = 0.35  # one head on the summary bill differs from its break-up lines
    p_pharmacy: float = 0.75  # file includes a handwritten pharmacy cash memo


@dataclass
class VariantKnobs:
    mark_mix: dict = field(default_factory=lambda: dict(DEFAULT_MARK_MIX))
    correction_rate: float = 0.0  # scribbled-over earlier choices: off by default (single clean ticks look
    # more realistic per user review, 20 Nov); keep as an optional difficulty knob
    insured_sign_rate: float = 0.75
    p_injury: float = 0.35
    p_network: float = 0.6
    pharmacy_marks: int = 2  # TPA marks on the pharmacy memo (strike / NME / stamp, per the pack's mark mix)
    # subtle-ink difficulty knobs (probability per bill mark of that kind)
    pencil_rate: float = 0.0  # grey pencil instead of pen (any handwritten mark)
    partial_strike_rate: float = 0.0  # strike covers only part of the row
    faded_stamp_rate: float = 0.0  # under-inked NON-PAYABLE stamp


# ----------------------------------------------------------------------------- family
def sample_family(fid: str, seed: int, knobs: FamilyKnobs | None = None) -> Family:
    k = knobs or FamilyKnobs()
    r = rng_for(seed, fid)
    name, sex = r.choice(PATIENTS)
    hname, hline = r.choice(HOSPITALS)
    start = date(2026, r.randint(1, 6), r.randint(1, 28))
    doa = date(2026, 10, r.randint(1, 20))
    days = r.randint(*k.stay_days)
    dates = [doa + timedelta(days=i) for i in range(days)]

    for _attempt in range(20):  # resample until the line count is in range
        lines: list[BillLine] = []
        sl = 0
        by_head: dict[int, list[CatalogueItem]] = {}
        for it in catalogue():
            by_head.setdefault(it.head, []).append(it)
        for head in sorted(by_head):
            items = by_head[head]
            take = len(items) if head in (1, 3, 7) else max(1, round(len(items) * r.uniform(0.55, 1.0)))
            for it in r.sample(items, take):
                rate = r.randrange(it.rate[0], it.rate[1] + 1, 5 if it.rate[1] > 100 else 1)
                issue_days = (
                    sorted(r.sample(range(days), r.randint(1, min(3, days))))
                    if it.per_day
                    else [0 if head == 1 else r.randrange(days)]
                )
                nos_total = r.randint(*it.nos) if head != 1 else days
                for d in issue_days:
                    sl += 1
                    nos = nos_total if head == 1 else max(1, nos_total // len(issue_days))
                    lines.append(
                        BillLine(
                            sl=sl,
                            date=dates[d],
                            code=it.code,
                            particulars=it.particulars,
                            rate=rate,
                            nos=nos,
                            head=head,
                        )
                    )
                if head == 4 and it.per_day and r.random() < k.return_rate:
                    sl += 1
                    lines.append(
                        BillLine(
                            sl=sl,
                            date=dates[-1],
                            code=it.code,
                            particulars=f"{it.particulars} - return",
                            rate=rate,
                            nos=-1,
                            head=head,
                        )
                    )
        if k.min_lines <= len(lines) <= k.max_lines:
            break

    return Family(
        fid=fid,
        seed=seed,
        insurer=r.choice(INSURERS),
        policy_no=f"{r.randint(1000, 9999)}/{r.randint(100000, 999999)}/00/{r.randint(10, 99)}",
        policy_start=start,
        policy_end=start.replace(year=start.year + 1) - timedelta(days=1),
        patient=Person(name=name, sex=sex, age=r.randint(24, 68)),
        hospital=Hospital(
            name=hname,
            city_line=hline,
            regn=f"CE/{r.randint(2015, 2023)}/{r.randint(1000, 9999)}",
            hospital_id=f"HSP-{r.randint(10000, 99999)}",
        ),
        doctor=r.choice(DOCTORS),
        doa=doa,
        dod=dates[-1] + timedelta(days=1),
        ip_no=f"IP/26/{r.randint(10000, 99999)}",
        bill_no=f"IPB/{r.randint(100000, 999999)}",
        lines=lines,
        **_consistency_defects(fid, seed, lines, k),
        pharmacy=_pharmacy(fid, seed, k),
    )


PHARM_ITEMS = [  # (name, rate low, rate high) per unit
    ("Tab. Pantocid 40", 9, 14),
    ("Tab. Dolo 650", 2, 3),
    ("Cap. Mox 500", 8, 12),
    ("Tab. Augmentin 625", 18, 24),
    ("Syp. Ascoril 100ml", 110, 140),
    ("Tab. Zerodol SP", 9, 13),
    ("Tab. Limcee 500", 2, 3),
    ("Tab. Ecosprin 75", 1, 2),
    ("Tab. Telma 40", 9, 12),
    ("Oint. Soframycin", 55, 75),
    ("Crepe bandage 10cm", 120, 180),
    ("Tab. Shelcal 500", 6, 9),
]


def _pharmacy(fid: str, seed: int, k: FamilyKnobs) -> list[PharmItem] | None:
    r = rng_for(seed, fid, "pharmacy")
    if r.random() >= k.p_pharmacy:
        return None
    out = []
    for name, lo, hi in r.sample(PHARM_ITEMS, r.randint(5, 8)):
        qty = r.choice([5, 10, 10, 14, 15, 20, 30]) if hi < 50 else r.randint(1, 2)
        out.append(PharmItem(name=name, qty=qty, rate=r.randint(lo, hi)))
    return out


def _transpose(n: int, r: random.Random) -> int:
    """Swap two adjacent differing digits (a classic transcription slip); falls back to +900."""
    s = str(n)
    idx = [i for i in range(len(s) - 1) if s[i] != s[i + 1] and not (i == 0 and s[i + 1] == "0")]
    if not idx:
        return n + 900
    i = r.choice(idx)
    return int(s[:i] + s[i + 1] + s[i] + s[i + 2 :])


def _consistency_defects(fid: str, seed: int, lines: list[BillLine], k: FamilyKnobs) -> dict:
    """Separate RNG stream so adding defects never changes the rest of the family."""
    r = rng_for(seed, fid, "consistency")
    gross = sum(ln.amount for ln in lines)
    out: dict = {}
    if r.random() < k.p_claimed_mismatch:
        returns = -sum(ln.amount for ln in lines if ln.nos < 0)
        modes = ["transpose", "round_up"] + (["before_returns"] if returns else [])
        mode = r.choice(modes)
        val = {
            "transpose": lambda: _transpose(gross, r),
            "round_up": lambda: (gross // 1000 + 1) * 1000,
            "before_returns": lambda: gross + returns,
        }[mode]()
        if val != gross:
            out["claimed_written"] = val
    if r.random() < k.p_summary_mismatch:
        heads = sorted({ln.head for ln in lines})
        h = r.choice(heads)
        true = sum(ln.amount for ln in lines if ln.head == h)
        pos = [ln for ln in lines if ln.head == h and ln.nos > 0]
        if r.random() < 0.5 and len(pos) > 1:
            val = true - r.choice(pos).amount  # one line left out of the head total
        else:
            val = _transpose(true, r)
        if val != true:
            out["summary_misprint"] = {h: val}
    return out


# ----------------------------------------------------------------------------- variant
def _tick(r: random.Random, opts: list[str], value: str, rate: float) -> FormAnswer:
    others = [o for o in opts if o != value]
    return FormAnswer(value=value, cancelled=[r.choice(others)] if others and r.random() < rate else [])


def _repeated_sls(fam: Family) -> set[int]:
    seen: dict[str, list[int]] = {}
    for ln in fam.lines:
        seen.setdefault(ln.particulars, []).append(ln.sl)
    return {sl for sls in seen.values() if len(sls) > 1 for sl in sls}


def sample_variant(fam: Family, vid: str, seed: int, knobs: VariantKnobs | None = None) -> Variant:
    """Annotation layer. Placement policy (from pilots): >=1 decisive mark in the middle third of the bill and
    >=1 decisive mark on a row whose particulars repeat (hardest binding case)."""
    k = knobs or VariantKnobs()
    r = rng_for(seed, fam.fid, vid)
    cause = "Injury" if r.random() < k.p_injury else r.choice(["Illness", "Illness", "Maternity"])
    form = {
        "other_ins": _tick(r, YES_NO, r.choices(YES_NO, [1, 3])[0], k.correction_rate),
        "hosp_before": _tick(r, YES_NO, r.choices(YES_NO, [1, 3])[0], k.correction_rate),
        "room": _tick(r, ROOM_OPTS[1:], r.choice(ROOM_OPTS[1:]), k.correction_rate),
        "cause": _tick(r, CAUSE_OPTS, cause, k.correction_rate * 0.6),
        "injury_cause": (
            _tick(r, INJURY_OPTS, r.choices(INJURY_OPTS, [1, 4, 1])[0], k.correction_rate)
            if cause == "Injury"
            else FormAnswer()
        ),
        "fir": _tick(r, YES_NO, r.choice(YES_NO), k.correction_rate),
        "hosp_type": _tick(
            r, HOSP_TYPE_OPTS, "Network" if r.random() < k.p_network else "Non Network", k.correction_rate
        ),
    }
    insured = r.random() < k.insured_sign_rate
    witness = (not insured and r.random() < 0.6) or (insured and r.random() < 0.3)

    n = len(fam.lines)
    positive = [ln.sl for ln in fam.lines if ln.nos > 0]
    middle = {ln.sl for ln in fam.lines[n // 3 : 2 * n // 3]} & set(positive)
    repeated = _repeated_sls(fam) & set(positive)
    kinds = [kd for kd, c in k.mark_mix.items() for _ in range(c)]
    decisive = [
        kd
        for kd in kinds
        if kd in (MarkKind.STRIKE, MarkKind.STAMP_NONPAYABLE, MarkKind.NME, MarkKind.VALID_REINSTATE, MarkKind.X_MARGIN)
    ]
    for _attempt in range(50):
        picks = r.sample(positive, len(kinds))
        r.shuffle(kinds)
        marks = {sl: [kd] for sl, kd in zip(picks, kinds, strict=True)}
        dec_sls = {sl for sl, m in marks.items() if m[0] in decisive}
        if (not middle or dec_sls & middle) and (not repeated or dec_sls & repeated):
            break

    return Variant(
        fid=fam.fid,
        vid=vid,
        seed=seed,
        form=form,
        insured_signed=insured,
        witness_signed=witness,
        docs_ticked=sorted(r.sample(DOCS, r.randint(4, 7))),
        bill_marks=marks,
        **_subtle(fam, vid, seed, k, marks),
    )


# ----------------------------------------------------------------------------- family + variants with diversity
def sample_claim_family(
    fid: str,
    seed: int,
    n_variants: int,
    fknobs: FamilyKnobs | None = None,
    vknobs: VariantKnobs | None = None,
    pack: str = "tpa_std",
) -> list[ClaimFile]:
    """A family plus n variants, resampled until answers are diverse within the family:
    both cashless outcomes present and pairwise-distinct admissible totals (twins must differ)."""
    from subtext.rules.solver import (  # local import: rules depends on spec
        load_pack,
        room_rent,
        solve_cashless,
        solve_room_deduction,
        solve_total,
    )

    fam = sample_family(fid, seed, fknobs)
    p = load_pack(pack)
    best = None
    for attempt in range(60):
        cfs = [
            ClaimFile(family=fam, variant=sample_variant(fam, f"v{i + 1}", seed + 7919 * attempt, vknobs))
            for i in range(n_variants)
        ]
        totals = [solve_total(cf, p).value for cf in cfs]
        cash = {solve_cashless(cf, p).value for cf in cfs}
        # room-cap packs: when the rent can exceed a cap, want twins with and without a deduction
        cap_ok = True
        rent = room_rent(cfs[0], p)
        if rent and n_variants >= 2 and rent > min(p.room_cap.get("caps", {}).values(), default=rent):
            cap_ok = len({solve_room_deduction(cf, p).value == "0" for cf in cfs}) == 2
        if len(set(totals)) == len(totals) and (len(cash) == 2 or n_variants < 2) and cap_ok:
            return cfs
        best = best or cfs
    return best


PHARM_MARK_KINDS = (MarkKind.STRIKE, MarkKind.NME, MarkKind.STAMP_NONPAYABLE)
PENCIL_KINDS = {
    MarkKind.STRIKE,
    MarkKind.NME,
    MarkKind.VALID_REINSTATE,
    MarkKind.UNDERLINE,
    MarkKind.CIRCLE_QUERY,
    MarkKind.X_MARGIN,
}


def _subtle(fam: Family, vid: str, seed: int, k: VariantKnobs, marks: dict[int, list[MarkKind]]) -> dict:
    """Pharmacy-memo marks and subtle-ink styles, from their own RNG stream (older variants stay identical)."""
    r = rng_for(seed, fam.fid, vid, "subtle")
    out: dict = {}
    if fam.pharmacy and k.pharmacy_marks:
        pool = [kd for kd in PHARM_MARK_KINDS if k.mark_mix.get(kd, 0)] or [MarkKind.STRIKE]
        n = min(k.pharmacy_marks, len(fam.pharmacy) - 1)
        picks = sorted(r.sample(range(1, len(fam.pharmacy) + 1), n))
        out["pharmacy_marks"] = {i: [r.choice(pool)] for i in picks}
    style = {}
    for sl, ms in sorted(marks.items()):
        m = ms[0]
        if m in (MarkKind.STRIKE, MarkKind.VALID_REINSTATE) and r.random() < k.partial_strike_rate:
            style[sl] = "partial"
        elif m == MarkKind.STAMP_NONPAYABLE and r.random() < k.faded_stamp_rate:
            style[sl] = "faded"
        elif m in PENCIL_KINDS and r.random() < k.pencil_rate:
            style[sl] = "pencil"
    if style:
        out["mark_style"] = style
    return out
