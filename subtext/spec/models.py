"""Domain model for a synthetic claim file.

Two layers, kept strictly separate:
  * printed layer  -> Family (policy, people, hospital, bill lines). Identical for every variant.
  * annotation layer -> Variant (form answers incl. corrections, signatures, TPA bill marks).
Answers are computed from these objects by `subtext.rules.solver`, never from pixels.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field

HEADS = ["Room & Nursing Charges", "ICU Charges", "OT Charges", "Medicine & Consumables", "Professional Fees",
         "Investigation Charges", "Ambulance Charges", "Miscellaneous Charges", "Package Charges"]
ROOM_OPTS = ["Day care", "Single occupancy", "Twin sharing", "3 or more beds per room"]
CAUSE_OPTS = ["Injury", "Illness", "Maternity"]
INJURY_OPTS = ["Self-inflicted", "Road Traffic Accident", "Substance Abuse"]
YES_NO = ["Yes", "No"]
HOSP_TYPE_OPTS = ["Network", "Non Network"]
DOCS = ["Claim form duly signed", "Hospital Main Bill", "Hospital Break-up Bill", "Hospital Discharge Summary",
        "Investigation Reports", "Pharmacy Bill", "Copy of the claim intimation", "Doctor's Prescriptions"]


class MarkKind(StrEnum):
    """TPA annotations on detailed-bill lines. Their *meaning* comes from the rule pack, not from here."""
    STRIKE = "strike"
    STAMP_NONPAYABLE = "stamp_nonpayable"
    NME = "nme"
    VALID_REINSTATE = "valid_reinstate"     # struck through AND initialled 'valid'
    UNDERLINE = "underline"
    CIRCLE_QUERY = "circle_query"           # amount circled
    X_MARGIN = "x_margin"                   # 'X' written in the margin


# ----------------------------------------------------------------------------- printed layer
class Person(BaseModel):
    name: str
    sex: str                # "M" | "F"
    age: int


class Hospital(BaseModel):
    name: str
    city_line: str          # "Plot 14, MIDC Road, Pune 411019"
    regn: str
    hospital_id: str


class BillLine(BaseModel):
    sl: int
    date: date
    code: str
    particulars: str
    rate: int
    nos: int                # negative for return lines
    head: int               # 1..9 (summary-bill head)

    @property
    def amount(self) -> int:
        return self.rate * self.nos


class Family(BaseModel):
    """Everything that is printed or pre-filled the same way in every variant."""
    fid: str
    seed: int
    insurer: str
    policy_no: str
    policy_start: date
    policy_end: date
    patient: Person
    hospital: Hospital
    doctor: str
    doa: date
    dod: date
    ip_no: str
    bill_no: str
    lines: list[BillLine]

    @property
    def gross(self) -> int:
        return sum(ln.amount for ln in self.lines)

    def line(self, sl: int) -> BillLine:
        return next(ln for ln in self.lines if ln.sl == sl)

    def printed_hash(self) -> str:
        """Hash of the printed layer; gate G3 asserts it is identical across a family's variants."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- annotation layer
class FormAnswer(BaseModel):
    """A tick-box question as filled in. `cancelled` = options ticked then scribbled over."""
    value: str | None = None
    cancelled: list[str] = Field(default_factory=list)


class Variant(BaseModel):
    fid: str
    vid: str
    seed: int
    form: dict[str, FormAnswer]          # keys: other_ins, hosp_before, room, cause, injury_cause, fir, hosp_type
    insured_signed: bool
    witness_signed: bool
    docs_ticked: list[str]
    bill_marks: dict[int, list[MarkKind]]   # sl -> marks on that line

    def answer(self, key: str) -> str | None:
        fa = self.form.get(key)
        return fa.value if fa else None


class ClaimFile(BaseModel):
    family: Family
    variant: Variant

    @property
    def file_key(self) -> str:
        return f"{self.family.fid}/{self.variant.vid}"

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True)
