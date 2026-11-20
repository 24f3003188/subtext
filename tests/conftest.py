from datetime import date

import pytest

from subtext.spec.models import BillLine, ClaimFile, Family, FormAnswer, Hospital, MarkKind, Person, Variant


def make_cf(marks=None, **form_overrides) -> ClaimFile:
    """Tiny hand-built claim file: 6 lines, gross = 10+20+30+40+50-5 = 145 (x100)."""
    lines = [
        BillLine(sl=i + 1, date=date(2026, 10, 5), code=f"40100{i}", particulars=p, rate=r, nos=n, head=4)
        for i, (p, r, n) in enumerate(
            [("A", 1000, 1), ("B", 2000, 1), ("C", 3000, 1), ("D", 4000, 1), ("E", 5000, 1), ("E - return", 500, -1)]
        )
    ]
    fam = Family(
        fid="T1",
        seed=1,
        insurer="Test Insurer",
        policy_no="1/2/3",
        policy_start=date(2026, 4, 1),
        policy_end=date(2027, 3, 31),
        patient=Person(name="Test Patient", sex="F", age=40),
        hospital=Hospital(name="Test Hospital", city_line="1 Road, Pune", regn="CE/1", hospital_id="H1"),
        doctor="Dr. T",
        doa=date(2026, 10, 5),
        dod=date(2026, 10, 9),
        ip_no="IP/1",
        bill_no="B/1",
        lines=lines,
    )
    form = {
        "other_ins": FormAnswer(value="No"),
        "hosp_before": FormAnswer(value="No"),
        "room": FormAnswer(value="Twin sharing", cancelled=["Single occupancy"]),
        "cause": FormAnswer(value="Illness"),
        "injury_cause": FormAnswer(),
        "fir": FormAnswer(value="No"),
        "hosp_type": FormAnswer(value="Network"),
    }
    form.update({k: v for k, v in form_overrides.items() if isinstance(v, FormAnswer)})
    var = Variant(
        fid="T1",
        vid="v1",
        seed=1,
        form=form,
        insured_signed=form_overrides.get("insured_signed", True),
        witness_signed=False,
        docs_ticked=[],
        bill_marks=marks or {},
    )
    return ClaimFile(family=fam, variant=var)


@pytest.fixture
def cf_factory():
    return make_cf


M = MarkKind
