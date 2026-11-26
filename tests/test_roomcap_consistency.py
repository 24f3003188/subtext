from conftest import M, make_cf

from subtext.questions.templates import TEMPLATES, make_questions
from subtext.rules import solver as S
from subtext.score.attribution import attribute, line_errors
from subtext.spec.models import FormAnswer
from subtext.spec.sampler import FamilyKnobs, sample_family

CAP = S.load_pack("tpa_roomcap")


def _room_cf(rate: int, room: str, marks=None):
    cf = make_cf(marks, room=FormAnswer(value=room))
    cf.family.lines[0].code, cf.family.lines[0].head, cf.family.lines[0].rate = "101001", 1, rate  # A: room 1 day
    cf.family.lines[1].head = 5  # B: professional fees (proportional)
    return cf


def test_no_deduction_when_under_cap_or_uncapped_category():
    assert S.solve_room_deduction(_room_cf(3000, "Single occupancy"), CAP).value == "0"
    assert S.solve_room_deduction(_room_cf(4500, "3 or more beds per room"), CAP).value == "0"


def test_proportionate_deduction_exact():
    cf = _room_cf(4000, "Single occupancy")  # cap 3200 -> pay 80% of heads 1,3,5,6
    base = 4000 + 2000  # room line + professional fees; heads 4 lines paid in full
    assert S.solve_room_deduction(cf, CAP).value == str(base // 5)
    assert S.solve_total(cf, CAP).value == str(cf.family.gross - base // 5)
    assert "form:room" in S.solve_total(cf, CAP).trace


def test_deduction_excludes_disallowed_lines():
    cf = _room_cf(4000, "Single occupancy", {2: [M.STRIKE]})
    assert S.solve_room_deduction(cf, CAP).value == str(4000 // 5)


def test_room_hypotheses():
    cf = _room_cf(4000, "Single occupancy")
    assert "ignored_room_cap" in attribute(cf, CAP, "total_admissible", str(cf.family.gross))
    assert "room_read_as_twin" in attribute(cf, CAP, "room_deduction", "0")
    assert attribute(cf, CAP, "room_deduction", str(cf.family.gross // 5))[0] in {"cap_on_all_heads"}


def test_line_errors_under_room_cap():
    cf = _room_cf(4000, "Single occupancy", {2: [M.STRIKE], 3: [M.NME]})
    gold = int(S.solve_total(cf, CAP).value)
    # model missed the strike on line 2 (professional fees): pays it, at the capped proportion
    pred = S.total_for(cf, CAP, {3})
    assert pred != gold
    assert line_errors(cf, CAP, "total_admissible", str(pred)) == ["missed:strike@2"]


def test_room_deduction_only_for_capped_packs():
    std = S.load_pack("tpa_std")
    qs = make_questions(_room_cf(4000, "Single occupancy"), std, ("room_deduction", "total_admissible"))
    assert [q["template"] for q in qs] == ["total_admissible"]
    assert TEMPLATES["room_deduction"].applies(CAP)


def test_consistency_solvers():
    cf = make_cf()
    assert S.solve_claimed_matches(cf).value == "Yes"
    assert S.solve_summary_mismatch(cf).value == "NONE"
    cf.family.claimed_written = cf.family.gross + 900
    cf.family.summary_misprint = {4: 1}
    assert S.solve_claimed_matches(cf).value == "No"
    assert S.solve_claimed_amount(cf).value == str(cf.family.gross + 900)
    assert S.solve_summary_mismatch(cf).value == "Medicine & Consumables"


def test_sampler_defects_are_isolated():
    clean = sample_family("F1", 7, FamilyKnobs(p_claimed_mismatch=0, p_summary_mismatch=0))
    dirty = sample_family("F1", 7, FamilyKnobs(p_claimed_mismatch=1, p_summary_mismatch=1))
    assert clean.lines == dirty.lines and clean.patient == dirty.patient
    assert clean.claimed_written is None and clean.summary_misprint is None
    assert dirty.claimed_written not in (None, dirty.gross)
    ((h, v),) = dirty.summary_misprint.items()
    assert v != dirty.head_total(h)


def test_pharmacy_solvers_and_marks():
    from subtext.spec.models import PharmItem

    std, alt = S.load_pack("tpa_std"), S.load_pack("tpa_alt")
    cf = make_cf()
    cf.family.pharmacy = [PharmItem(name="A", qty=10, rate=3), PharmItem(name="B", qty=1, rate=100)]
    cf.variant.pharmacy_marks = {2: [M.STRIKE]}
    assert S.solve_pharmacy_total(cf).value == "130"
    assert S.solve_pharmacy_admissible(cf, std).value == "30"
    assert S.solve_pharmacy_admissible(cf, alt).value == "130"  # strikes are clerical under tpa_alt
    assert "pharm:2:strike" in S.solve_pharmacy_admissible(cf, std).trace
    assert {q["template"] for q in make_questions(make_cf(), std, ("pharmacy_total",))} == set()


def test_subtle_styles_are_separate_stream():
    from subtext.spec.models import MarkKind
    from subtext.spec.sampler import VariantKnobs, sample_variant

    fam = sample_family("F2", 11, FamilyKnobs(p_pharmacy=1))
    mix = {MarkKind.STRIKE: 3, MarkKind.STAMP_NONPAYABLE: 3, MarkKind.NME: 2}
    a = sample_variant(fam, "v1", 5, VariantKnobs(mark_mix=mix))
    b = sample_variant(
        fam, "v1", 5, VariantKnobs(mark_mix=mix, pencil_rate=1, partial_strike_rate=1, faded_stamp_rate=1)
    )
    assert a.bill_marks == b.bill_marks and a.form == b.form and a.pharmacy_marks == b.pharmacy_marks
    assert not a.mark_style and len(b.mark_style) == len(b.bill_marks)
    assert len(a.pharmacy_marks) == 2
