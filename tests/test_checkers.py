import pytest

from subtext.score.checkers import check

ROOM = ["Day care", "Single occupancy", "Twin sharing", "3 or more beds per room"]


@pytest.mark.parametrize(
    "pred,gold,ok",
    [
        ("73463", "73463", True),
        ("73,463", "73463", True),
        ("Rs. 73,463/-", "73463", True),
        ("₹73463.00", "73463", True),
        ("INR 73463", "73463", True),
        ("73462", "73463", False),
        ("about 70000 or 73463", "73463", False),
    ],
)
def test_number(pred, gold, ok):
    assert check(pred, gold, "number").correct is ok


@pytest.mark.parametrize(
    "pred,gold,ok",
    [
        ("4, 7, 12", "4,7,12", True),
        ("12,4,7", "4,7,12", True),
        ("Sl 4; Sl 7 and 12", "4,7,12", True),
        ("4 7 12", "4,7,12", True),
        ("4,7", "4,7,12", False),
        ("NONE", "", True),
        ("none", "NONE", True),
        ("1,3", "1,3", True),
        ("3", "1,3", False),
    ],
)
def test_set(pred, gold, ok):
    assert check(pred, gold, "set").correct is ok


def test_set_jaccard():
    v = check("4,7", "4,7,12", "set")
    assert v.jaccard == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "pred,gold,ok",
    [
        ("Yes", "Yes", True),
        ("yes.", "Yes", True),
        ("No", "Yes", False),
        ("Yes, it is eligible", "Yes", True),
        ("NO", "No", True),
    ],
)
def test_bool(pred, gold, ok):
    assert check(pred, gold, "bool").correct is ok


@pytest.mark.parametrize(
    "pred,gold,ok",
    [
        ("Twin sharing", "Twin sharing", True),
        ("twin-sharing", "Twin sharing", True),
        ("Twin sharing (ticked)", "Twin sharing", True),
        ("Single occupancy", "Twin sharing", False),
    ],
)
def test_enum(pred, gold, ok):
    assert check(pred, gold, "enum", ROOM).correct is ok


@pytest.mark.parametrize(
    "pred,gold,ok",
    [
        ("13/10/26", "13/10/26", True),
        ("13-10-2026", "13/10/26", True),
        ("13.10.26", "13/10/26", True),
        ("131026", "13/10/26", True),
        ("14/10/26", "13/10/26", False),
    ],
)
def test_date(pred, gold, ok):
    assert check(pred, gold, "date").correct is ok


def test_abstention_semantics():
    assert check("CANNOT_DETERMINE", "CANNOT_DETERMINE", "number").correct
    assert check("cannot determine", "CANNOT_DETERMINE", "set").correct
    assert not check("73463", "CANNOT_DETERMINE", "number").correct
    v = check("CANNOT_DETERMINE", "73463", "number")
    assert v.kind == "abstain" and not v.correct


def test_empty_answer_is_format_error():
    assert check("", "73463", "number").kind == "format_error"
    assert check("lots", "73463", "number").kind == "format_error"
