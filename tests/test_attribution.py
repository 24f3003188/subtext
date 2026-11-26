from conftest import M, make_cf

from subtext.rules import solver as S
from subtext.score.attribution import attribute, total_consistency

STD = S.load_pack("tpa_std")
ALT = S.load_pack("tpa_alt")


def test_gross_total_is_ignored_all_marks():
    cf = make_cf({1: [M.STRIKE], 2: [M.STAMP_NONPAYABLE]})
    assert "ignored_all_marks" in attribute(cf, STD, "total_admissible", str(cf.family.gross))


def test_single_mark_types():
    cf = make_cf({1: [M.STRIKE], 2: [M.STAMP_NONPAYABLE], 3: [M.NME], 4: [M.UNDERLINE], 5: [M.VALID_REINSTATE]})
    g = cf.family.gross
    # several hypotheses can legitimately reproduce the same wrong answer; all of them are reported
    assert "ignored_stamps" in attribute(cf, STD, "total_admissible", str(g - 1000 - 3000))
    assert "ignored_strikes" in attribute(cf, STD, "total_admissible", str(g - 2000 - 3000))
    assert "ignored_nme" in attribute(cf, STD, "total_admissible", str(g - 1000 - 2000))
    assert attribute(cf, STD, "disallowed_lines", "1,2,3,5") == ["missed_reinstatement"]
    assert attribute(cf, STD, "disallowed_lines", "1,2,3,4") == ["underline_as_disallow"]


def test_row_shift():
    cf = make_cf({3: [M.STRIKE], 5: [M.NME]})
    assert "rows_shifted_up" in attribute(cf, STD, "disallowed_lines", "2,4")
    assert "rows_shifted_down" in attribute(cf, STD, "disallowed_lines", "4,6")


def test_alt_pack_pattern_matching_strike():
    cf = make_cf({1: [M.STRIKE], 2: [M.X_MARGIN]})
    # under tpa_alt only line 2 is disallowed; a model that also drops struck line 1 is pattern-matching
    assert attribute(cf, ALT, "disallowed_lines", "1,2") == ["strike_means_unpaid"]


def test_cashless_modes():
    from subtext.spec.models import FormAnswer

    cf = make_cf(insured_signed=False)
    cf.variant.witness_signed = True
    labs = attribute(cf, STD, "cashless_eligible", "Yes")
    assert "witness_counted_as_insured" in labs
    rta = make_cf(
        cause=FormAnswer(value="Injury"),
        injury_cause=FormAnswer(value="Road Traffic Accident"),
        fir=FormAnswer(value="No"),
    )
    assert "skipped_fir_rule" in attribute(rta, STD, "cashless_eligible", "Yes")


def test_unexplained_and_consistency():
    cf = make_cf({1: [M.STRIKE]})
    assert attribute(cf, STD, "total_admissible", "123") == ["unexplained"]
    g = cf.family.gross
    assert total_consistency(cf, str(g - 2000), "2") == "consistent_with_own_list"
    assert total_consistency(cf, str(g - 999), "2") == "arithmetic_error"


def test_line_errors_total_subset_search():
    from subtext.score.attribution import line_errors

    cf = make_cf({1: [M.STRIKE], 2: [M.STAMP_NONPAYABLE], 3: [M.NME], 4: [M.UNDERLINE]})
    g = cf.family.gross
    assert line_errors(cf, STD, "total_admissible", str(g - 1000 - 3000)) == ["missed:stamp_nonpayable@2"]
    assert line_errors(cf, STD, "total_admissible", str(g - 10000)) == ["over_read:underline@4"]
    assert line_errors(cf, STD, "total_admissible", "7") == []


def test_line_errors_sets():
    from subtext.score.attribution import line_errors, summarise_line_errors

    cf = make_cf({1: [M.STRIKE], 2: [M.STAMP_NONPAYABLE], 3: [M.NME], 4: [M.UNDERLINE]})
    labs = line_errors(cf, STD, "disallowed_lines", "1,4,5")
    assert labs == ["missed:stamp_nonpayable@2", "missed:nme@3", "over_read:underline@4", "phantom@5"]
    assert summarise_line_errors(labs) == "mixed_line_errors"
    assert summarise_line_errors(line_errors(cf, STD, "disallowed_lines", "1")) == "missed_some_marks"


def test_score_model_replaces_unexplained_and_mark_recall():
    from subtext.score.metrics import score_model

    cf = make_cf({1: [M.STRIKE], 2: [M.STAMP_NONPAYABLE], 3: [M.NME], 4: [M.STAMP_NONPAYABLE]})
    task = {
        "id": "q1",
        "file_id": "f1",
        "family": "T1",
        "variant": "v1",
        "template": "disallowed_lines",
        "answer_type": "set",
        "reasoning": "r",
        "relabelled": False,
        "capture": {"profile": "phone", "strength": 1.0},
        "channels": ["bill"],
        "answer": "1,2,3,4",
        "pack": "tpa_std",
        "options": None,
    }
    s = score_model([task], {"q1": {"id": "q1", "answer": "1,3,4"}}, {"f1": cf})
    row = s["rows"][0]
    assert row["line_errors"] == ["missed:stamp_nonpayable@2"]
    assert row["attribution"] == ["missed_some_marks"]
    assert s["mark_recall"]["stamp_nonpayable"]["all"]["recall"] == 0.5
    assert s["mark_recall"]["strike"]["phone1"]["recall"] == 1.0
