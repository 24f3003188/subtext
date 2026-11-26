from conftest import M, make_cf

from subtext.spec.models import FormAnswer
from subtext.validate.baselines import baseline_results, necessity, printed_only_answer, strip_annotations


def _task(i, tid, ans, atype="number", file_id="f1", pack="tpa_std"):
    return {
        "id": i,
        "file_id": file_id,
        "template": tid,
        "answer": ans,
        "answer_type": atype,
        "pack": pack,
        "relabelled": False,
        "options": None,
    }


def test_strip_removes_only_variant_layer():
    cf = make_cf({1: [M.STRIKE]}, room=FormAnswer(value="Twin sharing"))
    s = strip_annotations(cf)
    assert s.variant.bill_marks == {} and s.variant.answer("room") is None and not s.variant.insured_signed
    assert s.family == cf.family


def test_printed_only_reader():
    cf = make_cf({1: [M.STRIKE]})
    assert printed_only_answer(cf, "total_admissible", "tpa_std") == str(cf.family.gross)  # can't see the strike
    assert printed_only_answer(cf, "claimed_amount", "tpa_std") == str(cf.family.gross)  # pre-filled: readable


def test_baselines_and_necessity():
    cf = make_cf({1: [M.STRIKE]})
    tasks = [
        _task("a", "total_admissible", str(cf.family.gross - 1000)),
        _task("b", "claimed_amount", str(cf.family.gross)),
    ]
    res = baseline_results(tasks, {"f1": cf})
    assert res["~printed-only"]["a"]["answer"] == str(cf.family.gross)
    assert res["~majority"]["b"]["answer"] == str(cf.family.gross)
    n = necessity(tasks, {"f1": cf})
    assert n["total_admissible"]["printed_only_acc"] == 0.0 and n["claimed_amount"]["printed_only_acc"] == 1.0
