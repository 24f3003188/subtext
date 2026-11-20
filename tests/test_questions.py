from subtext.questions.templates import DEFAULT_SET, TEMPLATES, make_questions
from subtext.rules import solver as S
from subtext.spec.sampler import sample_claim_family

STD = S.load_pack("tpa_std")
ALT = S.load_pack("tpa_alt")


def test_default_questions_match_solver():
    cf = sample_claim_family("F1", 5, 2)[0]
    qs = make_questions(cf, STD)
    assert [q["template"] for q in qs] == list(DEFAULT_SET)
    by = {q["template"]: q for q in qs}
    assert by["total_admissible"]["answer"] == S.solve_total(cf, STD).value
    assert by["cashless_eligible"]["answer"] in ("Yes", "No")
    assert STD.bill_prompt in by["total_admissible"]["question"]


def test_answers_never_leak_into_question_text():
    for cf in sample_claim_family("F2", 9, 4):
        for q in make_questions(cf, STD, tuple(TEMPLATES)):
            if q["template"] == "cashless_failures":      # answers are condition numbers listed in the rules
                continue
            literal = q["answer_type"] in ("number", "date")
            nonempty_set = q["answer_type"] == "set" and q["answer"] not in ("NONE", "")
            if literal or nonempty_set:
                assert q["answer"] not in q["question"], q["template"]


def test_queried_template_only_for_packs_with_query():
    cf = sample_claim_family("F3", 1, 2)[0]
    assert "queried_lines" not in {q["template"] for q in make_questions(cf, STD, tuple(TEMPLATES))}
    assert "queried_lines" in {q["template"] for q in make_questions(cf, ALT, tuple(TEMPLATES))}


def test_phrasing_is_deterministic():
    cf = sample_claim_family("F4", 3, 2)[0]
    assert make_questions(cf, STD) == make_questions(cf, STD)


def test_every_question_carries_trace_or_is_printed_read():
    cf = sample_claim_family("F5", 4, 2)[0]
    for q in make_questions(cf, STD, tuple(TEMPLATES)):
        assert q["trace"], q["template"]
