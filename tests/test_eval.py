import json

import pytest
from test_render import HAVE_FONTS

from subtext.eval import providers
from subtext.eval.providers import ModelSpec, Response
from subtext.eval.runner import BudgetExceeded, EvalConfig, evaluate, group_documents, load_blind, parse_answers
from subtext.package.build import RunConfig, generate
from subtext.score.metrics import score_run

pytestmark = pytest.mark.skipif(not HAVE_FONTS, reason="render fonts not available")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("evalrun")
    cfg = RunConfig(
        run_name="ev",
        seed=11,
        families=1,
        variants=3,
        packs=[{"id": "tpa_std"}],
        mark_mix={"tpa_std": {"strike": 1, "stamp_nonpayable": 1, "nme": 1, "valid_reinstate": 1}},
        templates=["total_admissible", "disallowed_lines", "cashless_eligible", "date_of_admission"],
        captures=[{"profile": "clean", "strength": 0.0}],
        workers=1,
        raw={},
    )
    generate(cfg, out, workers=1, progress=lambda *_: None)
    return out


def _answers(run_dir):
    return {t["id"]: t["answer"] for t in map(json.loads, (run_dir / "tasks.jsonl").read_text().splitlines())}


def _cfg(tmp_path, models, cap=35.0):
    return EvalConfig(models=models, max_usd=cap, ledger=tmp_path / "ledger.jsonl", cache_dir=tmp_path / "cache")


def test_parse_answers_shapes():
    ids = ["t1", "t2"]
    assert (
        parse_answers('{"answers":[{"id":"t1","answer":"5"},{"id":"t2","answer":"No"}]}', ids)["t2"]["answer"] == "No"
    )
    assert parse_answers('Sure!\n```json\n{"t1": "5", "t2": "No"}\n```', ids)["t1"]["answer"] == "5"
    assert parse_answers('["5", "No"]', ids)["t2"]["answer"] == "No"
    assert parse_answers("no json here", ids) == {}


def test_perfect_fake_model_scores_100_and_batches_per_document(run_dir, tmp_path, monkeypatch):
    calls = []
    real = providers.PROVIDERS["fake"]
    monkeypatch.setitem(providers.PROVIDERS, "fake", lambda m, im, s, u: calls.append(len(im)) or real(m, im, s, u))
    m = ModelSpec(name="oracle", provider="fake", model_id="fake", extra={"answers": _answers(run_dir)})
    s = evaluate(run_dir, m, _cfg(tmp_path, [m]), progress=lambda *_: None)
    n_docs = len(group_documents(load_blind(run_dir)))
    assert len(calls) == n_docs == s.called  # one call per captured document
    sc = score_run(run_dir)["oracle"]
    assert sc["item"]["acc"] == 1.0 and sc["worst_case"]["acc"] == 1.0


def test_noisy_model_and_worst_case_is_harsher(run_dir, tmp_path):
    m = ModelSpec(
        name="noisy", provider="fake", model_id="fake", extra={"answers": _answers(run_dir), "wrong_rate": 0.3}
    )
    evaluate(run_dir, m, _cfg(tmp_path, [m]), progress=lambda *_: None)
    sc = score_run(run_dir)["noisy"]
    assert sc["item"]["acc"] < 1.0
    assert sc["worst_case"]["acc"] <= sc["item"]["acc"]


def test_rerun_hits_cache(run_dir, tmp_path):
    m = ModelSpec(name="cachey", provider="fake", model_id="fake", extra={"answers": _answers(run_dir)})
    cfg = _cfg(tmp_path, [m])
    evaluate(run_dir, m, cfg, progress=lambda *_: None)
    (run_dir / "results" / "cachey.jsonl").unlink()  # force re-asking: everything should come from cache
    s2 = evaluate(run_dir, m, cfg, progress=lambda *_: None)
    assert s2.called == 0 and s2.cached > 0


def test_budget_refuses_upfront(run_dir, tmp_path, monkeypatch):
    monkeypatch.setitem(providers.PROVIDERS, "paid", lambda *a: Response('{"answers":[]}', 1000, 10))
    m = ModelSpec(name="pricey", provider="paid", model_id="x", price_in=1000.0, price_out=1000.0)
    with pytest.raises(BudgetExceeded):
        evaluate(run_dir, m, _cfg(tmp_path, [m], cap=1.0), progress=lambda *_: None)


def test_budget_stops_mid_run_when_real_cost_exceeds_estimate(run_dir, tmp_path, monkeypatch):
    calls = []

    def expensive(m, images, system, user):
        calls.append(1)
        return Response('{"answers":[]}', 5_000_000, 0)  # 5M tokens: far above the estimate

    monkeypatch.setitem(providers.PROVIDERS, "paid", expensive)
    m = ModelSpec(name="surprise", provider="paid", model_id="x", price_in=1.0, concurrency=1)
    s = evaluate(run_dir, m, _cfg(tmp_path, [m], cap=1.0), progress=lambda *_: None)
    assert len(calls) == 1 and s.skipped_budget > 0  # first call blew the cap; rest skipped
    ledger = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 1 and ledger[0]["usd"] == pytest.approx(5.0)


def test_access_error_stops_early(run_dir, tmp_path, monkeypatch):
    calls = []

    def denied(m, images, system, user):
        calls.append(1)
        return Response("", error="AccessDeniedException: Bearer Token has expired")

    monkeypatch.setitem(providers.PROVIDERS, "paid", denied)
    m = ModelSpec(name="expired", provider="paid", model_id="x", concurrency=1)
    s = evaluate(run_dir, m, _cfg(tmp_path, [m]), progress=lambda *_: None)
    assert len(calls) == 1 and s.skipped_auth > 0
    assert any("access/quota error" in n for n in s.notes)


def test_sample_documents_spreads_and_nests():
    from subtext.eval.runner import sample_documents

    docs = {}
    for f in range(1, 5):
        for v in range(1, 5):
            for cap in ("clean000", "phone100", "crop100"):
                docs[(f"images/F0{f}-v{v}_{cap}_p1.jpg",)] = [{"id": f"{f}{v}{cap}"}]
    s12 = list(sample_documents(docs, 12))
    assert len(s12) == 12
    assert {k[0].split("_")[0].split("-")[0] for k in s12} == {"images/F01", "images/F02", "images/F03", "images/F04"}
    assert {k[0].split("_")[1] for k in s12} == {"clean000", "phone100", "crop100"}
    assert list(sample_documents(docs, 30))[:12] == s12  # samples nest
    assert list(sample_documents(docs, 12)) == s12  # deterministic


def test_shared_subsets():
    from subtext.score.metrics import shared_subsets

    def rows(ids, ok):
        return [{"id": i, "capture": "clean0", "correct": ok, "file_id": i} for i in ids]

    out = {
        "big": {"rows": rows("abcdef", True)},
        "small": {"rows": rows("ab", False)},
        "~base": {"rows": rows("abcdef", False)},
    }
    sub = shared_subsets(out)
    assert len(sub) == 1 and sub[0]["basis"] == "small" and sub[0]["items"] == 2
    assert sub[0]["scores"]["big"]["acc"] == 1.0 and sub[0]["scores"]["small"]["acc"] == 0.0
    assert "~base" in sub[0]["scores"]


def test_api_errors_are_not_scored_but_parse_errors_are():
    from subtext.score.metrics import score_model

    base = {
        "file_id": "f",
        "family": "F",
        "variant": "v",
        "template": "t",
        "answer_type": "number",
        "reasoning": "R1",
        "relabelled": False,
        "capture": {"profile": "clean", "strength": 0.0},
        "channels": [],
        "answer": "5",
        "pack": "tpa_std",
        "options": None,
    }
    tasks = [{**base, "id": "a"}, {**base, "id": "b"}, {**base, "id": "c"}]
    res = {"a": {"answer": "5"}, "b": {"answer": "", "error": "URLError: reset"}, "c": {"answer": "", "error": "parse"}}
    s = score_model(tasks, res)
    assert s["answered"] == 2 and s["item"]["acc"] == 0.5
