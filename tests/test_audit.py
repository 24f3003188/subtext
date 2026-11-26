import json

from subtext.audit import _evidence_pages, report, run_audit, sample


def _tasks():
    out = []
    for i in range(30):
        out.append(
            {
                "id": f"t{i:05d}",
                "file_id": "F01-v1",
                "template": ["total_admissible", "room_category", "date_of_admission"][i % 3],
                "capture": {"profile": ["clean", "phone"][i % 2], "strength": 1.0},
                "answer_type": ["number", "enum", "date"][i % 3],
                "answer": ["1000", "Twin sharing", "12/10/26"][i % 3],
                "options": [[], ["Twin sharing", "Single occupancy"], []][i % 3],
                "question": "Q?",
                "pages": ["images/a.jpg", "images/b.jpg"],
                "trace": ["bill:5:strike"] if i % 3 == 0 else [],
            }
        )
    return out


def test_sample_is_stratified_and_deterministic():
    s = sample(_tasks(), 6, seed=1)
    assert len({(t["template"], t["capture"]["profile"]) for t in s}) == 6
    assert [t["id"] for t in s] == [t["id"] for t in sample(_tasks(), 6, seed=1)]


def test_evidence_pages():
    marks = [
        {"page": "part_a_1", "targets": {}, "marks": []},
        {"page": "breakup_1", "targets": {"bill:5": [0]}, "marks": []},
    ]
    assert _evidence_pages({"trace": ["bill:5:strike"]}, marks) == [2]
    assert _evidence_pages({"trace": []}, marks) == [1, 2]


def test_audit_loop_and_report(tmp_path):
    run = tmp_path / "r"
    (run / "private" / "marks").mkdir(parents=True)
    (run / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in _tasks()))
    (run / "private" / "marks" / "F01-v1.json").write_text(json.dumps([{"page": "p", "targets": {}, "marks": []}] * 2))
    replies = iter(["1,000", "Single occupancy", "s", "q"])
    shown = []
    n = run_audit(run, n=10, seed=0, open_images=False, ask=lambda _: next(replies), say=shown.append)
    assert n == 2 and not any("1000" in str(x) and "gold" in str(x) for x in shown)
    res = report(run)
    assert res["n"] == 2 and res["agreement"] in (0.5, 0.0, 1.0)
    assert (run / "findings" / "audit.json").exists()
    # resumable: answered items are not asked again
    replies2 = iter(["q"])
    assert run_audit(run, n=10, seed=0, open_images=False, ask=lambda _: next(replies2), say=lambda *_: None) == 2
