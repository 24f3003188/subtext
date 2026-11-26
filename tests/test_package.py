import json

import pytest
from test_render import HAVE_FONTS

from subtext.cli import main
from subtext.package.build import RunConfig, generate

pytestmark = pytest.mark.skipif(not HAVE_FONTS, reason="render fonts not available")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    cfg = RunConfig(
        run_name="t",
        seed=7,
        families=1,
        variants=2,
        packs=[{"id": "tpa_std"}],
        mark_mix={"tpa_std": {"strike": 1, "stamp_nonpayable": 1, "nme": 1, "underline": 1}},
        templates=["total_admissible", "cashless_eligible", "date_of_admission"],
        captures=[{"profile": "clean", "strength": 0.0}],
        workers=1,
        raw={"test": True},
    )
    generate(cfg, out, workers=1, progress=lambda *_: None)
    return out


def test_package_layout(run_dir):
    m = json.loads((run_dir / "manifest.json").read_text())
    assert m["counts"]["files"] == 2 and m["counts"]["tasks"] == 6
    assert m["gates"]["G2_pass"] == 2 and m["gates"].get("G2_fail", 0) == 0
    tasks = [json.loads(x) for x in (run_dir / "tasks.jsonl").read_text().splitlines()]
    referenced = {p for t in tasks for p in t["pages"]}
    assert {f"images/{p.name}" for p in (run_dir / "images").glob("*.jpg")} == referenced
    assert all(5 <= len(t["pages"]) <= 7 for t in tasks)


def test_blind_file_has_no_answers(run_dir):
    for line in (run_dir / "blind" / "questions.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert set(row) == {"id", "pages", "question", "answer_type", "options"}


def test_validate_command_passes(run_dir, capsys):
    assert main(["validate", str(run_dir)]) == 0
    assert "OK:" in capsys.readouterr().out


def test_validate_catches_tampered_answer(run_dir, tmp_path):
    import shutil

    bad = tmp_path / "bad"
    shutil.copytree(run_dir, bad)
    lines = (bad / "tasks.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["original_answer"] = "999999"
    lines[0] = json.dumps(row)
    (bad / "tasks.jsonl").write_text("\n".join(lines) + "\n")
    assert main(["validate", str(bad)]) == 1
