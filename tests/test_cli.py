import json

import pytest
import yaml
from test_render import HAVE_FONTS

from subtext.cli import main

pytestmark = pytest.mark.skipif(not HAVE_FONTS, reason="render fonts not available")
SMALL = [
    "--preset",
    "dev",
    "--families",
    "1",
    "--variants",
    "2",
    "--capture",
    "clean",
    "--workers",
    "1",
    "--templates",
    "total_admissible,cashless_eligible",
    "--pack",
    "tpa_std=1",
]


def test_dry_run_applies_overrides(capsys):
    assert main(["generate", *SMALL, "--seed", "99", "--lines", "40:44", "--capture", "phone:0.3", "--dry-run"]) == 0
    d = yaml.safe_load(capsys.readouterr().out)
    assert d["seed"] == 99 and d["families"] == 1 and d["packs"] == [{"id": "tpa_std", "weight": 1}]
    assert d["family_knobs"]["min_lines"] == 40 and d["family_knobs"]["max_lines"] == 44
    assert d["captures"] == [{"profile": "clean", "strength": 0.0}, {"profile": "phone", "strength": 0.3}]


def test_missing_mark_mix_is_rejected():
    with pytest.raises(SystemExit):
        main(["generate", *SMALL, "--pack", "nosuchpack=1", "--dry-run"])


def test_generation_is_reproducible_and_manifest_has_resolved_config(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["generate", *SMALL, "--seed", "5", "--lines", "36:40", "--out", str(a)]) == 0
    assert main(["generate", *SMALL, "--seed", "5", "--lines", "36:40", "--out", str(b)]) == 0
    ta, tb = (a / "tasks.jsonl").read_text(), (b / "tasks.jsonl").read_text()
    assert ta == tb
    imgs = sorted(p.name for p in (a / "images").glob("*.jpg"))
    assert imgs and all((a / "images" / n).read_bytes() == (b / "images" / n).read_bytes() for n in imgs)
    cfg = json.loads((a / "manifest.json").read_text())["config"]
    assert cfg["seed"] == 5 and cfg["family_knobs"]["max_lines"] == 40
    spec = json.loads(next((a / "private" / "specs").glob("*.json")).read_text())
    assert 36 <= len(spec["family"]["lines"]) <= 40


def test_snapshot_excludes_images(tmp_path, capsys):
    run = tmp_path / "r"
    assert main(["generate", *SMALL, "--out", str(run)]) == 0
    dest = tmp_path / "snap"
    assert main(["snapshot", str(run), str(dest)]) == 0
    assert (dest / "tasks.jsonl").exists() and (dest / "private" / "specs").exists()
    assert not (dest / "images").exists()


def test_home_help_version_and_doctor_never_print_secrets(capsys, monkeypatch):
    monkeypatch.setenv("AZURE_API_KEY", "sk-SECRET-VALUE-123")
    assert main([]) == 0
    home = capsys.readouterr().out
    assert "BUILD" in home and "EVALUATE" in home and "generate" in home
    assert main(["--version"]) == 0 and "subtext" in capsys.readouterr().out
    main(["doctor"])
    out = capsys.readouterr().out
    assert "AZURE_API_KEY" in out and "SECRET-VALUE" not in out
