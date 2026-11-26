"""Leak guard: keys live only in the git-ignored .env. These tests never open .env itself."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KEY_LINE = re.compile(r"(?m)^[ \t]*[A-Z0-9_]*(TOKEN|KEY|SECRET)[A-Z0-9_]*[ \t]*=[ \t]*[^\s#]+")
AWS_LIKE = re.compile(r"\b(AKIA[0-9A-Z]{16}|ABSK[A-Za-z0-9+/=]{20,})\b")


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


pytestmark = pytest.mark.skipif(_git("rev-parse").returncode != 0, reason="not a git checkout")


@pytest.mark.parametrize("path", [".env", "pilot/.env", "sub/dir/.env"])
def test_env_files_are_git_ignored(path):
    assert _git("check-ignore", "-q", path).returncode == 0, f"{path} is not ignored by git"


def test_no_env_file_is_tracked():
    tracked = _git("ls-files").stdout.splitlines()
    assert not [f for f in tracked if Path(f).name == ".env"]


def test_no_secret_values_in_tracked_files():
    offenders = []
    for f in _git("ls-files").stdout.splitlines():
        p = ROOT / f
        if p.suffix in (".png", ".jpg", ".npy", ".pdf") or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if AWS_LIKE.search(text):
            offenders.append(f"{f}: AWS-style key")
        for m in KEY_LINE.finditer(text):
            if f.endswith((".py", ".md")):  # code/docs mention variable names, e.g. in f-strings
                continue
            offenders.append(f"{f}: {m.group(0).split('=')[0].strip()}=<value>")
    assert not offenders, offenders
