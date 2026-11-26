"""G6 human audit: a person answers a stratified sample of questions from the images alone, without seeing the
reference answers. Agreement with the solver's answers is independent evidence that the reference answers are
right and that the image holds enough evidence to answer.

The audit must be done by a human. Answers are appended to runs/<run>/audit/human.jsonl, so a session can be
stopped and resumed at any point.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from subtext.score.checkers import check


def sample(tasks: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Stratified sample: round-robin over (template, capture) cells in a seeded order, so every question type
    and capture appears before any cell gets a second item. Relabelled (CANNOT_DETERMINE) items are included at
    their natural rate, because the auditor must also be able to say an answer cannot be read."""
    rng = random.Random(seed)
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for t in tasks:
        cells[(t["template"], t["capture"]["profile"])].append(t)
    for v in cells.values():
        rng.shuffle(v)
    keys = sorted(cells)
    rng.shuffle(keys)
    out: list[dict] = []
    while len(out) < n and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(out) < n:
                out.append(cells[k].pop())
    return out


def _evidence_pages(task: dict, marks: list[dict]) -> list[int]:
    """1-based page numbers that hold the evidence named in the task's trace (all pages if none is found).
    Pointing the auditor at the right page is fine: the audit checks the answer, not the auditor's search."""
    pages: set[int] = set()
    for item in task.get("trace", []):
        kind, _, rest = item.partition(":")
        for i, pg in enumerate(marks, 1):
            keys = set(pg.get("targets", {})) | {m["target"] for m in pg.get("marks", [])}
            if kind == "bill" or kind == "pharm":
                hit = f"{kind}:{rest.split(':')[0]}" in keys
            elif kind == "form":
                hit = any(k.startswith(f"form:{rest}:") for k in keys)
            elif kind in ("hand", "printed", "sig"):
                hit = any(k in keys for k in (item, f"{item}_a"))
                if rest.startswith("summary"):
                    hit = hit or pg["page"] == "summary_bill"
                elif rest == "breakup":
                    hit = hit or pg["page"].startswith("breakup")
            else:
                hit = False
            if hit:
                pages.add(i)
    return sorted(pages) or list(range(1, len(marks) + 1))


def _open(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(path)  # noqa: S606 - opens the image in the user's default viewer
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except OSError:
        pass


def load_answers(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r.get("id")}


def run_audit(run: Path, n: int = 100, seed: int = 0, open_images: bool = True, ask=input, say=print) -> int:
    """Interactive loop. Returns how many items are answered in total."""
    from subtext.score.metrics import load_tasks

    run = Path(run)
    tasks = load_tasks(run)
    out = run / "audit" / "human.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = load_answers(out)
    todo = [t for t in sample(tasks, n, seed) if t["id"] not in done]
    say(
        f"{len(done)} answered, {len(todo)} to go. Type the answer, 'cd' = CANNOT_DETERMINE, 's' = skip, 'q' = quit."
    )
    for k, t in enumerate(todo, 1):
        marks = json.loads((run / "private" / "marks" / f"{t['file_id']}.json").read_text(encoding="utf-8"))
        pages = _evidence_pages(t, marks)
        paths = [run / t["pages"][p - 1] for p in pages if p - 1 < len(t["pages"])]
        say(f"\n[{len(done) + k}/{len(done) + len(todo)}]  {t['file_id']}  capture={t['capture']['profile']}")
        say("look at: " + ", ".join(str(p) for p in paths))
        if open_images:
            for p in paths:
                _open(p)
        say(t["question"])
        if t.get("options"):
            say("options: " + " | ".join(t["options"]))
        t0 = time.time()
        a = ask("> ").strip()
        if a.lower() == "q":
            break
        if a.lower() == "s" or not a:
            continue
        if a.lower() == "cd":
            a = "CANNOT_DETERMINE"
        rec = {
            "id": t["id"],
            "answer": a,
            "seconds": round(time.time() - t0, 1),
            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        done[t["id"]] = rec
    return len(done)


def _wilson(k: int, n: int, z: float = 1.96) -> list[float | None]:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def report(run: Path) -> dict:
    """Agreement between the human's answers and the reference answers, using the same checkers as models."""
    from subtext.score.metrics import load_tasks

    run = Path(run)
    tasks = {t["id"]: t for t in load_tasks(run)}
    answers = load_answers(run / "audit" / "human.jsonl")
    rows = []
    for i, a in answers.items():
        t = tasks.get(i)
        if t is None:
            continue
        v = check(a["answer"], t["answer"], t["answer_type"], t.get("options"))
        rows.append(
            {
                "id": i,
                "template": t["template"],
                "capture": t["capture"]["profile"],
                "gold": t["answer"],
                "human": a["answer"],
                "agree": v.correct,
                "seconds": a.get("seconds"),
            }
        )
    k = sum(r["agree"] for r in rows)
    by: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by[r["template"]].append(r["agree"])
    res = {
        "n": len(rows),
        "agreement": round(k / len(rows), 4) if rows else None,
        "ci95": _wilson(k, len(rows)),
        "by_template": {t: {"n": len(v), "agree": round(sum(v) / len(v), 4)} for t, v in sorted(by.items())},
        "by_capture": dict(Counter(r["capture"] for r in rows)),
        "median_seconds": sorted(r["seconds"] or 0 for r in rows)[len(rows) // 2] if rows else None,
        "disagreements": [r for r in rows if not r["agree"]],
    }
    (run / "findings").mkdir(exist_ok=True)
    (run / "findings" / "audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
