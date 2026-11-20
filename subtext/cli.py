"""subtext command line.

subtext generate --config configs/dev.yaml [--out runs/dev12] [--workers 3]
subtext validate runs/dev12
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def cmd_generate(args) -> int:
    from subtext.package.build import RunConfig, generate

    cfg = RunConfig.load(args.config)
    out = Path(args.out or f"runs/{cfg.run_name}")
    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"{out} exists and is not empty (use --force to overwrite)")
        return 2
    print(f"generating {cfg.families} families x {cfg.variants} variants -> {out}")
    m = generate(cfg, out, args.workers)
    c = m["counts"]
    print(f"done in {m['seconds']}s: {c['files']} files, {c['tasks']} tasks ({c['relabelled']} relabelled)")
    print("gates:", json.dumps(m["gates"]))
    for line in m["log"]:
        print("  !", line)
    return 0


def cmd_validate(args) -> int:
    from pydantic import ValidationError

    from subtext.package.schema import BlindQuestion, Task
    from subtext.questions.templates import make_questions
    from subtext.rules.solver import load_pack
    from subtext.spec.models import ClaimFile

    run = Path(args.run)
    problems, tasks = [], []
    for i, line in enumerate((run / "tasks.jsonl").read_text(encoding="utf-8").splitlines()):  # G7
        try:
            tasks.append(Task.model_validate_json(line))
        except ValidationError as e:
            problems.append(f"tasks.jsonl line {i + 1}: {e.errors()[0]['msg']}")
    blind = []
    for i, line in enumerate((run / "blind" / "questions.jsonl").read_text(encoding="utf-8").splitlines()):
        try:
            blind.append(BlindQuestion.model_validate_json(line))
        except ValidationError as e:
            problems.append(f"blind line {i + 1}: {e.errors()[0]['msg']}")
    if {b.id for b in blind} != {t.id for t in tasks}:
        problems.append("blind and private task ids differ")
    for t in tasks:  # leak check: blind text never contains the answer
        if t.answer_type in ("number", "date") and t.original_answer in t.question:
            problems.append(f"{t.id}: answer appears in question text")

    by_file: dict[str, list[Task]] = {}
    for t in tasks:
        by_file.setdefault(t.file_id, []).append(t)
    missing = [p for t in tasks for p in t.pages if not (run / p).exists()]
    if missing:
        problems.append(f"{len(set(missing))} image files missing")
    for file_id, ts in by_file.items():  # G1 re-check from the saved spec
        cf = ClaimFile.model_validate_json((run / "private" / "specs" / f"{file_id}.json").read_text(encoding="utf-8"))
        pack = load_pack(ts[0].pack)
        fresh = {q["template"]: q["answer"] for q in make_questions(cf, pack, tuple({t.template for t in ts}))}
        for t in ts:
            if fresh.get(t.template) != t.original_answer:
                problems.append(f"{t.id}: re-solved {fresh.get(t.template)} != stored {t.original_answer}")
            if t.pack_sha != pack.sha:
                problems.append(f"{t.id}: pack {t.pack} changed since generation")

    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"run {m['run']} (git {m['git']}): {len(by_file)} files, {len(tasks)} tasks, "
        f"{sum(t.relabelled for t in tasks)} relabelled CANNOT_DETERMINE"
    )
    print("generation gates:", json.dumps(m["gates"]))
    print("templates:", dict(Counter(t.template for t in tasks)))
    print("answer types:", dict(Counter(t.answer_type for t in tasks)))
    if problems:
        print(f"FAIL: {len(problems)} problems")
        for p in problems[:30]:
            print("  -", p)
        return 1
    print("OK: schema (G7), re-solve (G1), images, blind/private consistency, leak check")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="subtext")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="build a validated task package")
    g.add_argument("--config", required=True)
    g.add_argument("--out")
    g.add_argument("--workers", type=int)
    g.add_argument("--force", action="store_true")
    g.set_defaults(fn=cmd_generate)
    v = sub.add_parser("validate", help="re-check a task package")
    v.add_argument("run")
    v.set_defaults(fn=cmd_validate)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
