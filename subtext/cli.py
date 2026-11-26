"""subtext command line.

subtext generate --config configs/dev.yaml [--out runs/dev12] [--workers 3]
subtext validate runs/dev12
subtext eval runs/dev12 [--only nova-lite claude-haiku-4.5] [--limit-docs 2] [--max-usd 1]
subtext score runs/dev12
subtext budget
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


def cmd_eval(args) -> int:
    from subtext.eval.runner import BudgetExceeded, EvalConfig, evaluate

    cfg = EvalConfig.load(args.models)
    if args.max_usd is not None:
        cfg.max_usd = min(cfg.max_usd, args.max_usd)
    chosen = [m for m in cfg.models if (m.name in args.only if args.only else m.enabled)]
    if not chosen:
        print("no models selected")
        return 2
    rc = 0
    for m in chosen:
        try:
            s = evaluate(Path(args.run), m, cfg, args.limit_docs)
            print(
                f"[{m.name}] docs={s.docs} called={s.called} cached={s.cached} errors={s.errors} "
                f"cost=${s.usd:.4f}" + (f"  NOTE: {'; '.join(s.notes)}" if s.notes else "")
            )
        except BudgetExceeded as e:
            print(f"[{m.name}] refused: {e}")
            rc = 3
    return rc


def cmd_score(args) -> int:
    from subtext.score.metrics import score_run

    scores = score_run(Path(args.run))
    if not scores:
        print("no results yet: run `subtext eval` first")
        return 2
    caps = sorted({c for s in scores.values() for c in s.get("by_capture", {})})
    head = f"{'model':22} {'items':>6} {'acc':>6} {'95% CI':>15} {'worst-case':>10} " + " ".join(
        f"{c:>9}" for c in caps
    )
    print(head)
    print("-" * len(head))
    for m, s in sorted(scores.items(), key=lambda kv: -(kv[1].get("item", {}).get("acc") or 0)):
        if not s.get("answered"):
            continue
        ci = s["item"]["ci95"]
        ci_s = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci[0] is not None else "-"
        wc = s["worst_case"]["acc"]
        per_cap = " ".join(f"{s['by_capture'].get(c, {}).get('acc') or 0:>9.2f}" for c in caps)
        print(
            f"{m:22} {s['answered']:>6} {s['item']['acc']:>6.2f} {ci_s:>15} "
            f"{(wc if wc is not None else 0):>10.2f} {per_cap}"
        )
    print("\nwhy answers were wrong (counterfactual attribution, top modes per model):")
    for m, s in scores.items():
        modes: dict[str, int] = {}
        for labs in s.get("error_modes", {}).values():
            for lab, n in labs.items():
                modes[lab] = modes.get(lab, 0) + n
        top = sorted(modes.items(), key=lambda kv: -kv[1])[:4]
        if top:
            print(f"  {m:22} " + ", ".join(f"{lab} x{n}" for lab, n in top))
    print(f"\nfull breakdowns: {Path(args.run) / 'findings' / 'scores.json'}")
    return 0


def cmd_budget(args) -> int:
    from subtext.eval.runner import EvalConfig, Ledger

    cfg = EvalConfig.load(args.models)
    led = Ledger(cfg.ledger, cfg.max_usd)
    by: dict[str, float] = {}
    if led.path.exists():
        for line in led.path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            by[r["model"]] = by.get(r["model"], 0) + r["usd"]
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22} ${v:.4f}")
    print(f"spent ${led.spent():.4f} of ${cfg.max_usd:.2f} cap (ledger: {led.path})")
    return 0


def cmd_probe(args) -> int:
    """Tiny one-image call per model to check access before spending on a real run."""
    import io
    import tempfile

    from PIL import Image

    from subtext.eval.providers import ask, load_env
    from subtext.eval.runner import EvalConfig

    load_env()
    cfg = EvalConfig.load(args.models)
    chosen = [m for m in cfg.models if (m.name in args.only if args.only else m.enabled)]
    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / "probe.png"
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buf, "PNG")
        img.write_bytes(buf.getvalue())
        bad = 0
        for m in chosen:
            m.max_tokens = 20
            r = ask(m, [img], "Reply with the single word OK.", "Reply with the single word OK.")
            ok = not r.error
            bad += not ok
            print(f"  {'OK  ' if ok else 'FAIL'} {m.name:22} {r.error or r.text.strip()[:30]}")
    return 1 if bad else 0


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
    e = sub.add_parser("eval", help="ask models the blind questions (cached, budget-capped)")
    e.add_argument("run")
    e.add_argument("--models", default="configs/models.yaml")
    e.add_argument("--only", nargs="*", help="model names (default: all enabled)")
    e.add_argument("--limit-docs", type=int, help="first N documents only (smoke test)")
    e.add_argument("--max-usd", type=float, help="lower the cap for this invocation")
    e.set_defaults(fn=cmd_eval)
    s = sub.add_parser("score", help="score model results against the private answers")
    s.add_argument("run")
    s.set_defaults(fn=cmd_score)
    b = sub.add_parser("budget", help="show money spent from the ledger")
    b.add_argument("--models", default="configs/models.yaml")
    b.set_defaults(fn=cmd_budget)
    pr = sub.add_parser("probe", help="check model access with a tiny call")
    pr.add_argument("--models", default="configs/models.yaml")
    pr.add_argument("--only", nargs="*")
    pr.set_defaults(fn=cmd_probe)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
