"""subtext command line.

subtext generate --preset dev [overrides...]      (see: subtext generate --help)
subtext preview  --preset dev --capture phone
subtext validate runs/dev16
subtext eval runs/dev16 [--only nova-lite claude-haiku-4.5] [--limit-docs 2] [--max-usd 1]
subtext score runs/dev16
subtext budget
subtext snapshot runs/showcase showcase
subtext models [list | add | remove | enable | disable | services]
subtext audit runs/showcase [--n 100] [--report]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from subtext import ui

GEN_HELP = """examples:
  subtext generate --preset showcase                      reproduce the showcase package exactly
  subtext generate --preset dev --seed 7 --families 5     same settings, new seed and size
  subtext generate --preset dev --capture clean --capture phone:0.5 --capture fax
  subtext generate --preset dev --pack tpa_alt --lines 40:60 --mark-mix "tpa_alt:x_margin=3,circle_query=2"
  subtext generate --preset dev --dry-run                 print the fully resolved settings only
"""


def _parse_pairs(text: str, cast=int) -> dict:
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        k, _, v = part.partition("=")
        out[k.strip()] = cast(v) if v else 1
    return out


def _range(text: str) -> list[int]:
    a, _, b = text.partition(":")
    return [int(a), int(b or a)]


def build_config(args):
    """Preset/config file + command-line overrides -> RunConfig (resolved settings go into the manifest)."""
    import yaml

    from subtext.package.build import RunConfig

    path = Path(args.config) if args.config else Path("configs") / f"{args.preset or 'dev'}.yaml"
    if not path.exists():
        raise SystemExit(f"config not found: {path} (presets live in configs/<name>.yaml)")
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("seed", "families", "variants", "workers"):
        if getattr(args, key, None) is not None:
            d[key] = getattr(args, key)
    if args.name:
        d["run_name"] = args.name
    if args.quality is not None:
        d["image_quality"] = args.quality
    if args.on_g4_fail:
        d["on_g4_fail"] = args.on_g4_fail
    if args.templates:
        d["templates"] = [t.strip() for t in args.templates.split(",") if t.strip()]
    if args.pack:
        d["packs"] = [{"id": k, "weight": w} for x in args.pack for k, w in _parse_pairs(x).items()]
    if args.capture:
        caps = []
        for c in args.capture:
            prof, _, st = c.partition(":")
            caps.append({"profile": prof, "strength": float(st) if st else (0.0 if prof == "clean" else 1.0)})
        d["captures"] = caps
    for mm in args.mark_mix or []:
        pack, _, rest = mm.partition(":")
        d.setdefault("mark_mix", {})[pack] = _parse_pairs(rest)
    fk, vk = dict(d.get("family_knobs", {})), dict(d.get("variant_knobs", {}))
    if args.lines:
        fk["min_lines"], fk["max_lines"] = _range(args.lines)
    if args.stay_days:
        fk["stay_days"] = _range(args.stay_days)
    for key in ("return_rate", "p_claimed_mismatch", "p_summary_mismatch", "p_pharmacy"):
        if getattr(args, key) is not None:
            fk[key] = getattr(args, key)
    for key in (
        "correction_rate",
        "p_injury",
        "p_network",
        "insured_sign_rate",
        "pharmacy_marks",
        "pencil_rate",
        "partial_strike_rate",
        "faded_stamp_rate",
    ):
        if getattr(args, key) is not None:
            vk[key] = getattr(args, key)
    d["family_knobs"], d["variant_knobs"] = fk, vk
    cfg = RunConfig.from_dict(d)
    missing = {p["id"] for p in cfg.packs} - set(cfg.mark_mix)
    if missing:
        raise SystemExit(f"no mark_mix for pack(s) {sorted(missing)}: add --mark-mix PACK:kind=n,...")
    return cfg


def cmd_generate(args) -> int:
    import yaml

    from subtext.package.build import generate

    cfg = build_config(args)
    if args.dry_run:
        print(yaml.safe_dump(cfg.resolved(), sort_keys=False))
        return 0
    out = Path(args.out or f"runs/{cfg.run_name}")
    if out.exists() and any(out.iterdir()) and not args.force:
        ui.fail(f"{out} exists and is not empty (use --force to overwrite)")
        return 2
    n_files = cfg.families * cfg.variants
    ui.info(
        f"generating {cfg.families} families x {cfg.variants} variants = {n_files} claim files "
        f"x {len(cfg.captures)} capture(s) -> [bold]{out}[/bold]"
    )
    m = generate(cfg, out, args.workers, progress=lambda msg: ui.console.print(f"  [dim]{msg.strip()}[/dim]"))
    c, gts = m["counts"], m["gates"]
    ui.ok(f"done in {m['seconds']}s: {c['files']} files, {c['tasks']} tasks ({c['relabelled']} relabelled)")
    ui.table(
        "validity gates",
        [("gate", "left"), ("pass", "right"), ("fail", "right")],
        [[g, gts.get(f"{g}_pass", 0), gts.get(f"{g}_fail", 0)] for g in ("G1", "G2", "G3", "G4")],
    )
    for line in m["log"]:
        ui.warn(line)
    ui.info(f"next: [cyan]subtext validate {out}[/cyan]  then  [cyan]subtext eval {out}[/cyan]")
    return 0


def cmd_preview(args) -> int:
    """Render one claim file (all pages, chosen captures) without gates: a quick look at what options produce."""
    from subtext.capture.profiles import capture
    from subtext.package.build import _pack_for, derive
    from subtext.render.pages import render_claim
    from subtext.spec.models import MarkKind
    from subtext.spec.sampler import FamilyKnobs, VariantKnobs, sample_claim_family

    cfg = build_config(args)
    pack = args.pack_id or _pack_for(cfg, 0)
    if pack not in cfg.mark_mix:
        raise SystemExit(f"no mark_mix for pack {pack}")
    fk = dict(cfg.family_knobs)
    if "stay_days" in fk:
        fk["stay_days"] = tuple(fk["stay_days"])
    mix = {MarkKind(k): v for k, v in cfg.mark_mix[pack].items()}
    cfs = sample_claim_family(
        "F01",
        derive(cfg.seed, "family", 0),
        max(2, args.variant),
        fknobs=FamilyKnobs(**fk),
        vknobs=VariantKnobs(mark_mix=mix, **cfg.variant_knobs),
        pack=pack,
    )
    cf = cfs[args.variant - 1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cap in cfg.captures:
        prof, st = cap["profile"], float(cap.get("strength", 1.0))
        for i, page in enumerate(render_claim(cf)):
            img = capture(page.compose(), prof, derive(cfg.seed, "preview", prof, i), st).image
            img.save(out / f"{cf.file_key.replace('/', '-')}_{prof}{int(st * 100):03d}_p{i + 1}.jpg", quality=88)
    ui.ok(f"preview pages for {cf.file_key} ({pack}) written to [bold]{out}[/bold]")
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
        if t.answer_type in ("number", "date") and re.search(
            rf"(?<![\d,./]){re.escape(t.original_answer)}(?![\d,./])", t.question.replace(",", "")
        ):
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
    ui.info(
        f"run [bold]{m['run']}[/bold] (git {m['git']}): {len(by_file)} files, {len(tasks)} tasks, "
        f"{sum(t.relabelled for t in tasks)} relabelled CANNOT_DETERMINE"
    )
    ui.table(
        "tasks per template",
        [("template", "left"), ("tasks", "right")],
        sorted(Counter(t.template for t in tasks).items()),
    )
    if problems:
        ui.fail(f"FAIL: {len(problems)} problems")
        for prob in problems[:30]:
            ui.console.print(f"   - {prob}")
        return 1
    ui.ok("OK: schema (G7), re-solve (G1), images, blind/private consistency, leak check")
    return 0


def cmd_eval(args) -> int:
    from subtext.eval.runner import BudgetExceeded, EvalConfig, evaluate

    cfg = EvalConfig.load(args.models)
    if args.max_usd is not None:
        cfg.max_usd = min(cfg.max_usd, args.max_usd)
    chosen = [m for m in cfg.models if (m.name in args.only if args.only else m.enabled)]
    if not chosen:
        ui.fail("no models selected (enable some in configs/models.yaml or pass --only NAME)")
        return 2
    rc, rows = 0, []
    for m in chosen:
        try:
            s = evaluate(
                Path(args.run),
                m,
                cfg,
                args.limit_docs,
                progress=lambda msg: ui.console.print(f"  [dim]{msg.strip()}[/dim]"),
                sample=args.sample,
            )
            rows.append([m.name, s.docs, s.called, s.cached, s.errors, f"${s.usd:.4f}"])
            for note in s.notes:
                ui.warn(f"{m.name}: {note}")
        except BudgetExceeded as e:
            ui.fail(f"{m.name} refused: {e}")
            rc = 3
    if rows:
        ui.table(
            "evaluation",
            [
                ("model", "left"),
                ("docs", "right"),
                ("called", "right"),
                ("cached", "right"),
                ("errors", "right"),
                ("cost", "right"),
            ],
            rows,
        )
        ui.info(f"next: [cyan]subtext score {args.run}[/cyan]")
    return rc


def cmd_score(args) -> int:
    from subtext.score.metrics import score_run

    scores = score_run(Path(args.run))
    if not scores:
        ui.warn("no results yet: run `subtext eval` first")
        return 2
    caps = sorted({c for s in scores.values() for c in s.get("by_capture", {})})
    rows = []
    for m, s in sorted(scores.items(), key=lambda kv: -(kv[1].get("item", {}).get("acc") or 0)):
        if not s.get("answered"):
            continue
        ci = s["item"]["ci95"]
        ci_s = f"{ci[0] * 100:.0f}-{ci[1] * 100:.0f}%" if ci[0] is not None else "-"
        rows.append(
            [
                m,
                s["answered"],
                ui.pct(s["item"]["acc"]),
                ci_s,
                ui.pct(s["worst_case"]["acc"]),
                *[ui.pct(s["by_capture"].get(c, {}).get("acc")) for c in caps],
            ]
        )
    ui.table(
        "scores",
        [
            ("model", "left"),
            ("items", "right"),
            ("accuracy", "right"),
            ("95% CI", "right"),
            ("worst-case", "right"),
            *[(c, "right") for c in caps],
        ],
        rows,
    )
    from subtext.score.metrics import shared_subsets

    for sub in shared_subsets(scores):
        sc = sub["scores"]
        ui.table(
            f"same {sub['items']} questions that {sub['basis']} answered (fair comparison on its sample)",
            [("model", "left"), ("accuracy", "right"), ("95% CI", "right")],
            [
                [m, ui.pct(v["acc"]), f"{v['ci95'][0] * 100:.0f}-{v['ci95'][1] * 100:.0f}%" if v["ci95"][0] else "-"]
                for m, v in sorted(sc.items(), key=lambda kv: -(kv[1]["acc"] or 0))
            ],
        )
    modes_rows = []
    for m, s in scores.items():
        if m.startswith("~"):
            continue
        modes: dict[str, int] = {}
        for labs in s.get("error_modes", {}).values():
            for lab, n in labs.items():
                modes[lab] = modes.get(lab, 0) + n
        top = sorted(modes.items(), key=lambda kv: -kv[1])[:4]
        if top:
            modes_rows.append([m, ", ".join(f"{lab} x{n}" for lab, n in top)])
    if modes_rows:
        ui.table(
            "why answers were wrong (counterfactual attribution)",
            [("model", "left"), ("top error modes", "left")],
            modes_rows,
        )
    kinds = sorted({k for s in scores.values() for k in s.get("mark_recall", {})})
    if kinds:
        ui.table(
            "which marks models see (share of decisive marked lines listed, all captures)",
            [("model", "left"), *[(k, "right") for k in kinds]],
            [
                [m, *[ui.pct(s.get("mark_recall", {}).get(k, {}).get("all", {}).get("recall")) for k in kinds]]
                for m, s in scores.items()
            ],
        )
    ui.info(f"full breakdowns: {Path(args.run) / 'findings' / 'scores.json'}")
    return 0


def cmd_budget(args) -> int:
    from subtext.eval.runner import EvalConfig, Ledger

    cfg = EvalConfig.load(args.models)
    led = Ledger(cfg.ledger, cfg.max_usd)
    by: dict[str, float] = {}
    for r in led.rows():
        by[r["model"]] = by.get(r["model"], 0) + r["usd"]
    if by:
        ui.table(
            "spend by model",
            [("model", "left"), ("USD", "right")],
            [[k, f"${v:.4f}"] for k, v in sorted(by.items(), key=lambda kv: -kv[1])],
        )
    spent = led.spent()
    (ui.ok if spent < 0.8 * cfg.max_usd else ui.warn)(
        f"spent ${spent:.4f} of ${cfg.max_usd:.2f} cap ({spent / cfg.max_usd * 100:.1f}%)"
        f"  [dim]ledger: {led.path}[/dim]"
    )
    return 0


MODELS_ADD_EXAMPLES = """Add a model to configs/models.yaml. Examples:
  subtext models add sonnet anthropic/claude-sonnet-5.5 --via openrouter --price-in 3 --price-out 15
  subtext models add gemini-flash gemini-3.8-flash --via gemini --price-in 0.3 --price-out 2.5
  subtext models add gpt5 my-gpt5-deployment --via azure --price-in 1.25 --price-out 10
  subtext models add llava llava:13b --via ollama
Put the key in .env under the name shown by `subtext models services`."""


def cmd_models(args) -> int:
    """List, add, remove, enable or disable models without editing configs/models.yaml by hand."""
    import os
    from types import SimpleNamespace

    from subtext.eval import model_config as MC
    from subtext.eval.providers import load_env

    path = Path(args.models)
    action = getattr(args, "mcmd", None) or "list"
    try:
        if action == "services":
            ui.table(
                "services for --via",
                [("service", "left"), ("what it is", "left"), ("key in .env", "left")],
                [[k, MC.PRESET_NOTES[k], v.get("key_env", "-")] for k, v in MC.PRESETS.items()],
            )
            return 0
        if action == "add":
            entry = MC.build_entry(
                args.name,
                args.model_id,
                via=args.via,
                provider=args.provider,
                base_url=args.base_url,
                key_env=args.key_env,
                api_version=args.api_version,
                region=args.region,
                price_in=args.price_in,
                price_out=args.price_out,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                tpm=args.tpm,
                enabled=False if args.disabled else None,
            )
            MC.add_model(path, entry, replace=args.replace)
            ui.ok(f"added {args.name} -> {path}")
            if entry.get("key_env"):
                load_env()
                if not os.environ.get(entry["key_env"]):
                    ui.warn(f"{entry['key_env']} is not set yet: add it to .env (never committed)")
            if not entry.get("price_in"):
                ui.warn("no price given: the spending cap cannot count this model's cost (use --price-in/--price-out)")
            if args.probe:
                return cmd_probe(SimpleNamespace(models=str(path), only=[args.name]))
            ui.info(f"next: subtext probe --only {args.name}   then   subtext eval RUN --only {args.name}")
            return 0
        if action == "remove":
            MC.remove_model(path, args.name)
            ui.ok(f"removed {args.name}")
            return 0
        if action in ("enable", "disable"):
            changed = MC.set_enabled(path, args.name, action == "enable")
            ui.ok(f"{args.name} {action}d" if changed else f"{args.name} was already {action}d")
            return 0
    except MC.ModelConfigError as e:
        ui.fail(str(e))
        return 2
    # list
    load_env()
    rows = []
    for m in MC.load_entries(path):
        key = m.get("key_env")
        key_s = "-" if not key else ("[green]set[/green]" if os.environ.get(key) else "[yellow]missing[/yellow]")
        on = m.get("enabled", True)
        rows.append(
            [
                m["name"],
                "[green]on[/green]" if on else "[dim]off[/dim]",
                m.get("provider", "?"),
                str(m.get("model_id", ""))[:38],
                key_s,
                f"{m.get('price_in', 0):g} / {m.get('price_out', 0):g}",
            ]
        )
    ui.table(
        f"models ({path})",
        [
            ("name", "left"),
            ("eval", "center"),
            ("provider", "left"),
            ("model id", "left"),
            ("key", "center"),
            ("USD per 1M in / out", "right"),
        ],
        rows,
    )
    ui.info("'on' models run by default in `subtext eval`; pick others with --only NAME")
    ui.info("change with: subtext models add | remove | enable | disable | services   (subtext models add -h)")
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
        bad, rows = 0, []
        for m in chosen:
            m.max_tokens = 20
            r = ask(m, [img], "Reply with the single word OK.", "Reply with the single word OK.")
            good = not r.error
            bad += not good
            rows.append(
                [
                    m.name,
                    m.provider,
                    "[green]OK[/green]" if good else "[red]FAIL[/red]",
                    (r.error or r.text.strip())[:90],
                ]
            )
    ui.table("model access", [("model", "left"), ("provider", "left"), ("status", "center"), ("detail", "left")], rows)
    return 1 if bad else 0


def cmd_snapshot(args) -> int:
    """Copy a run's text artefacts (manifest, tasks, blind questions, model answers, findings, specs, mark boxes)
    into a folder meant for git. Images and the response cache are left out: images are regenerated from the
    preset's seed, and committed answers are scored without calling any model."""
    import shutil

    src, dst = Path(args.run), Path(args.dest)
    if not (src / "manifest.json").exists():
        raise SystemExit(f"{src} is not a run folder")
    dst.mkdir(parents=True, exist_ok=True)
    keep = ["manifest.json", "tasks.jsonl", "blind", "results", "findings", "audit", "private/specs", "private/marks"]
    n = 0
    for k in keep:
        a, b = src / k, dst / k
        if a.is_dir():
            if b.exists():
                shutil.rmtree(b)
            shutil.copytree(a, b)
            n += sum(1 for _ in b.rglob("*") if _.is_file())
        elif a.exists():
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a, b)
            n += 1
    size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
    ui.ok(f"snapshot: {n} files, {size:.1f} MB -> [bold]{dst}[/bold] (images excluded; regenerate from the preset)")
    return 0


def cmd_audit(args) -> int:
    """G6: a human answers a stratified sample blind; --report scores agreement with the reference answers."""
    from subtext.audit import report, run_audit

    run = Path(args.run)
    if not (run / "tasks.jsonl").exists():
        raise SystemExit(f"{run} is not a run folder")
    if not args.report:
        ui.info("answer from the images only; the reference answers are never shown")
        run_audit(run, n=args.n, seed=args.seed, open_images=not args.no_open)
    res = report(run)
    if not res["n"]:
        ui.warn("no audit answers yet")
        return 0
    ci = res["ci95"]
    ui.table(
        "human audit (G6): agreement with reference answers",
        [("question type", "left"), ("n", "right"), ("agree", "right")],
        [[t, v["n"], ui.pct(v["agree"])] for t, v in res["by_template"].items()]
        + [["ALL", res["n"], ui.pct(res["agreement"])]],
    )
    ui.info(
        f"95% CI {ci[0] * 100:.1f}-{ci[1] * 100:.1f}%; {len(res['disagreements'])} disagreements listed in "
        f"{run / 'findings' / 'audit.json'}"
    )
    return 0


def cmd_doctor(args) -> int:
    """Setup check. Never prints key values: only whether each expected variable is present."""
    import os
    import subprocess

    from subtext.eval.providers import load_env
    from subtext.eval.runner import EvalConfig, Ledger
    from subtext.render import ink

    ui.banner()
    problems = 0
    v = sys.version_info
    (ui.ok if v >= (3, 11) else ui.fail)(f"python {v.major}.{v.minor}.{v.micro}")
    for kind in ("sans", "sans_bold", "hand_block", "hand_print", "hand_cursive"):
        try:
            ui.ok(f"font {kind:<12} {ink.find_font(kind).name}")
        except FileNotFoundError:
            problems += 1
            ui.fail(f"font {kind:<12} missing (add an OFL font to subtext/data/fonts)")
    env_present = Path(".env").exists()
    (ui.ok if env_present else ui.warn)(f".env {'present' if env_present else 'not found (copy .env.example)'}")
    try:
        ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], capture_output=True).returncode == 0
        (ui.ok if ignored else ui.fail)(f".env {'is' if ignored else 'is NOT'} git-ignored")
        problems += not ignored
    except OSError:
        ui.warn("git not found; cannot verify that .env is ignored")
    load_env()
    cfg = EvalConfig.load(args.models)
    needed = sorted(
        {m.key_env for m in cfg.models if m.enabled and m.key_env}
        | ({"AWS_BEARER_TOKEN_BEDROCK"} if any(m.enabled and m.provider == "bedrock" for m in cfg.models) else set())
    )
    for k in needed:
        (ui.ok if os.environ.get(k) else ui.warn)(f"{k:<26} {'set' if os.environ.get(k) else 'not set'}")
    for m in cfg.models:
        if m.enabled and "${" in (m.base_url or ""):
            problems += 1
            ui.fail(f"{m.name}: unresolved variable in base_url ({m.base_url}); add it to .env")
    enabled = [m.name for m in cfg.models if m.enabled]
    ui.info(f"enabled models: {', '.join(enabled) or 'none'}  [dim](configs/models.yaml)[/dim]")
    led = Ledger(cfg.ledger, cfg.max_usd)
    ui.info(f"spent ${led.spent():.4f} of ${cfg.max_usd:.2f} budget cap")
    if args.probe:
        return cmd_probe(argparse.Namespace(models=args.models, only=None)) or (1 if problems else 0)
    ui.info("add [cyan]--probe[/cyan] to also test model access (near-free calls)")
    return 1 if problems else 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        ui.home()
        return 0
    if argv[0] in ("-V", "--version", "version"):
        ui.console.print(f"subtext {ui.VERSION}")
        return 0
    if argv[0] == "help":
        argv = [*argv[1:2], "--help"] if len(argv) > 1 else []
        if not argv:
            ui.home()
            return 0
    ap = argparse.ArgumentParser(
        prog="subtext", description="SUBTEXT: visual task factory (run `subtext` for an overview)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="<command>")

    def gen_options(sp):
        src = sp.add_mutually_exclusive_group()
        src.add_argument("--preset", help="configs/<name>.yaml, e.g. dev or showcase (default: dev)")
        src.add_argument("--config", help="path to a run config YAML")
        sp.add_argument("--name", help="run name (output folder runs/<name>)")
        sp.add_argument("--seed", type=int)
        sp.add_argument("--families", type=int, help="number of printed families")
        sp.add_argument("--variants", type=int, help="annotation variants per family")
        sp.add_argument("--pack", action="append", help="rule pack weight, e.g. tpa_std=2 (repeatable)")
        sp.add_argument("--mark-mix", action="append", help="marks per variant, e.g. tpa_std:strike=2,nme=1")
        sp.add_argument("--templates", help="comma-separated question templates")
        sp.add_argument(
            "--capture", action="append", help="profile[:strength]: clean, scan:0.7, fax, phone:1.0 (repeatable)"
        )
        sp.add_argument("--lines", help="bill lines MIN:MAX")
        sp.add_argument("--stay-days", help="length of stay MIN:MAX")
        sp.add_argument("--return-rate", type=float, help="chance a pharmacy item gets a return line")
        sp.add_argument("--correction-rate", type=float, help="chance a tick shows a scribbled-over choice")
        sp.add_argument("--p-injury", type=float)
        sp.add_argument("--p-network", type=float)
        sp.add_argument("--insured-sign-rate", type=float)
        sp.add_argument("--p-pharmacy", type=float, help="chance a file has a handwritten pharmacy cash memo")
        sp.add_argument("--pharmacy-marks", type=int, help="TPA marks per pharmacy memo")
        sp.add_argument("--p-claimed-mismatch", type=float, help="chance the handwritten claimed total is wrong")
        sp.add_argument("--p-summary-mismatch", type=float, help="chance a summary-bill head disagrees with break-up")
        sp.add_argument("--pencil-rate", type=float, help="subtle ink: chance a handwritten mark is faint pencil")
        sp.add_argument("--partial-strike-rate", type=float, help="subtle ink: chance a strike covers part of the row")
        sp.add_argument("--faded-stamp-rate", type=float, help="subtle ink: chance a stamp is under-inked")
        sp.add_argument("--quality", type=int, help="JPEG quality of saved pages")
        sp.add_argument("--on-g4-fail", choices=["relabel", "drop"])
        sp.add_argument("--workers", type=int)

    g = sub.add_parser(
        "generate",
        help="build a validated task package",
        epilog=GEN_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    gen_options(g)
    g.add_argument("--out")
    g.add_argument("--force", action="store_true")
    g.add_argument("--dry-run", action="store_true", help="print resolved settings and exit")
    g.set_defaults(fn=cmd_generate)
    pv = sub.add_parser("preview", help="render one claim file with the given options (no gates)")
    gen_options(pv)
    pv.add_argument("--variant", type=int, default=1)
    pv.add_argument("--pack-id", help="force a rule pack for the preview")
    pv.add_argument("--out", default="runs/preview")
    pv.set_defaults(fn=cmd_preview)
    v = sub.add_parser("validate", help="re-check a task package")
    v.add_argument("run")
    v.set_defaults(fn=cmd_validate)
    e = sub.add_parser("eval", help="ask models the blind questions (cached, budget-capped)")
    e.add_argument("run")
    e.add_argument("--models", default="configs/models.yaml")
    e.add_argument("--only", nargs="*", help="model names (default: all enabled)")
    e.add_argument("--limit-docs", type=int, help="first N documents only (smoke test)")
    e.add_argument("--max-usd", type=float, help="lower the cap for this invocation")
    e.add_argument(
        "--sample", type=int, help="spread-out subset of N documents (every capture and claim first; samples nest)"
    )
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
    sn = sub.add_parser("snapshot", help="save a run's answers/results (no images) to a git-friendly folder")
    sn.add_argument("run")
    sn.add_argument("dest")
    sn.set_defaults(fn=cmd_snapshot)
    mp = sub.add_parser("models", help="list, add, remove, enable or disable models (no file editing)")
    mp.add_argument("--models", default="configs/models.yaml")
    mp.set_defaults(fn=cmd_models)
    msub = mp.add_subparsers(dest="mcmd", metavar="ACTION")
    msub.add_parser("list", help="show all models, whether they run by default, and whether their key is set")
    msub.add_parser("services", help="known services you can pass to --via")
    ma = msub.add_parser(
        "add",
        help="add a model",
        description=MODELS_ADD_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ma.add_argument("name", help="short name you will use with --only")
    ma.add_argument("model_id", help="the model id at the service (Azure: the deployment name)")
    ma.add_argument("--via", help="known service: openai, openrouter, aicredits, gemini, xai, ollama, azure, bedrock")
    ma.add_argument("--provider", choices=["openai", "azure", "bedrock"], help="protocol, if not using --via")
    ma.add_argument("--base-url", help="API endpoint (OpenAI-compatible services)")
    ma.add_argument("--key-env", help="name of the .env variable holding the key")
    ma.add_argument("--api-version", help="Azure api-version")
    ma.add_argument("--region", help="Bedrock region")
    ma.add_argument("--price-in", type=float, help="USD per 1M input tokens (for the spending cap)")
    ma.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    ma.add_argument("--max-tokens", type=int, help="output limit; raise it (e.g. 8000+) for models that reason first")
    ma.add_argument("--concurrency", type=int, help="parallel requests")
    ma.add_argument("--tpm", type=int, help="tokens-per-minute pacing budget")
    ma.add_argument("--disabled", action="store_true", help="add it switched off")
    ma.add_argument("--replace", action="store_true", help="overwrite an existing model with this name")
    ma.add_argument("--probe", action="store_true", help="test access right away with a near-free call")
    for act, hlp in (
        ("remove", "delete a model"),
        ("enable", "run it by default"),
        ("disable", "stop running it by default"),
    ):
        x = msub.add_parser(act, help=hlp)
        x.add_argument("name")
    au = sub.add_parser("audit", help="human audit (G6): answer a blind sample; --report scores agreement")
    au.add_argument("run")
    au.add_argument("--n", type=int, default=100, help="sample size (stratified by question type and capture)")
    au.add_argument("--seed", type=int, default=0)
    au.add_argument("--no-open", action="store_true", help="print image paths instead of opening them")
    au.add_argument("--report", action="store_true", help="only score the answers given so far")
    au.set_defaults(fn=cmd_audit)
    dr = sub.add_parser("doctor", help="check fonts, keys (never printed), git safety and model access")
    dr.add_argument("--models", default="configs/models.yaml")
    dr.add_argument("--probe", action="store_true", help="also make near-free access calls")
    dr.set_defaults(fn=cmd_doctor)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        ui.warn("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
