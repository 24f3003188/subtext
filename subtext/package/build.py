"""Generation pipeline: config -> validated task package on disk.

runs/<run>/
  manifest.json              config, git sha, counts, gate statistics, pack hashes
  tasks.jsonl                private: questions + answers + traces + gate results (schema: Task)
  blind/questions.jsonl      what a model sees (schema: BlindQuestion)
  images/<file>_<capture>_p<n>.jpg
  private/specs/<file>.json  serialised ClaimFile (for re-solving, G1 re-check, attribution)
  private/marks/<file>.json  per-page targets + drawn mark boxes (for overlays and attribution)
"""

from __future__ import annotations

import json
import random
import subprocess
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from subtext.capture.profiles import capture
from subtext.package.schema import BlindQuestion, Task
from subtext.questions.templates import make_questions
from subtext.render.pages import render_claim
from subtext.rules.solver import load_pack
from subtext.spec.models import MarkKind
from subtext.spec.sampler import VariantKnobs, sample_claim_family
from subtext.validate import gates as G

VERSION = "0.1.0"


@dataclass
class RunConfig:
    run_name: str
    seed: int
    families: int
    variants: int
    packs: list[dict]
    mark_mix: dict[str, dict[str, int]]
    templates: list[str]
    captures: list[dict]
    image_quality: int = 88
    on_g4_fail: str = "relabel"  # relabel | drop
    workers: int = 4
    raw: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d and k != "raw"}
        return cls(**known, raw=d)


def derive(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


def _pack_for(cfg: RunConfig, fi: int) -> str:
    r = random.Random(derive(cfg.seed, "pack", fi))
    return r.choices([p["id"] for p in cfg.packs], [p.get("weight", 1) for p in cfg.packs])[0]


class _LazyRefs:
    """Captured page plus reference captures (same seed) computed only if a gate asks for them:
    'no_variant' isolates decisive marks, 'no_family' isolates pre-filled handwriting."""

    def __init__(self, page, cap, prof, seed, strength):
        self.page, self.prof, self.seed, self.strength = page, prof, seed, strength
        self._d = {"cap": cap}

    def __getitem__(self, key):
        if key not in self._d:
            variant, family = {"no_variant": (False, True), "no_family": (True, False)}[key]
            img = self.page.compose(variant=variant, family=family)
            self._d[key] = capture(img, self.prof, self.seed, self.strength).image
        return self._d[key]


def build_family(cfg: RunConfig, fi: int, out: Path) -> dict:
    """Worker: one family end to end. Returns task rows (as dicts) and gate statistics."""
    fid = f"F{fi + 1:02d}"
    pack_id = _pack_for(cfg, fi)
    pack = load_pack(pack_id)
    mix = {MarkKind(k): v for k, v in cfg.mark_mix[pack_id].items()}
    cfs = sample_claim_family(
        fid, derive(cfg.seed, "family", fi), cfg.variants, vknobs=VariantKnobs(mark_mix=mix), pack=pack_id
    )
    stats = Counter()
    rendered = [render_claim(cf) for cf in cfs]
    g3 = G.g3_printed_identity(rendered)
    stats["G3_fail" if not g3.ok else "G3_pass"] += 1
    if not g3.ok:
        return {"tasks": [], "stats": dict(stats), "log": [f"{fid} dropped: {g3.detail}"]}

    rows, log = [], []
    for cf, pages in zip(cfs, rendered, strict=True):
        file_id = f"{fid}-{cf.variant.vid}"
        qs = make_questions(cf, pack, tuple(cfg.templates))
        g1 = G.g1_solver_determinism(cf, pack, tuple(cfg.templates))
        g2 = G.g2_render_integrity(cf, pages, qs)
        stats["G1_pass" if g1.ok else "G1_fail"] += 1
        stats["G2_pass" if g2.ok else "G2_fail"] += 1
        if not (g1.ok and g2.ok):
            log.append(f"{file_id} dropped: G1={g1.detail} G2={g2.detail}")
            continue
        (out / "private" / "specs" / f"{file_id}.json").write_text(cf.model_dump_json(indent=1), encoding="utf-8")
        (out / "private" / "marks" / f"{file_id}.json").write_text(
            json.dumps([{"page": p.name, "targets": p.targets, "marks": p.marks} for p in pages]), encoding="utf-8"
        )
        stats["files"] += 1
        for cap_cfg in cfg.captures:
            prof, strength = cap_cfg["profile"], float(cap_cfg.get("strength", 1.0))
            tag = f"{prof}{int(round(strength * 100)):03d}"
            captured, names = {}, []
            for pi, p in enumerate(pages):
                seed = derive(cfg.seed, file_id, tag, pi)
                cm = capture(p.compose(), prof, seed, strength)
                captured[pi] = _LazyRefs(p, cm, prof, seed, strength)
                name = f"{file_id}_{tag}_p{pi + 1}.jpg"
                cm.image.save(out / "images" / name, quality=cfg.image_quality)
                names.append(f"images/{name}")
            for q in qs:
                g4, fracs = G.g4_evidence_survival(q, pages, captured)
                stats["G4_pass" if g4.ok else "G4_fail"] += 1
                answer, relabelled = q["answer"], False
                if not g4.ok:
                    if cfg.on_g4_fail == "drop":
                        continue
                    answer, relabelled = "CANNOT_DETERMINE", True
                rows.append(
                    Task(
                        id="",
                        file_id=file_id,
                        family=fid,
                        variant=cf.variant.vid,
                        capture={"profile": prof, "strength": strength, "seed": derive(cfg.seed, file_id, tag, 0)},
                        pages=names,
                        template=q["template"],
                        question=q["question"],
                        answer_type=q["answer_type"],
                        answer=answer,
                        original_answer=q["answer"],
                        relabelled=relabelled,
                        options=q["options"],
                        reasoning=q["reasoning"],
                        channels=q["channels"],
                        pack=q["pack"],
                        pack_sha=q["pack_sha"],
                        trace=q["trace"],
                        survival=fracs,
                        gates={"G1": g1.as_dict(), "G2": g2.as_dict(), "G3": g3.as_dict(), "G4": g4.as_dict()},
                    ).model_dump()
                )
    return {"tasks": rows, "stats": dict(stats), "log": log}


def _git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10).stdout
        return sha.strip() + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def generate(cfg: RunConfig, out: Path, workers: int | None = None, progress=print) -> dict:
    for sub in ("images", "blind", "private/specs", "private/marks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = []
    n_workers = workers or cfg.workers
    if n_workers > 1:
        with ProcessPoolExecutor(n_workers) as ex:
            futs = [ex.submit(build_family, cfg, fi, out) for fi in range(cfg.families)]
            for i, f in enumerate(futs, 1):
                results.append(f.result())
                progress(f"  family {i}/{cfg.families} done ({time.time() - t0:.0f}s)")
    else:
        for fi in range(cfg.families):
            results.append(build_family(cfg, fi, out))
            progress(f"  family {fi + 1}/{cfg.families} done ({time.time() - t0:.0f}s)")

    tasks = [t for r in results for t in r["tasks"]]
    for i, t in enumerate(tasks):
        t["id"] = f"t{i:05d}"
    stats = Counter()
    for r in results:
        stats.update(r["stats"])
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(Task(**t).model_dump_json() + "\n")  # G7 on write
    blind = [
        BlindQuestion(
            id=t["id"], pages=t["pages"], question=t["question"], answer_type=t["answer_type"], options=t["options"]
        )
        for t in tasks
    ]
    random.Random(cfg.seed).shuffle(blind)
    with (out / "blind" / "questions.jsonl").open("w", encoding="utf-8") as f:
        for b in blind:
            f.write(b.model_dump_json() + "\n")
    packs = sorted({t["pack"] for t in tasks})
    manifest = {
        "run": cfg.run_name,
        "generator_version": VERSION,
        "git": _git_sha(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "config": cfg.raw,
        "pack_sha": {p: load_pack(p).sha for p in packs},
        "counts": {
            "families": cfg.families,
            "files": stats["files"],
            "tasks": len(tasks),
            "relabelled": sum(t["relabelled"] for t in tasks),
            "by_template": dict(Counter(t["template"] for t in tasks)),
            "by_capture": dict(Counter(f"{t['capture']['profile']}{t['capture']['strength']}" for t in tasks)),
            "by_answer_type": dict(Counter(t["answer_type"] for t in tasks)),
        },
        "gates": dict(stats),
        "log": [line for r in results for line in r["log"]],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest
