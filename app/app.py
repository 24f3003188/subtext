"""SUBTEXT web server: the website (site/) plus a small JSON API over the real generator.

  GET  /                 landing page            (site/index.html)
  GET  /app              the app page            (site/app.html)
  GET  /api/meta         rule packs, captures, showcase document list, results tables
  POST /api/generate     build one claim file live: pages, questions, solver answers, G4 gate
  GET  /api/explore      one showcase document: pages (redrawn from its seed) and every model's saved answer
  GET  /files/...        rendered page images

No model is called and no API key is needed: model answers come from the committed showcase/ folder.
Run:  python app/app.py   (PORT and HOST env vars are honoured; default 0.0.0.0:7860)
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from subtext.capture.profiles import capture
from subtext.package.build import RunConfig, _pack_for, build_file, derive
from subtext.render.pages import render_claim
from subtext.spec.models import MarkKind
from subtext.spec.sampler import FamilyKnobs, VariantKnobs, sample_claim_family

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
SHOW = ROOT / "showcase"
CACHE = Path(os.environ.get("SUBTEXT_CACHE", Path(tempfile.gettempdir()) / "subtext-demo"))
CACHE.mkdir(parents=True, exist_ok=True)

SHOW_CFG = RunConfig.load(ROOT / "configs" / "showcase.yaml")
CAPTURES = ["clean", "scan", "fax", "phone", "fold", "lowlight", "crop"]
PACKS = {
    "tpa_std": "Strike, NON-PAYABLE and NME disallow a line. 'valid' reinstates it. Underlining changes nothing.",
    "tpa_alt": "A margin X disallows a line. Strikes are clerical and change nothing. A circled amount is queried.",
    "tpa_roomcap": "Standard rules, plus a room-rent cap set by the room category ticked on the claim form.",
}
MODELS = ["claude-haiku-5.5", "gpt-4.1", "gpt-4.1-mini"]
TEMPLATE_NAMES = {
    "total_admissible": "Total admissible amount",
    "disallowed_lines": "Disallowed bill lines",
    "queried_lines": "Queried bill lines",
    "cashless_eligible": "Cashless eligible?",
    "cashless_failures": "Failed cashless rules",
    "room_category": "Room category ticked",
    "hospital_type": "Network or non-network",
    "date_of_admission": "Date of admission",
    "claimed_amount": "Claimed amount",
    "room_deduction": "Room-cap deduction",
    "claimed_matches_bill": "Claimed amount equals bill?",
    "summary_mismatch_head": "Summary vs break-up mismatch",
    "pharmacy_total": "Pharmacy memo total",
    "pharmacy_admissible": "Pharmacy amount payable",
}
REASONING = {"R1": "read", "R2": "bind", "R3": "aggregate", "R4": "multi-hop", "R5": "consistency", "R6": "abstain"}

_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_build_slots = threading.BoundedSemaphore(int(os.environ.get("SUBTEXT_BUILD_SLOTS", "2")))

# ---------------------------------------------------------------- showcase data (loaded once)

TASKS = [json.loads(line) for line in (SHOW / "tasks.jsonl").open(encoding="utf-8")]
VERDICTS: dict[tuple[str, str], dict] = {}
for _line in (SHOW / "findings" / "verdicts.jsonl").open(encoding="utf-8"):
    _v = json.loads(_line)
    VERDICTS[(_v["model"], _v["id"])] = _v
SCORES = json.loads((SHOW / "findings" / "scores.json").read_text(encoding="utf-8"))
SHARED = json.loads((SHOW / "findings" / "shared_subsets.json").read_text(encoding="utf-8"))

DOCS: dict[str, list[dict]] = defaultdict(list)  # "F01-v1|phone" -> tasks
for _t in TASKS:
    DOCS[f"{_t['file_id']}|{_t['capture']['profile']}"].append(_t)
DOC_KEYS = sorted(DOCS)
HAIKU_DOCS = sorted(k for k, ts in DOCS.items() if any(("claude-haiku-5.5", t["id"]) in VERDICTS for t in ts))


def _tname(t: str) -> str:
    return TEMPLATE_NAMES.get(t, t)


def _url(p: Path) -> str:
    return "/files/" + p.relative_to(CACHE).as_posix()


# ---------------------------------------------------------------- live generator


class GenRequest(BaseModel):
    seed: int = Field(7, ge=0, le=10_000_000)
    pack: str = "tpa_std"
    capture: str = "phone"
    strength: float = Field(1.0, ge=0.2, le=1.5)
    variant: int = Field(1, ge=1, le=4)


def generate(req: GenRequest) -> dict:
    if req.pack not in PACKS or req.capture not in CAPTURES:
        raise HTTPException(400, "unknown rule pack or capture")
    strength = 0.0 if req.capture == "clean" else round(req.strength, 1)
    d = dict(SHOW_CFG.raw)
    d.update(
        run_name="demo",
        seed=req.seed,
        families=1,
        variants=4,
        packs=[{"id": req.pack, "weight": 1}],
        captures=[{"profile": req.capture, "strength": strength}],
    )
    cfg = RunConfig.from_dict(d)
    key = f"gen_{req.seed}_{req.pack}_{req.capture}_{int(strength * 100)}_v{req.variant}"
    out = CACHE / key
    meta = out / "result.json"
    cached = meta.exists()
    with _locks[key]:
        if not meta.exists():
            with _build_slots:
                for sub in ("images", "private/specs", "private/marks"):
                    (out / sub).mkdir(parents=True, exist_ok=True)
                res = build_file(cfg, 0, req.variant - 1, out)
                meta.write_text(json.dumps({"tasks": res["tasks"], "log": res["log"]}), encoding="utf-8")
    res = json.loads(meta.read_text(encoding="utf-8"))
    if not res["tasks"]:
        msg = "This seed made a file that failed gate G1 or G2, so it was dropped. Try another seed."
        return {"ok": False, "error": msg}
    tasks = res["tasks"]
    return {
        "ok": True,
        "cached": cached,
        "file_id": tasks[0]["file_id"],
        "pack": req.pack,
        "capture": req.capture,
        "pages": [_url(out / p) for p in tasks[0]["pages"]],
        "prompt": tasks[0]["question"],
        "relabelled": sum(t["relabelled"] for t in tasks),
        "rows": [
            {
                "question": _tname(t["template"]),
                "reasoning": REASONING.get(t["reasoning"], t["reasoning"]),
                "answer": t["answer"],
                "original": t["original_answer"],
                "relabelled": t["relabelled"],
                "trace": t["trace"],
                "lost": (t.get("gates", {}).get("G4", {}).get("detail") or []) if t["relabelled"] else [],
            }
            for t in tasks
        ],
    }


# ---------------------------------------------------------------- showcase explorer


def _render_showcase_doc(file_id: str, profile: str) -> list[Path]:
    """Redraw one showcase document from its seed exactly as build_file did (pages are byte-identical)."""
    tag = "clean000" if profile == "clean" else f"{profile}100"
    out = CACHE / "showcase"
    out.mkdir(exist_ok=True)
    done = out / f"{file_id}_{tag}.done"
    if done.exists():
        return [Path(p) for p in json.loads(done.read_text())]
    with _locks[f"{file_id}_{tag}"]:
        if done.exists():
            return [Path(p) for p in json.loads(done.read_text())]
        with _build_slots:
            fam, vid = file_id.split("-")
            fi, vi = int(fam[1:]) - 1, int(vid[1:]) - 1
            cfg = SHOW_CFG
            pack_id = _pack_for(cfg, fi)
            fk = dict(cfg.family_knobs)
            if "stay_days" in fk:
                fk["stay_days"] = tuple(fk["stay_days"])
            mix = {MarkKind(k): v for k, v in cfg.mark_mix[pack_id].items()}
            cf = sample_claim_family(
                fam,
                derive(cfg.seed, "family", fi),
                cfg.variants,
                fknobs=FamilyKnobs(**fk),
                vknobs=VariantKnobs(mark_mix=mix, **cfg.variant_knobs),
                pack=pack_id,
            )[vi]
            strength = 0.0 if profile == "clean" else 1.0
            paths = []
            for pi, p in enumerate(render_claim(cf)):
                img = capture(p.compose(), profile, derive(cfg.seed, file_id, tag, pi), strength).image
                path = out / f"{file_id}_{tag}_p{pi + 1}.jpg"
                img.save(path, quality=cfg.image_quality)
                paths.append(path)
            done.write_text(json.dumps([str(p) for p in paths]))
            return paths


def explore(doc: str) -> dict:
    if doc not in DOCS:
        raise HTTPException(404, "unknown document")
    tasks = sorted(DOCS[doc], key=lambda t: t["id"])
    file_id, profile = doc.split("|")
    pages = _render_showcase_doc(file_id, profile)
    rows, score = [], {m: [0, 0] for m in MODELS}
    for t in tasks:
        answers = {}
        for m in MODELS:
            v = VERDICTS.get((m, t["id"]))
            if v is None:
                continue
            score[m][0] += bool(v["correct"])
            score[m][1] += 1
            why = [] if v["correct"] else [b for b in (v.get("line_errors") or []) + (v.get("attribution") or []) if b]
            answers[m] = {"pred": v["pred"], "correct": bool(v["correct"]), "why": why}
        rows.append(
            {
                "question": _tname(t["template"]),
                "answer": t["answer"],
                "relabelled": t["relabelled"],
                "answers": answers,
            }
        )
    return {
        "file_id": file_id,
        "capture": profile,
        "pack": tasks[0]["pack"],
        "pages": [_url(p) for p in pages],
        "score": {m: s for m, s in score.items() if s[1]},
        "rows": rows,
    }


# ---------------------------------------------------------------- results


def results() -> dict:
    sub = SHARED[0]
    caps = ["clean0", "phone1", "fold1", "lowlight1", "crop1"]
    names = {"~printed-only": "Printed text only, no ink", "~majority": "Majority guess"}
    acc = [
        {
            "model": names.get(m, m),
            "baseline": m.startswith("~"),
            "acc": v["acc"],
            "by_capture": {c.rstrip("01"): v.get("by_capture", {}).get(c) for c in caps},
        }
        for m, v in sorted(sub["scores"].items(), key=lambda kv: -(kv[1]["acc"] or 0))
    ]
    kinds = sorted({k for m in MODELS for k in SCORES[m].get("mark_recall", {})})
    marks = {m: {k: SCORES[m]["mark_recall"].get(k, {}).get("all", {}).get("recall") for k in kinds} for m in MODELS}
    return {"items": sub["items"], "accuracy": acc, "mark_kinds": kinds, "marks": marks}


# ---------------------------------------------------------------- app

api = FastAPI(title="SUBTEXT", docs_url=None, redoc_url=None, openapi_url=None)
_RESULTS = results()


@api.get("/api/meta")
def meta() -> dict:
    return {
        "packs": PACKS,
        "captures": CAPTURES,
        "docs": DOC_KEYS,
        "haiku_docs": HAIKU_DOCS,
        "models": MODELS,
        "results": _RESULTS,
    }


@api.post("/api/generate")
def api_generate(req: GenRequest) -> dict:
    return generate(req)


@api.get("/api/explore")
def api_explore(doc: str) -> dict:
    return explore(doc)


@api.get("/api/random-doc")
def api_random_doc() -> dict:
    return {"doc": random.choice(HAIKU_DOCS)}


@api.get("/app")
def app_page() -> FileResponse:
    return FileResponse(SITE / "app.html")


@api.get("/explainer")
def explainer_page() -> FileResponse:
    # Unlisted walkthrough of one showcase run: linked from nowhere on the site, and marked noindex.
    return FileResponse(SITE / "explainer.html", headers={"X-Robots-Tag": "noindex, nofollow"})


api.mount("/files", StaticFiles(directory=CACHE), name="files")
api.mount("/", StaticFiles(directory=SITE, html=True), name="site")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(api, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "7860")))
