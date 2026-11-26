"""Validity gates (BUILD_PLAN §3.6). Each gate returns a GateResult; the package records every result.

G1 solver determinism     re-solve from the serialised spec -> identical answers
G2 render integrity       every answer-relevant mark drawn, on the page, bound to exactly one target
G3 printed-layer identity printed + pre-filled layers pixel-identical across a family's variants
G4 evidence survival      every answer-relevant mark still visible after capture (else relabel/drop)
G7 schema                 task rows validate against the Task model (in subtext.package.schema)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from subtext.questions.templates import make_questions
from subtext.render.pages import PW, Page
from subtext.rules.solver import RulePack
from subtext.spec.models import ClaimFile

SURVIVAL_DIFF = 35  # per-pixel channel difference that counts as visible ink
SURVIVAL_MIN_FRAC = 0.015  # fraction of a mark's bbox that must still differ after capture


@dataclass
class GateResult:
    ok: bool
    detail: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "detail": self.detail[:20]}


# ----------------------------------------------------------------------------- G1
def g1_solver_determinism(cf: ClaimFile, pack: RulePack, template_ids) -> GateResult:
    reloaded = ClaimFile.model_validate_json(cf.model_dump_json())
    a = [(q["template"], q["answer"]) for q in make_questions(cf, pack, template_ids)]
    b = [(q["template"], q["answer"]) for q in make_questions(reloaded, pack, template_ids)]
    bad = [f"{x[0]}: {x[1]} != {y[1]}" for x, y in zip(a, b, strict=True) if x != y]
    return GateResult(not bad, bad)


# ----------------------------------------------------------------------------- trace -> drawn marks
def evidence_for(trace_item: str, pages: list[Page]) -> list[tuple[int, tuple, str]] | None:
    """Map a solver trace item to drawn evidence: [(page_index, bbox, layer)].
    Returns [] when the evidence is an *absence* (e.g. no signature) and None when the item needs no pixel check."""
    kind, _, rest = trace_item.partition(":")
    if kind == "printed":
        return None
    if kind == "hand":
        for i, p in enumerate(pages):
            for key in (f"hand:{rest}", f"hand:{rest}_a"):
                if key in p.targets:
                    return [(i, p.targets[key], "family")]
        return None
    out = []
    for i, p in enumerate(pages):
        for m in p.marks:
            if m["layer"] != "variant":
                continue
            t = m["target"]
            if kind in ("bill", "pharm"):
                sl, _, mk = rest.partition(":")
                if t == f"{kind}:{sl}" and m["kind"] == mk:
                    out.append((i, m["bbox"], "variant"))
            elif kind == "form" and t.startswith(f"form:{rest}:") and m["kind"] == "tick":
                out.append((i, m["bbox"], "variant"))
            elif kind == "sig" and t == trace_item:
                out.append((i, m["bbox"], "variant"))
    return out


# ----------------------------------------------------------------------------- G2
def _overlap(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def g2_render_integrity(cf: ClaimFile, pages: list[Page], questions: list[dict]) -> GateResult:
    bad = []
    all_targets = {k: v for p in pages for k, v in p.targets.items()}
    for p in pages:
        for m in p.marks:
            x0, y0, x1, y1 = m["bbox"]
            if not (0 <= x0 < x1 <= PW):
                bad.append(f"{p.name}:{m['target']} off-page {m['bbox']}")
            t = m["target"]
            if t.startswith(("bill:", "pharm:")):
                rx0, ry0, rx1, ry1 = p.targets[t]
                cy = (y0 + y1) / 2
                if not (ry0 <= cy <= ry1) or (y1 - y0) > 1.5 * (ry1 - ry0):
                    bad.append(f"{t}:{m['kind']} not bound to its row {m['bbox']} vs {p.targets[t]}")
                if m["kind"] == "stamp_nonpayable":  # a stamp may not cover a neighbouring row's band by >30%
                    for k, r in p.targets.items():
                        band = (x1 - x0) * (r[3] - r[1])
                        if k.startswith(t.split(":")[0] + ":") and k != t and _overlap(m["bbox"], r) > 0.3 * band:
                            bad.append(f"{t} stamp spills into {k}")
            elif t.startswith("form:") and m["kind"] == "tick":
                key = t.rsplit(":", 1)[0]
                own = all_targets[t]
                own_area = (own[2] - own[0]) * (own[3] - own[1])
                if _overlap(m["bbox"], own) < 0.5 * own_area:
                    bad.append(f"{t} tick does not cover its box")
                for k, r in all_targets.items():
                    if k.startswith(key + ":") and k != t and _overlap(m["bbox"], r) > 0.1 * own_area:
                        bad.append(f"{t} tick touches neighbouring option {k}")
    # every answer-relevant mark must exist on some page
    v = cf.variant
    for q in questions:
        for item in q["trace"]:
            ev = evidence_for(item, pages)
            if ev is None:
                continue
            if item.startswith(("bill:", "pharm:")) and not ev:
                bad.append(f"{q['template']}: trace {item} has no drawn mark")
            if item.startswith("form:") and v.answer(item.split(":", 1)[1]) and not ev:
                bad.append(f"{q['template']}: ticked answer for {item} not drawn")
            if item == "sig:insured" and v.insured_signed and not ev:
                bad.append("insured signature missing")
    return GateResult(not bad, sorted(set(bad)))


# ----------------------------------------------------------------------------- G3
def _h(img) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()[:16]


def g3_printed_identity(rendered_family: list[list[Page]]) -> GateResult:
    bad = []
    for i in range(len(rendered_family[0])):
        printed = {_h(pages[i].printed) for pages in rendered_family}
        prefilled = {_h(pages[i].compose(variant=False)) for pages in rendered_family}
        if len(printed) != 1 or len(prefilled) != 1:
            bad.append(f"page {rendered_family[0][i].name} differs across variants")
    return GateResult(not bad, bad)


# ----------------------------------------------------------------------------- G4
def survival(with_img, without_img, bbox) -> float:
    """Fraction of the bbox where the two captures differ visibly. Accepts PIL images or uint8 arrays;
    only the bbox crop is converted (converting whole pages per mark dominated G4 time)."""
    x0, y0, x1, y1 = (max(0, int(v)) for v in bbox)

    def crop(img):
        if isinstance(img, np.ndarray):
            return img[y0:y1, x0:x1].astype(np.int16)
        return np.asarray(img.crop((x0, y0, x1, y1)), np.int16)

    a, b = crop(with_img), crop(without_img)
    if a.size == 0:
        return 0.0
    return float((np.abs(a - b).max(axis=2) > SURVIVAL_DIFF).mean())


REGION_TEMPLATES = {
    "total_admissible": "bill:",
    "disallowed_lines": "bill:",
    "queried_lines": "bill:",
    "room_deduction": "bill:",
    "pharmacy_admissible": "pharm:",
}


def g4_evidence_survival(question: dict, pages: list[Page], captured: dict) -> tuple[GateResult, dict]:
    """captured: page_index -> {'cap': Captured(marked), 'no_variant': Image, 'no_family': Image}
    (all captured with the same seed). Returns the gate result and per-item survival fractions."""
    fracs, bad = {}, []
    for item in question["trace"]:
        ev = evidence_for(item, pages)
        if not ev:
            continue
        for pi, bbox, layer in ev:
            c = captured[pi]
            ref = c["no_variant"] if layer == "variant" else c["no_family"]
            f = survival(c["cap"].image, ref, c["cap"].warp_box(bbox))
            fracs[f"{item}@p{pi + 1}"] = round(f, 4)
            if f < SURVIVAL_MIN_FRAC:
                bad.append(f"{item} faded to {f:.3f}")
    # absence evidence: a bill/pharmacy answer also depends on rows that carry NO mark, so every row of that
    # table (margins included) must be in frame, or the reader cannot rule out a mark in the lost strip
    prefix = REGION_TEMPLATES.get(question.get("template", ""))
    if prefix:
        for pi, page in enumerate(pages):
            if pi not in captured:
                continue
            cap = captured[pi]["cap"]
            W, H = cap.image.size
            for k, (_, y0, _, y1) in page.targets.items():
                if not k.startswith(prefix):
                    continue
                bx0, by0, bx1, by1 = cap.warp_box((0, y0, PW, y1))
                if bx0 < 0 or by0 < 0 or bx1 > W or by1 > H:
                    bad.append(f"{k} row out of frame")
                    break
    return GateResult(not bad, bad), fracs
