import copy

import pytest
from pydantic import ValidationError
from test_render import HAVE_FONTS

from subtext.capture.profiles import capture
from subtext.package.schema import BlindQuestion
from subtext.questions.templates import TEMPLATES, make_questions
from subtext.rules.solver import load_pack
from subtext.spec.sampler import sample_claim_family
from subtext.validate import gates as G

pytestmark = pytest.mark.skipif(not HAVE_FONTS, reason="render fonts not available")
STD = load_pack("tpa_std")
TIDS = tuple(t for t in TEMPLATES if t != "queried_lines")


@pytest.fixture(scope="module")
def fam():
    from subtext.render.pages import render_claim

    cfs = sample_claim_family("F1", 404, 3)
    return cfs, [render_claim(cf) for cf in cfs]


def _refs(page, prof="phone", seed=9):
    return {
        "cap": capture(page.compose(), prof, seed),
        "no_variant": capture(page.compose(variant=False), prof, seed).image,
        "no_family": capture(page.compose(family=False), prof, seed).image,
    }


def test_g1_passes(fam):
    cfs, _ = fam
    assert G.g1_solver_determinism(cfs[0], STD, TIDS).ok


def test_g2_passes_on_real_render(fam):
    cfs, rendered = fam
    for cf, pages in zip(cfs, rendered, strict=True):
        r = G.g2_render_integrity(cf, pages, make_questions(cf, STD, TIDS))
        assert r.ok, r.detail


def test_g2_catches_mark_bound_to_wrong_row(fam):
    cfs, rendered = fam
    pages = copy.deepcopy(rendered[0])
    bill = next(p for p in pages if any(m["target"].startswith("bill:") for m in p.marks))
    m = next(m for m in bill.marks if m["target"].startswith("bill:"))
    x0, y0, x1, y1 = m["bbox"]
    m["bbox"] = (x0, y0 + 96, x1, y1 + 96)  # two rows down
    r = G.g2_render_integrity(cfs[0], pages, make_questions(cfs[0], STD, TIDS))
    assert not r.ok and any("not bound" in d for d in r.detail)


def test_g2_catches_missing_decisive_mark(fam):
    cfs, rendered = fam
    pages = copy.deepcopy(rendered[0])
    for p in pages:
        p.marks = [m for m in p.marks if not m["target"].startswith("bill:")]
    r = G.g2_render_integrity(cfs[0], pages, make_questions(cfs[0], STD, TIDS))
    assert not r.ok and any("no drawn mark" in d for d in r.detail)


def test_g3_passes_and_catches_printed_difference(fam):
    _, rendered = fam
    assert G.g3_printed_identity(rendered).ok
    tampered = copy.deepcopy(rendered)
    tampered[1][4].printed.putpixel((500, 500), (0, 0, 0))
    assert not G.g3_printed_identity(tampered).ok


def test_g4_passes_after_phone_capture(fam):
    cfs, rendered = fam
    pages = rendered[0]
    refs = {i: _refs(p) for i, p in enumerate(pages)}
    for q in make_questions(cfs[0], STD, TIDS):
        r, fracs = G.g4_evidence_survival(q, pages, refs)
        assert r.ok, (q["template"], r.detail)
        if q["template"] in ("total_admissible", "disallowed_lines"):
            assert fracs and min(fracs.values()) > G.SURVIVAL_MIN_FRAC


def test_g4_fails_when_marks_are_wiped(fam):
    """Simulate evidence destroyed by capture: the captured image no longer shows the variant marks."""
    cfs, rendered = fam
    pages = rendered[0]
    refs = {}
    for i, p in enumerate(pages):
        r = _refs(p)
        r["cap"] = capture(p.compose(variant=False), "phone", 9)  # marks gone, same geometry
        refs[i] = r
    q = next(q for q in make_questions(cfs[0], STD, TIDS) if q["template"] == "total_admissible")
    res, fracs = G.g4_evidence_survival(q, pages, refs)
    assert not res.ok and max(fracs.values()) < G.SURVIVAL_MIN_FRAC


def test_evidence_mapping(fam):
    cfs, rendered = fam
    pages, cf = rendered[0], cfs[0]
    sl, kinds = next(iter(cf.variant.bill_marks.items()))
    assert G.evidence_for(f"bill:{sl}:{kinds[0].value}", pages)
    assert G.evidence_for("form:hosp_type", pages)
    assert G.evidence_for("printed:doa", pages) is None
    assert G.evidence_for("hand:doa", pages)[0][2] == "family"
    assert G.evidence_for("sig:insured", pages) == (
        [] if not cf.variant.insured_signed else G.evidence_for("sig:insured", pages)
    )


def test_schema_rejects_answer_in_blind_row():
    with pytest.raises(ValidationError):
        BlindQuestion(id="t1", pages=[], question="q", answer_type="number", options=[], answer="5")


def test_g4_region_out_of_frame_fails():
    import numpy as np
    from PIL import Image

    from subtext.capture.profiles import Captured
    from subtext.render import ink as I
    from subtext.render.pages import Page
    from subtext.validate.gates import g4_evidence_survival

    page = Page(
        "breakup_1", Image.new("RGB", (1654, 2339), "white"), I.InkLayer((1654, 2339)), I.InkLayer((1654, 2339))
    )
    page.targets["bill:1"] = (120, 2200, 1534, 2248)
    img = Image.new("RGB", (1654, 2000), "white")  # bottom of the page cropped away
    cap = {0: {"cap": Captured(img, np.eye(3)), "no_variant": img, "no_family": img}}
    q = {"template": "disallowed_lines", "trace": []}
    ok, _ = g4_evidence_survival(q, [page], cap)
    assert not ok.ok and "out of frame" in ok.detail[0]
    q2 = {"template": "room_category", "trace": []}
    assert g4_evidence_survival(q2, [page], cap)[0].ok
