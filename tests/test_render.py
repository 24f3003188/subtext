import hashlib
from pathlib import Path

import numpy as np
import pytest

from subtext.render import ink

try:
    ink.find_font("sans"), ink.find_font("hand_block"), ink.find_font("hand_cursive")
    HAVE_FONTS = True
except FileNotFoundError:
    HAVE_FONTS = False
pytestmark = pytest.mark.skipif(
    not HAVE_FONTS, reason="render fonts not available (add OFL fonts to subtext/data/fonts)"
)

from subtext.capture.profiles import capture  # noqa: E402
from subtext.render.pages import PW, ROW_H, render_claim  # noqa: E402
from subtext.spec.sampler import sample_claim_family  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"


def _h(img) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()


@pytest.fixture(scope="module")
def family():
    cfs = sample_claim_family("F1", 2026, 3)
    return cfs, [render_claim(cf) for cf in cfs]


def test_page_count_and_names(family):
    cfs, rendered = family
    for cf, pages in zip(cfs, rendered, strict=True):
        nparts = -(-len(cf.family.lines) // 28)
        assert [p.name for p in pages][:4] == ["part_a_1", "part_a_2", "part_b", "summary_bill"]
        assert len(pages) == 4 + nparts + (1 if cf.family.pharmacy else 0)
        assert (pages[-1].name == "pharmacy_memo") == bool(cf.family.pharmacy)


def test_printed_and_family_layers_identical_across_variants(family):
    """Pixel-level gate G3: only the variant ink layer may differ between twins."""
    _, rendered = family
    for i in range(len(rendered[0])):
        assert len({_h(pages[i].printed) for pages in rendered}) == 1, rendered[0][i].name
        assert len({_h(pages[i].compose(variant=False)) for pages in rendered}) == 1, rendered[0][i].name


def test_variants_actually_differ(family):
    _, rendered = family
    bill = [pages[4].compose() for pages in rendered]
    assert len({_h(b) for b in bill}) == len(bill)


def test_every_bill_mark_binds_to_its_row_and_stays_on_page(family):
    cfs, rendered = family
    for cf, pages in zip(cfs, rendered, strict=True):
        seen = set()
        for p in pages:
            for m in p.marks:
                x0, y0, x1, y1 = m["bbox"]
                assert 0 <= x0 < x1 <= PW, m
                if m["target"].startswith("bill:"):
                    seen.add(int(m["target"].split(":")[1]))
                    rx0, ry0, rx1, ry1 = p.targets[m["target"]]
                    cy = (y0 + y1) / 2
                    assert ry0 <= cy <= ry1, m  # centred in its own row
                    assert (y1 - y0) <= 1.5 * ROW_H, m  # never spans neighbouring rows
        assert seen == set(cf.variant.bill_marks), "every bill mark was drawn"


def test_every_form_target_used_by_marks_exists(family):
    _, rendered = family
    for pages in rendered:
        for p in pages:
            for m in p.marks:
                assert m["target"] in p.targets or m["target"].startswith("sig:"), m


def test_render_is_deterministic(family):
    cfs, rendered = family
    again = render_claim(cfs[0])
    for a, b in zip(rendered[0], again, strict=True):
        assert _h(a.compose()) == _h(b.compose()), a.name


def test_capture_geometry_and_mark_survival(family):
    cfs, rendered = family
    page = rendered[0][4]
    marked, clean = page.compose(), page.compose(variant=False)
    for prof in ("clean", "scan", "phone"):
        cm, c0 = capture(marked, prof, seed=3), capture(clean, prof, seed=3)
        W, H = cm.image.size
        if prof == "phone":  # whole page visible on the desk
            q = cm.warp_points([(0, 0), (PW, 0), (PW, 2339), (0, 2339)])
            assert (q >= -2).all() and (q[:, 0] <= W + 2).all() and (q[:, 1] <= H + 2).all()
        diff = np.abs(np.asarray(cm.image, np.int16) - np.asarray(c0.image, np.int16)).max(axis=2) > 35
        for m in page.marks:
            x0, y0, x1, y1 = cm.warp_box(m["bbox"])
            assert x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H, (prof, m)  # mark stays in frame
            assert diff[y0:y1, x0:x1].mean() > 0.01, (prof, m)  # ink survives capture


def test_golden_thumbnails(family):
    """Catch unintended visual changes: compare 1/16-scale grayscale thumbnails against stored goldens."""
    _, rendered = family
    GOLDEN.mkdir(exist_ok=True)
    created = []
    for p in rendered[0]:
        thumb = np.asarray(p.compose().convert("L").resize((PW // 16, 2339 // 16)), np.float32)
        f = GOLDEN / f"F1_v1_{p.name}.npy"
        if not f.exists():
            np.save(f, thumb)
            created.append(f.name)
            continue
        assert np.abs(np.load(f) - thumb).mean() < 2.0, f"{p.name} changed visually; delete {f.name} to accept"
    if created:
        pytest.skip(f"created goldens: {created}")
