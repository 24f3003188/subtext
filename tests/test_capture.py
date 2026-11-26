import numpy as np
from PIL import Image, ImageDraw

from subtext.capture.profiles import PROFILES, capture

PW, PH = 1654, 2339


def _page_with_dot(x, y):
    img = Image.new("RGB", (PW, PH), "white")
    ImageDraw.Draw(img).rectangle((x - 20, y - 20, x + 20, y + 20), fill=(0, 0, 0))
    return img


def test_new_profiles_registered():
    assert {"fold", "lowlight", "crop"} <= set(PROFILES)


def test_homography_tracks_ink_for_every_profile():
    page = _page_with_dot(800, 1200)
    for prof in ("scan", "fax", "phone", "fold", "lowlight", "crop"):
        cap = capture(page, prof, seed=4)
        x0, y0, x1, y1 = cap.warp_box((780, 1180, 820, 1220))
        a = np.asarray(cap.image.convert("L"), np.float32)
        assert a[y0:y1, x0:x1].mean() < a.mean() - 30, prof  # the dark square lands where H says


def test_crop_loses_one_side():
    lost = 0
    for seed in range(8):
        cap = capture(Image.new("RGB", (PW, PH), "white"), "crop", seed=seed)
        W, H = cap.image.size
        q = cap.warp_points([(0, 0), (PW, 0), (PW, PH), (0, PH)])
        out = (q[:, 0] < 0) | (q[:, 0] > W) | (q[:, 1] < 0) | (q[:, 1] > H)
        lost += out.sum() == 2  # exactly one edge (two corners) of the page is out of frame
    assert lost == 8


def test_deterministic():
    page = _page_with_dot(400, 400)
    for prof in ("fold", "lowlight", "crop"):
        assert np.array_equal(np.asarray(capture(page, prof, 9).image), np.asarray(capture(page, prof, 9).image))
