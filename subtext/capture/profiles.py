"""Capture profiles: how a clean page arrives at a claims desk.

  clean   digital render, untouched
  scan    flatbed/office scan: small rotation, lamp shading, light blur, noise, JPEG
  fax     200-dpi fax: rotation, resolution loss, binarisation, noise, heavy JPEG
  phone   hand-held phone photo: page on a desk, keystone tilt, lamp hotspot, hand shadow, defocus, noise, JPEG

Every profile shares one geometry path (pad onto a canvas -> perspective transform -> resize), so any page
coordinate can be mapped exactly into the captured image (`Captured.warp_box`) for validity gates.
`strength` in [0, 1] scales severity; seeds make every capture reproducible.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

PROFILES = ("clean", "scan", "fax", "phone")


def _solve_h(src, dst) -> np.ndarray:
    """3x3 homography H with H @ src ~ dst."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1.0).reshape(3, 3)


@dataclass
class Captured:
    image: Image.Image
    H: np.ndarray  # page coords -> output coords

    def warp_points(self, pts) -> np.ndarray:
        p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ self.H.T
        return p[:, :2] / p[:, 2:3]

    def warp_box(self, bbox) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = bbox
        q = self.warp_points([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        return (int(q[:, 0].min()), int(q[:, 1].min()), int(np.ceil(q[:, 0].max())), int(np.ceil(q[:, 1].max())))


class _Geometry:
    def __init__(
        self, size, rng: np.random.Generator, pad_frac: float, tilt: float, rot_deg: float, out_long: int | None
    ):
        W, H = size
        self.pad = int(pad_frac * W)
        self.CW, self.CH = W + 2 * self.pad, H + 2 * self.pad
        p = self.pad
        src = [(p, p), (p + W, p), (p + W, p + H), (p, p + H)]
        cx, cy = self.CW / 2, self.CH / 2
        th = np.deg2rad(rot_deg)
        rot = [
            (cx + (x - cx) * np.cos(th) - (y - cy) * np.sin(th), cy + (x - cx) * np.sin(th) + (y - cy) * np.cos(th))
            for x, y in src
        ]
        dst = [(x + rng.uniform(-tilt, tilt) * W, y + rng.uniform(-tilt, tilt) * W) for x, y in rot]
        self.H_canvas = _solve_h(src, dst)  # canvas -> output canvas
        inv = np.linalg.inv(self.H_canvas)
        self.pil_coeffs = (inv / inv[2, 2]).flatten()[:8].tolist()  # PIL wants output -> input
        self.scale = (out_long / max(self.CW, self.CH)) if out_long else 1.0

    def apply(self, img: Image.Image, fill) -> Image.Image:
        s = self.scale
        if s == 1.0:
            canvas = Image.new(img.mode, (self.CW, self.CH), fill)
            canvas.paste(img, (self.pad, self.pad))
            return canvas.transform(
                (self.CW, self.CH), Image.PERSPECTIVE, self.pil_coeffs, Image.BICUBIC, fillcolor=fill
            )
        # downscale first (anti-aliased), then warp at output size: same geometry as warp-then-resize, ~3x faster
        W, H = img.size
        small = img.resize((round(W * s), round(H * s)), Image.LANCZOS)
        size = (round(self.CW * s), round(self.CH * s))
        canvas = Image.new(img.mode, size, fill)
        canvas.paste(small, (round(self.pad * s), round(self.pad * s)))
        S = np.diag([s, s, 1.0])
        inv = np.linalg.inv(S @ self.H_canvas @ np.linalg.inv(S))
        coeffs = (inv / inv[2, 2]).flatten()[:8].tolist()
        return canvas.transform(size, Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=fill)

    @property
    def H_page(self) -> np.ndarray:
        T = np.array([[1, 0, self.pad], [0, 1, self.pad], [0, 0, 1]], float)
        S = np.diag([self.scale, self.scale, 1.0])
        return S @ self.H_canvas @ T


def _jpeg(a: np.ndarray, q: int) -> Image.Image:
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(q))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def capture(page: Image.Image, profile: str, seed: int, strength: float = 1.0) -> Captured:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}")
    rng = np.random.default_rng(seed)
    s = float(np.clip(strength, 0.0, 1.0))
    if profile == "clean":
        return Captured(page.convert("RGB"), np.eye(3))

    if profile == "scan":
        g = _Geometry(page.size, rng, 0.0, 0.0, rng.uniform(-0.9, 0.9) * s, None)
        img = g.apply(page.convert("RGB"), (255, 255, 255)).filter(ImageFilter.GaussianBlur(0.5 + 0.5 * s))
        a = np.asarray(img, np.float32)
        shade = np.linspace(1.0, 1.0 - rng.uniform(0.06, 0.16) * s, a.shape[1])[None, :, None]
        a = a * shade * rng.uniform(0.95, 1.0) + rng.standard_normal(a.shape, dtype=np.float32) * (3 + 5 * s)
        return Captured(_jpeg(a, 72 - 17 * s), g.H_page)

    if profile == "fax":
        g = _Geometry(page.size, rng, 0.0, 0.0, rng.uniform(-1.0, 1.0) * s, None)
        img = g.apply(page.convert("L"), 255)
        w, h = img.size
        f = 1 - 0.5 * s
        img = img.resize((int(w * f), int(h * f)), Image.BILINEAR).resize((w, h), Image.NEAREST)
        a = np.asarray(img, np.float32) + rng.standard_normal((h, w), dtype=np.float32) * (12 * s)
        a = np.where(a > 150, 255, 0).astype(np.float32)
        return Captured(_jpeg(np.repeat(a[..., None], 3, axis=2), 55 - 15 * s), g.H_page)

    # phone
    g = _Geometry(page.size, rng, 0.09, 0.045 * s, rng.uniform(-2.0, 2.0) * s, 1500)
    img = g.apply(page.convert("RGB"), (255, 0, 255))
    a = np.asarray(img, np.float32).copy()
    desk_mask = (a[..., 0] > 240) & (a[..., 1] < 15) & (a[..., 2] > 240)
    desk = np.array(rng.uniform([95, 70, 45], [150, 115, 80]), np.float32)
    a[desk_mask] = desk + rng.standard_normal((int(desk_mask.sum()), 3), dtype=np.float32) * 10
    h, w = a.shape[:2]
    xs, ys = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)  # separable terms: no full grids
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.1, 0.5) * h
    hot = 1.08 - 0.30 * s * ((((xs - cx) / w) ** 2)[None, :] + (((ys - cy) / h) ** 2)[:, None])
    ang = rng.uniform(0, np.pi)
    m = max(w, h)
    proj = (xs * np.float32(np.cos(ang)) / m)[None, :] + (ys * np.float32(np.sin(ang)) / m)[:, None]
    shadow = 1 - 0.28 * s / (1 + np.exp(-(proj - np.float32(rng.uniform(0.55, 0.8))) * 25))
    a *= (hot * shadow)[..., None]
    a *= np.array([1.0, 0.97, 0.90], np.float32)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(rng.uniform(0.6, 1.3) * s)
    )
    a = np.asarray(img, np.float32) + rng.standard_normal((h, w, 3), dtype=np.float32) * (4 + 4 * s)
    return Captured(_jpeg(a, 78 - 12 * s), g.H_page)
