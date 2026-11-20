"""Rubber stamps and round seals with realistic impressions.

A real rubber-stamp impression is never uniform: ink density varies in blotches, fine speckles drop out,
one side is pressed harder than the other, edges bleed slightly, and the stamp is rotated. Everything here
returns an alpha patch (float32 array) to be multiply-composited with an ink colour by InkLayer.
"""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .ink import _noise, font

UP = 2  # internal upscale for crisp geometry before texturing


def _impression(alpha: np.ndarray, rng: random.Random, strength: float = 1.0, min_pressure: float = 0.45) -> np.ndarray:
    """Turn a clean stamp mask into an inked impression."""
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    h, w = alpha.shape
    blotch = np.clip(0.50 + 0.65 * _noise((h, w), nrng, 14), 0, 1)  # uneven ink load
    speck = _noise((h, w), nrng, 2) > (0.86 - 0.06 * strength)  # dropouts
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = ((xx - w / 2) * math.cos(ang) + (yy - h / 2) * math.sin(ang)) / (max(w, h) / 2)
    pressure = np.clip(min_pressure + (1 - min_pressure) * (0.5 + 0.5 * proj * rng.uniform(0.7, 1.2)), 0, 1)
    a = alpha * blotch * pressure
    a[speck] *= rng.uniform(0.05, 0.35)
    a = (
        np.asarray(
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)),
            dtype=np.float32,
        )
        / 255.0
    )
    return np.clip(a * 1.15, 0, 0.95)


def _rotate(alpha: np.ndarray, deg: float) -> np.ndarray:
    im = Image.fromarray((alpha * 255).astype(np.uint8)).rotate(deg, resample=Image.BICUBIC, expand=True)
    return np.asarray(im, dtype=np.float32) / 255.0


def rect_stamp(
    text: str, rng: random.Random, size: int = 26, angle: float | None = None, double_border: bool = True
) -> np.ndarray:
    """Rectangular rubber stamp, e.g. NON-PAYABLE. Returns an alpha patch."""
    f = font("sans_bold", size * UP)
    spacing = int(size * 0.08 * UP)
    widths = [f.getbbox(c)[2] - f.getbbox(c)[0] if c != " " else size * UP // 3 for c in text]
    tw = sum(widths) + spacing * (len(text) - 1)
    th = f.getbbox("H")[3] - f.getbbox("H")[1]
    pad_x, pad_y = int(size * 0.6 * UP), int(size * 0.42 * UP)
    W, H = tw + 2 * pad_x, th + 2 * pad_y
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    lw = int(3.2 * UP)
    d.rounded_rectangle((lw, lw, W - lw, H - lw), radius=4 * UP, outline=255, width=lw)
    if double_border:
        g = int(5 * UP)
        d.rounded_rectangle((lw + g, lw + g, W - lw - g, H - lw - g), radius=3 * UP, outline=255, width=max(1, UP))
    x = pad_x
    top = f.getbbox("H")[1]
    for c, cw in zip(text, widths, strict=True):
        if c != " ":
            d.text((x - f.getbbox(c)[0], pad_y - top), c, font=f, fill=255)
        x += cw + spacing
    im = im.resize((W // UP, H // UP), Image.LANCZOS)
    a = _impression(np.asarray(im, dtype=np.float32) / 255.0, rng)
    return _rotate(a, rng.uniform(-3.5, 3.5) if angle is None else angle)


def round_seal(
    top_text: str,
    bottom_text: str,
    center_lines: list[str],
    rng: random.Random,
    diameter: int = 300,
    angle: float | None = None,
) -> np.ndarray:
    """Round hospital seal: double outer ring, text along the top and bottom arcs, side stars, centre lines."""
    D = diameter * UP
    im = Image.new("L", (D, D), 0)
    d = ImageDraw.Draw(im)
    c = D / 2
    R = D / 2 - 4 * UP
    d.ellipse((c - R, c - R, c + R, c + R), outline=255, width=int(5 * UP))
    d.ellipse((c - R + 9 * UP, c - R + 9 * UP, c + R - 9 * UP, c + R - 9 * UP), outline=255, width=int(2 * UP))
    r_in = R * 0.60
    d.ellipse((c - r_in, c - r_in, c + r_in, c + r_in), outline=255, width=int(2 * UP))

    fs = int(diameter * 0.078) * UP
    f = font("sans_bold", fs)
    r_txt = (R - 9 * UP + r_in) / 2

    def arc_text(text: str, top: bool):
        widths = [f.getbbox(ch)[2] - f.getbbox(ch)[0] + fs * 0.12 if ch != " " else fs * 0.35 for ch in text]
        span = sum(widths) / r_txt
        max_span = math.radians(150)
        scale = min(1.0, max_span / span) if span else 1.0
        theta = (-math.pi / 2 - span * scale / 2) if top else (math.pi / 2 + span * scale / 2)
        for ch, w in zip(text, widths, strict=True):
            step = w / r_txt * scale
            mid = theta + (step / 2 if top else -step / 2)
            if ch != " ":
                g = Image.new("L", (fs * 2, fs * 2), 0)
                ImageDraw.Draw(g).text((fs, fs), ch, font=f, fill=255, anchor="mm")
                deg = -(math.degrees(mid) + 90) if top else -(math.degrees(mid) - 90)
                g = g.rotate(deg, resample=Image.BICUBIC)
                px, py = c + r_txt * math.cos(mid), c + r_txt * math.sin(mid)
                im.paste(255, (int(px - fs), int(py - fs)), g)
            theta += step if top else -step

    arc_text(top_text.upper(), True)
    arc_text(bottom_text.upper(), False)
    for side in (0, math.pi):  # stars separating the two texts
        sx, sy = c + r_txt * math.cos(side), c + r_txt * math.sin(side)
        rr = fs * 0.32
        star = [
            (
                sx + (rr if k % 2 == 0 else rr * 0.45) * math.cos(-math.pi / 2 + k * math.pi / 5),
                sy + (rr if k % 2 == 0 else rr * 0.45) * math.sin(-math.pi / 2 + k * math.pi / 5),
            )
            for k in range(10)
        ]
        d.polygon(star, fill=255)
    fc = font("sans_bold", int(diameter * 0.07) * UP)
    total = len(center_lines)
    for i, line in enumerate(center_lines):
        d.text((c, c + (i - (total - 1) / 2) * fc.size * 1.25), line.upper(), font=fc, fill=255, anchor="mm")

    im = im.resize((diameter, diameter), Image.LANCZOS)
    a = _impression(np.asarray(im, dtype=np.float32) / 255.0, rng, strength=1.3, min_pressure=0.25)
    return _rotate(a, rng.uniform(-30, 30) if angle is None else angle)
