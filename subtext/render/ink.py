"""Ink engine: realistic pen strokes on paper.

Strokes are drawn as smooth Catmull-Rom paths with a pressure profile (taper in/out, speed-dependent width),
supersampled for anti-aliasing, given a ballpoint texture, and composited onto the page with *multiply*
blending, as real ink does (overlaps darken, paper texture shows through).

An InkLayer keeps one float alpha plane per ink colour. Pages hold two layers: family ink (pre-filled the same
in every variant) and variant ink (the marks that decide answers), so gates can diff "with vs without marks".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SS = 3  # supersampling factor for strokes

BLUE_BALLPOINT = (24, 42, 140)
BLACK_BALLPOINT = (32, 32, 44)
BLUE_GEL = (30, 70, 170)
RED_INK = (196, 32, 40)
PURPLE_INK = (92, 52, 150)
ROYAL_BLUE_INK = (24, 70, 160)


# ----------------------------------------------------------------------------- fonts
_BUNDLED = Path(__file__).resolve().parents[1] / "data" / "fonts"
# Bundled SIL OFL fonts (subtext/data/fonts) come first, so every OS renders identical pages and a preset's seed
# reproduces the same images anywhere. "file@Style" selects a named instance of a variable font.
_FONT_CANDIDATES = {
    "sans": ["Arimo[wght].ttf@Regular"],
    "sans_bold": ["Arimo[wght].ttf@Bold"],
    "hand_block": ["Kalam-Regular.ttf"],
    "hand_print": ["ShadowsIntoLight.ttf"],
    "hand_cursive": ["Caveat[wght].ttf@Regular"],
}


# the bundled hand fonts draw smaller than their nominal size; scale so callers' sizes mean "visual size"
_SIZE_SCALE = {"hand_print": 1.4, "hand_cursive": 1.2}


def find_font(kind: str) -> Path:
    name = _FONT_CANDIDATES[kind][0].split("@")[0]
    p = _BUNDLED / name
    if not p.exists():
        raise FileNotFoundError(f"Missing bundled font {p}; reinstall the package (pip install -e .).")
    return p


_font_cache: dict[tuple, ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _font_cache:
        f = ImageFont.truetype(str(find_font(kind)), round(size * _SIZE_SCALE.get(kind, 1.0)))
        _, _, style = _FONT_CANDIDATES[kind][0].partition("@")
        if style:
            f.set_variation_by_name(style)
        _font_cache[key] = f
    return _font_cache[key]


# ----------------------------------------------------------------------------- geometry helpers
def catmull_rom(pts: list[tuple[float, float]], samples: int = 10) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return list(pts)
    p = [pts[0], *pts, pts[-1]]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for s in range(samples):
            t = s / samples
            t2, t3 = t * t, t * t * t
            out.append(
                tuple(
                    0.5
                    * (
                        (2 * p1[k])
                        + (-p0[k] + p2[k]) * t
                        + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3
                    )
                    for k in (0, 1)
                )
            )
    out.append(pts[-1])
    return out


def _noise(shape, rng: np.random.Generator, scale: int) -> np.ndarray:
    """Smooth value noise in [0,1] (bilinear-upsampled random grid)."""
    h, w = shape
    gh, gw = max(2, h // scale + 2), max(2, w // scale + 2)
    g = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8))
    return np.asarray(g.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0


# ----------------------------------------------------------------------------- ink layer
@dataclass
class Pen:
    colour: tuple[int, int, int] = BLUE_BALLPOINT
    width: float = 3.6  # px at 200 dpi (~0.45 mm ballpoint)
    opacity: float = 0.92


class InkLayer:
    def __init__(self, size: tuple[int, int]):
        self.w, self.h = size
        self.planes: dict[tuple[int, int, int], np.ndarray] = {}

    def _plane(self, colour) -> np.ndarray:
        if colour not in self.planes:
            self.planes[colour] = np.zeros((self.h, self.w), np.float32)
        return self.planes[colour]

    def add_alpha(self, colour, alpha: np.ndarray, x0: int, y0: int) -> tuple[int, int, int, int]:
        """Max-combine an alpha patch at (x0, y0). Returns the clipped bbox actually inked."""
        plane = self._plane(colour)
        h, w = alpha.shape
        ax0, ay0 = max(0, -x0), max(0, -y0)
        bx0, by0 = max(0, x0), max(0, y0)
        bx1, by1 = min(self.w, x0 + w), min(self.h, y0 + h)
        if bx1 <= bx0 or by1 <= by0:
            return (bx0, by0, bx0, by0)
        sub = alpha[ay0 : ay0 + (by1 - by0), ax0 : ax0 + (bx1 - bx0)]
        np.maximum(plane[by0:by1, bx0:bx1], sub, out=plane[by0:by1, bx0:bx1])
        ys, xs = np.nonzero(sub > 0.08)
        if len(xs) == 0:
            return (bx0, by0, bx0, by0)
        return (bx0 + int(xs.min()), by0 + int(ys.min()), bx0 + int(xs.max()) + 1, by0 + int(ys.max()) + 1)

    def add_rgba(self, img: Image.Image, x0: int, y0: int, colour) -> tuple[int, int, int, int]:
        a = np.asarray(img.split()[-1], dtype=np.float32) / 255.0
        return self.add_alpha(colour, a, x0, y0)

    def composite_onto(self, page: Image.Image) -> Image.Image:
        """Multiply-blend every ink plane onto an RGB page."""
        out = np.array(page.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
        for colour, a in self.planes.items():  # ink covers a few % of the page: blend only inked pixels
            idx = np.flatnonzero(a)
            if idx.size == 0:
                continue
            c = np.array(colour, np.float32) / 255.0
            px = out[idx].astype(np.float32)
            px *= 1.0 - a.ravel()[idx, None] * (1.0 - c)
            out[idx] = np.clip(px + 0.5, 0, 255).astype(np.uint8)
        return Image.fromarray(out.reshape(self.h, self.w, 3))


# ----------------------------------------------------------------------------- strokes
def stroke(
    layer: InkLayer,
    pts,
    pen: Pen,
    rng: random.Random,
    taper: float = 0.35,
    smooth: bool = True,
    speed_thinning: float = 0.35,
) -> tuple[int, int, int, int]:
    """Draw one pen stroke along pts. Width follows a pressure profile: tapered ends, thinner where fast."""
    path = catmull_rom(pts, 8) if smooth else list(pts)
    if len(path) < 2:
        return (0, 0, 0, 0)
    xs, ys = [p[0] for p in path], [p[1] for p in path]
    pad = int(pen.width * 3) + 4
    x0, y0 = int(min(xs)) - pad, int(min(ys)) - pad
    W, H = int(max(xs)) - x0 + pad, int(max(ys)) - y0 + pad
    canvas = Image.new("L", (W * SS, H * SS), 0)
    d = ImageDraw.Draw(canvas)
    n = len(path)
    seg = [math.dist(path[i], path[i + 1]) for i in range(n - 1)]
    mean_seg = (sum(seg) / len(seg)) or 1.0
    phase = rng.uniform(0, 6.28)
    for i in range(n - 1):
        t = i / (n - 1)
        ends = min(1.0, min(t, 1 - t) / max(taper, 1e-3)) if taper else 1.0
        press = 0.55 + 0.45 * ends
        speed = seg[i] / mean_seg
        w = pen.width * press * (1 - speed_thinning * min(1.0, max(0.0, speed - 1.0)))
        w *= 1 + 0.08 * math.sin(phase + 9 * t)  # hand tremor
        a = ((path[i][0] - x0) * SS, (path[i][1] - y0) * SS)
        b = ((path[i + 1][0] - x0) * SS, (path[i + 1][1] - y0) * SS)
        ws = max(1.0, w * SS)
        d.line([a, b], fill=255, width=int(round(ws)))
        r = ws / 2
        d.ellipse((b[0] - r, b[1] - r, b[0] + r, b[1] + r), fill=255)
    small = canvas.resize((W, H), Image.LANCZOS)
    alpha = np.asarray(small, dtype=np.float32) / 255.0
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    texture = 0.80 + 0.20 * _noise(alpha.shape, nrng, 3)  # ballpoint ink density
    skips = _noise(alpha.shape, nrng, 9) > 0.93  # occasional dry skips
    alpha = alpha * texture * pen.opacity
    alpha[skips] *= 0.55
    return layer.add_alpha(pen.colour, alpha, x0, y0)


def jitter(rng: random.Random, s: float) -> float:
    return rng.uniform(-s, s)


def tick(layer, box, pen, rng) -> tuple:
    """Check mark over a box (x0,y0,x1,y1): short down-stroke, long flick up-right past the box."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    pts = [
        (x0 + 0.08 * w + jitter(rng, 2), y0 + 0.50 * h + jitter(rng, 3)),
        (x0 + 0.26 * w + jitter(rng, 2), y0 + 0.74 * h + jitter(rng, 2)),
        (x0 + 0.40 * w + jitter(rng, 2), y0 + 0.96 * h + jitter(rng, 2)),
        (x0 + 0.70 * w + jitter(rng, 3), y0 + 0.30 * h + jitter(rng, 3)),
        (x0 + 1.15 * w + jitter(rng, 4), y0 - 0.35 * h + jitter(rng, 4)),
    ]
    return stroke(layer, pts, Pen(pen.colour, pen.width * 1.15, pen.opacity), rng, taper=0.25)


def cross(layer, box, pen, rng) -> tuple:
    x0, y0, x1, y1 = box
    a = stroke(
        layer, [(x0 + jitter(rng, 2), y0 + jitter(rng, 2)), (x1 + jitter(rng, 3), y1 + jitter(rng, 3))], pen, rng
    )
    b = stroke(
        layer, [(x1 + jitter(rng, 2), y0 + jitter(rng, 2)), (x0 + jitter(rng, 3), y1 + jitter(rng, 3))], pen, rng
    )
    return union(a, b)


def strike_line(layer, x0, x1, y, pen, rng, double: bool | None = None) -> tuple:
    """Hand-ruled strike: slight slope, gentle waviness, sometimes a return pass."""
    slope = jitter(rng, 2.5)
    n = max(3, int((x1 - x0) / 90))
    pts = [(x0 + (x1 - x0) * i / n, y + slope * i / n + jitter(rng, 1.2)) for i in range(n + 1)]
    bb = stroke(layer, pts, pen, rng, taper=0.06, speed_thinning=0.1)
    if double if double is not None else rng.random() < 0.3:
        back = [(px, py + jitter(rng, 2.5) + 2) for px, py in reversed(pts)]
        bb = union(bb, stroke(layer, back, pen, rng, taper=0.08, speed_thinning=0.1))
    return bb


def underline(layer, x0, x1, y, pen, rng) -> tuple:
    mid = (x0 + x1) / 2
    pts = [(x0, y + jitter(rng, 1)), (mid, y + 2 + jitter(rng, 1.5)), (x1, y + jitter(rng, 2))]
    return stroke(layer, pts, pen, rng, taper=0.15)


def scribble(layer, box, pen, rng) -> tuple:
    """Dense back-and-forth scribble that blots out a box (how people cancel a tick)."""
    x0, y0, x1, y1 = box
    pts, n = [], rng.randint(9, 13)
    for i in range(n):
        t = i / (n - 1)
        x = x0 + (x1 - x0) * (0.1 + 0.8 * t) + jitter(rng, 4)
        y = (y1 if i % 2 else y0) + jitter(rng, 4)
        pts.append((x, y))
    bb = stroke(layer, pts, Pen(pen.colour, pen.width * 1.1, pen.opacity), rng, taper=0.1, speed_thinning=0.2)
    pts2 = [(x0 + (x1 - x0) * rng.random(), y0 + (y1 - y0) * rng.random()) for _ in range(7)]
    return union(bb, stroke(layer, pts2, pen, rng, taper=0.1))


def circle_around(layer, box, pen, rng) -> tuple:
    x0, y0, x1, y1 = box
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + 10, (y1 - y0) / 2 + 8
    start = rng.uniform(0, 6.28)
    pts = [
        (
            cx + rx * math.cos(start + a) * (1 + jitter(rng, 0.05)),
            cy + ry * math.sin(start + a) * (1 + jitter(rng, 0.06)),
        )
        for a in np.linspace(0, 2 * math.pi * 1.08, 14)
    ]
    return stroke(layer, pts, pen, rng, taper=0.2)


# ----------------------------------------------------------------------------- signatures
def signature_path(name: str, width: float, height: float, seed: int) -> list[list[tuple[float, float]]]:
    """A cursive-looking signature for `name`, deterministic per (name, seed). Returns strokes (lists of points)
    in a local box of size width x height. Built from a capital loop, a run of connected letter-like humps,
    loops and descenders, a global slant, and an end flourish."""
    rng = random.Random(f"{name}|{seed}")
    words = [w for w in name.replace(".", " ").split() if w.lower() not in ("dr", "mr", "mrs", "ms")] or ["X"]
    style = rng.choice(["initial_surname", "flowing", "compact"])
    slant = math.tan(math.radians(rng.uniform(6, 30)))
    base = height * rng.uniform(0.55, 0.68)
    xh = height * rng.uniform(0.16, 0.28)  # x-height of the writer
    strokes: list[list[tuple[float, float]]] = []

    def capital(x: float, h: float) -> list[tuple[float, float]]:
        form = rng.choice(["loop", "spike", "bowl"])
        if form == "loop":
            return [
                (x, base),
                (x + h * 0.15, base - h * 0.95),
                (x + h * 0.35, base - h),
                (x + h * 0.4, base - h * 0.55),
                (x + h * 0.05, base - h * 0.35),
                (x + h * 0.55, base),
            ]
        if form == "spike":
            return [
                (x, base + h * 0.05),
                (x + h * 0.22, base - h),
                (x + h * 0.32, base - h * 0.2),
                (x + h * 0.5, base - h * 0.75),
                (x + h * 0.62, base),
            ]
        return [
            (x + h * 0.5, base - h * 0.9),
            (x + h * 0.1, base - h * 0.6),
            (x + h * 0.15, base - h * 0.05),
            (x + h * 0.55, base - h * 0.3),
            (x + h * 0.7, base),
        ]

    def run(x: float, n: int, step: float) -> tuple[list[tuple[float, float]], float]:
        pts = []
        for _ in range(n):
            kind = rng.choices(["hump", "loop_up", "loop_down", "e", "dip", "flat"], [5, 2, 1, 2, 2, 2])[0]
            h = xh * rng.uniform(0.8, 1.25)
            if kind == "hump":
                pts += [(x + step * 0.25, base - h), (x + step * 0.55, base - h * 1.02), (x + step * 0.85, base)]
            elif kind == "loop_up":
                H = height * rng.uniform(0.38, 0.55)
                pts += [(x + step * 0.35, base - H), (x + step * 0.15, base - H * 0.75), (x + step * 0.65, base)]
            elif kind == "loop_down":
                D = height * rng.uniform(0.2, 0.32)
                pts += [
                    (x + step * 0.4, base - h),
                    (x + step * 0.5, base + D),
                    (x + step * 0.25, base + D * 0.55),
                    (x + step * 0.9, base - h * 0.2),
                ]
            elif kind == "e":
                pts += [
                    (x + step * 0.55, base - h * 0.55),
                    (x + step * 0.3, base - h * 0.9),
                    (x + step * 0.25, base - h * 0.25),
                    (x + step * 0.85, base),
                ]
            elif kind == "dip":
                pts += [(x + step * 0.5, base + h * 0.2), (x + step * 0.95, base - h * 0.45)]
            else:
                pts += [(x + step * 0.9, base - h * 0.15)]
            x += step
        return pts, x

    cap_h = height * rng.uniform(0.5, 0.85)
    if style == "initial_surname" and len(words) > 1:
        x = width * 0.03
        strokes.append(capital(x, cap_h))  # first initial, lifted pen
        strokes.append([(x + cap_h * 0.75, base - 2), (x + cap_h * 0.78, base)])  # full stop
        x += cap_h * 0.95
        surname = words[-1]
        pts = capital(x, cap_h * 0.9)
        r_pts, x = run(x + cap_h * 0.5, max(3, min(9, len(surname) - 1)), (width * 0.85 - x) / max(4, len(surname)))
        strokes.append(pts + r_pts)
    else:
        x = width * 0.04
        letters = sum(len(w) for w in words)
        pts = capital(x, cap_h)
        n = max(4, min(11, letters - 2 if style == "flowing" else letters // 2))
        r_pts, x = run(x + cap_h * 0.55, n, (width * (0.8 if style == "flowing" else 0.55)) / n)
        strokes.append(pts + r_pts)

    end = strokes[-1][-1]
    flourish = rng.choice(["underswing", "oval", "tail", "double_bar"])
    if flourish == "underswing":
        strokes[-1] += [
            (end[0] + width * 0.05, base - xh),
            (end[0] + width * 0.08, base + height * 0.08),
            (width * rng.uniform(0.25, 0.5), base + height * rng.uniform(0.2, 0.3)),
            (width * rng.uniform(0.05, 0.2), base + height * 0.16),
        ]
    elif flourish == "oval":
        cx, cy = width * 0.45, base - xh * 0.5
        strokes.append(
            [
                (cx + width * 0.5 * math.cos(a), cy + height * 0.42 * math.sin(a))
                for a in np.linspace(-0.3, 2 * math.pi * 0.9, 12)
            ]
        )
    elif flourish == "tail":
        strokes[-1] += [(end[0] + width * 0.12, end[1] - xh * 1.5)]
    else:
        y = base + height * rng.uniform(0.15, 0.25)
        strokes.append([(width * 0.1, y), (width * 0.9, y - 4)])
        strokes.append([(width * 0.2, y + 7), (width * 0.75, y + 4)])
    if rng.random() < 0.4:  # i-dot / dash
        strokes.append(
            [
                (width * rng.uniform(0.3, 0.7), base - height * 0.42),
                (width * rng.uniform(0.3, 0.7) + 7, base - height * 0.44),
            ]
        )
    return [[(px + (base - py) * slant + jitter(rng, 0.7), py + jitter(rng, 0.7)) for px, py in s] for s in strokes]


def signature(layer, box, name: str, pen: Pen, seed: int, rng: random.Random) -> tuple:
    x0, y0, x1, y1 = box
    bb = (x1, y1, x0, y0)
    for s in signature_path(name, x1 - x0, y1 - y0, seed):
        pts = [(x0 + px + jitter(rng, 0.6), y0 + py + jitter(rng, 0.6)) for px, py in s]
        bb = union(
            bb, stroke(layer, pts, Pen(pen.colour, pen.width * 0.95, pen.opacity), rng, taper=0.3, speed_thinning=0.5)
        )
    return bb


# ----------------------------------------------------------------------------- handwriting
def handwrite(
    layer, x: float, y: float, text: str, kind: str, size: int, pen: Pen, rng: random.Random, slant_deg: float = 0.0
) -> tuple:
    """Glyph-by-glyph handwriting: per-glyph rotation, size and baseline jitter, uneven spacing, ink texture.
    Returns the inked bbox. Use the same rng seed per writer for a consistent hand."""
    bb = (int(x), int(y), int(x), int(y))
    baseline_drift = 0.0
    for ch in text:
        if ch == " ":
            x += size * rng.uniform(0.28, 0.4)
            continue
        n = max(8, int(size * rng.uniform(0.93, 1.07)))  # nominal size; font() applies the per-font scale
        fs = font(kind, n)
        lx, t, r, b = fs.getbbox(ch)
        gw, gh = r - lx + 8, b - t + 8
        g = Image.new("L", (gw * 2, gh * 2), 0)
        ImageDraw.Draw(g).text((4 * 2 - lx * 2, 4 * 2 - t * 2), ch, font=font(kind, n * 2), fill=255)
        g = g.rotate(rng.uniform(-4, 4) - slant_deg, resample=Image.BICUBIC, expand=True)
        g = g.resize((g.width // 2, g.height // 2), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.3))
        a = np.asarray(g, dtype=np.float32) / 255.0
        nrng = np.random.default_rng(rng.randrange(1 << 30))
        a *= (0.78 + 0.22 * _noise(a.shape, nrng, 3)) * pen.opacity
        baseline_drift += rng.uniform(-0.6, 0.6)
        gx, gy = int(x), int(y + t + rng.uniform(-2, 2) + baseline_drift)
        bb = union(bb, layer.add_alpha(pen.colour, a, gx, gy))
        x += (r - lx) + rng.uniform(0.5, 3.0)
    return bb


def union(a, b) -> tuple[int, int, int, int]:
    if a[2] <= a[0]:
        return b
    if b[2] <= b[0]:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
