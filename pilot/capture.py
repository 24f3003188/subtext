"""
Phone-photo capture simulation: the page lies on a desk and is photographed by hand.
  geometry   : page on a desk background, random perspective tilt, slight rotation
  photometry : uneven lighting (lamp hotspot + hand shadow), warm cast, defocus blur,
               sensor noise, downscale to ~1500 px on the long side, JPEG
Geometry is separated out so that mark bounding boxes can be warped identically for the
scan-survival check.
"""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_LONG = 1500


def _coeffs(dst, src):
    """PIL PERSPECTIVE coefficients mapping output (dst) points -> input (src) points."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


class Phone:
    def __init__(self, page_size, seed, strength=1.0):
        self.rng = np.random.default_rng(seed)
        r, s = self.rng, strength
        W, H = page_size
        self.pad = int(0.09 * W)
        self.CW, self.CH = W + 2 * self.pad, H + 2 * self.pad
        p = self.pad
        src = [(p, p), (p + W, p), (p + W, p + H), (p, p + H)]           # page corners on canvas
        j = lambda: r.uniform(-0.045, 0.045) * W * s
        dst = [(x + j(), y + j()) for x, y in src]                        # where they land in the photo
        self.coeffs = _coeffs(dst, src)
        self.scale = OUT_LONG / max(self.CW, self.CH)
        self.desk = tuple(int(c) for c in r.uniform([95, 70, 45], [150, 115, 80]))
        self.s = s

    def geometry(self, img, fill):
        canvas = Image.new(img.mode, (self.CW, self.CH), fill)
        canvas.paste(img, (self.pad, self.pad))
        g = canvas.transform((self.CW, self.CH), Image.PERSPECTIVE, self.coeffs, Image.BICUBIC, fillcolor=fill)
        return g.resize((int(self.CW * self.scale), int(self.CH * self.scale)), Image.LANCZOS)

    def photo(self, page_rgb):
        r, s = self.rng, self.s
        desk = Image.new("RGB", page_rgb.size, self.desk)
        # desk texture: paste the page onto noise-textured desk
        g = self.geometry(page_rgb, (255, 0, 255))
        a = np.asarray(g, dtype=np.float32)
        magenta = (a[..., 0] > 240) & (a[..., 1] < 15) & (a[..., 2] > 240)
        tex = np.array(self.desk, np.float32) + r.normal(0, 10, a.shape)
        a[magenta] = tex[magenta]
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = r.uniform(0.2, 0.8) * w, r.uniform(0.1, 0.5) * h
        hot = 1.08 - 0.30 * s * (((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)       # lamp hotspot falloff
        ang = r.uniform(0, np.pi)
        proj = (xx * np.cos(ang) + yy * np.sin(ang)) / max(w, h)
        shadow = 1 - 0.28 * s / (1 + np.exp(-(proj - r.uniform(0.55, 0.8)) * 25))      # soft hand shadow
        light = (hot * shadow)[..., None]
        cast = np.array([1.0, 0.97, 0.90], np.float32)                                  # warm indoor light
        a = a * light * cast
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.6, 1.3) * s))
        a = np.asarray(img, dtype=np.float32) + r.normal(0, 4 + 4 * s, (h, w, 3))
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(78 - 12 * s))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    def warp_box_mask(self, bbox, page_size):
        m = Image.new("L", page_size, 0)
        ImageDraw.Draw(m).rectangle(bbox, fill=255)
        return np.asarray(self.geometry(m, 0)) > 127
