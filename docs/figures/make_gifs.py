"""Record animated terminal GIFs of the real CLI for the README.

Runs each command for real, captures its coloured output, and draws a terminal window frame by frame
(the command being typed, then the output appearing). No screen recorder needed.

    pip install -e ".[docs]"
    python docs/figures/make_gifs.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont
from rich.text import Text

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
COLS, ROWS = 96, 34
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 15)
BOLD = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono-Bold.ttf"), 15)
CW, CH = 9, 18
PAD, BAR = 18, 34
BG, FG, BAR_BG = (24, 26, 33), (220, 222, 228), (44, 47, 58)
ANSI = {  # standard terminal colours -> soft palette on the dark background
    "black": (90, 94, 108),
    "red": (240, 113, 120),
    "green": (122, 210, 140),
    "yellow": (238, 196, 102),
    "blue": (110, 168, 254),
    "magenta": (214, 140, 230),
    "cyan": (102, 210, 224),
    "white": (220, 222, 228),
}

SCENES = [
    ("home", "subtext", ["subtext"]),
    (
        "generate",
        "subtext generate --preset dev --families 1 --variants 2 --name demo --force",
        ["subtext", "generate", "--preset", "dev", "--families", "1", "--variants", "2", "--name", "demo", "--force"],
    ),
    ("score", "subtext score showcase", ["subtext", "score", "showcase"]),
]


def run(argv: list[str]) -> list[Text]:
    exe = Path(sys.executable).with_name("subtext.exe" if os.name == "nt" else "subtext")
    env = {**os.environ, "FORCE_COLOR": "1", "COLUMNS": str(COLS), "PYTHONIOENCODING": "utf-8", "TERM": "xterm"}
    p = subprocess.run([str(exe), *argv[1:]], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    raw = (p.stdout + p.stderr).replace("\r", "")
    lines = [ln for ln in raw.split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    return [Text.from_ansi(ln) for ln in lines]


def _colour(style) -> tuple[tuple[int, int, int], bool]:
    if style is None or style.color is None:
        return FG, bool(style and style.bold)
    c = style.color
    if c.triplet is not None:
        return tuple(c.triplet), bool(style.bold)
    if c.number is not None and c.number < 16:  # standard / bright terminal colours, parsed as color(N)
        name = ["black", "red", "green", "yellow", "blue", "magenta", "cyan", "white"][c.number % 8]
    else:
        name = (c.name or "white").replace("bright_", "")
    return ANSI.get(name, FG), bool(style.bold)


def frame(lines: list[Text], title: str, rows: int = ROWS) -> Image.Image:
    w, h = PAD * 2 + COLS * CW, BAR + PAD * 2 + rows * CH
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, BAR), fill=BAR_BG)
    for i, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse((16 + i * 22, 11, 28 + i * 22, 23), fill=col)
    d.text((w // 2, BAR // 2), title, font=FONT, fill=(170, 174, 186), anchor="mm")
    for r, t in enumerate(lines[-rows:]):
        x, y = PAD, BAR + PAD + r * CH
        for seg in t.render(_console()):
            if not seg.text:
                continue
            col, bold = _colour(seg.style)
            d.text((x, y), seg.text, font=BOLD if bold else FONT, fill=col)
            x += CW * len(seg.text)
    return im


_CON = None


def _console():
    global _CON
    if _CON is None:
        from rich.console import Console

        _CON = Console(width=COLS * 2, color_system="truecolor", file=open(os.devnull, "w"))  # noqa: SIM115
    return _CON


def record(name: str, shown_cmd: str, argv: list[str]) -> None:
    out = run(argv)
    rows = min(max(len(out) + 2, 20), 48)
    prompt = Text.assemble(("PS ", "bold green"), ("subtext> ", "bold blue"))
    frames, durs = [], []
    typed = ""
    for i in range(0, len(shown_cmd) + 1, 2):
        typed = shown_cmd[:i]
        frames.append(frame([prompt + Text(typed + "_")], "subtext", rows))
        durs.append(45)
    frames.append(frame([prompt + Text(shown_cmd)], "subtext", rows))
    durs.append(500)
    head = [prompt + Text(shown_cmd)]
    step = max(1, len(out) // 28)
    for k in range(step, len(out) + step, step):
        frames.append(frame(head + out[:k], "subtext", rows))
        durs.append(70)
    durs[-1] = 4500  # hold the final screen
    q = [f.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    path = OUT / f"cli_{name}.gif"
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)
    print(f"{path.name}: {len(frames)} frames, {path.stat().st_size // 1024} KB, {len(out)} output lines")


if __name__ == "__main__":
    for name, shown, argv in SCENES:
        record(name, shown, argv)
