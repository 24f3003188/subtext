"""Rebuild the result charts in docs/figures from the committed showcase findings (no model calls).

    pip install -e ".[docs]"
    python docs/figures/make_figures.py

Colour follows the model, never its rank: GPT-4.1 blue, GPT-4.1-mini orange, Claude Haiku 5.5 aqua; the two
free baselines are grey. Charts are static PNGs for the markdown write-up, so every value a reader needs is
printed on the chart (no hover layer).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIND = ROOT / "showcase" / "findings"
OUT = Path(__file__).parent

MODELS = ["claude-haiku-5.5", "gpt-4.1", "gpt-4.1-mini"]
NAMES = {
    "claude-haiku-5.5": "Claude Haiku 5.5",
    "gpt-4.1": "GPT-4.1",
    "gpt-4.1-mini": "GPT-4.1-mini",
    "~printed-only": "Printed-only reader",
    "~majority": "Majority guess",
}
COLOR = {
    "gpt-4.1": "#2a78d6",
    "gpt-4.1-mini": "#eb6834",
    "claude-haiku-5.5": "#1baf7a",
    "~printed-only": "#8a8986",
    "~majority": "#b9b8b3",
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
CAPS = [
    ("clean0", "Clean scan"),
    ("phone1", "Phone"),
    ("fold1", "Folded"),
    ("lowlight1", "Low light"),
    ("crop1", "Cropped"),
]
MARKS = [
    ("strike", "Strike"),
    ("stamp_nonpayable", "NON-PAYABLE\nstamp"),
    ("nme", "'NME' note"),
    ("circle_query", "Circled\n(queried)"),
    ("x_margin", "Margin X"),
]
TEMPLATES = [
    ("total_admissible", "Bill total"),
    ("disallowed_lines", "Disallowed lines"),
    ("queried_lines", "Queried lines"),
    ("pharmacy_admissible", "Pharmacy payable"),
    ("room_deduction", "Room-cap deduction"),
    ("cashless_failures", "Cashless: failed rules"),
    ("cashless_eligible", "Cashless: yes/no"),
    ("room_category", "Room tick"),
    ("hospital_type", "Network tick"),
    ("date_of_admission", "Admission date (hand)"),
    ("claimed_amount", "Claimed amount (hand)"),
    ("pharmacy_total", "Pharmacy total (hand)"),
    ("claimed_matches_bill", "Claimed = bill?"),
    ("summary_mismatch_head", "Summary vs break-up"),
]
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f7fd", "#cfe0f6", "#8fb8ea", "#2a78d6", "#123f7a"])

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlecolor": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _clean(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(shared):
    sc = shared["scores"]
    order = [m for m in MODELS + ["~printed-only", "~majority"] if m in sc]
    order.sort(key=lambda m: sc[m]["acc"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(order):
        v = sc[m]
        ax.barh(i, v["acc"] * 100, height=0.55, color=COLOR[m], edgecolor="white", linewidth=2)
        lo, hi = v["ci95"]
        if lo is not None:
            ax.plot([lo * 100, hi * 100], [i, i], color=INK, linewidth=1.4)
            for x in (lo * 100, hi * 100):
                ax.plot([x, x], [i - 0.12, i + 0.12], color=INK, linewidth=1.4)
        ax.text(hi * 100 + 1.5, i, f"{v['acc'] * 100:.1f}%", va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%), whiskers = 95% bootstrap CI by claim file")
    ax.set_title(f"Accuracy on the same {shared['items']:,} questions", loc="left")
    _clean(ax)
    fig.savefig(OUT / "accuracy.png")
    plt.close(fig)


def fig_capture(shared):
    sc = shared["scores"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = range(len(CAPS))
    ends = {m: sc[m]["by_capture"].get(CAPS[-1][0], 0) * 100 for m in MODELS + ["~printed-only"] if m in sc}
    label_y, placed = {}, []
    for m in sorted(ends, key=lambda k: ends[k]):  # nudge end labels apart (>= 3.2 points)
        y = ends[m]
        while any(abs(y - q) < 3.2 for q in placed):
            y += 1.0
        label_y[m] = y
        placed.append(y)
    for m in MODELS + ["~printed-only"]:
        if m not in sc:
            continue
        ys = [sc[m]["by_capture"].get(c, float("nan")) * 100 for c, _ in CAPS]
        dashed = m.startswith("~")
        ax.plot(
            xs,
            ys,
            color=COLOR[m],
            linewidth=2,
            linestyle="--" if dashed else "-",
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
        )
        ax.text(len(CAPS) - 1 + 0.12, label_y[m], NAMES[m], va="center", color=INK2, fontsize=10)
    ax.set_xticks(list(xs), [n for _, n in CAPS])
    ax.set_ylim(30, 102)
    ax.set_xlim(-0.3, len(CAPS) + 0.9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Capture quality separates models that look fine on a clean scan", loc="left")
    _clean(ax, "y")
    fig.savefig(OUT / "capture.png")
    plt.close(fig)


def _heat(ax, data, rows, cols, fmt="{:.0f}%"):
    im = ax.imshow(data, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = data[i][j]
            if v != v:  # NaN
                ax.text(j, i, "n/a", ha="center", va="center", color=INK2, fontsize=9)
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=10, color="white" if v >= 62 else INK)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(range(len(cols)), cols)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    return im


def fig_marks(scores):
    rows = [m for m in MODELS if m in scores]
    data = [
        [scores[m]["mark_recall"].get(k, {}).get("all", {}).get("recall", float("nan")) * 100 for k, _ in MARKS]
        for m in rows
    ]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    _heat(ax, data, [NAMES[m] for m in rows], [n for _, n in MARKS])
    ax.set_title("Share of decisive marks each model listed (disallowed / queried lines)", loc="left")
    fig.savefig(OUT / "marks.png")
    plt.close(fig)


def fig_templates(scores):
    rows = [m for m in MODELS + ["~printed-only", "~majority"] if m in scores]
    data = [
        [
            scores[m]["by_template"].get(k, {}).get("acc", float("nan")) * 100
            if k in scores[m]["by_template"]
            else float("nan")
            for k, _ in TEMPLATES
        ]
        for m in rows
    ]
    fig, ax = plt.subplots(figsize=(13, 3.9))
    _heat(ax, data, [NAMES[m] for m in rows], [n for _, n in TEMPLATES])
    ax.set_xticklabels([n for _, n in TEMPLATES], rotation=35, ha="right")
    ax.axvline(8.5, color=INK, linewidth=1.5)
    ax.text(4, -0.7, "needs the reviewer's ink", ha="center", color=INK2, fontsize=10)
    ax.text(11, -0.7, "needs reading, not the marks", ha="center", color=INK2, fontsize=10)
    ax.set_title("Accuracy by question type", loc="left", pad=34)
    fig.savefig(OUT / "templates.png")
    plt.close(fig)


LABELS = {
    "unexplained": "no single hypothesis fits",
    "mixed_line_errors": "missed some marks and over-read others",
    "arithmetic_error": "total does not follow from its own list",
    "consistency_check_failed": "cross-page check wrong",
    "signature_misread": "misjudged the insured's signature",
    "ignored_all_marks": "ignored every annotation",
    "network_misread": "misread the Network tick",
    "misread_tick": "misread a tick",
    "missed_some_marks": "missed some marks",
    "fir_tick_misread": "misread the FIR tick",
    "skipped_fir_rule": "skipped the accident/FIR rule",
    "over_read_some_lines": "flagged unmarked lines",
    "ignored_room_cap": "ignored the room-rent cap",
    "room_read_as_3": "read room tick as '3+ beds'",
    "consistent_with_own_list": "summed its own list correctly",
    "misread_handwriting": "misread handwriting",
}


def fig_errors(scores):
    rows = [m for m in MODELS if m in scores]
    fig, axes = plt.subplots(1, len(rows), figsize=(15, 3.8), sharex=True)
    for ax, m in zip(axes, rows, strict=True):
        counts: dict[str, int] = {}
        for labs in scores[m]["error_modes"].values():
            for k, n in labs.items():
                counts[k] = counts.get(k, 0) + n
        wrong = scores[m]["verdicts"].get("wrong", 0) + scores[m]["verdicts"].get("format_error", 0)
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:7][::-1]
        ys = range(len(top))
        ax.barh(
            list(ys),
            [n / max(wrong, 1) * 100 for _, n in top],
            height=0.6,
            color=COLOR[m],
            edgecolor="white",
            linewidth=2,
        )
        for y, (_, n) in zip(ys, top, strict=True):
            ax.text(n / max(wrong, 1) * 100 + 1, y, str(n), va="center", fontsize=9, color=INK2)
        ax.set_yticks(list(ys), [LABELS.get(k, k) for k, _ in top], fontsize=9.5)
        ax.set_title(f"{NAMES[m]} ({wrong} wrong)", loc="left", fontsize=12)
        ax.set_xlabel("% of wrong answers (labels can overlap)")
        _clean(ax)
    fig.suptitle(
        "Why answers were wrong: counterfactual attribution", x=0.01, ha="left", fontweight="bold", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(OUT / "errors.png")
    plt.close(fig)


def fig_samples():
    """Same breakup page of one claim file under four captures (needs the regenerated showcase images)."""
    img_dir = ROOT / "runs" / "showcase" / "images"
    if not img_dir.exists():
        print("skip samples: run `subtext generate --preset showcase` to rebuild images")
        return
    fid, page = "F03-v2", 5
    tiles = []
    for tag, title in (
        ("clean000", "Clean scan"),
        ("phone100", "Phone photo"),
        ("fold100", "Folded letter"),
        ("lowlight100", "Low light"),
    ):
        p = img_dir / f"{fid}_{tag}_p{page}.jpg"
        if p.exists():
            im = Image.open(p).convert("RGB")
            im.thumbnail((700, 990))
            tiles.append((title, im))
    if not tiles:
        return
    fig, axes = plt.subplots(1, len(tiles), figsize=(4 * len(tiles), 5.6))
    for ax, (title, im) in zip(axes, tiles, strict=True):
        ax.imshow(im)
        ax.set_title(title, fontsize=12, loc="left")
        ax.axis("off")
    fig.suptitle(
        "One break-up page of one claim file, four captures (synthetic specimen)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "samples.png", dpi=130)
    plt.close(fig)


def main():
    scores = json.loads((FIND / "scores.json").read_text(encoding="utf-8"))
    shared = json.loads((FIND / "shared_subsets.json").read_text(encoding="utf-8"))
    fig_accuracy(shared[0])
    fig_capture(shared[0])
    fig_marks(scores)
    fig_templates(scores)
    fig_errors(scores)
    fig_samples()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
