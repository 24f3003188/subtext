"""
Check 3: multi-page claim files, variant families, look-alike marks, worst-case scoring.

A *family* fixes the printed content (policy, hospital, 36-48 bill lines, amounts).
Each *variant* in the family changes only the annotation layer: which lines are struck,
stamped NON-PAYABLE, struck-then-initialled "valid" (reinstated: decoy), underlined (decoy),
which form boxes are ticked or corrected, and who signed. Answers are recomputed by a solver.

Pages (A4 @ 200 dpi): p1 claim form + rules + TPA legend, p2-p3 itemised bill.
The legend lives on p1 and the marks on p2-p3, so every bill question is cross-page.

Checks per variant:
  * printed-text identity within the family (asserted from the spec, no pixels)
  * stamp binding: the stamp must sit inside exactly one row band
  * mark-evidence survival after the scan step (ink diff, with vs without marks)

Usage: python claims3.py [--families 4 --variants 4]  -> out3/
"""
import argparse, io, json, random, zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = Path(__file__).parent
FONTS = Path(r"C:\Windows\Fonts")
PW, PH, M = 1654, 2339, 110                    # A4 @ 200 dpi
ROW_H, ROWS_PER_PAGE, BILL_Y0 = 60, 26, 420
INK, PEN, RED, GREY = (20, 20, 20), (25, 45, 140), (200, 30, 30), (95, 95, 95)


def font(n, s): return ImageFont.truetype(str(FONTS / n), s)


F, FB, FS, FT = font("arial.ttf", 30), font("arialbd.ttf", 32), font("arial.ttf", 25), font("arialbd.ttf", 40)
HAND = font("Inkfree.ttf", 38)

CATALOGUE = [
    ("Room rent - semi-private", (3000, 6000)), ("Nursing charges", (800, 2400)), ("ICU charges", (9000, 24000)),
    ("Surgeon fee", (18000, 45000)), ("Anaesthetist fee", (6000, 15000)), ("OT charges", (8000, 22000)),
    ("Registration fee", (200, 600)), ("Admission kit", (400, 1200)), ("Medical records fee", (150, 500)),
    ("Inj. Ceftriaxone 1g x 6", (900, 2400)), ("Inj. Pantoprazole 40mg x 5", (400, 1100)),
    ("Paracetamol infusion x 4", (500, 1300)), ("Inj. Ondansetron 4mg x 6", (300, 900)),
    ("Normal saline 500 ml x 8", (400, 1000)), ("Ringer lactate 500 ml x 6", (350, 900)),
    ("Inj. Enoxaparin 40mg x 5", (2200, 4800)), ("Tab. Amoxiclav 625 x 10", (250, 650)),
    ("Surgical gloves x 20", (300, 900)), ("Face masks x 30", (150, 600)), ("Syringes and needles", (200, 700)),
    ("IV cannula and set", (300, 900)), ("Surgical drapes", (900, 2600)), ("Sutures and staples", (1200, 4200)),
    ("CBC", (300, 700)), ("Liver function test", (600, 1400)), ("Kidney function test", (600, 1400)),
    ("X-ray chest PA", (400, 900)), ("ECG", (250, 600)), ("2D Echo", (1800, 3500)), ("MRI lumbar spine", (6500, 11000)),
    ("CT brain plain", (2800, 5200)), ("Blood sugar (fasting)", (100, 300)), ("Urine routine", (150, 400)),
    ("Physiotherapy sessions x 3", (1200, 3000)), ("Dietician consultation", (500, 1200)),
    ("Attendant food", (600, 2400)), ("Toiletries kit", (200, 600)), ("Laundry", (200, 700)),
    ("Ambulance (pickup)", (1200, 3500)), ("Oxygen charges", (800, 3000)), ("Monitor charges", (1000, 3000)),
    ("Doctor visit charges", (1500, 4500)), ("Cross consultation - cardiology", (1000, 2500)),
    ("Pulse oximeter probe", (300, 900)), ("Thermometer (disposable)", (50, 200)), ("Crepe bandage x 2", (200, 500)),
    ("Lumbar belt", (900, 2200)), ("Walker (rental)", (500, 1500)),
]
FORM_ROWS = [("network", "Is the hospital a network hospital?"),
             ("accident", "Is the hospitalisation due to an accident?"),
             ("ped", "Was any pre-existing disease declared at inception?"),
             ("other", "Is any other health policy held?")]
NAMES = ["R. Venkatesh", "Ananya Iyer", "Mohammed Faiz", "Gurpreet Kaur", "S. Lakshmi", "Arjun Mehta"]
HOSPS = ["Sunrise Multispeciality Hospital", "City Care Hospital", "Lotus Medical Centre", "Apollo-style General"]


# ----------------------------------------------------------------------------- spec
@dataclass
class Family:
    fid: str
    insured: str
    hospital: str
    items: list                      # [(no, desc, amount)]


@dataclass
class Variant:
    fam: Family
    vid: str
    form: dict                       # key -> (value, corrected)
    fir: bool
    signer: str                      # claimant | witness
    marks: dict = field(default_factory=dict)  # item_no -> strike|stamp|valid|underline


def make_family(fid, rng):
    n = rng.randint(36, 48)
    picks = rng.sample(CATALOGUE, n)
    items = [(i + 1, d, rng.randrange(lo, hi, 10)) for i, (d, (lo, hi)) in enumerate(picks)]
    return Family(fid, rng.choice(NAMES), rng.choice(HOSPS), items)


def make_variant(fam, vid, rng):
    form = {k: (rng.choice(["Yes", "No"]) if k in ("network", "accident") else "No", rng.random() < 0.4)
            for k, _ in FORM_ROWS}
    v = Variant(fam, vid, form, fir=rng.random() < 0.5, signer=rng.choice(["claimant"] * 2 + ["witness"]))
    n = len(fam.items)
    mid = list(range(n // 3, 2 * n // 3))
    nos = [fam.items[i][0] for i in rng.sample(mid, 3)] + \
          [fam.items[i][0] for i in rng.sample([i for i in range(n) if i not in mid], 4)]
    rng.shuffle(nos)
    for no, kind in zip(nos, ["strike", "strike", "strike", "stamp", "stamp", "valid", "underline"]):
        v.marks[no] = kind
    return v


def solve(v):
    disallowed = sorted(no for no, k in v.marks.items() if k in ("strike", "stamp"))
    total = sum(a for no, _, a in v.fam.items if no not in disallowed)
    net, acc = v.form["network"][0] == "Yes", v.form["accident"][0] == "Yes"
    cashless = net and v.signer == "claimant" and (not acc or v.fir)
    return {"total": str(total), "disallowed": ",".join(map(str, disallowed)), "cashless": "Yes" if cashless else "No"}


QUESTIONS = [
    ("total", "R3 aggregate, cross-page", "number",
     "Applying the TPA review legend on page 1 to the itemised bill, what is the total admissible amount in INR?"),
    ("disallowed", "R2 bind(set), cross-page", "set",
     "Applying the TPA review legend on page 1, list the bill item numbers that are disallowed."),
    ("cashless", "R4 multi-hop rule", "bool",
     "Following the cashless rules on page 1, is this claim eligible for cashless processing? Answer Yes or No."),
]


def printed_text(fam):
    """Everything printed (no annotations). Identical for all variants of a family by construction."""
    return "|".join([fam.insured, fam.hospital] + [f"{n} {d} {a}" for n, d, a in fam.items])


# ----------------------------------------------------------------------------- drawing
def page(title, sub, pno, npages):
    img = Image.new("RGB", (PW, PH), "white")
    d = ImageDraw.Draw(img)
    d.text((M, 80), title, font=FT, fill=INK)
    d.text((M, 136), sub, font=FS, fill=GREY)
    d.line((M, 180, PW - M, 180), fill=INK, width=3)
    d.text((PW - M - 200, PH - 90), f"Page {pno} of {npages}", font=FS, fill=GREY)
    return img, d


def tick(d, x, y, s, rng):
    j = lambda: rng.uniform(-3, 3)
    d.line((x + 6 + j(), y + s * .55 + j(), x + s * .42, y + s - 4 + j()), fill=PEN, width=5)
    d.line((x + s * .42, y + s - 4 + j(), x + s + 8 + j(), y - 8 + j()), fill=PEN, width=5)


def scribble(d, x, y, w, h, rng):
    d.line([(x + rng.uniform(0, w), y + (h if i % 2 else 0) + rng.uniform(-4, 4)) for i in range(16)], fill=PEN, width=4)


def signature(d, x, y, rng):
    d.line([(x + 20 + i * 11, y + 18 * np.sin(i * 1.25) + rng.uniform(-5, 5)) for i in range(36)], fill=PEN, width=4)


def stamp(word="NON-PAYABLE"):
    f = font("arialbd.ttf", 30)
    tw = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(word, font=f))
    s = Image.new("RGBA", (tw + 36, 50), (0, 0, 0, 0))
    sd = ImageDraw.Draw(s)
    sd.rectangle((2, 2, tw + 33, 47), outline=RED + (210,), width=4)
    sd.text((18, 8), word, font=f, fill=RED + (210,))
    return s.rotate(2.5, expand=True, resample=Image.BICUBIC)


def render(v, with_marks=True):
    """Returns (pages, mark_boxes). mark_boxes: list of (page_idx, bbox, kind, item_no, binding_ok)."""
    fam, rng = v.fam, random.Random(zlib.crc32(f"{v.fam.fid}/{v.vid}".encode()))
    boxes, pages = [], []
    nbill = (len(fam.items) + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    npages = 1 + nbill

    # ---- page 1: claim form
    img, d = page("Claim Form - Part A (to be filled by the insured)",
                  f"Policy No: HI-{zlib.crc32(fam.fid.encode()) % 9000 + 1000}-0458   Insured: {fam.insured}   Hospital: {fam.hospital}",
                  1, npages)
    d.text((M, 215), "Policy period: 01/04/2026 to 31/03/2027        Date of admission: 14/10/2026", font=F, fill=INK)
    d.text((M, 275), "To change an answer, scribble over the wrong box and tick the correct one.", font=FS, fill=INK)
    y = 340
    for key, label in FORM_ROWS:
        d.text((M, y), label, font=F, fill=INK)
        val, corrected = v.form[key]
        for opt, x in (("Yes", 1120), ("No", 1320)):
            d.rectangle((x, y, x + 32, y + 32), outline=INK, width=3)
            d.text((x + 46, y), opt, font=F, fill=INK)
            if with_marks and opt == val:
                tick(d, x, y, 32, rng); boxes.append((0, (x - 12, y - 14, x + 50, y + 40), "tick", key, True))
            elif with_marks and corrected:
                tick(d, x, y, 32, rng); scribble(d, x - 12, y - 12, 60, 58, rng)
                boxes.append((0, (x - 14, y - 16, x + 52, y + 50), "scribble", key, True))
        y += 78
    d.text((M, y + 10), "FIR / MLC copy attached", font=F, fill=INK)
    d.rectangle((1120, y + 10, 1152, y + 42), outline=INK, width=3)
    if with_marks and v.fir:
        tick(d, 1120, y + 10, 32, rng); boxes.append((0, (1108, y - 4, 1170, y + 50), "tick", "fir", True))

    ry = y + 110
    d.rectangle((M, ry, PW - M, ry + 330), outline=INK, width=2)
    rules = ["CASHLESS RULES: cashless processing is allowed only if ALL of the following hold:",
             "  (a) the hospital is a network hospital;",
             "  (b) the CLAIMANT (not the witness) has signed this form;",
             "  (c) if the hospitalisation is due to an accident, the FIR / MLC copy box is ticked.",
             "TPA REVIEW LEGEND (applies to the itemised bill on the following pages):",
             "  - a struck-through line or a line stamped NON-PAYABLE is disallowed;",
             "  - a struck-through line initialled 'valid' is reinstated (payable);",
             "  - underlining has no effect."]
    for i, r in enumerate(rules):
        d.text((M + 18, ry + 14 + i * 39), r, font=FS if r.startswith("  ") else font("arialbd.ttf", 25), fill=INK)

    sy = ry + 430
    for label, x, who in (("Signature of claimant", M, "claimant"), ("Signature of witness", 900, "witness")):
        d.text((x, sy), label, font=F, fill=INK)
        d.line((x, sy + 130, x + 520, sy + 130), fill=INK, width=3)
        if with_marks and v.signer == who:
            signature(d, x, sy + 100, rng); boxes.append((0, (x, sy + 60, x + 470, sy + 140), "signature", who, True))
    pages.append(img)

    # ---- bill pages
    for p in range(nbill):
        img, d = page("Final Hospital Bill - Itemised", f"Bill No: SH/IP/{88213 + int(fam.fid[1:])}   Patient: {fam.insured}",
                      p + 2, npages)
        d.text((M, 300), "No.", font=FB, fill=INK); d.text((M + 100, 300), "Particulars", font=FB, fill=INK)
        d.text((1250, 300), "Amount (INR)", font=FB, fill=INK)
        d.line((M, 350, PW - M, 350), fill=INK, width=2)
        chunk = fam.items[p * ROWS_PER_PAGE:(p + 1) * ROWS_PER_PAGE]
        for i, (no, desc, amt) in enumerate(chunk):
            y = BILL_Y0 + i * ROW_H
            a = f"{amt:,}"
            d.text((M, y), str(no), font=F, fill=INK); d.text((M + 100, y), desc, font=F, fill=INK)
            d.text((1250, y), a, font=F, fill=INK)
            kind = v.marks.get(no) if with_marks else None
            if kind is None:
                continue
            x0, y0, _, y1 = d.textbbox((M + 100, y), desc, font=F)
            ax1 = d.textbbox((1250, y), a, font=F)[2]
            cy = (y0 + y1) // 2
            if kind in ("strike", "valid"):
                d.line((x0 - 6, cy + rng.uniform(-2, 2), ax1 + 6, cy + rng.uniform(-2, 2)), fill=PEN, width=4)
                boxes.append((p + 1, (x0 - 8, y0 - 6, ax1 + 8, y1 + 6), kind, no, True))
                if kind == "valid":
                    d.text((ax1 + 30, y - 6), "valid - RK", font=HAND, fill=PEN)
            elif kind == "underline":
                d.line((x0, y1 + 6, d.textbbox((M + 100, y), desc, font=F)[2], y1 + 7), fill=PEN, width=4)
                boxes.append((p + 1, (x0, y1, x0 + 400, y1 + 14), kind, no, True))
            elif kind == "stamp":
                st = stamp()
                sx, sy_ = 820, (y0 + y1) // 2 - st.size[1] // 2
                img.paste(st, (sx, sy_), st)
                band_top, band_bot = y - (ROW_H - (y1 - y0)) // 2 - 4, y + ROW_H - 4
                ok = band_top - 8 <= sy_ and sy_ + st.size[1] <= band_bot + 12       # binding check
                boxes.append((p + 1, (sx, sy_, sx + st.size[0], sy_ + st.size[1]), kind, no, ok))
        if p == nbill - 1:
            gy = BILL_Y0 + len(chunk) * ROW_H + 40
            d.line((M, gy - 15, PW - M, gy - 15), fill=INK, width=2)
            d.text((M, gy), f"Gross total (before TPA review): {sum(a for _, _, a in fam.items):,}", font=FB, fill=INK)
        pages.append(img)
    return pages, boxes


# ----------------------------------------------------------------------------- scan + evidence
def scan(img, seed):
    rng = np.random.default_rng(seed)
    g = img.rotate(rng.uniform(-0.8, 0.8), fillcolor=(255, 255, 255), resample=Image.BICUBIC)
    g = g.filter(ImageFilter.GaussianBlur(0.9))
    a = np.asarray(g, dtype=np.float32)
    shade = np.linspace(1.0, rng.uniform(0.78, 0.9), PW)[None, :, None]       # lamp shadow
    a = a * shade * rng.uniform(0.93, 1.0) + rng.normal(0, 7, a.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=55)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def survival(with_m, without_m, bbox, thr=45):
    x0, y0, x1, y1 = [int(t) for t in bbox]
    A = np.asarray(with_m, dtype=np.int16)[y0:y1, x0:x1]
    B = np.asarray(without_m, dtype=np.int16)[y0:y1, x0:x1]
    return float((np.abs(A - B).max(axis=2) > thr).mean() * 100)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=int, default=4)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--out", default="out3")
    args = ap.parse_args()
    out = HERE / args.out
    for s in ("blind", "pairs"):
        (out / s).mkdir(parents=True, exist_ok=True)

    master = random.Random(2026)
    items, report = [], []
    file_no = 0
    order = []
    for f in range(args.families):
        fam = make_family(f"F{f + 1}", random.Random(master.randrange(1 << 30)))
        # resample variants until the family's cashless answers are mixed (answer diversity)
        for attempt in range(50):
            vr = random.Random(master.randrange(1 << 30))
            vs = [make_variant(fam, f"v{k + 1}", vr) for k in range(args.variants)]
            if len({solve(v)["cashless"] for v in vs}) == 2:
                break
        assert len({printed_text(v.fam) for v in vs}) == 1        # printed-text identity (trivially by construction)
        for v in vs:
            order.append(v)

    random.Random(9).shuffle(order)
    for v in order:
        file_no += 1
        tag = f"file{file_no:02d}"
        ans = solve(v)
        pages_m, boxes = render(v, True)
        pages_0, _ = render(v, False)
        seed = file_no * 7919
        scanned_m = [scan(p, seed + i) for i, p in enumerate(pages_m)]
        scanned_0 = [scan(p, seed + i) for i, p in enumerate(pages_0)]
        surv = [survival(scanned_m[pi], scanned_0[pi], bb) for pi, bb, *_ in boxes]
        bind_ok = all(b[4] for b in boxes)
        names = []
        for i, im in enumerate(scanned_m):
            n = f"{tag}_p{i + 1}.jpg"
            im.save(out / "blind" / n, quality=90)
            names.append(n)
        pages_m[1].save(out / "pairs" / f"{v.fam.fid}_{v.vid}_p2_clean.png")
        report.append({"file": tag, "family": v.fam.fid, "variant": v.vid, "pages": len(names),
                       "n_items": len(v.fam.items), "binding_ok": bind_ok,
                       "min_mark_survival_pct": round(min(surv), 2), "answers": ans})
        for key, rs, typ, q in QUESTIONS:
            items.append({"family": v.fam.fid, "variant": v.vid, "file": tag, "qkey": key, "reasoning": rs,
                          "type": typ, "question": q, "answer": ans[key], "images": names})
        print(f"{tag} {v.fam.fid}/{v.vid} items={len(v.fam.items)} pages={len(names)} bind={bind_ok} "
              f"min_survival={min(surv):.1f}%  {ans}")

    for n, it in enumerate(items):
        it["id"] = f"q{n:03d}"
    (out / "blind" / "questions.json").write_text(json.dumps(
        [{"id": i["id"], "images": i["images"], "question": i["question"]} for i in items], indent=1))
    (out / "answers_private.json").write_text(json.dumps(items, indent=1))
    (out / "render_report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(order)} files, {len(items)} questions -> {out}")


if __name__ == "__main__":
    main()
