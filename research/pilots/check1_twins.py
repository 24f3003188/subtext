"""
Kill-test Check 1: do text-layer twins hold up?

Renders 10 twin pairs of business-document snippets. Each pair differs in ONE visual cue
(tick, strike, stamp, signature, highlight, bar height). Then:
  1. OCR both twins with Tesseract (clean + fax-degraded) and test text equality.
  2. Locate the pixel difference between twins and check the cue survives degradation.
  3. Export shuffled, answer-free images + questions for a blind model test.

Usage:  python pilot/check1_twins.py
"""
import json, random, re, difflib, io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
OUT = Path(__file__).parent / "out"
FONTS = Path(r"C:\Windows\Fonts")
W, H = 1100, 720
INK = (20, 20, 20)
PEN = (25, 45, 140)  # blue ballpoint


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


F = font("arial.ttf", 22)
FB = font("arialbd.ttf", 26)
FS = font("arial.ttf", 18)
HAND = font("Inkfree.ttf", 30)


def canvas(title, subtitle="Form ID: HX-2291   Page 1 of 1"):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 30), title, font=FB, fill=INK)
    d.text((40, 66), subtitle, font=FS, fill=(90, 90, 90))
    d.line((40, 98, W - 40, 98), fill=INK, width=2)
    return img, d


def box(d, x, y, s=24):
    d.rectangle((x, y, x + s, y + s), outline=INK, width=2)


def tick(d, x, y, s=24, rng=None):
    j = (lambda: rng.uniform(-2, 2)) if rng else (lambda: 0)
    d.line((x + 4 + j(), y + s * .55 + j(), x + s * .42, y + s - 3 + j()), fill=PEN, width=4)
    d.line((x + s * .42, y + s - 3 + j(), x + s + 6 + j(), y - 6 + j()), fill=PEN, width=4)


def scribble(d, x, y, w, h, rng):
    pts = []
    for i in range(14):
        pts.append((x + rng.uniform(0, w), y + (h if i % 2 else 0) + rng.uniform(-3, 3)))
    d.line(pts, fill=PEN, width=3)


def strike(d, x, y, w):
    d.line((x - 4, y, x + w + 4, y - 2), fill=PEN, width=3)


def text_w(d, s, f):
    return d.textlength(s, font=f)


# ----------------------------------------------------------------------------- pairs
def p1_tobacco(v):
    img, d = canvas("Health Insurance Proposal - Section 3: Lifestyle")
    rng = random.Random(1)
    rows = [("Tobacco use in the last 12 months", v), ("Alcohol more than 14 units per week", "No"),
            ("Hazardous occupation or hobby", "No")]
    y = 140
    for label, ans in rows:
        d.text((40, y), label, font=F, fill=INK)
        for opt, x in (("Yes", 640), ("No", 790)):
            box(d, x, y)
            d.text((x + 36, y), opt, font=F, fill=INK)
            if ans == opt:
                tick(d, x, y, rng=rng)
        y += 70
    d.text((40, 400), "Applicant: Priya Sharma     Policy No: HP-448120", font=F, fill=INK)
    return img


def p2_coverage(v):
    img, d = canvas("Group Cover Enrolment - Optional Benefits")
    rng = random.Random(2)
    opts = ["Hospitalisation", "Dental", "Vision", "Maternity", "Critical Illness", "Personal Accident"]
    sel = {"A": {"Hospitalisation", "Dental", "Maternity"}, "B": {"Hospitalisation", "Vision", "Maternity"}}[v]
    d.text((40, 120), "Tick all benefits the employee opts into:", font=F, fill=INK)
    for i, o in enumerate(opts):
        x, y = 60 + (i % 2) * 480, 180 + (i // 2) * 70
        box(d, x, y)
        d.text((x + 40, y), o, font=F, fill=INK)
        if o in sel:
            tick(d, x, y, rng=rng)
    return img


def p3_consent(v):
    img, d = canvas("Account Opening - Data Sharing Consent")
    rng = random.Random(3)
    d.text((40, 120), "Instructions: To cancel a selection, scribble over it completely.", font=FS, fill=INK)
    d.text((40, 190), "I consent to my data being shared with partner institutions", font=F, fill=INK)
    box(d, 760, 190)
    tick(d, 760, 190, rng=rng)
    if v == "B":
        scribble(d, 750, 180, 46, 44, rng)
    d.text((40, 260), "I consent to receive marketing communication", font=F, fill=INK)
    box(d, 760, 260)
    return img


ITEMS = [("1", "Consultation fee", 1500), ("2", "MRI scan - lumbar", 7800),
         ("3", "Physiotherapy x4", 3200), ("4", "Pharmacy", 940)]


def invoice(title, note):
    img, d = canvas(title, "Invoice No: INV-30917   Date: 04/11/2026")
    d.text((40, 115), note, font=FS, fill=INK)
    d.text((40, 160), "No.", font=FB, fill=INK); d.text((120, 160), "Description", font=FB, fill=INK)
    d.text((820, 160), "Amount (INR)", font=FB, fill=INK)
    rows = []
    for i, (n, desc, amt) in enumerate(ITEMS):
        y = 215 + i * 60
        d.text((40, y), n, font=F, fill=INK); d.text((120, y), desc, font=F, fill=INK)
        a = f"{amt:,}"
        d.text((820, y), a, font=F, fill=INK)
        rows.append((y, desc, a))
    d.text((40, 480), "Total payable: ______________", font=F, fill=INK)
    return img, d, rows


def p4_strike(v):
    img, d, rows = invoice("Hospital Claim - Itemised Bill", "Note: struck-through lines are not payable.")
    idx = {"A": 1, "B": 2}[v]
    y, desc, a = rows[idx]
    strike(d, 120, y + 13, 820 + text_w(d, a, F) - 120)
    return img


def p5_overwrite(v):
    img, d = canvas("Policy Endorsement - Sum Insured Correction")
    d.text((40, 150), "Sum insured (INR):", font=F, fill=INK)
    d.text((300, 150), "48,200", font=F, fill=INK)
    d.text((440, 140), "41,900", font=HAND, fill=PEN)
    if v == "A":
        strike(d, 300, 163, text_w(d, "48,200", F))
    else:
        strike(d, 440, 160, text_w(d, "41,900", HAND))
    d.text((40, 230), "Rule: a struck-through value is superseded by the remaining value.", font=FS, fill=INK)
    return img


def stamp_img(word="VOID"):
    f = font("arialbd.ttf", 40 if len(word) <= 5 else 30)
    tw = int(ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(word, font=f))
    w = tw + 50
    s = Image.new("RGBA", (w, 70), (0, 0, 0, 0))
    sd = ImageDraw.Draw(s)
    sd.rectangle((2, 2, w - 3, 67), outline=(200, 30, 30, 200), width=4)
    sd.text((25, 12 if len(word) <= 5 else 16), word, font=f, fill=(200, 30, 30, 200))
    return s.rotate(12 if len(word) <= 5 else 3, expand=True)


def p6_stamp(v):
    img, d, rows = invoice("Vendor Invoice - Accounts Payable", "Note: stamped lines are cancelled.")
    idx = {"A": 0, "B": 2}[v]
    y = rows[idx][0]
    img.paste(stamp_img(), (560, y - 30), stamp_img())
    return img


def p7_signature(v):
    img, d = canvas("Claim Declaration")
    d.text((40, 140), "I declare that the information provided is true and complete.", font=F, fill=INK)
    d.text((40, 260), "Signature of claimant:", font=F, fill=INK)
    d.line((300, 290, 640, 290), fill=INK, width=2)
    d.text((680, 260), "Date: 12/11/2026", font=F, fill=INK)
    if v == "A":
        rng = random.Random(7)
        pts = [(310 + i * 9, 270 + 14 * np.sin(i * 1.3) + rng.uniform(-4, 4)) for i in range(34)]
        d.line(pts, fill=PEN, width=3)
    return img


def p8_binding(v):
    img, d = canvas("Medical History - Conditions (tick all that apply)")
    rng = random.Random(8)
    conds = ["Asthma", "Diabetes", "Hypertension", "Thyroid", "Epilepsy", "Arthritis",
             "Kidney disease", "Liver disease", "Heart disease", "Cancer", "Stroke", "Depression"]
    target = {"A": "Diabetes", "B": "Thyroid"}[v]
    for i, c in enumerate(conds):
        col, row = i % 3, i // 3
        x, y = 50 + col * 340, 150 + row * 48
        d.text((x, y), c, font=F, fill=INK)
        bx = x + 220
        box(d, bx, y)
        if c == target:
            tick(d, bx, y, rng=rng)
    return img


def p9_highlight(v):
    img, d = canvas("Card Statement - Transaction Review", "Statement period: 01/10/2026 - 31/10/2026")
    d.text((40, 115), "Legend: highlighted rows are disputed by the cardholder.", font=FS, fill=INK)
    tx = [("TX-1041", "Grocery Mart", "2,340"), ("TX-1042", "Fuel Station 21", "3,100"),
          ("TX-1043", "Online Electronics", "18,999"), ("TX-1044", "Cafe Aroma", "460"),
          ("TX-1045", "Airline Tickets", "12,750")]
    hl = {"A": 1, "B": 3}[v]
    for i, (t, m, a) in enumerate(tx):
        y = 170 + i * 56
        if i == hl:
            d.rectangle((34, y - 8, W - 40, y + 36), fill=(255, 236, 120))
        d.text((40, y), t, font=F, fill=INK); d.text((220, y), m, font=F, fill=INK)
        d.text((820, y), a, font=F, fill=INK)
    return img


def p10_chart(v):
    img, d = canvas("Quarterly Review - Revenue by Region (INR Cr)")
    vals = {"A": [42, 57, 38, 50], "B": [42, 38, 57, 50]}[v]
    regs = ["North", "South", "East", "West"]
    x0, y0, hmax = 140, 620, 440
    d.line((x0, y0, x0, y0 - hmax - 10), fill=INK, width=2)
    d.line((x0, y0, 1000, y0), fill=INK, width=2)
    for t in range(0, 70, 10):
        y = y0 - t / 60 * hmax
        d.line((x0 - 8, y, x0, y), fill=INK, width=2)
        d.text((x0 - 50, y - 12), str(t), font=FS, fill=INK)
    for i, (r, val) in enumerate(zip(regs, vals)):
        x = x0 + 60 + i * 200
        d.rectangle((x, y0 - val / 60 * hmax, x + 110, y0), fill=(70, 110, 170))
        d.text((x + 20, y0 + 12), r, font=F, fill=INK)
    return img


PAIRS = [
    ("P1", "C1 mark", "R1 read", p1_tobacco, ("Yes", "No"),
     "Has the applicant used tobacco in the last 12 months? Answer Yes or No."),
    ("P2", "C1 mark", "R2 bind(set)", p2_coverage, ("A", "B"),
     "List every optional benefit the employee has opted into."),
    ("P3", "C1 mark", "R4 rule", p3_consent, ("A", "B"),
     "Following the form's instructions, has the applicant consented to data sharing with partner institutions? Answer Yes or No."),
    ("P4", "C2 edit", "R3 aggregate", p4_strike, ("A", "B"),
     "What is the total payable amount in INR, following the note on the bill?"),
    ("P5", "C2 edit", "R4 rule", p5_overwrite, ("A", "B"),
     "What is the current sum insured in INR?"),
    ("P6", "C3 overlay", "R2 bind", p6_stamp, ("A", "B"),
     "Which line item number has been cancelled?"),
    ("P7", "C3 overlay", "R1 read", p7_signature, ("A", "B"),
     "Has the claimant signed the declaration? Answer Yes or No."),
    ("P8", "C4 binding", "R2 bind", p8_binding, ("A", "B"),
     "Which medical condition is ticked?"),
    ("P9", "C4 encoding", "R2 bind", p9_highlight, ("A", "B"),
     "Which transaction ID is disputed?"),
    ("P10", "C5 quantity", "R1 read", p10_chart, ("A", "B"),
     "Which region had the highest revenue?"),
]

ANSWERS = {
    "P1": ("Yes", "No"),
    "P2": ("Hospitalisation, Dental, Maternity", "Hospitalisation, Vision, Maternity"),
    "P3": ("Yes", "No"),
    "P4": (str(1500 + 3200 + 940), str(1500 + 7800 + 940)),
    "P5": ("41900", "48200"),
    "P6": ("1", "3"),
    "P7": ("Yes", "No"),
    "P8": ("Diabetes", "Thyroid"),
    "P9": ("TX-1042", "TX-1044"),
    "P10": ("South", "East"),
}


# ----------------------------------------------------------------------------- degrade / ocr / oracle
def fax(img, seed):
    rng = np.random.default_rng(seed)
    g = img.convert("L").rotate(0.7, fillcolor=255, resample=Image.BILINEAR)
    g = g.resize((W // 2, H // 2), Image.BILINEAR).resize((W, H), Image.NEAREST)
    a = np.asarray(g, dtype=np.float32) + rng.normal(0, 18, (H, W))
    a = np.where(a > 150, 255, 0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=40)
    return Image.open(io.BytesIO(buf.getvalue())).convert("L")


def ocr(img):
    raw = pytesseract.image_to_string(img, config="--psm 6")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9,.\-: ]", " ", raw.lower())).strip()


def _absdiff(a, b):
    A = np.asarray(a.convert("RGB"), dtype=np.int16); B = np.asarray(b.convert("RGB"), dtype=np.int16)
    return np.abs(A - B).max(axis=2)  # colour-aware: a yellow highlight must count


def diff_bbox(a, b, thr=40, pad=12):
    ys, xs = np.where(_absdiff(a, b) > thr)
    if len(xs) == 0:
        return None
    return (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, W), min(ys.max() + pad, H))


def evidence(a, b, bb, thr=40):
    """% of pixels inside the cue bbox that differ between twins."""
    x0, y0, x1, y1 = bb
    return float((_absdiff(a, b)[y0:y1, x0:x1] > thr).mean() * 100)


def main():
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    (OUT / "blind").mkdir(parents=True, exist_ok=True)
    report, blind, ocr_texts = [], [], []
    for pid, ch, rs, fn, (va, vb), q in PAIRS:
        imgs = {"A": fn(va), "B": fn(vb)}
        res = {"pair": pid, "channel": ch, "reasoning": rs}
        bb = diff_bbox(imgs["A"], imgs["B"])
        for lvl in ("clean", "fax"):
            cur = imgs if lvl == "clean" else {k: fax(v, seed=hash(pid) % 2**32) for k, v in imgs.items()}
            for k, im in cur.items():
                im.save(OUT / "pairs" / f"{pid}_{k}_{lvl}.png")
                blind.append({"pid": pid, "twin": k, "level": lvl, "question": q,
                              "answer": ANSWERS[pid][0 if k == "A" else 1], "img": im})
            ta, tb = ocr(cur["A"]), ocr(cur["B"])
            for k, t in (("A", ta), ("B", tb)):
                ocr_texts.append({"pid": pid, "twin": k, "level": lvl, "question": q, "ocr": t,
                                  "answer": ANSWERS[pid][0 if k == "A" else 1]})
            res[f"{lvl}_text_equal"] = ta == tb
            res[f"{lvl}_text_sim"] = round(difflib.SequenceMatcher(None, ta, tb).ratio(), 4)
            if ta != tb:
                sm = difflib.SequenceMatcher(None, ta, tb)
                res[f"{lvl}_diff"] = [(ta[i1:i2], tb[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"][:4]
            res[f"{lvl}_evidence"] = round(evidence(cur["A"], cur["B"], bb), 2) if bb else 0.0
        report.append(res)

    rng = random.Random(42)
    rng.shuffle(blind)
    private = []
    questions = []
    for i, item in enumerate(blind):
        name = f"img_{i:02d}.png"
        item["img"].save(OUT / "blind" / name)
        questions.append({"image": name, "question": item["question"]})
        private.append({"image": name, **{k: v for k, v in item.items() if k != "img"}})
    (OUT / "blind" / "questions.json").write_text(json.dumps(questions, indent=1))
    (OUT / "answers_private.json").write_text(json.dumps(private, indent=1))
    (OUT / "ocr_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    rng.shuffle(ocr_texts)
    for i, t in enumerate(ocr_texts):
        t["id"] = f"t{i:02d}"
    (OUT / "ocr_texts_private.json").write_text(json.dumps(ocr_texts, indent=1))
    (OUT / "ocr_leak_questions.json").write_text(json.dumps(
        [{"id": t["id"], "ocr_text": t["ocr"], "question": t["question"]} for t in ocr_texts], indent=1))

    print(f"{'pair':5} {'channel':12} {'clean=':7} {'sim':6} {'fax=':6} {'sim':6} {'evid_c':7} {'evid_f':7}")
    for r in report:
        print(f"{r['pair']:5} {r['channel']:12} {str(r['clean_text_equal']):7} {r['clean_text_sim']:<6} "
              f"{str(r['fax_text_equal']):6} {r['fax_text_sim']:<6} {r['clean_evidence']:<7} {r['fax_evidence']:<7}")
        for lvl in ("clean", "fax"):
            if f"{lvl}_diff" in r:
                print(f"      {lvl} diff: {r[f'{lvl}_diff']}")


if __name__ == "__main__":
    main()
