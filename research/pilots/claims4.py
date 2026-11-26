"""
Check 4: claim files that mimic the real Indian claim-paperwork LAYOUT (studied from public
IRDAI-standard Claim Form Part A/Part B copies and the TPA "standard format for provider bills").
All names are fictional, and every page carries a "synthetic specimen" footer so the output cannot
be passed off as a genuine claim.

File = 6 pages (A4 @ 200 dpi):
  p1  Claim Form Part A, sections A-D: block-letter handwriting in box grids, inline tick options
  p2  Part A contd.: claim amount, documents checklist, declaration + signature
  p3  Part B (hospital): dashed grid, Network / Non Network, admission type, ICD table, seal
  p4  Summary bill on hospital letterhead: 9 standard heads (codes 100000-900000)
  p5+ Detailed break-up: Sl No | Date | Code | Particulars | Rate | Nos | Amount, with returns,
      and TPA review marks (strike, NON-PAYABLE stamp, handwritten NME, 'valid' reinstatement,
      underline decoy)

Family = fixed printed content + fixed handwritten fill-ins. Variant = ticks, corrections,
signature, TPA marks. Rules live in the QUESTION (as a TPA processor would apply them), not on the page.

Usage: python claims4.py [--families 3 --variants 4 --out out4]
"""
import argparse, json, random, zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from claims3 import scan, survival
from capture import Phone

HERE = Path(__file__).parent
FONTS = Path(r"C:\Windows\Fonts")
PW, PH = 1654, 2339
L, R = 120, 1534
INK, PEN, BLK_PEN, RED = (25, 25, 25), (28, 48, 150), (40, 40, 55), (200, 30, 30)
BAR, SIDE, GRID, PH_GREY = (226, 72, 40), (70, 110, 200), (140, 140, 140), (175, 175, 175)
TEAL = (0, 120, 110)


def ft(n, s): return ImageFont.truetype(str(FONTS / n), s)


F, FB, FS, FXS = ft("arial.ttf", 25), ft("arialbd.ttf", 26), ft("arial.ttf", 21), ft("arial.ttf", 17)
FT = ft("arialbd.ttf", 30)
HAND = ft("Inkfree.ttf", 34)
HAND_S = ft("Inkfree.ttf", 28)

INSURER = "NIRMAL GENERAL INSURANCE"            # fictional
HOSPITALS = [("SAHYADRI CARE HOSPITAL", "Plot 14, MIDC Road, Pune 411019"),
             ("GODAVARI MULTISPECIALITY HOSPITAL", "22 Station Road, Nashik 422001"),
             ("KAVERI LIFELINE HOSPITAL", "8 Ring Road, Mysuru 570023")]
PATIENTS = [("RAJESH KULKARNI", "M", 46), ("ANITA DESHMUKH", "F", 39), ("FARHAN SHAIKH", "M", 52),
            ("MEERA NAIR", "F", 61)]
DOCTORS = ["DR. S. PATIL", "DR. A. RAO", "DR. N. JOSHI"]
FOOTER = "SYNTHETIC SPECIMEN generated for AI evaluation - not a valid insurance document"

# detailed-bill catalogue: (code, particulars, rate range, units range)
BILL_CAT = {
    1: [("101001", "Semi-private room charges", (2800, 4500), (4, 4)), ("102001", "Nursing charges", (600, 1200), (4, 4)),
        ("103001", "RMO charges", (400, 900), (4, 4))],
    2: [("201001", "ICU bed charges", (7000, 12000), (1, 2)), ("202001", "Ventilator / monitor charges", (1500, 3500), (1, 2))],
    3: [("301001", "OT charges - major", (12000, 22000), (1, 1)), ("302001", "Anaesthesia gases & OT consumables", (2500, 6000), (1, 1))],
    4: [("401001", "Inj. Ceftriaxone 1g", (90, 160), (4, 8)), ("401002", "Inj. Pantoprazole 40mg", (60, 110), (4, 8)),
        ("401003", "Paracetamol infusion 100ml", (120, 220), (3, 6)), ("401004", "Inj. Ondansetron 4mg", (30, 70), (4, 8)),
        ("401005", "Normal saline 500ml", (45, 90), (6, 12)), ("401006", "Ringer lactate 500ml", (50, 95), (4, 10)),
        ("401007", "Inj. Enoxaparin 40mg", (420, 650), (3, 6)), ("401008", "Tab. Amoxiclav 625", (25, 45), (10, 14)),
        ("402001", "Surgical gloves (pair)", (25, 60), (10, 30)), ("402002", "Face masks", (8, 25), (10, 40)),
        ("402003", "Syringes 5ml", (8, 20), (10, 30)), ("402004", "IV cannula 20G", (90, 180), (2, 4)),
        ("402005", "Sutures - vicryl", (450, 900), (1, 3)), ("402006", "Crepe bandage", (90, 180), (2, 4))],
    5: [("501001", "Surgeon fee", (18000, 40000), (1, 1)), ("502001", "Anaesthetist fee", (6000, 14000), (1, 1)),
        ("503001", "Consultant visit", (800, 1500), (3, 6)), ("504001", "Physiotherapy session", (500, 900), (2, 4))],
    6: [("601001", "CBC", (300, 600), (1, 3)), ("601002", "Liver function test", (700, 1300), (1, 2)),
        ("601003", "Kidney function test", (650, 1200), (1, 2)), ("602001", "X-ray chest PA", (450, 800), (1, 1)),
        ("602002", "MRI lumbar spine", (6500, 10000), (1, 1)), ("603001", "ECG", (250, 500), (1, 2))],
    7: [("701001", "Ambulance - pickup", (1500, 3500), (1, 1))],
    8: [("801001", "Admission kit", (500, 1200), (1, 1)), ("802001", "Attendant food", (250, 450), (3, 6)),
        ("803001", "Toiletries kit", (200, 500), (1, 1)), ("804001", "Medical records charges", (150, 400), (1, 1))],
}
HEADS = ["Room & Nursing Charges", "ICU Charges", "OT Charges", "Medicine & Consumables", "Professional Fees",
         "Investigation Charges", "Ambulance Charges", "Miscellaneous Charges", "Package Charges"]
ROOM_OPTS = ["Day care", "Single occupancy", "Twin sharing", "3 or more beds per room"]
DOCS = ["Claim form duly signed", "Hospital Main Bill", "Hospital Break-up Bill", "Hospital Discharge Summary",
        "Investigation Reports", "Pharmacy Bill", "Copy of the claim intimation", "Doctor's Prescriptions"]


# ----------------------------------------------------------------------------- spec
@dataclass
class Family:
    fid: str
    patient: tuple
    hospital: tuple
    doctor: str
    policy_no: str
    doa: str
    dod: str
    lines: list          # [(sl, date, code, particulars, rate, nos, amount)]


@dataclass
class Variant:
    fam: Family
    vid: str
    ticks: dict          # field -> (value, corrected_from or None)
    signed: bool
    docs: set
    marks: dict = field(default_factory=dict)    # sl -> strike|stamp|nme|valid|underline


def make_family(fid, rng):
    pat, hosp, doc = rng.choice(PATIENTS), rng.choice(HOSPITALS), rng.choice(DOCTORS)
    d0 = rng.randint(3, 20)
    dates = [f"{d0 + k:02d}/10/26" for k in range(4)]
    lines, sl = [], 0
    for head, items in BILL_CAT.items():
        k = len(items) if head in (1, 3, 7) else max(1, int(len(items) * rng.uniform(0.6, 1.0)))
        for code, part, (rlo, rhi), (nlo, nhi) in rng.sample(items, k):
            rate = rng.randrange(rlo, rhi + 1, 5) if rhi > 100 else rng.randint(rlo, rhi)
            # pharmacy issues are billed per day, like real break-ups: same drug on several dates
            issue_days = sorted(rng.sample(range(4), rng.randint(1, 3))) if head == 4 else [0 if head == 1 else rng.randint(0, 3)]
            for dd in issue_days:
                sl += 1
                nos = max(1, rng.randint(nlo, nhi) // len(issue_days))
                lines.append([sl, dates[dd], code, part, rate, nos, rate * nos])
            if head == 4 and rng.random() < 0.18:          # pharmacy return line (negative qty)
                sl += 1
                lines.append([sl, dates[3], code, part + " - return", rate, -1, -rate])
    return Family(fid, pat, hosp, doc, f"{rng.randint(1000, 9999)}/{rng.randint(100000, 999999)}/00/{rng.randint(10, 99)}",
                  dates[0], f"{d0 + 4:02d}/10/26", lines)


def make_variant(fam, vid, rng):
    def tk(opts, p=None):
        val = rng.choices(opts, weights=p)[0] if p else rng.choice(opts)
        corr = rng.choice([o for o in opts if o != val]) if rng.random() < 0.35 else None
        return (val, corr)
    cause = rng.choice(["Injury", "Illness", "Illness"])
    t = {"other_ins": tk(["Yes", "No"], [1, 3]), "hosp_before": tk(["Yes", "No"], [1, 3]),
         "room": tk(ROOM_OPTS[1:]), "cause": (cause, rng.choice(["Illness", "Maternity"]) if cause == "Injury" and rng.random() < .3 else None),
         "injury_cause": tk(["Self-inflicted", "Road Traffic Accident", "Substance Abuse"], [1, 4, 1]) if cause == "Injury" else (None, None),
         "fir": tk(["Yes", "No"]), "hosp_type": tk(["Network", "Non Network"], [3, 2])}
    v = Variant(fam, vid, t, signed=rng.random() < 0.75, docs=set(rng.sample(DOCS, rng.randint(4, 7))))
    n = len(fam.lines)
    cand = [i for i in range(n) if fam.lines[i][6] > 0]
    picks = rng.sample(cand, 9)
    for i, kind in zip(picks, ["strike", "strike", "stamp", "stamp", "nme", "nme", "valid", "underline", "underline"]):
        v.marks[fam.lines[i][0]] = kind
    return v


def solve(v):
    dis = sorted(sl for sl, k in v.marks.items() if k in ("strike", "stamp", "nme"))
    total = sum(l[6] for l in v.fam.lines if l[0] not in dis)
    t = v.ticks
    rta = t["cause"][0] == "Injury" and t["injury_cause"][0] == "Road Traffic Accident"
    cashless = t["hosp_type"][0] == "Network" and v.signed and (not rta or t["fir"][0] == "Yes")
    return {"total": str(total), "disallowed": ",".join(map(str, dis)), "cashless": "Yes" if cashless else "No",
            "room": t["room"][0], "doa": v.fam.doa}


RULES = ("TPA review conventions: on the detailed bill, a struck-through line, a line stamped NON-PAYABLE, or a line "
         "annotated 'NME' is disallowed; a struck-through line initialled 'valid' is reinstated; underlining has no "
         "effect. Return lines (negative quantity) are part of the bill.")
QUESTIONS = [
    ("total", "R3 aggregate, multi-page", "number", RULES + " What is the total admissible amount in INR?"),
    ("disallowed", "R2 bind(set), multi-page", "set", RULES + " List the Sl No of every disallowed line."),
    ("cashless", "R4 multi-hop, cross-form", "bool",
     "Cashless processing is allowed only if ALL hold: (1) Part B marks the hospital as Network; (2) the insured has "
     "signed the declaration in Part A; (3) if Part A says the hospitalisation is due to injury caused by a Road Traffic "
     "Accident, then 'MLC Report & Police FIR attached' is ticked Yes. A box that has been scribbled over is cancelled. "
     "Is this claim eligible for cashless processing? Answer Yes or No."),
    ("room", "R1 read (corrected tick)", "text",
     "According to Part A, which room category was occupied? A box that has been scribbled over is cancelled. "
     "Answer with the option label exactly."),
    ("doa", "R1 read (handwritten boxes)", "text", "What date of admission is written in Part A? Answer as DD/MM/YY."),
]


# ----------------------------------------------------------------------------- drawing primitives
class Pg:
    def __init__(self, pno, npages):
        self.img = Image.new("RGB", (PW, PH), "white")
        self.d = ImageDraw.Draw(self.img)
        self.rng = None
        self.boxes = []
        self.d.text((L, PH - 95), FOOTER, font=FXS, fill=(110, 110, 110))
        self.d.text((L, PH - 70), f"Page {pno} of {npages}", font=FS, fill=INK)

    def t(self, xy, s, f=F, fill=INK, anchor="la"):
        self.d.text(xy, s, font=f, fill=fill, anchor=anchor)

    def hand(self, x, y, s, f=HAND, fill=PEN):
        for ch in s:                                   # per-glyph jitter = handwritten feel
            self.d.text((x, y + self.rng.uniform(-3, 3)), ch, font=f, fill=fill)
            x += self.d.textlength(ch, font=f) + self.rng.uniform(0, 3)
        return x

    def line_field(self, x0, x1, y):
        self.d.line((x0, y, x1, y), fill=GRID, width=1)

    def box_grid(self, x, y, labels, value=None, w=34, h=40):
        for i, lab in enumerate(labels):
            bx = x + i * (w + 4) + (14 if i and i % 2 == 0 else 0)
            self.d.rectangle((bx, y, bx + w, y + h), outline=GRID, width=2)
            if value and i < len(value):
                self.hand(bx + 6, y + 1, value[i])
            else:
                self.t((bx + w // 2, y + h // 2), lab, FS, PH_GREY, "mm")
        return x + len(labels) * (w + 4) + 30

    def checkbox_opts(self, x, y, opts, tick=None, gap=46, s=24):
        """tick=(value, corrected_from). Returns {opt: bbox}."""
        bbs = {}
        for o in opts:
            self.d.rectangle((x, y + 2, x + s, y + 2 + s), outline=INK, width=2)
            bbs[o] = (x - 10, y - 12, x + s + 12, y + s + 14)
            self.t((x + s + 10, y), o, F)
            x += s + 10 + self.d.textlength(o, font=F) + gap
        if tick and tick[0]:
            val, corr = tick
            self.tick(bbs[val])
            if corr:
                self.tick(bbs[corr]); self.scribble(bbs[corr])
        return bbs

    def tick(self, bb):
        x, y = bb[0] + 10, bb[1] + 14
        j = lambda: self.rng.uniform(-2.5, 2.5)
        self.d.line((x + 4 + j(), y + 13 + j(), x + 10, y + 22 + j()), fill=PEN, width=4)
        self.d.line((x + 10, y + 22 + j(), x + 30 + j(), y - 6 + j()), fill=PEN, width=4)
        self.boxes.append(bb)

    def scribble(self, bb):
        x0, y0, x1, y1 = bb
        self.d.line([(x0 + self.rng.uniform(0, x1 - x0), (y1 if i % 2 else y0) + self.rng.uniform(-3, 3)) for i in range(16)],
                    fill=PEN, width=3)
        self.boxes.append(bb)

    def signature(self, x, y):
        self.d.line([(x + i * 10, y + 16 * np.sin(i * 1.3 + 0.4) + self.rng.uniform(-5, 5)) for i in range(32)], fill=PEN, width=4)
        self.boxes.append((x - 5, y - 30, x + 330, y + 30))

    def section(self, y, letter, title, height):
        self.d.rectangle((L, y, L + 44, y + height), fill=SIDE)
        lab = Image.new("RGBA", (height, 44), (0, 0, 0, 0))
        ImageDraw.Draw(lab).text((height // 2, 22), f"SECTION {letter}", font=FS, fill="white", anchor="mm")
        lab = lab.rotate(90, expand=True)
        self.img.paste(lab, (L, y), lab)
        self.d.rectangle((L + 44, y, R, y + 40), fill=BAR)
        self.t((L + 60, y + 20), title, FB, "white", "lm")
        self.d.rectangle((L, y, R, y + height), outline=GRID, width=2)
        return y + 56

    def round_seal(self, cx, cy, name, colour=(90, 60, 160)):
        s = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
        sd = ImageDraw.Draw(s)
        c = colour + (170,)
        sd.ellipse((10, 10, 290, 290), outline=c, width=5); sd.ellipse((48, 48, 252, 252), outline=c, width=3)
        f = ft("arialbd.ttf", 22)
        for i, ch in enumerate(name[:30]):
            ang = np.deg2rad(200 + i * (140 / max(len(name[:30]) - 1, 1)))
            g = Image.new("RGBA", (30, 30), (0, 0, 0, 0))
            ImageDraw.Draw(g).text((15, 15), ch, font=f, fill=c, anchor="mm")
            g = g.rotate(-np.rad2deg(ang) - 90)
            s.paste(g, (int(150 + 120 * np.cos(ang)) - 15, int(150 + 120 * np.sin(ang)) - 15), g)
        sd.text((150, 150), "SEAL", font=ft("arialbd.ttf", 34), fill=c, anchor="mm")
        s = s.rotate(self.rng.uniform(-20, 20), resample=Image.BICUBIC)
        self.img.paste(s, (cx - 150, cy - 150), s)


# ----------------------------------------------------------------------------- pages
def render(v, with_marks=True):
    fam = v.fam
    rng = random.Random(zlib.crc32(f"{fam.fid}/{v.vid}".encode()))
    hrng = random.Random(zlib.crc32(fam.fid.encode()))            # family-fixed handwriting jitter
    rows_pp = 30
    nbill = (len(fam.lines) + rows_pp - 1) // rows_pp
    npages = 4 + nbill
    T = v.ticks if with_marks else {k: (None, None) for k in v.ticks}
    pages, allboxes = [], []

    def new(pno):
        p = Pg(pno, npages); p.rng = hrng
        return p

    # ---- p1 Part A
    p = new(1)
    p.t((R, 70), INSURER, ft("arialbd.ttf", 34), TEAL, "ra")
    p.t((PW // 2, 160), "CLAIM FORM - PART A", FB, anchor="ma")
    p.t((PW // 2, 195), "TO BE FILLED BY THE INSURED (in block letters)", F, anchor="ma")
    p.t((PW // 2, 228), "(The issue of this Form is not to be taken as an admission of liability)", FS, anchor="ma")
    y = p.section(270, "A", "DETAILS OF PRIMARY INSURED", 330)
    name, sex, age = fam.patient
    for lab, val in (("a)  Policy No.", fam.policy_no), ("b)  SL No./Certificate No.", fam.policy_no[-6:]),
                     ("c)  Company/TPA Id No.", f"TPA{fam.policy_no[:4]}"), ("d)  Name", name),
                     ("e)  Address", f"{rng.randint(2, 99)} SHIVAJI NAGAR, {fam.hospital[1].split(',')[-1].strip().upper()}")):
        p.t((L + 70, y), lab); p.line_field(L + 480, R - 40, y + 34); p.hand(L + 490, y - 4, val)
        y += 52
    y = p.section(620, "B", "DETAILS OF INSURANCE HISTORY", 250)
    p.t((L + 70, y), "a)  Currently covered by any other Mediclaim/Health Insurance :")
    p.rng = rng; p.checkbox_opts(1180, y, ["Yes", "No"], T["other_ins"]); p.rng = hrng
    y += 60
    p.t((L + 70, y), "b)  Date of commencement of first Insurance without break :")
    p.box_grid(1080, y - 6, list("DDMMYY"), "010421")
    y += 66
    p.t((L + 70, y), "d)  Hospitalised in the last four years since inception of the contract?")
    p.rng = rng; p.checkbox_opts(1180, y + 34, ["Yes", "No"], T["hosp_before"]); p.rng = hrng
    y = p.section(890, "C", "DETAILS OF INSURED PERSON HOSPITALISED", 210)
    p.t((L + 70, y), "a)  Name :"); p.line_field(L + 230, 1000, y + 34); p.hand(L + 240, y - 4, name)
    p.t((1030, y), "b)  Gender :"); p.checkbox_opts(1190, y, ["Male", "Female"], ("Male" if sex == "M" else "Female", None), gap=28)
    y += 62
    p.t((L + 70, y), "c)  Age :  Years"); p.box_grid(L + 290, y - 6, list("YY"), f"{age:02d}")
    p.t((L + 520, y), "e)  Relation with Primary Insured :"); p.checkbox_opts(L + 950, y, ["Self", "Spouse", "Child"], ("Self", None), gap=26)
    y = p.section(1120, "D", "DETAILS OF HOSPITALISATION", 640)
    p.t((L + 70, y), "a)  Name of Hospital where admitted :"); p.line_field(L + 560, R - 40, y + 34)
    p.hand(L + 570, y - 4, fam.hospital[0], HAND_S)
    y += 62
    p.t((L + 70, y), "b)  Room Category Occupied :")
    p.rng = rng; rb = p.checkbox_opts(L + 470, y, ROOM_OPTS, T["room"], gap=22)
    y += 66
    p.t((L + 70, y), "c)  Hospitalisation due to :")
    cb = p.checkbox_opts(L + 470, y, ["Injury", "Illness", "Maternity"], T["cause"])
    p.rng = hrng
    y += 66
    p.t((L + 70, y), "e)  Date of Admission :"); p.box_grid(L + 420, y - 6, list("DDMMYY"), fam.doa.replace("/", ""))
    p.t((L + 900, y), "g)  Date of Discharge :"); p.box_grid(L + 1190 - 40, y - 6, list("DDMMYY"), fam.dod.replace("/", ""))
    y += 76
    p.t((L + 70, y), "i)  If injury, give cause :")
    p.rng = rng; p.checkbox_opts(L + 420, y, ["Self-inflicted", "Road Traffic Accident", "Substance Abuse"], T["injury_cause"], gap=30)
    y += 66
    p.t((L + 110, y), "i)  If medico legal :"); p.checkbox_opts(L + 420, y, ["Yes", "No"], None)
    y += 62
    p.t((L + 110, y), "iii) MLC Report & Police FIR attached :")
    p.checkbox_opts(L + 620, y, ["Yes", "No"], T["fir"])
    p.rng = hrng
    y += 66
    p.t((L + 70, y), "j)  System of Medicine :"); p.line_field(L + 420, R - 40, y + 34); p.hand(L + 430, y - 4, "ALLOPATHY")
    pages.append(p); allboxes += [(0, b) for b in p.boxes]

    # ---- p2 Part A contd.
    p = new(2)
    gross = sum(l[6] for l in fam.lines)
    y = p.section(150, "E", "DETAILS OF CLAIM", 640)
    p.t((L + 70, y), "a)  Details of Treatment expenses claimed (in Rupees) :")
    y += 56
    p.t((L + 110, y), "ii)  Hospitalisation Expenses :  Rs."); p.line_field(L + 560, L + 900, y + 34); p.hand(L + 570, y - 4, f"{gross:,}")
    y += 70
    p.t((PW // 2, y), "Claims Documents Submitted - Check List", FB, anchor="ma")
    y += 56
    p.rng = rng
    for i, dname in enumerate(DOCS):
        cx, cy = (L + 80 if i < 4 else L + 760), y + (i % 4) * 58
        bb = (cx - 10, cy - 12, cx + 36, cy + 38)
        p.d.rectangle((cx, cy + 2, cx + 24, cy + 26), outline=INK, width=2)
        p.t((cx + 44, cy), dname)
        if with_marks and dname in v.docs:
            p.tick(bb)
    p.rng = hrng
    y = p.section(830, "H", "DECLARATION BY THE INSURED", 520)
    decl = ["I hereby declare that the information furnished in the claim form is true and correct to the best of my",
            "knowledge and belief. If I have made any false or untrue statement, suppression or concealment of any",
            "material fact with respect to questions asked in relation to this claim, my right to claim reimbursement",
            "shall be forfeited. I also consent and authorise TPA/Insurance Company to seek necessary medical",
            "information/documents from any hospital/Medical Practitioner who has attended on the person against",
            "whom this claim is made."]
    for i, s in enumerate(decl):
        p.t((L + 70, y + i * 36), s, FS)
    y += 300
    p.t((L + 70, y), "Date :"); p.box_grid(L + 160, y - 6, list("DDMMYY"), fam.dod.replace("/", ""))
    p.t((L + 560, y), "Place :"); p.line_field(L + 660, L + 900, y + 34); p.hand(L + 670, y - 4, fam.hospital[1].split()[-2].upper().strip(","))
    p.t((L + 960, y), "Signature of Insured :"); p.line_field(L + 1220, R - 30, y + 40)
    if with_marks and v.signed:
        p.rng = rng; p.signature(L + 1230, y + 14); p.rng = hrng
    pages.append(p); allboxes += [(1, b) for b in p.boxes]

    # ---- p3 Part B
    p = new(3)
    p.t((R, 70), INSURER, ft("arialbd.ttf", 34), TEAL, "ra")
    p.d.rectangle((L, 150, R, 230), fill=(150, 35, 40))
    p.t((PW // 2, 190), "CLAIM FORM - PART B (TO BE FILLED IN BY THE HOSPITAL)", FT, "white", "mm")
    p.t((L, 260), "Please include the original pre-authorization request form in lieu of PART A", FS)

    def dashed_row(y, label, h=56):
        for x in range(L, R, 14):
            p.d.line((x, y + h, x + 7, y + h), fill=GRID, width=1)
        p.d.line((L + 470, y, L + 470, y + h), fill=GRID, width=1)
        p.t((L + 12, y + h // 2), label, F, anchor="lm")
        return y + h

    y = 310
    p.t((L, y), "SECTION A - DETAILS OF HOSPITAL", FB); y += 44
    y = dashed_row(y, "a)  Name of the Hospital"); p.hand(L + 490, y - 50, fam.hospital[0], HAND_S, BLK_PEN)
    y = dashed_row(y, "b)  Hospital ID"); p.hand(L + 490, y - 50, f"HSP-{zlib.crc32(fam.hospital[0].encode()) % 90000 + 10000}", HAND_S, BLK_PEN)
    y = dashed_row(y, "c)  Type of Hospital")
    p.rng = rng; p.checkbox_opts(L + 490, y - 44, ["Network", "Non Network"], T["hosp_type"], gap=40); p.rng = hrng
    y = dashed_row(y, "d)  Name of the treating doctor"); p.hand(L + 490, y - 50, fam.doctor, HAND_S, BLK_PEN)
    y = dashed_row(y, "e)  Qualification"); p.hand(L + 490, y - 50, "MS (ORTHO)", HAND_S, BLK_PEN)
    y += 40
    p.t((L, y), "SECTION B - DETAILS OF PATIENT ADMITTED", FB); y += 44
    y = dashed_row(y, "a)  Name of the patient"); p.hand(L + 490, y - 50, name, HAND_S, BLK_PEN)
    y = dashed_row(y, "b)  IP Registration Number"); p.hand(L + 490, y - 50, f"IP/26/{zlib.crc32(fam.fid.encode()) % 90000 + 10000}", HAND_S, BLK_PEN)
    y = dashed_row(y, "j)  Type of admission")
    p.checkbox_opts(L + 490, y - 44, ["Emergency", "Planned", "Day care", "Maternity"], ("Emergency", None), gap=30)
    y = dashed_row(y, "l)  Status at time of discharge")
    p.checkbox_opts(L + 490, y - 44, ["Discharge to home", "Discharge to another hospital"], ("Discharge to home", None), gap=30)
    y = dashed_row(y, "m)  Total claimed amount"); p.hand(L + 490, y - 50, f"Rs. {gross:,} /-", HAND_S, BLK_PEN)
    y += 40
    p.t((L, y), "SECTION C - DETAILS OF AILMENT DIAGNOSED (PRIMARY)", FB); y += 50
    for code, desc in (("M51.2", "Lumbar disc prolapse"), ("I10", "Essential hypertension")):
        y = dashed_row(y, f"   {code}"); p.hand(L + 490, y - 50, desc.upper(), HAND_S, BLK_PEN)
    p.round_seal(L + 300, y + 260, fam.hospital[0])
    p.t((R - 420, y + 300), "Signature of Hospital Authority", F)
    p.signature(R - 400, y + 250)
    pages.append(p); allboxes += [(2, b) for b in p.boxes if False]

    # ---- p4 summary bill on letterhead
    def letterhead(p, title):
        p.d.rectangle((L, 60, L + 90, 150), fill=(0, 110, 160))
        p.t((L + 45, 105), "+", ft("arialbd.ttf", 70), "white", "mm")
        p.t((L + 115, 62), fam.hospital[0], ft("arialbd.ttf", 38), (0, 90, 140))
        p.t((L + 115, 110), fam.hospital[1] + "   |   Regn No: CE/MH/2019/" + str(zlib.crc32(fam.hospital[0].encode()) % 9000 + 1000), FS)
        p.d.line((L, 170, R, 170), fill=(0, 90, 140), width=4)
        p.t((PW // 2, 200), title, FB, anchor="ma")
        hdr = [("Provider Name", fam.hospital[0].title()), ("Bill Number", f"IPB/{zlib.crc32(fam.fid.encode()) % 900000 + 100000}"),
               ("IP No", f"IP/26/{zlib.crc32(fam.fid.encode()) % 90000 + 10000}"), ("Bill Date", fam.dod),
               ("Patient Name", name.title()), ("Date of admission", fam.doa),
               ("Payer Name", INSURER.title() + " Ltd"), ("Date of Discharge", fam.dod),
               ("PAN Number", "XXXXX0000X"), ("Bed Number", "SP-" + str(zlib.crc32(name.encode()) % 300 + 100))]
        y0 = 250
        for i in range(0, len(hdr), 2):
            yy = y0 + (i // 2) * 46
            for j, (k, val) in enumerate(hdr[i:i + 2]):
                x = L + j * 707
                p.d.rectangle((x, yy, x + 707, yy + 46), outline=GRID, width=1)
                p.d.line((x + 260, yy, x + 260, yy + 46), fill=GRID, width=1)
                p.t((x + 10, yy + 23), k, FS, anchor="lm"); p.t((x + 272, yy + 23), val, FS, anchor="lm")
        return y0 + 5 * 46 + 40

    p = new(4)
    y = letterhead(p, "SUMMARY BILL")
    p.t((L, y), "Billing Summary", FB); y += 44
    cols = [L, L + 110, L + 340, R - 300, R]
    for k, hname in enumerate(["Sl No", "Primary Code", "Particulars", "Amount"]):
        p.d.rectangle((cols[k], y, cols[k + 1], y + 44), outline=GRID, fill=(235, 235, 235))
        p.t(((cols[k] + cols[k + 1]) // 2, y + 22), hname, FB, anchor="mm")
    y += 44
    heads = [sum(l[6] for l in fam.lines if l[2][0] == str(h + 1)) for h in range(9)]
    for h in range(9):
        for k in range(4):
            p.d.rectangle((cols[k], y, cols[k + 1], y + 42), outline=GRID)
        p.t((cols[0] + 55, y + 21), str(h + 1), F, anchor="mm"); p.t((cols[1] + 115, y + 21), f"{h + 1}00000", F, anchor="mm")
        p.t((cols[2] + 12, y + 21), HEADS[h], F, anchor="lm"); p.t((cols[4] - 14, y + 21), f"{heads[h]:,.2f}", F, anchor="rm")
        y += 42
    y += 40
    for k, val in (("Total Bill Amount", f"{gross:,.2f}"), ("Amount paid by member", "0.00"), ("Amount charged to Payer", f"{gross:,.2f}"),
                   ("Discount Amount", "0.00"), ("Amount Payable", f"{gross:,.2f}")):
        p.d.rectangle((R - 640, y, R - 300, y + 42), outline=GRID); p.d.rectangle((R - 300, y, R, y + 42), outline=GRID)
        p.t((R - 628, y + 21), k, FS, anchor="lm"); p.t((R - 14, y + 21), val, F, anchor="rm")
        y += 42
    p.t((L, y + 120), "Patient's Signature", F); p.t((R - 330, y + 120), "Authorised Signatory", F)
    p.signature(L + 10, y + 80)
    p.round_seal(R - 200, y + 20, fam.hospital[0], (0, 90, 140))
    pages.append(p)

    # ---- p5+ detailed break-up with TPA marks
    stamp_img = None
    for b in range(nbill):
        p = new(5 + b)
        y = letterhead(p, "DETAILED BREAKUP - PART I" + (" (contd.)" if b else ""))
        p.t((L, y), "Billing Details", FB); y += 44
        cols = [L, L + 90, L + 250, L + 390, L + 960, L + 1110, L + 1210, R]
        for k, hname in enumerate(["Sl No", "Date", "Code", "Particulars", "Rate", "Nos", "Amount"]):
            p.d.rectangle((cols[k], y, cols[k + 1], y + 42), outline=GRID, fill=(235, 235, 235))
            p.t(((cols[k] + cols[k + 1]) // 2, y + 21), hname, FB, anchor="mm")
        y += 42
        RH = 46
        for sl, date, code, part, rate, nos, amt in fam.lines[b * rows_pp:(b + 1) * rows_pp]:
            for k in range(7):
                p.d.rectangle((cols[k], y, cols[k + 1], y + RH), outline=(200, 200, 200))
            cy = y + RH // 2
            p.t((cols[0] + 45, cy), str(sl), FS, anchor="mm"); p.t((cols[1] + 80, cy), date, FS, anchor="mm")
            p.t((cols[2] + 70, cy), code, FS, anchor="mm"); p.t((cols[3] + 10, cy), part, FS, anchor="lm")
            p.t((cols[5] - 10, cy), f"{rate:,}", FS, anchor="rm"); p.t((cols[6] - 30, cy), str(nos), FS, anchor="rm")
            p.t((cols[7] - 12, cy), f"{amt:,.2f}", FS, anchor="rm")
            kind = v.marks.get(sl) if with_marks else None
            if kind:
                p.rng = rng
                x0 = cols[3] + 6
                if kind in ("strike", "valid"):
                    p.d.line((x0, cy + rng.uniform(-2, 2), cols[7] - 8, cy + rng.uniform(-2, 2)), fill=PEN, width=3)
                    if kind == "valid":          # initials on the SAME row (pilot bug: they drifted a row up)
                        p.hand(cols[3] + 330, y + 4, "valid-RK", HAND_S)
                    p.boxes.append((x0, y, cols[7], y + RH))
                elif kind == "underline":
                    w = p.d.textlength(part, font=FS)
                    p.d.line((x0 + 4, cy + 15, x0 + 4 + w, cy + 16), fill=PEN, width=3)
                    p.boxes.append((x0, cy, x0 + w + 8, cy + 22))
                elif kind == "nme":
                    p.hand(cols[4] + 10, y + 2, "NME", HAND_S)
                    p.boxes.append((cols[4], y, cols[5], y + RH))
                elif kind == "stamp":
                    if stamp_img is None:
                        f = ft("arialbd.ttf", 24)
                        tw = int(p.d.textlength("NON-PAYABLE", font=f))
                        stamp_img = Image.new("RGBA", (tw + 28, 40), (0, 0, 0, 0))
                        sd = ImageDraw.Draw(stamp_img)
                        sd.rectangle((2, 2, tw + 25, 37), outline=RED + (200,), width=3)
                        sd.text((14, 6), "NON-PAYABLE", font=f, fill=RED + (200,))
                    sx, sy = cols[3] + 360, cy - 20
                    p.img.paste(stamp_img, (sx, sy), stamp_img)
                    p.boxes.append((sx, sy, sx + stamp_img.size[0], sy + 40))
                p.rng = hrng
            y += RH
        if b == nbill - 1:
            p.d.rectangle((cols[0], y, cols[7], y + 46), outline=GRID, fill=(245, 245, 245))
            p.t((cols[3] + 10, y + 23), "TOTAL", FB, anchor="lm"); p.t((cols[7] - 12, y + 23), f"{gross:,.2f}", FB, anchor="rm")
        pages.append(p); allboxes += [(4 + b, bb) for bb in p.boxes]
    return pages, allboxes


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=int, default=3)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--out", default="out4")
    ap.add_argument("--capture", choices=["scan", "phone"], default="scan")
    ap.add_argument("--strength", type=float, default=1.0, help="phone capture severity")
    args = ap.parse_args()
    out = HERE / args.out
    (out / "blind").mkdir(parents=True, exist_ok=True)
    master = random.Random(4242)
    order = []
    for f in range(args.families):
        fam = make_family(f"F{f + 1}", random.Random(master.randrange(1 << 30)))
        for _ in range(50):
            vr = random.Random(master.randrange(1 << 30))
            vs = [make_variant(fam, f"v{k + 1}", vr) for k in range(args.variants)]
            if len({solve(v)["cashless"] for v in vs}) == 2:
                break
        order += vs
    random.Random(11).shuffle(order)
    items, report = [], []
    for n, v in enumerate(order, 1):
        tag = f"file{n:02d}"
        ans = solve(v)
        pm, boxes = render(v, True)
        p0, _ = render(v, False)
        names, surv = [], []
        for i, (a, b) in enumerate(zip(pm, p0)):
            live = [bb for pi, bb in boxes if pi == i and survival(a.img, b.img, bb) > 0.5]   # variant marks only
            if args.capture == "scan":
                sa, sb = scan(a.img, n * 101 + i), scan(b.img, n * 101 + i)
                surv += [survival(sa, sb, bb) for bb in live]
            else:
                ph = Phone((PW, PH), n * 101 + i, args.strength)
                sa = ph.photo(a.img)
                ph2 = Phone((PW, PH), n * 101 + i, args.strength)       # identical geometry + noise
                sb = ph2.photo(b.img)
                A, B = np.asarray(sa, np.int16), np.asarray(sb, np.int16)
                diff = np.abs(A - B).max(axis=2) > 35
                for bb in live:
                    m = ph.warp_box_mask(tuple(int(t) for t in bb), (PW, PH))
                    surv.append(float(diff[m].mean() * 100) if m.any() else 0.0)
            nm = f"{tag}_p{i + 1}.jpg"; sa.save(out / "blind" / nm, quality=88); names.append(nm)
        report.append({"file": tag, "family": v.fam.fid, "variant": v.vid, "pages": len(names),
                       "lines": len(v.fam.lines), "min_mark_survival_pct": round(min(surv), 2) if surv else None, "answers": ans})
        for key, rs, typ, q in QUESTIONS:
            items.append({"family": v.fam.fid, "variant": v.vid, "file": tag, "qkey": key, "reasoning": rs, "type": typ,
                          "question": q, "answer": ans[key], "images": names})
        print(f"{tag} {v.fam.fid}/{v.vid} pages={len(names)} lines={len(v.fam.lines)} "
              f"min_surv={report[-1]['min_mark_survival_pct']}% {ans}")
    for i, it in enumerate(items):
        it["id"] = f"q{i:03d}"
    (out / "blind" / "questions.json").write_text(json.dumps(
        [{"id": i["id"], "images": i["images"], "question": i["question"]} for i in items], indent=1))
    (out / "answers_private.json").write_text(json.dumps(items, indent=1))
    (out / "render_report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(order)} files, {len(items)} questions")


if __name__ == "__main__":
    main()
