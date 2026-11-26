"""Page templates for a claim file, mimicking the public IRDAI-standard Claim Form Part A/B layout and the
TPA standard provider-bill format (summary bill + detailed break-up). All entities are fictional and every page
carries a SYNTHETIC SPECIMEN footer.

Each Page keeps three layers:
  printed      RGB image: everything a printer/form produced (identical across a family's variants)
  family_ink   pen work that is the same in every variant (patient's filled-in details, hospital seal...)
  variant_ink  the marks that decide answers (ticks + corrections, signatures, TPA bill marks)
plus a registry of semantic targets -> bounding boxes, and the list of drawn marks with their inked bbox.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from subtext.spec.models import (
    CAUSE_OPTS,
    DOCS,
    HEADS,
    HOSP_TYPE_OPTS,
    INJURY_OPTS,
    ROOM_OPTS,
    YES_NO,
    ClaimFile,
    MarkKind,
)
from subtext.spec.sampler import rng_for

from . import ink as I
from .stamps import rect_stamp, round_seal

PW, PH = 1654, 2339  # A4 @ 200 dpi
L, R = 120, 1534
INK_TXT = (25, 25, 25)
GRID, PH_GREY = (140, 140, 140), (212, 212, 212)
BAR, SIDE, TEAL = (226, 72, 40), (70, 110, 200), (0, 120, 110)
FOOTER = "SYNTHETIC SPECIMEN generated for AI evaluation - not a valid insurance document"
ROWS_PER_PAGE = 28
ROW_H = 48


@dataclass
class Page:
    name: str
    printed: Image.Image
    family_ink: I.InkLayer
    variant_ink: I.InkLayer
    targets: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    marks: list[dict] = field(default_factory=list)

    def compose(self, variant: bool = True, family: bool = True) -> Image.Image:
        """Composite selected ink layers onto the printed page. Gates diff e.g. (True, True) vs (False, True)
        to isolate variant marks, or (False, True) vs (False, False) to isolate pre-filled handwriting."""
        img = self.family_ink.composite_onto(self.printed) if family else self.printed.copy()
        return self.variant_ink.composite_onto(img) if variant else img


class Ctx:
    """Drawing context for one page: printed text helpers + ink helpers that register marks."""

    def __init__(self, name: str, pno: int, npages: int, hand_rng: random.Random, mark_rng: random.Random):
        self.page = Page(name, Image.new("RGB", (PW, PH), "white"), I.InkLayer((PW, PH)), I.InkLayer((PW, PH)))
        self.d = ImageDraw.Draw(self.page.printed)
        self.hr, self.mr = hand_rng, mark_rng
        self.t((L, PH - 95), FOOTER, I.font("sans", 17), (110, 110, 110))
        self.t((L, PH - 70), f"Page {pno} of {npages}", I.font("sans", 21))

    # ---- printed
    def t(self, xy, s, f=None, fill=INK_TXT, anchor="la"):
        self.d.text(xy, s, font=f or I.font("sans", 25), fill=fill, anchor=anchor)

    def tw(self, s, f=None) -> float:
        return self.d.textlength(s, font=f or I.font("sans", 25))

    def line_field(self, x0, x1, y):
        self.d.line((x0, y, x1, y), fill=GRID, width=1)

    def box(self, x, y, s=26):
        self.d.rectangle((x, y, x + s, y + s), outline=INK_TXT, width=2)
        return (x, y, x + s, y + s)

    def section(self, y, letter, title, height):
        self.d.rectangle((L, y, L + 44, y + height), fill=SIDE)
        lab = Image.new("RGBA", (height, 44), (0, 0, 0, 0))
        ImageDraw.Draw(lab).text(
            (height // 2, 22), f"SECTION {letter}", font=I.font("sans", 21), fill="white", anchor="mm"
        )
        lab = lab.rotate(90, expand=True)
        self.page.printed.paste(lab, (L, y), lab)
        self.d.rectangle((L + 44, y, R, y + 40), fill=BAR)
        self.t((L + 60, y + 20), title, I.font("sans_bold", 26), "white", "lm")
        self.d.rectangle((L, y, R, y + height), outline=GRID, width=2)
        return y + 56

    def options(self, key, x, y, opts, gap=44) -> dict[str, tuple]:
        """Printed tick boxes; registers targets form:<key>:<opt>."""
        boxes = {}
        f = I.font("sans", 25)
        for o in opts:
            b = self.box(x, y + 2)
            boxes[o] = b
            self.page.targets[f"form:{key}:{o}"] = b
            self.t((x + 36, y), o, f)
            x += 36 + self.tw(o, f) + gap
        return boxes

    def box_grid(self, key, x, y, labels, w=34, h=40):
        boxes = []
        for i, lab in enumerate(labels):
            bx = x + i * (w + 4) + (14 * (i // 2))
            self.d.rectangle((bx, y, bx + w, y + h), outline=GRID, width=2)
            self.t((bx + w // 2, y + h // 2), lab, I.font("sans", 18), PH_GREY, "mm")
            boxes.append((bx, y, bx + w, y + h))
        self.page.targets[key] = (boxes[0][0], y, boxes[-1][2], y + h)
        return boxes

    # ---- ink (family layer = same in all variants; variant layer = decisive marks)
    def hand(self, x, y, text, kind="hand_block", size=34, pen=None, layer="family"):
        lay = self.page.family_ink if layer == "family" else self.page.variant_ink
        return I.handwrite(
            lay, x, y, text, kind, size, pen or I.Pen(I.BLUE_BALLPOINT), self.hr if layer == "family" else self.mr
        )

    def hand_in_boxes(self, boxes, chars, pen=None):
        for b, ch in zip(boxes, chars, strict=False):
            I.handwrite(self.page.family_ink, b[0] + 7, b[1] + 3, ch, "hand_block", 32, pen or I.Pen(), self.hr)

    def mark(self, target, kind, bbox, layer="variant"):
        self.page.marks.append({"target": target, "kind": kind, "bbox": tuple(int(v) for v in bbox), "layer": layer})

    def tick_answer(self, key, boxes, fa, pen, layer="variant"):
        """Tick the chosen option; ticked-then-scribbled for cancelled options."""
        lay = self.page.variant_ink if layer == "variant" else self.page.family_ink
        rng = self.mr if layer == "variant" else self.hr
        if fa is None or fa.value is None:
            return
        self.mark(f"form:{key}:{fa.value}", "tick", I.tick(lay, boxes[fa.value], pen, rng), layer)
        for c in fa.cancelled:
            b = boxes[c]
            bb = I.tick(lay, b, pen, rng)
            bb = I.union(bb, I.scribble(lay, (b[0] - 12, b[1] - 12, b[2] + 14, b[3] + 12), pen, rng))
            self.mark(f"form:{key}:{c}", "scribble_cancel", bb, layer)

    def signature(self, key, box, name, pen, seed, layer="variant"):
        lay = self.page.variant_ink if layer == "variant" else self.page.family_ink
        self.mark(
            key, "signature", I.signature(lay, box, name, pen, seed, self.mr if layer == "variant" else self.hr), layer
        )


# ----------------------------------------------------------------------------- page builders
def _part_a_1(cf: ClaimFile, c: Ctx, pen_ins: I.Pen):
    fam, var = cf.family, cf.variant
    c.t((R, 70), fam.insurer.upper(), I.font("sans_bold", 34), TEAL, "ra")
    c.t((PW // 2, 160), "CLAIM FORM - PART A", I.font("sans_bold", 26), anchor="ma")
    c.t((PW // 2, 195), "TO BE FILLED BY THE INSURED (in block letters)", anchor="ma")
    c.t(
        (PW // 2, 228),
        "(The issue of this Form is not to be taken as an admission of liability)",
        I.font("sans", 21),
        anchor="ma",
    )
    y = c.section(270, "A", "DETAILS OF PRIMARY INSURED", 330)
    name = fam.patient.name.upper()
    rows = [
        ("a)  Policy No.", fam.policy_no),
        ("b)  SL No./Certificate No.", fam.policy_no.split("/")[1]),
        ("c)  Company/TPA Id No.", f"TPA{fam.policy_no[:4]}"),
        ("d)  Name", name),
        (
            "e)  Address",
            f"{(fam.seed % 90) + 10} GANDHI NAGAR, {fam.hospital.city_line.split(',')[-1].strip().upper()}",
        ),
    ]
    for lab, val in rows:
        c.t((L + 70, y), lab)
        c.line_field(L + 480, R - 40, y + 34)
        c.hand(L + 490, y - 4, val, pen=pen_ins)
        y += 52
    y = c.section(620, "B", "DETAILS OF INSURANCE HISTORY", 250)
    c.t((L + 70, y), "a)  Currently covered by any other Mediclaim/Health Insurance :")
    c.tick_answer("other_ins", c.options("other_ins", 1180, y, YES_NO), var.form["other_ins"], pen_ins)
    y += 60
    c.t((L + 70, y), "b)  Date of commencement of first Insurance without break :")
    c.hand_in_boxes(
        c.box_grid("hand:first_ins", 1080, y - 6, list("DDMMYY")), fam.policy_start.strftime("%d%m%y"), pen_ins
    )
    y += 66
    c.t((L + 70, y), "d)  Hospitalised in the last four years since inception of the contract?")
    c.tick_answer("hosp_before", c.options("hosp_before", 1180, y + 34, YES_NO), var.form["hosp_before"], pen_ins)
    y = c.section(890, "C", "DETAILS OF INSURED PERSON HOSPITALISED", 210)
    c.t((L + 70, y), "a)  Name :")
    c.line_field(L + 230, 1000, y + 34)
    c.hand(L + 240, y - 4, name, pen=pen_ins)
    c.t((1030, y), "b)  Gender :")
    from subtext.spec.models import FormAnswer

    c.tick_answer(
        "gender",
        c.options("gender", 1190, y, ["Male", "Female"], gap=28),
        FormAnswer(value="Male" if fam.patient.sex == "M" else "Female"),
        pen_ins,
        layer="family",
    )
    y += 62
    c.t((L + 70, y), "c)  Age :  Years")
    c.hand_in_boxes(c.box_grid("hand:age", L + 290, y - 6, list("YY")), f"{fam.patient.age:02d}", pen_ins)
    c.t((L + 520, y), "e)  Relation with Primary Insured :")
    c.tick_answer(
        "relation",
        c.options("relation", L + 950, y, ["Self", "Spouse", "Child"], gap=26),
        FormAnswer(value="Self"),
        pen_ins,
        layer="family",
    )
    y = c.section(1120, "D", "DETAILS OF HOSPITALISATION", 640)
    c.t((L + 70, y), "a)  Name of Hospital where admitted :")
    c.line_field(L + 560, R - 40, y + 34)
    c.hand(L + 570, y - 4, fam.hospital.name.upper(), size=30, pen=pen_ins)
    y += 62
    c.t((L + 70, y), "b)  Room Category Occupied :")
    c.tick_answer("room", c.options("room", L + 470, y, ROOM_OPTS, gap=20), var.form["room"], pen_ins)
    y += 66
    c.t((L + 70, y), "c)  Hospitalisation due to :")
    c.tick_answer("cause", c.options("cause", L + 470, y, CAUSE_OPTS), var.form["cause"], pen_ins)
    y += 66
    c.t((L + 70, y), "e)  Date of Admission :")
    c.hand_in_boxes(c.box_grid("hand:doa", L + 420, y - 6, list("DDMMYY")), fam.doa.strftime("%d%m%y"), pen_ins)
    c.t((L + 880, y), "g)  Date of Discharge :")
    c.hand_in_boxes(c.box_grid("hand:dod", L + 1140, y - 6, list("DDMMYY")), fam.dod.strftime("%d%m%y"), pen_ins)
    y += 76
    c.t((L + 70, y), "i)  If injury, give cause :")
    c.tick_answer(
        "injury_cause", c.options("injury_cause", L + 420, y, INJURY_OPTS, gap=28), var.form["injury_cause"], pen_ins
    )
    y += 66
    c.t((L + 110, y), "i)  If medico legal :")
    c.options("medico_legal", L + 420, y, YES_NO)
    y += 62
    c.t((L + 110, y), "iii) MLC Report & Police FIR attached :")
    c.tick_answer("fir", c.options("fir", L + 620, y, YES_NO), var.form["fir"], pen_ins)
    y += 66
    c.t((L + 70, y), "j)  System of Medicine :")
    c.line_field(L + 420, R - 40, y + 34)
    c.hand(L + 430, y - 4, "ALLOPATHY", pen=pen_ins)


def _part_a_2(cf: ClaimFile, c: Ctx, pen_ins: I.Pen):
    fam, var = cf.family, cf.variant
    y = c.section(150, "E", "DETAILS OF CLAIM", 640)
    c.t((L + 70, y), "a)  Details of Treatment expenses claimed (in Rupees) :")
    y += 56
    c.t((L + 110, y), "ii)  Hospitalisation Expenses :  Rs.")
    c.line_field(L + 560, L + 900, y + 34)
    bb = c.hand(L + 570, y - 4, f"{fam.claimed:,}", pen=pen_ins)
    c.page.targets["hand:claimed_a"] = bb
    y += 70
    c.t((PW // 2, y), "Claims Documents Submitted - Check List", I.font("sans_bold", 26), anchor="ma")
    y += 56
    for i, dname in enumerate(DOCS):
        cx, cy = (L + 80 if i < 4 else L + 760), y + (i % 4) * 58
        b = c.box(cx, cy + 2)
        c.page.targets[f"form:docs:{dname}"] = b
        c.t((cx + 44, cy), dname)
        if dname in var.docs_ticked:
            c.mark(f"form:docs:{dname}", "tick", I.tick(c.page.variant_ink, b, pen_ins, c.mr))
    y = c.section(830, "H", "DECLARATION BY THE INSURED", 660)
    decl = [
        "I hereby declare that the information furnished in the claim form is true and correct to the best of my",
        "knowledge and belief. If I have made any false or untrue statement, suppression or concealment of any",
        "material fact with respect to questions asked in relation to this claim, my right to claim reimbursement",
        "shall be forfeited. I also consent and authorise TPA/Insurance Company to seek necessary medical",
        "information/documents from any hospital/Medical Practitioner who has attended on the person against",
        "whom this claim is made.",
    ]
    for i, s in enumerate(decl):
        c.t((L + 70, y + i * 36), s, I.font("sans", 21))
    y += 290
    c.t((L + 70, y), "Date :")
    c.hand_in_boxes(c.box_grid("hand:decl_date", L + 160, y - 6, list("DDMMYY")), fam.dod.strftime("%d%m%y"), pen_ins)
    c.t((L + 560, y), "Place :")
    c.line_field(L + 660, L + 900, y + 34)
    c.hand(L + 670, y - 4, fam.hospital.city_line.split(",")[-1].split()[0].upper(), pen=pen_ins)
    sy = y + 110
    for label, x, key, signed, who in (
        ("Signature of Insured", L + 70, "sig:insured", var.insured_signed, fam.patient.name),
        ("Signature of Witness", L + 760, "sig:witness", var.witness_signed, f"witness of {fam.patient.name}"),
    ):
        c.t((x, sy + 120), label)
        c.line_field(x, x + 520, sy + 105)
        c.page.targets[key] = (x, sy, x + 520, sy + 110)
        if signed:
            c.signature(key, (x + 20, sy + 10, x + 420, sy + 100), who, pen_ins, fam.seed)


def _part_b(cf: ClaimFile, c: Ctx, pen_hosp: I.Pen, pen_mark: I.Pen):
    fam, var = cf.family, cf.variant
    c.t((R, 70), fam.insurer.upper(), I.font("sans_bold", 34), TEAL, "ra")
    c.d.rectangle((L, 150, R, 230), fill=(150, 35, 40))
    c.t((PW // 2, 190), "CLAIM FORM - PART B (TO BE FILLED IN BY THE HOSPITAL)", I.font("sans_bold", 30), "white", "mm")
    c.t((L, 260), "Please include the original pre-authorization request form in lieu of PART A", I.font("sans", 21))

    def row(y, label, h=56):
        for x in range(L, R, 14):
            c.d.line((x, y + h, x + 7, y + h), fill=GRID, width=1)
        c.d.line((L + 470, y, L + 470, y + h), fill=GRID, width=1)
        c.t((L + 12, y + h // 2), label, anchor="lm")
        return y + h

    hand = dict(kind="hand_print", size=30, pen=pen_hosp)
    y = 310
    c.t((L, y), "SECTION A - DETAILS OF HOSPITAL", I.font("sans_bold", 26))
    y += 44
    y = row(y, "a)  Name of the Hospital")
    c.hand(L + 490, y - 50, fam.hospital.name.upper(), **hand)
    y = row(y, "b)  Hospital ID")
    c.hand(L + 490, y - 50, fam.hospital.hospital_id, **hand)
    y = row(y, "c)  Type of Hospital")
    c.tick_answer(
        "hosp_type", c.options("hosp_type", L + 490, y - 44, HOSP_TYPE_OPTS, gap=40), var.form["hosp_type"], pen_hosp
    )
    y = row(y, "d)  Name of the treating doctor")
    c.hand(L + 490, y - 50, fam.doctor.upper(), **hand)
    y = row(y, "e)  Qualification")
    c.hand(L + 490, y - 50, "MS (ORTHO)", **hand)
    y += 40
    c.t((L, y), "SECTION B - DETAILS OF PATIENT ADMITTED", I.font("sans_bold", 26))
    y += 44
    from subtext.spec.models import FormAnswer

    y = row(y, "a)  Name of the patient")
    c.hand(L + 490, y - 50, fam.patient.name.upper(), **hand)
    y = row(y, "b)  IP Registration Number")
    c.hand(L + 490, y - 50, fam.ip_no, **hand)
    y = row(y, "j)  Type of admission")
    c.tick_answer(
        "admission",
        c.options("admission", L + 490, y - 44, ["Emergency", "Planned", "Day care", "Maternity"], gap=28),
        FormAnswer(value="Emergency"),
        pen_hosp,
        layer="family",
    )
    y = row(y, "l)  Status at time of discharge")
    c.tick_answer(
        "discharge",
        c.options("discharge", L + 490, y - 44, ["Discharge to home", "Discharge to another hospital"], gap=28),
        FormAnswer(value="Discharge to home"),
        pen_hosp,
        layer="family",
    )
    y = row(y, "m)  Total claimed amount")
    c.page.targets["hand:claimed"] = c.hand(L + 490, y - 50, f"Rs. {fam.claimed:,} /-", **hand)
    y += 40
    c.t((L, y), "SECTION C - DETAILS OF AILMENT DIAGNOSED (PRIMARY)", I.font("sans_bold", 26))
    y += 50
    for code, desc in (("M51.2", "Lumbar disc prolapse"), ("I10", "Essential hypertension")):
        y = row(y, f"   {code}")
        c.hand(L + 490, y - 50, desc.upper(), **hand)
    seal = round_seal(
        fam.hospital.name, fam.hospital.city_line.split(",")[-1].split()[0], ["Authorised", "Signatory"], c.hr
    )
    c.page.family_ink.add_alpha(I.PURPLE_INK, seal, L + 150, y + 110)
    c.t((R - 430, y + 330), "Signature of Hospital Authority")
    c.signature("sig:hospital", (R - 440, y + 220, R - 60, y + 320), fam.doctor, pen_hosp, fam.seed, layer="family")


def _letterhead(cf: ClaimFile, c: Ctx, title: str) -> int:
    fam = cf.family
    c.d.rectangle((L, 60, L + 90, 150), fill=(0, 110, 160))
    c.t((L + 45, 105), "+", I.font("sans_bold", 70), "white", "mm")
    c.t((L + 115, 62), fam.hospital.name.upper(), I.font("sans_bold", 38), (0, 90, 140))
    c.t((L + 115, 110), f"{fam.hospital.city_line}   |   Regn No: {fam.hospital.regn}", I.font("sans", 21))
    c.d.line((L, 170, R, 170), fill=(0, 90, 140), width=4)
    c.t((PW // 2, 200), title, I.font("sans_bold", 26), anchor="ma")
    hdr = [
        ("Provider Name", fam.hospital.name),
        ("Bill Number", fam.bill_no),
        ("IP No", fam.ip_no),
        ("Bill Date", fam.dod.strftime("%d/%m/%y")),
        ("Patient Name", fam.patient.name),
        ("Date of admission", fam.doa.strftime("%d/%m/%y")),
        ("Payer Name", fam.insurer + " Ltd"),
        ("Date of Discharge", fam.dod.strftime("%d/%m/%y")),
        ("PAN Number", "XXXXX0000X"),
        ("Bed Number", f"SP-{100 + fam.seed % 300}"),
    ]
    y0 = 250
    f = I.font("sans", 21)
    for i in range(0, len(hdr), 2):
        yy = y0 + (i // 2) * 46
        for j, (k, val) in enumerate(hdr[i : i + 2]):
            x = L + j * 707
            c.d.rectangle((x, yy, x + 707, yy + 46), outline=GRID, width=1)
            c.d.line((x + 260, yy, x + 260, yy + 46), fill=GRID, width=1)
            c.t((x + 10, yy + 23), k, f, anchor="lm")
            c.t((x + 272, yy + 23), val, f, anchor="lm")
    c.page.targets["printed:doa"] = (L + 707 + 272, y0 + 2 * 46, R, y0 + 3 * 46)
    return y0 + 5 * 46 + 40


def _summary_bill(cf: ClaimFile, c: Ctx, pen_hosp: I.Pen):
    fam = cf.family
    y = _letterhead(cf, c, "SUMMARY BILL")
    c.t((L, y), "Billing Summary", I.font("sans_bold", 26))
    y += 44
    cols = [L, L + 110, L + 340, R - 300, R]
    for k, hname in enumerate(["Sl No", "Primary Code", "Particulars", "Amount"]):
        c.d.rectangle((cols[k], y, cols[k + 1], y + 44), outline=GRID, fill=(235, 235, 235))
        c.t(((cols[k] + cols[k + 1]) // 2, y + 22), hname, I.font("sans_bold", 26), anchor="mm")
    y += 44
    for h in range(9):
        amt = fam.summary_amount(h + 1)
        for k in range(4):
            c.d.rectangle((cols[k], y, cols[k + 1], y + 42), outline=GRID)
        c.t((cols[0] + 55, y + 21), str(h + 1), anchor="mm")
        c.t((cols[1] + 115, y + 21), f"{h + 1}00000", anchor="mm")
        c.t((cols[2] + 12, y + 21), HEADS[h], anchor="lm")
        c.t((cols[4] - 14, y + 21), f"{amt:,.2f}", anchor="rm")
        y += 42
    y += 40
    for k, val in (
        ("Total Bill Amount", fam.gross),
        ("Amount paid by member", 0),
        ("Amount charged to Payer", fam.gross),
        ("Discount Amount", 0),
        ("Amount Payable", fam.gross),
    ):
        c.d.rectangle((R - 640, y, R - 300, y + 42), outline=GRID)
        c.d.rectangle((R - 300, y, R, y + 42), outline=GRID)
        c.t((R - 628, y + 21), k, I.font("sans", 21), anchor="lm")
        c.t((R - 14, y + 21), f"{val:,.2f}", anchor="rm")
        y += 42
    c.t((L, y + 150), "Patient's Signature")
    c.signature(
        "sig:patient_bill", (L + 10, y + 50, L + 380, y + 140), fam.patient.name, I.Pen(), fam.seed + 1, layer="family"
    )
    c.t((R - 330, y + 150), "Authorised Signatory")
    seal = round_seal(fam.hospital.name, "Billing Department", ["Accounts"], c.hr, diameter=260)
    c.page.family_ink.add_alpha(I.ROYAL_BLUE_INK, seal, R - 330, y - 160)
    c.signature(
        "sig:billing", (R - 330, y + 60, R - 40, y + 140), "Accounts Officer", pen_hosp, fam.seed, layer="family"
    )


def _breakup(cf: ClaimFile, c: Ctx, part: int, nparts: int, pen_tpa: I.Pen):
    fam, var = cf.family, cf.variant
    y = _letterhead(cf, c, "DETAILED BREAKUP - PART I" + (" (contd.)" if part else ""))
    c.t((L, y), "Billing Details", I.font("sans_bold", 26))
    y += 44
    cols = [L, L + 90, L + 250, L + 390, L + 960, L + 1110, L + 1210, R]
    for k, hname in enumerate(["Sl No", "Date", "Code", "Particulars", "Rate", "Nos", "Amount"]):
        c.d.rectangle((cols[k], y, cols[k + 1], y + 42), outline=GRID, fill=(235, 235, 235))
        c.t(((cols[k] + cols[k + 1]) // 2, y + 21), hname, I.font("sans_bold", 26), anchor="mm")
    y += 42
    f = I.font("sans", 21)
    for ln in fam.lines[part * ROWS_PER_PAGE : (part + 1) * ROWS_PER_PAGE]:
        for k in range(7):
            c.d.rectangle((cols[k], y, cols[k + 1], y + ROW_H), outline=(200, 200, 200))
        cy = y + ROW_H // 2
        c.page.targets[f"bill:{ln.sl}"] = (L, y, R, y + ROW_H)
        c.t((cols[0] + 45, cy), str(ln.sl), f, anchor="mm")
        c.t((cols[1] + 80, cy), ln.date.strftime("%d/%m/%y"), f, anchor="mm")
        c.t((cols[2] + 70, cy), ln.code, f, anchor="mm")
        c.t((cols[3] + 10, cy), ln.particulars, f, anchor="lm")
        c.t((cols[5] - 10, cy), f"{ln.rate:,}", f, anchor="rm")
        c.t((cols[6] - 30, cy), str(ln.nos), f, anchor="rm")
        c.t((cols[7] - 12, cy), f"{ln.amount:,.2f}", f, anchor="rm")
        for kind in var.bill_marks.get(ln.sl, []):
            _bill_mark(c, kind, ln, y, cy, cols, pen_tpa, var.mark_style.get(ln.sl))
        y += ROW_H
    if part == nparts - 1:
        c.d.rectangle((cols[0], y, cols[7], y + 46), outline=GRID, fill=(245, 245, 245))
        c.t((cols[3] + 10, y + 23), "TOTAL", I.font("sans_bold", 26), anchor="lm")
        c.t((cols[7] - 12, y + 23), f"{fam.gross:,.2f}", I.font("sans_bold", 26), anchor="rm")


PENCIL = I.Pen((78, 78, 86), width=3.2, opacity=0.72)


def _bill_mark(c: Ctx, kind: MarkKind, ln, y, cy, cols, pen, style: str | None = None):
    lay, r = c.page.variant_ink, c.mr
    tgt = f"bill:{ln.sl}"
    part_w = c.tw(ln.particulars, I.font("sans", 21))
    if style == "pencil":
        pen = PENCIL
    if kind in (MarkKind.STRIKE, MarkKind.VALID_REINSTATE):
        x0, x1 = cols[3] + 4, cols[7] - 6
        if style == "partial":  # reviewer's pen stopped short: covers the particulars, not the amount
            x1 = int(x0 + (x1 - x0) * r.uniform(0.3, 0.55))
        bb = I.strike_line(lay, x0, x1, cy + r.uniform(-2, 2), pen, r)
        if kind == MarkKind.VALID_REINSTATE:  # reviewer's initials in the right margin, same row
            # margin note; per-glyph jitter widens handwriting ~25% beyond font metrics, so budget for it
            size = 26
            while size > 16 and I.font("hand_cursive", size).getlength("valid") * 1.3 > PW - R - 16:
                size -= 1
            bb = I.union(bb, I.handwrite(lay, R + 6, y + 6, "valid", "hand_cursive", size, pen, r))
    elif kind == MarkKind.UNDERLINE:
        bb = I.underline(lay, cols[3] + 8, cols[3] + 12 + part_w, cy + 15, pen, r)
    elif kind == MarkKind.NME:
        bb = I.handwrite(lay, L - 95 + r.uniform(0, 8), y + 6, "NME", "hand_block", 30, pen, r)
    elif kind == MarkKind.STAMP_NONPAYABLE:
        a = rect_stamp("NON-PAYABLE", r, size=22)
        if style == "faded":  # under-inked pad
            a = a * r.uniform(0.5, 0.62)
        sx = int(cols[3] + max(part_w + 30, 300) + r.uniform(0, 40))
        sy = int(cy - a.shape[0] / 2 + r.uniform(-2, 2))
        bb = lay.add_alpha(I.RED_INK, a, sx, sy)
    elif kind == MarkKind.CIRCLE_QUERY:
        bb = I.circle_around(lay, (cols[6] + 30, y + 8, cols[7] - 8, y + ROW_H - 8), pen, r)
    elif kind == MarkKind.X_MARGIN:
        bb = I.cross(lay, (R + 30, y + 10, R + 62, y + ROW_H - 10), pen, r)
    else:
        return
    c.mark(tgt, kind.value, bb)


MEMO_ROW = 62
PHARMACIES = ["Shree Sai Medical & General Stores", "Om Pharmacy & Surgicals", "Navjeevan Chemists & Druggists"]


def _pharmacy_memo(cf: ClaimFile, c: Ctx, pen_pharm: I.Pen, pen_tpa: I.Pen):
    """A handwritten chemist's cash memo for medicines bought after discharge (claimed as post-hospitalisation).
    Printed: the memo's pre-printed frame. Family ink: the chemist's handwriting. Variant ink: TPA marks."""
    fam, var = cf.family, cf.variant
    x0, x1, top = L + 60, R - 60, 150
    shop = PHARMACIES[fam.seed % len(PHARMACIES)]
    c.t((L, 90), "Post-hospitalisation expenses: pharmacy bill enclosed", I.font("sans", 21), (90, 90, 90))
    c.d.rectangle((x0, top, x1, top + 1480), outline=(60, 60, 60), width=3, fill=(252, 250, 243))
    c.t(((x0 + x1) // 2, top + 30), "CASH MEMO", I.font("sans_bold", 24), anchor="ma")
    c.t(((x0 + x1) // 2, top + 70), shop.upper(), I.font("sans_bold", 40), (20, 60, 110), anchor="ma")
    c.t(
        ((x0 + x1) // 2, top + 130),
        f"Opp. {fam.hospital.name}, {fam.hospital.city_line.split(',')[-1].strip()}",
        I.font("sans", 22),
        anchor="ma",
    )
    c.t(
        ((x0 + x1) // 2, top + 166),
        f"D.L. No. 20B/{1000 + fam.seed % 9000} 21B/{2000 + fam.seed % 7000}   GSTIN 27XXXXX0000X1Z{fam.seed % 10}",
        I.font("sans", 19),
        anchor="ma",
    )
    y = top + 220
    c.d.line((x0, y, x1, y), fill=(60, 60, 60), width=2)
    f = I.font("sans", 23)
    c.t((x0 + 20, y + 22), "No.", f)
    c.t((x1 - 360, y + 22), "Date", f)
    c.t((x0 + 20, y + 82), "Patient", f)
    c.t((x1 - 520, y + 82), "Dr.", f)
    for a, b, yy in (
        (x0 + 80, x0 + 360, y + 52),
        (x1 - 290, x1 - 30, y + 52),
        (x0 + 120, x1 - 560, y + 112),
        (x1 - 470, x1 - 30, y + 112),
    ):
        c.line_field(a, b, yy)
    c.hand(x0 + 95, y + 14, str(400 + fam.seed % 600), "hand_print", 30, pen_pharm)
    c.hand(
        x1 - 280,
        y + 14,
        (fam.dod.replace(day=min(fam.dod.day + 1, 28))).strftime("%d/%m/%y"),
        "hand_print",
        30,
        pen_pharm,
    )
    c.hand(x0 + 135, y + 74, fam.patient.name, "hand_print", 30, pen_pharm)
    c.hand(x1 - 455, y + 74, fam.doctor.replace("Dr. ", ""), "hand_print", 30, pen_pharm)
    y += 150
    cols = [x0, x0 + 80, x1 - 520, x1 - 380, x1 - 220, x1]
    for k, h in enumerate(["Sl", "Particulars", "Qty", "Rate", "Amount"]):
        c.d.rectangle((cols[k], y, cols[k + 1], y + 50), outline=(60, 60, 60), width=2, fill=(238, 234, 222))
        c.t(((cols[k] + cols[k + 1]) // 2, y + 25), h, I.font("sans_bold", 23), anchor="mm")
    y += 50
    items = fam.pharmacy or []
    for i in range(12):  # pre-printed ruled rows; the chemist fills as many as needed
        for k in range(5):
            c.d.rectangle((cols[k], y, cols[k + 1], y + MEMO_ROW), outline=(150, 150, 150))
        if i < len(items):
            it = items[i]
            c.page.targets[f"pharm:{i + 1}"] = (x0, y, x1, y + MEMO_ROW)
            hy = y + 2  # glyph tops sit ~10px below the pen position for this font
            c.hand(cols[0] + 26, hy, str(i + 1), "hand_print", 30, pen_pharm)
            nb = c.hand(cols[1] + 14, hy, it.name, "hand_print", 30, pen_pharm)
            c.hand(cols[2] + 40, hy, str(it.qty), "hand_print", 30, pen_pharm)
            c.hand(cols[3] + 30, hy, str(it.rate), "hand_print", 30, pen_pharm)
            c.hand(cols[4] + 40, hy, f"{it.amount:,}", "hand_print", 30, pen_pharm)
            for kind in var.pharmacy_marks.get(i + 1, []):
                _memo_mark(c, kind, i + 1, it, y, cols, pen_tpa, nb)
        y += MEMO_ROW
    c.d.rectangle((cols[3], y, cols[5], y + 60), outline=(60, 60, 60), width=2)
    c.t((cols[3] + 20, y + 30), "TOTAL Rs.", I.font("sans_bold", 24), anchor="lm")
    c.page.targets["hand:pharm_total"] = c.hand(
        cols[4] + 30, y + 10, f"{fam.pharmacy_total:,}/-", "hand_print", 34, pen_pharm
    )
    tops = [t for k, t in c.page.targets.items() if k.startswith("pharm:")]
    if tops:
        c.page.targets["hand:pharm_items"] = (x0, tops[0][1], x1, tops[-1][3])
    y += 120
    c.t((x0 + 20, y), "Goods once sold will not be taken back.  E.& O.E.", I.font("sans", 19), (90, 90, 90))
    c.t((x1 - 330, y + 110), "for " + shop.split(" &")[0], I.font("sans", 21))
    c.signature(
        "sig:pharmacist", (x1 - 330, y + 10, x1 - 40, y + 95), "Pharmacist", pen_pharm, fam.seed + 3, layer="family"
    )


def _memo_mark(c: Ctx, kind: MarkKind, idx: int, it, y, cols, pen, name_bb):
    lay, r = c.page.variant_ink, c.mr
    # centre on the handwriting itself (clamped to the row) rather than the ruled row
    cy = min(max((name_bb[1] + name_bb[3]) / 2, y + 16), y + MEMO_ROW - 16)
    if kind in (MarkKind.STRIKE, MarkKind.VALID_REINSTATE):
        bb = I.strike_line(lay, cols[1] + 6, cols[5] - 10, cy + r.uniform(-3, 3), pen, r)
    elif kind == MarkKind.NME:
        bb = I.handwrite(lay, cols[0] - 120 + r.uniform(0, 10), y + 10, "NME", "hand_block", 30, pen, r)
    elif kind == MarkKind.STAMP_NONPAYABLE:
        a = rect_stamp("NON-PAYABLE", r, size=22)
        name_w = I.font("hand_print", 30).getlength(it.name) * 1.25
        sx = int(min(cols[1] + 14 + name_w + 20, cols[2] - a.shape[1] + 120))
        bb = lay.add_alpha(I.RED_INK, a, sx, int(cy - a.shape[0] / 2))
    else:
        return
    c.mark(f"pharm:{idx}", kind.value, bb)


# ----------------------------------------------------------------------------- public API
def render_claim(cf: ClaimFile) -> list[Page]:
    fam, var = cf.family, cf.variant
    nparts = (len(fam.lines) + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    npages = 4 + nparts + (1 if fam.pharmacy else 0)
    hand = rng_for(fam.seed, fam.fid, "hand")  # same pen work for every variant
    marks = rng_for(var.seed, fam.fid, var.vid, "ink")
    pick = rng_for(fam.seed, fam.fid, "pens")
    pen_ins = I.Pen(pick.choice([I.BLUE_BALLPOINT, I.BLUE_BALLPOINT, I.BLACK_BALLPOINT]), width=pick.uniform(3.2, 4.2))
    pen_hosp = I.Pen(I.BLACK_BALLPOINT, width=pick.uniform(3.0, 3.8))
    pen_tpa = I.Pen(rng_for(var.seed, fam.fid, var.vid, "pen").choice([I.BLUE_GEL, I.BLACK_BALLPOINT]), width=3.6)

    def ctx(name, pno):
        return Ctx(name, pno, npages, random.Random(hand.random()), random.Random(marks.random()))

    pages = []
    for name, pno, build in (
        ("part_a_1", 1, lambda c: _part_a_1(cf, c, pen_ins)),
        ("part_a_2", 2, lambda c: _part_a_2(cf, c, pen_ins)),
        ("part_b", 3, lambda c: _part_b(cf, c, pen_hosp, pen_tpa)),
        ("summary_bill", 4, lambda c: _summary_bill(cf, c, pen_hosp)),
    ):
        c = ctx(name, pno)
        build(c)
        pages.append(c.page)
    for p in range(nparts):
        c = ctx(f"breakup_{p + 1}", 5 + p)
        _breakup(cf, c, p, nparts, pen_tpa)
        pages.append(c.page)
    if fam.pharmacy:
        pen_pharm = I.Pen(pick.choice([I.BLUE_BALLPOINT, I.BLACK_BALLPOINT]), width=pick.uniform(3.0, 3.8))
        c = ctx("pharmacy_memo", 5 + nparts)
        _pharmacy_memo(cf, c, pen_pharm, pen_tpa)
        pages.append(c.page)
    return pages
