"""
Kill-test Check 2: health-insurance claim files, with multi-cue (compositional) questions
and symmetric "leak-resistant" ink.

Changes from check 1:
  * Niche: Indian health-insurance claim paperwork (claim form Part A, itemised hospital bill,
    pre-existing-disease declaration, room-rent correction, TPA query highlight).
  * Questions combine 2+ visual cues and a printed rule (R3 aggregate / R4 rule / set answers).
  * Symmetric ink: both twins carry the SAME kinds of marks (tick + scribble, strike + stamp,
    one signature), only their positions differ, so OCR noise shouldn't reveal the answer.
  * Scan-survival oracle: if the cue is destroyed by the fax step, the gold answer becomes
    CANNOT_DETERMINE (tests hallucination vs abstention).

Usage:  python pilot/check2_claims.py      -> writes pilot/out2/
"""
import json, random, difflib
from pathlib import Path

import numpy as np
from PIL import Image

from check1_twins import (canvas, box, tick, scribble, strike, text_w, stamp_img, fax, ocr,
                          diff_bbox, evidence, F, FB, FS, HAND, INK, PEN, W, H)

OUT = Path(__file__).parent / "out2"

# ----------------------------------------------------------------------------- claim form Part A
FORM_ROWS = ["Is the hospital a network hospital?",
             "Is the hospitalisation due to an accident?",
             "Was any pre-existing disease declared at inception?",
             "Is any other health policy held?"]


def claim_form(answers, sign_line="claimant", seed=0):
    """answers: list of (value, corrected) per row. value in Yes/No; corrected=True draws a
    scribbled-out tick in the other box (symmetric ink)."""
    img, d = canvas("Claim Form - Part A (to be filled by the insured)",
                    "Policy No: HI-7731-0458   Insured: R. Venkatesh   TPA: MediAssist-style")
    rng = random.Random(seed)
    d.text((40, 108), "To change an answer, scribble over the wrong box and tick the correct one.",
           font=FS, fill=INK)
    y = 150
    for label, (val, corrected) in zip(FORM_ROWS, answers):
        d.text((40, y), label, font=F, fill=INK)
        for opt, x in (("Yes", 760), ("No", 900)):
            box(d, x, y)
            d.text((x + 36, y), opt, font=F, fill=INK)
            if opt == val:
                tick(d, x, y, rng=rng)
            elif corrected:
                tick(d, x, y, rng=rng)
                scribble(d, x - 10, y - 10, 46, 44, rng)
        y += 58
    d.rectangle((40, 395, W - 40, 470), outline=INK, width=1)
    d.text((52, 402), "Rules: Cashless is allowed only if the hospital is a network hospital AND the",
           font=FS, fill=INK)
    d.text((52, 424), "claimant has signed below. If an accident is declared, an FIR/MLC copy is mandatory.",
           font=FS, fill=INK)
    for label, x in (("Signature of claimant", 40), ("Signature of witness", 580)):
        d.text((x, 520), label, font=F, fill=INK)
        d.line((x, 600, x + 360, 600), fill=INK, width=2)
        if label.lower().endswith(sign_line):
            r = random.Random(seed + 99)
            pts = [(x + 20 + i * 9, 578 + 14 * np.sin(i * 1.3) + r.uniform(-4, 4)) for i in range(34)]
            d.line(pts, fill=PEN, width=3)
    return img


# ----------------------------------------------------------------------------- hospital bill
BILL = [("1", "Room rent (3 days)", 13500), ("2", "ICU charges", 18000),
        ("3", "Surgeon fee", 25000), ("4", "Consumables - gloves, masks", 1850),
        ("5", "Pharmacy", 6420), ("6", "Diagnostics - MRI", 7800), ("7", "Attendant food", 1200)]


def bill(struck, stamped, highlight=None):
    img, d = canvas("Final Hospital Bill - Itemised", "Bill No: SH/IP/88213   Patient: R. Venkatesh")
    d.text((40, 108), "TPA review: struck-through items and items stamped NON-PAYABLE are disallowed."
           if highlight is None else "TPA review: the highlighted item is under query.", font=FS, fill=INK)
    d.text((40, 150), "No.", font=FB, fill=INK); d.text((110, 150), "Particulars", font=FB, fill=INK)
    d.text((820, 150), "Amount (INR)", font=FB, fill=INK)
    for i, (n, desc, amt) in enumerate(BILL):
        y = 200 + i * 58
        if highlight == i:
            d.rectangle((34, y - 8, W - 40, y + 34), fill=(255, 236, 120))
        a = f"{amt:,}"
        d.text((40, y), n, font=F, fill=INK); d.text((110, y), desc, font=F, fill=INK)
        d.text((820, y), a, font=F, fill=INK)
        if i == struck:
            strike(d, 110, y + 13, 820 + text_w(d, a, F) - 110)
    if stamped is not None:
        st = stamp_img("NON-PAYABLE")
        y = 200 + stamped * 58
        img.paste(st, (520, y - st.size[1] // 2 + 12), st)
    d.text((40, 640), "Gross total: 73,770", font=FB, fill=INK)
    return img


def room_rent(valid):
    img, d = canvas("Room Rent Sub-limit Correction (TPA)", "Claim No: CL-2026-55190")
    d.text((40, 150), "Room rent per day (INR):", font=F, fill=INK)
    d.text((340, 150), "4,500", font=F, fill=INK)
    d.text((470, 140), "3,000", font=HAND, fill=PEN)
    # strike through the vertical centre of the actual glyph bbox (not a guessed y): a line at the
    # baseline reads as an underline. Found by the blind pilot (Q8 invalid in run 1).
    if valid == "3000":
        x0, y0, x1, y1 = d.textbbox((340, 150), "4,500", font=F)
    else:
        x0, y0, x1, y1 = d.textbbox((470, 140), "3,000", font=HAND)
    strike(d, x0, (y0 + y1) // 2, x1 - x0)
    d.text((40, 220), "Number of days admitted: 3", font=F, fill=INK)
    d.text((40, 290), "Rule: a struck-through value is superseded by the remaining value.", font=FS, fill=INK)
    return img


CONDS = ["Diabetes", "Hypertension", "Thyroid", "Asthma", "Heart disease", "Kidney disease",
         "Epilepsy", "Arthritis", "Liver disease", "Cancer", "Stroke", "Depression"]


def ailments(ticked, seed=5):
    img, d = canvas("Pre-existing Disease Declaration", "Proposal No: PR-99120   Tick all that apply")
    rng = random.Random(seed)
    for i, c in enumerate(CONDS):
        col, row = i % 3, i // 3
        x, y = 50 + col * 340, 140 + row * 48
        d.text((x, y), c, font=F, fill=INK)
        box(d, x + 220, y)
        if c in ticked:
            tick(d, x + 220, y, rng=rng)
    d.text((40, 360), "Rule: a 24-month waiting period applies if Hypertension or Heart disease is declared.",
           font=FS, fill=INK)
    return img


# ----------------------------------------------------------------------------- pairs
N, Y = ("No", True), ("Yes", True)          # (value, corrected-with-scribble)
PAIRS = [
    # pid, channel, build(A), build(B), [(qid, reasoning, type, question, ansA, ansB), ...]
    ("BILL", "C2+C3 strike+stamp", lambda: bill(struck=3, stamped=6), lambda: bill(struck=4, stamped=1), [
        ("Q1", "R3 aggregate", "number", "Following the TPA review note, what is the total admissible amount in INR?",
         str(73770 - 1850 - 1200), str(73770 - 6420 - 18000)),
        ("Q2", "R2 bind(set)", "set", "List the item numbers that are disallowed.", "4,7", "2,5")]),
    ("FORM-NET", "C1 corrected tick", lambda: claim_form([Y, ("No", False), ("No", False), ("No", False)]),
     lambda: claim_form([N, ("No", False), ("No", False), ("No", False)]), [
        ("Q3", "R4 rule", "bool", "Following the rules on the form, is this claim eligible for cashless processing? Answer Yes or No.", "Yes", "No")]),
    ("FORM-SIGN", "C3+C4 signature binding", lambda: claim_form([("Yes", False)] + [("No", False)] * 3, "claimant"),
     lambda: claim_form([("Yes", False)] + [("No", False)] * 3, "witness"), [
        ("Q4", "R4 rule", "bool", "Following the rules on the form, is this claim eligible for cashless processing? Answer Yes or No.", "Yes", "No")]),
    ("FORM-ACC", "C1 corrected tick", lambda: claim_form([("Yes", False), Y, ("No", False), ("No", False)], seed=3),
     lambda: claim_form([("Yes", False), N, ("No", False), ("No", False)], seed=3), [
        ("Q5", "R4 rule", "bool", "Is an FIR/MLC copy mandatory for this claim? Answer Yes or No.", "Yes", "No")]),
    ("AILMENT", "C4 dense binding", lambda: ailments({"Diabetes", "Hypertension"}),
     lambda: ailments({"Diabetes", "Thyroid"}), [
        ("Q6", "R2 bind(set)", "set", "Which conditions are declared?", "Diabetes,Hypertension", "Diabetes,Thyroid"),
        ("Q7", "R4 rule", "bool", "Does the 24-month waiting period apply? Answer Yes or No.", "Yes", "No")]),
    ("ROOM", "C2 overwrite", lambda: room_rent("3000"), lambda: room_rent("4500"), [
        ("Q8", "R3 aggregate", "number", "What is the admissible total room rent in INR for the whole stay?", "9000", "13500")]),
    ("QUERY", "C4 colour (abstain on fax)", lambda: bill(None, None, highlight=1), lambda: bill(None, None, highlight=4), [
        ("Q9", "R1 read / R6 abstain", "text", "Which item number is under TPA query?", "2", "5")]),
]


def main():
    for sub in ("pairs", "blind"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    items, ocr_rows, report = [], [], []
    for pid, ch, fa, fb, qs in PAIRS:
        imgs = {"A": fa(), "B": fb()}
        bb = diff_bbox(imgs["A"], imgs["B"])
        ev = {}
        for lvl in ("clean", "fax"):
            cur = imgs if lvl == "clean" else {k: fax(v, seed=sum(map(ord, pid))) for k, v in imgs.items()}
            ev[lvl] = evidence(cur["A"], cur["B"], bb)
            destroyed = lvl == "fax" and ev["fax"] < 0.2 * ev["clean"]
            texts = {k: ocr(v) for k, v in cur.items()}
            report.append({"pair": pid, "level": lvl, "evidence": round(ev[lvl], 2), "destroyed": destroyed,
                           "ocr_sim": round(difflib.SequenceMatcher(None, texts["A"], texts["B"]).ratio(), 3)})
            for k, im in cur.items():
                fname = f"{pid}_{k}_{lvl}.png"
                im.save(OUT / "pairs" / fname)
                for qid, rs, typ, q, aa, ab in qs:
                    gold = "CANNOT_DETERMINE" if destroyed else (aa if k == "A" else ab)
                    row = {"pid": qid, "pair": pid, "channel": ch, "reasoning": rs, "type": typ, "twin": k,
                           "level": lvl, "question": q, "answer": gold, "src": fname}
                    items.append(row)
                    ocr_rows.append({**row, "ocr": texts[k]})

    rng = random.Random(7)
    srcs = sorted({i["src"] for i in items}); rng.shuffle(srcs)
    alias = {s: f"doc_{n:02d}.png" for n, s in enumerate(srcs)}
    for s, a in alias.items():
        Image.open(OUT / "pairs" / s).save(OUT / "blind" / a)
    rng.shuffle(items)
    for n, it in enumerate(items):
        it["image"] = alias[it["src"]]; it["id"] = f"q{n:02d}"
    (OUT / "blind" / "questions.json").write_text(json.dumps(
        [{"id": i["id"], "image": i["image"], "question": i["question"]} for i in items], indent=1))
    (OUT / "answers_private.json").write_text(json.dumps(items, indent=1))
    rng.shuffle(ocr_rows)
    for n, r in enumerate(ocr_rows):
        r["id"] = f"t{n:02d}"
    (OUT / "ocr_texts_private.json").write_text(json.dumps(ocr_rows, indent=1))
    (OUT / "ocr_leak_questions.json").write_text(json.dumps(
        [{"id": r["id"], "ocr_text": r["ocr"], "question": r["question"]} for r in ocr_rows], indent=1))
    (OUT / "render_report.json").write_text(json.dumps(report, indent=1))
    for r in report:
        print(r)
    print(f"{len(alias)} images, {len(items)} questions")


if __name__ == "__main__":
    main()
