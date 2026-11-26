# SUBTEXT: technical explanation

**Track 2, Visual Task Factory.** SUBTEXT generates synthetic health-insurance claim files, asks questions whose
answers are decided by the ink a claims reviewer adds to the paper, computes every answer before the image exists,
and checks that the evidence is still readable in the final image. It then evaluates multimodal models through
one runner and explains why each wrong answer is wrong.

> Results marked ⟨SHOWCASE⟩ are filled in from the cached showcase run (`configs/showcase.yaml`, `showcase/`).

---

## 1. The application, and why errors matter

In Indian health insurance, a hospital submits a claim file: the IRDAI-standard Claim Form Part A (filled in by
the insured) and Part B (filled in by the hospital), a summary bill, a detailed bill break-up, and often pharmacy
memos. A Third Party Administrator (TPA) reviewer marks the paper up:

* a **strike-through** or a **NON-PAYABLE** stamp disallows a line;
* a handwritten **"NME"** (non-medical expense) disallows it;
* **"valid"** written next to a struck line reinstates it;
* **underlines** are decoys that change nothing.

Ticks decide eligibility (Network hospital? FIR attached after a road accident?), and the room category ticked in
Part A decides how much of the room rent and related charges is payable.

These marks **decide the money**, but they are invisible to text extraction: a struck line and an unstruck line
produce the same OCR text. A model that reads the printed bill and ignores the ink pays the printed gross. In our
pilots several production models did exactly that (Section 8). Insurers and TPAs are adopting document AI to
pre-process claims, so this is a concrete, costly failure mode: overpayment, wrong denials of cashless treatment,
and audit exposure. It also sits squarely in Innodata's business: document intelligence for insurance and
healthcare, and evaluation data for frontier labs.

## 2. The image family and how the synthetic files capture the visual challenge

Every claim file is built in three layers so that the source of each answer is explicit:

| Layer | Contents | Shared by |
|---|---|---|
| **Printed** | form templates, hospital letterhead, bill tables, cash memo frame | every variant in a family |
| **Family ink** | the insured's and hospital's handwriting: names, dates, claimed amount, pharmacy entries, seals, signatures | every variant in a family |
| **Variant ink** | the decisive marks: ticks, TPA strikes, stamps, NME, "valid", circles, margin X, insured/witness signatures | one variant only |

A **family** is one printed claim; its **variants** ("twins") differ only in the variant ink. Twins have
pixel-identical printed and family layers (gate G3) but different answers, so a model cannot pass by reading
text or by guessing a likely answer: worst-case family scoring (DynaMath-style) only credits a family if every
twin is answered correctly.

Visual challenges, each controlled by a seeded option (`subtext help generate`):

* **Dense binding:** 30–48 bill lines over two pages; marks deliberately placed on rows whose particulars repeat
  (the same drug issued on several days) and in the middle of the table.
* **Same ink, different meaning:**
  * three rule packs: `tpa_std`, `tpa_alt` where strikes are clerical and an X in the margin disallows, and
    `tpa_roomcap`;
  * the rules are stated in the prompt, so a model must follow them rather than pattern-match "crossed out = not
    paid".
* **Handwriting:**
  * block-letter box grids and cursive notes;
  * a handwritten pharmacy cash memo;
  * realistic pen strokes, signatures and rubber stamps.
* **Subtle ink:** pencil marks, strikes that stop partway, under-inked stamps.
* **Capture:**
  * clean, scan, fax;
  * phone photo (desk, keystone, lamp hotspot, hand shadow, blur, JPEG);
  * a letter-folded page;
  * low light;
  * a photo with part of the page cut off.
* **Cross-page consistency:**
  * the handwritten claimed amount may disagree with the bill total;
  * a summary-bill head may disagree with its detailed lines.

All people, hospitals and insurers are fictional, and every page carries a "SYNTHETIC SPECIMEN" footer.

## 3. Tasks

14 question types, each typed (number, set, bool, enum, date) and tagged with the reasoning it needs:

| Question type | Needs |
|---|---|
| `total_admissible` | every decisive mark on the bill, bound to the right row, then a sum (R3) |
| `disallowed_lines`, `queried_lines` | the set of marked rows (R2, row binding) |
| `room_deduction` | the room tick in Part A + the room rate in the bill + the proportionate-deduction rule (R4) |
| `cashless_eligible`, `cashless_failures` | ticks, signatures and a four-condition rule across pages (R4) |
| `room_category`, `hospital_type` | reading a tick (R1) |
| `date_of_admission`, `claimed_amount`, `pharmacy_total` | reading handwriting (R1) |
| `pharmacy_admissible` | the pack's rules applied to marks on the handwritten memo (R3) |
| `claimed_matches_bill`, `summary_mismatch_head` | cross-page consistency (R5) |
| *any, after capture* | `CANNOT_DETERMINE` when the evidence did not survive (R6, abstention) |

Questions about one file are asked in one call (as a reviewer would see the whole file). Phrasing is chosen from
several templates by seed.

## 4. How reference answers are established, independently of any model

Answers come from a **solver**: pure functions of the claim specification and the rule pack
(`subtext/rules/solver.py`, rules in YAML under `subtext/rules/packs/`). The specification is sampled first, the
answer is computed from it, and only then is the image drawn from the same specification. No model, OCR or human
labels anything. The solver also emits a **trace**: the exact marks and fields the answer depends on (for example
`bill:12:stamp_nonpayable`, `form:room`, `sig:insured`), which the gates use.

The prompt's rule text and the solver read the **same YAML pack**, so the rules a model is told and the rules
used for grading cannot drift apart.

## 5. How reference answers and evidence are validated

Every task passes these gates; results are written to the run's `manifest.json` and each task's record.

| Gate | What it checks | On failure |
|---|---|---|
| **G1** solver determinism | re-solving the spec gives the same answer | file dropped |
| **G2** render integrity | each mark is drawn inside its target row/box, stamps don't spill into neighbouring rows, every traced mark exists, ticks cover their own option only | file dropped |
| **G3** twin identity | printed and family layers are pixel-identical across a family's variants | family dropped |
| **G4** evidence survives capture | for each traced mark, the captured image with and without that layer (same capture seed) differs over enough of the mark's mapped box; for bill/pharmacy questions every row of the table, margins included, must be in frame, or the reader cannot rule out a mark in the lost strip | answer relabelled `CANNOT_DETERMINE` (or dropped, by option) |
| **G5** blind baselines | `~printed-only`: a perfect reader of everything except the reviewer's ink, answering with the same solver; `~majority`: the most common answer per question type | reported; a model must beat both |
| **G6** human audit | a person answers a stratified sample from the images alone (`subtext audit`), agreement scored by the same checkers | reported with a 95% CI |
| **G7** schema | strict schemas for tasks and blind questions; the blind file never contains answers, and a leak check confirms answers do not appear in question text | run fails |

Every page coordinate maps exactly into the captured image through the capture homography
(`Captured.warp_box`), which is what makes G4 a pixel-level check rather than a guess.

**G5 necessity on the dev package (16 files, 528 questions):** the printed-only reader scores 0% on
`total_admissible`, `disallowed_lines`, `queried_lines` and `room_category`, 6% on `cashless_failures` and 8% on
`pharmacy_admissible`, so these need the reviewer's ink. It scores 98–100% on the handwriting and
printed-consistency questions, which need reading the image but not the marks; we report them separately rather
than claim they test ink. ⟨SHOWCASE: same table on the showcase package⟩

**G6:** ⟨SHOWCASE: agreement n=100, CI, disagreements⟩

## 6. Checking model answers

Deterministic checkers per answer type (`subtext/score/checkers.py`): numbers normalised (currency, commas,
"zero"/"nil"), sets compared exactly with Jaccard reported, bools, enums matched against the listed options,
dates normalised to DD/MM/YY. `CANNOT_DETERMINE` is correct only when the gold is `CANNOT_DETERMINE`; abstaining
on an answerable item is counted separately as a false abstention. No LLM judge is used anywhere.

## 7. Evaluation and analysis

`subtext eval` sends each document's pages and questions in one call to any configured model (Azure AI Foundry,
AWS Bedrock, any OpenAI-compatible endpoint, or a local model) with a response cache, a token-rate limiter, and a
global cost ledger with a hard cap. `subtext score` reports:

* item accuracy with a 95% bootstrap CI resampled by claim file;
* worst-case family accuracy (all twins right);
* breakdowns by question type, capture and reasoning type, plus abstention behaviour;
* **counterfactual error attribution:** each wrong answer is re-solved under perturbed hypotheses (ignore all
  marks, ignore stamps, treat underline as disallowing, bind marks one row too high, ignore the room cap, read
  the room tick as another option, accept a witness signature, and more). Every hypothesis that reproduces the
  model's exact answer becomes a label;
* **line-level attribution:** for bill answers, a subset search over the marked lines finds the smallest set of
  flips that reproduces the model's number, naming the exact mark, e.g. `missed:stamp_nonpayable@6`;
  `total_consistency` separates "saw the wrong lines" from "added up wrongly";
* **per-mark recall:** for each kind of mark, the share of the lines it decided that the model listed.

## 8. Findings

**Pilots (Nov 2026, earlier generator, 12 claim files, 60 questions):**

| Model | Phone capture accuracy | Worst case | Note |
|---|---|---|---|
| Kimi K3.1 (Bedrock) | 95% | 80% | only model to read most marks |
| Claude Haiku 5.5 | 77% | 40% | 5/5 on a clean scan of one file |
| Amazon Nova Lite / 2 Lite / Pro | 37–48% | 13–27% | **0% on bill totals**: reported the printed gross, ignoring every strike and stamp |

The thesis held: text-first models ignore the annotation layer; capture quality separates models that otherwise
look perfect on clean scans.

**Showcase (64 files × 5 captures = 320 documents):** ⟨SHOWCASE: score table, per-capture curve, per-mark
recall, top error modes, worst-case gap, abstention, cost⟩

## 9. Reproducibility and engineering

* Every random choice derives from the run seed via named streams, and the fully resolved settings are written
  to the manifest; `subtext generate --preset showcase` rebuilds identical images on any OS (fonts are bundled
  under the SIL Open Font License).
* Model answers for the showcase are committed, so `subtext score showcase` re-scores them offline for free.
* Generation runs one process per claim file; 16 files × 3 captures take about 80 s on a laptop.
* 120+ unit and integration tests (pytest), golden thumbnails for visual regressions, ruff, and CI.
* Keys live only in a git-ignored `.env`; a test fails if any tracked file contains a key.

## 10. Limitations

* Synthetic documents are cleaner and more regular than real archives; we do not claim transfer of absolute
  scores to real claims, only that the failure modes are real.
* Templated questions limit language variety.
* OCR pipelines can partly recover marks from artifacts (seen in pilots), so "text-only" necessity is proven
  against the clean printed layer (G5), not against every possible OCR engine.
* G4 is a pixel-difference test; it can pass a mark a human would still find hard. The human audit (G6) bounds
  this.
* Model coverage is limited by the API access available to us during the hackathon (see Section 8); adding a
  model is one entry in `configs/models.yaml`, and results are cached per model.

## 11. Responsible use

The generator exists to evaluate AI systems. Every page is marked as a synthetic specimen, all entities are
fictional, and it must not be used to fabricate claims.
