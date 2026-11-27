# SUBTEXT: Does AI Read the Ink That Decides the Money?

### A visual task factory for annotated insurance claim documents, with solver-computed answers, validity gates and counterfactual error analysis

*Innodata AI Hackathon 2026, Track 2: Visual Task Factory*

---

## Abstract

Document AI is now used to pre-process health-insurance claims, but in a claim file the facts that decide the money
are often not in the printed text. They sit in the reviewer's ink: a strike-through, a NON-PAYABLE stamp, a
handwritten "NME", a tick in a box. Text extraction sees none of this, and existing document benchmarks barely test
it.

We present **SUBTEXT**, a generator of synthetic Indian health-insurance claim files carrying realistic reviewer
annotations, captured as scans, phone photos, folded letters, low-light photos and cropped shots. Every question's
answer is computed by a rule solver *before* the image is drawn. Seven validity gates check, among other things,
that the deciding marks are drawn on the right rows, that annotation-twins are pixel-identical apart from their ink,
and that the evidence survives capture. Where it doesn't, the answer becomes `CANNOT_DETERMINE`. A counterfactual
attribution engine then explains each wrong answer, down to the exact mark a model missed.

On a fixed showcase package of **3,840 questions** over **320 documents**:
* **Claude Haiku 5.5 reaches 83.3%** on its 1,560-question sample.
* On those same questions, **GPT-4.1 reaches 60.5% and GPT-4.1-mini 59.6%**. A reader that sees every printed word
  but none of the ink reaches 46.0%.
* **Both GPT models score 0%** on every bill total and every list of disallowed lines; Haiku scores about 50%.
* **No model abstains reliably.** On the 167 questions whose evidence was destroyed by capture, both GPT models
  answered confidently every time.

The whole package rebuilds byte-for-byte from one seed, and every model answer is committed, so all results can be
re-scored offline for free.

---

## 1. Introduction

A Third Party Administrator (TPA) reviewing an Indian health-insurance claim works on paper:
* the IRDAI-standard Claim Form Part A (filled in by the insured) and Part B (by the hospital);
* a summary bill and a detailed bill break-up;
* often pharmacy cash memos.

The reviewer then marks the paper up. A struck-through bill line is disallowed; so is a line stamped NON-PAYABLE or
annotated "NME" (non-medical expense). The word "valid" next to a struck line reinstates it, and an underline means
nothing. Ticks decide whether cashless treatment is allowed, and the ticked room category decides how much of the
room rent is paid.

These marks **decide the money**, and they are exactly what text-first pipelines lose: a struck line and an intact
line produce the same OCR text. Insurers and TPAs are adopting multimodal models to pre-screen claims, so a model
that reads the printed bill and ignores the ink will overpay, deny cashless treatment wrongly, or invent amounts.

**Why existing benchmarks don't measure this:**
1. **Many "visual" questions don't need the image.** In MMStar, a strong model answered MMMU at 42.7% with no image
   at all [1].
2. **Models answer from priors instead of looking.** On counterfactual images, VLMs count correctly about 2% of the
   time even when their own vision encoder detects the change [2].
3. **Document benchmarks are saturated or contaminated.** Frontier models exceed 95% on DocVQA [3]; slightly altered
   charts drop accuracy by up to 34.5% [4].
4. **The failure channels are untested.** Checkbox reading shows a large gap to humans [5], and VLMs often rewrite
   rather than transcribe edited text [6]. We found no benchmark that isolates strike-throughs, stamps and
   reinstatements.
5. **Scoring is fragile.** LLM judges disagree with one another; one study saw judge recall range from 0.56 to 0.96
   depending on which model judged [7].

**Contributions:**
1. **A domain-faithful task factory** for annotated claim files (Figure 1). It covers 14 typed question types over
   form ticks, bill marks, handwriting and cross-page consistency, plus 3 rule packs that give the same ink
   different meanings.
2. **Text-layer twins** (Figure 2): claim files whose printed and pre-filled layers are pixel-identical while only
   the reviewer's ink differs, scored worst-case across twins.
3. **Answers computed before the image exists**, by a declarative rule solver that also records which marks decide
   each answer. The prompt and the grader read the same rule file.
4. **Seven validity gates**, including a pixel-level evidence-survival test that turns unreadable items into
   abstention items instead of mislabelled ones, and two free blind baselines.
5. **Counterfactual error attribution** that names *why* each answer is wrong, down to line level (for example
   `missed:stamp_nonpayable@6`).
6. **A reproducible evaluation of three models**, with every answer committed and re-scorable offline.

![SUBTEXT pipeline](docs/figures/pipeline.png)
*Figure 1. How one task is made and used. Steps 1-4 involve no model; the answer exists before the image does.*

---

## 2. Related work

* **Visual necessity.** MMStar filters benchmark items that blind models can answer [1]. We make necessity
  constructive instead of filtered: twins share every printed word, and a "printed-only" baseline measures what the
  text alone allows (Section 4.3).
* **Variant families.** DynaMath scores a model on all variants of a seed question and shows that worst-case accuracy
  falls far below average-case accuracy [8]. We apply the same idea to annotation twins.
* **Document understanding.** DocVQA, ChartQA, CharXiv and MMLongBench-Doc [3, 4, 9] test reading and reasoning over
  printed content. CheckboxQA [5] is the closest work on form marks. Synthetic-document projects with exact ground
  truth exist [10], but none combines twins, edit and stamp channels, claim-domain rules and capture-survival
  validation.
* **Robustness.** Clean accuracy does not predict robustness to capture noise, and tables are among the most fragile
  inputs [11]. We report accuracy per capture profile rather than one number.

---

## 3. Task design

### 3.1 The image family

A claim file has five to seven A4 pages:
* Part A (two pages: box-grid block letters, inline tick options, a declaration and signatures);
* Part B (a dashed grid, Network / Non Network, a hospital seal);
* a summary bill (nine heads);
* a detailed break-up of 30-48 lines over one or two pages, with dates, codes, rates, quantities and return lines;
* in 75% of files, a handwritten pharmacy cash memo.

All people, hospitals and insurers are fictional, and every page carries a "SYNTHETIC SPECIMEN" footer.

Each page is drawn in **three layers**:

| Layer | Contents | Shared by |
|---|---|---|
| Printed | form templates, letterhead, bill tables, memo frame | every variant of a family |
| Family ink | handwriting of the insured, hospital and chemist: names, dates, claimed amount, seals | every variant of a family |
| Variant ink | the decisive marks: ticks, strikes, stamps, "NME", "valid", circles, margin X, signatures | one variant |

The renderer uses realistic ink: pressure-varying Catmull-Rom pen strokes, glyph-by-glyph handwriting in bundled
open-licence fonts, name-seeded cursive signatures, and rubber stamps with uneven ink and pressure.

### 3.2 Text-layer twins

A **family** is one printed claim; its **variants** differ only in the variant ink. Gate G3 asserts that the printed
and family layers are pixel-identical across a family. So whatever separates the twins' answers is in the ink, and a
model scores on a family only if it answers every twin correctly (worst-case scoring).

The sampler also forces diversity within a family: twins must have different admissible totals, both cashless
outcomes must appear, and for the room-cap pack, twins with and without a deduction.

![Text-layer twins](docs/figures/twins.png)
*Figure 2. Twins share every printed word; only the reviewer's ink, and so the answer, differs.*

### 3.3 Rule packs: the same ink, different meanings

The meaning of the ink is set by a rule pack written in YAML:

| Pack | Rules |
|---|---|
| `tpa_std` | strike, NON-PAYABLE and NME disallow a line; "valid" reinstates it; an underline is a decoy |
| `tpa_alt` | a margin X disallows; **strikes are clerical and change nothing**; a circled amount is queried, not disallowed |
| `tpa_roomcap` | `tpa_std`, plus a room-rent cap set by the room category ticked in Part A, with proportionate deduction on room, OT, professional and investigation lines |

`tpa_alt` tests whether a model follows the stated rules or pattern-matches "crossed out = not paid". The question
prompt is generated from the same pack the solver uses, so the rules a model reads and the rules used for grading
cannot drift apart.

### 3.4 Questions

There are 14 question types, each typed (number, set, bool, enum or date) and tagged by reasoning level:

| Question type | Reasoning | What it needs |
|---|---|---|
| Bill total (`total_admissible`) | R3 aggregate | every decisive mark, bound to the right row, then a sum |
| Disallowed lines, queried lines | R2 bind | the exact set of marked rows |
| Pharmacy payable | R3 | the pack's rules applied to marks on the handwritten memo |
| Room-cap deduction | R4 multi-hop | room tick (Part A) + room rate (bill) + proportionate rule |
| Cashless yes/no, failed rules | R4 | ticks, insured vs witness signature, accident → FIR rule, policy dates |
| Room tick, Network tick | R1 read | one tick |
| Admission date, claimed amount, pharmacy total | R1 | handwriting |
| Claimed = bill?, summary vs break-up | R5 consistency | cross-page comparison |
| any of the above, after capture | R6 abstain | `CANNOT_DETERMINE` when the evidence did not survive |

All of a document's questions are asked in one call, as a reviewer would see the whole file. Phrasing is chosen by
seed from several templates. Figure 3 maps the full task space.

![Task space mind map](docs/figures/mindmap.png)
*Figure 3. The task space: visual channels, reasoning levels, captures, rule packs, validity gates and scoring.*

### 3.5 Capture

All capture profiles share one homography path, so any page coordinate maps exactly into the captured image. That is
what makes the pixel-level gates possible.

| Profile | What it simulates |
|---|---|
| clean | the digital render |
| scan | small rotation, lamp shading, blur, noise, JPEG |
| fax | resolution loss, binarisation, heavy JPEG |
| phone | page on a desk, keystone tilt, lamp hot-spot, hand shadow, defocus, sensor noise |
| fold | a letter-folded page: two creases with shadow and highlight, unevenly lit panels |
| lowlight | underexposure, warm cast, heavy sensor noise |
| crop | part of the page out of frame |

Optional subtle-ink settings add pencil marks, strikes that stop partway, and under-inked stamps.

![Sample captures](docs/figures/samples.png)
*Figure 4. The same break-up page under four capture profiles. The NON-PAYABLE stamps, strikes, underlines and the
left-margin "NME" are the evidence.*

---

## 4. Ground truth and validation

### 4.1 Answers come from a solver, not a labeller

The claim specification is sampled first. The answer is computed from it by pure functions of (specification,
rule pack), and only then is the image drawn from the same specification. No model, OCR or human labels anything.

The solver also emits a **trace**: the exact marks and fields each answer depends on, such as
`bill:12:stamp_nonpayable`, `form:room` or `sig:insured`. The trace drives the gates (Section 4.2) and the error
analysis (Section 5.3).

### 4.2 Validity gates

| Gate | Check | On failure | Showcase result |
|---|---|---|---|
| **G1** solver determinism | re-solving gives the same answer | file dropped | 64/64 pass |
| **G2** render integrity | every mark lies inside its target row or box; stamps don't spill into neighbouring rows; every traced mark is drawn; ticks cover only their own option | file dropped | 64/64 pass |
| **G3** twin identity | printed and family layers pixel-identical across a family | family dropped | 16/16 pass |
| **G4** evidence survives capture | each traced mark still differs visibly from a same-seed capture without it; for bill and memo questions, every row (margins included) is in frame, since an unmarked row is evidence too | answer relabelled `CANNOT_DETERMINE` | 3,673 pass; 167 relabelled (4.3%), all from the crop profile |
| **G5** blind baselines | printed-only reader and majority guess (Section 4.3) | reported | see Table 1 |
| **G6** human audit | a person answers a stratified sample from the images alone (`subtext audit`) | reported with a Wilson 95% CI | tool provided; not run for this submission (see Section 7) |
| **G7** schema and leakage | strict schemas; the blind file never contains answers; answers never appear in question text | run fails | pass |

G4 compares the captured page against a capture of the same page *without* the relevant ink layer, using the same
capture seed, inside the mark's mapped box. So "did the evidence survive" is a pixel measurement, not a guess.

### 4.3 Blind baselines (G5)

* **Printed-only reader:** a perfect reader of every printed word and every pre-filled handwritten entry, but blind
  to the reviewer's ink (no ticks, strikes, stamps, notes or signatures). It answers with the same solver as the
  reference.
* **Majority guess:** always gives the most common answer for that question type across the package.

The printed-only reader scores **0% on bill totals, disallowed lines, queried lines, pharmacy payable and both
ticks**, so these questions need the ink. It scores 99-100% on the handwriting and cross-page questions. Those still
require reading the image, but not the marks, and we report them separately rather than claim they test annotation
reading.

### 4.4 Answer checking

Answers are checked deterministically per answer type; no LLM judge is used anywhere:
* **numbers:** currency symbols, commas and "zero"/"nil" are normalised;
* **sets:** must match exactly, with Jaccard overlap also reported;
* **bools and dates:** normalised (dates to DD/MM/YY);
* **enums:** matched against the listed options.

`CANNOT_DETERMINE` is correct only when the reference answer is `CANNOT_DETERMINE`. An unreadable reply counts as
wrong; a request that got no reply at all (a network or rate-limit error) is excluded from scoring.

---

## 5. Experiments

### 5.1 Setup

**Showcase package:** `configs/showcase.yaml`, seed 20261206.

| Item | Value |
|---|---|
| Claim families × variants | 16 × 4 = 64 claim files |
| Captures | clean, phone, fold, lowlight, crop |
| Documents | 320 |
| Questions | 3,840 (number 1,240 · set 680 · enum 960 · bool 640 · date 320) |
| Rule packs | `tpa_std` 2 : `tpa_alt` 1 : `tpa_roomcap` 1 (by family) |
| Subtle ink | pencil 12%, partial strike 15%, faded stamp 15% |
| Generation time | 507 s on a 16-core laptop |

**Models:**
* **GPT-4.1 and GPT-4.1-mini** (Azure AI Foundry) answered all 320 documents.
* **Claude Haiku 5.5** (through an OpenAI-compatible gateway) answered a spread-out sample of **126 documents
  (1,560 questions)**, chosen to cover every capture and claim family. The sample was budget-limited, and the
  gateway's balance ran out mid-run.

For a fair comparison, every model is also scored on **exactly the 1,560 questions Haiku answered** (Table 1,
Figures 5 and 6).

**Protocol:** one call per document carrying all its pages and questions. The system prompt asks for JSON, typed
answer formats, and `CANNOT_DETERMINE` when the pages genuinely don't allow an answer. Responses are cached by a hash
of the request, and a global cost ledger enforces a hard budget cap.

| Model | Calls | Input tokens | Cost |
|---|---|---|---|
| GPT-4.1 | 320 docs | 2.76 M | $6.98 |
| GPT-4.1-mini | 320 docs | 3.25 M | $1.55 |
| Claude Haiku 5.5 | 126 docs answered | 3.02 M | $1.00 by our ledger* |

\* The gateway also billed some requests it dropped mid-response; see Section 7.

### 5.2 Main results

**Table 1. Accuracy (95% bootstrap CI, resampled by claim file).** "Worst case" counts a (family, question type,
capture) cell as solved only if every twin is right.

| Model | Same 1,560 questions | All answered questions | Worst case |
|---|---|---|---|
| **Claude Haiku 5.5** | **83.3%** (80.1-86.4) | 83.3% (n = 1,560) | **73.0%** |
| GPT-4.1 | 60.5% (57.9-62.9) | 61.3% (59.4-63.0), n = 3,840 | 44.6% |
| GPT-4.1-mini | 59.6% (57.2-61.9) | 58.9% (57.0-60.8), n = 3,840 | 44.6% |
| *Printed-only reader* | 46.0% (44.4-47.6) | 45.6% | 39.5% |
| *Majority guess* | 29.7% (27.1-32.5) | 31.2% | 14.6% |

![Accuracy](docs/figures/accuracy.png)
*Figure 5. Accuracy on the same 1,560 questions. GPT-4.1 clears a reader that sees no ink by only 14.5 points.*

![Accuracy by capture](docs/figures/capture.png)
*Figure 6. Accuracy by capture, on the same questions. Haiku is near-perfect on clean scans (99.0%) and loses 14-23
points under phone, fold, low-light and crop capture. The GPT models are flat around 56-67%: their errors come from
not reading the marks, whatever the capture.*

![Accuracy by question type](docs/figures/templates.png)
*Figure 7. Accuracy by question type. Left of the line, questions that need the reviewer's ink; right, questions that
need reading but not the marks.*

**Finding 1: the GPT models do not read the annotation layer.**
* **Totals and lists:** both score **0%** on bill totals and on exact disallowed-line lists, 0-20% on queried
  lines, and 4-6% on pharmacy payable.
* **Partial lists:** GPT-4.1's lists overlap the correct ones by only 59% on average (Jaccard); Haiku's overlap by
  93%.
* **By reasoning level:** on binding (R2) and aggregation (R3), GPT-4.1 scores 2.2% and 2.8%, while it reads single
  ticks and handwriting (R1) at 87%.

**Finding 2: per-mark recall shows which ink is invisible to which model** (Figure 8).
* **GPT-4.1** catches 64% of NON-PAYABLE stamps (large, red, printed) but only **29% of handwritten "NME" notes and
  27% of margin X's**.
* **GPT-4.1-mini** catches 73% of stamps but 21-39% of the other marks.
* **Haiku** catches 82-91% of every mark type.

![Per-mark recall](docs/figures/marks.png)
*Figure 8. Share of decisive marks each model listed, from the disallowed-lines and queried-lines questions.*

**Finding 3: worst-case scores expose inconsistency.** Both GPT models drop to 44.6% worst-case: they get some twins
of a claim right and others wrong. Under phone capture, Haiku's worst-case score falls from 97.5% (clean) to 61.7%.

**Finding 4: models almost never abstain.** Of the 167 questions whose evidence was destroyed by capture:
* **GPT-4.1 and GPT-4.1-mini** answered every single one, never using `CANNOT_DETERMINE`.
* **Claude Haiku 5.5** abstained correctly on 3 of its 66.
* **No model** abstained on an answerable question.

The models hallucinate an answer rather than admit the page doesn't show it: the failure an insurer least wants.

### 5.3 Why answers were wrong

For each wrong answer, the scorer re-runs the solver under hypotheses: ignore every mark, ignore stamps, treat
underlines as disallowing, bind marks one row too high, ignore the room cap, read the room tick as another option,
accept a witness signature, and more. Every hypothesis that reproduces the model's exact answer becomes a label.

For bill answers, a subset search over the marked lines finds the smallest set of flipped lines that reproduces the
model's number, naming the exact mark (for example `missed:stamp_nonpayable@6`). A consistency check also separates
"saw the wrong lines" from "added up its own list wrongly".

![Error attribution](docs/figures/errors.png)
*Figure 9. Top attribution labels per model, as a share of wrong answers. Labels can overlap.*

* **GPT-4.1:** the largest groups are "missed some marks and over-read others" (270) and "total does not follow from
  its own list" (260). Even with its own list, it often adds up wrongly. It also misreads ticks (110) and the
  Network box (67).
* **GPT-4.1-mini:** in 112 answers it **ignored every annotation** and reported the printed gross, the failure mode
  our pilots first saw in Amazon Nova models. It misjudges the insured's signature 138 times.
* **Claude Haiku 5.5:** its errors are spread thin, mostly cross-page consistency (43), totals that don't match its
  own list (35), and partial line errors (31).

About a fifth of wrong answers match no single hypothesis ("no single hypothesis fits"). These are combinations of
several small errors that the line-level search names individually in `findings/verdicts.jsonl`.

---

## 6. Discussion

**Capture quality and mark reading are separate skills.** Haiku's accuracy is driven by capture (99% clean versus
75-85% degraded). The GPT models' accuracy is driven by not reading marks at all, whatever the capture. A benchmark
reporting one clean-scan number would hide both.

**Exact-set questions are hard and informative.** A disallowed-lines answer is right only if every marked row is
bound correctly and no unmarked row is added. This is the operational question a reviewer must answer, and it gives
the clearest separation between models (51% versus 0%).

**Totals compound errors.** A total is wrong if any single mark is missed, so it amplifies small perception errors.
Line-level attribution recovers the per-mark picture that the single number hides.

**What this means for Innodata's use case.** For document-intelligence pipelines in insurance and healthcare,
the numbers translate directly:
* A model at ~60% here cannot be trusted to decide payable amounts from annotated claim files without human review.
* Even the best model tested here hallucinates on unreadable evidence instead of flagging it.

SUBTEXT produces fresh, contamination-free evaluation sets for this setting on demand, with ground truth that needs
no annotator and no judge.

---

## 7. Limitations and threats to validity

* **Synthetic documents.** The pages are cleaner and more regular than real archives. We claim that the failure modes
  are real and measurable, not that absolute scores transfer to real claims.
* **Model coverage.** Three models were evaluated. API access during the hackathon limited us to Azure (two
  deployments) and a prepaid gateway. Claude Haiku 5.5 covers a 126-document sample, so its comparison is made on
  exactly those questions. Organiser-provided credits come at a later stage of the hackathon, and the organisers
  confirmed that evaluating the models available to us, with a model-agnostic pipeline, is acceptable for this
  submission. Adding a model is one config entry, and cached results mean only the new model's calls are paid for.
* **Gateway billing.** At eight parallel requests the gateway reset connections mid-response and appears to have
  billed some of those requests. Those questions have no answer and are excluded from scoring, not counted wrong.
  Concurrency is now capped at three.
* **Single sample per question.** Each question was asked once, at default temperature. CIs capture variation across
  claim files, not across repeated calls.
* **G4 is a pixel test, and no human audit was run.** G4 can pass a mark that a person would still find hard to
  read, for example a faint pencil note on a low-light photo. The audit tool (G6, `subtext audit`) is built to
  bound this: a person answers a stratified sample from the images alone, scored against the reference answers.
  It was not run for this submission, so human readability of every item is not independently confirmed.
* **OCR leakage.** In pilots, OCR plus an LLM recovered some marks from artefacts (a tick read as a stray glyph).
  Visual necessity is therefore established against the clean printed layer (G5), not against every OCR engine.
* **Templated language.** Templated questions limit linguistic variety. Phrasing is randomised among several
  templates.

---

## 8. Reproducibility

Everything is driven by the CLI:

```powershell
pip install -e ".[dev,eval,docs]"
subtext generate --preset showcase    # rebuilds the identical 320-document package from seed 20261206
subtext validate runs/showcase        # schema, re-solved answers, images, blind/private consistency, leak check
subtext score showcase                # re-scores the committed model answers offline, free
python docs/figures/make_figures.py   # rebuilds every chart in this document
subtext audit runs/showcase           # G6: answer a blind stratified sample yourself
```

* **Seeds:** every random choice derives from the run seed through named streams, and the fully resolved settings
  are written to the manifest.
* **Fonts:** bundled under the SIL Open Font License, so pages render identically on Windows, macOS and Linux.
* **Committed results:** `showcase/` holds the manifest, tasks, blind questions, every model answer, scores,
  per-answer verdicts, claim specifications and mark boxes.
* **Diagram sources:** Excalidraw sources for Figures 1-3 are in `docs/figures/*.excalidraw`.
* **Tests:** 129 unit and integration tests, including golden thumbnails for visual regressions and a test that fails
  if any tracked file contains a key.

---

## 9. Responsible use

The generator exists to evaluate AI systems:
* every page is marked "SYNTHETIC SPECIMEN";
* all people, hospitals, insurers and identifiers are fictional;
* it must not be used to fabricate claims.

---

## References

1. Chen et al. *Are We on the Right Way for Evaluating Large Vision-Language Models?* (MMStar). NeurIPS 2024. <https://arxiv.org/abs/2403.20330>
2. Vo et al. *Vision Language Models are Biased.* ICLR 2026. <https://arxiv.org/abs/2505.23941>
3. *Notes on Applicability of GPT-4 to Document Understanding.* <https://arxiv.org/abs/2405.18433>
4. Wang et al. *CharXiv: Charting Gaps in Realistic Chart Understanding.* NeurIPS 2024. <https://arxiv.org/abs/2406.18521>
5. Snowflake AI Research. *CheckboxQA.* 2025. <https://arxiv.org/abs/2504.10419>
6. Amazon Science. *Do VLMs Read or Rewrite?* <https://cdn.amazon.science/22/c4/5f90abc14ef6b4518ad3e1025112/scipub-approval152129-46367935-do-vlms-read-or-rewrite.pdf>
7. *LLM-judge calibration for medical VQA.* 2026. <https://arxiv.org/abs/2604.02543>
8. Zou et al. *DynaMath.* ICLR 2025. <https://arxiv.org/abs/2411.00836>
9. *MMLongBench-Doc.* <https://arxiv.org/abs/2407.01523>
10. *SynthDocBench.* COLM 2026. <https://arxiv.org/abs/2607.10400>
11. *OCR-Robust.* 2026. <https://arxiv.org/abs/2606.26041>

Research notes, pilot results and the build plan behind this work: [docs/research-and-pilots.md](docs/research-and-pilots.md),
[docs/build-plan.md](docs/build-plan.md).
