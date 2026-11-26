# SUBTEXT: facts that live below the text layer
### Innodata AI Hackathon, Track 2 (Visual Task Factory): research, solution plan and self-evaluation

> **One-line pitch:** A task factory that generates **twin business documents with identical source text but different correct answers**. A ticked box, a struck-through amount, a VOID stamp or a bar length is the only thing that differs between the twins. An **OCR-leak gate** then confirms that a text-only model can't beat chance on each pair. Every answer is checked by code, never by an LLM judge.
>
> *Revised after the pilot (§7): OCR artifacts leak answers, so text equality has to be enforced by a gate; it isn't automatic.*
>
> **Niche (decided 19 Nov): Indian health-insurance claim files.** That means claim form Part A, itemised hospital bills, pre-existing-disease declarations, TPA room-rent corrections and query highlights. Every visual channel occurs naturally here: corrected ticks, struck items, NON-PAYABLE stamps, signatures in the wrong box, highlighted queries. One misread means a wrong payout or a wrongly rejected claim. It sits next to Innodata's Synodex medical-records and underwriting work.

---

## 0. Why this, and why it fits Innodata

| Innodata fact (sourced) | What it means for us |
|---|---|
| Their heritage is **document intelligence**: extracting data from complex financial, legal and healthcare documents, contracts, medical records (Synodex) and insurance claims ([Document Intelligence](https://solutions.innodata.com/document-intelligence), [Offerings](https://info.innodata.com/hubfs/Innodata%20Offerings%20Overview.pdf)) | Pick the image family they earn money on: **visually rich business documents**. The judges will understand right away why errors matter. |
| They are pivoting to **evaluation**: the GenAI Test & Evaluation Platform, an Evaluation & Observability Platform (first $1M deal, 15 companies trialling it), and Big Tech at 34% of revenue in Q2 2026 ([Nasdaq](https://www.nasdaq.com/articles/innodata-q2-earnings-call-highlights), [platform](https://innodata.com/innodata-unveils-genai-test-evaluation-platform/)) | The thing they sell to frontier labs is **fresh, trustworthy evaluation data**. A factory that produces it automatically fits their product directly. |
| Their public **LCCI benchmark** uses hand-authored cases scored by **two frontier-model judges plus an arbiter** ([Innodata LCCI](https://innodata.com/benchmarks/long-context-llm/)) | Expert authoring and LLM judges are expensive and fallible. SUBTEXT complements that work: it **scales without people and needs no judge** for visual facts. |
| "Factuality" is one of their core safety categories ([toolkit](https://innodata.com/generative-ai/generative-ai-test-evaluation-platform-2025/)) | We include **evidence-destroyed / "cannot determine"** items to measure visual *hallucination versus abstention*. |

---

## 1. Pain points, with evidence

**P1. Most "visual" benchmarks don't actually require vision.**
MMStar found that visual content is unnecessary for many benchmark samples. Gemini-Pro scores **42.7% on MMMU with no image at all** ([Chen et al., NeurIPS'24](https://arxiv.org/abs/2403.20330)). Their fix was to filter afterwards with blind models plus human review, which is expensive and only probabilistic.
→ *An evaluation item should be impossible to answer from text alone, and you should be able to prove it.*

**P2. Models answer from priors instead of looking.**
On counterfactual images (for example an animal with an extra leg), VLMs score **~2% on counting legs** and 17% on average across 7 domains, even though a linear probe on the vision encoder detects the change **95%** of the time. The encoder sees it; the language model overrides it ([Vo et al., ICLR'26](https://arxiv.org/abs/2505.23941)). NaturalBench: models "often choose the same answer regardless of the image" and trail humans by 50–70% ([Li et al.](https://arxiv.org/abs/2410.14669)).
→ *Paired items with flipped answers expose this. A single item never can.*

**P3. Document benchmarks are saturated and possibly contaminated.**
Frontier models score above 95% on DocVQA and about 89–94% on ChartQA ([leaderboard](https://awesomeagents.ai/leaderboards/vision-language-benchmarks-leaderboard/)). DocVQA predates the GPT-4 training crawls ([Notes on GPT-4 for DU](https://arxiv.org/abs/2405.18433)). Models at ~90% on ChartQA fall to **~56%** on more diverse charts (ChartQAPro). CharXiv: slightly altered charts drop performance by **up to 34.5%** ([Wang et al.](https://arxiv.org/abs/2406.18521)).
→ *Static benchmarks decay. A generator with seeds can produce a fresh, never-seen split for every evaluation.*

**P4. The real failures sit in visual channels that text extraction throws away.**
- **Checkboxes:** CheckboxQA shows a "significant performance gap" to humans, with models attaching ticks to the **wrong label**. The authors cite compliance breaches as the cost of this failure ([Snowflake, 2025](https://arxiv.org/abs/2504.10419)).
- **Edits and corrections:** VLMs **silently rewrite** text rather than transcribe what is printed ([Amazon, "Do VLMs Read or Rewrite"](https://cdn.amazon.science/22/c4/5f90abc14ef6b4518ad3e1025112/scipub-approval152129-46367935-do-vlms-read-or-rewrite.pdf)). I found **no benchmark that isolates strikethroughs, overwrites or stamps**, which is an open gap.
- **Structure:** one model reached 75% text accuracy but only **13% table-structure recovery**; merged cells get flattened and line items get attached to the wrong parent ([practitioner report](https://tianpan.co/blog/2026-04-19-vision-model-failure-modes-document-ai), anecdotal); OmniDocBench finds the same with mixed layouts.
- **Chart encodings:** truncated, inverted or dual axes cut MLLM accuracy by **up to 34.8 pts** ([Tonglet et al.](https://arxiv.org/abs/2502.20503)).
→ *These are exactly the places where a ticked box and an empty one produce the **same OCR text**.*

**P5. Robustness to scans is unmeasured and doesn't follow clean accuracy.**
"Higher clean accuracy does not necessarily imply stronger robustness", and charts and tables are the most fragile inputs ([OCR-Robust](https://arxiv.org/abs/2606.26041)). DeepSeek-OCR's character error rate **explodes to 111.8 under blur** ([Devanagari stress test](https://arxiv.org/abs/2606.29213)).
→ *Report degradation curves, not a single number.*

**P6. Scoring is the weak link.**
Exact match underrates correct answers, while LLM judges disagree with each other. In one medical VQA study, judge recall ranged from **0.56 to 0.96 depending on which model was the judge** ([calibration study](https://arxiv.org/abs/2604.02543), [LAVE](https://arxiv.org/abs/2310.02567)).
→ *Use typed answers with deterministic checkers. Scoring should not depend on which model does the grading.*

---

## 2. The core idea: text-layer twins

```
            DocSpec (structured truth)
                   │ mutate ONE visual cue
        ┌──────────┴──────────┐
     Doc A                  Doc B
  [x] Pre-existing       [ ] Pre-existing      ← same words, same layout
  Total: ₹48,200         Total: ₹48,200 → ₹41,900 (struck + handwritten)
        │                       │
   OCR text A  ==  OCR text B   (asserted with Tesseract + DOM text)
        │                       │
   Answer: "Yes"           Answer: "No"
```

- **Visual necessity is provable.** If the OCR/DOM text of A and B is identical but the answers differ, *no text-only system can beat chance on the pair*. We check this mechanically for every pair, rather than filtering after the fact as MMStar does.
- **Shortcuts can't hide.** A model that ignores the image gives the same answer to both twins. Pair accuracy (both twins correct) falls to chance or below.
- **Ground truth comes free.** Our code wrote the document, so a solver computes the answer from the DocSpec, independently of any model.

### Visual channels (the "cue taxonomy": what OCR loses)
| # | Channel | Examples | Evidence it's a real failure |
|---|---|---|---|
| C1 | **Mark state** | tick vs empty vs cross vs scribbled-out tick; radio; filled bubbles | CheckboxQA |
| C2 | **Edits** | strikethrough, an overwritten value with a handwritten replacement, initialled corrections (struck = superseded) | "Read or Rewrite"; no existing benchmark |
| C3 | **Overlays** | PAID / VOID / RECEIVED stamps with dates, signature present or blank, redaction boxes | Open gap |
| C4 | **Spatial binding** | which tick belongs to which label in dense multi-column forms; merged or spanning table headers | CheckboxQA misalignment; 13% structure recovery |
| C5 | **Graphical quantity** (stretch) | bar length vs omitted or contradictory data labels; truncated or inverted axes | Tonglet et al.; CharXiv |

### Reasoning layer (orthogonal to channel, which gives meaningful variation)
| | Type | Example question |
|---|---|---|
| R1 | Read | "Is the applicant a smoker?" |
| R2 | Bind | "Which coverage options are selected?" (set answer) |
| R3 | Aggregate | "What is the total payable for items not marked VOID?" (numeric) |
| R4 | Apply a form rule | "Per the instructions, must Section C be completed?" (depends on box 4) |
| R5 | Audit consistency | "Is the claim valid: is it signed, and is the stamp date before the incident date?" |
| R6 | **Abstain** | the stamp covers the box, or the scan destroyed it → correct answer: `CANNOT_DETERMINE` |

Variation comes from **channel × reasoning × template × degradation level**, not from renaming. This matches the jury's wording: *"vary the underlying visual relationships or reasoning requirements."*

### Prior-conflict items (from the "VLMs are Biased" finding, adapted to documents)
The visual fact contradicts what's typical: "No" ticked for an expected-"Yes" field, the printed total struck through, a "PAID" invoice that is actually stamped VOID. We measure the **prior-capture rate**: how often a model reports the typical answer instead of what's on the page.

### Degradation ladder (realistic scan conditions)
clean → office scan (skew, JPEG) → fax (binarised, 200 dpi) → phone photo (perspective, shadow), using the open-source document degradation library **Augraphy**. Each task is evaluated at every level, which gives a *degradation slope per channel*.

---

## 3. How a task is validated (four independent gates; no LLM judge)

1. **Solver truth.** The answer is computed from the DocSpec by deterministic code before rendering.
2. **Render-evidence check.** Playwright returns the bounding box of every cue. We assert the cue is visible, not clipped, not covered (unless it's an R6 item), above a minimum pixel size and above a contrast threshold.
3. **Twin text-equality.** Tesseract OCR and DOM text of A and B must match (normalised). This is the proof of visual necessity.
4. **Classical-CV oracle after degradation.** Ink-density or SSIM difference inside the cue's bounding box between twins must exceed a threshold, so the evidence *survived* the scan. If it didn't, the item becomes an R6 abstention item or is dropped.
5. *Plus:* a **text-only baseline** (a strong LLM given the full OCR text) should sit at chance on twins. This is reported as evidence.
6. *Plus:* a **human audit**: about 150 random tasks answered blind by two team members. We report agreement, which doubles as the human ceiling. Any manual fixes are logged, as the rules require.

**Scoring:** answers are typed (`bool | enum | set | number | date | CANNOT_DETERMINE`). Models must return JSON matching a schema, and checkers normalise the output (currency, dates, set order). A malformed answer counts as wrong and is recorded separately as a format failure.

---

## 4. Architecture

```
specs/        DocSpec sampler (pydantic): claim-file templates = claim form Part A, itemised hospital bill,
              pre-existing-disease declaration, pre-authorisation form, TPA correction/query sheet,
              discharge-summary checklist (generic, not copies of any real insurer's forms)
solver/       question templates per (channel × reasoning) → typed answer from spec
twins/        cue mutators → recompute answer → enforce text-equality invariant
render/       Jinja2 HTML/CSS + SVG (handwriting fonts: Caveat, Homemade Apple) → Playwright PNG + bbox.json
degrade/      Augraphy pipelines, 4 levels, seeded
validate/     gates 2–4, text-only baseline, writes validation_report.json per task
packages/     task = {image(s), question, answer_type, answer, channel, reasoning, level, twin_id, seed, evidence_bbox}
eval/         async, model-agnostic adapters (OpenAI-compatible / Anthropic / Gemini), response cache, cost meter
analysis/     metrics + bootstrap CIs → static HTML report + failure gallery
demo/         `subtext generate --seed 7 --n 1 && subtext eval` + small Streamlit viewer (twin side by side,
              text diff = ∅, model answers, checker verdicts)
```
Everything is seeded and reproducible: `make all SEED=42` regenerates the dataset, validation and report from scratch.

### Metrics reported per model
- Accuracy by **channel × reasoning × degradation level** (heatmap)
- **Pair accuracy** (both twins correct) vs chance, and the **same-answer rate** (blind behaviour)
- **Visual gain** = accuracy with the image − accuracy with OCR text only (MMStar's MG, adapted)
- **Prior-capture rate** on prior-conflict items
- **Abstention precision and recall** on R6 items, i.e. hallucination under destroyed evidence
- **Degradation slope** per channel
- Item discrimination, showing the factory produces items that separate models

---

## 5. Build plan (Nov 19 → Dec 6, team of 3–4)

| Days | Milestone | Owner(s) |
|---|---|---|
| 19–21 Nov | DocSpec + 1 template + C1 ticks + R1/R2 + Playwright render with bboxes + twin text-equality check. **Pilot 50 items on 2 models**, so we know early whether frontier models already ace clean ticks and can recalibrate difficulty | All |
| 22–26 Nov | C2 edits, C3 overlays, C4 binding; R3–R5; 3 more templates; Augraphy ladder; CV oracle | A: specs/solver · B: render/twins · C: degrade/validate · D: eval harness |
| 27–30 Nov | Full run: ~1,500 tasks (≈750 twin pairs) × 4 levels × 3–4 models; prior-conflict and R6 sets; human audit | A+B: generation · C: audit · D: eval/analysis |
| 1–3 Dec | Analysis report, failure gallery, write-up with honest limitations, README; C5 charts and Hindi-label forms *only if ahead* | All |
| 4–6 Dec | Demo video, clean repo, reproducibility check on a fresh machine, submit by the 5th to leave a buffer | All |

**Budget sanity check:** 1,500 tasks × 4 levels × 4 models ≈ 24k calls. With caching and a smaller "full ladder" subset (e.g. 300 tasks at all levels, the rest clean plus one scan level), this stays well within typical credits. Confirm the organiser's limits first.

---

## 6. Self-evaluation against the jury criteria

| Criterion (weight) | What the jury asks | How SUBTEXT answers it | Honest risk → mitigation | Self-score |
|---|---|---|---|---|
| **Implementation (25%)** | Runs end to end, reusable beyond one example | One command from seed to report; 5 templates, 4 channels, 6 reasoning types; model-agnostic adapters | Scope creep → C5 charts and Hindi are strict stretch goals; the MVP is C1–C4 | 8.5/10 |
| **Validity (25%)** | Questions need vision, the image has enough evidence, answers verified independently of the model | **Text-equal twins = proof of visual necessity**; bbox visibility check; CV oracle after degradation; solver truth; text-only baseline at chance; human audit | Renderer bugs (a cue hidden behind another element) → gate 2 catches them; audit reports the residual error rate | **9.5/10** (our strongest card) |
| **Variation (20%)** | Vary visual relationships and reasoning, not count | Channel × reasoning grid plus prior-conflict plus abstention; templates differ in layout logic, not just labels | Templated questions can look samey → light LLM paraphrase, with the answer still produced by the solver and paraphrase faithfulness spot-checked | 8.5/10 |
| **Originality (15%)** | Design choices, sensible scope, honest limits, quality of findings | Text-layer twins is a new construction; strike/stamp channels fill a documented gap; findings are diagnostic (prior capture, abstention, degradation slope), not just a leaderboard | If frontier models are near-perfect on clean ticks → that is itself a finding; difficulty comes from binding, degradation and R4/R5 | 9/10 |
| **Impact (15%)** | Real application, why errors matter, scoring separates right from wrong, demo clarity | Insurance, KYC and accounts-payable workflows that are moving to VLMs; one wrong tick means a wrong coverage or compliance decision; deterministic typed checkers; a 3-minute demo where the twins look identical to OCR and the model gets one wrong | Needs a concrete story → open the demo with a real-looking claim form where the model pays a VOID line item | 9/10 |

**Weighted estimate ≈ 8.9/10.** The biggest uncertainty is the results we can't predict yet. The Day-3 pilot exists to remove that risk early.

### Why this isn't slop (what most entries will submit, and why it fails the rubric)
| Typical entry | Rubric failure | SUBTEXT |
|---|---|---|
| Images from a diffusion model, questions from GPT | The answer isn't actually known, so Validity fails | Answer computed before the image exists |
| An LLM judge scores answers | Not independent of the evaluated model class | Typed deterministic checkers |
| 10,000 items from one template | "Meaningful variation beats count" | A grid of channel × reasoning × degradation |
| One accuracy number | No findings on strengths or weaknesses | Prior capture, visual gain, abstention, degradation slope |
| No proof the image matters | Questions may not need vision | Text-equality proof on every pair |

### Limitations to state upfront (judges reward this)
- Synthetic documents are cleaner and less varied than real archives. Augraphy narrows the gap but doesn't close it; we don't claim transfer to real-world performance.
- "OCR-identical" is defined against Tesseract and DOM text. A stronger OCR might pick up faint cues (for example the glyph of a ticked box). We report which OCR engines were used.
- Templated questions limit how natural the language is.
- Results cover the models the organisers expose, at a specific date.

---

## 7. Pilot results (19 Nov, kill test: `research/pilots/check1_twins.py`, `research/pilots/score.py`)
10 twin pairs (C1–C5), clean and fax levels, 40 images. Blind subjects saw only images or OCR text plus questions.

| Subject | Clean pair acc | Fax pair acc | Notes |
|---|---|---|---|
| Text-only LLM on Tesseract OCR | 60% | 30% | **Leaks**: ticks become stray glyphs ("a ves"), struck rows get garbled, highlighted rows get dropped, the signature scribble reads as "a a. aas" |
| Claude Haiku (vision) | 90% | 70% | Fax P9 (highlight destroyed): answered TX-1042 for **both** twins at 0.9 confidence, a confident answer with no evidence |
| Claude Opus (vision) | 100% | 90% | Fax P9: noticed residual artifacts and answered right, at 0.45 confidence (well calibrated) |

**Findings and design changes**
1. *Exact OCR equality fails* on 8/10 pairs, and the differences carry the answer. → Replace the "text-equal" proof with: (a) source text identical by construction, plus (b) an **OCR-leak gate**: drop or repair any pair where a text-only model beats chance. Repair options: symmetric distractor ink (marks near every option in both twins), cues drawn as shapes rather than glyphs. The leak itself is a selling point: *it shows that blind-model filtering on clean text isn't enough.*
2. *Single cues are too easy for the top model* (100% clean). → Difficulty has to come from **composition**: R3–R5 reasoning over several cues, dense binding, prior-conflict, harsher degradation, multi-page documents. The Haiku–Opus gap shows the factory already separates models.
3. *Abstention and calibration work as a metric*: on destroyed evidence, one model hallucinated with confidence and the other hedged. → Keep R6 and add confidence-calibration plots.
4. *Render ambiguity is real* (P6: stamp between rows, Haiku abstained). → Add a binding-unambiguity check: the cue bbox must overlap exactly one target row or label.
5. The scan-survival check works: highlight evidence dropped from 47.8% to 0.6% differing pixels after the fax step, and that's where models failed.

**Caveats:** n = 10 pairs, Claude-family models only, a single run each. Treat this as a direction, not a result.

### Pilot 2: claims niche with multi-cue questions (`research/pilots/check2_claims.py`, 7 twin pairs, 9 questions, 36 items)
| Subject | Clean pair acc | Fax pair acc | Notes |
|---|---|---|---|
| Text-only on Tesseract OCR | 67% | 56% | Symmetric ink did **not** stop leakage: ticks become "ww"/"v0", empty boxes "oo", highlighted rows vanish |
| Claude Opus (vision) | 89% (100% excluding the Q8 render bug) | 89% | Only miss was Q9 fax: evidence destroyed, guessed at 0.40–0.45 confidence instead of CANNOT_DETERMINE |
| Claude Haiku | invalid | invalid | The agent admitted matching images to ids by reading order, and its errors are systematic twin swaps. A harness artifact, discarded. Use the scripted `run_models.py` |

**What changes**
- **Necessity proof** moves to the *clean source text layer*: the words without pixels, identical by construction, which is MMStar's "no image" test. **OCR leakage becomes a reported finding:** OCR-plus-LLM pipelines extract mark information from artifacts.
- **Difficulty is still too low for the frontier model.** Next lever: realistic density and subtlety, i.e. 25–40-row bills, multi-page claim files, faint pencil ticks, partial stamps, phone-photo capture, and questions that need 3+ cues.
- **Render validation** must use glyph bboxes. A guessed strike position became an underline (Q8), and the blind model correctly flagged it as ambiguous.

### Pilot 3: multi-page claim files and variant families (`research/pilots/claims3.py`, `score3.py`)
4 families × 4 variants = 16 files (3 A4 pages, 36–48 bill lines, scanned). 48 questions covering the cross-page total, the disallowed set and the multi-hop cashless rule. Decoys: struck lines initialled "valid" (reinstated) and underlines.

| Subject | Item acc | Worst-case family acc |
|---|---|---|
| Claude Opus | 48/48 (100%) | 12/12 (100%) |
| Claude Haiku | 48/48 (100%) | 12/12 (100%) |

Integrity: each subagent made exactly 26 tool calls (24 page reads, 1 question file, 1 write), so it never opened the answers. One agent noticed families share printed content and reused a gross total across files, which a scripted per-call API run can't do.

**Lesson:** length, cross-page rules, decoys and worst-case scoring are **not** enough when marks are bold and high-contrast. Difficulty has to come from **mark subtlety and capture quality**. Next: a parameterised *subtlety ladder* (strike width, opacity and partial length; pencil vs pen; faded or partial stamps; tick size and position; page dpi; phone capture), plus a search for each model's breaking point, with a human-solvability audit at every rung. Also untested: the Claude Code image path may pass higher resolution than a real API, so confirm via `run_models.py` on real endpoints, including small open models.

### Pilot 4: realistic claim-file layout (`research/pilots/claims4.py`)
Rebuilt from public copies of the IRDAI-standard **Claim Form Part A/Part B** and a TPA **standard provider-bill format** (summary bill with heads 100000–900000; detailed break-up with Sl No / Date / Code / Particulars / Rate / Nos / Amount, including returns). Six pages per file: Part A (2 pages, handwritten block letters in box grids, inline ☐ options, corrected ticks, declaration and signature), Part B (dashed grid, Network/Non Network, seal), summary bill and detailed break-up on letterhead, with TPA marks (strike, NON-PAYABLE, handwritten "NME", "valid-RK" reinstatement, underline decoy). All names are fictional, and every page carries a "SYNTHETIC SPECIMEN" footer.

| Subject | Item acc (60 questions, 12 files) | Worst-case family acc |
|---|---|---|
| Claude Haiku | 100% | 100% |

Caveat: the transcripts for this run couldn't be read, so the no-peeking audit wasn't repeated. Two shards made 1–2 more tool calls than the minimum. The answers include page-specific reasoning.

**Lesson:** realistic layout doesn't make tasks harder on its own. With clean digital type and clear pen marks, even the small model reads everything. Difficulty must come from **capture and mark quality** (phone photo, low dpi, faint or partial marks, messier handwriting) and has to be measured on **real API endpoints** (resolution caps) and **weaker or open models**. The realistic layout stays, because judges will value the realism and Innodata will recognise the claim files.

### Pilot 5: phone capture, real APIs, multiple vendors (`capture.py`, `run_models.py` via OpenRouter and AWS Bedrock)
Same 12 realistic claim files (60 questions), captured as **phone photos** (desk, keystone tilt, lamp hotspot, hand shadow, blur, JPEG). One API call per file, all questions together.

| Model (phone capture) | Item acc | Worst-case | Bill total | Disallowed set |
|---|---|---|---|---|
| Kimi K3.1 (Bedrock) | 95% | 80% | 83% | 92% |
| Claude Haiku 5.5 (OpenRouter) | 77% | 40% | 50% | 58% |
| Nemotron VL (OpenRouter free; 8/12 files) | 48% | 47% | 12% | 38% |
| Amazon Nova Lite (Bedrock) | 48% | 27% | 0% | 0% |
| Amazon Nova 2 Lite (Bedrock) | 40% | 13% | 0% | 0% |
| Amazon Nova Pro (Bedrock) | 37% | 20% | 0% | 0% |

Controls: Nova Pro on **clean scans** scores 43% (0% on totals), so its failure isn't caused by capture. Haiku 5.5 via API on a clean scan got 5/5 (one file), against 77% on phone capture.

**Headline finding (the thesis, confirmed):** Nova models report the **printed gross total** (for example 81,524 when the answer is 73,463). They read the text and ignore the annotation layer of strikes, stamps and NME. Mid-tier models catch some marks but bind them to the wrong rows, especially the repeated per-day pharmacy lines. Only the strongest model available reached 95%.

Not tested (account access): Claude 4.5/4.6/5.5 on Bedrock (needs Anthropic's use-case form), GPT-6.x and Grok on Bedrock, and all paid OpenRouter models ($0 credit).

**Decision: GO.** The factory now separates models (95% → 37%), the failure mode is diagnosable, and phone capture is a real difficulty knob. The core idea holds once the leak gate is in place. Spend the build on compositional difficulty, not on more single-cue templates.

---

## 8. Difficulty knobs (from related work, 19 Nov)
The goal isn't "make the AI fail". It's **a difficulty dial with a measurable breaking point per model**, where every item stays human-solvable (checked by audit).

| Knob | Evidence it bites | How we apply it in claims |
|---|---|---|
| **Variant families + worst-case scoring** | DynaMath: worst-case accuracy is ≤ ~50% of average-case for all 14 VLMs ([Zou et al., ICLR'25](https://arxiv.org/abs/2411.00836)) | Expand each twin pair into a family of 6–10 seeded variants (which row is struck, which box ticked, amounts). A family counts as solved only if every variant is right. This costs nothing in realism. |
| **Density / long lists** | SynthDocBench: lost-in-the-middle bias ([2607.10400](https://arxiv.org/abs/2607.10400)); Invoice Haystack: visually homogeneous pages are hard ([2606.25343](https://arxiv.org/abs/2606.25343)) | 30–60-line pharmacy and consumables bills; cue placed in the middle third |
| **Cue size vs page size** | Accuracy falls by up to 46% as the visual subject shrinks; HR-Bench: accuracy drops as resolution falls ([HR-Bench / DC²](https://arxiv.org/abs/2408.15556)) | Render a full A4 page at 300 dpi, so the API downscales it and ticks and strikes become a few pixels |
| **Multi-page, cross-page** | MMLongBench-Doc: GPT-4o 44.9% F1 on ~47-page documents ([2407.01523](https://arxiv.org/abs/2407.01523)) | 6–12-page claim file: pre-auth approval on p2, bill on p5–7, NON-PAYABLE stamp on p8, signature on p11 |
| **Look-alike marks / distractors** | MMVP: near-identical pairs break GPT-4V on orientation and counting patterns ([Tong et al.](https://arxiv.org/abs/2401.06209)) | Underline vs strike, tick vs cross (where the legend says X = No), struck-then-initialled "valid", a pencil tick vs an ink tick, a tick outside the box nearer the other label |
| **Multi-hop rules** | CharXiv: reasoning questions are far harder than descriptive ones ([2406.18521](https://arxiv.org/abs/2406.18521)) | Eligibility = network ∧ signed ∧ (accident → FIR box ticked) ∧ date within the policy period; room-rent cap with proportionate deduction on linked items |
| **Capture realism** | OCR-Robust: charts and tables are the most fragile; clean accuracy doesn't predict robustness ([2606.26041](https://arxiv.org/abs/2606.26041)) | Augraphy phone-photo pipeline: perspective, shadow, fold, 90° rotation, partial crop |
| **Prior conflict** | VLMs-are-Biased: ~2% on counterfactual counts ([2505.23941](https://arxiv.org/abs/2505.23941)) | Valid but unusual states: claim approved despite "accident = Yes", NON-PAYABLE stamped on the surgeon fee |

**Calibrating difficulty honestly:** fit IRT difficulty and discrimination per item across 4–6 models ([Lost in Benchmarks?](https://arxiv.org/abs/2505.15055), [Fluid Benchmarking](https://arxiv.org/abs/2509.11106)). If items are selected *because* a model failed them, use a different model for selection than for reporting, and disclose it.

**Closest existing projects:** synthetic invoices with exact ground truth ([Synthetic_Doc_Parsing](https://github.com/tmnestor/Synthetic_Doc_Parsing)), [ExtractBench](https://arxiv.org/abs/2607.29677) (programmatic long lists plus human-verified scans), [SynthDocBench](https://arxiv.org/abs/2607.10400) (hidden metadata as ground truth). None of them uses twins, OCR-leak gating, visual-edit channels or claim-domain rules. That's our gap.

---

## Sources
- [MMStar, Chen et al. NeurIPS 2024](https://arxiv.org/abs/2403.20330)
- [Vision Language Models are Biased, Vo et al. ICLR 2026](https://arxiv.org/abs/2505.23941)
- [Vision Language Models are Blind, Rahmanzadehgervi et al.](https://arxiv.org/abs/2407.06581)
- [NaturalBench, Li et al. NeurIPS 2024](https://arxiv.org/abs/2410.14669)
- [CharXiv, Wang et al. NeurIPS 2024](https://arxiv.org/abs/2406.18521)
- [CheckboxQA, Snowflake AI Research 2025](https://arxiv.org/abs/2504.10419)
- [Do VLMs Read or Rewrite, Amazon Science](https://cdn.amazon.science/22/c4/5f90abc14ef6b4518ad3e1025112/scipub-approval152129-46367935-do-vlms-read-or-rewrite.pdf)
- [Protecting MLLMs against misleading visualizations, Tonglet et al.](https://arxiv.org/abs/2502.20503)
- [OCR-Robust, 2026](https://arxiv.org/abs/2606.26041) · [Devanagari OCR-VLM stress test, 2026](https://arxiv.org/abs/2606.29213)
- [Notes on Applicability of GPT-4 to Document Understanding](https://arxiv.org/abs/2405.18433)
- [SynthDocBench, COLM 2026](https://arxiv.org/abs/2607.10400)
- [LAVE: LLM-assisted VQA evaluation](https://arxiv.org/abs/2310.02567) · [Medical VQA judge calibration](https://arxiv.org/abs/2604.02543)
- [Vision-language leaderboard (saturation)](https://awesomeagents.ai/leaderboards/vision-language-benchmarks-leaderboard/) · [Practitioner report on document VLM failures](https://tianpan.co/blog/2026-04-19-vision-model-failure-modes-document-ai)
- Innodata: [Document Intelligence](https://solutions.innodata.com/document-intelligence) · [GenAI T&E Platform](https://innodata.com/innodata-unveils-genai-test-evaluation-platform/) · [LCCI benchmark](https://innodata.com/benchmarks/long-context-llm/) · [Q2 2026 earnings](https://www.nasdaq.com/articles/innodata-q2-earnings-call-highlights) · [Offerings overview](https://info.innodata.com/hubfs/Innodata%20Offerings%20Overview.pdf)
