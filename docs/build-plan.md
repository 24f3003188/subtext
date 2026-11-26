# SUBTEXT: Build Plan (engineering, end to end)
**Innodata AI Hackathon · Track 2: Visual Task Factory · submission due Sun 6 Dec 2026**
Scope: everything except the landing page and UI (the design spec comes later). The backend and data contracts the UI will consume *are* in scope (§9).

> **FINAL (19 Nov 2026).** Builder: solo (you + Claude; solo entry confirmed with the organisers). Model budget: **hard cap $35** from AWS credits ($134 available, ≈ $0.79 spent). Handwritten pharmacy bill: **in scope**. Build starts 20 Nov.

---

## 0. What we're building, in one paragraph
**SUBTEXT is a reusable task factory for one real, high-stakes visual problem: reading the *annotation layer* of Indian health-insurance claim files.** It generates fictional but layout-faithful claim files (IRDAI-style Claim Form Part A/B, summary bill, detailed break-up, plus handwritten pharmacy bills and TPA letters later). It applies the marks that decide money: corrected ticks, strikes, NON-PAYABLE stamps, "NME", reinstatement initials, signatures. It captures them like the real world does (scan, fax, phone photo) and asks typed questions whose answers are **computed by a solver before the image exists**. Every task passes automatic validity gates. Models are evaluated through one runner (Bedrock, OpenRouter, any OpenAI-compatible endpoint, local Ollama). The scorer then goes beyond accuracy: **counterfactual error attribution** names *why* each wrong answer is wrong (ignored stamps, off-by-one row binding, missed reinstatement...).

## 1. Evidence so far (why this is worth building)
| Pilot | What it showed |
|---|---|
| 1–2 (single cues, clean) | Bold single cues are easy for frontier models. OCR artifacts leak marks, so the necessity proof uses the printed text layer, and OCR leakage is reported as a finding |
| 3–4 (multi-page, realistic layout, clean) | Claude Haiku/Opus at 100%. Realism alone doesn't create difficulty |
| **5 (phone capture, real APIs, 6 models)** | **Kimi K3.1 95% → Haiku 5.5 77% → Nemotron 48% → Nova Lite 48% → Nova 2 Lite 40% → Nova Pro 37%.** Nova models return the *printed gross total*, ignoring every mark. Nova Pro is also weak on clean scans (43%), so the failure is the annotation layer, not the photo |

| **5b (Claude on Bedrock, clean vs phone, same 12 files)** | **Sonnet 4.6: 98% clean → 77% phone** (bill total 92% → 33%, disallowed set 100% → 50%), a clean capture effect on a strong model. Haiku 4.5: ~50% on both (fails totals even when clean) |

**Error modes already visible** (the wrong bill totals, by hand; to be automated as attribution §3.8):
- **Nova Pro / Lite / 2 Lite:** every wrong total is exactly the printed gross (114,549 / 81,322 / 81,524). H1, annotation-blind.
- **Haiku 4.5:** totals land a few thousand below gross. It catches some marks and misses most (H2–H4 mix).
- **Sonnet 4.6 on phone photos:** totals within a few hundred to a few thousand of the truth. It misses or misbinds one or two lines (H7-like).
- **Kimi K3.1:** 2/12 wrong.

So different models fail in *different, nameable* ways, which is exactly what the attribution engine is for.

Open risks carried into the build: n is small (12 files); Claude/GPT access on Bedrock is pending; clean-vs-phone control is thin for strong models. §11 handles them.

---

## 2. System architecture

```
                 ┌──────────────────────── subtext (python package) ────────────────────────┐
 config/*.yaml ─▶│ spec ─▶ rules ─▶ questions ─▶ render ─▶ capture ─▶ validate ─▶ package    │─▶ tasks/<run_id>/
 (seeds, knobs)  │  │        │          │           │          │           │                 │    manifest.json
                 │  └─ family/variant sampler        │          │           └─ gate reports   │    tasks.jsonl
                 │                                   └─ 2 layers: printed + annotations     │    images/
                 └──────────────────────────────────────────────────────────────────────────┘
                                                        │
                        eval (providers, batching, cache, budget) ─▶ results/<run_id>/<model>.jsonl
                                                        │
                        score (checkers, metrics, attribution, IRT) ─▶ findings/<run_id>/report.json
                                                        │
                        report (static HTML + charts)   api (FastAPI for the future UI)
```

**Key design decisions (and why)**
| Decision | Choice | Why |
|---|---|---|
| Renderer | Pure PIL, two layers (printed, annotation) | No browser dependency, deterministic, fast (~0.3 s/page). The layers give pixel-exact "with/without marks" diffs for gates G2/G4 |
| Truth | Solver over a typed spec, never an LLM | Validity criterion (25%): answers verified independently of any model |
| Variation unit | *Family* (fixed print) × *variant* (marks) | Twins prove the marks decide the answer. Worst-case family scoring (DynaMath) |
| Rules location | In the question (rule packs), not on the page | Mirrors real TPA processing. Swapping rule packs changes reasoning without new art |
| Model access | One runner, pluggable providers | Organiser endpoints are unknown, so we're vendor-neutral by design |
| Scoring | Typed deterministic checkers | No LLM judge (avoids judge disagreement, which ran 0.56–0.96 recall in the literature) |

---

## 3. Module-by-module spec

### 3.1 `spec/`: domain model and sampler
- **pydantic models:** `Policy(policy_no, sum_insured, period, room_rent_cap, copay)`, `Patient`, `Hospital(name, address, regn, network_status)`, `Admission(doa, dod, type, cause, injury_cause)`, `BillLine(sl, date, code, particulars, rate, nos, amount, head)`, `ClaimFile(pages[], lines[], form_fields{})`.
- **Annotation layer:** `Mark(kind, target, page, style)`, where kind ∈ {tick, scribble_cancel, strike, stamp_nonpayable, nme, valid_reinstate, underline, signature, seal, highlight, circle_query}. `target` is a semantic reference (a bill line `sl`, a form option `section.field.option`), not pixels.
- **Sampler:** `sample_family(seed, knobs)` and `sample_variants(family, n, seed, constraints)`. Constraints enforce answer diversity inside a family (both cashless outcomes present, ≥2 distinct totals) and mark placement policy (≥1 mark in the middle third, ≥1 mark on a *repeated-particular* row, the hardest binding case seen in pilots).
- Bill catalogue in data files: codes 100000–900000 (standard provider-bill heads), realistic Indian drug and consumable names, per-day pharmacy issues, return lines with negative quantities.

### 3.2 `rules/`: declarative rule packs + solver
Rule packs are YAML, each with an id and a hash recorded in every task.

| Pack | Content | Purpose |
|---|---|---|
| `tpa_std` | strike / NON-PAYABLE / NME → disallowed; "valid" initials → reinstated; underline → no effect | Baseline (used in pilots) |
| `tpa_alt` | X-mark in the margin → disallowed; circled amount → *queried* (payable but listed); NME → disallowed | Same pixels, different semantics: tests rule-following vs pattern-matching |
| `room_cap` | Fictional policy rule: room rent above a cap → proportionate deduction on linked heads (nursing, RMO), stated in the question | Multi-hop arithmetic across pages |
| `cashless` | network ∧ insured signed ∧ (RTA → FIR ticked) ∧ admission within policy period | Cross-form multi-hop |

`solve(claim_file, pack, question)` → typed answer plus an **evidence trace** (the list of marks and fields the answer depends on). The trace drives gates (G4 checks only answer-relevant marks) and attribution (§3.8).

### 3.3 `questions/`: typed templates
Each template has `id, answer_type ∈ {bool, enum, number, set, date, cannot_determine}, reasoning_tag (R1 read … R6 abstain), channels (C1 tick, C2 edit, C3 overlay, C4 binding), rule_pack, text`. Target is 12–15 templates, for example:
- R3 total admissible (number) · R2 disallowed Sl set (set) · R2 lines *queried* under `tpa_alt` (set)
- R4 cashless eligible (bool) · R4 which cashless condition fails (enum: network/signature/FIR/period/none)
- R1 room category after correction (enum) · R1 handwritten date of admission (date) · R1 total claimed written in Part B (number)
- R5 consistency: does the Part B claimed amount equal the bill's gross total? (bool) · does the summary-bill head total equal the break-up sum for head 400000? (bool)
- R6 abstain: the answer-relevant mark is destroyed by capture (gate G4 relabels) → `CANNOT_DETERMINE`

Paraphrase variety comes from 3 hand-written phrasings per template, chosen by seed. There are no LLM paraphrases, so there's no drift.

### 3.4 `render/`: page templates (extend `research/pilots/claims4.py`)
Existing: Part A p1/p2, Part B, summary bill, detailed break-up.
To add (priority order):
1. **Handwritten pharmacy bill** (small-chemist style: hand-filled rows, carbon-copy look). This is the realistic hard case where handwriting carries the amounts.
2. **TPA query/deduction letter** (typed letter that references Sl numbers; a cross-document consistency question).
3. Discharge summary (diagnosis, dates; distractor text).

Handwriting engine: 3 fonts (Ink Free, Segoe Print, a handwriting TTF under SIL OFL from Google Fonts), per-glyph jitter, slant, pen colours (blue/black ballpoint), stroke-weight variance. Mark styles carry *subtlety* parameters (§5): stroke width, opacity, length fraction, angle, pencil vs pen.
Every page carries the "SYNTHETIC SPECIMEN" footer and uses only fictional entities. This is non-negotiable (§10).

### 3.5 `capture/`: capture profiles (extend `research/pilots/capture.py`)
`clean`, `scan` (rotation, blur, lamp shading, JPEG), `fax` (binarise, 200 dpi), `phone(strength 0–1)` (desk, keystone, hotspot, hand shadow, defocus, noise, JPEG), plus to add: `fold/crumple`, `low_light`, `partial_crop` (edge cut, which tests abstention), `rot90`. Geometry is separated from photometry so mark bounding boxes can be warped exactly (already implemented).

### 3.6 `validate/`: validity gates (the 25% criterion)
| Gate | Check | On failure |
|---|---|---|
| G1 solver determinism | re-solve from the serialised spec gives the same answer | drop and log |
| G2 render integrity | every annotation bbox inside the page and inside its target band; stamp/NME/initials overlap exactly one row; option ticks overlap exactly one box | re-render with a new placement seed (max 3), then drop |
| G3 printed-layer identity | printed layer identical across a family's variants (hash of printed layer) | hard fail (bug) |
| G4 evidence survival | for every answer-relevant mark, the ink difference (with vs without marks, same capture seed, warped bbox) exceeds a threshold | relabel to `CANNOT_DETERMINE` if the question allows abstention, else drop |
| G5 blind baselines | text-only LLM given the printed text layer (no pixels) at ≈ chance on twins; Tesseract OCR-leak rate reported | flag template; report |
| G6 human audit | stratified sample of **100 items annotated blind by you** (CLI tool, answers hidden); disagreements adjudicated against the evidence trace. Claude doesn't annotate, because a model can't serve as the human ceiling | fix the template/renderer bug; report residual error |
| G7 schema | package validates against the JSON Schema | hard fail |

Every task stores its gate results. The run manifest stores pass and drop rates per gate. That's the "validation evidence" deliverable.

### 3.7 `package/`: task format
```
tasks/<run_id>/manifest.json   generator git sha, config hash, rule-pack hashes, seed, counts, gate stats
tasks/<run_id>/tasks.jsonl     one line per question:
  {id, file_id, family, variant, pages:[...png/jpg], capture:{profile,strength,seed},
   question, answer_type, answer, rule_pack, reasoning_tag, channels[], evidence_trace[...],
   gates:{G1..G7}, difficulty_knobs{...}}
tasks/<run_id>/images/          page images
tasks/<run_id>/private/         answers + traces (excluded from the "blind" export)
```
Exports: a blind bundle (questions and images only), a Hugging Face `datasets` folder, and a sample pack for judges (about 20 files, all levels).
**Contamination control:** every evaluation can use a *fresh seed*, so test items have never existed before.

### 3.8 `score/`: metrics and counterfactual error attribution
**Checkers:** number (exact after normalisation), set (exact plus Jaccard), enum/date (normalised exact), bool, abstain.
**Metrics:** item accuracy; **worst-case family accuracy**; twin consistency; heatmaps by channel × reasoning × capture level; calibration (ECE from self-reported confidence); abstention precision/recall on R6; degradation slope vs capture strength; bootstrap 95% CIs; IRT difficulty and discrimination per item across models.

**Counterfactual attribution (the "findings" engine).** For each wrong answer, re-run the solver under perturbed hypotheses and label the error with whichever hypothesis reproduces the model's answer exactly:
| Hypothesis | Perturbation | Pilot evidence |
|---|---|---|
| H1 ignore annotations | solve with no marks (= printed gross) | Nova Pro returned 81,524 = gross |
| H2/H3/H4 ignore stamps / strikes / NME | drop one mark type | — |
| H5 missed reinstatement | treat "valid" as disallowed | — |
| H6 underline-as-strike | treat underline as disallowed | — |
| H7 row binding ±1 | shift each mark one row up or down | repeated-particular rows |
| H8 missed return lines | exclude negative lines | — |
| H9 internal inconsistency | model's own disallowed set ≠ its own total | — |
| H10 cashless subtypes | cancelled box counted / signature missed / FIR rule skipped | — |
For set answers, every extra or missing Sl is classified by the mark type on that row. Output: an error-mode distribution per model. This is the "strengths and weaknesses" deliverable, written up as tables and short findings.

**Difficulty calibration:** fit 2PL IRT across all models; report items by difficulty band; keep a frontier slice where ≤2 models succeed.

### 3.9 `eval/`: model runner (extend `research/pilots/run_models.py`)
- **Providers:** OpenAI-compatible (OpenRouter, organiser, Ollama), **Bedrock Converse** (done), native Anthropic and Gemini (optional).
- **Protocol (versioned):** temperature 0; one call per document containing all its questions (5× cheaper; validated in pilot 5); fixed system prompt; JSON answers `{id, answer, confidence}`; tolerant parser (fixed after Nova returned a different shape). A *per-question mode* is kept for an ablation on a subset (does batching change accuracy?).
- **Cache** keyed by sha256(model, prompt version, image hashes, questions) → re-runs are free and the results are reproducible.
- **Budget guard:** pre-run cost estimate (tokens/page × pages × price), a hard `--max-usd`, small `max_tokens`, and capped reasoning tokens. Lessons learned: OpenRouter reserves credit for max_tokens × in-flight calls; kill zombie processes from PowerShell, not `pkill`.
- **Repeat runs:** k = 3 on a 20-file subset to measure answer stability (report flip rate).

### 3.10 `report/` and `cli`
`subtext generate --config configs/main.yaml` · `validate` · `eval --models configs/models.yaml --max-usd 15` · `score` · `report` · `audit` (CLI human annotation) · `demo --seed 7` (one file end to end: render → capture → ask 2 models → checker verdicts → attribution).
Report = a static HTML (no framework) produced from `report.json`, so the later UI can reuse the same JSON.

---

## 4. End-to-end flow (what happens on `make all`)
1. Load config → sample N families × M variants → solve every question (truth plus traces).
2. Render the printed layer once per family; render the annotation layer per variant; compose.
3. Apply capture profiles (clean + phone at a ladder of strengths; scan/fax subset).
4. Run gates G1–G4, G7 automatically → relabel or drop → write the package and manifest.
5. G5 blind baselines (text-layer LLM + OCR) on a subset → stored.
6. Evaluate models (cache, budget guard) → raw results.
7. Score → metrics, worst-case, attribution, IRT → `report.json` → HTML report.
8. Export the judge sample pack and the blind bundle.

---

## 5. Difficulty dial (knobs and levels)
| Knob | L0 (easy) | L2 | L4 (hard) | Status |
|---|---|---|---|---|
| Capture | clean | scan | phone strength 1.0 | phone built |
| Bill length | 20 lines | 35 | 60 lines, 3 pages | partly |
| Repeated particulars | none | per-day pharmacy | dense repeats + returns | built |
| Mark subtlety | thick pen, full row | thinner | pencil, 40% length, faint stamp | to build |
| Mark-type mix | strike only | + stamp, NME | + reinstatement, underline, circle-query | built (tpa_alt to add) |
| Rule complexity | 1 rule | cashless 3-way | room-cap proportionate deduction | to build |
| Handwritten amounts | none | Part A only | handwritten pharmacy bill | to build |

**Breaking-point search:** for each model, bisect capture strength (and later subtlety) on a 20-file subset to find the level where accuracy falls below 50%. Report it as one number per model ("robust up to phone 0.6").

---

## 6. Evaluation plan for the submission
**Datasets**
- Main set: 24 families × 5 variants = **120 files** × {clean, phone 1.0} = 240 documents, 5–8 questions each.
- Ladder set: 20 files × phone {0, 0.25, 0.5, 0.75, 1.0}.
- Judge sample pack: 20 files with all levels, answers and traces.

**Models (subject to access):** Bedrock: Kimi K3.1, Nova Pro / Lite / 2 Lite, Claude Haiku 4.5 and Sonnet 4.6 (use-case form submitted), GPT-6.x if access is granted. Local: Qwen2.5-VL 3B via Ollama (free, the weak end). Organiser models when they arrive.

**Budget: hard cap $35** (AWS Bedrock, ap-southeast-2). Bedrock doesn't return cost per call, so the runner keeps a **cost ledger**: tokens × a per-model price table in `configs/models.yaml` (copied from the Bedrock pricing page on day 1), appended to `results/ledger.jsonl`. Every `eval` checks `ledger_total + estimate ≤ 35` before it starts, and stops mid-run if the cap is reached.

| Use | Docs | Models | Est. |
|---|---|---|---|
| Dev iterations (smoke tests, gate tuning) | ~150 | Nova Lite / 2 Lite, Haiku 4.5 | $3 |
| Main set (120 files × clean + phone) | 240 | Nova Lite, Nova 2 Lite, Nova Pro, Haiku 4.5, Kimi K3.1 | $14 |
| Main set, strong model | 120 (stratified half) | Sonnet 4.6 | $6 |
| Ladder (20 files × 5 strengths) | 100 | Sonnet 4.6, Kimi, Nova Pro | $5 |
| Repeat-stability (k=3) + batching ablation | 60 | Sonnet 4.6, Nova Pro | $3 |
| Reserve | | | $4 |
| **Total** | | | **≤ $35** |

Free extras: local Qwen2.5-VL 3B via Ollama (weak end of the spectrum); organiser models if they provide credits.

---

## 7. Repository layout and engineering standards
```
subtext/  spec/ rules/ questions/ render/ capture/ validate/ package/ eval/ score/ report/ api/ cli.py
configs/  main.yaml  ladder.yaml  models.yaml  rule_packs/*.yaml
data/     catalogue/*.csv  fonts/ (OFL only, licences included)
tests/    test_solver.py test_rules.py test_gates.py test_checkers.py test_attribution.py test_render_golden.py
pilot/    (frozen pilot scripts: provenance for the write-up)
docs/     TECHNICAL.md (architecture, gates, findings, limitations, reused components, manual steps)
```
- Python 3.13, `pyproject.toml`, `ruff`, `pytest`. Golden-image tests (hash of a rendered page per seed).
- GitHub Actions: lint + tests + `subtext generate --small && validate` on every push (no API calls in CI).
- `.env` never committed (`.gitignore` already covers it). The hackathon FAQ line "include API keys" is treated as a typo; we ship `.env.example`.
- Reproducibility: `make reproduce SEED=2026` rebuilds the dataset, gates and report from scratch (eval served from cache).

---

## 8. Mapping to the judging criteria
| Criterion | Artifact that proves it |
|---|---|
| Implementation 25% | `make all` end to end; multiple templates, rule packs and capture profiles; CI; reproducible seeds |
| Validity 25% | Solver truth + evidence traces; gates G1–G7 with pass/drop stats; printed-layer twin identity; text-only baseline at chance; human audit agreement |
| Variation 20% | Channel × reasoning × rule pack × capture grid; same pixels under different rule packs; worst-case family scoring |
| Originality 15% | Annotation-layer focus (no existing benchmark isolates strikes, stamps, reinstatement); counterfactual error attribution; OCR-leak finding; honest limitations |
| Impact 15% | Real Indian claim workflow, money-deciding marks; findings like "model X ignores every annotation and pays the gross bill"; 3-minute demo |

---

## 9. Backend contract for the future UI (UI itself out of scope)
FastAPI, JSON only:
- `POST /runs/generate {config}` → run_id · `GET /runs/{id}` (status, gate stats) · `GET /runs/{id}/files/{file_id}` (page URLs, questions, answers, evidence traces with bboxes for overlay)
- `POST /runs/{id}/eval {models[], max_usd}` · `GET /runs/{id}/results` (metrics, heatmaps, attribution, per-item verdicts)
- `GET /demo/{seed}` (single-file walkthrough payload)
Jobs are processed by a simple in-process worker queue. All payloads come from the same `report.json` and `tasks.jsonl`, so the UI is just a view.

---

## 10. Responsible use
Fictional insurer, hospital and people only; a "SYNTHETIC SPECIMEN – not a valid insurance document" footer on every page; no real logos, registration numbers or PAN (masked placeholder); no real personal data. The generator is published for evaluation, and the README states it must not be used to fabricate claims.

---

## 11. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Frontier models ace everything (ceiling) | Difficulty dial + breaking-point search; the frontier slice; attribution still explains residual errors |
| Model access or budget (pilot 5 lost 5 models to credits) | Bedrock confirmed working; budget guard; local Qwen; per-provider fallbacks |
| Renderer bugs create invalid items (pilots found 3) | Gates G2/G4 + golden tests + human audit before the final run |
| Small-n noise | 120 files + bootstrap CIs + k=3 repeat subset |
| "Synthetic isn't real" critique | Side-by-side layout reference to the public standard forms; phone capture; honest limitations section |
| Batching artefact | Per-question ablation on a subset |

---

## 12. Timeline (20 Nov → 6 Dec), solo: you + Claude
**Who does what:** Claude writes the code, tests, runs and drafts the write-up. **You** review each day's result (≈30–45 min), make the judgement calls, do the human audit (G6, about 2 h), plug in the UI from your design spec, record the demo, and submit. Each day ends with something runnable plus a 5-line status note.

| Day | Date | Deliverable (definition of done) | Your part |
|---|---|---|---|
| 1 | Thu 20 Nov | Repo skeleton: `subtext/` package, `pyproject`, CI, `.env.example`, git init. Port `spec` + `tpa_std` solver + bill catalogue with unit tests | review structure |
| 2 | Fri 21 Nov | Two-layer renderer ported (Part A/B, summary, break-up); golden-image tests; capture profiles clean/scan/phone ported | eyeball 3 renders |
| 3 | Sat 22 Nov | Gates G1–G4, G7 + package writer + `subtext generate/validate`; 12-file run passes | — |
| 4 | Sun 23 Nov | Runner ported (Bedrock + OpenAI-compatible + Ollama), cache, **cost ledger + $35 cap**; checkers + worst-case scoring | confirm Bedrock prices |
| 5 | Mon 24 Nov | **Attribution engine H1–H10** + tests; reproduce the pilot-5 error modes automatically (gate: Nova = H1) | sanity-check findings |
| 6 | Tue 25 Nov | Rule packs `tpa_alt`, `cashless`, `room_cap`; question templates to 12 | — |
| 7 | Wed 26 Nov | **Handwritten pharmacy bill** page + mark-subtlety knobs | eyeball realism |
| 8 | Thu 27 Nov | Capture ladder + fold/low-light/partial-crop; G5 blind baselines (text-layer LLM, OCR leak) | — |
| 9 | Fri 28 Nov | **Main run v1**: 120 files × 2 levels, all models within budget | **human audit, 100 items (~2 h)** |
| 10 | Sat 29 Nov | Fix issues found by the audit/gates; regenerate; rerun only invalidated items (cache) | review fixes |
| 11 | Sun 30 Nov | Findings: metrics, CIs, IRT, error-mode tables, ladder breaking points, stability (k=3) | pick headline findings |
| 12 | Mon 1 Dec | `report.json` + static HTML report; FastAPI endpoints (§9) for your UI | share UI design spec |
| 13 | Tue 2 Dec | **Feature freeze.** Judge sample pack; blind bundle; HF export | — |
| 14 | Wed 3 Dec | TECHNICAL.md (architecture, gates, findings, limitations, reused OSS, manual steps); README | review write-up |
| 15 | Thu 4 Dec | UI wired to the API (your design); demo dry run | **record demo** |
| 16 | Fri 5 Dec | Reproduce from a clean clone; final checks; **submit** | **submit** |
| 17 | Sat 6 Dec | Buffer (deadline) | — |

**Cut order if behind schedule:** TPA letter → room_cap pack → fold/low-light profiles → IRT → FastAPI (fall back to static report). Never cut: gates, attribution, handwritten pharmacy bill, main run, human audit.

---

## 13. Demo script (3 minutes; the UI shell comes later, the content is fixed)
1. A real-looking phone photo of a claim file; zoom on a NON-PAYABLE stamp and a "valid-RK" reinstatement (15 s).
2. "Our code wrote this file, so it knows the answer." Show the evidence trace (20 s).
3. Ask two models live: the strong one pays 73,463 ✓; the weak one pays 81,524, the printed gross (30 s).
4. Attribution: "H1, ignored every annotation", plus the error-mode chart across 7 models (40 s).
5. Validity: twin pair (same print, different marks, different answers); gate stats; text-only baseline at chance (40 s).
6. Difficulty ladder: each model's breaking point (25 s). Close on impact for claim processing (10 s).

---

## 14. Decisions (final)
| Decision | Answer |
|---|---|
| Team | Solo (you + Claude); confirmed with the organisers |
| Model budget | Hard cap **$35** (AWS Bedrock credits), enforced by the cost ledger |
| Handwritten pharmacy bill | In scope (day 7) |
| Model access | Bedrock ap-southeast-2: Kimi K3.1, Nova Pro / Lite / 2 Lite, Claude Haiku 4.5, Sonnet 4.6 confirmed. Local Qwen via Ollama. OpenRouter key retired (no credit) |
| UI | Out of scope until your design spec arrives (target 1 Dec); backend contract in §9 |
| Still open | Nothing blocking. Organiser model endpoints get added the day they arrive |
