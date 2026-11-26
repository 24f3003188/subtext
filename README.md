# SUBTEXT — does AI read the ink that decides the money?

A **visual task factory** for the Innodata AI Hackathon (Track 2). SUBTEXT generates realistic but entirely
fictional Indian health-insurance claim files — IRDAI-style Claim Form Part A/B, summary bill, detailed
break-up — marks them up the way a TPA reviewer does (strike-throughs, NON-PAYABLE stamps, "NME" notes,
"valid" reinstatements, ticks, signatures), captures them like the real world does (scan, fax, phone photo),
and asks questions whose answers are **computed by a solver before the image exists**. Models are evaluated
through one runner, and the scorer explains *why* each wrong answer is wrong.

> Every page carries a "SYNTHETIC SPECIMEN" footer; all people, hospitals and insurers are invented.
> The generator is for evaluating AI systems and must not be used to fabricate claims.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,eval]"
.venv\Scripts\subtext                     # overview of all commands
.venv\Scripts\subtext doctor              # check fonts, keys (never printed), git safety
.venv\Scripts\subtext preview --capture phone
.venv\Scripts\subtext generate --preset dev
.venv\Scripts\subtext validate runs/dev16
```

## What a package contains

* **14 question types** across reading (ticks, handwriting), binding marks to rows, aggregation, multi-hop rules
  (cashless eligibility; room-rent cap with proportionate deduction) and cross-page consistency (claimed amount vs
  bill; summary heads vs break-up), on the claim form, hospital bill and a handwritten pharmacy cash memo.
* **3 rule packs** with the same ink but different meaning (`tpa_std`, `tpa_alt`, `tpa_roomcap`), so a model has to
  follow the stated rules instead of pattern-matching "crossed out = not paid".
* **7 capture profiles**: clean, scan, fax, phone, fold, lowlight, crop. Subtle-ink options cover pencil marks,
  partial strikes and faded stamps.
* **Validity gates**:
  * G1: the solver gives the same answer every time.
  * G2: marks are drawn on the right row.
  * G3: twins are pixel-identical except for the marks.
  * G4: every deciding mark (and every row that must be checked for marks) survives capture; if not, the answer
    becomes `CANNOT_DETERMINE`.
  * G5: blind baselines.
  * G7: schema.
* **Scoring**:
  * Accuracy with file-level confidence intervals.
  * Worst-case family accuracy.
  * Counterfactual error attribution (for example "ignored the room-rent cap" or "missed:stamp_nonpayable@6").
  * Per-mark recall.
  * Two free baselines a model must beat: `~printed-only`, a perfect reader blind to the reviewer's ink, and
    `~majority`.

**How it works, how answers are validated, and findings:** see [TECHNICAL.md](TECHNICAL.md).

## Commands

| Group | Command | What it does |
|---|---|---|
| Build | `generate` | Build a validated task package. Every setting is a flag (`subtext help generate`) and the fully resolved settings are written to the run's manifest, so any run can be reproduced exactly |
| | `preview` | Render one claim file with any options |
| | `validate` | Re-check a package: schema, re-solved answers, images, blind/private consistency, answer leaks |
| Evaluate | `probe` | Check model access with a near-free call |
| | `eval` | Ask models the blind questions: one call per document, cached, budget-capped |
| | `score` | Accuracy (with CI), worst-case family accuracy, breakdowns, and counterfactual error attribution |
| | `budget` | Money spent so far against the cap |
| | `audit` | Human check (G6): you answer a stratified sample from the images alone; `--report` scores agreement with the reference answers |
| Share | `snapshot` | Save a run's answers/results (no images) to a git-friendly folder |
| Setup | `doctor` | Setup check (`--probe` also tests model access) |

## Showcase results (cached)

`configs/showcase.yaml` defines the fixed package used for the submission. Model answers for it are committed
in `showcase/`, so anyone can re-score them **without calling any model**:

```powershell
.venv\Scripts\subtext score showcase                # offline, free
.venv\Scripts\subtext generate --preset showcase    # rebuild the identical images from the seed
```

Everyone else has full freedom: any seed, size, rule pack, mark mix, capture profile or model.

## Fonts and reproducibility

All text is drawn with fonts bundled in `subtext/data/fonts`: Arimo, Kalam, Caveat and Shadows Into Light, all
under the SIL Open Font License (licence files alongside). Pages therefore render identically on Windows, macOS
and Linux, and a preset's seed rebuilds the exact same images anywhere.

## Keys and safety

* Keys go in a local `.env` (copy `.env.example`). `.env` is git-ignored; `tests/test_secrets.py` fails if any
  tracked file contains a key. Resource names that identify you are referenced as `${VAR}` from `.env`.
* `configs/models.yaml` lists providers: Azure AI Foundry, AWS Bedrock, any OpenAI-compatible endpoint, or a
  local model via Ollama. A global cost ledger enforces a hard budget cap.

## Layout

```
subtext/     the package: spec, rules, questions, render, capture, validate, package, eval, score, cli
configs/     run presets (dev, showcase) and model list
tests/       unit + integration tests (pytest)
docs/        build plan; research and pilot findings
research/    pilot scripts and their recorded results (provenance for the findings)
```
