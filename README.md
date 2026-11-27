# SUBTEXT

**Does AI read the ink that decides the money?**

SUBTEXT builds realistic, fully synthetic health-insurance claim files, marks them up the way a claims reviewer
does, photographs them the way they arrive in real life, and asks AI models questions whose correct answers are
known in advance. It then shows exactly where each model goes wrong.

Built for the Innodata AI Hackathon 2026, Track 2: Visual Task Factory.

![The SUBTEXT command-line tool](docs/figures/cli_home.gif)

---

## The problem

When a hospital sends an insurance claim, a reviewer goes through the paperwork with a pen. They strike out items
that won't be paid, stamp some lines NON-PAYABLE, write "NME" (non-medical expense) next to others, and tick boxes
on the claim form. **Those marks decide how much money is paid.**

Software that only reads the printed text never sees them: a struck-out line and an untouched line look the same to
it. As insurers start using AI to read claims, a model that ignores the pen marks will pay the wrong amount, and
nobody will notice unless someone checks.

SUBTEXT measures whether a model actually reads those marks.

## How it works

![How one task is made](docs/figures/pipeline.png)

1. **Write the claim first.** A claim (patient, hospital, bill lines, reviewer marks) is generated from a random
   seed, together with a set of review rules.
2. **Compute the answers before drawing anything.** A rule engine works out the correct answer to every question
   from the claim itself. No person and no AI labels anything, so the answers can't be wrong because of a
   labeller.
3. **Draw the pages.** Claim forms, bills and a handwritten pharmacy receipt are drawn with realistic handwriting,
   pen strokes, stamps, seals and signatures.
4. **Photograph them.** Each page is turned into a clean scan, a phone photo on a desk, a folded letter, a photo in
   dim light, or a photo with part of the page cut off.
5. **Check that every question can still be answered.** If the photo hides or blurs the mark an answer depends on,
   the correct answer becomes "cannot determine", so a model is never marked wrong for something it couldn't see.
6. **Ask the models and explain their mistakes.** Every wrong answer is traced back to its cause, for example
   "missed the NON-PAYABLE stamp on line 6" or "ignored every mark and paid the printed total".

### Twins: the same words, different ink

![Twins share every printed word; only the ink differs](docs/figures/twins.png)

Every claim comes in several versions that are identical except for the reviewer's marks. The printed text is the
same, so the only way to answer all versions correctly is to read the ink. A model gets credit for a claim only if it
answers every version correctly.

### What a page looks like

![One bill page under four kinds of photo](docs/figures/samples.png)

## What we found

We built a fixed test set of **320 documents and 3,840 questions** and asked three models. The scores below are on
the same 1,560 questions (Claude Haiku 5.5 answered a 126-document sample; both GPT models answered everything).

| | Accuracy | Bill totals and line lists | Reads handwritten "NME" notes |
|---|---|---|---|
| Claude Haiku 5.5 | **83%** | about half right | 86% |
| GPT-4.1 | 61% | **none right** | 29% |
| GPT-4.1-mini | 60% | **none right** | 32% |
| A reader that sees the printed text but no ink | 46% | none right | 0% |

![Accuracy on the same questions](docs/figures/accuracy.png)

* **The GPT models barely use the ink.** GPT-4.1 beats a reader that cannot see any marks by only 14 points, and
  never got a single bill total or list of disallowed lines exactly right.
* **Photo quality matters.** Claude Haiku 5.5 is almost perfect on clean scans (99%) but drops to 75-85% on phone
  photos, folded pages, dim light and cropped shots.
* **No model says "I can't tell".** When a photo had destroyed the evidence, the GPT models still gave a confident
  answer every single time.

The full write-up, with method, validation and every chart, is in **[TECHNICAL.md](TECHNICAL.md)**.

---

## Quick start

You need Python 3.11 or newer.

```powershell
git clone https://github.com/24f3003188/subtext.git
cd subtext
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,eval,docs]"
.venv\Scripts\subtext
```

On macOS or Linux, use `.venv/bin/` instead of `.venv\Scripts\`.

Activate the environment (`.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` elsewhere), then try:

```powershell
subtext doctor                     # checks your setup (fonts, keys, git safety)
subtext preview --capture phone    # draws one claim file as phone photos
subtext generate --preset dev      # builds a small test set of 16 claim files
subtext score showcase             # re-scores our saved results, no model needed
```

![Building a small test set](docs/figures/cli_generate.gif)

![Scoring the saved results](docs/figures/cli_score.gif)

## Commands

| Command | What it does |
|---|---|
| `subtext generate` | Builds a test set: claim files, questions, correct answers and page images. Every setting is an option (`subtext help generate`) and is saved with the output, so any run can be repeated exactly |
| `subtext preview` | Draws one claim file so you can look at it |
| `subtext validate` | Re-checks a test set: answers, images, and that no answer leaks into a question |
| `subtext models` | Lists, adds, removes and switches models on or off, without editing any file |
| `subtext probe` | Checks that your model keys work, with a tiny, near-free call |
| `subtext eval` | Asks models the questions. Answers are cached and spending is capped |
| `subtext score` | Scores the answers and explains the mistakes |
| `subtext budget` | Shows how much has been spent against the cap |
| `subtext audit` | Lets a person answer a sample of questions from the images, as an independent check of the answers |
| `subtext snapshot` | Saves a run's results (without images) in a form that fits in git |
| `subtext doctor` | Checks fonts, keys (never printed) and git safety |

## Reproduce our results

Our test set and every model answer are saved in [`showcase/`](showcase/).

```powershell
subtext score showcase                # re-scores the saved answers, free
subtext generate --preset showcase    # rebuilds the identical 320 documents from the same seed
python docs/figures/make_figures.py   # redraws every chart
```

The same seed produces the same images on Windows, macOS and Linux, because the fonts ship with the project.

## Test your own models

Manage models straight from the command line. No file editing needed.

```powershell
subtext models                      # show every model, whether it runs by default, and whether its key is set
subtext models services             # services the tool already knows, and the key name each one needs
subtext models add sonnet anthropic/claude-sonnet-5.5 --via openrouter --price-in 3 --price-out 15 --probe
subtext models disable gpt-4.1-mini # stop running a model by default (enable turns it back on)
subtext models remove sonnet
```

Known services include OpenAI, OpenRouter, Google Gemini, xAI, Azure AI Foundry, AWS Bedrock and a model running
on your own computer through Ollama. Any other OpenAI-compatible service works with `--base-url` and `--key-env`.
`--probe` checks the new model's access straight away with a near-free call.

Put the key itself in a local `.env` file (copy `.env.example`). That file is never committed, and a test fails if
a key ever appears in a tracked file. Every answer is cached, so adding a model later costs only that model's calls,
and a spending cap stops a run before it goes over budget. The model list lives in
[`configs/models.yaml`](configs/models.yaml) if you prefer to edit it directly.

## Project layout

```
subtext/      the tool: claim generation, rules, drawing, photo effects, checks, model runner, scoring
configs/      test-set presets (dev, showcase) and the model list
showcase/     the saved test set and model answers behind our results
tests/        automated tests
docs/         figures, research notes and the build plan
research/     early pilot experiments
```

## Responsible use

Every page carries a "SYNTHETIC SPECIMEN" footer, and all people, hospitals and insurers are invented. SUBTEXT is
for testing AI systems and must not be used to create real or fraudulent claims.

## License

MIT, see [LICENSE](LICENSE). The bundled fonts (Arimo, Caveat, Kalam, Shadows Into Light) are under the SIL Open
Font License; their licence files are in `subtext/data/fonts`.
