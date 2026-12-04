# Visual Task Factory

Visual Task Factory generates synthetic visual question-answer tasks whose answers are known by construction, checks those answers with an independent method, and scores vision models against them.

The main idea: the generator computes each answer from the parameters it used to draw the image. No model produces the ground truth, so a model's score can't be affected by an incorrect answer key without the validator noticing.

Built for the Innodata AI Hackathon 2026 (hack2skill), Track: Visual Task Factory.

## Results at a glance

| | Claude Haiku 5.5 | Claude Haiku 4.5 |
|---|---|---|
| Overall accuracy | 98.9% (178/180) | 80.0% (144/180) |
| Shape count | 96.7% (29/30) | 43.3% (13/30) |
| Bar chart | 96.7% (29/30) | 66.7% (20/30) |
| Spatial (left/right) | 100% (30/30) | 86.7% (26/30) |
| Line chart | 100% (30/30) | 93.3% (28/30) |
| Pie chart | 100% (30/30) | 93.3% (28/30) |
| Yes/no presence | 100% (30/30) | 96.7% (29/30) |
| API errors | 0 | 0 |

The two models separate most clearly on shape counting and bar reading. The difficulty labels do not separate them (see Known limitations).

## Dataset

The dataset has 180 tasks across six types, with 10 tasks per difficulty level in each type:

| Type | Question style | Answer format |
|---|---|---|
| Bar chart | Which bar is tallest? / What is the value of Item X? | Label or integer |
| Line chart | Which month is the highest or lowest point? | Month label |
| Pie chart | Which segment is the largest? | Segment label |
| Shape count | How many red shapes are in the image? | Integer |
| Yes/no presence | Is there a green shape in the image? | yes or no |
| Spatial | Is the brown shape to the left of the green shape? | yes or no |

Each task is an image in `dataset/images/` and an entry in `dataset/tasks.json` with the question, the stored answer and the generator parameters. The generator's parameters are stored for reproducibility; the validator never reads them.

Answers are chosen so they are unambiguous. Bar and pie values are sampled so the largest and smallest differ by at least 15%. Shape-count and presence filler shapes never use the color being asked about. Spatial targets are placed in different columns so "left of" is well defined.

## Method

### 1. Generation (`generate_tasks.py`)

Every random choice comes from one seed in `config.json`, with a separate random stream per task type. Running the generator twice with the same config produces byte-identical `tasks.json` files. Adding a new task type does not change the existing ones.

### 2. Validation (`validate_tasks.py`)

The validator re-derives each answer from the image alone:

- **OCR-based checks** (bar charts, line charts, pie charts) read axis labels and tick values with Tesseract, then match them to bars, markers or slices by position.
- **Color-based checks** (shape count, presence, spatial) find blobs of each color with pixel masks and count or compare them.

Each task ends in one of three states: `agree` (the validator's answer matches the stored answer), `disagree` (flagged for review), or `unverified` (the validator could not read the image, with the reason recorded). The validator fails closed: when it cannot read a chart, it reports "unverified" rather than guessing.

Bar values are read from pixel heights calibrated against the y-axis ticks, with a tolerance of ±2 units because a chart can only be read approximately.

### 3. Evaluation (`eval_tasks.py`)

The harness sends each image and question to a vision model through the Anthropic Messages API and scores the reply against the stored answer. Replies are normalized (case and punctuation ignored); integer answers are read from the reply, and for counts the number after "total" or "answer" is preferred. Failed API calls are recorded and do not stop the run.

Models are run with default settings. Claude Haiku 5.5 uses a thinking step before answering, so the harness allows up to 2048 output tokens. An earlier run with 50 tokens returned empty replies on 33 tasks because the thinking step used the whole budget; those results were discarded and all tasks were rerun.

## Validation results

On the final validator run:

- **180 agree, 0 disagree, 0 unverified.**
- **Mutation test:** one deliberately wrong answer was planted for each of eight task sub-types, and the validator flagged all eight.
- **Bar-value precision:** the validator's pixel-based reading differs from the stored value by 0.5 units on average and 0.7 at worst.

Earlier runs found and fixed three problems in the validator, recorded here so reviewers can see the history:

1. A line chart's lowest point was misattributed when a month label was dropped by OCR. The validator now requires every expected label to be found, or else reports the task as unverified.
2. Five line charts with "Sep" as the missing label on some Tesseract builds were unverified. The validator now re-reads missing labels from a cropped, enlarged region and places them by interpolation between their neighbors, since matplotlib spaces categorical labels evenly.
3. The Tesseract path had to be set by hand on Windows. The validator now sets it automatically when the default install path exists.

## Known limitations

- **Difficulty labels do not track difficulty.** The labels are set by the number of items on each chart. For Haiku 4.5, the easy and hard sets score the same (49/60 each), and for Haiku 5.5 the hard set scores highest. The labels should be treated as sizes, not measured difficulty.
- **Bar values have a ±2 unit tolerance.** A reading of 65 for a stored 66 counts as agreement at validation, and a model answer of 65 for a stored 66 counts as wrong at evaluation. The tolerance is only in the validator.
- **Color-based checks are less independent.** The shape, presence and spatial validators use the same color definitions as the generator. They confirm what is drawn but cannot catch a generator error that uses a color the validator does not know. The OCR-based checks do not share this dependency.
- **Validation checks answers, not question quality.** A question can be correctly answered and still be ambiguous to a human reader. The 180 tasks have not been reviewed by people for clarity.
- **Scores reflect one run.** Each model was run once. Model outputs can vary between runs, so differences of a few percentage points should not be treated as significant.
- **Only two models are evaluated.** The results show that the tasks separate Claude Haiku 5.5 from Claude Haiku 4.5. They do not measure other vision models.

## Repository contents

| File | Purpose |
|---|---|
| `generate_tasks.py` | Generates images and `tasks.json` from a config |
| `config.json` | Seed and task counts used for the published dataset |
| `validate_tasks.py` | Independent answer checker; writes `validation.json` |
| `eval_tasks.py` | Scores a vision model against the dataset |
| `diagnose_blank.py` | Shows the raw API response for one task (used to find the blank-reply cause) |
| `dataset/` | 180 images and `tasks.json` |
| `validation.json` | Per-task validation results from the final run |
| `results/` | Claude Haiku 5.5 evaluation: `summary.json`, `results.csv`, `results.jsonl` |
| `results_haiku45/` | Claude Haiku 4.5 evaluation, same format |
| `results_selftest/` | Scoring self-test using stored answers. **Not a model result.** It confirms the scorer gives 100% when given the correct answers. |

## Reproducing the results

Requirements: Python 3.13, Tesseract OCR, and an Anthropic API key for the evaluation step.

```bash
pip install matplotlib numpy pillow scipy pytesseract anthropic
```

Install Tesseract OCR. On Windows, the default path is `C:\Program Files\Tesseract-OCR\tesseract.exe`; the validator uses it automatically if it exists. On other systems, make sure `tesseract` is on your PATH.

```bash
# 1. Regenerate the dataset (optional; the dataset is included)
python generate_tasks.py --config config.json --out dataset

# 2. Validate the stored answers against the images
python validate_tasks.py --dataset dataset --out validation.json

# 3. Evaluate a model (requires ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY=your-key-here
python eval_tasks.py --dataset dataset --models anthropic:claude-haiku-5-5 --out results
python eval_tasks.py --dataset dataset --models anthropic:claude-haiku-4-5 --out results_haiku45
```

On Windows PowerShell, set the key with `$env:ANTHROPIC_API_KEY = "your-key-here"`.

The evaluation prints one line per task and a final accuracy line. Results are written to the output folder as `summary.json` (accuracy by category, sub-type and difficulty), `results.csv` and `results.jsonl` (one row per task, with the raw reply).

## Security note

Do not commit an API key to this repository. The evaluation reads the key from the `ANTHROPIC_API_KEY` environment variable only.