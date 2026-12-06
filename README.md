# Visual Task Factory

Visual Task Factory generates synthetic visual question-answer tasks whose answers are known by construction, checks those answers with an independent method, and scores vision models against them.

The submission covers **330 tasks across 11 task types** in two sets:

- **Generic benchmark (180 tasks, 6 types):** bar, line, pie, shape count, yes/no presence and left/right spatial. Described in the sections below.

- **Business dashboard sets (150 tasks, 5 types):** regional bar, monthly line and channel pie charts (90 easy tasks), and harder dense bar and dense line charts with near-tie maxima and two-step questions (60 hard tasks). Described in the Application section at the end.

Every answer is checked against the image by an independent validator. The business sets are the focus of the application; the generic benchmark shows the method.

The main idea: the generator computes each answer from the parameters it used to draw the image. No model produces the ground truth, so a model's score can't be affected by an incorrect answer key without the validator noticing.

Built for the Innodata AI Hackathon 2026 (hack2skill), Track: Visual Task Factory.

## Results at a glance

**Business dashboard sets (the application):**

|  | Claude Opus 5.5 | Claude Sonnet 5.5 | Claude Haiku 5.5 |
| --- | --- | --- | --- |
| Easy business set (90) | 100% | 100% | 100% |
| Hard business set, exact (60) | 85.0% | 80.0% | 76.7% |
| Hard business set, within one chart pixel (60) | 100% | 100% | 96.7% |

Full details, the two-score method and limitations are in the Application section at the end.

**Generic benchmark (180 tasks):**

|  | Claude Haiku 5.5 | Claude Haiku 4.5 |
| --- | --- | --- |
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
| --- | --- | --- |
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

1. Five line charts with "Sep" as the missing label on some Tesseract builds were unverified. The validator now re-reads missing labels from a cropped, enlarged region and places them by interpolation between their neighbors, since matplotlib spaces categorical labels evenly.

1. The Tesseract path had to be set by hand on Windows. The validator now sets it automatically when the default install path exists.

## Known limitations

- **Difficulty labels do not track difficulty.** The labels are set by the number of items on each chart. For Haiku 4.5, the easy and hard sets score the same (49/60 each), and for Haiku 5.5 the hard set scores highest. The labels should be treated as sizes, not measured difficulty.

- **Bar values have a ±2 unit tolerance.** A reading of 65 for a stored 66 counts as agreement at validation, and a model answer of 65 for a stored 66 counts as wrong at evaluation. The tolerance is only in the validator.

- **Color-based checks are less independent.** The shape, presence and spatial validators use the same color definitions as the generator. They confirm what is drawn but cannot catch a generator error that uses a color the validator does not know. The OCR-based checks do not share this dependency.

- **Validation checks answers, not question quality.** A question can be correctly answered and still be ambiguous to a human reader. The 180 tasks have not been reviewed by people for clarity.

- **Scores reflect one run.** Each model was run once. Model outputs can vary between runs, so differences of a few percentage points should not be treated as significant.

- **Only two models are evaluated.** The results show that the tasks separate Claude Haiku 5.5 from Claude Haiku 4.5. They do not measure other vision models.

## Repository contents

| File | Purpose |
| --- | --- |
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
| `generate_business.py` | Business charts: regional bar, monthly line, channel pie (easy set) |
| `generate_business_hard.py` | Harder business charts: dense bar and dense line with near-tie maxima and difference questions |
| `validate_business.py` | Independent checker for both business sets |
| `business_config.json`, `business_hard_config.json` | Seeds and task counts for the business sets |
| `validation_business.json`, `validation_business_hard.json` | Per-task validation results for the business sets |
| `difference_tolerances.json` | Per-task one-pixel tolerance for hard-set difference questions |
| `rescore.py` | Rescores saved model replies with the current parser; reports strict and within-pixel scores; makes no API calls |
| `dataset_business/`, `dataset_business_hard/` | Business images and `tasks.json` |
| `results_business_*/`, `results_hard_*/` | Business evaluation results for each model |

## Reproducing the results

For the generic benchmark, follow the steps below. For the business sets, see the commands at the end of the Application section.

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

## Application: business chart and dashboard reading

**Who uses this.** Finance, sales and operations teams read revenue, customer and channel charts every week, and increasingly rely on AI assistants or automated reporting tools to extract figures from them. The same skill is needed when a model reads a chart in a report, a slide, or a scanned document.

**Why errors matter.** A misread chart drives decisions. Reading the wrong region as the top performer shifts budget. Misreading a monthly peak can hide a decline. Misreading a difference between two regions can overstate or understate a gap that management acts on. Reading errors are rarely visible to the person who receives the number, because the chart looks correct.

**How the synthetic charts match real dashboards.** The charts use real business vocabulary: region names, sales channels, months, a titled chart, and units ($K, thousands of customers). The hard set adds the difficulties that matter in practice: eight regions on one axis, values that nearly tie, and questions that need two readings combined.

**How reference answers are established.** Each answer is computed from the parameters used to draw the chart, not from a model. The stored answers are then checked by a separate validator that reads only the image, using pixel masks for bar heights and gridlines, and OCR for labels. The validator never reads the stored parameters.

- Easy business set (90 tasks): 87 verified and in agreement, 0 disagreements. Three four-slice pie charts were left unverified because one label could not be read, and they are reported as unverified rather than counted as correct.

- Hard business set (60 tasks): 60 verified and in agreement, 0 unverified, and 0 disagreements. The validator fails closed rather than guessing when it cannot reliably read a peak.

- Planted-error tests: each task type was tested by planting a wrong answer, including a second-highest bar in a near-tie. The validator flagged every planted error.

**Results on the business sets.**

| Model | Easy set (90) | Hard set, strict (60) | Hard set, within one chart pixel (60) |
| --- | --- | --- | --- |
| Claude Opus 5.5 | 100% | 85.0% (51) | 100% (60) |
| Claude Sonnet 5.5 | 100% | 80.0% (48) | 100% (60) |
| Claude Haiku 5.5 | 100% | 76.7% (46) | 96.7% (58) |

The easy set scores were first reported lower because of two scoring errors, both since fixed: full month names such as "March" were rejected, and a reply that began with a sentence was scored by its first number. The scores above are after both fixes.

**Two scores on the hard set.** The strict score counts an answer as correct only if it is the exact integer. The within-one-pixel score counts it as correct if it is within the amount one pixel of chart height represents on that chart (3.3 to 5.6 units). Difference questions combine two bar readings, so exact integers ask for more precision than the image contains. The tolerance uses the same one-pixel rule as the validator.

**What the results show.**

- Frontier models read business charts reliably. Every error on the hard set was a difference question, and all but two were within one pixel of the stored answer.

- Near-tie maxima were not a source of error for any model.

- The two remaining real errors (Claude Haiku 5.5) were misreads of the peak month on near-tie dense line charts.

- Multi-step arithmetic on near-resolution readings is where the models differ most.

**Limitations.**

- Three four-slice pie tasks remain unverified on the easy set.

- The current hard-business validation run confirms all 30 `dense_line/peak_neartie` tasks, with no unverified tasks or disagreements.

- The tolerance is set by the chart's resolution, so a different chart size would change it.

- Each model was run once per set.

- Only three Claude models were evaluated on the business sets.

- The difficulty levels in the first (generic) benchmark still track item count rather than measured difficulty. The hard business set was built to fix this, and it does separate the models.

**Reproducing the business results.**

```bash
python generate_business.py --config business_config.json --out dataset_business
python generate_business_hard.py --config business_hard_config.json --out dataset_business_hard
python validate_business.py --dataset dataset_business --out validation_business.json
python validate_business.py --dataset dataset_business_hard --out validation_business_hard.json
python eval_tasks.py --dataset dataset_business_hard --models anthropic:claude-opus-5-5 --out results_hard_opus
python rescore.py --dataset dataset_business_hard --results results_hard_opus --tolerances difference_tolerances.json
```