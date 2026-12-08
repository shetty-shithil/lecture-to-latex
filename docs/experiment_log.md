# Experiment log (Person 4: evaluation)

Facts only. Nothing here is a result unless a run is listed with its command and output file.
Empty tables mean "not run yet".

## 1. Evaluation protocol

- **Test set:** ~200 phone photos of hand-written expressions, about 50 per team member, each with a
  verified LaTeX label. Labels come from the frozen list `src/evaluation/test_set/test_expressions.csv`.
- **Never used for:** training, fine-tuning, augmentation choices, hyperparameter tuning, checkpoint
  selection, or choosing the Qwen prompt. Final evaluation happens once, after model weights and
  preprocessing are frozen.
- **Metrics** (`src/evaluation/metrics.py`), on token sequences from the team tokenizer:
  - Normalized edit distance `NED = D(P, G) / max(|P|, |G|)`, Levenshtein `D`; lower is better.
    The overall number is the mean over photos (each photo counts once).
  - Exact match: share of photos whose token sequence equals the label.
  - Breakdowns by writer, lighting, camera angle, expression type and ground-truth length bucket
    (1-10, 11-20, 21-40, >40 tokens).
- **Normalization:** conservative. Strings are only tokenized (spacing is ignored); structure is never
  rewritten. External models additionally pass through the fixed rewrite rules in
  `src/evaluation/normalize.py`, and both raw and normalized scores are reported.
- **Same preprocessing for every model:** `src/app/preprocess.py` (EXIF rotation, grayscale, lighting
  flattening, ink/paper separation, crop to ink, redraw in the training renderer's style, height 128).
  Qwen sees the preprocessed PNG, not the original.
- **One command per checkpoint** (predict, score, error analysis, plots):
  `python -m src.evaluation.run_model --checkpoint <best_model.pth> --manifest <manifest.csv> --photos-dir <dir> --name <name>`

## 2. Test set status

| Item | Status |
|---|---|
| Expression list | v1: 200 expressions, 50 per writer, 9 types. Approved (reported by Suruthe, 2026-12-05) and frozen: hash in `FROZEN.txt`, enforced by `tests/test_frozen_list.py`. |
| Vocabulary check | All 200 labels encode with no `<unk>` (`python -m src.evaluation.frozen_list check`). |
| Leakage filter input | `src/evaluation/test_set/test_labels.txt` (200 normalized labels, one per line) for Person 1. Regenerate with `python -m src.evaluation.frozen_list labels`. |
| Frozen list confirmed | 2026-12-07: unchanged since the freeze (sha256 starts `e03f1ad0`). Team reports zero overlap between their training data and their copy of the list (not re-run here: the training data is not on this machine). |
| Photos collected | 0 / 200. Starter manifest (local, git-ignored) at `data/test_photos/manifest.csv`; photos are named by expression id (`E017.jpg`). |
| Labels verified by a second person | 0 / 200 (`verification_sheet.csv`). |

Types in the list: linear 20, script 30, fraction 30, nested fraction 15, sqrt 20, integral 20,
sum/limit 20, matrix/bracket 20, symbols 25. Label length is 3 to 40 tokens (median 13).

**Limits of the leakage check.** It compares normalized token sequences exactly. It cannot catch an
expression that is the same up to renaming a variable, a different but equivalent way of writing it,
or a near-duplicate with one extra term. Some of our short expressions may also appear verbatim in
MathWriting; the filter removes those training samples rather than the test item.

## 3. Models to compare

| Name | What | Status |
|---|---|---|
| `scratch` | Experiment A: human data, random init | trained (A40 and T4) |
| `synthetic` | Experiment B: synthetic pretraining | trained (A40 and T4) |
| `synthetic_finetuned` | Experiment C: synthetic then human fine-tune | trained (A40 and T4). **A40 is the primary model.** |
| `*_aug` | Best strategy with photo-like augmentation | not trained: augmentation is not merged (`train.py` rejects `data.augment: true`) |
| `qwen` | Qwen 2B or 4B instruct VL, prompt fixed in `qwen_baseline.py` | not run |

## 3b. Training results (validation, **not** phone-photo results)

Trained by Persons 2 and 3. Validation set: 1,000 held-out human MathWriting samples; checkpoints chosen
by validation loss. The values below were read from each checkpoint's stored metrics on 2026-12-07 and
match the team's report. They were not recomputed here (the validation data is not on this machine).

| Set | Run | Epochs trained | Best epoch (from 0) | Val loss | Val token acc | `best_model.pth` sha256 (first 12) |
|---|---|---|---|---|---|---|
| A40 | scratch | 20 | 19 | 0.775 | 81.5% | `a761ee2e5bbf` |
| A40 | synthetic pretrain | 6 | 5 | 1.189 | 72.4% | `ddb60f7743d4` |
| A40 | **fine-tuned (primary)** | 10 | 9 | **0.638** | **84.3%** | `bdcb7aba31bd` |
| T4 | scratch | 20 | 15 | 0.825 | 79.9% | `dfb56ff95c37` |
| T4 | synthetic pretrain | 6 | 5 | 1.255 | 71.5% | `8f63bfc0b360` |
| T4 | fine-tuned | 10 | 6 | 0.659 | 83.8% | `9c96641ebba8` |

Common to all six: seed 0, `hmer` with `d_model` 256 (6,470,016 parameters), batch 16, no augmentation,
labels up to 150 tokens, vocabulary identical to `configs/vocab.json`. Human data: 10,000; synthetic:
30,000. Learning rate 3e-4, fine-tune 1e-4. The epoch counts are what the checkpoints record and differ
from the committed config files (30 / 10 / 20), so the runs used overrides.

Caveats stated by the team: one seed per set; the fine-tune path saw more images than scratch.
Team-reported and not re-run here: a shuffled-image test (val loss about 0.63 with the right image,
about 5 with shuffled images).

## 3c. Photo preprocessing changed (2026-12-07, before any test or development photo existed)

- **Problem:** the first version kept the photo's own line thickness, ink darkness and a wider border.
  Training images always have solid black strokes about 3 px thick on pure white with an 8 px border.
- **Change:** strokes are reduced to centre lines and redrawn with the settings of
  `src/data/inkml.py:render_ink` (border, pen width, width cap 1024).
- **Checked:** unit tests compare the output with `render_ink` for thin, thick, faint and high-resolution
  drawings of a plus sign.
- **Not checked:** recognition accuracy on any handwritten photo. Do this on development photos
  (below) before preprocessing is frozen.
- **Known limit:** ruled or grid lines that survive the threshold are treated as ink.

## 4. Qwen baseline notes

- Script: `src/evaluation/qwen_baseline.py`; greedy decoding, one fixed prompt, no examples, resumable.
- Needs the `transformers` library (not in `requirements.txt`) and a model download. **Tell the group
  before adding the library**; the model id must be one of the 2B/4B Qwen instruct VL models (the id has
  not been verified against Hugging Face; pass it with `--model-id`).
- Preprocessing height is 128 px like our model's, which may be low for a vision-language model.
  If the team wants it, add a second run at a larger height and report both; do not pick the better one
  silently.

## 4b. Pipeline smoke test (not a result)

On 2026-12-05 the evaluation pipeline was run end to end on **synthetic stand-ins**: the 200 real
labels with randomly corrupted "predictions" and fake photos. It confirmed that the manifest check,
scoring, breakdowns, error categories and plots all run together. These numbers say nothing about any
model and are not in the table below.

## 5. Runs

| Date | Model | Command | Output | NED | Exact match | Notes |
|---|---|---|---|---|---|---|
| | | | | | | no runs yet |

## 6. Open items

1. ~~Approve the expression list~~ (done).
2. ~~Send `test_labels.txt` to Person 1~~ (done: the leakage filter is merged).
3. ~~Load the checkpoints~~ (done: all six load).
4. Development photos: a few handwritten expressions that are **not** on the frozen list, to check
   preprocessing and the pipeline on real photos (project plan 3.5).
5. Take the 200 test photos, fill in `lighting` and `camera_angle`, merge the manifests, run the manifest check.
6. Second-person verification of every label.
7. Freeze weights and preprocessing, then run `run_model` once on the test photos.
8. Qwen run after the library and model download are agreed.
9. Team decision: augmentation comparison (needs Persons 1 and 3).
10. Proposal items with no implementation yet: the segmentation + CNN classifier + layout-rules baseline
    (`src/baseline/` is empty) and the secondary CROHME evaluation. If either is dropped, the report must
    say so and why.
