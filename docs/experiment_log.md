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
  flattening, crop to ink, resize to height 128). Qwen sees the preprocessed PNG, not the original.

## 2. Test set status

| Item | Status |
|---|---|
| Expression list | v1: 200 expressions, 50 per writer, 9 types. Approved (reported by Suruthe, 2026-12-05) and frozen: hash in `FROZEN.txt`, enforced by `tests/test_frozen_list.py`. |
| Vocabulary check | All 200 labels encode with no `<unk>` (`python -m src.evaluation.frozen_list check`). |
| Leakage filter input | `src/evaluation/test_set/test_labels.txt` (200 normalized labels, one per line) for Person 1. Regenerate with `python -m src.evaluation.frozen_list labels`. |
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
| `scratch` | Experiment A: human data, random init | not trained |
| `synthetic` | Experiment B: synthetic pretraining | not trained |
| `synthetic_finetuned` | Experiment C: synthetic then human fine-tune | not trained |
| `*_aug` | Best strategy with photo-like augmentation | not trained |
| `qwen` | Qwen 2B or 4B instruct VL, prompt fixed in `qwen_baseline.py` | not run |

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
2. Send `test_labels.txt` to Person 1 for the leakage filter.
3. Take the photos, fill in `lighting` and `camera_angle` in each person's manifest, merge, run the manifest check.
4. Second-person verification of every label.
5. Once Persons 2 and 3 have a checkpoint: build the model, `load_weights`, `predict_photos`, write
   `results/predictions/<name>.csv`, run `evaluate`.
6. Qwen run after the library and model download are agreed.
