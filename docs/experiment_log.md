# Experiment log

Facts only. Nothing here is a result unless a run is listed with its command and output file.
Test results are in section 5.

## 1. Evaluation protocol

- **Test set:** ~200 phone photos of hand-written expressions, about 50 from each of four writers, each with a
  verified LaTeX label. Labels come from the frozen list `src/evaluation/test_set/test_expressions.csv`.
- **Never used for:** training, fine-tuning, augmentation choices, hyperparameter tuning, checkpoint
  selection, or choosing the Qwen prompt. Final evaluation happens once, after model weights and
  preprocessing are frozen.
- **Metrics** (`src/evaluation/metrics.py`), on token sequences from the project tokenizer:
  - Normalized edit distance `NED = D(P, G) / max(|P|, |G|)`, Levenshtein `D`; lower is better.
    The overall number is the mean over photos (each photo counts once).
  - Exact match: share of photos whose token sequence equals the label.
  - Breakdowns by writer, lighting, camera angle, expression type and ground-truth length bucket
    (1-10, 11-20, 21-40, >40 tokens).
  - Per expression type: photos, right (exact match), wrong, exact-match rate and NED, with the ids of the
    right and wrong photos (`metrics/<name>_by_expression_type.csv`, also printed after each run).
- **Normalization:** conservative. Strings are only tokenized (spacing is ignored); structure is never
  rewritten. External models additionally pass through the fixed rewrite rules in
  `src/evaluation/normalize.py`, and both raw and normalized scores are reported. The rules were extended
  (document wrapper, `array` as `matrix`, `\operatorname*`, whole-cell braces, `\bigtriangledown`) using
  development-photo outputs only, before any test photo was run; they change notation, never symbols.
- **Lighting and camera angle** in the manifest are optional notes. The model does not use them; they only
  add report breakdowns when filled in.
- **Same preprocessing for every model:** `src/app/preprocess.py` (EXIF rotation, grayscale, lighting
  flattening, ink/paper separation, crop to ink, redraw in the training renderer's style, height 128).
  Qwen sees the preprocessed PNG, not the original.
- **Significance** (`src/evaluation/significance.py`): paired over the same photos. Exact match by the exact
  McNemar test; error (NED) by a paired bootstrap interval (10,000 resamples) and the Wilcoxon signed-rank
  test; Holm correction over the fixed list of comparisons in the code. Each model also gets a 95% interval.
- **One command per checkpoint** (predict, score, error analysis, plots):
  `python -m src.evaluation.run_model --checkpoint <best_model.pth> --manifest <manifest.csv> --photos-dir <dir> --name <name>`

## 2. Test set status

| Item | Status |
|---|---|
| Expression list | v1: 200 expressions, 50 per writer, 9 types. Frozen 2026-12-05: hash in `FROZEN.txt`, enforced by `tests/test_frozen_list.py`. |
| Vocabulary check | All 200 labels encode with no `<unk>` (`python -m src.evaluation.frozen_list check`). |
| Leakage filter input | `src/evaluation/test_set/test_labels.txt` (200 normalized labels, one per line). Regenerate with `python -m src.evaluation.frozen_list labels`. |
| Frozen list confirmed | 2026-12-07: unchanged since the freeze (sha256 starts `e03f1ad0`). Zero exact-label overlap with the training data (checked at training time, not re-run during evaluation). |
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
| `*_aug` | Best strategy with photo-like augmentation | trained (tilt-only augmentation); see section 5 |
| `qwen` | Qwen 2B or 4B instruct VL, prompt fixed in `qwen_baseline.py` | run on test photos; see section 5 |

## 3b. Photo preprocessing changed (2026-12-07, before any test or development photo existed)

- **Problem:** the first version kept the photo's own line thickness, ink darkness and a wider border.
  Training images always have solid black strokes about 3 px thick on pure white with an 8 px border.
- **Change:** strokes are reduced to centre lines and redrawn with the settings of
  `src/data/inkml.py:render_ink` (border, pen width, width cap 1024).
- **Checked:** unit tests compare the output with `render_ink` for thin, thick, faint and high-resolution
  drawings of a plus sign.
- **Stress test on simulated photos** (made from validation images): fewer errors than the first version
  for uneven grey paper, faint pencil, a hard shadow, a 5 degree tilt and a visible desk edge.
- **Known limits:** dark ruled or grid lines are treated as ink and break recognition; a desk edge in the
  frame also raises errors a lot. Photos are therefore taken on **plain white paper, with only paper in
  the frame**, and the results apply to that setting only.
- **Development photos (30 real ones, 2026-12-08):** corner shadows and isolated specks were being read
  as ink, shrinking the writing. Preprocessing now drops edge marks that are off the writing line and
  tiny far-off specks (before any test photo existed).
- **Still failing on development photos:** sideways writing, a large dark object in the frame, faint thin
  ink, and very thick marker strokes that blur together.

**Preprocessing frozen 2026-12-11.** `src/app/preprocess.py` (sha256 starts `5bc96c2a0e54e8fa`) is used unchanged for
every model on the test photos. Later fixes to it are not allowed once test results exist.

## 4. Qwen baseline notes

- Script: `src/evaluation/qwen_baseline.py`; greedy decoding, one fixed prompt, no examples, resumable.
- Model: `Qwen/Qwen2-VL-2B-Instruct`, revision `1860c46f12b7449d0f5b426a7474ab715342bc65` (Apache-2.0,
  about 4.4 GB). Use this revision for the final run.
- Needs `transformers` (5.20.2 used) and `torchvision` (0.29.2 used); neither is in `requirements.txt`.
- Set up and tried on one development photo on 2026-12-07 (a check that it runs, not a result).
- Preprocessing height is 128 px like our model's, which may be low for a vision-language model.
  If a second run at a larger height is added, report both; do not pick the better one silently.

## 4b. Pipeline smoke test (not a result)

On 2026-12-05 the evaluation pipeline was run end to end on **synthetic stand-ins**: the 200 real
labels with randomly corrupted "predictions" and fake photos. It confirmed that the manifest check,
scoring, breakdowns, error categories and plots all run together. These numbers say nothing about any
model and are not in the table below.

## 5. Runs

Test run done once on the 200 photos (50 per writer) with the frozen preprocessing and frozen expression
list. Nothing was changed after the run started. Error = average token edit distance (lower is better).
All rows except scratch, ablation, Qwen and CNN start from the synthetic pretrain; "10K"/"50K" is the human
data used for fine-tuning. Ablations are 10K from scratch, 20 epochs.

| Model | Error | Exact |
|---|---|---|
| Final: 50K + tilt, 20 ep | 0.088 | 130 (65.0%) |
| Qwen2-VL-2B, original photos | 0.106 | 136 (68.0%) |
| 50K + tilt, 10 ep | 0.128 | 105 (52.5%) |
| Qwen2-VL-2B, cleaned images | 0.134 | 131 (65.5%) |
| 50K, 10 ep | 0.153 | 98 (49.0%) |
| 10K + tilt | 0.187 | 84 (42.0%) |
| 10K, 20 ep | 0.199 | 79 (39.5%) |
| 10K, 10 ep | 0.247 | 66 (33.0%) |
| CNN baseline (segmentation + CNN + layout rules) | 0.277 | 41 (20.5%) |
| Scratch, seed 1 | 0.289 | 60 (30.0%) |
| Scratch, seed 0 | 0.308 | 46 (23.0%) |
| Small encoder | 0.321 | 39 (19.5%) |
| No 2D position encoding | 0.322 | 38 (19.0%) |
| Synthetic only | 0.449 | 17 (8.5%) |
| One decoder layer | 0.501 | 10 (5.0%) |

Qwen's raw output (before the fixed LaTeX-style rewrite rules) scores only 4-5/200 exact; both raw and
rewritten are reported. CNN baseline: `results/cnn_baseline_metrics.json`; per-writer exact match
W1 10%, W2-W4 24%. Full tables: `results/test_results.md`, `results/significance.md` (kept outside git).

### Significance (paired over the same photos, corrected for 12 comparisons)

- Final model vs Qwen (original): not significantly different (32 photos only we get right, 38 only Qwen, p = 0.55). Report: we match Qwen, not beat it.
- Real effects: 20 vs 10 epochs, 50K vs 10K data, synthetic pretraining vs scratch (largest), one decoder layer vs full.
- Tilt at 50K: smaller mistakes (real), not more exact matches. Tilt at 10K: not significant.
- 2D position encoding, small encoder: not significant. Two scratch seeds differ by 7 points (23% vs 30%), so smaller gaps are inside the noise. "Not significant" means not shown, not equal.

### Final model breakdowns (exact, right/wrong)

- By type: fraction 25/5, sqrt 17/3, integral 16/4, nested fraction 11/4, script 17/13, matrix/bracket 12/8, sum/limit 11/9, symbols 13/12, linear 8/12.
- Versus Qwen (original): Qwen stronger on linear (18/2) and script (22/8); ours stronger on nested fraction (11/4 vs 5/10), integral (16/4 vs 13/7), slightly on sum/limit (11/9 vs 9/11).
- By writer: W1 74%, W2 78%, W3 62%, W4 46%.
- The 70 wrong: 28 one small slip, 25 layout errors (sub/superscript or fraction), 17 mostly wrong. Common slips: case (x/X 5 times, w/W, v/V), `|` read as `1`, spurious extra superscripts and braces. Some case errors may be handwriting ambiguity (not tested).

### Caveats

- Validation numbers (46.5% exact on clean images) are not comparable: the test list has shorter, simpler expressions.
- The model was chosen on validation before any test result existed, so the test score is not selected.
- 200 photos from four writers: only large gaps are detectable.
- CNN baseline: single run; confirm it used the same frozen preprocessing before putting it in the final table.

## 6. Remaining steps

Test run, Qwen baseline and CNN baseline are done (section 5). Open:

1. Confirm the CNN baseline used the frozen preprocessing; add it to `results/test_results.md`.
2. Write up W4's lower accuracy and the weak categories (linear, symbols).

Not implemented: the secondary CROHME evaluation. If it stays out, the report must say so and why.
