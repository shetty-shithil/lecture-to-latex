# Annotation guide for the phone-photo test set

Each photo shows **one expression** from `test_expressions.csv`. The ground-truth label is
the LaTeX in that file. Write the expression by hand, photograph it, and add a row to your
local `data/test_photos/manifest.csv`. These rules keep our labels in the same style as the
MathWriting `normalizedLabel` the model was trained on. Anything else will count as an error
or turn into `<unk>`.

## Rules for the LaTeX

1. **Always brace scripts and arguments:** `x^{2}`, `a_{n}`, `\frac{1}{2}`, `\sqrt{x}`, never `x^2` or `\frac12`.
2. **No `\left` / `\right`.** Write plain brackets: `(`, `)`, `[`, `]`, `|`, `\{`, `\}`, `\langle`, `\rangle`.
3. **Function names are plain letters:** `sinx`, `lnx`, `lim_{x\rightarrow0}`. There are no `\sin` / `\lim` tokens.
4. **Short relation names:** `\le`, `\ge`, `\ne`, `\rightarrow` (not `\leq`, `\geq`, `\neq`, `\to`).
5. **Matrices:** `(\begin{matrix}1&2\\3&4\end{matrix})`: the brackets are written separately around `\begin{matrix}`.
6. **No spacing commands** (`\,`, `\;`, `\!`, `\quad`) and no `\text{...}`.
7. **Spaces do not matter.** The tokenizer drops them. The CSV stores the canonical form (a space only where a command word would swallow the next letter, e.g. `\alpha x`).
8. **Do not change the expression to make it "easier".** Write exactly what the label says. If a label looks wrong, report it; do not fix it locally.

## What to photograph

- One expression per photo, written on paper in your normal handwriting, large enough to read.
- Vary the conditions across your 50 photos and record them in the manifest:
  - `lighting`: `bright`, `normal`, `dim`, `shadow`, `uneven` (pick one word each; stay consistent).
  - `camera_angle`: `top_down`, `slight_angle`, `strong_angle`.
  - Paper: **plain white only**, with no ruled or grid lines. Dark pen or pencil are both fine.
- Use the phone camera as it is: no filters, no cropping, no editing.
- Keep only paper in the frame: no desk edge, fingers, pen or other writing. Anything dark is read as ink.
- The writing must read **left to right** in the saved photo (not sideways), and should fill most of the frame.
- **Name each photo after its expression id**: the photo of `E017` is `E017.jpg`. Put it in `data/test_photos/` (git-ignored). You only photograph the ids assigned to you (your `W` number in `test_expressions.csv`).

## Manifest

Create a starter manifest (one row per expression, `image_id` = expression id), then fill in
`lighting` and `camera_angle` as you photograph:

```bash
python -m src.evaluation.frozen_list make-manifest --writer W4     # your own rows (use your W number)
```

Keep one manifest per writer and merge the four into one `manifest.csv` for evaluation.

## Manifest columns (exactly these)

`image_id, writer_id, expression_type, lighting, camera_angle, ground_truth`

- `image_id`: the expression id, e.g. `E017` (the file is `E017.jpg`).
- `writer_id`: `W1`..`W4` (one per writer).
- `expression_type`: copy it from `test_expressions.csv`.
- `ground_truth`: copy the label from `test_expressions.csv` unchanged.

## Checks

```bash
python -m src.evaluation.frozen_list check                         # the frozen list itself
python -m src.evaluation.frozen_list manifest data/test_photos/manifest.csv --photos-dir data/test_photos
```

The manifest check reports `<unk>` tokens, labels that are not on the frozen list, missing image
files and expressions without a photo yet.

## Second-person verification

Every label is checked by someone other than the writer, using `verification_sheet.csv`
(`verifier` = the next writer: W1 is checked by W2, ..., W4 by W1). The verifier compares the
**photo** with the label and writes `yes` in `verified` (or a note in `notes` if the handwriting
does not match the label). The test set is not final until every row says `yes`.

## Rules for the test set

- The photos are used **only for final testing**, never for training, fine-tuning, augmentation
  choices, hyperparameter tuning or picking checkpoints.
- The list is frozen. If it ever has to change, re-run `python -m src.evaluation.frozen_list freeze`
  and filter the training data against it again (`python -m src.evaluation.frozen_list labels`
  prints the normalized labels).
