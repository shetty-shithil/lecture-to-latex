# CNN baseline (segmentation + symbol classification + layout rules)

The classic pipeline from the original proposal, kept separate from our encoder-decoder.

1. **Segment** (`segment.py`): connected ink components of the preprocessed photo
   (`src.app.preprocess.preprocess_photo`, the same preprocessing as every model).
   Pieces of one symbol (`=`, `i`, `\div`, `\le` ...) are merged when the classifier
   then reads one of those symbols confidently. Fraction bars are never merged.
2. **Classify** (`classifier.py`): a small CNN on 32x32 crops, trained on the
   MathWriting `symbols` split (6,423 handwritten symbols, 223 labels after merging
   look-alikes such as `\frac`/`-` and `\cdot`/`.`). The logits get a label prior from
   the training-label counts in `configs/vocab.json` (`PRIOR_WEIGHT` in `pipeline.py`).
3. **Rebuild LaTeX** (`layout.py`): hand-written rules for fractions, square roots,
   big-operator limits, accents, sub/superscripts and `\cdot`.

Not handled: matrices, `\lim` limits, roots with an index. Wrong symbols or a bad split
pass straight through to the output.

## Commands

    # train (a few minutes on CPU); data from: python scripts/download_data.py mathwriting
    python -m src.baseline.train_classifier --symbols-dir data/raw/mathwriting/mathwriting-2024/symbols

    # check on made-up expressions built from held-out symbols (no test photos)
    python -m src.baseline.synth --checkpoint checkpoints/cnn_baseline.pth \
        --mathwriting-dir data/raw/mathwriting/mathwriting-2024 --n 500 --seed 2

    # task 6: the phone photos (same outputs as src.evaluation.run_model)
    python -m src.baseline.run_baseline --checkpoint checkpoints/cnn_baseline.pth \
        --manifest data/test_photos/manifest.csv --photos-dir data/test_photos

## First results (cloud CPU run, seed 0)

- Symbol accuracy on the held-out 10% of the symbols split: 75.7% (most errors are
  true look-alikes: `1`/`|`, `O`/`0`, `P`/`p`, `\cup`/`\bigcup`, `v`/`\vee`).
- Made-up expressions (500, held-out symbols, seed 2): NED 0.325, exact match 8.0%.
  `PRIOR_WEIGHT` was picked on seed 1, not seed 2. These images are cleaner than photos
  but their symbol placement is cruder, so treat this only as a sanity check.
