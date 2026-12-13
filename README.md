# Lecture-to-LaTeX

Convert a photo of handwritten math into LaTeX, with a confidence score per token.

## Layout

- `src/data/` datasets, preprocessing, augmentation
- `src/baseline/` symbol segmentation + CNN classifier + layout rules
- `src/models/` DenseNet encoder / Transformer decoder
- `src/training/` training loops
- `src/evaluation/` exact-match, token edit distance, per-structure breakdown
- `src/app/` inference / demo
- `data/` raw, processed, and own phone photos (git-ignored)
- `configs/`, `scripts/`, `notebooks/`, `tests/`, `checkpoints/`, `results/`

## Setup

    python3 -m venv .venv
    source .venv/bin/activate

## Test photos

The 200 handwritten test photos (W1–W4, 50 per set) are in this Google Drive folder:
https://drive.google.com/drive/folders/1PQcM7Urmtxpto8Ij--JZ0rYgLc0rVwFd?usp=share_link

`results/test_ground_truth.csv` (also in the Drive folder) is the manifest that maps each photo to its ground-truth LaTeX.
