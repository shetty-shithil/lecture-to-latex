"""Made-up expressions for checking the whole baseline before task 6, without the test photos.

MathWriting's ``synthetic-bboxes.jsonl`` gives, for each of ~396k LaTeX expressions,
the box of every symbol. Putting a handwritten symbol from the ``symbols`` split into
each box gives a handwritten-looking expression with a known label. Use symbols
from the classifier's **validation** split so the classifier has never seen them.

    python -m src.baseline.synth --checkpoint checkpoints/cnn_baseline.pth \\
        --mathwriting-dir data/raw/mathwriting/mathwriting-2024 --n 500

prints NED / exact match (same metrics as the photo evaluation) and writes the
rendered images and predictions under ``--out`` (default ``results/cnn_baseline_dev``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

from src.baseline.symbols import SymbolInk, canonical, load_symbols, split_symbols
from src.data.inkml import Ink, render_ink

STRETCH = {"-", "\\sqrt"}   # drawn to fill the whole box (fraction bars, radicals)


def read_bboxes(path, limit: Optional[int] = None) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            yield json.loads(line)


def compose(record: dict, pool: Dict[str, List[SymbolInk]], rng: np.random.Generator) -> Optional[Ink]:
    """Fill every box of one bbox record with a random symbol of that label. None if a label is missing."""
    strokes = []
    for b in record["bboxes"]:
        label = canonical(b["token"])
        if not pool.get(label):
            return None
        sym = pool[label][rng.integers(len(pool[label]))]
        pts = np.concatenate(sym.strokes)
        lo, hi = pts.min(0), pts.max(0)
        sw, sh = max(hi[0] - lo[0], 1e-3), max(hi[1] - lo[1], 1e-3)
        bw, bh = b["xMax"] - b["xMin"], b["yMax"] - b["yMin"]
        if label in STRETCH:
            kx, ky = bw / sw, bh / sh
            if label == "-":
                ky = kx   # keep the stroke's own wobble instead of flattening it to zero height
        else:
            kx = ky = min(bw / sw, bh / sh)
        cx, cy = (b["xMin"] + b["xMax"]) / 2, (b["yMin"] + b["yMax"]) / 2
        for st in sym.strokes:
            strokes.append(np.stack([(st[:, 0] - (lo[0] + hi[0]) / 2) * kx + cx,
                                     (st[:, 1] - (lo[1] + hi[1]) / 2) * ky + cy], 1).astype(np.float32))
    return Ink(sample_id="", label=record["normalizedLabel"], raw_label=record["label"],
               creation_method="synthetic", strokes=strokes)


def dev_set(mathwriting_dir, n: int, seed: int = 1, val_frac: float = 0.1, split_seed: int = 0,
            max_symbols: int = 25, scan: int = 200000):
    """``n`` (image [128, w], label) pairs built from validation-split symbols only."""
    root = Path(mathwriting_dir)
    _, val = split_symbols(load_symbols(root / "symbols"), val_frac, split_seed)
    pool: Dict[str, List[SymbolInk]] = {}
    for s in val:
        pool.setdefault(s.label, []).append(s)
    rng = np.random.default_rng(seed)
    records = [r for r in read_bboxes(root / "synthetic-bboxes.jsonl", scan)
               if len(r["bboxes"]) <= max_symbols]
    out = []
    for k in rng.permutation(len(records)):
        ink = compose(records[k], pool, rng)
        if ink is not None:
            out.append((render_ink(ink), ink.label))
        if len(out) >= n:
            break
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from PIL import Image

    from src.baseline.pipeline import CNNBaseline
    from src.evaluation.metrics import score_pair

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mathwriting-dir", required=True, help="folder with symbols/ and synthetic-bboxes.jsonl")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="results/cnn_baseline_dev")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=1, help="which made-up expressions to draw")
    ap.add_argument("--prior-weight", type=float, default=None, help="override PRIOR_WEIGHT")
    args = ap.parse_args(argv)

    kw = {} if args.prior_weight is None else {"prior_weight": args.prior_weight}
    baseline = CNNBaseline(args.checkpoint, args.device, **kw)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (img, label) in enumerate(dev_set(args.mathwriting_dir, args.n, seed=args.seed)):
        res = baseline.recognize_image(img)
        s = score_pair(res["latex"], label)
        rows.append({"id": i, "ground_truth": label, "prediction": res["latex"], **s})
        Image.fromarray((img * 255).astype(np.uint8)).save(out / "images" / f"{i:04d}.png")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ned = float(np.mean([r["ned"] for r in rows]))
    exact = float(np.mean([r["exact"] for r in rows]))
    print(f"dev (synthetic, held-out symbols) n={len(rows)} NED={ned:.4f} exact={exact:.4f}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
