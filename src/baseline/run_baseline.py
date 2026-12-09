"""Run the CNN baseline on the phone photos and score it (task 6).

    python -m src.baseline.run_baseline --checkpoint checkpoints/cnn_baseline.pth \\
        --manifest data/test_photos/manifest.csv --photos-dir data/test_photos --name cnn_baseline

Same preprocessing, same metrics and same output layout as ``src.evaluation.run_model``,
so the numbers sit next to our model and Qwen in one table. Writes under ``--out``
(default ``results/``):

- ``preprocessed/<name>/<image_id>.png``  what the baseline saw
- ``predictions/<name>.csv``              ``image_id, prediction, symbols``
- ``predictions/<name>_scored.csv``       per-photo NED and exact match
- ``metrics/<name>.json``                 overall scores and breakdowns

The test photos are only scored here; nothing in the baseline is tuned on them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.app.preprocess import save_preprocessed
from src.baseline.pipeline import CNNBaseline
from src.evaluation.evaluate import evaluate_model, format_summary, read_rows, write_report
from src.evaluation.qwen_baseline import find_image


def run(checkpoint, manifest_path, photos_dir, name: str = "cnn_baseline", out="results",
        device: Optional[str] = None) -> dict:
    out = Path(out)
    manifest = read_rows(manifest_path)
    if not manifest:
        raise ValueError(f"{manifest_path} has no rows")
    paths = [find_image(Path(photos_dir), row["image_id"]) for row in manifest]  # fail early

    baseline = CNNBaseline(checkpoint, device)
    predictions, blank = [], []
    for row, path in zip(manifest, paths):
        res = baseline.recognize_photo(path)
        pre = res["preprocessed"]
        save_preprocessed(pre, out / "preprocessed" / name / f"{Path(row['image_id']).stem}.png")
        if not pre.cropped:
            blank.append(row["image_id"])
        predictions.append({"image_id": row["image_id"], "prediction": res["latex"],
                            "symbols": json.dumps(res["symbols"], ensure_ascii=False)})

    (out / "predictions").mkdir(parents=True, exist_ok=True)
    with open(out / "predictions" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "prediction", "symbols"])
        writer.writeheader()
        writer.writerows(predictions)

    report = evaluate_model(manifest, predictions, name)
    report["checkpoint"] = {
        "file": str(checkpoint),
        "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "symbol_val_acc": baseline.checkpoint.get("metrics", {}).get("val_acc"),
        "device": baseline.device.type,
    }
    report["no_ink_found"] = blank
    write_report(report, out)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--photos-dir", required=True)
    ap.add_argument("--name", default="cnn_baseline")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", help="cpu, cuda or mps (default: best available)")
    args = ap.parse_args(argv)

    report = run(args.checkpoint, args.manifest, args.photos_dir, args.name, args.out, args.device)
    print(format_summary(report))
    if report["no_ink_found"]:
        print("warning: no ink found in", report["no_ink_found"])
    print("wrote results under", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
