"""One command from a trained checkpoint to scores and error analysis.

    python -m src.evaluation.run_model --checkpoint path/to/best_model.pth \
        --manifest data/test_photos/manifest.csv --photos-dir data/test_photos --name a40_finetuned

Writes under ``--out`` (default ``results/``):

- ``preprocessed/<name>/<image_id>.png``  exactly what the model saw (look at these first)
- ``predictions/<name>.csv``              ``image_id, prediction, token_probs``
- ``predictions/<name>_scored.csv``       per-photo NED and exact match
- ``metrics/<name>.json``                 overall scores, breakdowns, checkpoint fingerprint
- ``analysis/<name>/``                    error categories, confusions, confidence, plots

The final test photos are run only once, after weights and preprocessing are frozen.
Use development photos (expressions that are not on the frozen list) before that.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.app.infer import load_model, pick_device, predict_photos
from src.app.preprocess import preprocess_photo, save_preprocessed
from src.evaluation import error_analysis as ea
from src.evaluation.evaluate import evaluate_model, format_summary, read_rows, write_report
from src.evaluation.metrics import to_tokens
from src.evaluation.qwen_baseline import find_image


def run(checkpoint, manifest_path, photos_dir, name: str, out="results",
        device: Optional[str] = None, batch_size: int = 8, max_len: int = 200) -> dict:
    out = Path(out)
    manifest = read_rows(manifest_path)
    if not manifest:
        raise ValueError(f"{manifest_path} has no rows")
    paths = [find_image(Path(photos_dir), row["image_id"]) for row in manifest]  # fail early

    dev = pick_device(device)
    model, tokenizer, ckpt = load_model(checkpoint, dev)
    results = predict_photos(model, tokenizer, paths, device=dev, batch_size=batch_size, max_len=max_len)

    blank = []
    for row, path in zip(manifest, paths):
        pre = preprocess_photo(path)
        save_preprocessed(pre, out / "preprocessed" / name / f"{row['image_id']}.png")
        if not pre.cropped:
            blank.append(row["image_id"])

    predictions = [{"image_id": row["image_id"], "prediction": r["latex"],
                    "token_probs": " ".join(f"{p:.4f}" for p in r["probs"])}
                   for row, r in zip(manifest, results)]
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    with open(out / "predictions" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "prediction", "token_probs"])
        writer.writeheader()
        writer.writerows(predictions)

    report = evaluate_model(manifest, predictions, name)
    report["checkpoint"] = {
        "file": str(checkpoint),
        "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "run_name": ckpt["config"].get("run_name"),
        "validation_metrics": ckpt.get("metrics", {}),
        "device": dev.type,
    }
    report["no_ink_found"] = blank
    write_report(report, out)

    rows = report["scored_rows"]
    folder = out / "analysis" / name
    folder.mkdir(parents=True, exist_ok=True)
    confidence = ea.confidence_report([
        {"pred_tokens": r["tokens"], "gt_tokens": to_tokens(row["ground_truth"]), "probs": r["probs"]}
        for row, r in zip(manifest, results)])
    analysis = {
        "categories": ea.category_table(rows),
        "categories_by_type": ea.category_table(rows, group_by="expression_type"),
        **({"categories_by_lighting": ea.category_table(rows, group_by="lighting")}
           if any(str(r.get("lighting", "")).strip() for r in rows) else {}),
        "confusions": ea.confusions(rows),
        "confidence": confidence,
    }
    (folder / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    for field, groups in report["breakdowns"].items():
        for metric in ("ned", "exact_match"):
            ea.plot_breakdown(groups, metric, folder / f"{metric}_by_{field}.png",
                              f"{name}: {metric} by {field}")
    if confidence["calibration"]:
        ea.plot_calibration(confidence, folder / "calibration.png")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--photos-dir", required=True)
    ap.add_argument("--name", required=True, help="model name used in output file names")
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
