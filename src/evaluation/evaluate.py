"""Score one model's predictions on the phone-photo test set.

Inputs
- manifest CSV: ``image_id, writer_id, expression_type, lighting, camera_angle, ground_truth``
- predictions CSV: ``image_id, prediction`` (LaTeX string; extra columns are ignored)

Outputs (under ``--out``, default ``results/``; not committed)
- ``metrics/<name>.json``                overall + per-field breakdowns
- ``predictions/<name>_scored.csv``      one row per photo with NED, exact, length bucket

Run::

    python -m src.evaluation.evaluate --manifest data/test_photos/manifest.csv \\
        --predictions results/predictions/ours.csv --name ours_scratch

External models (Qwen) write notation differently, so add ``--normalize-external``;
the report then contains both the raw score and the score after the fixed rewrite
rules in ``normalize.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from src.evaluation.metrics import breakdown, score_rows, summarize
from src.evaluation.normalize import normalize_external_latex

BREAKDOWN_FIELDS = ("writer_id", "lighting", "camera_angle", "expression_type", "length_bucket")


def read_rows(path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def join_predictions(manifest: Sequence[Dict[str, str]], predictions: Sequence[Dict[str, str]],
                     allow_missing: bool = False) -> List[Dict[str, str]]:
    """Attach each photo's prediction to its manifest row.

    A photo with no prediction is an error unless ``allow_missing`` is set, in which
    case it is scored as an empty prediction (worst case), never silently dropped."""
    by_id = {p["image_id"]: p["prediction"] for p in predictions}
    unknown = sorted(set(by_id) - {m["image_id"] for m in manifest})
    if unknown:
        raise ValueError(f"predictions for images not in the manifest: {unknown[:5]}")
    missing = [m["image_id"] for m in manifest if m["image_id"] not in by_id]
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} manifest images have no prediction, e.g. {missing[:5]}")
    return [{**m, "prediction": by_id.get(m["image_id"], "")} for m in manifest]


def evaluate_rows(rows: Sequence[Dict[str, str]],
                  transform: Optional[Callable[[str], str]] = None) -> Dict:
    """Overall scores and breakdowns for joined rows. ``transform`` rewrites predictions first."""
    if transform is not None:
        rows = [{**r, "prediction": transform(r["prediction"])} for r in rows]
    scored = score_rows(rows)
    return {
        "overall": summarize(scored),
        "breakdowns": {f: breakdown(scored, f) for f in BREAKDOWN_FIELDS if f in scored[0]},
        "scored_rows": scored,
    }


def evaluate_model(manifest: Sequence[Dict[str, str]], predictions: Sequence[Dict[str, str]],
                   name: str, normalize_external: bool = False,
                   allow_missing: bool = False) -> Dict:
    """Full report for one model. With ``normalize_external`` it holds ``raw`` and ``normalized``
    results and uses the normalized one as the headline."""
    rows = join_predictions(manifest, predictions, allow_missing)
    n_missing = sum(1 for r in rows if not r["prediction"])
    report: Dict = {"name": name, "n_photos": len(rows), "n_empty_predictions": n_missing}
    if normalize_external:
        raw = evaluate_rows(rows)
        norm = evaluate_rows(rows, normalize_external_latex)
        report.update(raw=raw, normalized=norm, headline="normalized")
        report.update(overall=norm["overall"], breakdowns=norm["breakdowns"], scored_rows=norm["scored_rows"])
    else:
        res = evaluate_rows(rows)
        report.update(overall=res["overall"], breakdowns=res["breakdowns"],
                      scored_rows=res["scored_rows"], headline="as_is")
    return report


def write_report(report: Dict, out_dir) -> Dict[str, Path]:
    """Write the JSON metrics and the per-photo CSV; returns the paths."""
    out = Path(out_dir)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    def strip(r: Dict) -> Dict:  # per-row detail goes to the CSV, not the JSON
        return {k: v for k, v in r.items() if k != "scored_rows"}

    payload = {k: (strip(v) if k in ("raw", "normalized") else v)
               for k, v in report.items() if k != "scored_rows"}
    metrics_path = out / "metrics" / f"{report['name']}.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = report["scored_rows"]
    scored_path = out / "predictions" / f"{report['name']}_scored.csv"
    with open(scored_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"metrics": metrics_path, "scored": scored_path}


def format_summary(report: Dict) -> str:
    def line(label, s):
        return f"{label:<12} n={s['n']:<4} NED={s['ned']:.4f}  exact={s['exact_match']:.4f}"
    lines = [f"model: {report['name']}"]
    if "raw" in report:
        lines += [line("raw", report["raw"]["overall"]), line("normalized", report["normalized"]["overall"])]
    else:
        lines.append(line("overall", report["overall"]))
    if report["n_empty_predictions"]:
        lines.append(f"warning: {report['n_empty_predictions']} empty predictions")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--name", required=True, help="model name used in output file names")
    ap.add_argument("--out", default="results")
    ap.add_argument("--normalize-external", action="store_true",
                    help="also apply normalize.py rewrite rules (for Qwen and other external models)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="score photos without a prediction as empty instead of failing")
    args = ap.parse_args(argv)

    report = evaluate_model(read_rows(args.manifest), read_rows(args.predictions), args.name,
                            args.normalize_external, args.allow_missing)
    paths = write_report(report, args.out)
    print(format_summary(report))
    print("wrote", paths["metrics"], "and", paths["scored"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
