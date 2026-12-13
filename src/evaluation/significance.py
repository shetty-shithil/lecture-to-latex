"""Is the gap between two models real, or luck of this particular photo set?

Every model is scored on the same photos, so the comparison is *paired*: for each photo we know
whether model A and model B got it right, and by how much they missed.

- **Exact match: exact McNemar test.** Only photos where exactly one model is right matter. If A is
  right on ``b`` of them and B on ``c``, then under "no difference" each of those ``b + c`` photos is
  a fair coin flip; the p-value is the chance of a split at least this uneven (two-sided).
- **Error (NED): paired bootstrap and Wilcoxon signed-rank test.** The bootstrap resamples the
  photos with replacement 10,000 times and reports a 95% interval for the difference in mean NED;
  if the interval excludes 0 the difference is unlikely to be chance. Wilcoxon gives a p-value.
- **Per-model 95% intervals** for exact match and NED (bootstrap over photos).
- **Several comparisons at once:** p-values of the listed comparisons are also reported after the
  Holm correction, so that looking at many pairs does not manufacture "significant" results.

The comparison list in ``DEFAULT_PAIRS`` is fixed in the code, i.e. before any result is read.
What the test cannot say: with 200 photos only large gaps are detectable, the photos come from four
writers, and "not significant" means "not shown", not "equal".

Run (after ``run_model`` / ``evaluate`` wrote ``results/predictions/<prefix><name>_scored.csv``)::

    python -m src.evaluation.significance --results results --prefix test_
    python -m src.evaluation.significance --pairs a:b c:d     # your own pairs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

N_BOOT = 10_000
SEED = 0

# (model A, model B, what the comparison answers). Fixed before the test results were read.
DEFAULT_PAIRS: List[Tuple[str, str, str]] = [
    ("finetune_50k_tilt_20ep", "qwen_original", "final model vs Qwen (original photos)"),
    ("finetune_50k_tilt_20ep", "qwen_cleaned", "final model vs Qwen (cleaned images)"),
    ("finetune_50k_tilt_20ep", "finetune_50k_tilt", "20 vs 10 epochs (50K + tilt)"),
    ("finetune_50k_tilt", "finetune_50k", "tilt augmentation at 50K"),
    ("finetune_tilt", "finetune_20ep", "tilt augmentation at 10K"),
    ("finetune_50k", "finetune_20ep", "50K vs 10K human data"),
    ("finetune_20ep", "scratch", "synthetic pretraining vs from scratch"),
    ("scratch", "scratch_seed1", "same recipe, two random seeds (how big is plain luck)"),
    ("scratch", "no_2d_pos", "2D position encoding on vs off"),
    ("scratch", "ablation_small_encoder", "full vs smaller encoder"),
    ("scratch", "ablation_one_decoder_layer", "full vs one decoder layer"),
    ("qwen_original", "qwen_cleaned", "Qwen on original photos vs cleaned images"),
]


# ------------------------------------------------------------------ the statistics
def mcnemar_exact(a_right: Sequence[bool], b_right: Sequence[bool]) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired right/wrong outcomes."""
    a = np.asarray(a_right, bool)
    b = np.asarray(b_right, bool)
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * float(stats.binom.cdf(min(only_a, only_b), n, 0.5)))
    return {"only_a_right": only_a, "only_b_right": only_b,
            "both_right": int((a & b).sum()), "both_wrong": int((~a & ~b).sum()), "p": p}


def paired_bootstrap(diff: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, float]:
    """Mean of ``diff`` (per photo, A minus B) with a 95% bootstrap interval over photos."""
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def wilcoxon_p(diff: Sequence[float]) -> float:
    d = np.asarray(diff, float)
    if not np.any(d):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def interval(values: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, float]:
    return paired_bootstrap(values, n_boot, seed)


# ---------------------------------------------------------------------- the report
def load_scored(results: Path, prefix: str, name: str) -> Dict[str, Dict[str, float]]:
    path = results / "predictions" / f"{prefix}{name}_scored.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image_id"]: {"exact": float(r["exact"]), "ned": float(r["ned"])}
                for r in csv.DictReader(f)}


def compare(a: Dict[str, Dict[str, float]], b: Dict[str, Dict[str, float]]) -> Dict:
    ids = sorted(a)
    if set(ids) != set(b):
        raise ValueError("the two models were not scored on the same photos")
    a_right = [a[i]["exact"] == 1.0 for i in ids]
    b_right = [b[i]["exact"] == 1.0 for i in ids]
    diff = [a[i]["ned"] - b[i]["ned"] for i in ids]            # negative: A makes smaller mistakes
    return {"n": len(ids), "exact": mcnemar_exact(a_right, b_right),
            "ned_difference": {**paired_bootstrap(diff), "wilcoxon_p": wilcoxon_p(diff)}}


def build_report(results: Path, prefix: str,
                 pairs: Sequence[Tuple[str, str, str]] = DEFAULT_PAIRS) -> Dict:
    names = sorted({n for a, b, _ in pairs for n in (a, b)})
    scored = {n: load_scored(results, prefix, n) for n in names}
    models = {}
    for n, rows in scored.items():
        ids = sorted(rows)
        models[n] = {"n": len(ids),
                     "exact_match": interval([rows[i]["exact"] for i in ids]),
                     "ned": interval([rows[i]["ned"] for i in ids])}
    comparisons = []
    for a, b, why in pairs:
        comparisons.append({"a": a, "b": b, "question": why, **compare(scored[a], scored[b])})
    adj_exact = holm([c["exact"]["p"] for c in comparisons])
    adj_ned = holm([c["ned_difference"]["wilcoxon_p"] for c in comparisons])
    for c, pe, pn in zip(comparisons, adj_exact, adj_ned):
        c["exact"]["p_holm"] = pe
        c["ned_difference"]["wilcoxon_p_holm"] = pn
    return {"n_bootstrap": N_BOOT, "seed": SEED, "models": models, "comparisons": comparisons}


def format_markdown(report: Dict) -> str:
    L = ["# Significance tests", "",
         "Paired over the same photos. A positive exact-match gap means A is right on more photos. "
         "A negative error gap means A makes smaller mistakes. `p (Holm)` is corrected for the "
         f"{len(report['comparisons'])} comparisons listed; 'yes' means p (Holm) below 0.05.", "",
         "## Each model with a 95% interval", "",
         "| Model | Exact match | Error (NED) |", "|---|---|---|"]
    for n, m in report["models"].items():
        e, d = m["exact_match"], m["ned"]
        L.append(f"| {n} | {e['mean']:.1%} ({e['ci_low']:.1%} to {e['ci_high']:.1%}) | "
                 f"{d['mean']:.3f} ({d['ci_low']:.3f} to {d['ci_high']:.3f}) |")
    L += ["", "## Comparisons", "",
          "| A vs B | Question | Right only A / only B | p exact (Holm) | Error gap A-B (95% interval) | p error (Holm) | Real? |",
          "|---|---|---|---|---|---|---|"]
    for c in report["comparisons"]:
        x, d = c["exact"], c["ned_difference"]
        real_x, real_d = x["p_holm"] < 0.05, d["wilcoxon_p_holm"] < 0.05
        verdict = " and ".join(t for t, ok in (("exact", real_x), ("error", real_d)) if ok) or "no"
        L.append(f"| {c['a']} vs {c['b']} | {c['question']} | {x['only_a_right']} / {x['only_b_right']} | "
                 f"{x['p']:.3g} ({x['p_holm']:.3g}) | {d['mean']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}) | "
                 f"{d['wilcoxon_p']:.3g} ({d['wilcoxon_p_holm']:.3g}) | {verdict} |")
    return "\n".join(L) + "\n"


def _parse_pair(text: str) -> Tuple[str, str, str]:
    a, _, b = text.partition(":")
    if not b:
        raise argparse.ArgumentTypeError(f"pair must look like A:B, got {text!r}")
    return a, b, f"{a} vs {b}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", default="test_", help="prefix of the scored files, e.g. test_")
    ap.add_argument("--pairs", nargs="*", type=_parse_pair, help="own comparisons A:B (default: the fixed list)")
    ap.add_argument("--out", default=None, help="folder for significance.json / .md (default: <results>/)")
    args = ap.parse_args(argv)
    results = Path(args.results)
    report = build_report(results, args.prefix, args.pairs or DEFAULT_PAIRS)
    out = Path(args.out) if args.out else results
    out.mkdir(parents=True, exist_ok=True)
    (out / "significance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "significance.md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
