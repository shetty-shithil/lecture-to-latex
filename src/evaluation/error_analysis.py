"""Error analysis, optional confidence analysis, and plots.

Works on token lists. Everything here is descriptive: it explains the scores from
``metrics.py`` and does not change them.

Error categories (``categorize``), checked in this order:
- ``exact``            token sequences identical
- ``structure_error``  the counts of structure tokens differ
                       (``\\frac \\sqrt \\int \\sum \\prod \\begin ^ _``)
- ``minor_error``      same structure, NED <= ``minor_threshold`` (default 0.2)
- ``major_error``      same structure, NED above that (many wrong symbols)
Independently, ``invalid_latex`` flags a prediction with unbalanced braces.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.metrics import normalized_edit_distance, to_tokens  # noqa: E402

STRUCTURE_TOKENS = ("\\frac", "\\sqrt", "\\int", "\\sum", "\\prod", "\\begin", "^", "_")
CATEGORIES = ("exact", "minor_error", "major_error", "structure_error")

# Categorical slots 1-3 of the reference palette (blue, orange, aqua), light surface.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd7"

Op = Tuple[str, Optional[int], Optional[int]]  # (kind, pred_index, gt_index)


# --------------------------------------------------------------------- alignment
def align(pred, gt) -> List[Op]:
    """Minimal edit script turning ``pred`` into ``gt``.

    Returns ``(kind, pred_idx, gt_idx)`` with kind in ``match``, ``sub``, ``ins``
    (pred has an extra token) and ``del`` (pred is missing a gt token)."""
    p, g = to_tokens(pred), to_tokens(gt)
    n, m = len(p), len(g)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (p[i - 1] != g[j - 1]))
    ops: List[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (p[i - 1] != g[j - 1]):
            ops.append(("match" if p[i - 1] == g[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("ins", i - 1, None))
            i -= 1
        else:
            ops.append(("del", None, j - 1))
            j -= 1
    return ops[::-1]


# ------------------------------------------------------------------- categories
def _structure_counts(tokens: Sequence[str]) -> Counter:
    return Counter(t for t in tokens if t in STRUCTURE_TOKENS)


def is_invalid_latex(tokens: Sequence[str]) -> bool:
    """Unbalanced braces (or a closing brace before its opener)."""
    depth = 0
    for t in tokens:
        depth += (t == "{") - (t == "}")
        if depth < 0:
            return True
    return depth != 0


def categorize(pred, gt, minor_threshold: float = 0.2) -> str:
    p, g = to_tokens(pred), to_tokens(gt)
    if p == g:
        return "exact"
    if _structure_counts(p) != _structure_counts(g):
        return "structure_error"
    return "minor_error" if normalized_edit_distance(p, g) <= minor_threshold else "major_error"


def category_table(rows: Sequence[Dict], pred_key: str = "prediction", gt_key: str = "ground_truth",
                   group_by: Optional[str] = None) -> Dict[str, Dict]:
    """Counts and shares of each category (and ``invalid_latex``), overall or per group."""
    groups: Dict[str, List[Dict]] = {"all": list(rows)}
    if group_by:
        groups = {}
        for r in rows:
            groups.setdefault(str(r[group_by]), []).append(r)
    table = {}
    for name, items in sorted(groups.items()):
        cats = Counter(categorize(r[pred_key], r[gt_key]) for r in items)
        invalid = sum(is_invalid_latex(to_tokens(r[pred_key])) for r in items)
        n = len(items)
        table[name] = {"n": n, "invalid_latex": invalid,
                       **{c: cats.get(c, 0) for c in CATEGORIES},
                       **{f"{c}_share": cats.get(c, 0) / n for c in CATEGORIES}}
    return table


# ----------------------------------------------------------------- confusions
def confusions(rows: Sequence[Dict], pred_key: str = "prediction", gt_key: str = "ground_truth",
               top: int = 15) -> Dict[str, List[Tuple[Tuple[str, str], int]]]:
    """Most common token-level errors. Keys: ``substitutions`` ((gt, pred) pairs),
    ``missed`` (gt tokens the model left out) and ``extra`` (tokens the model added)."""
    subs, missed, extra = Counter(), Counter(), Counter()
    for r in rows:
        p, g = to_tokens(r[pred_key]), to_tokens(r[gt_key])
        for kind, i, j in align(p, g):
            if kind == "sub":
                subs[(g[j], p[i])] += 1
            elif kind == "del":
                missed[(g[j], "")] += 1
            elif kind == "ins":
                extra[("", p[i])] += 1
    return {"substitutions": subs.most_common(top), "missed": missed.most_common(top),
            "extra": extra.most_common(top)}


# ------------------------------------------------------------ confidence analysis
def auroc(scores: Sequence[float], positives: Sequence[bool]) -> float:
    """Area under the ROC curve via ranks (ties get the average rank). NaN if one class is empty."""
    pos = [s for s, y in zip(scores, positives) if y]
    neg = [s for s, y in zip(scores, positives) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def confidence_report(items: Sequence[Dict], bins: int = 10) -> Dict:
    """Does the model's own token probability tell right from wrong?

    ``items``: dicts with ``pred_tokens``, ``gt_tokens`` and ``probs`` (one probability per
    predicted token, e.g. from ``Prediction.probs``).

    A predicted token counts as *correct* if it is matched in the edit alignment.
    Returns mean probability of correct vs wrong tokens, a calibration table
    (confidence bin -> observed accuracy) and, per expression, how well the minimum
    token probability separates exact matches from errors (AUROC)."""
    conf, correct = [], []
    seq_min, seq_exact = [], []
    for it in items:
        p, g, probs = list(it["pred_tokens"]), list(it["gt_tokens"]), list(it["probs"])
        if len(probs) != len(p):
            raise ValueError("probs must have one entry per predicted token")
        matched = {i for kind, i, _ in align(p, g) if kind == "match"}
        for i, pr in enumerate(probs):
            conf.append(pr)
            correct.append(i in matched)
        if probs:
            seq_min.append(min(probs))
            seq_exact.append(p == g)
    right = [c for c, ok in zip(conf, correct) if ok]
    wrong = [c for c, ok in zip(conf, correct) if not ok]
    table = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [k for k, c in enumerate(conf) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx),
                          "mean_confidence": sum(conf[k] for k in idx) / len(idx),
                          "accuracy": sum(correct[k] for k in idx) / len(idx)})
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    return {
        "n_tokens": len(conf),
        "mean_prob_correct": mean(right),
        "mean_prob_wrong": mean(wrong),
        "calibration": table,
        "auroc_min_prob_vs_exact": auroc(seq_min, seq_exact),
    }


# -------------------------------------------------------------------------- plots
def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_breakdown(breakdown: Dict[str, Dict[str, float]], metric: str, path, title: str,
                   lower_is_better: Optional[bool] = None) -> Path:
    """Horizontal bars of ``metric`` (``ned`` or ``exact_match``) per group, with n in the label."""
    names = list(breakdown)
    values = [breakdown[k][metric] for k in names]
    labels = [f"{k}  (n={int(breakdown[k]['n'])})" for k in names]
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(names) + 1.4), dpi=150)
    bars = ax.barh(range(len(names)), values, height=0.55, color=SERIES_COLORS[0])
    ax.set_yticks(range(len(names)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    if lower_is_better is None:
        lower_is_better = metric == "ned"
    ax.set_xlabel(f"{metric} ({'lower' if lower_is_better else 'higher'} is better)", color=MUTED)
    for bar, v in zip(bars, values):
        ax.text(min(v + 0.01, 0.93), bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                va="center", fontsize=8, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(results: Dict[str, Dict[str, float]], path, title: str = "Models on the phone-photo test set") -> Path:
    """Two panels (NED, exact match), one bar per model. ``results``: name -> overall summary."""
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(8, 0.5 * len(names) + 1.6), dpi=150, sharey=True)
    for ax, metric, label in zip(axes, ("ned", "exact_match"),
                                 ("Normalized edit distance (lower is better)", "Exact match (higher is better)")):
        vals = [results[n][metric] for n in names]
        bars = ax.barh(range(len(names)), vals, height=0.55,
                       color=[SERIES_COLORS[i % len(SERIES_COLORS)] for i in range(len(names))])
        ax.set_xlim(0, 1)
        ax.set_xlabel(label, color=MUTED, fontsize=9)
        for bar, v in zip(bars, vals):
            ax.text(min(v + 0.01, 0.93), bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                    va="center", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return _save(fig, path)


def plot_calibration(report: Dict, path, title: str = "Token confidence vs accuracy") -> Path:
    """Observed accuracy per confidence bin, with the diagonal for perfect calibration."""
    table = report["calibration"]
    fig, ax = plt.subplots(figsize=(4.5, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.0)
    ax.plot([r["mean_confidence"] for r in table], [r["accuracy"] for r in table],
            color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted probability", color=MUTED)
    ax.set_ylabel("share of tokens correct", color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    return _save(fig, path)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
