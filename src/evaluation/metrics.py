"""Evaluation metrics for handwritten math recognition.

All metrics work on **token sequences**, using the same tokenizer as training,
so a model's prediction and the hand-typed ground truth are compared the same way.

- Normalized edit distance (NED): ``D(P, G) / max(|P|, |G|)``, with ``D`` the
  Levenshtein distance (insert, delete, substitute each cost 1). Lower is better;
  0.0 means identical. Two empty sequences score 0.0.
- Exact match: 1 if the two token sequences are identical, else 0.

Normalization is deliberately conservative: strings are only tokenized
(which makes spacing irrelevant). Nothing else is rewritten, so expressions that
differ in structure are never treated as equal.

Inputs may be LaTeX strings or sequences of tokens (``list[str]``) or token ids
(``list[int]``). Ids and strings must not be mixed within one comparison.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Union

from src.data.tokenizer import LatexTokenizer

Sequenceish = Union[str, Sequence[Hashable]]

# Upper bounds (inclusive) of the ground-truth length buckets, in tokens.
DEFAULT_LENGTH_EDGES = (10, 20, 40)


def to_tokens(x: Sequenceish) -> list:
    """LaTeX string -> token list; any other sequence is copied as a list."""
    if isinstance(x, str):
        return LatexTokenizer.tokenize(x)
    return list(x)


def edit_distance(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Levenshtein distance between two sequences (two-row dynamic programme)."""
    a, b = list(a), list(b)
    if len(a) < len(b):  # keep the inner row as short as possible
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,                        # delete from a
                current[j - 1] + 1,                     # insert into a
                previous[j - 1] + (item_a != item_b),   # substitute
            ))
        previous = current
    return previous[-1]


def normalized_edit_distance(pred: Sequenceish, gt: Sequenceish) -> float:
    """``D(pred, gt) / max(len(pred), len(gt))``; 0.0 if both are empty."""
    p, g = to_tokens(pred), to_tokens(gt)
    longest = max(len(p), len(g))
    if longest == 0:
        return 0.0
    return edit_distance(p, g) / longest


def exact_match(pred: Sequenceish, gt: Sequenceish) -> bool:
    """True iff the two token sequences are identical."""
    return to_tokens(pred) == to_tokens(gt)


def length_bucket(n_tokens: int, edges: Sequence[int] = DEFAULT_LENGTH_EDGES) -> str:
    """Bucket label for a ground-truth length, e.g. ``"1-10"``, ``"11-20"``, ``">40"``."""
    low = 1
    for high in edges:
        if n_tokens <= high:
            return f"{low}-{high}"
        low = high + 1
    return f">{edges[-1]}"


def score_pair(pred: Sequenceish, gt: Sequenceish) -> Dict[str, float]:
    """Per-expression scores: ``ned``, ``exact`` (0/1) and ground-truth length ``gt_len``."""
    p, g = to_tokens(pred), to_tokens(gt)
    return {
        "ned": normalized_edit_distance(p, g),
        "exact": float(p == g),
        "gt_len": len(g),
    }


def score_rows(rows: Iterable[dict], pred_key: str = "prediction",
               gt_key: str = "ground_truth") -> List[dict]:
    """Copy each row (e.g. a manifest row plus the model output) and add its scores
    and a ``length_bucket`` field."""
    scored = []
    for row in rows:
        out = dict(row)
        out.update(score_pair(row[pred_key], row[gt_key]))
        out["length_bucket"] = length_bucket(out["gt_len"])
        scored.append(out)
    return scored


def summarize(scored: Sequence[dict]) -> Dict[str, float]:
    """Mean NED and exact-match rate over scored rows (each expression counts once)."""
    n = len(scored)
    if n == 0:
        return {"n": 0, "ned": float("nan"), "exact_match": float("nan")}
    return {
        "n": n,
        "ned": sum(r["ned"] for r in scored) / n,
        "exact_match": sum(r["exact"] for r in scored) / n,
    }


def breakdown(scored: Sequence[dict], by: str) -> Dict[str, Dict[str, float]]:
    """Summaries grouped by a field, e.g. ``writer_id``, ``lighting``, ``camera_angle``,
    ``expression_type`` or ``length_bucket``. Groups come back sorted by name."""
    groups: Dict[str, list] = defaultdict(list)
    for row in scored:
        groups[str(row[by])].append(row)
    return {name: summarize(groups[name]) for name in sorted(groups)}


def evaluate(preds: Sequence[Sequenceish], gts: Sequence[Sequenceish],
             tokenizer: Optional[LatexTokenizer] = None) -> Dict[str, float]:
    """Overall NED and exact match for parallel lists of predictions and ground truths.

    If ``tokenizer`` is given, id sequences are decoded to token strings first.
    """
    if len(preds) != len(gts):
        raise ValueError(f"got {len(preds)} predictions but {len(gts)} ground truths")
    if tokenizer is not None:
        preds = [tokenizer.decode_tokens(p) if not isinstance(p, str) else p for p in preds]
        gts = [tokenizer.decode_tokens(g) if not isinstance(g, str) else g for g in gts]
    return summarize([score_pair(p, g) for p, g in zip(preds, gts)])
