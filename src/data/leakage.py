"""Leakage filter: no test expression may be answerable from the training data.

Comparison is on **token sequences** (via ``LatexTokenizer.tokenize``), so spacing or
formatting differences in the raw strings cannot hide a duplicate.

Limits (document these in the report): only *exact* normalized matches are detected.
A training expression that differs by one symbol, uses an equivalent but differently
written form (``\\frac{1}{2}`` vs ``0.5``), or is the same math by another writer's
choice of notation is NOT caught. The check also depends on the test labels being
typed in MathWriting's normalization convention.
"""
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence, Union

from .tokenizer import LatexTokenizer


def token_key(label: str) -> tuple:
    return tuple(LatexTokenizer.tokenize(label))


def load_test_labels(path) -> list:
    """One normalized label per line; blank lines ignored, duplicates kept once, order preserved."""
    seen, out = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and token_key(line) not in seen:
            seen.add(token_key(line))
            out.append(line)
    return out


def load_exclude_labels(paths: Union[str, Path, Sequence]) -> list:
    """Union of several label sources: ``.txt`` (one label per line) or ``.csv`` with a ``ground_truth``
    (or ``label``) column, e.g. the frozen test list plus the dev expressions. Duplicates kept once."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    seen, out = set(), []
    for path in paths:
        if Path(path).suffix.lower() == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            col = next((c for c in ("ground_truth", "label") if rows and c in rows[0]), None)
            if rows and col is None:
                raise ValueError(f"{path}: need a 'ground_truth' or 'label' column")
            labels = [r[col].strip() for r in rows]
        else:
            labels = load_test_labels(path)
        for label in labels:
            if label and token_key(label) not in seen:
                seen.add(token_key(label))
                out.append(label)
    return out


def filter_records(records: Sequence[dict], test_labels: Iterable[str]) -> tuple:
    """Split index records into ``(kept, removed)``; ``removed`` have a test-set token-sequence match."""
    bad = {token_key(l) for l in test_labels}
    kept, removed = [], []
    for r in records:
        (removed if token_key(r["label"]) in bad else kept).append(r)
    return kept, removed


def assert_no_leakage(records: Sequence[dict], test_labels: Iterable[str]) -> None:
    """Raise if any record matches a test label. Run this on the final training subsets."""
    _, removed = filter_records(records, test_labels)
    if removed:
        raise ValueError(f"{len(removed)} training records match test labels, e.g. "
                         f"{[(r['id'], r['label']) for r in removed[:3]]}")


def write_report(path, split: str, removed: Sequence[dict], n_pool: int, n_test: int) -> None:
    """Save what was removed so the report can state it."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "split": split, "pool_size": n_pool, "test_labels": n_test, "removed": len(removed),
        "removed_records": [{"id": r["id"], "label": r["label"]} for r in removed]},
        ensure_ascii=False, indent=1), encoding="utf-8")
