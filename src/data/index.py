"""Annotation index: one small record per InkML file, without strokes.

Reading only the label annotation (first 16 KB of each file) keeps this fast
and lets later steps (sampling, coverage, leakage checks) avoid touching the
600k InkML files again. The index is cached as JSONL under ``data/processed``.
"""
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from .tokenizer import LatexTokenizer

_LABEL_RE = re.compile(r'<annotation type="normalizedLabel">(.*?)</annotation>', re.S)
_INT_TOKENS = {r"\int", r"\iint", r"\iiint", r"\oint"}
FLAG_NAMES = ["frac", "nested_frac", "sup", "sub", "sqrt", "integral", "sum", "matrix", "brackets"]


def _group_end(tokens: list, start: int) -> Optional[int]:
    """Index of the ``}`` matching the ``{`` at ``start`` (None if absent/unbalanced)."""
    if start >= len(tokens) or tokens[start] != "{":
        return None
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i] == "{":
            depth += 1
        elif tokens[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def max_brace_depth(tokens: list) -> int:
    depth = best = 0
    for t in tokens:
        if t == "{":
            depth += 1
            best = max(best, depth)
        elif t == "}":
            depth = max(depth - 1, 0)
    return best


def structure_flags(tokens: list) -> list:
    """Names (from ``FLAG_NAMES``) of the structures present in a token list."""
    s = set(tokens)
    flags = []
    if r"\frac" in s:
        flags.append("frac")
        for i, t in enumerate(tokens):  # a \frac inside another \frac's arguments
            if t != r"\frac":
                continue
            end1 = _group_end(tokens, i + 1)
            end2 = _group_end(tokens, end1 + 1) if end1 is not None else None
            if end2 is not None and r"\frac" in tokens[i + 2:end2]:
                flags.append("nested_frac")
                break
    if "^" in s:
        flags.append("sup")
    if "_" in s:
        flags.append("sub")
    if r"\sqrt" in s:
        flags.append("sqrt")
    if s & _INT_TOKENS:
        flags.append("integral")
    if r"\sum" in s:
        flags.append("sum")
    if r"\begin" in s:
        flags.append("matrix")
    if s & {"(", "[", r"\{"}:
        flags.append("brackets")
    return flags


def _read_label(path: Path) -> Optional[str]:
    with open(path, encoding="utf-8") as f:
        m = _LABEL_RE.search(f.read(16384))
    return html.unescape(m.group(1)) if m else None


def build_index(split_dir, split: str, workers: int = 8) -> list:
    """Records ``{id, split, label, n_tokens, depth, flags}`` for every file in a split directory.

    Files without a label are skipped, so compare ``len(records)`` with the file count if it matters.
    """
    files = sorted(Path(split_dir).iterdir())
    with ThreadPoolExecutor(workers) as ex:
        labels = list(ex.map(_read_label, files, chunksize=512))
    records = []
    for p, label in zip(files, labels):
        if not label:
            continue
        toks = LatexTokenizer.tokenize(label)
        records.append({"id": p.stem, "split": split, "label": label, "n_tokens": len(toks),
                        "depth": max_brace_depth(toks), "flags": structure_flags(toks)})
    return records


def save_index(records: list, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_index(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def get_index(root, split: str, cache_dir, rebuild: bool = False) -> list:
    """Load the cached index for ``split`` or build and cache it. ``root`` = MathWriting folder."""
    cache = Path(cache_dir) / f"index_{split}.jsonl"
    if cache.exists() and not rebuild:
        return load_index(cache)
    records = build_index(Path(root) / split, split)
    save_index(records, cache)
    return records
