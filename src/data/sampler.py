"""Seeded, stratified selection of training subsets.

Strata = (length bucket) x (primary structure). Allocation is *tempered*
proportional (size ** alpha, alpha < 1), so rare strata such as long matrices
are over-represented compared with plain random sampling, but common
strata still dominate. A small reserve then tops up rare symbols so that every
vocabulary token appears at least ``min_per_token`` times where the pool allows.
"""
import random
from collections import Counter, defaultdict
from typing import Iterable, Optional

from .tokenizer import LatexTokenizer

LENGTH_EDGES = [8, 16, 24, 32, 48, 64, 96]  # buckets: <8, 8-15, ... , >=96 (tokens)
STRUCTURE_PRIORITY = ["matrix", "nested_frac", "frac", "integral", "sum", "sqrt", "sup_sub", "brackets", "plain"]


def length_bucket(n_tokens: int) -> int:
    for i, e in enumerate(LENGTH_EDGES):
        if n_tokens < e:
            return i
    return len(LENGTH_EDGES)


def primary_structure(flags: Iterable[str]) -> str:
    f = set(flags)
    if "sup" in f or "sub" in f:
        f.add("sup_sub")
    for name in STRUCTURE_PRIORITY[:-1]:
        if name in f:
            return name
    return "plain"


def stratum(record: dict) -> tuple:
    return (length_bucket(record["n_tokens"]), primary_structure(record["flags"]))


def _allocate(sizes: dict, k: int, alpha: float) -> dict:
    """Split ``k`` picks across strata, weight size**alpha, capped at stratum size."""
    alloc = {s: 0 for s in sizes}
    remaining = min(k, sum(sizes.values()))
    open_ = {s for s, n in sizes.items() if n > 0}
    while remaining > 0 and open_:
        total_w = sum(sizes[s] ** alpha for s in open_)
        shares = {s: remaining * sizes[s] ** alpha / total_w for s in sorted(open_)}
        given = 0
        for s in sorted(open_):
            take = min(int(shares[s]), sizes[s] - alloc[s])
            alloc[s] += take
            given += take
        remaining -= given
        # hand out the rounding leftovers by largest fractional share
        for s in sorted(open_, key=lambda s: (-(shares[s] - int(shares[s])), s)):
            if remaining <= 0:
                break
            if alloc[s] < sizes[s]:
                alloc[s] += 1
                remaining -= 1
        open_ = {s for s in open_ if alloc[s] < sizes[s]}
        if given == 0 and remaining > 0 and not open_:
            break
    return alloc


def _stratified_pick(pool: list, k: int, rng: random.Random, alpha: float) -> list:
    groups = defaultdict(list)
    for r in pool:
        groups[stratum(r)].append(r)
    alloc = _allocate({s: len(v) for s, v in groups.items()}, k, alpha)
    picked = []
    for s in sorted(groups):
        picked += rng.sample(groups[s], alloc[s]) if alloc[s] else []
    return picked


def select_subset(records: list, n: int, seed: int = 0, exclude_labels: Optional[set] = None,
                  alpha: float = 0.7, min_per_token: int = 5, reserve_frac: float = 0.1) -> list:
    """Pick ``n`` records (or fewer if the pool is smaller), deterministically for a given seed.

    ``exclude_labels``: normalized labels that must not appear (leakage filter against the test set).
    """
    exclude = exclude_labels or set()
    pool = sorted((r for r in records if r["label"] not in exclude), key=lambda r: r["id"])
    n = min(n, len(pool))
    rng = random.Random(seed)
    reserve = int(n * reserve_frac)

    chosen = _stratified_pick(pool, n - reserve, rng, alpha)
    chosen_ids = {r["id"] for r in chosen}

    # --- top-up: make sure rare tokens appear at least min_per_token times ---
    counts = Counter()
    for r in chosen:
        counts.update(LatexTokenizer.tokenize(r["label"]))
    rest = [r for r in pool if r["id"] not in chosen_ids]
    by_token = defaultdict(list)
    rest_toks = {}
    for r in rest:
        toks = LatexTokenizer.tokenize(r["label"])
        rest_toks[r["id"]] = toks
        for t in set(toks):
            by_token[t].append(r)
    added = 0
    for t in sorted(by_token, key=lambda t: (len(by_token[t]), t)):  # rarest first
        need = min_per_token - counts[t]
        cands = [r for r in by_token[t] if r["id"] not in chosen_ids]
        rng.shuffle(cands)
        for r in cands[:max(need, 0)]:
            if added >= reserve:
                break
            chosen.append(r)
            chosen_ids.add(r["id"])
            counts.update(rest_toks[r["id"]])
            added += 1
    # --- spend any unused reserve on ordinary stratified picks ---
    left = n - len(chosen)
    if left > 0:
        chosen += _stratified_pick([r for r in pool if r["id"] not in chosen_ids], left, rng, alpha)
    return sorted(chosen, key=lambda r: r["id"])
