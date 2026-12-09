"""Split a preprocessed expression image into symbols.

Input is what ``src.app.preprocess.preprocess_photo`` returns (float [H, W], 1.0 = paper),
or a rendered training image (same style). Steps:

1. Connected components of the ink (8-connected). Most symbols are one component.
2. Symbols drawn as separate pieces ("=", "i", "j", "!", "\\div", "\\le", ...) are put
   back together: two pieces that sit above each other and are close are tried as one
   symbol, and the merge is kept only if the classifier then reads one of the
   ``MULTI_PART`` symbols with good confidence. A fraction bar is never merged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
from scipy import ndimage

from src.baseline.symbols import PEN_PX, normalize_crop

INK_THRESHOLD = 0.5

# Symbols that are often written as two or more pieces that do not touch.
MULTI_PART = {
    "=", "i", "j", "!", ";", ":", "?", "\\div", "\\le", "\\ge", "\\ne", "\\equiv", "\\approx",
    "\\simeq", "\\cong", "\\pm", "\\mp", "\\Rightarrow", "\\Leftrightarrow", "\\iff", "\\notin",
    "\\%", "\\subseteq", "\\supseteq", "\\subsetneq", "\\models", "\\vdots", "\\rightleftharpoons",
    "\\triangleq", "\\Xi", "\\exists", "\\forall", "\\pi", "\\Pi", "5", "E", "F", "H", "k", "t", "f",
}
MERGE_MIN_PROB = 0.5


@dataclass
class Symbol:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = "?"
    prob: float = 0.0
    alternatives: list = field(default_factory=list)   # [(label, prob), ...] best first
    mask: Optional[np.ndarray] = field(default=None, repr=False)  # bool [H, W], this symbol's ink only

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def _from_mask(mask: np.ndarray) -> Symbol:
    ys, xs = np.nonzero(mask)
    return Symbol(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1), mask=mask)


def components(image: np.ndarray, min_pixels: int = 3) -> List[Symbol]:
    """Connected ink components, left to right."""
    ink = np.asarray(image) < INK_THRESHOLD
    labels, n = ndimage.label(ink, structure=np.ones((3, 3), dtype=int))
    out = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        m = labels == k
        if m[sl].sum() >= min_pixels:
            out.append(_from_mask(m))
    return sorted(out, key=lambda s: (s.x0, s.y0))


def crop_symbol(image: np.ndarray, sym: Symbol) -> np.ndarray:
    """The classifier input for one symbol: only its own ink (other symbols inside its box,
    such as the digits under a square root, are blanked out)."""
    y0, y1, x0, x1 = int(sym.y0), int(sym.y1), int(sym.x0), int(sym.x1)
    patch = np.where(sym.mask[y0:y1, x0:x1], np.asarray(image)[y0:y1, x0:x1], 1.0)
    return normalize_crop(patch.astype(np.float32))


def _is_flat(s: Symbol, pen: float) -> bool:
    return s.w >= 2.5 * max(s.h, pen)


def is_fraction_bar(bar: Symbol, others: Sequence[Symbol], pen: float = PEN_PX) -> bool:
    """A flat line with a real symbol (not a dot) above it and another below it, both within its span."""
    if not _is_flat(bar, pen):
        return False
    above = below = False
    for s in others:
        if s is bar or max(s.w, s.h) < 2.5 * pen or s.w > bar.w * 1.05:
            continue
        if not (bar.x0 - 0.1 * bar.w <= s.cx <= bar.x1 + 0.1 * bar.w):
            continue
        if s.y1 <= bar.cy:
            above = True
        elif s.y0 >= bar.cy:
            below = True
    return above and below


def _merge_candidate(a: Symbol, b: Symbol) -> bool:
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    if overlap < 0.4 * min(a.w, b.w):
        return False
    top, bottom = (a, b) if a.cy <= b.cy else (b, a)
    gap = bottom.y0 - top.y1
    return gap <= 0.8 * max(a.h, b.h, a.w, b.w) and gap > -0.5 * min(a.h, b.h)


ClassifyFn = Callable[[List[np.ndarray]], List[List[tuple]]]


def segment(image: np.ndarray, classify: ClassifyFn, pen: float = PEN_PX) -> List[Symbol]:
    """Image -> labelled symbols (``label``, ``prob``, ``alternatives`` filled in)."""
    image = np.asarray(image, dtype=np.float32)
    syms = components(image)
    if not syms:
        return []
    for s, top in zip(syms, classify([crop_symbol(image, s) for s in syms])):
        s.label, s.prob, s.alternatives = top[0][0], top[0][1], top

    merged = True
    while merged:
        merged = False
        bars = {id(s) for s in syms if is_fraction_bar(s, syms, pen)}
        pairs = [(a, b) for i, a in enumerate(syms) for b in syms[i + 1:]
                 if id(a) not in bars and id(b) not in bars and _merge_candidate(a, b)]
        if not pairs:
            break
        cands = [_from_mask(a.mask | b.mask) for a, b in pairs]
        tops = classify([crop_symbol(image, c) for c in cands])
        best = None
        for (a, b), c, top in zip(pairs, cands, tops):
            label, p = top[0]
            if label in MULTI_PART and p >= MERGE_MIN_PROB and (best is None or p > best[3][0][1]):
                best = (a, b, c, top)
        if best is not None:
            a, b, c, top = best
            c.label, c.prob, c.alternatives = top[0][0], top[0][1], top
            syms = sorted([s for s in syms if s is not a and s is not b] + [c], key=lambda s: (s.x0, s.y0))
            merged = True
    return syms
