"""Single-symbol training data for the CNN baseline.

Source: the ``symbols`` split of MathWriting (``mathwriting-2024/symbols/*.inkml``),
6,423 handwritten single symbols over 229 labels, cut by hand out of ``train``
expressions. The 10k expression samples cannot be used here: their labels say
which expression an image shows, not which strokes form which symbol.

The test photos are never used for anything in this file.

Symbols are drawn the way a symbol looks inside a preprocessed photo
(``src.app.preprocess``): solid black strokes, pen about ``H/40`` px at ``H = 128``,
on white. The symbol's size in pixels varies from sample to sample, because a
symbol inside a photo can be anything from a small exponent to a full-height bracket.
Since the pen width is fixed in pixels, a small symbol looks "thick" after it is
scaled to the classifier's input, exactly like small symbols in a real photo.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

NS = "{http://www.w3.org/2003/InkML}"

DEFAULT_HEIGHT = 128
PEN_PX = DEFAULT_HEIGHT / 40      # same pen as render_ink / preprocess_photo at H = 128
CROP = 32                          # classifier input size (CROP x CROP)
INNER = 28                         # the symbol is scaled to fit INNER x INNER, centred

# Labels that look the same as isolated ink. The layout step decides which one is meant
# from where the symbol sits (a line above and below other symbols is a fraction bar,
# a dot at mid-height is \cdot, and so on), so the classifier only learns the shape.
COLLAPSE = {
    "\\frac": "-",
    "\\overline": "-",
    "\\underline": "-",
    "\\cdot": ".",
    "\\dot": ".",
    "\\bullet": ".",
}


def canonical(label: str) -> str:
    return COLLAPSE.get(label, label)


@dataclass
class SymbolInk:
    sample_id: str
    label: str           # canonical label (after COLLAPSE)
    raw_label: str       # label as written in the file
    strokes: list        # list of np.ndarray [n, 2] (x, y), y grows downward


def parse_symbol_inkml(path) -> SymbolInk:
    """Read one file of the symbols split (its label sits in ``label``, not ``normalizedLabel``)."""
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "") for a in root.findall(f"{NS}annotation")}
    strokes = []
    for tr in root.findall(f"{NS}trace"):
        pts = [tuple(map(float, p.split()[:2])) for p in (tr.text or "").strip().split(",")
               if len(p.split()) >= 2]
        if pts:
            strokes.append(np.asarray(pts, dtype=np.float32))
    if "label" not in ann or not strokes:
        raise ValueError(f"{path}: missing label or strokes")
    raw = ann["label"].strip()
    return SymbolInk(ann.get("sampleId", Path(path).stem), canonical(raw), raw, strokes)


def load_symbols(symbols_dir) -> List[SymbolInk]:
    files = sorted(Path(symbols_dir).glob("*.inkml"))
    if not files:
        raise FileNotFoundError(f"no .inkml files in {symbols_dir} (expected mathwriting-2024/symbols)")
    return [parse_symbol_inkml(f) for f in files]


def split_symbols(symbols: Sequence[SymbolInk], val_frac: float = 0.1, seed: int = 0):
    """Seeded split, stratified by label so every label with 2+ samples is in train and val."""
    rng = np.random.default_rng(seed)
    by_label: Dict[str, List[SymbolInk]] = {}
    for s in symbols:
        by_label.setdefault(s.label, []).append(s)
    train, val = [], []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda s: s.sample_id)
        rng.shuffle(group)
        n_val = int(round(len(group) * val_frac)) if len(group) >= 2 else 0
        n_val = max(n_val, 1) if len(group) >= 5 else n_val
        val += group[:n_val]
        train += group[n_val:]
    return train, val


# Typical height of a plain character (digit / letter) in ink units, used to give symbols
# their natural relative size (a "." is tiny next to a "7"). Computed from the data.
def reference_height(symbols: Sequence[SymbolInk]) -> float:
    plain = [s for s in symbols if len(s.label) == 1 and s.label.isalnum()]
    hs = [np.ptp(np.concatenate(s.strokes)[:, 1]) for s in (plain or symbols)]
    return float(np.median(hs))


def draw_strokes(strokes: Sequence[np.ndarray], scale: float, pen: float = PEN_PX,
                 supersample: int = 3) -> np.ndarray:
    """Draw strokes at ``scale`` px per ink unit with a ``pen``-px pen, cropped to the ink.

    Returns float32 [h, w], 1.0 = paper, 0.0 = ink (the same pen style as render_ink)."""
    pts = np.concatenate(strokes)
    lo = pts.min(0)
    margin = pen + 2
    w = int(math.ceil(np.ptp(pts[:, 0]) * scale + 2 * margin))
    h = int(math.ceil(np.ptp(pts[:, 1]) * scale + 2 * margin))
    s = supersample
    canvas = Image.new("L", (max(w, 1) * s, max(h, 1) * s), 255)
    d = ImageDraw.Draw(canvas)
    lw = max(int(round(pen * s)), 1)
    for st in strokes:
        xy = [(((x - lo[0]) * scale + margin) * s, ((y - lo[1]) * scale + margin) * s) for x, y in st]
        if len(xy) > 1:
            d.line(xy, fill=0, width=lw, joint="curve")
        for x, y in (xy[0], xy[-1]):
            d.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=0)
    img = np.asarray(canvas.resize((max(w, 1), max(h, 1)), Image.LANCZOS), dtype=np.float32) / 255.0
    return crop_to_ink(img)


def crop_to_ink(img: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    ys, xs = np.nonzero(img < threshold)
    if xs.size == 0:
        return img
    return img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def normalize_crop(img: np.ndarray) -> np.ndarray:
    """A cropped symbol (float [h, w], 1.0 = paper) -> float32 [CROP, CROP].

    Aspect ratio is kept: the longer side is scaled to INNER and the symbol is centred,
    so a "-" stays a flat line and a "|" stays a thin bar. Used for training and inference."""
    img = crop_to_ink(img)
    h, w = img.shape
    scale = INNER / max(h, w)
    nh, nw = max(int(round(h * scale)), 1), max(int(round(w * scale)), 1)
    small = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                       dtype=np.float32) / 255.0
    out = np.ones((CROP, CROP), dtype=np.float32)
    top, left = (CROP - nh) // 2, (CROP - nw) // 2
    out[top: top + nh, left: left + nw] = small
    return out


def augment_strokes(strokes: Sequence[np.ndarray], rng: np.random.Generator,
                    max_rotate_deg: float = 8.0, max_shear: float = 0.2,
                    max_stretch: float = 0.15) -> list:
    """Small random rotation, shear and aspect change (handwriting variation, not photo effects)."""
    a = math.radians(rng.uniform(-max_rotate_deg, max_rotate_deg))
    sh = rng.uniform(-max_shear, max_shear)
    sx = math.exp(rng.uniform(-max_stretch, max_stretch))
    sy = math.exp(rng.uniform(-max_stretch, max_stretch))
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    m = rot @ np.array([[1.0, sh], [0.0, 1.0]]) @ np.diag([sx, sy])
    centre = np.concatenate(strokes).mean(0)
    return [((st - centre) @ m.T + centre).astype(np.float32) for st in strokes]


def render_symbol(sym: SymbolInk, ref_height: float, rng: Optional[np.random.Generator] = None,
                  char_px: float = 48.0) -> np.ndarray:
    """One training input [CROP, CROP]. ``char_px`` is how tall a plain character would be in
    the 128-px image; with ``rng`` it is drawn at random and the strokes are augmented."""
    strokes = sym.strokes
    pen = PEN_PX
    if rng is not None:
        strokes = augment_strokes(strokes, rng)
        char_px = float(np.exp(rng.uniform(np.log(20), np.log(110))))
        pen = PEN_PX * rng.uniform(0.8, 1.25)
    return normalize_crop(draw_strokes(strokes, char_px / ref_height, pen=pen))
