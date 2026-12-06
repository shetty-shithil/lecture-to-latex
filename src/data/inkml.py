"""InkML parsing and rendering for MathWriting.

Strokes are lists of (x, y) points; y grows downward (screen coordinates).
"""
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

NS = "{http://www.w3.org/2003/InkML}"


@dataclass
class Ink:
    sample_id: str
    label: str              # normalizedLabel (training ground truth)
    raw_label: str
    creation_method: str    # "human" or "boundingBoxes"
    strokes: list           # list of np.ndarray [n, 2] (x, y)


def parse_inkml(path) -> Ink:
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "") for a in root.findall(f"{NS}annotation")}
    strokes = []
    for tr in root.findall(f"{NS}trace"):
        pts = []
        for p in (tr.text or "").strip().split(","):
            v = p.split()
            if len(v) >= 2:
                pts.append((float(v[0]), float(v[1])))
        if pts:
            strokes.append(np.asarray(pts, dtype=np.float32))
    if "normalizedLabel" not in ann:
        raise ValueError(f"{path}: missing normalizedLabel")
    if not strokes:
        raise ValueError(f"{path}: no strokes")
    return Ink(
        sample_id=ann.get("sampleId", Path(path).stem),
        label=ann["normalizedLabel"],
        raw_label=ann.get("label", ""),
        creation_method=ann.get("inkCreationMethod", ""),
        strokes=strokes,
    )


def render_ink(ink: Ink, height: int = 128, pad: int = 8, max_width: int = 1024,
               supersample: int = 3) -> np.ndarray:
    """Render to float32 [H, W] in [0,1], 1.0 = white paper, 0.0 = ink.

    Preserves aspect ratio; height fixed to `height` (width capped at `max_width`
    by shrinking the whole image uniformly, never distorting it; any spare
    vertical space is padded with white).
    """
    allpts = np.concatenate(ink.strokes)
    lo, hi = allpts.min(0), allpts.max(0)
    w0, h0 = max(float(hi[0] - lo[0]), 1e-3), max(float(hi[1] - lo[1]), 1e-3)
    inner_h = height - 2 * pad
    scale = inner_h / h0
    if w0 * scale + 2 * pad > max_width:
        scale = (max_width - 2 * pad) / w0
        inner_h = h0 * scale
    W = int(round(w0 * scale + 2 * pad))
    H = height  # fixed height per docs/interfaces.md; extra rows stay white
    s = supersample
    canvas = Image.new("L", (W * s, H * s), 255)
    d = ImageDraw.Draw(canvas)
    lw = max(int(round(H / 40 * s)), s)  # stroke width ~ H/40 px
    off_y = (H - h0 * scale) / 2
    for st in ink.strokes:
        xy = [((x - lo[0]) * scale + pad) * s for x in st[:, 0]]
        yy = [((y - lo[1]) * scale + off_y) * s for y in st[:, 1]]
        pts = list(zip(xy, yy))
        if len(pts) == 1:
            x, y = pts[0]
            d.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=0)
        else:
            d.line(pts, fill=0, width=lw, joint="curve")
            for x, y in (pts[0], pts[-1]):
                d.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=0)
    img = canvas.resize((W, H), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0
