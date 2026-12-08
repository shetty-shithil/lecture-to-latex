"""Phone-photo preprocessing for inference (the same for every model we compare).

Pipeline: open -> fix EXIF rotation -> grayscale -> flatten uneven lighting ->
separate ink from paper -> drop stray marks at the photo edge and far-off specks -> crop to the ink -> trace each stroke's centre line -> redraw the way the training images
are drawn (``src.data.inkml.render_ink``): solid black strokes about ``H/40`` px
thick on pure white, the same border, aspect ratio kept, width capped at 1024.
Pen thickness, ink darkness and paper shade therefore do not reach the model.

Output follows ``docs/interfaces.md``: float32 ``[1, H, w]`` in [0, 1] with
**1.0 = white paper, 0.0 = ink**. Width ``w`` varies; batching/padding is done by
``collate`` here (or by ``collate_fn`` in the data module).

No training augmentation is ever applied here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage

DEFAULT_HEIGHT = 128
MIN_WIDTH = 16  # stride-16 encoder needs at least one feature column
# Taken from render_ink (the training renderer); at H = 128 the border is 8 px.
MAX_WIDTH = 1024
BORDER_FRAC = 8 / 128
STROKE_FRAC = 1 / 40
SUPERSAMPLE = 3
INK_THRESHOLD_CAP = 0.8  # flattened paper is ~1.0; never call anything lighter than this "ink"


@dataclass
class PreprocessResult:
    image: torch.Tensor   # [1, H, w] float32, 1.0 = paper
    width: int            # w
    cropped: bool         # False if no ink was found and the whole page was used


def _flatten_illumination(gray: np.ndarray, radius: float) -> np.ndarray:
    """Divide by a heavily blurred copy so shadows and gradients become flat white paper."""
    background = np.asarray(
        Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    flat = gray.astype(np.float32) / np.maximum(background, 1.0)
    return np.clip(flat, 0.0, 1.0)


def _otsu_threshold(values: np.ndarray) -> float:
    """Otsu threshold for a float image in [0, 1]."""
    hist, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(between))])


def _ink_mask(flat: np.ndarray) -> np.ndarray:
    """Boolean ink pixels. The 3x3 median removes sensor noise before thresholding."""
    smooth = np.asarray(
        Image.fromarray((flat * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(3)),
        dtype=np.float32) / 255.0
    return smooth < min(_otsu_threshold(smooth), INK_THRESHOLD_CAP)


def _drop_edge_marks(mask: np.ndarray) -> np.ndarray:
    """Remove corner shadows and slivers of other things at the photo's edge.

    A blob that touches the edge is dropped unless it sits on the same line as the writing
    away from the edge. If most of the dark pixels touch the edge, nothing is removed."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n < 2:
        return mask
    boxes = ndimage.find_objects(labels)
    sizes = np.bincount(labels.ravel())
    h_img, w_img = mask.shape
    edge, inside = [], []
    for k, (ys, xs) in enumerate(boxes, start=1):
        touches = ys.start == 0 or xs.start == 0 or ys.stop == h_img or xs.stop == w_img
        (edge if touches else inside).append(k)
    inside = [k for k in inside if sizes[k] >= 15]  # specks do not define where the writing is
    if not edge or not inside or sizes[inside].sum() < 0.5 * sizes[1:].sum():
        return mask
    top = min(boxes[k - 1][0].start for k in inside)
    bottom = max(boxes[k - 1][0].stop for k in inside)
    left = min(boxes[k - 1][1].start for k in inside)
    right = max(boxes[k - 1][1].stop for k in inside)
    line = bottom - top
    drop = []
    for k in edge:
        ys, xs = boxes[k - 1]
        centre = (ys.start + ys.stop) / 2
        gap = max(left - xs.stop, xs.start - right, 0)
        if not (top - 0.25 * line <= centre <= bottom + 0.25 * line and gap <= line):
            drop.append(k)
    return mask & ~np.isin(labels, drop)


def _drop_far_specks(mask: np.ndarray) -> np.ndarray:
    """Remove tiny dots well away from the writing (paper grain, crumbs, shadow edges).

    Dots that belong to the maths (i, primes, ellipses) sit close to other strokes."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n < 2:
        return mask
    boxes = ndimage.find_objects(labels)
    sizes = np.bincount(labels.ravel())
    total = sizes[1:].sum()
    core = [k for k in range(1, n + 1) if sizes[k] >= 0.02 * total]
    if not core:
        return mask
    top = min(boxes[k - 1][0].start for k in core)
    bottom = max(boxes[k - 1][0].stop for k in core)
    left = min(boxes[k - 1][1].start for k in core)
    right = max(boxes[k - 1][1].stop for k in core)
    reach = 0.25 * (bottom - top)
    drop = []
    for k in set(range(1, n + 1)) - set(core):
        ys, xs = boxes[k - 1]
        y, x = (ys.start + ys.stop) / 2, (xs.start + xs.stop) / 2
        if y < top - reach or y > bottom + reach or x < left - reach or x > right + reach:
            drop.append(k)
    return mask & ~np.isin(labels, drop)


def _ink_box(mask: np.ndarray) -> Union[Tuple[int, int, int, int], None]:
    """Bounding box (left, top, right, bottom) of the ink, or None if there is none."""
    # Ignore specks: keep only rows/columns with a few ink pixels.
    cols = np.where(mask.sum(axis=0) >= 2)[0]
    rows = np.where(mask.sum(axis=1) >= 2)[0]
    if cols.size == 0 or rows.size == 0 or mask.mean() > 0.5:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _thin(mask: np.ndarray) -> np.ndarray:
    """Reduce every stroke to its centre line (Guo-Hall thinning)."""
    img = np.pad(mask, 1).astype(bool)
    w = img.shape[1]
    flat = img.ravel()  # a view: writing to it changes img
    # neighbours p2..p9, clockwise starting north
    offsets = (-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1)
    ink = np.flatnonzero(flat)
    changed = True
    while changed:
        changed = False
        for first in (True, False):
            p2, p3, p4, p5, p6, p7, p8, p9 = (flat[ink + o] for o in offsets)
            crossings = ((~p2 & (p3 | p4)).astype(np.int8) + (~p4 & (p5 | p6))
                         + (~p6 & (p7 | p8)) + (~p8 & (p9 | p2)))
            n1 = (p9 | p2).astype(np.int8) + (p3 | p4) + (p5 | p6) + (p7 | p8)
            n2 = (p2 | p3).astype(np.int8) + (p4 | p5) + (p6 | p7) + (p8 | p9)
            n = np.minimum(n1, n2)
            side = ((p6 | p7 | ~p9) & p8) if first else ((p2 | p3 | ~p5) & p4)
            drop = (crossings == 1) & (n >= 2) & (n <= 3) & ~side
            if drop.any():
                flat[ink[drop]] = False
                ink = ink[~drop]
                changed = True
    return img[1:-1, 1:-1]


def _redraw_like_training(mask: np.ndarray, height: int) -> np.ndarray:
    """Cropped ink mask -> float32 [height, w] image in the style of ``render_ink``.

    The centre lines play the role of the recorded pen path: their bounding box is
    scaled to the inner height and they are drawn with the training pen."""
    ys, xs = np.nonzero(_thin(mask))
    if xs.size == 0:
        ys, xs = np.nonzero(mask)
    border = max(int(round(height * BORDER_FRAC)), 1)
    w0 = max(float(xs.max() - xs.min()), 1e-3)
    h0 = max(float(ys.max() - ys.min()), 1e-3)
    scale = (height - 2 * border) / h0
    if w0 * scale + 2 * border > MAX_WIDTH:
        scale = (MAX_WIDTH - 2 * border) / w0
    out_w = max(int(round(w0 * scale + 2 * border)), MIN_WIDTH)

    s = SUPERSAMPLE
    canvas = Image.new("L", (out_w * s, height * s), 255)
    d = ImageDraw.Draw(canvas)
    pen = max(int(round(height * STROKE_FRAC * s)), s)
    off_x = (out_w - w0 * scale) / 2
    off_y = (height - h0 * scale) / 2
    points = {(int(x), int(y)): (((x - xs.min()) * scale + off_x) * s, ((y - ys.min()) * scale + off_y) * s)
              for x, y in zip(xs, ys)}
    for (x, y), (px, py) in points.items():
        d.ellipse([px - pen / 2, py - pen / 2, px + pen / 2, py + pen / 2], fill=0)
        for neighbour in ((x + 1, y), (x - 1, y + 1), (x, y + 1), (x + 1, y + 1)):
            if neighbour in points:
                d.line([(px, py), points[neighbour]], fill=0, width=pen)
    out = canvas.resize((out_w, height), Image.LANCZOS)
    return np.asarray(out, dtype=np.float32) / 255.0


def preprocess_photo(source: Union[str, Path, Image.Image, np.ndarray],
                     height: int = DEFAULT_HEIGHT,
                     illumination_radius_frac: float = 0.05) -> PreprocessResult:
    """Prepare one photo (path, PIL image or HxW / HxWx3 uint8 array) for the model."""
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    elif isinstance(source, np.ndarray):
        img = Image.fromarray(source)
    else:
        img = source
    img = ImageOps.exif_transpose(img).convert("L")

    gray = np.asarray(img, dtype=np.uint8)
    # Work at a bounded size so the blur radius and cost do not depend on phone resolution.
    long_side = max(gray.shape)
    if long_side > 1600:
        scale = 1600 / long_side
        img = img.resize((max(int(img.width * scale), 1), max(int(img.height * scale), 1)),
                         Image.LANCZOS)
        gray = np.asarray(img, dtype=np.uint8)

    radius = max(illumination_radius_frac * max(gray.shape), 5.0)
    mask = _drop_far_specks(_drop_edge_marks(_ink_mask(_flatten_illumination(gray, radius))))

    box = _ink_box(mask)
    cropped = box is not None
    if box is None:  # no ink found (blank page or unusable photo): return a white image
        h, w = mask.shape
        new_w = min(max(int(round(w * height / h)), MIN_WIDTH), MAX_WIDTH)
        arr = np.ones((height, new_w), dtype=np.float32)
    else:
        left, top, right, bottom = box
        arr = _redraw_like_training(mask[top:bottom, left:right], height)
        new_w = arr.shape[1]

    tensor = torch.from_numpy(arr.copy()).unsqueeze(0)  # [1, H, w]
    return PreprocessResult(tensor, new_w, cropped)


def collate(images: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """List of ``[1, H, w]`` -> (``[B, 1, H, W]`` right-padded with 1.0, ``[B]`` widths)."""
    widths = torch.tensor([im.shape[-1] for im in images], dtype=torch.long)
    batch = torch.ones(len(images), 1, images[0].shape[-2], int(widths.max()))
    for i, im in enumerate(images):
        batch[i, :, :, : im.shape[-1]] = im
    return batch, widths


def save_preprocessed(result: PreprocessResult, path: Union[str, Path]) -> None:
    """Write the preprocessed image as PNG (what Qwen and the report figures see)."""
    arr = (result.image[0].numpy() * 255).round().astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def preprocess_many(paths: Sequence[Union[str, Path]], height: int = DEFAULT_HEIGHT) -> List[PreprocessResult]:
    return [preprocess_photo(p, height=height) for p in paths]
