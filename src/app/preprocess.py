"""Phone-photo preprocessing for inference (the same for every model we compare).

Pipeline: open -> fix EXIF rotation -> grayscale -> flatten uneven lighting ->
crop to the ink -> resize to height ``H`` keeping the aspect ratio.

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
from PIL import Image, ImageFilter, ImageOps

DEFAULT_HEIGHT = 128
MIN_WIDTH = 16  # stride-16 encoder needs at least one feature column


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


def _ink_box(flat: np.ndarray, margin_frac: float) -> Union[Tuple[int, int, int, int], None]:
    """Bounding box (left, top, right, bottom) of the ink, or None if there is none."""
    thr = min(_otsu_threshold(flat), 0.85)
    mask = flat < thr
    # Ignore specks: keep only rows/columns with a few ink pixels.
    cols = np.where(mask.sum(axis=0) >= 2)[0]
    rows = np.where(mask.sum(axis=1) >= 2)[0]
    if cols.size == 0 or rows.size == 0 or mask.mean() > 0.5:
        return None
    h, w = flat.shape
    pad = int(round(margin_frac * max(rows[-1] - rows[0] + 1, 1)))
    pad = max(pad, 4)
    return (max(cols[0] - pad, 0), max(rows[0] - pad, 0),
            min(cols[-1] + pad + 1, w), min(rows[-1] + pad + 1, h))


def preprocess_photo(source: Union[str, Path, Image.Image, np.ndarray],
                     height: int = DEFAULT_HEIGHT,
                     margin_frac: float = 0.15,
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
    flat = _flatten_illumination(gray, radius)

    box = _ink_box(flat, margin_frac)
    cropped = box is not None
    if box is not None:
        left, top, right, bottom = box
        flat = flat[top:bottom, left:right]

    h, w = flat.shape
    new_w = max(int(round(w * height / h)), MIN_WIDTH)
    resized = Image.fromarray((flat * 255).astype(np.uint8)).resize((new_w, height), Image.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).contiguous()  # [1, H, w]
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
