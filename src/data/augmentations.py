"""Photo-like augmentation for rendered MathWriting images.

Training images are clean renders of pen strokes (white paper, black ink). Phone photos have
uneven light, shadows, a slightly tilted camera, defocus, sensor noise and JPEG artifacts.
``PhotoAugment`` applies a randomized mix of these to one image:

    augment = build_augmentation(strength=1.0)
    train_ds = build_dataset("train", 10000, augment=augment)    # training set only; never validation/test

Contract (same as ``MathWritingDataset(transform=...)``): float32 array ``[H, w]`` in [0, 1]
(1.0 = paper) in, float32 array of the SAME shape and range out. Strokes are kept readable on
purpose: lighting never darkens the paper below ``min_paper`` and ink contrast stays above
``min_contrast``, so thin strokes do not vanish.

Only numpy and Pillow are used (no extra dependency).
"""
import io
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFilter


@dataclass
class AugmentConfig:
    """Magnitudes at ``strength=1``; each effect fires independently with its own probability."""
    p_geometry: float = 0.8
    max_rotation_deg: float = 3.0
    max_perspective: float = 0.04       # corner shift as a fraction of width/height
    p_lighting: float = 0.9
    min_paper: float = 0.55             # darkest paper level lighting may produce
    p_shadow: float = 0.4
    max_shadow_depth: float = 0.35
    p_texture: float = 0.6
    texture_amplitude: float = 0.04
    p_contrast: float = 0.8
    min_contrast: float = 0.6           # contrast factor lower bound (1.0 = unchanged)
    p_blur: float = 0.6
    max_blur_sigma: float = 1.0
    p_noise: float = 0.7
    max_noise_sigma: float = 0.03
    p_jpeg: float = 0.5
    jpeg_quality: tuple = (40, 90)


def _perspective_coeffs(dst_quad: np.ndarray, src_quad: np.ndarray) -> list:
    """Coefficients for ``Image.transform(..., PERSPECTIVE)``: maps output (dst) points to input (src)."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst_quad, src_quad):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64)).tolist()


def _project(coeffs: list, pts: np.ndarray) -> np.ndarray:
    """Apply perspective coefficients (as returned by ``_perspective_coeffs``) to points ``[N, 2]``."""
    a, b, c, d, e, f, g, h = coeffs
    x, y = pts[:, 0], pts[:, 1]
    den = g * x + h * y + 1.0
    return np.stack([(a * x + b * y + c) / den, (d * x + e * y + f) / den], axis=1)


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur for float arrays (Pillow's filters need 8-bit images)."""
    radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2)); k /= k.sum()
    padded = np.pad(arr, radius, mode="reflect")
    tmp = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, padded)
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, tmp).astype(np.float32)


def _smooth_field(rng: np.random.Generator, h: int, w: int, cells: int = 4) -> np.ndarray:
    """Low-frequency random field in [0, 1], same size as the image (bilinearly upsampled)."""
    small = rng.random((cells, max(2, int(round(cells * w / h))))).astype(np.float32)
    big = Image.fromarray(small).resize((w, h), Image.BICUBIC)
    f = np.asarray(big, dtype=np.float32)
    return np.clip((f - f.min()) / max(float(f.max() - f.min()), 1e-6), 0.0, 1.0)


class PhotoAugment:
    """Callable augmentation; safe with DataLoader workers (each process draws its own random numbers)."""

    def __init__(self, strength: float = 1.0, seed: Optional[int] = None, config: Optional[AugmentConfig] = None):
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength must be in [0, 1]: above 1 the combined effects can erase thin strokes")
        self.strength, self.seed, self.cfg = strength, seed, config or AugmentConfig()
        self._rng, self._rng_key = None, None

    # RNG is created lazily per process so forked/spawned workers do not share one stream.
    def _get_rng(self) -> np.random.Generator:
        info = torch.utils.data.get_worker_info()
        worker = 0 if info is None else info.id
        # seed=None: follow torch's per-worker, per-epoch seed. Fixed seed: deterministic per worker id.
        key = (os.getpid(), torch.initial_seed() if self.seed is None else (self.seed, worker))
        if self._rng is None or self._rng_key != key:
            entropy = key[1] if self.seed is None else list(key[1])
            self._rng, self._rng_key = np.random.default_rng(entropy), key
        return self._rng

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_rng"], state["_rng_key"] = None, None
        return state

    # ------------------------------------------------------------------- effects
    def _geometry(self, img: np.ndarray, rng) -> np.ndarray:
        """Small rotation + perspective that never pushes ink off the canvas.

        The magnitudes are drawn first, then halved (up to 5 times) until the four corners of the
        ink bounding box land inside the image; if even that fails the image is returned unchanged.
        Wide or full-height expressions therefore get little or no tilt, which is intended.
        """
        h, w = img.shape
        s, c = self.strength, self.cfg
        ys, xs = np.nonzero(img < 0.9)
        if xs.size == 0:
            return img
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        lo = np.array([min(x0, 1), min(y0, 1)], dtype=np.float64)           # 1 px slack (resampling)
        hi = np.array([max(x1, w - 1), max(y1, h - 1)], dtype=np.float64)

        theta0 = rng.uniform(-1, 1) * np.deg2rad(c.max_rotation_deg) * s
        jitter0 = rng.uniform(-1, 1, (4, 2)) * [w, h] * c.max_perspective * s
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        centre = np.array([w / 2, h / 2])
        for k in range(6):
            f = 0.5 ** k if k < 5 else 0.0                                    # last try: no warp at all
            if f == 0.0:
                return img
            theta = theta0 * f
            rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            dst = (src - centre) @ rot.T + centre + jitter0 * f
            moved = _project(_perspective_coeffs(src, dst), box)             # where the ink corners end up
            if np.all(moved >= lo) and np.all(moved <= hi):
                out = Image.fromarray((img * 255).astype(np.uint8)).transform(
                    (w, h), Image.PERSPECTIVE, _perspective_coeffs(dst, src), resample=Image.BICUBIC, fillcolor=255)
                return np.asarray(out, dtype=np.float32) / 255.0
        return img

    def _lighting(self, img: np.ndarray, rng) -> np.ndarray:
        h, w = img.shape
        c, s = self.cfg, self.strength
        level = 1.0 - rng.uniform(0, 1 - c.min_paper) * s           # overall exposure
        gradient = _smooth_field(rng, h, w, cells=3)                 # uneven illumination
        field_ = level + (gradient - 0.5) * 0.5 * (1 - c.min_paper) * s
        return img * np.clip(field_, c.min_paper, 1.0)

    def _shadow(self, img: np.ndarray, rng) -> np.ndarray:
        h, w = img.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, np.pi)                                    # soft edge across the image
        proj = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)
        edge, soft = rng.uniform(-0.3, 0.3) * max(w, h), rng.uniform(0.05, 0.3) * max(w, h)
        mask = 1.0 / (1.0 + np.exp(-(proj - edge) / max(soft, 1.0)))
        depth = rng.uniform(0.1, self.cfg.max_shadow_depth) * self.strength
        return img * (1.0 - depth * mask)

    def _texture(self, img: np.ndarray, rng) -> np.ndarray:
        h, w = img.shape
        grain = rng.normal(0, 1, (h, w)).astype(np.float32)
        grain = _gaussian_blur(grain, 0.8)
        fibers = _smooth_field(rng, h, w, cells=10) - 0.5
        amp = self.cfg.texture_amplitude * self.strength
        return img * (1.0 + amp * (grain * 2.0 + fibers))

    def _contrast(self, img: np.ndarray, rng) -> np.ndarray:
        factor = 1.0 - rng.uniform(0, 1 - self.cfg.min_contrast) * self.strength
        mean = float(img.mean())
        return (img - mean) * factor + mean + rng.uniform(-0.05, 0.05) * self.strength

    def _blur(self, img: np.ndarray, rng) -> np.ndarray:
        sigma = rng.uniform(0.3, self.cfg.max_blur_sigma) * self.strength
        if sigma < 0.1:
            return img
        out = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
        return np.asarray(out, dtype=np.float32) / 255.0

    def _noise(self, img: np.ndarray, rng) -> np.ndarray:
        sigma = rng.uniform(0.005, self.cfg.max_noise_sigma) * self.strength
        return img + rng.normal(0, sigma, img.shape).astype(np.float32)

    def _jpeg(self, img: np.ndarray, rng) -> np.ndarray:
        lo, hi = self.cfg.jpeg_quality
        q = int(round(hi - (hi - lo) * rng.random() * self.strength))
        buf = io.BytesIO()
        Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=q)
        return np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0

    # --------------------------------------------------------------------- call
    def __call__(self, img: np.ndarray) -> np.ndarray:
        if img.ndim != 2:
            raise ValueError(f"expected [H, w] array, got shape {img.shape}")
        if self.strength == 0:
            return img
        rng, c = self._get_rng(), self.cfg
        out = img.astype(np.float32, copy=True)
        steps = [(c.p_geometry, self._geometry), (c.p_lighting, self._lighting), (c.p_shadow, self._shadow),
                 (c.p_texture, self._texture), (c.p_contrast, self._contrast), (c.p_blur, self._blur),
                 (c.p_noise, self._noise), (c.p_jpeg, self._jpeg)]
        for p, fn in steps:
            if rng.random() < p:
                out = fn(out, rng)
        return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_augmentation(strength: float = 1.0, seed: Optional[int] = None, **overrides) -> PhotoAugment:
    """``build_augmentation(strength=1.0, seed=None, p_blur=0.3, max_rotation_deg=2, ...)``.

    ``strength`` scales every magnitude (0 = off, 1 = full default). Keyword overrides must be
    fields of ``AugmentConfig``. ``seed=None`` follows torch's seed (``torch.manual_seed``) and varies
    per DataLoader worker and per epoch; a fixed ``seed`` makes each process reproducible.
    """
    cfg = AugmentConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"unknown augmentation option {k!r}")
        setattr(cfg, k, v)
    return PhotoAugment(strength=strength, seed=seed, config=cfg)
