"""MathWriting dataset: renders selected InkML expressions once, caches them as PNG.

Item contract (docs/interfaces.md): ``dataset[i] -> (image [1, H, w] float32, token_ids list[int])``
with 1.0 = white paper, 0.0 = ink, token ids including ``<sos>`` / ``<eos>``.
Batching is done by ``src.data.batch.collate_fn``.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .index import load_index
from .inkml import parse_inkml, render_ink
from .tokenizer import LatexTokenizer


def _render_job(args) -> tuple:
    """Worker: render one InkML file to a PNG. Returns (sample_id, error or None)."""
    sample_id, src, dst, height, max_width = args
    try:
        if Path(dst).exists():
            return sample_id, None
        img = render_ink(parse_inkml(src), height=height, max_width=max_width)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(dst) + ".tmp")
        Image.fromarray(np.round(img * 255).astype(np.uint8), "L").save(tmp, format="PNG")
        os.replace(tmp, dst)  # atomic: an interrupted run never leaves a half-written PNG
        return sample_id, None
    except Exception as e:  # malformed InkML etc.: report, don't crash the whole run
        return sample_id, f"{type(e).__name__}: {e}"


class MathWritingDataset(Dataset):
    """Selected MathWriting expressions as (image, token ids) pairs.

    Args:
        records: index records (``id``, ``label``) for the chosen samples (see ``src.data.index``).
        split_dir: folder with the ``<id>.inkml`` files for that split (e.g. ``.../train``).
        tokenizer: a fitted ``LatexTokenizer``.
        cache_dir: where PNGs are stored; one sub-folder per split and render settings.
        transform: optional callable ``float32 ndarray [H, w] -> ndarray [H, w]`` (augmentation hook).
        max_tokens: drop expressions whose token count (without specials) exceeds this.
    """

    def __init__(self, records: Sequence[dict], split_dir, tokenizer: LatexTokenizer, cache_dir,
                 height: int = 128, max_width: int = 1024,
                 transform: Optional[Callable] = None, max_tokens: Optional[int] = None):
        self.split_dir = Path(split_dir)
        self.tokenizer = tokenizer
        self.height, self.max_width = height, max_width
        self.transform = transform
        self.records = [r for r in records if max_tokens is None or r["n_tokens"] <= max_tokens]
        self.cache_dir = Path(cache_dir) / self.split_dir.name / f"h{height}_w{max_width}"
        self._ids_cache: dict = {}
        self.failed: dict = {}

    def __len__(self) -> int:
        return len(self.records)

    def _png(self, sample_id: str) -> Path:
        return self.cache_dir / f"{sample_id}.png"

    def prepare(self, workers: Optional[int] = None) -> dict:
        """Render every missing image in parallel. Samples that fail are dropped and returned
        as ``{id: error}``; already-cached images are skipped, so re-running is cheap."""
        jobs = [(r["id"], str(self.split_dir / f"{r['id']}.inkml"), str(self._png(r["id"])),
                 self.height, self.max_width) for r in self.records if not self._png(r["id"]).exists()]
        workers = workers or max((os.cpu_count() or 2) - 1, 1)
        if not jobs:                      # everything cached: no worker processes needed
            results = []
        elif workers == 1 or len(jobs) < 32:   # tiny jobs are not worth a process pool
            results = [_render_job(j) for j in jobs]
        else:
            with ProcessPoolExecutor(workers) as ex:
                results = list(ex.map(_render_job, jobs, chunksize=64))
        self.failed = {i: e for i, e in results if e}
        if self.failed:
            self.records = [r for r in self.records if r["id"] not in self.failed]
        return self.failed

    def token_ids(self, i: int) -> list:
        r = self.records[i]
        if r["id"] not in self._ids_cache:
            self._ids_cache[r["id"]] = self.tokenizer.encode(r["label"])
        return self._ids_cache[r["id"]]

    def image(self, i: int) -> np.ndarray:
        """float32 [H, w] in [0, 1]; renders and caches on first access if missing."""
        r = self.records[i]
        path = self._png(r["id"])
        if not path.exists():
            _, err = _render_job((r["id"], str(self.split_dir / f"{r['id']}.inkml"), str(path),
                                  self.height, self.max_width))
            if err:
                raise RuntimeError(f"could not render {r['id']}: {err}")
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        return self.transform(arr) if self.transform else arr

    def __getitem__(self, i: int):
        return torch.from_numpy(np.ascontiguousarray(self.image(i)))[None], self.token_ids(i)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def build_dataset(split: str, n: int, seed: int = 0, augment: Optional[Callable] = None,
                  tokenizer: Optional[LatexTokenizer] = None, max_tokens: Optional[int] = None,
                  mathwriting_root=None, processed_dir=None, vocab_path=None,
                  height: int = 128, max_width: int = 1024, prepare: bool = True) -> MathWritingDataset:
    """One-call dataset for training scripts.

    Args:
        split: ``"train"`` (human), ``"synthetic"`` or ``"valid"`` (validation).
        n: size of the saved subset (the number in ``subset_<split>_<n>_seed<seed>.json``).
        augment: transform callable, or None for no augmentation. Use None for validation.
        mathwriting_root: folder holding ``train/``, ``synthetic/``, ``valid/``
            (default ``<repo>/data/raw/mathwriting/mathwriting-2024``).
        processed_dir: folder with the index, subset files and ``rendered/`` cache
            (default ``<repo>/data/processed``). On Colab point both at the Drive copies.
        prepare: render any images missing from the cache before returning.

    Build the subset files first with ``scripts/build_subsets.py``.
    """
    if split not in ("train", "synthetic", "valid"):
        raise ValueError(f"split must be 'train', 'synthetic' or 'valid', got {split!r}")
    processed = Path(processed_dir) if processed_dir else REPO_ROOT / "data" / "processed"
    mw = Path(mathwriting_root) if mathwriting_root else REPO_ROOT / "data" / "raw" / "mathwriting" / "mathwriting-2024"
    ids_path = processed / f"subset_{split}_{n}_seed{seed}.json"
    if not ids_path.exists():
        raise FileNotFoundError(f"{ids_path} not found; build it with "
                                f"`python scripts/build_subsets.py` (needs --valid/--human/--synthetic {n})")
    ids = set(json.loads(ids_path.read_text()))
    records = [r for r in load_index(processed / f"index_{split}.jsonl") if r["id"] in ids]
    tokenizer = tokenizer or LatexTokenizer.load(vocab_path or REPO_ROOT / "configs" / "vocab.json")
    ds = MathWritingDataset(records, mw / split, tokenizer, processed / "rendered", height=height,
                            max_width=max_width, transform=augment, max_tokens=max_tokens)
    if prepare:
        ds.prepare()
    return ds
