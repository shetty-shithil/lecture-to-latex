"""Small CNN that names one handwritten symbol from a [1, 32, 32] crop.

Device-agnostic (CPU, MPS, CUDA). The checkpoint is a plain dict that loads with
``torch.load(..., weights_only=True)``: ``{"model_state_dict", "classes", "config", "metrics"}``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.baseline.symbols import CROP, SymbolInk, render_symbol


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SymbolCNN(nn.Module):
    """[B, 1, 32, 32] (1.0 = paper) -> logits [B, n_classes]."""

    def __init__(self, n_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(_block(1, width), _block(width, 2 * width), _block(2 * width, 4 * width))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(4 * width * (CROP // 8) ** 2, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(1.0 - x))  # ink = 1 inside the network


class SymbolDataset(Dataset):
    """Renders each symbol on the fly. ``augment=True`` gives a new random version every epoch."""

    def __init__(self, symbols: Sequence[SymbolInk], classes: Sequence[str], ref_height: float,
                 augment: bool = False, seed: int = 0):
        self.symbols = list(symbols)
        self.index = {c: i for i, c in enumerate(classes)}
        self.ref_height = ref_height
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.symbols)

    def __getitem__(self, i: int):
        s = self.symbols[i]
        rng = np.random.default_rng((self.seed, self.epoch, i)) if self.augment else None
        img = render_symbol(s, self.ref_height, rng)
        return torch.from_numpy(img).unsqueeze(0), self.index[s.label]


def save_classifier(path: Union[str, Path], model: SymbolCNN, classes: Sequence[str],
                    config: dict, metrics: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "classes": list(classes),
                "config": dict(config), "metrics": dict(metrics)}, path)


def load_classifier(path: Union[str, Path], device: Union[str, torch.device] = "cpu"):
    """-> (model in eval mode, classes, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = SymbolCNN(len(ckpt["classes"]), width=ckpt["config"].get("width", 32))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), list(ckpt["classes"]), ckpt


def class_log_prior(classes: Sequence[str], vocab_path: Union[str, Path], smoothing: float = 100.0) -> torch.Tensor:
    """log P(label) from how often each symbol occurs in the TRAINING labels (``vocab.json`` counts).

    The symbols split has about 20-30 samples of every label, so on its own the classifier
    thinks a rare "\\angle" is as likely as a "1". Adding ``weight * log prior`` to the
    logits corrects for that. Merged labels add up their sources ("-" also counts \\frac)."""
    import json

    from src.baseline.symbols import COLLAPSE
    from src.data.tokenizer import LatexTokenizer

    counts = json.loads(Path(vocab_path).read_text(encoding="utf-8")).get("counts", {})
    sources = {c: [c] for c in classes}
    for raw, target in COLLAPSE.items():
        if target in sources:
            sources[target].append(raw)
    n_same_first: dict = {}
    for c in classes:
        first = (LatexTokenizer.tokenize(c) or [c])[0]
        n_same_first[first] = n_same_first.get(first, 0) + 1
    vals = []
    for c in classes:
        total = 0.0
        for src in sources[c]:
            first = (LatexTokenizer.tokenize(src) or [src])[0]
            total += counts.get(first, 0) / (n_same_first.get(first, 1) if src == c else 1)
        vals.append(total + smoothing)
    p = torch.tensor(vals, dtype=torch.float32)
    return torch.log(p / p.sum())


@torch.no_grad()
def classify_crops(model: SymbolCNN, crops: Sequence[np.ndarray], classes: List[str],
                   top_k: int = 3, device: Union[str, torch.device] = "cpu",
                   log_prior: Optional[torch.Tensor] = None, prior_weight: float = 0.0) -> List[List[tuple]]:
    """Each [32, 32] crop -> its top-k ``(label, probability)`` pairs, best first."""
    if not crops:
        return []
    x = torch.from_numpy(np.stack(crops)).unsqueeze(1).float().to(device)
    logits = model(x).cpu()
    if log_prior is not None and prior_weight:
        logits = logits + prior_weight * log_prior
    probs = torch.softmax(logits, dim=-1)
    p, idx = probs.topk(min(top_k, probs.shape[1]), dim=-1)
    return [[(classes[j], float(q)) for q, j in zip(pr.tolist(), ix.tolist())] for pr, ix in zip(p, idx)]
