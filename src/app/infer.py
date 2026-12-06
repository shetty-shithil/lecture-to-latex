"""Run a trained model on photos.

Written against ``docs/interfaces.md`` only: ``model.predict(images, image_widths,
max_len)`` returns ``Prediction(tokens [B,T], probs [B,T])``. It does not depend on
how Person 3 stores checkpoints beyond a ``model_state_dict`` key (or a bare state dict).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch

from src.app.preprocess import DEFAULT_HEIGHT, collate, preprocess_photo
from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID, LatexTokenizer


def pick_device(preferred: Optional[str] = None) -> torch.device:
    """CUDA, then Apple MPS, then CPU (models are device-agnostic)."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_weights(model: torch.nn.Module, checkpoint_path: Union[str, Path],
                 device: Optional[torch.device] = None) -> dict:
    """Load weights from a checkpoint file; returns the whole checkpoint dict.
    Accepts ``{"model_state_dict": ...}`` or a bare state dict."""
    ckpt = torch.load(checkpoint_path, map_location=device or "cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    return ckpt if isinstance(ckpt, dict) else {"model_state_dict": ckpt}


@torch.no_grad()
def predict_photos(model: torch.nn.Module, tokenizer: LatexTokenizer,
                   paths: Sequence[Union[str, Path]], device: Optional[torch.device] = None,
                   batch_size: int = 8, height: int = DEFAULT_HEIGHT,
                   max_len: int = 200) -> List[Dict]:
    """Recognize photos. Returns one dict per photo with ``path``, ``latex``, ``tokens``
    (strings, no specials) and ``probs`` (probability of each emitted token, same length)."""
    device = device or pick_device()
    model = model.to(device).eval()
    out: List[Dict] = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        images, widths = collate([preprocess_photo(p, height=height).image for p in chunk])
        pred = model.predict(images.to(device), widths.to(device), max_len=max_len)
        for path, ids, probs in zip(chunk, pred.tokens.cpu(), pred.probs.cpu()):
            ids = [int(i) for i in ids]
            tokens = tokenizer.decode_tokens(ids)
            n = len(tokens)  # decode drops <pad>/<sos> and stops at <eos>; probs align to what is kept
            kept_probs = _align_probs(ids, probs.tolist(), n)
            out.append({"path": str(path), "latex": tokenizer.detokenize(tokens),
                        "tokens": tokens, "probs": kept_probs})
    return out


def _align_probs(ids: Sequence[int], probs: Sequence[float], n_tokens: int) -> List[float]:
    """Probabilities for the real tokens only (skip ``<pad>``/``<sos>``, stop at ``<eos>``)."""
    kept: List[float] = []
    for i, p in zip(ids, probs):
        if i == EOS_ID:
            break
        if i in (PAD_ID, SOS_ID):
            continue
        kept.append(float(p))
    assert len(kept) == n_tokens
    return kept
