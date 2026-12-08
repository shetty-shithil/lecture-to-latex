"""Run a trained model on photos.

Prediction is written against ``docs/interfaces.md``: ``model.predict(images,
image_widths, max_len)`` returns ``Prediction(tokens [B,T], probs [B,T])``.
``load_model`` reads a ``best_model.pth`` written by ``src.training.checkpoint.save_weights``,
which carries its own config and vocabulary.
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


def load_model(checkpoint_path: Union[str, Path], device: Optional[torch.device] = None):
    """Rebuild a trained model from a ``best_model.pth`` -> ``(model, tokenizer, checkpoint)``.

    ``weights_only=True`` because these files are passed around by hand: it refuses to run
    any code hidden in the file."""
    from src.training.train import build_model

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    tokenizer = LatexTokenizer(ckpt["vocab"]["tokens"])
    model = build_model(ckpt["config"], tokenizer.vocab_size)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device or pick_device()).eval(), tokenizer, ckpt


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
