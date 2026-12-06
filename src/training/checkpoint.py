"""Checkpoint save / load / resume.

A checkpoint holds everything needed to continue a run after a Colab disconnect:
weights, optimizer, scheduler, grad scaler, epoch / step counters, config,
vocabulary, seeds and RNG state. Files are written atomically (temp file then
rename) so a disconnect mid-write never corrupts ``last_checkpoint.pth``.

Layout per run:  <out_dir>/last_checkpoint.pth, <out_dir>/best_model.pth
"""
import os
from pathlib import Path
from typing import Optional

import torch

from src.utils import get_rng_state, set_rng_state

LAST_NAME = "last_checkpoint.pth"
BEST_NAME = "best_model.pth"
FORMAT_VERSION = 1


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(path, *, model, optimizer=None, scheduler=None, scaler=None,
                    epoch: int, batches_done: int, global_step: int,
                    config: dict, vocab: Optional[dict] = None, seed: Optional[int] = None,
                    elapsed_seconds: float = 0.0, best_val_loss: float = float("inf"),
                    extra: Optional[dict] = None) -> Path:
    """Write a full training-state checkpoint.

    ``epoch`` is the epoch in progress (0-based) and ``batches_done`` the number of
    micro-batches of that epoch already consumed; a finished epoch is stored as
    ``epoch + 1, batches_done = 0`` so resume starts the next epoch cleanly.
    """
    path = Path(path)
    state = {
        "format_version": FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "epoch": epoch,
        "batches_done": batches_done,
        "global_step": global_step,
        "config": config,
        "vocab": vocab,
        "seed": seed,
        "rng_state": get_rng_state(),
        "elapsed_seconds": elapsed_seconds,
        "best_val_loss": best_val_loss,
        "extra": extra or {},
    }
    _atomic_save(state, path)
    return path


def save_weights(path, *, model, config: dict, vocab: Optional[dict] = None,
                 metrics: Optional[dict] = None) -> Path:
    """Lightweight weights-only file (best model, or the pretrain checkpoint used for fine-tuning)."""
    path = Path(path)
    _atomic_save({"format_version": FORMAT_VERSION, "model_state_dict": model.state_dict(),
                  "config": config, "vocab": vocab, "metrics": metrics or {}}, path)
    return path


def load_raw(path, map_location="cpu") -> dict:
    # weights_only=False: checkpoints contain RNG state and config dicts, and are produced by us.
    return torch.load(path, map_location=map_location, weights_only=False)


def load_checkpoint(path, *, model, optimizer=None, scheduler=None, scaler=None,
                    map_location="cpu", restore_rng: bool = True) -> dict:
    """Restore a run in place and return the checkpoint dict (counters, config, ...)."""
    ckpt = load_raw(path, map_location)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and scaler.is_enabled() and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if restore_rng and ckpt.get("rng_state") is not None:
        set_rng_state(ckpt["rng_state"])
    return ckpt


def load_weights_only(path, model, map_location="cpu", strict: bool = True) -> dict:
    """Load just the model weights (used to start fine-tuning from a pretrained run)."""
    ckpt = load_raw(path, map_location)
    model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    return ckpt


def check_vocab_compatible(ckpt: dict, vocab: Optional[dict]) -> None:
    """Refuse to mix checkpoints and vocabularies: ids must mean the same tokens."""
    saved = ckpt.get("vocab")
    if saved is None or vocab is None:
        return
    if saved.get("tokens") != vocab.get("tokens"):
        raise ValueError("Checkpoint vocabulary differs from the current vocabulary; "
                         "token ids would not mean the same thing.")


def last_checkpoint_path(out_dir) -> Path:
    return Path(out_dir) / LAST_NAME


def best_model_path(out_dir) -> Path:
    return Path(out_dir) / BEST_NAME
