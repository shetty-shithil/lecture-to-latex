"""Batch container and collate function (see docs/interfaces.md)."""
from dataclasses import dataclass

import torch

from .tokenizer import PAD_ID


@dataclass
class Batch:
    images: torch.Tensor        # [B, 1, H, W] float, 1.0 = white
    image_widths: torch.Tensor  # [B] long, unpadded widths
    tokens: torch.Tensor        # [B, L] long, <sos> ... <eos> <pad>...


def collate_fn(items) -> Batch:
    """items: list of (image [1,H,w] float, token_ids list[int])."""
    widths = torch.tensor([img.shape[-1] for img, _ in items])
    H = items[0][0].shape[-2]
    images = torch.ones(len(items), 1, H, int(widths.max()))
    for i, (img, _) in enumerate(items):
        images[i, :, :, : img.shape[-1]] = img
    L = max(len(t) for _, t in items)
    tokens = torch.full((len(items), L), PAD_ID, dtype=torch.long)
    for i, (_, t) in enumerate(items):
        tokens[i, : len(t)] = torch.tensor(t)
    return Batch(images, widths, tokens)
