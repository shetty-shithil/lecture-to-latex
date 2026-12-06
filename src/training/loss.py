"""Teacher-forced sequence loss (see docs/interfaces.md).

``model(images, widths, tokens)`` shifts internally and returns ``logits [B, L-1, V]``
for ``tgt_in = tokens[:, :-1]``. The matching targets are ``tokens[:, 1:]``.
"""
from typing import Tuple

import torch
import torch.nn.functional as F

from src.data.tokenizer import PAD_ID


def shift_targets(tokens: torch.Tensor) -> torch.Tensor:
    """tokens [B, L] -> target [B, L-1] (the next token at every position)."""
    return tokens[:, 1:]


def sequence_loss(logits: torch.Tensor, tokens: torch.Tensor,
                  reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy over non-pad targets.

    logits: [B, L-1, V]; tokens: [B, L] (full ``<sos> ... <eos> <pad>`` rows).
    ``reduction='mean'`` averages over real (non-pad) target tokens;
    ``'sum'`` returns the total so callers can pool across batches exactly.
    """
    target = shift_targets(tokens)
    if logits.shape[:2] != target.shape:
        raise ValueError(
            f"logits {tuple(logits.shape)} do not match shifted targets {tuple(target.shape)}; "
            "expected logits [B, L-1, V] for tokens [B, L]")
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target.reshape(-1),
                           ignore_index=PAD_ID, reduction=reduction)


@torch.no_grad()
def token_accuracy_counts(logits: torch.Tensor, tokens: torch.Tensor) -> Tuple[int, int]:
    """(correct, total) over non-pad target positions (teacher-forced next-token accuracy)."""
    target = shift_targets(tokens)
    valid = target != PAD_ID
    correct = ((logits.argmax(-1) == target) & valid).sum().item()
    return int(correct), int(valid.sum().item())
