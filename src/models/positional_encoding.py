"""Fixed sinusoidal positional encodings (no learned parameters).

* ``PositionalEncoding2D`` is added to the encoder feature map ``[B, d, Hf, Wf]``
  before it is flattened, so every memory vector knows its (row, column).
  The first half of the channels encodes the row index, the second half the
  column index.
* ``PositionalEncoding1D`` is added to the decoder token embeddings ``[B, L, d]``.

Both follow the sin/cos formula of "Attention Is All You Need":
``PE(p, 2i) = sin(p / 10000^(2i/n))``, ``PE(p, 2i+1) = cos(p / 10000^(2i/n))``.
"""
import math

import torch
import torch.nn as nn


def _sinusoid(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """positions [N] float -> [N, dim] sin/cos table. ``dim`` must be even."""
    inv_freq = torch.exp(
        torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
        * (-math.log(10000.0) / dim))
    angles = positions.float()[:, None] * inv_freq[None, :]  # [N, dim/2]
    pe = torch.zeros(positions.numel(), dim, device=positions.device)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe


class PositionalEncoding2D(nn.Module):
    """x [B, d, Hf, Wf] -> x + PE, same shape. ``d`` must be divisible by 4."""

    def __init__(self, d_model: int):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model must be divisible by 4 for 2D encoding, got {d_model}")
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.d_model:
            raise ValueError(f"expected [B, {self.d_model}, Hf, Wf], got {tuple(x.shape)}")
        _, d, hf, wf = x.shape
        half = d // 2
        pe_y = _sinusoid(torch.arange(hf, device=x.device), half)  # [Hf, d/2]
        pe_x = _sinusoid(torch.arange(wf, device=x.device), half)  # [Wf, d/2]
        pe = torch.cat([
            pe_y[:, None, :].expand(hf, wf, half),
            pe_x[None, :, :].expand(hf, wf, half),
        ], dim=-1)  # [Hf, Wf, d]
        return x + pe.permute(2, 0, 1).unsqueeze(0).to(x.dtype)


class PositionalEncoding1D(nn.Module):
    """x [B, L, d] -> x + PE, same shape. ``d`` must be even."""

    def __init__(self, d_model: int):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}")
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected [B, L, {self.d_model}], got {tuple(x.shape)}")
        pe = _sinusoid(torch.arange(x.shape[1], device=x.device), self.d_model)  # [L, d]
        return x + pe.unsqueeze(0).to(x.dtype)
