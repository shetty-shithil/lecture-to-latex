"""Transformer decoder (see docs/interfaces.md).

memory [B, S, d], memory_pad_mask [B, S] bool, tgt_in [B, L-1] long, tgt_pad_mask [B, L-1] bool
  -> logits [B, L-1, V]

    tgt_in -> embedding * sqrt(d) + 1D sinusoidal position   [B, L-1, d]
    N x (pre-norm) decoder layer:
        causal self-attention (masked by tgt_pad_mask)
        cross-attention to memory (masked by memory_pad_mask)
        feed-forward
    LayerNorm -> Linear                                       [B, L-1, V]

All masks use True = padding / not allowed (PyTorch convention).
"""
import math

import torch
import torch.nn as nn

from .positional_encoding import PositionalEncoding1D


def causal_mask(length: int, device=None) -> torch.Tensor:
    """[L, L] bool, True above the diagonal: position i may not attend to j > i."""
    return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)


class TransformerDecoder(nn.Module):
    """(memory, memory_pad_mask, tgt_in [B,L-1], tgt_pad_mask [B,L-1]) -> logits [B,L-1,V]."""

    def __init__(self, vocab_size: int, d_model: int = 256, layers: int = 3, heads: int = 8,
                 dim_feedforward: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.vocab_size, self.d_model = vocab_size, d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding1D(d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(
            d_model, heads, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, memory: torch.Tensor, memory_pad_mask: torch.Tensor,
                tgt_in: torch.Tensor, tgt_pad_mask: torch.Tensor) -> torch.Tensor:
        if memory.dim() != 3 or memory.shape[-1] != self.d_model:
            raise ValueError(f"memory must be [B, S, {self.d_model}], got {tuple(memory.shape)}")
        if memory_pad_mask.shape != memory.shape[:2]:
            raise ValueError("memory_pad_mask must be [B, S]")
        if tgt_in.dim() != 2 or tgt_pad_mask.shape != tgt_in.shape:
            raise ValueError("tgt_in and tgt_pad_mask must both be [B, L-1]")
        if memory_pad_mask.all(dim=1).any():
            raise ValueError("every sample needs at least one unpadded memory position")

        x = self.embed(tgt_in) * math.sqrt(self.d_model)        # [B, L-1, d]
        x = self.dropout(self.pos_enc(x))
        x = self.layers(
            x, memory,
            tgt_mask=causal_mask(tgt_in.shape[1], tgt_in.device),
            tgt_key_padding_mask=tgt_pad_mask.bool(),
            memory_key_padding_mask=memory_pad_mask.bool(),
            tgt_is_causal=True,
        )                                                       # [B, L-1, d]
        return self.out(self.norm(x))                           # [B, L-1, V]
