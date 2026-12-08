"""Compact DenseNet encoder (see docs/interfaces.md).

images [B, 1, H, W] (1.0 = white paper, 0.0 = ink), image_widths [B]
  -> memory [B, S, d_model], memory_pad_mask [B, S] bool (True = padding)

Shapes for the default H = 128 (W is the padded batch width):

    input (inverted: ink = 1, paper = 0)   [B,   1, H,     W    ]
    stem: conv 7x7 stride 2 + BN + ReLU    [B,  2k, H/2,   W/2  ]
          max-pool 2x2                     [B,  2k, H/4,   W/4  ]
    dense block 1 (n1 layers)              [B,  c1, H/4,   W/4  ]
    transition 1 (1x1 conv, avg-pool 2x2)  [B, c1', H/8,   W/8  ]
    dense block 2 (n2 layers)              [B,  c2, H/8,   W/8  ]
    transition 2 (1x1 conv, avg-pool 2x2)  [B, c2', H/16,  W/16 ]
    dense block 3 (n3 layers) + BN + ReLU  [B,  c3, H/16,  W/16 ]
    1x1 projection                         [B,   d, Hf,    Wf   ]
    + 2D positional encoding, flatten      [B, Hf*Wf, d]          (row-major)

The 2D positional encoding can be switched off with ``use_2d_pos_enc=False``
(an ablation: the memory then carries no explicit row/column information).

k = growth rate. All pools use ``ceil_mode=True`` and the stem conv uses padding 3,
so every stride-2 step maps a size n to ceil(n/2) and the total stride is exactly 16:
``Hf = ceil(H/16)``, ``Wf = ceil(W/16)``.

The input is inverted (``1 - images``) so the padded area and the paper are 0,
which matches the zero padding the convolutions use at the image border.
"""
import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .positional_encoding import PositionalEncoding2D

STRIDE = 16


class _DenseLayer(nn.Module):
    """Bottleneck layer: BN-ReLU-1x1 conv (4k) -> BN-ReLU-3x3 conv (k). Output is concatenated."""

    def __init__(self, in_ch: int, growth_rate: int, dropout: float):
        super().__init__()
        inter = 4 * growth_rate
        self.norm1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, inter, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, growth_rate, 3, padding=1, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.norm1(x)))
        out = self.conv2(F.relu(self.norm2(out)))
        if self.dropout > 0:
            out = F.dropout(out, p=self.dropout, training=self.training)
        return torch.cat([x, out], dim=1)


class _DenseBlock(nn.Sequential):
    def __init__(self, n_layers: int, in_ch: int, growth_rate: int, dropout: float):
        super().__init__(*[
            _DenseLayer(in_ch + i * growth_rate, growth_rate, dropout) for i in range(n_layers)
        ])
        self.out_channels = in_ch + n_layers * growth_rate


class _Transition(nn.Sequential):
    """BN-ReLU-1x1 conv (compress channels) then 2x2 average pool (halves H and W)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.AvgPool2d(2, stride=2, ceil_mode=True),
        )


class DenseNetEncoder(nn.Module):
    """images [B,1,H,W], image_widths [B] -> (memory [B,S,d_model], memory_pad_mask [B,S] bool)."""

    def __init__(self, d_model: int = 256, growth_rate: int = 24,
                 block_layers: Sequence[int] = (16, 16, 16),
                 compression: float = 0.5, dropout: float = 0.2,
                 use_2d_pos_enc: bool = True):
        super().__init__()
        if len(block_layers) != 3:
            raise ValueError("block_layers must have 3 entries (total stride 16 assumes 3 blocks)")
        self.d_model, self.growth_rate = d_model, growth_rate
        self.use_2d_pos_enc = use_2d_pos_enc

        ch = 2 * growth_rate
        self.stem = nn.Sequential(
            nn.Conv2d(1, ch, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True),
        )
        blocks = []
        for i, n in enumerate(block_layers):
            block = _DenseBlock(n, ch, growth_rate, dropout)
            blocks.append(block)
            ch = block.out_channels
            if i < len(block_layers) - 1:
                out_ch = int(ch * compression)
                blocks.append(_Transition(ch, out_ch))
                ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.final_norm = nn.BatchNorm2d(ch)
        self.proj = nn.Conv2d(ch, d_model, 1)
        # Identity when disabled, so forward() and state_dict keys stay the same
        # (the 2D encoding has no parameters either way).
        self.pos_enc = PositionalEncoding2D(d_model) if use_2d_pos_enc else nn.Identity()
        self.out_channels = ch  # channels before projection, for reference

    @staticmethod
    def feature_size(n: int) -> int:
        """Spatial size after the encoder for an input size n (height or width)."""
        return math.ceil(n / STRIDE)

    def forward(self, images: torch.Tensor,
                image_widths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if images.dim() != 4 or images.shape[1] != 1:
            raise ValueError(f"images must be [B, 1, H, W], got {tuple(images.shape)}")
        if image_widths.shape != (images.shape[0],):
            raise ValueError(f"image_widths must be [B]={images.shape[0]}, got {tuple(image_widths.shape)}")
        if (image_widths <= 0).any() or (image_widths > images.shape[-1]).any():
            raise ValueError("image_widths must be in [1, W]")

        x = 1.0 - images                                  # ink = 1, paper/padding = 0
        x = self.features(self.stem(x))                   # [B, C, Hf, Wf]
        x = self.proj(F.relu(self.final_norm(x)))         # [B, d, Hf, Wf]
        x = self.pos_enc(x)                               # no-op if use_2d_pos_enc=False
        b, d, hf, wf = x.shape
        memory = x.flatten(2).transpose(1, 2)             # [B, Hf*Wf, d], index = i*Wf + j

        valid_cols = torch.div(image_widths.to(x.device) + STRIDE - 1, STRIDE,
                               rounding_mode="floor")     # ceil(w / 16), [B]
        cols = torch.arange(wf, device=x.device)          # [Wf]
        col_pad = cols[None, :] >= valid_cols[:, None]    # [B, Wf]
        memory_pad_mask = col_pad[:, None, :].expand(b, hf, wf).reshape(b, hf * wf)
        return memory, memory_pad_mask
