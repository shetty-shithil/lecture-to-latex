from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class Prediction:
    tokens: torch.Tensor  # [B, T] long
    probs: torch.Tensor   # [B, T] float, softmax prob of each emitted token


class HMERModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, images, image_widths, tokens):
        """-> logits [B, L-1, V]; shifts tokens internally."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, images, image_widths, max_len: int = 200) -> Prediction:
        raise NotImplementedError
