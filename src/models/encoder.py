import torch.nn as nn


class DenseNetEncoder(nn.Module):
    """images [B,1,H,W], image_widths [B] -> (memory [B,S,d_model], memory_pad_mask [B,S] bool)."""

    def __init__(self, d_model: int = 256, growth_rate: int = 24):
        super().__init__()
        self.d_model, self.growth_rate = d_model, growth_rate

    def forward(self, images, image_widths):
        raise NotImplementedError
