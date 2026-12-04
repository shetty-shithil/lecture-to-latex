import torch.nn as nn


class TransformerDecoder(nn.Module):
    """(memory, memory_pad_mask, tgt_in [B,L-1], tgt_pad_mask [B,L-1]) -> logits [B,L-1,V]."""

    def __init__(self, vocab_size: int, d_model: int = 256, layers: int = 3, heads: int = 8):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, memory, memory_pad_mask, tgt_in, tgt_pad_mask):
        raise NotImplementedError
