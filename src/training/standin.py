"""Tiny stand-in model and fake data so the training pipeline can be built and tested
before the real DenseNet-Transformer (Person 2) and dataset (Person 1) are merged.

Same interface as ``HMERModel``: ``model(images, image_widths, tokens) -> logits [B, L-1, V]``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.tokenizer import EOS_ID, SOS_ID


class StandinModel(nn.Module):
    """Image -> pooled features -> initial state of a causal GRU over teacher-forced tokens."""

    def __init__(self, vocab_size: int, d_model: int = 128, **_ignored):
        super().__init__()
        self.vocab_size = vocab_size
        self.pool = nn.AdaptiveAvgPool2d((4, 16))
        self.img_proj = nn.Linear(64, d_model)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, images, image_widths, tokens):
        h0 = torch.tanh(self.img_proj(self.pool(images).flatten(1)))      # [B, D]
        x = self.embed(tokens[:, :-1])                                     # [B, L-1, D]
        y, _ = self.gru(x, h0.unsqueeze(0).contiguous())                   # [B, L-1, D]
        return self.out(y)                                                 # [B, L-1, V]


class FakeDataset(torch.utils.data.Dataset):
    """Deterministic random (image [1,H,w], token_ids) items; item i is identical every call."""

    def __init__(self, n: int, vocab_size: int, height: int = 128, seed: int = 0):
        self.n, self.vocab_size, self.height, self.seed = n, vocab_size, height, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        width = 64 + 16 * int(torch.randint(0, 9, (1,), generator=g))
        low = torch.rand(1, 8, 32, generator=g)                       # coarse random pattern
        img = F.interpolate(low[None], size=(self.height, width), mode="nearest")[0]
        n_tok = int(torch.randint(3, 13, (1,), generator=g))
        body = torch.randint(4, self.vocab_size, (n_tok,), generator=g).tolist()
        return img, [SOS_ID] + body + [EOS_ID]
