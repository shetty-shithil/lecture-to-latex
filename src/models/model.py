"""Full image-to-LaTeX model: DenseNetEncoder + TransformerDecoder (see docs/interfaces.md).

Training:   model(images, image_widths, tokens) -> logits [B, L-1, V]
            tokens [B, L] = <sos> t1 ... tn <eos> <pad>...; the model uses
            tgt_in = tokens[:, :-1] internally, so the loss target is tokens[:, 1:].
            use_2d_pos_enc=False turns off the encoder's 2D positional encoding (ablation).
Inference:  model.predict(images, image_widths, max_len) -> Prediction(tokens [B, T], probs [B, T])
"""
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID

from .decoder import TransformerDecoder
from .encoder import DenseNetEncoder


@dataclass
class Prediction:
    tokens: torch.Tensor  # [B, T] long
    probs: torch.Tensor   # [B, T] float, softmax prob of each emitted token


class HMERModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, growth_rate: int = 24,
                 block_layers: Sequence[int] = (16, 16, 16), encoder_dropout: float = 0.2,
                 decoder_layers: int = 3, heads: int = 8, dim_feedforward: int = 1024,
                 decoder_dropout: float = 0.1, use_2d_pos_enc: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder = DenseNetEncoder(d_model, growth_rate, block_layers, dropout=encoder_dropout,
                                       use_2d_pos_enc=use_2d_pos_enc)
        self.decoder = TransformerDecoder(vocab_size, d_model, decoder_layers, heads,
                                          dim_feedforward, decoder_dropout)

    def forward(self, images, image_widths, tokens):
        """-> logits [B, L-1, V]; shifts tokens internally."""
        if tokens.dim() != 2 or tokens.shape[1] < 2:
            raise ValueError(f"tokens must be [B, L] with L >= 2, got {tuple(tokens.shape)}")
        memory, memory_pad_mask = self.encoder(images, image_widths)
        tgt_in = tokens[:, :-1]
        return self.decoder(memory, memory_pad_mask, tgt_in, tgt_in == PAD_ID)

    @torch.no_grad()
    def predict(self, images, image_widths, max_len: int = 200) -> Prediction:
        """Greedy decoding.

        Returns tokens [B, T] and probs [B, T] with T <= max_len. ``<sos>`` is not
        included. Each row ends with the ``<eos>`` it emitted (and that token's
        probability), then ``<pad>`` with prob 0.0. A row that never emits ``<eos>``
        is cut at max_len. Decoding stops early once every row has emitted ``<eos>``.
        The model is switched to eval mode for decoding and restored afterwards.
        """
        was_training = self.training
        self.eval()
        try:
            memory, memory_pad_mask = self.encoder(images, image_widths)
            b, device = memory.shape[0], memory.device
            ys = torch.full((b, 1), SOS_ID, dtype=torch.long, device=device)
            out_tokens, out_probs = [], []
            finished = torch.zeros(b, dtype=torch.bool, device=device)
            for _ in range(max_len):
                logits = self.decoder(memory, memory_pad_mask, ys, ys == PAD_ID)[:, -1]  # [B, V]
                prob, tok = logits.float().softmax(-1).max(-1)                         # [B], [B]
                tok = tok.masked_fill(finished, PAD_ID)
                prob = prob.masked_fill(finished, 0.0)
                out_tokens.append(tok)
                out_probs.append(prob)
                finished |= tok == EOS_ID
                if finished.all():
                    break
                ys = torch.cat([ys, tok[:, None]], dim=1)
            if not out_tokens:  # max_len <= 0
                return Prediction(torch.empty(b, 0, dtype=torch.long, device=device),
                                  torch.empty(b, 0, device=device))
            return Prediction(torch.stack(out_tokens, 1), torch.stack(out_probs, 1))
        finally:
            self.train(was_training)
