"""Contract tests. Unimplemented modules show as xfail; they must pass once implemented."""
import math

import pytest
import torch

from src.data.batch import collate_fn
from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID
from src.models.decoder import TransformerDecoder
from src.models.encoder import DenseNetEncoder
from src.models.model import HMERModel

V, H, D = 120, 128, 256
pending = pytest.mark.xfail(raises=NotImplementedError, reason="not implemented yet")


def make_batch():
    items = [
        (torch.rand(1, H, 256), [SOS_ID, 10, 11, 12, EOS_ID]),
        (torch.rand(1, H, 190), [SOS_ID, 10, EOS_ID]),
    ]
    return collate_fn(items)


def test_collate():
    b = make_batch()
    assert b.images.shape == (2, 1, H, 256)
    assert b.image_widths.tolist() == [256, 190]
    assert (b.images[1, :, :, 190:] == 1.0).all()
    assert b.tokens.shape == (2, 5)
    assert b.tokens[1].tolist() == [SOS_ID, 10, EOS_ID, PAD_ID, PAD_ID]


@pending
def test_encoder_shapes_and_mask():
    b = make_batch()
    memory, mask = DenseNetEncoder(D)(b.images, b.image_widths)
    Hf, Wf = math.ceil(H / 16), math.ceil(256 / 16)
    assert memory.shape == (2, Hf * Wf, D) and mask.shape == (2, Hf * Wf) and mask.dtype == torch.bool
    cols = torch.arange(Hf * Wf) % Wf
    valid = math.ceil(190 / 16)
    assert torch.equal(mask[1], cols >= valid)
    assert not mask[0].any()


@pending
def test_decoder_shapes_and_causality():
    b = make_batch()
    S = 8 * 16
    memory, mem_mask = torch.randn(2, S, D), torch.zeros(2, S, dtype=torch.bool)
    dec = TransformerDecoder(V, D).eval()
    tgt_in = b.tokens[:, :-1]
    out = dec(memory, mem_mask, tgt_in, tgt_in == PAD_ID)
    assert out.shape == (2, 4, V)
    t2 = tgt_in.clone()
    t2[0, 3] = 99  # change a later token; earlier positions must not change
    out2 = dec(memory, mem_mask, t2, t2 == PAD_ID)
    assert torch.allclose(out[0, :3], out2[0, :3], atol=1e-5)


@pending
def test_model_train_step_and_predict():
    b = make_batch()
    model = HMERModel(V, D)
    logits = model(b.images, b.image_widths, b.tokens)
    assert logits.shape == (2, b.tokens.shape[1] - 1, V)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, V), b.tokens[:, 1:].reshape(-1), ignore_index=PAD_ID)
    loss.backward()
    pred = model.eval().predict(b.images, b.image_widths, max_len=10)
    assert pred.tokens.shape == pred.probs.shape and pred.tokens.shape[0] == 2
