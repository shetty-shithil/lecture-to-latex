"""Model tests beyond the interface contract: gradients, padding, decoding, devices, overfit."""
import math

import pytest
import torch

from src.data.batch import collate_fn
from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID
from src.models.decoder import TransformerDecoder
from src.models.encoder import DenseNetEncoder
from src.models.model import HMERModel
from src.models.positional_encoding import PositionalEncoding1D, PositionalEncoding2D

V, D = 120, 64
SMALL = dict(d_model=D, growth_rate=8, block_layers=(2, 2, 2), heads=4, dim_feedforward=128)


def small_model(**kw):
    torch.manual_seed(0)
    return HMERModel(V, **{**SMALL, **kw})


def make_batch(h=64):
    torch.manual_seed(1)
    items = [
        (torch.rand(1, h, 120), [SOS_ID, 10, 11, 12, EOS_ID]),
        (torch.rand(1, h, 70), [SOS_ID, 10, EOS_ID]),
    ]
    return collate_fn(items)


@pytest.mark.parametrize("h,w", [(128, 256), (128, 190), (100, 33), (16, 16), (17, 1)])
def test_encoder_stride_is_16_for_any_size(h, w):
    enc = DenseNetEncoder(D, growth_rate=8, block_layers=(1, 1, 1)).eval()
    memory, mask = enc(torch.rand(1, 1, h, w), torch.tensor([w]))
    assert memory.shape == (1, math.ceil(h / 16) * math.ceil(w / 16), D)
    assert not mask.any()


def test_encoder_rejects_bad_input():
    enc = DenseNetEncoder(D, growth_rate=8, block_layers=(1, 1, 1))
    with pytest.raises(ValueError):
        enc(torch.rand(2, 3, 32, 32), torch.tensor([32, 32]))
    with pytest.raises(ValueError):
        enc(torch.rand(2, 1, 32, 32), torch.tensor([33, 32]))
    with pytest.raises(ValueError):
        enc(torch.rand(2, 1, 32, 32), torch.tensor([0, 32]))


def test_positional_encodings_vary_by_position():
    pe2 = PositionalEncoding2D(D)(torch.zeros(1, D, 3, 4))
    flat = pe2.flatten(2).transpose(1, 2)[0]       # [12, D]
    assert torch.unique(flat, dim=0).shape[0] == 12
    pe1 = PositionalEncoding1D(D)(torch.zeros(1, 5, D))[0]
    assert torch.unique(pe1, dim=0).shape[0] == 5
    with pytest.raises(ValueError):
        PositionalEncoding2D(30)


def test_decoder_ignores_masked_memory():
    dec = TransformerDecoder(V, D, layers=2, heads=4).eval()
    memory = torch.randn(1, 10, D)
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[0, 6:] = True
    tgt = torch.tensor([[SOS_ID, 5, 6]])
    out = dec(memory, mask, tgt, tgt == PAD_ID)
    memory2 = memory.clone()
    memory2[0, 6:] = torch.randn(4, D) * 100
    out2 = dec(memory2, mask, tgt, tgt == PAD_ID)
    assert torch.allclose(out, out2, atol=1e-5)


def test_decoder_rejects_fully_masked_memory():
    dec = TransformerDecoder(V, D, layers=1, heads=4)
    tgt = torch.tensor([[SOS_ID]])
    with pytest.raises(ValueError):
        dec(torch.randn(1, 4, D), torch.ones(1, 4, dtype=torch.bool), tgt, tgt == PAD_ID)


def test_extra_token_padding_does_not_change_logits():
    model = small_model().eval()
    b = make_batch()
    logits = model(b.images, b.image_widths, b.tokens)
    padded = torch.cat([b.tokens, torch.full((2, 3), PAD_ID)], dim=1)
    logits2 = model(b.images, b.image_widths, padded)
    assert torch.allclose(logits, logits2[:, : logits.shape[1]], atol=1e-5)


def test_gradients_reach_every_parameter():
    model = small_model()
    b = make_batch()
    logits = model(b.images, b.image_widths, b.tokens)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, V), b.tokens[:, 1:].reshape(-1), ignore_index=PAD_ID)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, f"no gradient for: {missing}"
    assert torch.isfinite(loss)


def test_predict_format():
    model = small_model()
    model.train()
    b = make_batch()
    pred = model.predict(b.images, b.image_widths, max_len=7)
    assert model.training  # mode restored
    assert pred.tokens.dtype == torch.long and pred.tokens.shape == pred.probs.shape
    assert pred.tokens.shape[0] == 2 and pred.tokens.shape[1] <= 7
    assert ((pred.probs >= 0) & (pred.probs <= 1)).all()
    for row, probs in zip(pred.tokens, pred.probs):
        eos = (row == EOS_ID).nonzero()
        if len(eos):
            after = eos[0, 0] + 1
            assert (row[after:] == PAD_ID).all() and (probs[after:] == 0).all()
        assert (probs[row != PAD_ID] > 0).all()
    assert model.predict(b.images, b.image_widths, max_len=0).tokens.shape == (2, 0)


def test_tiny_batch_overfits_and_predict_recovers_it():
    """Day-3 style sanity check: memorize 2 examples, then greedy decoding reproduces them."""
    torch.manual_seed(0)
    model = HMERModel(V, **SMALL, encoder_dropout=0.0, decoder_dropout=0.0)
    b = make_batch(h=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        logits = model(b.images, b.image_widths, b.tokens)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, V), b.tokens[:, 1:].reshape(-1), ignore_index=PAD_ID)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05 * first
    pred = model.predict(b.images, b.image_widths, max_len=10)
    assert pred.tokens[0, :4].tolist() == [10, 11, 12, EOS_ID]
    assert pred.tokens[1, :2].tolist() == [10, EOS_ID]


def _devices():
    devs = []
    if torch.cuda.is_available():
        devs.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


@pytest.mark.skipif(not _devices(), reason="no CUDA or MPS device")
@pytest.mark.parametrize("device", _devices() or ["cpu"])
def test_runs_on_accelerator(device):
    model = small_model().to(device)
    b = make_batch()
    imgs, widths, toks = b.images.to(device), b.image_widths.to(device), b.tokens.to(device)
    logits = model(imgs, widths, toks)
    assert logits.device.type == device
    pred = model.predict(imgs, widths, max_len=5)
    assert pred.tokens.device.type == device


# --- switch to turn off the 2D positional encoding (ablation) -----------------

def test_2d_pos_enc_is_on_by_default():
    enc = DenseNetEncoder(D, growth_rate=8, block_layers=(1, 1, 1))
    assert enc.use_2d_pos_enc and isinstance(enc.pos_enc, PositionalEncoding2D)
    assert small_model().encoder.use_2d_pos_enc


def test_2d_pos_enc_off_skips_encoding():
    kw = dict(growth_rate=8, block_layers=(1, 1, 1))
    torch.manual_seed(0)
    on = DenseNetEncoder(D, **kw).eval()
    off = DenseNetEncoder(D, **kw, use_2d_pos_enc=False).eval()
    off.load_state_dict(on.state_dict())  # same keys, same weights
    assert isinstance(off.pos_enc, torch.nn.Identity)
    imgs, widths = torch.rand(2, 1, 32, 48), torch.tensor([48, 30])
    mem_on, mask_on = on(imgs, widths)
    mem_off, mask_off = off(imgs, widths)
    assert mem_off.shape == mem_on.shape and torch.equal(mask_off, mask_on)
    # The only difference is the positional table that "on" adds.
    hf, wf = 2, 3
    pe = PositionalEncoding2D(D)(torch.zeros(1, D, hf, wf)).flatten(2).transpose(1, 2)
    assert torch.allclose(mem_on - mem_off, pe.expand_as(mem_on), atol=1e-5)


def test_2d_pos_enc_off_allows_d_model_not_divisible_by_4():
    enc = DenseNetEncoder(30, growth_rate=8, block_layers=(1, 1, 1), use_2d_pos_enc=False)
    memory, _ = enc(torch.rand(1, 1, 32, 32), torch.tensor([32]))
    assert memory.shape == (1, 4, 30)


def test_model_without_2d_pos_enc_trains_and_predicts():
    model = small_model(use_2d_pos_enc=False)
    assert not model.encoder.use_2d_pos_enc
    b = make_batch()
    logits = model(b.images, b.image_widths, b.tokens)
    assert logits.shape == (2, b.tokens.shape[1] - 1, V)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, V), b.tokens[:, 1:].reshape(-1), ignore_index=PAD_ID)
    loss.backward()
    assert torch.isfinite(loss)
    pred = model.predict(b.images, b.image_widths, max_len=5)
    assert pred.tokens.shape[0] == 2
