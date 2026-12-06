"""Training pipeline tests (stand-in model + fake data; no real data needed)."""
import copy

import pytest
import torch

from src.data.batch import collate_fn
from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID
from src.training import checkpoint as ck
from src.training.loss import sequence_loss, token_accuracy_counts
from src.training.standin import FakeDataset, StandinModel
from src.training.train import EpochBatchSampler, benchmark, train
from src.utils import apply_overrides

V = 40


def cfg(tmp_path, **train_kw):
    t = {"epochs": 2, "batch_size": 8, "lr": 3e-3, "warmup_steps": 2, "num_workers": 0,
         "save_every_steps": 2, "log_every": 1, "amp": False}
    t.update(train_kw)
    return {"seed": 0, "device": "cpu", "out_dir": str(tmp_path), "train": t}


def model():
    torch.manual_seed(0)
    return StandinModel(V, d_model=64)


def test_loss_ignores_pad_and_matches_manual():
    tokens = torch.tensor([[SOS_ID, 5, EOS_ID, PAD_ID], [SOS_ID, 6, 7, EOS_ID]])
    logits = torch.randn(2, 3, V)
    loss = sequence_loss(logits, tokens)
    logp = torch.log_softmax(logits, -1)
    tgt = tokens[:, 1:]
    picked = [logp[0, 0, 5], logp[0, 1, EOS_ID], logp[1, 0, 6], logp[1, 1, 7], logp[1, 2, EOS_ID]]
    assert torch.isclose(loss, -torch.stack(picked).mean(), atol=1e-5)
    assert token_accuracy_counts(logits, tokens)[1] == 5
    assert tgt.shape == logits.shape[:2]


def test_loss_rejects_wrong_shape():
    with pytest.raises(ValueError):
        sequence_loss(torch.randn(2, 5, V), torch.full((2, 5), 4))


def test_one_step_changes_weights():
    ds = FakeDataset(8, V)
    b = collate_fn([ds[i] for i in range(8)])
    m = model()
    before = [p.clone() for p in m.parameters()]
    sequence_loss(m(b.images, b.image_widths, b.tokens), b.tokens).backward()
    torch.optim.AdamW(m.parameters(), 1e-2).step()
    assert any(not torch.equal(a, p) for a, p in zip(before, m.parameters()))


def test_overfit_tiny_set(tmp_path):
    ds = FakeDataset(64, V)
    c = cfg(tmp_path, epochs=150, batch_size=16, schedule="constant", save_every_steps=0, log_every=1000)
    m = model()
    b = collate_fn([ds[i] for i in range(64)])
    start = sequence_loss(m(b.images, b.image_widths, b.tokens), b.tokens).item()
    train(c, m, ds, verbose=False)
    m.eval()
    end = sequence_loss(m(b.images, b.image_widths, b.tokens), b.tokens).item()
    assert end < 0.1 * start, (start, end)


def _same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


@pytest.mark.parametrize("stop_at", [3, 5])   # 3 = mid-epoch (4 steps/epoch), 5 = after an epoch boundary
def test_resume_is_exact(tmp_path, stop_at):
    ds = FakeDataset(32, V)
    full = model()
    train(cfg(tmp_path / "full"), full, ds, verbose=False)

    part = model()
    c = cfg(tmp_path / "part", max_steps=stop_at)
    train(c, part, ds, verbose=False)
    resumed = model()                          # fresh process: new model, weights come from checkpoint
    c2 = copy.deepcopy(c)
    c2["train"]["max_steps"] = None
    out = train(c2, resumed, ds, resume=True, verbose=False)
    assert out["global_step"] == 8
    assert _same_weights(full, resumed)


def test_checkpoint_contents_and_atomic(tmp_path):
    ds, m = FakeDataset(16, V), model()
    vocab = {"tokens": [str(i) for i in range(V - 4)]}
    train(cfg(tmp_path, epochs=1), m, ds, vocab=vocab, verbose=False)
    c = ck.load_raw(ck.last_checkpoint_path(tmp_path))
    for key in ["model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch",
                "global_step", "config", "vocab", "seed", "rng_state"]:
        assert key in c
    assert c["vocab"] == vocab and c["seed"] == 0
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError):
        ck.check_vocab_compatible(c, {"tokens": ["different"]})


def test_best_model_and_init_from(tmp_path):
    ds, val = FakeDataset(16, V), FakeDataset(8, V, seed=5)
    m = model()
    train(cfg(tmp_path / "a", epochs=2), m, ds, val, verbose=False)
    best = ck.best_model_path(tmp_path / "a")
    assert best.exists()
    c = cfg(tmp_path / "b", epochs=1, max_steps=0)
    c["init_from"] = str(best)
    fresh = model()
    train(c, fresh, ds, verbose=False)         # max_steps=0 -> weights loaded, nothing trained
    saved = ck.load_raw(best)["model_state_dict"]
    assert all(torch.equal(saved[k], v) for k, v in fresh.state_dict().items())


def test_sampler_is_reproducible_and_skips():
    s = EpochBatchSampler(10, 4, seed=3)
    s.set_epoch(1)
    full = list(s)
    s.set_epoch(1)
    assert list(s) == full
    s.set_epoch(1, start_batch=1)
    assert list(s) == full[1:]
    s.set_epoch(2)
    assert list(s) != full
    assert sorted(i for b in full for i in b) == list(range(10))


def test_overrides():
    out = apply_overrides({"train": {"epochs": 3}}, ["train.epochs=5", "out_dir=/x"])
    assert out["train"]["epochs"] == 5 and out["out_dir"] == "/x"


def test_benchmark_runs(tmp_path):
    r = benchmark(cfg(tmp_path), model(), FakeDataset(16, V), steps=3)
    assert r["images_per_sec"] > 0
