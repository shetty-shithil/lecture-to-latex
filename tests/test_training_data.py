"""build_datasets with the real dataset code and the real model, on a tiny fake processed/ folder."""
import json

import pytest

from src.data.index import save_index
from src.data.tokenizer import LatexTokenizer
from src.training.train import build_datasets, build_model, train

INK = """<ink xmlns="http://www.w3.org/2003/InkML">
  <annotation type="normalizedLabel">{label}</annotation>
  <trace id="0">0 0 0,{w} 10 5,{w} 40 9</trace>
</ink>"""
LABELS = {"a1": "x+y", "a2": r"\frac{1}{2}", "a3": "x^{2}+y^{2}+z^{2}"}


@pytest.fixture
def cfg(tmp_path):
    raw, proc = tmp_path / "raw", tmp_path / "processed"
    proc.mkdir()
    tok = LatexTokenizer().fit(LABELS.values())
    tok.save(tmp_path / "vocab.json")
    for split, ids in {"train": list(LABELS), "valid": ["a1", "a2"]}.items():
        (raw / split).mkdir(parents=True)
        recs = []
        for i, sid in enumerate(ids):
            (raw / split / f"{sid}.inkml").write_text(INK.format(label=LABELS[sid], w=20 + 15 * i))
            recs.append({"id": sid, "label": LABELS[sid], "n_tokens": len(tok.tokenize(LABELS[sid])), "flags": []})
        save_index(recs, proc / f"index_{split}.jsonl")
        (proc / f"subset_{split}_{len(ids)}_seed0.json").write_text(json.dumps(ids))
    return {"seed": 0, "device": "cpu", "out_dir": str(tmp_path / "out"), "vocab_path": str(tmp_path / "vocab.json"),
            "data": {"split": "train", "n": 3, "val_n": 2, "seed": 0, "processed_dir": str(proc),
                     "mathwriting_root": str(raw), "augment": False},
            "train": {"epochs": 1, "batch_size": 2, "warmup_steps": 1, "num_workers": 0,
                      "log_every": 1, "save_every_steps": 0, "amp": False}}


def test_build_datasets_sizes_and_max_tokens(cfg):
    train_set, val_set = build_datasets(cfg, 100)
    assert len(train_set) == 3 and len(val_set) == 2
    cfg["data"]["max_tokens"] = 10                   # drops only the 17-token expression
    assert len(build_datasets(cfg, 100)[0]) == 2


def test_augment_applies_to_training_set_only(cfg):
    cfg["data"]["augment"] = True
    cfg["data"]["augment_options"] = {"p_geometry": 1.0, "p_blur": 0.0}
    train_set, val_set = build_datasets(cfg, 100)
    assert train_set.transform.cfg.p_geometry == 1.0 and train_set.transform.cfg.p_blur == 0.0
    assert val_set.transform is None


def test_real_model_trains_two_steps_on_real_dataset(cfg):
    train_set, val_set = build_datasets(cfg, 100)
    cfg["model"] = {"name": "hmer", "d_model": 64}
    cfg["train"]["max_steps"] = 2
    out = train(cfg, build_model(cfg, 100), train_set, val_set, verbose=False)
    assert out["global_step"] == 2
