import numpy as np
import pytest
import torch

from src.data.batch import collate_fn
from src.data.dataset import MathWritingDataset
from src.data.tokenizer import EOS_ID, SOS_ID, LatexTokenizer

INK = """<ink xmlns="http://www.w3.org/2003/InkML">
  <annotation type="normalizedLabel">{label}</annotation>
  <annotation type="sampleId">{sid}</annotation>
  <trace id="0">0 0 0,{w} 10 5,{w} 40 9</trace>
  <trace id="1">0 40 20,{w} 0 25</trace>
</ink>"""


@pytest.fixture
def setup(tmp_path):
    split = tmp_path / "train"
    split.mkdir()
    labels = {"a1": "x+y", "a2": r"\frac{1}{2}", "a3": "x^{2}"}
    for i, (sid, label) in enumerate(labels.items()):
        (split / f"{sid}.inkml").write_text(INK.format(label=label, sid=sid, w=20 + 15 * i))
    (split / "bad.inkml").write_text("<ink><broken")             # malformed file
    records = [{"id": s, "label": l, "n_tokens": len(LatexTokenizer.tokenize(l)), "flags": []}
               for s, l in labels.items()]
    records.append({"id": "bad", "label": "z", "n_tokens": 1, "flags": []})
    tok = LatexTokenizer().fit(labels.values())
    return split, records, tok, tmp_path / "cache"


def test_prepare_drops_malformed_and_caches(setup):
    split, records, tok, cache = setup
    ds = MathWritingDataset(records, split, tok, cache)
    failed = ds.prepare(workers=1)
    assert list(failed) == ["bad"] and len(ds) == 3
    pngs = list(ds.cache_dir.glob("*.png"))
    assert len(pngs) == 3 and not list(ds.cache_dir.glob("*.tmp"))
    mtimes = {p: p.stat().st_mtime_ns for p in pngs}
    MathWritingDataset(records, split, tok, cache).prepare(workers=1)   # second run: nothing re-rendered
    assert {p: p.stat().st_mtime_ns for p in pngs} == mtimes


def test_item_matches_contract(setup):
    split, records, tok, cache = setup
    ds = MathWritingDataset(records[:3], split, tok, cache)
    ds.prepare(workers=1)
    img, ids = ds[1]
    assert img.dtype == torch.float32 and img.shape[:2] == (1, 128)
    assert 0.0 <= img.min() and img.max() <= 1.0 and img.min() < 0.5 and img[0, 0, 0] == 1.0
    assert ids[0] == SOS_ID and ids[-1] == EOS_ID
    assert tok.decode(ids) == r"\frac{1}{2}"
    assert torch.equal(ds[1][0], img)                                  # deterministic


def test_works_with_collate(setup):
    split, records, tok, cache = setup
    ds = MathWritingDataset(records[:3], split, tok, cache)
    batch = collate_fn([ds[i] for i in range(3)])
    assert batch.images.shape[:3] == (3, 1, 128)
    assert batch.image_widths.tolist() == [ds[i][0].shape[-1] for i in range(3)]
    assert batch.tokens[:, 0].eq(SOS_ID).all()


def test_lazy_render_and_missing_file_error(setup):
    split, records, tok, cache = setup
    ds = MathWritingDataset(records, split, tok, cache)                # no prepare(): renders on demand
    assert ds[0][0].shape[1] == 128 and len(list(ds.cache_dir.glob("*.png"))) == 1
    with pytest.raises(RuntimeError):
        ds[3]                                                          # the malformed one


def test_transform_and_max_tokens(setup):
    split, records, tok, cache = setup
    ds = MathWritingDataset(records[:3], split, tok, cache, transform=lambda a: np.clip(a * 0.5, 0, 1))
    assert ds[0][0].max() <= 0.5
    short = MathWritingDataset(records[:3], split, tok, cache, max_tokens=3)
    assert [r["id"] for r in short.records] == ["a1"]                  # "x+y" = 3 tokens; others longer


# ---------------------------------------------------------------- build_dataset
import json  # noqa: E402

from src.data.dataset import build_dataset  # noqa: E402
from src.data.index import save_index  # noqa: E402


def _project(tmp_path, split="valid"):
    mw, processed = tmp_path / "mw", tmp_path / "processed"
    (mw / split).mkdir(parents=True)
    labels = {"v1": "x+y", "v2": "x^{2}", "v3": r"\alpha"}
    for i, (sid, label) in enumerate(labels.items()):
        (mw / split / f"{sid}.inkml").write_text(INK.format(label=label, sid=sid, w=20 + 10 * i))
    recs = [{"id": s, "split": split, "label": l, "n_tokens": len(LatexTokenizer.tokenize(l)), "flags": []}
            for s, l in labels.items()]
    save_index(recs, processed / f"index_{split}.jsonl")
    (processed / f"subset_{split}_2_seed0.json").write_text(json.dumps(["v1", "v3"]))
    tok = LatexTokenizer().fit(labels.values())
    return mw, processed, tok


def test_build_dataset_one_call(tmp_path):
    mw, processed, tok = _project(tmp_path)
    ds = build_dataset("valid", 2, mathwriting_root=mw, processed_dir=processed, tokenizer=tok)
    assert [r["id"] for r in ds.records] == ["v1", "v3"] and len(ds) == 2     # only the subset
    assert ds.cache_dir == processed / "rendered" / "valid" / "h128_w1024"
    assert len(list(ds.cache_dir.glob("*.png"))) == 2                         # prepared
    assert ds[0][0].shape[:2] == (1, 128) and ds[0][1][0] == SOS_ID


def test_build_dataset_augment_and_options(tmp_path):
    mw, processed, tok = _project(tmp_path)
    ds = build_dataset("valid", 2, mathwriting_root=mw, processed_dir=processed, tokenizer=tok,
                       augment=lambda a: a * 0.0, prepare=False)
    assert ds[0][0].max() == 0.0                                               # transform applied
    assert len(list(ds.cache_dir.glob("*.png"))) == 1                         # rendered lazily on access


def test_build_dataset_errors(tmp_path):
    mw, processed, tok = _project(tmp_path)
    with pytest.raises(FileNotFoundError, match="build_subsets"):
        build_dataset("valid", 999, mathwriting_root=mw, processed_dir=processed, tokenizer=tok)
    with pytest.raises(ValueError):
        build_dataset("test", 2, mathwriting_root=mw, processed_dir=processed, tokenizer=tok)


def test_prepare_skips_pool_when_cached(setup, monkeypatch):
    split, records, tok, cache = setup
    ds = MathWritingDataset(records[:3], split, tok, cache)
    ds.prepare(workers=1)
    import src.data.dataset as mod

    def boom(*a, **k):
        raise AssertionError("process pool created although everything is cached")

    monkeypatch.setattr(mod, "ProcessPoolExecutor", boom)
    assert MathWritingDataset(records[:3], split, tok, cache).prepare(workers=4) == {}
