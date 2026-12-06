import io
import json
import tarfile

import pytest
from PIL import Image

from src.data.dataset import build_dataset
from src.data.index import save_index
from src.data.pack import ROOT_DIR, pack_data, unpack_data
from src.data.tokenizer import LatexTokenizer

LABELS = {"a1": "x+y", "a2": r"\frac{1}{2}", "a3": "x^{2}", "a4": r"\alpha"}


@pytest.fixture
def project(tmp_path):
    processed = tmp_path / "processed"
    png_dir = processed / "rendered" / "train" / "h128_w1024"
    png_dir.mkdir(parents=True)
    recs = []
    for sid, label in LABELS.items():
        Image.new("L", (40, 128), 255).save(png_dir / f"{sid}.png")
        recs.append({"id": sid, "split": "train", "label": label,
                     "n_tokens": len(LatexTokenizer.tokenize(label)), "flags": []})
    save_index(recs, processed / "index_train.jsonl")                  # full index: 4 records
    (processed / "subset_train_2_seed0.json").write_text(json.dumps(["a1", "a3"]))
    vocab = tmp_path / "vocab.json"
    LatexTokenizer().fit(LABELS.values()).save(vocab)
    return processed, vocab, tmp_path


def test_pack_unpack_roundtrip_and_build_dataset(project):
    processed, vocab, tmp = project
    m = pack_data(processed, tmp / "out" / "d.tar.gz", [("train", 2)], vocab)
    assert m["splits"]["train"]["n"] == 2 and m["vocab"]["size"] == LatexTokenizer.load(vocab).vocab_size
    assert not list((tmp / "out").glob("*.part"))
    names = tarfile.open(tmp / "out" / "d.tar.gz").getnames()
    pngs = [n for n in names if n.endswith(".png")]
    assert sorted(p.rsplit("/", 1)[1] for p in pngs) == ["a1.png", "a3.png"]   # only the subset
    m2 = unpack_data(tmp / "out" / "d.tar.gz", tmp / "colab")
    assert m2["splits"]["train"]["n"] == 2
    base = tmp / "colab" / ROOT_DIR
    ds = build_dataset("train", 2, processed_dir=base / "processed", vocab_path=base / "configs" / "vocab.json",
                       mathwriting_root=tmp / "does_not_exist")           # needs no raw InkML: all cached
    assert [r["id"] for r in ds.records] == ["a1", "a3"] and ds[0][0].shape == (1, 128, 40)
    assert len(list((base / "processed" / "index_train.jsonl").open())) == 2   # trimmed index


def test_pack_fails_on_missing_image_or_subset(project):
    processed, vocab, tmp = project
    (processed / "rendered" / "train" / "h128_w1024" / "a3.png").unlink()
    with pytest.raises(FileNotFoundError, match="render_cache"):
        pack_data(processed, tmp / "d.tar.gz", [("train", 2)], vocab)
    with pytest.raises(FileNotFoundError, match="build_subsets"):
        pack_data(processed, tmp / "d.tar.gz", [("train", 999)], vocab)
    assert not (tmp / "d.tar.gz").exists()


def test_pack_refuses_leaking_subset(project):
    processed, vocab, tmp = project
    labels = tmp / "test_labels.txt"
    labels.write_text("x ^ { 2 }\n")                                    # spacing differs, still a match
    with pytest.raises(ValueError, match="match test labels"):
        pack_data(processed, tmp / "d.tar.gz", [("train", 2)], vocab, test_labels_path=str(labels))
    labels.write_text(r"\beta" + "\n")
    m = pack_data(processed, tmp / "d.tar.gz", [("train", 2)], vocab, test_labels_path=str(labels))
    assert m["leakage_checked_against"] == "1 test labels"


def test_unpack_rejects_unsafe_paths(tmp_path):
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as t:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        t.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe"):
        unpack_data(evil, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()
