"""Tests for the CNN baseline (segmentation, classifier, layout rules, runners).

None of these need MathWriting or the test photos: symbols are drawn by hand here.
"""
import csv

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.baseline.classifier import SymbolCNN, classify_crops, load_classifier, save_classifier
from src.baseline.layout import to_latex
from src.baseline.segment import Symbol, components, is_fraction_bar, segment
from src.baseline.symbols import (CROP, SymbolInk, canonical, draw_strokes, normalize_crop,
                                  parse_symbol_inkml, render_symbol, split_symbols)


def S(label, x0, y0, x1, y1):
    return Symbol(float(x0), float(y0), float(x1), float(y1), label=label, prob=1.0)


# ----------------------------------------------------------------------------- layout rules
def test_layout_flat_line():
    syms = [S("3", 0, 30, 20, 90), S("x", 25, 50, 45, 90), S("+", 50, 50, 70, 80),
            S("7", 75, 30, 95, 90), S("=", 100, 55, 120, 75), S("2", 125, 30, 145, 90)]
    assert to_latex(syms) == "3x+7=2"


def test_layout_superscript_and_subscript():
    assert to_latex([S("x", 0, 60, 30, 100), S("2", 32, 30, 47, 60)]) == "x^{2}"
    assert to_latex([S("a", 0, 40, 30, 80), S("n", 32, 70, 47, 95)]) == "a_{n}"
    # x_i^2: subscript comes first, as in MathWriting labels
    assert to_latex([S("x", 0, 50, 30, 90), S("i", 32, 80, 42, 105), S("2", 33, 25, 46, 55)]) == "x_{i}^{2}"


def test_layout_script_group_then_back_to_baseline():
    syms = [S("a", 0, 40, 30, 80), S("n", 32, 70, 42, 90), S("+", 44, 72, 54, 88), S("1", 56, 68, 62, 92),
            S("=", 70, 50, 90, 70), S("d", 95, 25, 120, 80)]
    assert to_latex(syms) == "a_{n+1}=d"


def test_layout_fraction_and_nested_fraction():
    frac = [S("1", 10, 5, 20, 45), S("-", 0, 55, 30, 58), S("2", 8, 68, 22, 110)]
    assert to_latex(frac) == "\\frac{1}{2}"
    nested = [S("a", 40, 0, 55, 25), S("-", 0, 30, 100, 33), S("b", 0, 50, 15, 80), S("+", 20, 55, 35, 75),
              S("c", 60, 38, 75, 58), S("-", 45, 62, 95, 64), S("d", 60, 70, 75, 95)]
    assert to_latex(nested) == "\\frac{a}{b+\\frac{c}{d}}"


def test_layout_sqrt():
    syms = [S("\\sqrt", 0, 10, 80, 100), S("1", 30, 30, 40, 90), S("-", 45, 55, 60, 60), S("x", 62, 50, 78, 90)]
    assert to_latex(syms) == "\\sqrt{1-x}"


def test_layout_sum_limits():
    syms = [S("\\sum", 20, 30, 60, 80), S("n", 22, 85, 32, 100), S("=", 34, 88, 44, 96), S("1", 46, 84, 52, 100),
            S("1", 35, 8, 40, 25), S("0", 42, 8, 50, 25), S("k", 70, 30, 90, 80)]
    assert to_latex(syms) == "\\sum_{n=1}^{10}k"


def test_layout_dot_cdot_and_accent():
    assert to_latex([S("3", 0, 30, 20, 90), S(".", 23, 84, 28, 90), S("5", 31, 30, 51, 90)]) == "3.5"
    assert to_latex([S("a", 0, 30, 20, 90), S(".", 23, 57, 28, 63), S("b", 31, 30, 51, 90)]) == "a\\cdot b"
    assert to_latex([S("\\vec", 0, 10, 20, 25), S("v", 2, 35, 20, 70), S("=", 25, 45, 40, 60),
                     S("a", 45, 35, 60, 70)]) == "\\vec{v}=a"


def test_layout_empty():
    assert to_latex([]) == ""


# ----------------------------------------------------------------------------- segmentation
def _image(lines, size=(200, 128)):
    img = Image.new("L", size, 255)
    d = ImageDraw.Draw(img)
    for pts in lines:
        d.line(pts, fill=0, width=3)
    return np.asarray(img, dtype=np.float32) / 255.0


def _bands(crop):
    rows = (crop < 0.5).any(axis=1)
    return int(np.sum(rows[1:] & ~rows[:-1]) + rows[0])


def fake_classify(crops):
    """Two flat strokes -> "=", one flat stroke -> "-", anything else -> "x"."""
    out = []
    for c in crops:
        ys, xs = np.nonzero(c < 0.5)
        flat = np.ptp(ys) < 0.5 * np.ptp(xs) if xs.size else False
        b = _bands(c)
        label = "=" if (b == 2 and np.ptp(xs) > np.ptp(ys) * 0.9) else ("-" if flat else "x")
        out.append([(label, 0.9), ("?", 0.05)])
    return out


def test_components_and_merge_equals():
    img = _image([[(20, 40), (40, 100)], [(40, 40), (20, 100)],  # "x" (one component)
                  [(60, 60), (100, 60)], [(60, 80), (100, 80)]])  # "=" (two components)
    assert len(components(img)) == 3
    syms = segment(img, fake_classify)
    assert [s.label for s in syms] == ["x", "="]


def test_fraction_bar_is_not_merged():
    img = _image([[(30, 15), (45, 50)], [(45, 15), (30, 50)],    # numerator
                  [(10, 64), (70, 64)],                           # bar
                  [(30, 78), (45, 113)], [(45, 78), (30, 113)]])  # denominator
    syms = components(img)
    bar = max(syms, key=lambda s: s.w)
    assert is_fraction_bar(bar, syms)
    assert len(segment(img, fake_classify)) == 3


def test_segment_blank_image():
    assert segment(np.ones((128, 64), np.float32), fake_classify) == []


# ----------------------------------------------------------------------------- symbols + CNN
def _sym(label="x"):
    return SymbolInk("a", label, label, [np.array([[0, 0], [50, 100]], np.float32),
                                         np.array([[50, 0], [0, 100]], np.float32)])


def test_normalize_crop_keeps_aspect():
    line = np.ones((4, 40), np.float32)
    line[1:3, :] = 0.0
    out = normalize_crop(line)
    assert out.shape == (CROP, CROP)
    ys, xs = np.nonzero(out < 0.5)
    assert np.ptp(xs) > 4 * max(np.ptp(ys), 1)


def test_render_symbol_shape_and_range():
    img = render_symbol(_sym(), ref_height=100, rng=np.random.default_rng(0))
    assert img.shape == (CROP, CROP) and img.dtype == np.float32
    assert img.min() < 0.3 and img.max() <= 1.0
    assert draw_strokes(_sym().strokes, 1.0).min() < 0.5


def test_canonical_and_split():
    assert canonical("\\frac") == "-" and canonical("\\cdot") == "." and canonical("x") == "x"
    syms = [SymbolInk(str(i), lab, lab, []) for i, lab in enumerate(["a"] * 10 + ["b"] * 10 + ["c"])]
    train, val = split_symbols(syms, 0.1, seed=0)
    assert len(train) + len(val) == 21 and {s.label for s in val} == {"a", "b"}
    assert not {s.sample_id for s in train} & {s.sample_id for s in val}


def test_parse_symbol_inkml(tmp_path):
    p = tmp_path / "s.inkml"
    p.write_text('<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="label">\\frac</annotation>'
                 '<annotation type="sampleId">abc</annotation><trace>0 0 0,10 0 1</trace></ink>')
    s = parse_symbol_inkml(p)
    assert s.label == "-" and s.raw_label == "\\frac" and s.sample_id == "abc" and len(s.strokes) == 1


def test_cnn_shapes_and_checkpoint_roundtrip(tmp_path):
    model = SymbolCNN(5, width=8).eval()
    x = torch.ones(3, 1, CROP, CROP)
    assert model(x).shape == (3, 5)
    path = tmp_path / "c.pth"
    save_classifier(path, model, list("abcde"), {"width": 8}, {"val_acc": 0.5})
    loaded, classes, ckpt = load_classifier(path)
    assert classes == list("abcde") and ckpt["metrics"]["val_acc"] == 0.5
    torch.testing.assert_close(loaded(x), model(x))
    top = classify_crops(loaded, [np.ones((CROP, CROP), np.float32)], classes, top_k=2)
    assert len(top) == 1 and len(top[0]) == 2 and abs(sum(p for _, p in top[0]) - 1) < 1


# ----------------------------------------------------------------------------- end to end
def _write_symbols_dir(d):
    d.mkdir()
    shapes = {"x": "0 0,50 100;50 0,0 100", "1": "25 0,25 100", "-": "0 50,100 50"}
    k = 0
    for label, traces in shapes.items():
        for j in range(6):
            body = "".join(f"<trace>{','.join(f'{float(p.split()[0]) + j} {p.split()[1]} 0' for p in t.split(','))}</trace>"
                           for t in traces.split(";"))
            (d / f"{k:04d}.inkml").write_text(
                f'<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="label">{label}</annotation>'
                f'<annotation type="sampleId">{k:04d}</annotation>{body}</ink>')
            k += 1


def test_train_and_run_end_to_end(tmp_path):
    from src.baseline.pipeline import CNNBaseline
    from src.baseline.run_baseline import run
    from src.baseline.train_classifier import train

    _write_symbols_dir(tmp_path / "symbols")
    ckpt = tmp_path / "cnn.pth"
    res = train(tmp_path / "symbols", ckpt, device="cpu", log=lambda *_: None, epochs=1, batch_size=8, width=8)
    assert ckpt.exists() and 0.0 <= res["best_val_acc"] <= 1.0

    baseline = CNNBaseline(ckpt, "cpu")
    out = baseline.recognize_image(_image([[(20, 40), (40, 100)], [(40, 40), (20, 100)]]))
    assert isinstance(out["latex"], str) and len(out["symbols"]) == 1

    photos = tmp_path / "photos"
    photos.mkdir()
    img = Image.new("L", (400, 300), 220)
    ImageDraw.Draw(img).line([(150, 100), (250, 200)], fill=20, width=6)
    img.save(photos / "p1.png")
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "writer_id", "expression_type", "lighting",
                                          "camera_angle", "ground_truth"])
        w.writeheader()
        w.writerow({"image_id": "p1", "writer_id": "W1", "expression_type": "linear", "lighting": "good",
                    "camera_angle": "flat", "ground_truth": "x"})
    report = run(ckpt, manifest, photos, "cnn_test", out=tmp_path / "results", device="cpu")
    assert report["n_photos"] == 1
    assert (tmp_path / "results" / "predictions" / "cnn_test.csv").exists()
    assert (tmp_path / "results" / "metrics" / "cnn_test.json").exists()


def test_class_log_prior_favours_common_symbols(tmp_path):
    import json

    from src.baseline.classifier import class_log_prior
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"tokens": ["1", "|", "-", "\\frac"],
                                 "counts": {"1": 1000, "|": 10, "-": 100, "\\frac": 900}}))
    lp = class_log_prior(["1", "|", "-"], vocab, smoothing=1.0)
    assert lp[0] > lp[1]                       # "1" is far more common than "|"
    assert lp[2] > lp[1]                       # "-" also counts fraction bars
    assert abs(float(lp.exp().sum()) - 1.0) < 1e-5
