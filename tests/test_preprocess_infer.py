import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.app.infer import _align_probs, predict_photos
from src.app.preprocess import (DEFAULT_HEIGHT, collate, preprocess_photo,
                                save_preprocessed)
from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID, LatexTokenizer


def fake_photo(width=900, height=600, shade=True, seed=0):
    """Pretend phone photo: grey-ish paper, left-to-right shadow, noise, dark pen strokes."""
    rng = np.random.default_rng(seed)
    base = np.full((height, width), 215.0)
    if shade:
        base *= np.linspace(0.55, 1.0, width)[None, :]
    base += rng.normal(0, 3, base.shape)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.line([(300, 250), (360, 250)], fill=20, width=5)       # "-"
    d.line([(300, 300), (330, 380), (360, 300)], fill=20, width=5)
    d.line([(450, 260), (450, 380)], fill=20, width=5)
    return img


def test_preprocess_output_contract():
    r = preprocess_photo(fake_photo())
    assert r.image.dtype == torch.float32
    assert r.image.shape == (1, DEFAULT_HEIGHT, r.width)
    assert 0.0 <= float(r.image.min()) and float(r.image.max()) <= 1.0
    assert r.cropped


def test_preprocess_flattens_shadow_and_keeps_ink():
    r = preprocess_photo(fake_photo(shade=True))
    img = r.image[0]
    assert float(img.min()) < 0.4                     # ink survives
    assert float(torch.median(img)) > 0.9             # paper is white despite the shadow
    # left and right halves of the paper should be equally white after flattening
    left, right = img[:, : img.shape[1] // 4], img[:, -img.shape[1] // 4:]
    assert abs(float(torch.median(left)) - float(torch.median(right))) < 0.05


def test_preprocess_crops_to_the_ink():
    r = preprocess_photo(fake_photo())
    # ink spans ~160 px wide x ~130 px tall in the photo, so the crop is far narrower
    # than the full 900x600 page (full-page aspect would give width 192 at height 128)
    assert r.width < 192


def _cross(pen, shade=20, scale=1):
    """A plus sign on plain paper: geometry only, to check the redrawing step."""
    img = Image.new("L", (600 * scale, 500 * scale), 215)
    d = ImageDraw.Draw(img)
    d.line([(200 * scale, 250 * scale), (400 * scale, 250 * scale)], fill=shade, width=pen * scale)
    d.line([(300 * scale, 150 * scale), (300 * scale, 350 * scale)], fill=shade, width=pen * scale)
    return img


@pytest.mark.parametrize("photo", [_cross(3), _cross(16), _cross(7, shade=120), _cross(7, scale=3)],
                         ids=["thin_pen", "thick_pen", "pencil", "high_resolution"])
def test_preprocess_draws_strokes_like_the_training_renderer(photo):
    from src.data.inkml import Ink, render_ink
    strokes = [np.array([[0, 100], [200, 100]], np.float32), np.array([[100, 0], [100, 200]], np.float32)]
    target = render_ink(Ink("t", "+", "+", "human", strokes))
    got = preprocess_photo(photo).image[0].numpy()
    assert abs(got.shape[1] - target.shape[1]) <= 6
    assert got.min() < 0.05 and np.median(got) == 1.0           # black ink on pure white
    column = 20                                                  # crosses only the horizontal bar
    assert abs((got[:, column] < 0.5).sum() - (target[:, column] < 0.5).sum()) <= 1
    rows = np.where((got < 0.5).any(axis=1))[0]
    assert 4 <= rows[0] <= 10 and 117 <= rows[-1] <= 123         # same border as training


def test_preprocess_ignores_a_mark_in_the_corner():
    clean = _cross(7)
    marked = clean.copy()
    ImageDraw.Draw(marked).line([(2, 440), (2, 499)], fill=20, width=6)   # shadow sliver at the edge
    a, b = preprocess_photo(clean).image, preprocess_photo(marked).image
    assert a.shape == b.shape and torch.allclose(a, b, atol=0.05)


def test_preprocess_ignores_a_far_speck_but_keeps_a_near_dot():
    clean = preprocess_photo(_cross(7))
    far = _cross(7)
    ImageDraw.Draw(far).ellipse([60, 460, 66, 466], fill=20)
    assert preprocess_photo(far).image.shape == clean.image.shape
    near = _cross(7)
    ImageDraw.Draw(near).ellipse([420, 240, 430, 250], fill=20)           # a dot just after the sign
    assert preprocess_photo(near).width > clean.width


def test_preprocess_keeps_writing_that_touches_the_edge():
    img = _cross(7)
    ImageDraw.Draw(img).line([(0, 250), (60, 250)], fill=20, width=7)     # a minus sign at the edge, same line
    assert preprocess_photo(img).width > 1.5 * preprocess_photo(_cross(7)).width


def test_thinning_keeps_dots():
    from src.app.preprocess import _thin
    for diameter in range(1, 30):
        img = Image.new("L", (40, 40), 0)
        ImageDraw.Draw(img).ellipse([5, 5, 5 + diameter, 5 + diameter], fill=255)
        assert _thin(np.asarray(img) > 0).any(), diameter


def test_load_model_rebuilds_from_the_checkpoint(tmp_path):
    from src.app.infer import load_model
    from src.training.checkpoint import save_weights
    from src.training.train import build_model
    config = {"model": {"name": "hmer", "d_model": 32, "growth_rate": 4, "block_layers": [1, 1, 1],
                        "decoder_layers": 1, "heads": 4, "dim_feedforward": 64}}
    tok = LatexTokenizer().fit([r"x+1"])
    model = build_model(config, tok.vocab_size)
    path = save_weights(tmp_path / "best_model.pth", model=model, config=config,
                        vocab={"tokens": tok.id_to_token[4:]})
    loaded, loaded_tok, ckpt = load_model(path, torch.device("cpu"))
    assert loaded_tok.id_to_token == tok.id_to_token and not loaded.training
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)


def test_run_model_writes_scores_and_analysis(tmp_path):
    import csv
    import json
    from src.evaluation.run_model import main
    from src.training.checkpoint import save_weights
    from src.training.train import build_model
    config = {"run_name": "tiny", "model": {"name": "hmer", "d_model": 32, "growth_rate": 4,
              "block_layers": [1, 1, 1], "decoder_layers": 1, "heads": 4, "dim_feedforward": 64}}
    tok = LatexTokenizer().fit([r"x+1"])
    path = save_weights(tmp_path / "m.pth", model=build_model(config, tok.vocab_size), config=config,
                        vocab={"tokens": tok.id_to_token[4:]})
    rows = [{"image_id": i, "writer_id": "W1", "expression_type": "linear", "lighting": "bright",
             "camera_angle": "top_down", "ground_truth": "x+1"} for i in ("a", "b")]
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        _cross(7).save(tmp_path / f"{r['image_id']}.jpg")
    out = tmp_path / "results"
    assert main(["--checkpoint", str(path), "--manifest", str(tmp_path / "manifest.csv"),
                 "--photos-dir", str(tmp_path), "--name", "tiny", "--out", str(out), "--device", "cpu"]) == 0
    report = json.loads((out / "metrics" / "tiny.json").read_text())
    assert report["overall"]["n"] == 2 and report["checkpoint"]["run_name"] == "tiny"
    for made in ("preprocessed/tiny/a.png", "predictions/tiny.csv", "predictions/tiny_scored.csv",
                 "analysis/tiny/analysis.json", "analysis/tiny/ned_by_lighting.png"):
        assert (out / made).exists(), made


def test_preprocess_blank_page_does_not_crash():
    blank = Image.fromarray(np.full((300, 400), 210, dtype=np.uint8))
    r = preprocess_photo(blank)
    assert not r.cropped
    assert r.image.shape[1] == DEFAULT_HEIGHT


def test_preprocess_accepts_path_array_and_rgb(tmp_path):
    photo = fake_photo()
    p = tmp_path / "a.png"
    photo.save(p)
    a = preprocess_photo(p).image
    b = preprocess_photo(np.asarray(photo)).image
    c = preprocess_photo(photo.convert("RGB")).image
    assert a.shape == b.shape == c.shape
    assert torch.allclose(a, b, atol=1e-6)


def test_collate_pads_with_white_and_reports_widths():
    a, b = torch.zeros(1, 128, 40), torch.zeros(1, 128, 100)
    batch, widths = collate([a, b])
    assert batch.shape == (2, 1, 128, 100)
    assert widths.tolist() == [40, 100]
    assert float(batch[0, :, :, 40:].min()) == 1.0 and float(batch[0, :, :, :40].max()) == 0.0


def test_save_preprocessed_roundtrip(tmp_path):
    r = preprocess_photo(fake_photo())
    out = tmp_path / "deep" / "x.png"
    save_preprocessed(r, out)
    back = np.asarray(Image.open(out))
    assert back.shape == (DEFAULT_HEIGHT, r.width)


# ----------------------------------------------------------------------- infer
class FakeModel(torch.nn.Module):
    """Honors the predict() contract of docs/interfaces.md with a fixed answer."""

    def __init__(self, ids, probs):
        super().__init__()
        self.ids, self.probs = ids, probs
        self.seen = None

    def predict(self, images, image_widths, max_len=200):
        from src.models.model import Prediction
        self.seen = (images.shape, image_widths.tolist())
        B = images.shape[0]
        return Prediction(tokens=torch.tensor([self.ids] * B), probs=torch.tensor([self.probs] * B))


def test_predict_photos_decodes_and_aligns_probs(tmp_path):
    tok = LatexTokenizer().fit([r"x+y=2"])
    ids = [tok.token_to_id[t] for t in ["x", "+", "y"]] + [EOS_ID, PAD_ID]
    model = FakeModel(ids, [0.9, 0.8, 0.7, 0.99, 0.0])
    paths = []
    for i in range(3):
        p = tmp_path / f"p{i}.png"
        fake_photo(seed=i).save(p)
        paths.append(p)
    out = predict_photos(model, tok, paths, device=torch.device("cpu"), batch_size=2)
    assert len(out) == 3
    assert out[0]["latex"] == "x+y" and out[0]["tokens"] == ["x", "+", "y"]
    assert out[0]["probs"] == pytest.approx([0.9, 0.8, 0.7])
    assert model.seen[0][0] == 1 or model.seen[0][0] == 2  # last batch had 1 photo, first had 2


def test_align_probs_skips_specials():
    assert _align_probs([SOS_ID, 5, 6, EOS_ID, PAD_ID], [1, .5, .4, .9, 0], 2) == [0.5, 0.4]
