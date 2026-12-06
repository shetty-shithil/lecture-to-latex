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
