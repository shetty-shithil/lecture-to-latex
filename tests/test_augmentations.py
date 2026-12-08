import pickle

import numpy as np
import pytest
import torch

from src.data.augmentations import PhotoAugment, build_augmentation
from src.data.dataset import MathWritingDataset
from src.data.tokenizer import LatexTokenizer


def sample(h=128, w=300):
    img = np.ones((h, w), dtype=np.float32)
    img[40:44, 20:260] = 0.0          # a horizontal stroke 4 px thick
    img[30:100, 150:153] = 0.0        # a vertical stroke 3 px thick
    return img


def test_shape_dtype_range_and_input_untouched():
    img = sample(); before = img.copy()
    aug = build_augmentation(seed=1)
    for _ in range(20):
        out = aug(img)
        assert out.shape == img.shape and out.dtype == np.float32
        assert 0.0 <= out.min() and out.max() <= 1.0
    assert np.array_equal(img, before)                      # never modifies its input


def test_seeded_reproducible_and_different_between_calls():
    a, b = build_augmentation(seed=3), build_augmentation(seed=3)
    img = sample()
    first = [a(img) for _ in range(3)]
    assert all(np.array_equal(x, b(img)) for x in first)    # same seed, same sequence
    assert not np.array_equal(first[0], first[1])            # but successive calls differ


def test_strength_zero_is_identity_and_bad_options_rejected():
    img = sample()
    assert np.array_equal(build_augmentation(strength=0)(img), img)
    with pytest.raises(ValueError):
        build_augmentation(not_an_option=1)
    with pytest.raises(ValueError):
        build_augmentation(strength=1.2)
    with pytest.raises(ValueError):
        build_augmentation()(np.ones((3, 4, 5), dtype=np.float32))


def test_strokes_survive_at_full_strength():
    """Ink must stay clearly darker than the paper after every random draw.

    Measured without using stroke positions (geometry moves them): median pixel = paper,
    1st-percentile pixel = ink (strokes cover about 3% of this image).
    """
    img, aug = sample(), build_augmentation(strength=1.0, seed=0)
    assert (img < 0.5).mean() > 0.02
    worst = 1.0
    for _ in range(500):
        out = aug(img)
        worst = min(worst, float(np.median(out) - np.percentile(out, 1)))
    assert worst > 0.2, worst          # design floor; measured worst case over 10,000 draws is about 0.24


def test_each_effect_changes_the_image():
    img = sample()
    for off in ("p_geometry", "p_lighting", "p_shadow", "p_texture", "p_contrast", "p_blur", "p_noise", "p_jpeg"):
        only = {k: 0.0 for k in ("p_geometry", "p_lighting", "p_shadow", "p_texture", "p_contrast",
                                 "p_blur", "p_noise", "p_jpeg")}
        only[off] = 1.0
        assert not np.array_equal(build_augmentation(seed=5, **only)(img), img), off


def test_picklable_and_workers_get_different_streams():
    aug = build_augmentation()                                # seed=None: follows torch's seed
    clone = pickle.loads(pickle.dumps(aug))
    assert clone._rng is None
    torch.manual_seed(0)
    a = build_augmentation()(sample())
    torch.manual_seed(1)
    b = build_augmentation()(sample())
    assert not np.array_equal(a, b)


def test_works_as_dataset_transform(tmp_path):
    from PIL import Image
    split = tmp_path / "train"; split.mkdir()
    (split / "a1.inkml").write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">x</annotation>'
        '<trace id="0">0 0 0,60 40 5</trace></ink>')
    tok = LatexTokenizer().fit(["x"])
    rec = [{"id": "a1", "label": "x", "n_tokens": 1, "flags": []}]
    plain = MathWritingDataset(rec, split, tok, tmp_path / "c")
    augd = MathWritingDataset(rec, split, tok, tmp_path / "c", transform=build_augmentation(seed=0))
    assert augd[0][0].shape == plain[0][0].shape and not torch.equal(augd[0][0], plain[0][0])
    assert augd[0][1] == plain[0][1]                          # labels unchanged


# ------------------------------------------------------------- geometry never crops ink
def _geometry_only(strength=1.0, seed=0):
    off = {k: 0.0 for k in ("p_lighting", "p_shadow", "p_texture", "p_contrast", "p_blur", "p_noise", "p_jpeg")}
    return build_augmentation(strength=strength, seed=seed, p_geometry=1.0, **off)


@pytest.mark.parametrize("w", [300, 1000])
def test_geometry_keeps_ink_at_the_render_margin(w):
    """Strokes touching the 8 px render margin (frame around the whole image) must not be cropped."""
    img = np.ones((128, w), dtype=np.float32)
    img[8:12, 8:w - 8] = 0.0
    img[116:120, 8:w - 8] = 0.0
    img[8:120, 8:12] = 0.0
    img[8:120, w - 12:w - 8] = 0.0
    for strength in (1.0, 0.5):
        aug = _geometry_only(strength)
        for _ in range(300):
            out = aug(img)
            # nothing reaches the canvas edge, and all four sides of the frame are still present
            assert min(out[0].min(), out[-1].min(), out[:, 0].min(), out[:, -1].min()) > 0.9
            w = out.shape[1]
            mid_rows, mid_cols = out[45:85], out[:, w // 4: 3 * w // 4]
            assert mid_rows[:, : w // 2].min() < 0.5 and mid_rows[:, w // 2:].min() < 0.5     # left, right line
            assert mid_cols[:64].min() < 0.5 and mid_cols[64:].min() < 0.5                   # top, bottom line


def test_geometry_still_warps_when_there_is_room():
    img = np.ones((128, 300), dtype=np.float32)
    img[50:60, 100:200] = 0.0                      # small expression, lots of free space
    aug = _geometry_only()
    changed = sum(not np.array_equal(aug(img), img) for _ in range(100))
    assert changed > 80


def test_geometry_handles_blank_image():
    img = np.ones((128, 200), dtype=np.float32)
    assert np.array_equal(_geometry_only()(img), img)
