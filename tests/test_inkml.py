import numpy as np
import pytest

from src.data.inkml import parse_inkml, render_ink

INKML = """<ink xmlns="http://www.w3.org/2003/InkML">
  <annotation type="label">x ^ 2</annotation>
  <annotation type="normalizedLabel">x^{2}</annotation>
  <annotation type="sampleId">abc</annotation>
  <annotation type="inkCreationMethod">human</annotation>
  <trace id="0">0 0 0,10 10 5,20 0 9</trace>
  <trace id="1">30 5 20,30 5 25</trace>
</ink>"""


def write(tmp_path, text):
    p = tmp_path / "a.inkml"
    p.write_text(text)
    return p


def test_parse(tmp_path):
    ink = parse_inkml(write(tmp_path, INKML))
    assert ink.label == "x^{2}" and ink.raw_label == "x ^ 2" and ink.sample_id == "abc"
    assert len(ink.strokes) == 2 and ink.strokes[0].shape == (3, 2)


def test_missing_label_raises(tmp_path):
    with pytest.raises(ValueError):
        parse_inkml(write(tmp_path, INKML.replace("normalizedLabel", "other")))


@pytest.mark.parametrize("w", [30, 100000])  # normal and extremely wide
def test_render_fixed_height_and_range(tmp_path, w):
    ink = parse_inkml(write(tmp_path, INKML))
    ink.strokes[1][:, 0] = w
    img = render_ink(ink, height=128, max_width=1024)
    assert img.shape[0] == 128 and img.shape[1] <= 1024
    assert img.dtype == np.float32 and 0.0 <= img.min() and img.max() <= 1.0
    assert img.min() < 0.5 and img[0, 0] == 1.0  # has ink; corner is paper
