import math

import pytest

from src.data.tokenizer import EOS_ID, PAD_ID, SOS_ID, LatexTokenizer
from src.evaluation.metrics import (breakdown, edit_distance, evaluate,
                                    exact_match, length_bucket,
                                    normalized_edit_distance, score_pair,
                                    score_rows, summarize, to_tokens)


# ---- the four required cases -------------------------------------------------
def test_identical():
    assert normalized_edit_distance(r"\frac{1}{2}", r"\frac{1}{2}") == 0.0
    assert exact_match(r"\frac{1}{2}", r"\frac{1}{2}")


def test_both_empty():
    assert normalized_edit_distance([], []) == 0.0
    assert normalized_edit_distance("", "") == 0.0
    assert exact_match([], [])


def test_one_side_empty():
    # every ground-truth token is missing -> distance equals length -> NED 1
    assert normalized_edit_distance([], ["x", "+", "y"]) == 1.0
    assert normalized_edit_distance(["x", "+", "y"], []) == 1.0
    assert not exact_match([], ["x"])


def test_fully_different():
    assert normalized_edit_distance(["a", "b", "c"], ["x", "y", "z"]) == 1.0
    assert not exact_match(["a", "b", "c"], ["x", "y", "z"])


def test_one_substitution():
    # x+y=2 vs x+y=3: 1 edit over 5 tokens
    assert normalized_edit_distance("x+y=2", "x+y=3") == pytest.approx(0.2)
    assert not exact_match("x+y=2", "x+y=3")


# ---- edit distance details ---------------------------------------------------
def test_edit_distance_insert_delete_symmetric():
    assert edit_distance(["a", "b"], ["a", "x", "b"]) == 1
    assert edit_distance(["a", "x", "b"], ["a", "b"]) == 1
    assert edit_distance("kitten", "sitting") == 3  # classic example
    assert edit_distance("sitting", "kitten") == 3


def test_ned_divides_by_longer_sequence():
    # 2 tokens vs 4 tokens, 2 insertions -> 2 / 4
    assert normalized_edit_distance(["a", "b"], ["a", "b", "c", "d"]) == 0.5


def test_ned_is_bounded():
    assert 0.0 <= normalized_edit_distance("ab", "xyzw") <= 1.0


# ---- normalization -----------------------------------------------------------
def test_spacing_does_not_matter_for_strings():
    assert exact_match(r"\alpha + \beta", r"\alpha+\beta")


def test_structure_difference_is_not_hidden():
    # same characters, different structure: must not count as equal
    assert not exact_match(r"x^{2}", r"x_{2}")
    assert not exact_match(r"\frac{1}{2}", r"\frac{2}{1}")


def test_ids_and_strings_both_accepted():
    assert to_tokens([5, 6, 7]) == [5, 6, 7]
    assert normalized_edit_distance([5, 6, 7], [5, 6, 8]) == pytest.approx(1 / 3)


# ---- aggregation -------------------------------------------------------------
def test_score_pair_fields():
    s = score_pair("x+y=2", "x+y=3")
    assert s["ned"] == pytest.approx(0.2)
    assert s["exact"] == 0.0
    assert s["gt_len"] == 5


def test_summarize_mean_and_exact_rate():
    scored = [score_pair("a", "a"), score_pair("a", "b"), score_pair("ab", "ab"), score_pair("a", "b")]
    s = summarize(scored)
    assert s["n"] == 4
    assert s["ned"] == pytest.approx(0.5)
    assert s["exact_match"] == pytest.approx(0.5)


def test_summarize_empty_is_nan_not_crash():
    s = summarize([])
    assert s["n"] == 0 and math.isnan(s["ned"]) and math.isnan(s["exact_match"])


def test_length_bucket():
    assert length_bucket(1) == "1-10"
    assert length_bucket(10) == "1-10"
    assert length_bucket(11) == "11-20"
    assert length_bucket(40) == "21-40"
    assert length_bucket(41) == ">40"


def test_breakdown_by_field():
    rows = [
        {"prediction": "a", "ground_truth": "a", "lighting": "bright", "writer_id": "w1"},
        {"prediction": "a", "ground_truth": "b", "lighting": "bright", "writer_id": "w2"},
        {"prediction": "x", "ground_truth": "x", "lighting": "dim", "writer_id": "w1"},
    ]
    scored = score_rows(rows)
    by_light = breakdown(scored, "lighting")
    assert list(by_light) == ["bright", "dim"]
    assert by_light["bright"]["n"] == 2
    assert by_light["bright"]["ned"] == pytest.approx(0.5)
    assert by_light["dim"]["exact_match"] == 1.0
    assert breakdown(scored, "writer_id")["w1"]["n"] == 2
    assert breakdown(scored, "length_bucket") == {"1-10": summarize(scored)}


def test_score_rows_does_not_mutate_input():
    row = {"prediction": "a", "ground_truth": "b"}
    score_rows([row])
    assert row == {"prediction": "a", "ground_truth": "b"}


# ---- end-to-end helper -------------------------------------------------------
def test_evaluate_strings_and_length_mismatch():
    r = evaluate(["a", "b"], ["a", "c"])
    assert r["n"] == 2 and r["exact_match"] == 0.5 and r["ned"] == 0.5
    with pytest.raises(ValueError):
        evaluate(["a"], ["a", "b"])


def test_evaluate_decodes_ids_with_tokenizer():
    tok = LatexTokenizer().fit([r"x+y=2", r"x+y=3"])
    gt = tok.encode("x+y=2")                      # <sos> ... <eos>
    pred = tok.encode("x+y=3") + [PAD_ID, PAD_ID]  # padded, as model.predict returns
    assert gt[0] == SOS_ID and gt[-1] == EOS_ID
    r = evaluate([pred], [gt], tokenizer=tok)
    assert r["ned"] == pytest.approx(0.2)
    assert r["exact_match"] == 0.0
    assert evaluate([gt], [gt], tokenizer=tok)["exact_match"] == 1.0
