import json

import pytest

from src.data.leakage import (assert_no_leakage, filter_records, load_test_labels,
                              token_key, write_report)


def rec(i, label):
    return {"id": str(i), "label": label}


RECORDS = [rec(1, r"\frac{1}{2}"), rec(2, "x+y"), rec(3, r"\alpha x"), rec(4, "x+y+z"), rec(5, "x+y")]


def test_exact_match_removed_and_partition():
    kept, removed = filter_records(RECORDS, ["x+y"])
    assert [r["id"] for r in removed] == ["2", "5"]            # every training copy goes
    assert [r["id"] for r in kept] == ["1", "3", "4"]
    assert len(kept) + len(removed) == len(RECORDS)


def test_spacing_differences_do_not_hide_a_duplicate():
    _, removed = filter_records(RECORDS, [r"\alpha  x", " x + y "])
    assert {r["id"] for r in removed} == {"2", "3", "5"}


def test_near_matches_are_not_removed():
    kept, removed = filter_records(RECORDS, ["x+y+"])          # different sequence: stays
    assert removed == [] and len(kept) == len(RECORDS)
    assert token_key("x+y") != token_key("x+y+z")


def test_empty_test_list():
    kept, removed = filter_records(RECORDS, [])
    assert removed == [] and kept == RECORDS


def test_assert_no_leakage():
    assert_no_leakage(RECORDS, ["unrelated"])
    with pytest.raises(ValueError, match="2 training records"):
        assert_no_leakage(RECORDS, ["x+y"])
    kept, _ = filter_records(RECORDS, ["x+y"])
    assert_no_leakage(kept, ["x+y"])                            # passes after filtering


def test_load_test_labels(tmp_path):
    p = tmp_path / "labels.txt"
    p.write_text("x+y\n\n  \n x + y \n\\frac{a}{b}\n", encoding="utf-8")
    assert load_test_labels(p) == ["x+y", r"\frac{a}{b}"]       # blanks and token-duplicates dropped


def test_write_report(tmp_path):
    out = tmp_path / "r" / "leak.json"
    write_report(out, "train", [rec(2, "x+y")], n_pool=5, n_test=1)
    data = json.loads(out.read_text())
    assert data["removed"] == 1 and data["removed_records"] == [{"id": "2", "label": "x+y"}]


def test_load_exclude_labels_merges_txt_and_csv(tmp_path):
    from src.data.leakage import load_exclude_labels
    (tmp_path / "t.txt").write_text("x+y\n\\alpha\n")
    (tmp_path / "d.csv").write_text("expression_id,ground_truth\nD1,x + y\nD2,\\frac{a}{b}\n")
    out = load_exclude_labels([tmp_path / "t.txt", tmp_path / "d.csv"])
    assert out == ["x+y", r"\alpha", r"\frac{a}{b}"]            # "x + y" is the same token sequence as "x+y"
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="ground_truth"):
        load_exclude_labels(tmp_path / "bad.csv")
