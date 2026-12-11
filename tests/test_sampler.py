import random

from src.data.coverage import coverage_report, to_markdown
from src.data.index import max_brace_depth, structure_flags
from src.data.sampler import _allocate, length_bucket, primary_structure, select_subset
from src.data.tokenizer import LatexTokenizer

T = LatexTokenizer.tokenize


def test_flags_basic():
    assert structure_flags(T("x+y")) == []
    f = structure_flags(T(r"\int_{0}^{1}\sqrt{x}dx"))
    assert {"integral", "sub", "sup", "sqrt"} <= set(f)
    assert "brackets" in structure_flags(T("(a)"))
    assert "matrix" in structure_flags(T(r"(\begin{matrix}1\end{matrix})"))
    assert "sum" in structure_flags(T(r"\sum_{i}i"))


def test_nested_frac_detection():
    assert "nested_frac" in structure_flags(T(r"\frac{\frac{a}{b}}{c}"))
    assert "nested_frac" in structure_flags(T(r"\frac{a}{\frac{b}{c}}"))
    side_by_side = structure_flags(T(r"\frac{a}{b}+\frac{c}{d}"))
    assert "frac" in side_by_side and "nested_frac" not in side_by_side
    assert "nested_frac" not in structure_flags(T(r"\frac12"))   # malformed: no braces, no crash
    assert "frac" in structure_flags(T(r"\frac{1"))               # unbalanced: no crash


def test_brace_depth():
    assert max_brace_depth(T("x^{a_{b}}")) == 2 and max_brace_depth([]) == 0


def test_buckets_and_primary_structure():
    assert length_bucket(3) == 0 and length_bucket(8) == 1 and length_bucket(500) == 7
    assert primary_structure(["frac", "sup"]) == "frac"
    assert primary_structure(["nested_frac", "frac"]) == "nested_frac"
    assert primary_structure(["sub"]) == "sup_sub" and primary_structure([]) == "plain"


def test_allocate_caps_and_totals():
    a = _allocate({"a": 1000, "b": 10, "c": 2}, 100, 0.7)
    assert sum(a.values()) == 100 and a["c"] <= 2 and a["b"] <= 10 and a["c"] >= 1
    assert sum(_allocate({"a": 3}, 10, 0.7).values()) == 3          # k larger than pool
    # tempering boosts the small stratum compared with proportional allocation
    assert _allocate({"a": 1000, "b": 10}, 100, 0.7)["b"] > 100 * 10 / 1010


def make_records(n=2000, seed=1):
    rng = random.Random(seed)
    pieces = ["x", "y", "1", "2", "+", "=", r"\frac{a}{b}", "x^{2}", r"\sqrt{x}", r"\int f", r"\alpha"]
    recs = []
    for i in range(n):
        label = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 20)))
        toks = T(label)
        recs.append({"id": f"{i:05d}", "split": "train", "label": label,
                     "n_tokens": len(toks), "depth": max_brace_depth(toks), "flags": structure_flags(toks)})
    recs.append({"id": "rare1", "split": "train", "label": r"\sqsubseteq", "n_tokens": 1, "depth": 0, "flags": []})
    return recs


def test_select_size_determinism_and_uniqueness():
    recs = make_records()
    a = select_subset(recs, 300, seed=7)
    b = select_subset(list(reversed(recs)), 300, seed=7)
    assert len(a) == 300 and [r["id"] for r in a] == [r["id"] for r in b]
    assert len({r["id"] for r in a}) == 300
    assert [r["id"] for r in a] != [r["id"] for r in select_subset(recs, 300, seed=8)]
    assert len(select_subset(recs, 10**6)) == len(recs)


def test_exclude_labels_and_rare_token_topup():
    recs = make_records()
    banned = {recs[0]["label"], recs[1]["label"]}
    sub = select_subset(recs, 300, seed=0, exclude_labels=banned)
    assert not any(r["label"] in banned for r in sub)
    assert any(r["id"] == "rare1" for r in sub)   # the only \sqsubseteq must be pulled in


def test_coverage_report_runs():
    recs = make_records()
    sub = select_subset(recs, 300, seed=0)
    rep = coverage_report(sub, recs)
    assert rep["n_subset"] == 300 and rep["tokens"]["missing_from_subset"] == []
    assert 0 <= rep["tokens"]["js_divergence_token_freq_bits"] <= 1
    assert "| frac |" in to_markdown(rep, "test")


# ---------------------------------------------------------------- extending a subset (keep_ids)
import pytest  # noqa: E402


def _pool(n=3000, seed=1):
    rng = random.Random(seed)
    labels = ["x+y", r"\frac{a}{b}", "x^{2}", r"\sqrt{x}", r"\sum_{i}i", "a+b+c+d+e+f+g+h+i+j+k"]
    recs = []
    for i in range(n):
        label = rng.choice(labels) + "+" + "z" * rng.randint(0, 6)
        toks = T(label)
        recs.append({"id": f"r{i:05d}", "label": label, "n_tokens": len(toks), "flags": structure_flags(toks)})
    return recs


def test_keep_ids_are_all_included_and_result_is_deterministic():
    pool = _pool()
    small = [r["id"] for r in select_subset(pool, 300, seed=0)]
    big = select_subset(pool, 1000, seed=0, keep_ids=small)
    big_ids = [r["id"] for r in big]
    assert len(big_ids) == 1000 == len(set(big_ids)) and set(small) <= set(big_ids)
    assert big_ids == [r["id"] for r in select_subset(pool, 1000, seed=0, keep_ids=small)]


def test_no_keep_ids_is_unchanged_behaviour():
    pool = _pool()
    assert select_subset(pool, 400, seed=3) == select_subset(pool, 400, seed=3, keep_ids=[])


def test_keep_ids_errors():
    pool = _pool()
    with pytest.raises(ValueError, match="not in the records"):
        select_subset(pool, 100, keep_ids=["nope"])
    bad = pool[0]["label"]
    with pytest.raises(ValueError, match="leaking"):
        select_subset(pool, 100, exclude_labels={bad}, keep_ids=[pool[0]["id"]])
    with pytest.raises(ValueError, match="exceed"):
        select_subset(pool, 5, keep_ids=[r["id"] for r in pool[:10]])
