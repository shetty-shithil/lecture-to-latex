import csv

import pytest

from src.evaluation import significance as sg


def test_mcnemar_exact_known_values():
    # 10 vs 0 discordant: p = 2 * 0.5**10
    a = [True] * 10 + [True] * 5
    b = [False] * 10 + [True] * 5
    r = sg.mcnemar_exact(a, b)
    assert (r["only_a_right"], r["only_b_right"], r["both_right"]) == (10, 0, 5)
    assert r["p"] == pytest.approx(2 * 0.5 ** 10)
    # an even split is not significant, and no discordant photos gives p = 1
    assert sg.mcnemar_exact([True, False] * 5, [False, True] * 5)["p"] == 1.0
    assert sg.mcnemar_exact([True, False], [True, False])["p"] == 1.0


def test_paired_bootstrap_interval_contains_mean_and_excludes_zero_for_clear_gap():
    diff = [-0.2] * 100
    r = sg.paired_bootstrap(diff, n_boot=500)
    assert r["mean"] == pytest.approx(-0.2) and r["ci_high"] < 0
    noisy = [0.1, -0.1] * 50
    r = sg.paired_bootstrap(noisy, n_boot=500)
    assert r["ci_low"] < 0 < r["ci_high"]


def test_wilcoxon_handles_no_difference():
    assert sg.wilcoxon_p([0.0] * 20) == 1.0
    assert sg.wilcoxon_p([0.1] * 30) < 0.01


def test_holm_matches_hand_calculation():
    adj = sg.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert all(0 <= p <= 1 for p in sg.holm([0.5, 0.9, 1.0]))


def _write_scored(results, name, exact, ned, prefix="t_"):
    path = results / "predictions"
    path.mkdir(parents=True, exist_ok=True)
    with open(path / f"{prefix}{name}_scored.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "exact", "ned"])
        for i, (e, n) in enumerate(zip(exact, ned)):
            w.writerow([f"E{i:03d}", e, n])


def test_report_end_to_end(tmp_path):
    n = 60
    _write_scored(tmp_path, "good", [1.0] * 50 + [0.0] * 10, [0.0] * 50 + [0.3] * 10)
    _write_scored(tmp_path, "bad", [1.0] * 20 + [0.0] * 40, [0.0] * 20 + [0.5] * 40)
    pairs = [("good", "bad", "good vs bad"), ("good", "good", "same model")]
    rep = sg.build_report(tmp_path, "t_", pairs)
    assert rep["models"]["good"]["n"] == n
    first, same = rep["comparisons"]
    assert first["exact"]["only_a_right"] == 30 and first["exact"]["p_holm"] < 0.05
    assert first["ned_difference"]["ci_high"] < 0
    assert same["exact"]["p"] == 1.0 and same["ned_difference"]["wilcoxon_p"] == 1.0
    assert "good vs bad" in sg.format_markdown(rep)
    assert sg.main(["--results", str(tmp_path), "--prefix", "t_", "--pairs", "good:bad"]) == 0
    assert (tmp_path / "significance.json").exists() and (tmp_path / "significance.md").exists()


def test_compare_rejects_different_photo_sets():
    a = {"E1": {"exact": 1.0, "ned": 0.0}}
    b = {"E2": {"exact": 1.0, "ned": 0.0}}
    with pytest.raises(ValueError, match="same photos"):
        sg.compare(a, b)
