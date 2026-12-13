import csv
import json

import pytest

from src.evaluation import error_analysis as ea
from src.evaluation.evaluate import (evaluate_model, format_type_table, join_predictions, main,
                                     type_table, write_report)
from src.evaluation.normalize import normalize_external_latex as norm
from src.evaluation.qwen_baseline import PROMPT, find_image, run_baseline


def _small_photo():
    """Tiny stand-in photo: grey paper with a few dark strokes (self-contained on purpose, so this
    file never imports from another test module)."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (400, 200), 215)
    d = ImageDraw.Draw(img)
    d.line([(120, 90), (200, 90)], fill=20, width=4)
    d.line([(160, 60), (160, 130)], fill=20, width=4)
    return img


def manifest():
    return [
        {"image_id": "a", "writer_id": "W1", "expression_type": "fraction", "lighting": "bright",
         "camera_angle": "top_down", "ground_truth": r"\frac{1}{2}"},
        {"image_id": "b", "writer_id": "W2", "expression_type": "script", "lighting": "dim",
         "camera_angle": "top_down", "ground_truth": r"x^{2}+1"},
        {"image_id": "c", "writer_id": "W2", "expression_type": "script", "lighting": "bright",
         "camera_angle": "slight_angle", "ground_truth": r"a_{n}"},
    ]


def preds(a=r"\frac{1}{2}", b=r"x^{2}+7", c=r"a_{n}"):
    return [{"image_id": "a", "prediction": a}, {"image_id": "b", "prediction": b},
            {"image_id": "c", "prediction": c}]


# ------------------------------------------------------------------ evaluate.py
def test_evaluate_model_scores_and_breakdowns():
    rep = evaluate_model(manifest(), preds(), "m")
    assert rep["overall"]["n"] == 3
    assert rep["overall"]["exact_match"] == pytest.approx(2 / 3)
    assert rep["overall"]["ned"] == pytest.approx((0 + 1 / 7 + 0) / 3)   # x^{2}+1 vs x^{2}+7: 1 edit, 7 tokens
    assert rep["breakdowns"]["lighting"]["dim"]["exact_match"] == 0.0
    assert rep["breakdowns"]["writer_id"]["W2"]["n"] == 2
    assert set(rep["breakdowns"]) == {"writer_id", "lighting", "camera_angle", "expression_type", "length_bucket"}


def test_type_table_counts_right_and_wrong(tmp_path):
    rep = evaluate_model(manifest(), preds(), "m")      # fraction a right; script b wrong, c right
    table = {r["expression_type"]: r for r in type_table(rep["scored_rows"])}
    assert (table["fraction"]["n"], table["fraction"]["correct"], table["fraction"]["wrong"]) == (1, 1, 0)
    assert (table["script"]["n"], table["script"]["correct"], table["script"]["wrong"]) == (2, 1, 1)
    assert table["script"]["wrong_ids"] == "b" and table["script"]["correct_ids"] == "c"
    assert table["all"]["correct"] == 2 and table["all"]["wrong"] == 1
    assert "script" in format_type_table(list(table.values()))
    paths = write_report(rep, tmp_path)
    rows = list(csv.DictReader(open(paths["by_expression_type"])))
    assert [r["expression_type"] for r in rows] == ["fraction", "script", "all"]


def test_join_rejects_missing_and_unknown_predictions():
    with pytest.raises(ValueError, match="no prediction"):
        join_predictions(manifest(), preds()[:2])
    with pytest.raises(ValueError, match="not in the manifest"):
        join_predictions(manifest(), preds() + [{"image_id": "zzz", "prediction": "x"}])
    rows = join_predictions(manifest(), preds()[:2], allow_missing=True)
    assert rows[2]["prediction"] == ""
    rep = evaluate_model(manifest(), preds()[:2], "m", allow_missing=True)
    assert rep["n_empty_predictions"] == 1
    assert rep["overall"]["n"] == 3  # the missing photo is scored, not dropped


def test_normalize_external_report_has_raw_and_normalized():
    ext = preds(a=r"$\dfrac{1}{2}$", b=r"x^2+1", c=r"a_n")
    rep = evaluate_model(manifest(), ext, "qwen", normalize_external=True)
    assert rep["raw"]["overall"]["exact_match"] == 0.0
    assert rep["normalized"]["overall"]["exact_match"] == 1.0
    assert rep["overall"] == rep["normalized"]["overall"]


def test_write_report_and_cli(tmp_path):
    m, p = tmp_path / "m.csv", tmp_path / "p.csv"
    for path, rows in ((m, manifest()), (p, preds())):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    out = tmp_path / "out"
    assert main(["--manifest", str(m), "--predictions", str(p), "--name", "demo", "--out", str(out)]) == 0
    data = json.loads((out / "metrics" / "demo.json").read_text())
    assert data["overall"]["n"] == 3 and "scored_rows" not in data
    scored = list(csv.DictReader(open(out / "predictions" / "demo_scored.csv")))
    assert len(scored) == 3 and "ned" in scored[0] and "length_bucket" in scored[0]
    paths = write_report(evaluate_model(manifest(), preds(), "again"), out)
    assert paths["metrics"].exists()


# ----------------------------------------------------------------- normalize.py
@pytest.mark.parametrize("raw, expected", [
    (r"$x^2 + y^2$", r"x^{2}+y^{2}"),
    ("```latex\n\\frac{a}{b}\n```", r"\frac{a}{b}"),
    (r"\dfrac{1}{2}", r"\frac{1}{2}"),
    (r"\left( x + 1 \right)", r"(x+1)"),
    (r"a \leq b \geq c \neq d", r"a\le b\ge c\ne d"),
    (r"f \to \infty", r"f\rightarrow\infty"),
    (r"\sin x + \ln y", r"sin x+ln y".replace(" ", "")),
    (r"a\,b\;c\quad d", r"abcd"),
    (r"\text{if } x", r"if x".replace(" ", "")),
    (r"\begin{pmatrix}1&2\\3&4\end{pmatrix}", r"(\begin{matrix}1&2\\ 3&4\end{matrix})"),
    (r"\begin{bmatrix}a\end{bmatrix}", r"[\begin{matrix}a\end{matrix}]"),
    (r"\bar{x}", r"\overline{x}"),
    (r"a_i^2", r"a_{i}^{2}"),
    (r"e^\pi", r"e^{\pi}"),
    (r"(\begin{array}{l}{{u}}\\ {{v}}\end{array})", r"(\begin{matrix}u\\ v\end{matrix})"),
    (r"\begin{array}{c}7\\ 4\\ \hline\end{array}", r"\begin{matrix}7\\ 4\\ \end{matrix}"),
    (r"\operatorname*{lim}_{h\rightarrow0}\frac{f(h)}{h}", r"lim_{h\rightarrow0}\frac{f(h)}{h}"),
    (r"\documentclass{article}\usepackage{amsmath}\begin{document}\begin{equation}A\cup B\end{equation}\end{document}",
     r"A\cup B"),
    (r"\bigtriangledown\psi", r"\nabla\psi"),
    (r"\begin{matrix}{a}{b}&c\end{matrix}", r"\begin{matrix}{a}{b}&c\end{matrix}"),  # only whole-cell braces go
])
def test_normalize_external_rules(raw, expected):
    assert norm(raw) == expected


def test_normalize_does_not_change_meaning_or_native_output():
    for native in (r"\frac{1}{2}", r"x^{2}+1", r"\infty", r"\top", r"(\begin{matrix}1\\ 2\end{matrix})"):
        assert norm(native) == native
    # \to must not eat \top, \inf must not eat \infty
    assert norm(r"\top") == r"\top" and norm(r"\infty") == r"\infty"


# -------------------------------------------------------------- error_analysis.py
def test_align_ops():
    ops = ea.align(["a", "x", "c"], ["a", "b", "c"])
    assert [o[0] for o in ops] == ["match", "sub", "match"]
    kinds = [o[0] for o in ea.align(["a"], ["a", "b"])]
    assert kinds == ["match", "del"]
    kinds = [o[0] for o in ea.align(["a", "b"], ["a"])]
    assert kinds == ["match", "ins"]
    assert ea.align([], []) == []


def test_categorize():
    assert ea.categorize(r"\frac{1}{2}", r"\frac{1}{2}") == "exact"
    assert ea.categorize(r"\frac{1}{2}", r"\frac{1}{3}") == "minor_error"
    assert ea.categorize("a+b", r"\frac{a}{b}") == "structure_error"
    assert ea.categorize("abcd", "wxyz") == "major_error"
    assert ea.categorize("x^{2}", "x_{2}") == "structure_error"  # script direction is structure


def test_invalid_latex():
    assert ea.is_invalid_latex(["{", "a"])
    assert ea.is_invalid_latex(["}", "{"])
    assert not ea.is_invalid_latex(["{", "a", "}"])
    assert not ea.is_invalid_latex(["\\{", "a"])  # escaped brace is a different token


def test_category_table_overall_and_grouped():
    rows = [
        {"prediction": "a", "ground_truth": "a", "lighting": "dim"},
        {"prediction": "a", "ground_truth": "b", "lighting": "dim"},
        {"prediction": "{", "ground_truth": "b", "lighting": "bright"},
    ]
    t = ea.category_table(rows)["all"]
    assert t["n"] == 3 and t["exact"] == 1 and t["invalid_latex"] == 1
    assert sum(t[c] for c in ea.CATEGORIES) == 3
    g = ea.category_table(rows, group_by="lighting")
    assert set(g) == {"bright", "dim"} and g["dim"]["n"] == 2


def test_confusions_counts():
    rows = [{"prediction": "a+c", "ground_truth": "a-c"},
            {"prediction": "a+c", "ground_truth": "a-c"},
            {"prediction": "ac", "ground_truth": "a-c"},
            {"prediction": "a-cc", "ground_truth": "a-c"}]
    c = ea.confusions(rows)
    assert c["substitutions"][0] == (("-", "+"), 2)
    assert c["missed"][0] == (("-", ""), 1)
    assert c["extra"][0] == (("", "c"), 1)


def test_auroc():
    assert ea.auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert ea.auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert ea.auroc([0.5, 0.5], [True, False]) == 0.5
    assert ea.auroc([0.5], [True]) != ea.auroc([0.5], [True])  # NaN


def test_confidence_report():
    items = [
        {"pred_tokens": ["a", "b", "c"], "gt_tokens": ["a", "b", "c"], "probs": [0.95, 0.9, 0.99]},
        {"pred_tokens": ["a", "x", "c"], "gt_tokens": ["a", "b", "c"], "probs": [0.9, 0.3, 0.95]},
    ]
    r = ea.confidence_report(items)
    assert r["n_tokens"] == 6
    assert r["mean_prob_wrong"] == pytest.approx(0.3)
    assert r["mean_prob_correct"] > r["mean_prob_wrong"]
    assert r["auroc_min_prob_vs_exact"] == 1.0
    assert all(0 <= row["accuracy"] <= 1 for row in r["calibration"])
    with pytest.raises(ValueError):
        ea.confidence_report([{"pred_tokens": ["a"], "gt_tokens": ["a"], "probs": []}])


def test_plots_write_png(tmp_path):
    rep = evaluate_model(manifest(), preds(), "m")
    p1 = ea.plot_breakdown(rep["breakdowns"]["lighting"], "ned", tmp_path / "a" / "light.png", "NED by lighting")
    p2 = ea.plot_model_comparison({"ours": rep["overall"], "qwen": rep["overall"]}, tmp_path / "cmp.png")
    cal = ea.confidence_report([{"pred_tokens": ["a"], "gt_tokens": ["a"], "probs": [0.9]}])
    p3 = ea.plot_calibration(cal, tmp_path / "cal.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 1000


# -------------------------------------------------------------- qwen_baseline.py
def test_run_baseline_is_resumable_and_uses_shared_preprocessing(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for iid in ("a", "b", "c"):
        _small_photo().save(photos / f"{iid}.jpg")
    calls = []

    def fake_generate(path, prompt):
        calls.append((path, prompt))
        return "  $x^2$  "

    out = tmp_path / "q.csv"
    n = run_baseline(manifest()[:2], photos, fake_generate, out, tmp_path / "pre")
    assert n == 2 and len(calls) == 2
    assert calls[0][1] == PROMPT and calls[0][0].endswith("a.png")
    assert (tmp_path / "pre" / "a.png").exists()
    # resume: first two are skipped, only the third is run
    n2 = run_baseline(manifest(), photos, fake_generate, out, tmp_path / "pre")
    assert n2 == 1 and len(calls) == 3
    rows = list(csv.DictReader(open(out)))
    assert [r["image_id"] for r in rows] == ["a", "b", "c"]
    assert rows[0]["prediction"] == "$x^2$" and rows[0]["raw_output"] == "  $x^2$  "


def test_run_baseline_can_use_the_original_photo(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    _small_photo().save(photos / "a.jpg")
    seen = []
    run_baseline(manifest()[:1], photos, lambda path, prompt: seen.append(path) or "x",
                 tmp_path / "q.csv", tmp_path / "orig", original_max_side=100)
    from PIL import Image
    assert max(Image.open(seen[0]).size) == 100 and Image.open(seen[0]).mode == "RGB"


def test_find_image(tmp_path):
    (tmp_path / "W1_001.jpg").write_bytes(b"x")
    assert find_image(tmp_path, "W1_001").name == "W1_001.jpg"
    assert find_image(tmp_path, "W1_001.jpg").name == "W1_001.jpg"
    with pytest.raises(FileNotFoundError):
        find_image(tmp_path, "nope")
