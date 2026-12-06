import copy

import pytest

from src.evaluation import frozen_list as ts

TOK = ts.load_tokenizer()


@pytest.fixture(scope="module")
def rows():
    return ts.load_expressions()


def test_frozen_list_has_200_balanced_valid_expressions(rows):
    assert len(rows) == 200
    assert ts.check_expressions(rows, TOK) == []
    per_writer = {w: sum(r["assigned_writer"] == w for r in rows) for w in ts.WRITERS}
    assert set(per_writer.values()) == {50}
    assert {r["expression_type"] for r in rows} == set(ts.EXPRESSION_TYPES)


def test_frozen_list_unchanged_since_freeze():
    """Fails if test_expressions.csv was edited without re-running `freeze` (team decision)."""
    assert ts.verify_frozen()


def test_no_label_becomes_unk(rows):
    for r in rows:
        ids = TOK.encode(r["ground_truth"])
        assert 3 not in ids, r["ground_truth"]


def test_check_expressions_catches_problems(rows):
    bad = copy.deepcopy(rows[:3])
    bad[0]["ground_truth"] = r"\left(x\right)"      # \left/\right
    bad[1]["ground_truth"] = r"\frac{1}{2"          # braces
    bad[2]["ground_truth"] = r"\zzzunknown"         # not in vocab
    text = "\n".join(ts.check_expressions(bad, TOK))
    assert "\\left" in text
    assert "unbalanced braces" in text
    assert "not in vocabulary" in text


def test_check_expressions_catches_duplicates_and_non_canonical(rows):
    bad = copy.deepcopy(rows[:2])
    bad[1]["ground_truth"] = bad[0]["ground_truth"]
    assert any("duplicate label" in p for p in ts.check_expressions(bad, TOK))
    spaced = copy.deepcopy(rows[:1])
    spaced[0]["ground_truth"] = "3 x + 7 = 22"
    assert any("normalized form" in p for p in ts.check_expressions(spaced, TOK))


def test_normalize_label_is_idempotent_and_ignores_spacing():
    assert ts.normalize_label(r"\alpha  x + 1") == ts.normalize_label(r"\alpha x+1")
    once = ts.normalize_label(r"\frac{ 1 }{ 2 }")
    assert ts.normalize_label(once) == once


def test_labels_hash_changes_with_content(rows):
    changed = copy.deepcopy(rows)
    changed[0]["ground_truth"] += "1"
    assert ts.labels_hash(changed) != ts.labels_hash(rows)


def test_verification_sheet_never_self_verifies(rows):
    sheet = ts.make_verification_sheet(rows)
    assert len(sheet) == 200
    assert all(s["verifier"] != s["writer"] for s in sheet)
    assert {s["verifier"] for s in sheet if s["writer"] == "W4"} == {"W1"}
    problems = ts.check_verification(sheet)
    assert len(problems) == 200 and all("not verified yet" in p for p in problems)
    for s in sheet:
        s["verified"] = "yes"
    assert ts.check_verification(sheet) == []


def _manifest_row(expr, i, **kw):
    row = {"image_id": f"{expr['assigned_writer']}_{i:03d}", "writer_id": expr["assigned_writer"],
           "expression_type": expr["expression_type"], "lighting": "normal",
           "camera_angle": "top_down", "ground_truth": expr["ground_truth"]}
    row.update(kw)
    return row


def test_manifest_check_full_and_partial(rows):
    full = [_manifest_row(e, i) for i, e in enumerate(rows)]
    assert ts.check_manifest(full, rows, TOK) == []
    partial = full[:198]
    problems = ts.check_manifest(partial, rows, TOK)
    assert len(problems) == 2 and all("no photo in the manifest yet" in p for p in problems)


def test_manifest_check_catches_bad_rows(rows):
    full = [_manifest_row(e, i) for i, e in enumerate(rows[:3])]
    full[0]["writer_id"] = "W9"
    full[1]["ground_truth"] = "x+y"                 # not on the frozen list
    full[2]["lighting"] = ""
    full.append(dict(full[2]))                      # duplicate image_id
    text = "\n".join(ts.check_manifest(full, rows[:3], TOK))
    assert "bad writer_id" in text
    assert "not on the frozen list" in text
    assert "empty lighting" in text
    assert "duplicate image_id" in text


def test_manifest_check_missing_columns_and_files(rows, tmp_path):
    assert "missing columns" in ts.check_manifest([{"image_id": "a"}], rows, TOK)[0]
    one = [_manifest_row(rows[0], 0)]
    problems = ts.check_manifest(one, rows[:1], TOK, photos_dir=tmp_path)
    assert any("no image file" in p for p in problems)
    (tmp_path / "W1_000.jpg").write_bytes(b"x")
    assert ts.check_manifest(one, rows[:1], TOK, photos_dir=tmp_path) == []


def test_export_labels_matches_list(rows):
    labels = ts.export_labels(rows)
    assert len(labels) == 200 and labels[0] == rows[0]["ground_truth"]


def test_starter_manifest_one_row_per_expression(rows):
    full = ts.make_starter_manifest(rows)
    assert len(full) == 200
    assert [r["image_id"] for r in full] == [r["expression_id"] for r in rows]
    assert list(full[0]) == ts.MANIFEST_COLUMNS
    mine = ts.make_starter_manifest(rows, "W4")
    assert len(mine) == 50 and {r["writer_id"] for r in mine} == {"W4"}
    # empty lighting/angle are reported until the photographer fills them in
    problems = ts.check_manifest(full, rows, TOK)
    assert problems and all("empty" in p for p in problems)
    for r in full:
        r["lighting"], r["camera_angle"] = "normal", "top_down"
    assert ts.check_manifest(full, rows, TOK) == []


def test_make_manifest_cli_refuses_to_overwrite(tmp_path):
    out = tmp_path / "m.csv"
    assert ts.main(["make-manifest", "--writer", "W4", "--out", str(out)]) == 0
    out.write_text(out.read_text().replace("E004,W4", "E004,W4"))  # file exists now
    assert ts.main(["make-manifest", "--out", str(out)]) == 1      # would erase edits
    assert ts.main(["make-manifest", "--out", str(out), "--force"]) == 0
    assert len(ts.read_csv(out)) == 200
