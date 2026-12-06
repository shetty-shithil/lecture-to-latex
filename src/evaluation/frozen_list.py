"""The frozen test-expression list and the phone-photo manifest.

Files (all in ``src/evaluation/test_set/``):

- ``test_expressions.csv``   the ~200 expressions the team photographs
                             (``expression_id, assigned_writer, expression_type, ground_truth``)
- ``FROZEN.txt``             count and SHA-256 of that list; changes are caught by a test
- ``verification_sheet.csv`` second-person label check (``expression_id, writer, verifier, verified, notes``)

The photo manifest itself (``data/test_photos/manifest.csv``) is local and git-ignored.
Its columns are exactly: ``image_id, writer_id, expression_type, lighting, camera_angle, ground_truth``.

Command line::

    python -m src.evaluation.frozen_list check                  # validate the list
    python -m src.evaluation.frozen_list freeze                 # (re)write FROZEN.txt
    python -m src.evaluation.frozen_list verify-frozen          # list unchanged since freeze?
    python -m src.evaluation.frozen_list manifest data/test_photos/manifest.csv
    python -m src.evaluation.frozen_list labels                 # one normalized label per line (for the leakage filter)
    python -m src.evaluation.frozen_list make-manifest [--writer W4]   # starter data/test_photos/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.data.tokenizer import LatexTokenizer

TEST_SET_DIR = Path(__file__).parent / "test_set"
EXPRESSIONS_CSV = TEST_SET_DIR / "test_expressions.csv"
FROZEN_FILE = TEST_SET_DIR / "FROZEN.txt"
VERIFICATION_CSV = TEST_SET_DIR / "verification_sheet.csv"
VOCAB_PATH = Path(__file__).resolve().parents[2] / "configs" / "vocab.json"

EXPRESSION_COLUMNS = ["expression_id", "assigned_writer", "expression_type", "ground_truth"]
MANIFEST_COLUMNS = ["image_id", "writer_id", "expression_type", "lighting", "camera_angle", "ground_truth"]
VERIFICATION_COLUMNS = ["expression_id", "writer", "verifier", "verified", "notes"]
WRITERS = ("W1", "W2", "W3", "W4")  # W1..W4 = Person 1..4
EXPRESSION_TYPES = ("linear", "script", "fraction", "nested_fraction", "sqrt",
                    "integral", "sum_limit", "matrix_bracket", "symbols")


def normalize_label(label: str) -> str:
    """Canonical text form of a label: tokenize and re-join with MathWriting spacing.
    Two labels with the same normalized form have the same tokens."""
    return LatexTokenizer.detokenize(LatexTokenizer.tokenize(label))


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_expressions(path: Path = EXPRESSIONS_CSV) -> List[Dict[str, str]]:
    return read_csv(Path(path))


def load_tokenizer(path: Path = VOCAB_PATH) -> LatexTokenizer:
    return LatexTokenizer.load(path)


def _label_problems(label: str, tokenizer: LatexTokenizer) -> List[str]:
    """Problems with one ground-truth label (empty, unknown tokens, braces, \\left/\\right)."""
    if not label.strip():
        return ["empty label"]
    problems = []
    tokens = LatexTokenizer.tokenize(label)
    unk = sorted({t for t in tokens if t not in tokenizer.token_to_id})
    if unk:
        problems.append("tokens not in vocabulary (would become <unk>): " + " ".join(unk))
    if tokens.count("{") != tokens.count("}"):
        problems.append("unbalanced braces")
    if "\\left" in tokens or "\\right" in tokens:
        problems.append("uses \\left/\\right (MathWriting labels do not)")
    if label != normalize_label(label):
        problems.append(f"not in normalized form (expected {normalize_label(label)!r})")
    return problems


def check_expressions(rows: Sequence[Dict[str, str]],
                      tokenizer: Optional[LatexTokenizer] = None) -> List[str]:
    """Validate the frozen-list rows. Returns a list of problems (empty = fine)."""
    tokenizer = tokenizer or load_tokenizer()
    problems: List[str] = []
    ids, labels = Counter(), Counter()
    for r in rows:
        eid = r.get("expression_id", "?")
        ids[eid] += 1
        labels[normalize_label(r.get("ground_truth", ""))] += 1
        if r.get("assigned_writer") not in WRITERS:
            problems.append(f"{eid}: bad assigned_writer {r.get('assigned_writer')!r}")
        if r.get("expression_type") not in EXPRESSION_TYPES:
            problems.append(f"{eid}: bad expression_type {r.get('expression_type')!r}")
        problems += [f"{eid}: {p}" for p in _label_problems(r.get("ground_truth", ""), tokenizer)]
    problems += [f"duplicate expression_id {k}" for k, c in ids.items() if c > 1]
    problems += [f"duplicate label {k!r}" for k, c in labels.items() if c > 1]
    return problems


def labels_hash(rows: Sequence[Dict[str, str]]) -> str:
    """SHA-256 over ``id<TAB>label`` lines, in file order."""
    text = "\n".join(f"{r['expression_id']}\t{r['ground_truth']}" for r in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def freeze(path: Path = EXPRESSIONS_CSV, frozen_file: Path = FROZEN_FILE) -> str:
    """Record the list's size and hash. Run only once the team signs off on the list."""
    rows = load_expressions(path)
    problems = check_expressions(rows)
    if problems:
        raise ValueError("cannot freeze, list has problems:\n" + "\n".join(problems))
    digest = labels_hash(rows)
    frozen_file.write_text(f"count: {len(rows)}\nsha256: {digest}\n", encoding="utf-8")
    return digest


def verify_frozen(path: Path = EXPRESSIONS_CSV, frozen_file: Path = FROZEN_FILE) -> bool:
    """True iff the list still matches the hash recorded by ``freeze``."""
    recorded = dict(line.split(": ", 1) for line in frozen_file.read_text().splitlines() if ": " in line)
    rows = load_expressions(path)
    return recorded.get("sha256") == labels_hash(rows) and int(recorded.get("count", -1)) == len(rows)


def export_labels(rows: Optional[Sequence[Dict[str, str]]] = None) -> List[str]:
    """Normalized labels (one per expression) for the leakage filter."""
    rows = load_expressions() if rows is None else rows
    return [normalize_label(r["ground_truth"]) for r in rows]


def make_verification_sheet(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """One line per expression; the verifier is the next writer (W1 -> W2 ... W4 -> W1),
    so nobody checks their own labels."""
    sheet = []
    for r in rows:
        w = r["assigned_writer"]
        verifier = WRITERS[(WRITERS.index(w) + 1) % len(WRITERS)]
        sheet.append({"expression_id": r["expression_id"], "writer": w,
                      "verifier": verifier, "verified": "", "notes": ""})
    return sheet


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        w.writerows(rows)


def make_starter_manifest(rows: Sequence[Dict[str, str]], writer: Optional[str] = None) -> List[Dict[str, str]]:
    """One manifest row per expression (optionally only one writer's), ready to fill in.

    ``image_id`` is the expression id, so the photo of E017 is ``E017.jpg``. ``lighting`` and
    ``camera_angle`` are left empty for the photographer; the manifest check reports them
    until they are filled in."""
    return [{"image_id": r["expression_id"], "writer_id": r["assigned_writer"],
             "expression_type": r["expression_type"], "lighting": "", "camera_angle": "",
             "ground_truth": r["ground_truth"]}
            for r in rows if writer is None or r["assigned_writer"] == writer]


def check_verification(sheet: Sequence[Dict[str, str]]) -> List[str]:
    """Problems with the verification sheet; unverified rows are reported as pending."""
    problems = []
    for r in sheet:
        if r["verifier"] == r["writer"]:
            problems.append(f"{r['expression_id']}: verifier is the writer")
        if r["verified"].strip().lower() not in ("yes", "y", "true", "1"):
            problems.append(f"{r['expression_id']}: not verified yet")
    return problems


def check_manifest(rows: Sequence[Dict[str, str]],
                   expressions: Optional[Sequence[Dict[str, str]]] = None,
                   tokenizer: Optional[LatexTokenizer] = None,
                   photos_dir: Optional[Path] = None) -> List[str]:
    """Validate the photo manifest. Checks columns, unique ids, labels (no ``<unk>``),
    that each label is on the frozen list, and (optionally) that image files exist.
    Also reports frozen expressions that have no photo yet."""
    tokenizer = tokenizer or load_tokenizer()
    expressions = load_expressions() if expressions is None else expressions
    frozen_labels = {normalize_label(e["ground_truth"]) for e in expressions}
    problems: List[str] = []
    if not rows:
        return ["manifest is empty"]
    missing_cols = [c for c in MANIFEST_COLUMNS if c not in rows[0]]
    if missing_cols:
        return [f"missing columns: {missing_cols}"]
    seen_ids = Counter(r["image_id"] for r in rows)
    problems += [f"duplicate image_id {k}" for k, c in seen_ids.items() if c > 1]
    covered = set()
    for r in rows:
        iid = r["image_id"]
        if r["writer_id"] not in WRITERS:
            problems.append(f"{iid}: bad writer_id {r['writer_id']!r}")
        if r["expression_type"] not in EXPRESSION_TYPES:
            problems.append(f"{iid}: bad expression_type {r['expression_type']!r}")
        for col in ("lighting", "camera_angle"):
            if not r[col].strip():
                problems.append(f"{iid}: empty {col}")
        problems += [f"{iid}: {p}" for p in _label_problems(r["ground_truth"], tokenizer)]
        label = normalize_label(r["ground_truth"])
        if label not in frozen_labels:
            problems.append(f"{iid}: label is not on the frozen list")
        covered.add(label)
        if photos_dir is not None and not (Path(photos_dir) / iid).exists() \
                and not list(Path(photos_dir).glob(f"{iid}.*")):
            problems.append(f"{iid}: no image file in {photos_dir}")
    for e in expressions:
        if normalize_label(e["ground_truth"]) not in covered:
            problems.append(f"{e['expression_id']}: no photo in the manifest yet")
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "freeze", "verify-frozen", "manifest", "labels", "verification-sheet",
                                           "make-manifest"])
    ap.add_argument("path", nargs="?", help="manifest CSV (for 'manifest')")
    ap.add_argument("--writer", choices=WRITERS, help="only this writer's rows (for 'make-manifest')")
    ap.add_argument("--out", default="data/test_photos/manifest.csv", help="output file (for 'make-manifest')")
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    ap.add_argument("--photos-dir", help="folder with the image files (for 'manifest')")
    args = ap.parse_args(argv)

    if args.command == "check":
        rows = load_expressions()
        problems = check_expressions(rows)
        types = Counter(r["expression_type"] for r in rows)
        print(f"{len(rows)} expressions; per writer {dict(Counter(r['assigned_writer'] for r in rows))}")
        print(f"per type {dict(types)}")
        print("\n".join(problems) if problems else "no problems")
        return 1 if problems else 0
    if args.command == "freeze":
        print("frozen, sha256", freeze())
        return 0
    if args.command == "verify-frozen":
        ok = verify_frozen()
        print("unchanged since freeze" if ok else "CHANGED since freeze")
        return 0 if ok else 1
    if args.command == "labels":
        print("\n".join(export_labels()))
        return 0
    if args.command == "verification-sheet":
        write_csv(VERIFICATION_CSV, VERIFICATION_COLUMNS, make_verification_sheet(load_expressions()))
        print("wrote", VERIFICATION_CSV)
        return 0
    if args.command == "make-manifest":
        out = Path(args.out)
        if out.exists() and not args.force:
            print(f"{out} already exists; use --force to overwrite (this would erase filled-in values)")
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = make_starter_manifest(load_expressions(), args.writer)
        write_csv(out, MANIFEST_COLUMNS, rows)
        print(f"wrote {len(rows)} rows to {out}")
        return 0
    if not args.path:
        ap.error("manifest needs a path")
    problems = check_manifest(read_csv(Path(args.path)), photos_dir=args.photos_dir)
    print("\n".join(problems) if problems else "manifest OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
