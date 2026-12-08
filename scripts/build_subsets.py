"""Build the annotation index and stratified training subsets (labels only, no rendering).

Usage:
    python scripts/build_subsets.py --human 10000 --synthetic 30000 --valid 1000 [--seed 0]
                                    [--exclude-labels data/test_labels.txt]

Writes to data/processed/: index_<split>.jsonl (cache), subset_<split>_<n>_seed<s>.json
(list of sample ids) and coverage_<split>_<n>.md. ``--exclude-labels`` is a text file with
one normalized LaTeX label per line (the frozen test expressions, e.g.
src/evaluation/test_set/test_labels.txt). Training labels whose token sequence matches a test
label are removed before sampling, the final subset is re-checked, and what was removed is
written to data/processed/leakage_<split>.json. Without the flag NO leakage filtering happens
(a warning is printed): always pass it for subsets used in reported experiments.

Several files can be given (``.txt`` labels or ``.csv`` with a ``ground_truth`` column), e.g. the frozen
test list and the dev expressions. ``--only train`` builds just the human subset; ``--keep`` makes it
contain every id of an earlier subset file, so a larger subset extends a smaller one:

    python scripts/build_subsets.py --human 50000 --only train --seed 0 \\
        --exclude-labels src/evaluation/test_set/test_labels.txt dev_expressions.csv \\
        --keep data/processed/subset_train_10000_seed0.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.coverage import coverage_report, to_markdown  # noqa: E402
from src.data.index import get_index  # noqa: E402
from src.data.leakage import assert_no_leakage, filter_records, load_exclude_labels, write_report  # noqa: E402
from src.data.sampler import select_subset  # noqa: E402

MW = ROOT / "data" / "raw" / "mathwriting" / "mathwriting-2024"
OUT = ROOT / "data" / "processed"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--human", type=int, default=10000)
    p.add_argument("--synthetic", type=int, default=30000)
    p.add_argument("--valid", type=int, default=1000, help="size of the validation subset (valid/ split)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-labels", type=Path, nargs="+")
    p.add_argument("--only", choices=["train", "synthetic", "valid"], help="build just this split")
    p.add_argument("--keep", type=Path, help="subset json whose ids must all be in the new human subset")
    a = p.parse_args()
    tests = []
    if a.exclude_labels:
        tests = load_exclude_labels(a.exclude_labels)
        print(f"Leakage filter on: {len(tests)} labels from {len(a.exclude_labels)} file(s)")
    else:
        print("WARNING: no --exclude-labels given, subsets are NOT filtered against the test set")
    for split, n in (("train", a.human), ("synthetic", a.synthetic), ("valid", a.valid)):
        if a.only and split != a.only:
            continue
        keep = json.loads(a.keep.read_text()) if (a.keep and split == "train") else None
        records = get_index(MW, split, OUT)
        print(f"{split}: {len(records):,} indexed")
        pool, removed = (filter_records(records, tests) if tests else (records, []))
        if tests:
            write_report(OUT / f"leakage_{split}.json", split, removed, len(records), len(tests))
        sub = select_subset(pool, n, seed=a.seed, keep_ids=keep)
        if tests:
            assert_no_leakage(sub, tests)
        ids_path = OUT / f"subset_{split}_{len(sub)}_seed{a.seed}.json"
        ids_path.write_text(json.dumps([r["id"] for r in sub]))
        md = to_markdown(coverage_report(sub, records), f"{split}: {len(sub):,} selected (seed {a.seed})")
        (OUT / f"coverage_{split}_{len(sub)}.md").write_text(md, encoding="utf-8")
        print(f"  selected {len(sub):,} (removed {len(removed)} matching records from the pool) -> {ids_path.name}")
        print(md)


if __name__ == "__main__":
    main()
