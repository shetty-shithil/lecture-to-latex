"""Build the annotation index and stratified training subsets (labels only, no rendering).

Usage:
    python scripts/build_subsets.py --human 10000 --synthetic 30000 [--seed 0]
                                    [--exclude-labels data/test_labels.txt]

Writes to data/processed/: index_<split>.jsonl (cache), subset_<split>_<n>_seed<s>.json
(list of sample ids) and coverage_<split>_<n>.md. ``--exclude-labels`` is a text file with
one normalized LaTeX label per line (the frozen test expressions); matching training
labels are removed before sampling.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.coverage import coverage_report, to_markdown  # noqa: E402
from src.data.index import get_index  # noqa: E402
from src.data.sampler import select_subset  # noqa: E402

MW = ROOT / "data" / "raw" / "mathwriting" / "mathwriting-2024"
OUT = ROOT / "data" / "processed"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--human", type=int, default=10000)
    p.add_argument("--synthetic", type=int, default=30000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-labels", type=Path)
    a = p.parse_args()
    exclude = set()
    if a.exclude_labels:
        exclude = {l.strip() for l in a.exclude_labels.read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"Excluding {len(exclude)} test labels")
    for split, n in (("train", a.human), ("synthetic", a.synthetic)):
        records = get_index(MW, split, OUT)
        print(f"{split}: {len(records):,} indexed")
        removed = sum(r["label"] in exclude for r in records)
        sub = select_subset(records, n, seed=a.seed, exclude_labels=exclude)
        ids_path = OUT / f"subset_{split}_{len(sub)}_seed{a.seed}.json"
        ids_path.write_text(json.dumps([r["id"] for r in sub]))
        md = to_markdown(coverage_report(sub, records), f"{split}: {len(sub):,} selected (seed {a.seed})")
        (OUT / f"coverage_{split}_{len(sub)}.md").write_text(md, encoding="utf-8")
        print(f"  selected {len(sub):,} (removed {removed} excluded labels from pool) -> {ids_path.name}")
        print(md)


if __name__ == "__main__":
    main()
