"""Pack / unpack the training data for upload to Drive and use on Colab.

Pack (on the machine that has the rendered cache):
    python scripts/pack_data.py pack --human 50000 --exclude-labels src/evaluation/test_set/test_labels.txt dev_expressions.csv
    -> data/export/lecture_to_latex_data_h50000_s30000_v1000_seed0.tar.gz

Unpack (e.g. in a Colab cell, onto the fast local disk):
    python scripts/pack_data.py unpack <archive> /content/ltl_data
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.pack import ROOT_DIR, pack_data, unpack_data  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--human", type=int, default=10000)
    a.add_argument("--synthetic", type=int, default=30000)
    a.add_argument("--valid", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--exclude-labels", nargs="+", help="test_labels.txt and/or dev_expressions.csv: every packed record is re-checked against them")
    a.add_argument("--out", type=Path)
    b = sub.add_parser("unpack")
    b.add_argument("archive", type=Path)
    b.add_argument("dest", type=Path)
    args = p.parse_args()

    if args.cmd == "pack":
        out = args.out or ROOT / "data" / "export" / (
            f"lecture_to_latex_data_h{args.human}_s{args.synthetic}_v{args.valid}_seed{args.seed}.tar.gz")
        if not args.exclude_labels:
            print("WARNING: no --exclude-labels, leakage is NOT re-checked while packing")
        m = pack_data(ROOT / "data" / "processed", out,
                      [("train", args.human), ("synthetic", args.synthetic), ("valid", args.valid)],
                      ROOT / "configs" / "vocab.json", seed=args.seed, test_labels_path=args.exclude_labels)
        for split, info in m["splits"].items():
            print(f"  {split}: {info['n']:,} samples ({info['subset_file']})")
        print(f"vocab size {m['vocab']['size']}; leakage checked against: {m['leakage_checked_against']}")
        print(f"wrote {m['archive']['path']} ({m['archive']['mb']} MB)")
    else:
        m = unpack_data(args.archive, args.dest)
        base = args.dest / ROOT_DIR
        counts = ", ".join(f"{k}: {v['n']}" for k, v in m["splits"].items())
        print(f"unpacked {counts} to {base}")
        print(f"  processed_dir = {base / 'processed'}\n  vocab_path    = {base / 'configs' / 'vocab.json'}")


if __name__ == "__main__":
    main()
