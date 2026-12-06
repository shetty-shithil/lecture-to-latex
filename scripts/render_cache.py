"""Render and cache the images for a selected subset (see scripts/build_subsets.py).

Usage:
    python scripts/render_cache.py train 10000 [--seed 0] [--workers N]
    python scripts/render_cache.py synthetic 30000
    python scripts/render_cache.py valid 1000
PNGs go to data/processed/rendered/<split>/h128_w1024/ (git-ignored; upload this folder to Drive).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import MathWritingDataset  # noqa: E402
from src.data.index import load_index  # noqa: E402
from src.data.tokenizer import LatexTokenizer  # noqa: E402

MW = ROOT / "data" / "raw" / "mathwriting" / "mathwriting-2024"
OUT = ROOT / "data" / "processed"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "synthetic", "valid"])
    p.add_argument("n", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int)
    a = p.parse_args()
    ids = set(json.loads((OUT / f"subset_{a.split}_{a.n}_seed{a.seed}.json").read_text()))
    records = [r for r in load_index(OUT / f"index_{a.split}.jsonl") if r["id"] in ids]
    ds = MathWritingDataset(records, MW / a.split, LatexTokenizer.load(ROOT / "configs" / "vocab.json"),
                            OUT / "rendered")
    t = time.time()
    failed = ds.prepare(a.workers)
    size = sum(f.stat().st_size for f in ds.cache_dir.glob("*.png")) / 1e6
    print(f"{a.split}: {len(ds):,} images ready in {time.time() - t:.0f}s, {size:.0f} MB at {ds.cache_dir}")
    if failed:
        print(f"{len(failed)} failed:", dict(list(failed.items())[:5]))


if __name__ == "__main__":
    main()
