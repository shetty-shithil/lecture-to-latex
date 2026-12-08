"""Pack the selected subsets into ONE archive for upload to Drive / Colab, and unpack it.

Why one archive: ~40k small PNGs are slow and unreliable to upload or read one by one from a
mounted Drive. Pack once, upload a single file, unpack onto the runtime's local disk.

Archive layout (mirrors ``data/processed`` so ``processed_dir`` can point at the unpacked folder)::

    lecture_to_latex_data/
        MANIFEST.json
        configs/vocab.json
        processed/index_<split>.jsonl          (only the selected records)
        processed/subset_<split>_<n>_seed<s>.json
        processed/rendered/<split>/h<H>_w<W>/<id>.png
"""
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path
from typing import Optional, Sequence

from .index import load_index
from .leakage import assert_no_leakage, load_exclude_labels
from .tokenizer import LatexTokenizer

ROOT_DIR = "lecture_to_latex_data"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _add_bytes(tar: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(f"{ROOT_DIR}/{arcname}")
    info.size, info.mtime = len(data), int(time.time())
    tar.addfile(info, io.BytesIO(data))


def pack_data(processed_dir, out_path, subsets: Sequence[tuple], vocab_path, seed: int = 0,
              height: int = 128, max_width: int = 1024,
              test_labels_path=None) -> dict:
    """Write the archive and return its manifest.

    ``subsets``: ``[(split, n), ...]`` e.g. ``[("train", 10000), ("synthetic", 30000), ("valid", 1000)]``.
    Raises if a selected image is missing from the cache, or (when ``test_labels_path`` is given)
    if any selected record matches a test label. ``test_labels_path`` may be one path or a list
    (``.txt`` labels or ``.csv`` with a ``ground_truth`` column).
    """
    processed = Path(processed_dir)
    tests = load_exclude_labels(test_labels_path) if test_labels_path else None
    plan, manifest = [], {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed,
                          "render": {"height": height, "max_width": max_width}, "splits": {},
                          "leakage_checked_against": None}
    for split, n in subsets:
        ids_file = processed / f"subset_{split}_{n}_seed{seed}.json"
        if not ids_file.exists():
            raise FileNotFoundError(f"{ids_file} missing; run scripts/build_subsets.py first")
        ids_bytes = ids_file.read_bytes()
        ids = set(json.loads(ids_bytes))
        records = [r for r in load_index(processed / f"index_{split}.jsonl") if r["id"] in ids]
        if len(records) != len(ids):
            raise ValueError(f"{split}: {len(ids) - len(records)} subset ids are not in the index")
        png_dir = processed / "rendered" / split / f"h{height}_w{max_width}"
        missing = [r["id"] for r in records if not (png_dir / f"{r['id']}.png").exists()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} rendered images missing, e.g. {missing[:3]}; "
                                    f"run scripts/render_cache.py {split} {n}")
        if tests is not None:
            assert_no_leakage(records, tests)
        plan.append((split, ids_file.name, ids_bytes, records, png_dir))
        manifest["splits"][split] = {"n": len(records), "subset_file": ids_file.name,
                                     "subset_sha256": _sha256(ids_bytes)}
    if tests is not None:
        manifest["leakage_checked_against"] = f"{len(tests)} test labels"
    vocab_bytes = Path(vocab_path).read_bytes()
    manifest["vocab"] = {"size": LatexTokenizer.load(vocab_path).vocab_size, "sha256": _sha256(vocab_bytes)}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        _add_bytes(tar, "configs/vocab.json", vocab_bytes)
        for split, ids_name, ids_bytes, records, png_dir in plan:
            _add_bytes(tar, f"processed/{ids_name}", ids_bytes)
            index_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
            _add_bytes(tar, f"processed/index_{split}.jsonl", index_bytes)
            for r in records:
                tar.add(png_dir / f"{r['id']}.png",
                        arcname=f"{ROOT_DIR}/processed/rendered/{split}/h{height}_w{max_width}/{r['id']}.png")
        _add_bytes(tar, "MANIFEST.json", json.dumps(manifest, indent=1).encode("utf-8"))
    tmp.replace(out)  # an interrupted pack never leaves a half-written archive under the final name
    manifest["archive"] = {"path": str(out), "mb": round(out.stat().st_size / 1e6, 1)}
    return manifest


def unpack_data(archive, dest) -> dict:
    """Extract into ``dest`` (e.g. ``/content/ltl_data``) and return the manifest.

    Afterwards use ``build_dataset(..., processed_dir=dest/'lecture_to_latex_data'/'processed',
    vocab_path=dest/'lecture_to_latex_data'/'configs'/'vocab.json')``.
    """
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():          # refuse paths that would escape ``dest``
            target = (dest / m.name).resolve()
            if dest != target and dest not in target.parents or m.issym() or m.islnk():
                raise ValueError(f"unsafe path in archive: {m.name}")
        tar.extractall(dest)
    return json.loads((dest / ROOT_DIR / "MANIFEST.json").read_text())
