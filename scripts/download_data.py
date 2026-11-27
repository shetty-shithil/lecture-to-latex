"""Download and organize datasets under data/raw.

Usage:
    python scripts/download_data.py mathwriting
    python scripts/download_data.py crohme --url <URL>

MathWriting (Google, non-commercial license) is fetched from its public
release. CROHME has no single stable mirror, so pass the archive URL
(or place the archive in data/raw/ manually and use --archive).
"""
import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

# Verify this URL against the official MathWriting release page before use.
MATHWRITING_URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return dest
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def extract(archive: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive} -> {out}")
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")
    elif zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                if Path(m).is_absolute() or ".." in Path(m).parts:
                    raise ValueError(f"Unsafe path in archive: {m}")
            z.extractall(out)
    else:
        raise ValueError(f"Unsupported archive type: {archive}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["mathwriting", "crohme"])
    p.add_argument("--url", help="Archive URL (required for crohme unless --archive)")
    p.add_argument("--archive", type=Path, help="Use an already-downloaded archive")
    a = p.parse_args()

    if a.archive:
        archive = a.archive
    else:
        url = a.url or (MATHWRITING_URL if a.dataset == "mathwriting" else None)
        if not url:
            p.error("crohme needs --url or --archive")
        archive = fetch(url, RAW / "archives" / Path(url).name)
    extract(archive, RAW / a.dataset)


if __name__ == "__main__":
    main()
