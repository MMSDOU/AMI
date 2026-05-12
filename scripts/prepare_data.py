"""Validate FRED layout and unzip sequences if they arrive as zips.

Run after `scripts/download_fred.py`. Prints a summary of how many train and
test sequences are present and which annotation files are missing.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def unzip_in_place(folder: Path) -> int:
    n = 0
    for zip_path in folder.glob("*.zip"):
        target = folder / zip_path.stem
        if target.exists():
            continue
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)
        n += 1
    return n


def summarise_split(split_dir: Path) -> None:
    if not split_dir.exists():
        print(f"  ! missing: {split_dir}")
        return
    n_unzipped = unzip_in_place(split_dir)
    if n_unzipped:
        print(f"  unzipped {n_unzipped} archive(s) in {split_dir.name}/")
    seqs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    print(f"  {split_dir.name}/: {len(seqs)} sequence(s)")
    missing_ann = [
        s.name for s in seqs
        if not (s / "coordinates.txt").exists()
        and not (s / "coordinates_rgb.txt").exists()
    ]
    if missing_ann:
        print(f"    ! sequences without annotations: {missing_ann}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw/FRED")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    print(f"Inspecting {root}")
    summarise_split(root / "train")
    summarise_split(root / "test")


if __name__ == "__main__":
    main()
