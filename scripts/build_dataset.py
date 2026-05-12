"""Build an Ultralytics-compatible dataset layout from FRED sequences.

Ultralytics expects:
    dataset/
      images/train/   *.jpg / *.png
      images/val/     *.jpg / *.png
      images/test/    *.jpg / *.png
      labels/train/   *.txt  (one per image, YOLO format)
      labels/val/     *.txt
      labels/test/    *.txt

FRED provides per-sequence directories with RGB/ and RGB_YOLO/ (or
Event/Frames/ and Event_YOLO/).  This script hardlinks images and copies the
tiny label files into the flat Ultralytics structure, then writes data.yaml.

Hardlinks mean zero extra disk space (same NTFS inode, different path).
If hardlinks fail (cross-drive or permissions), the script falls back to copy.

Usage
-----
Basic (RGB, sequence 0 as val, rest as train):
    python scripts/build_dataset.py --fred-root data/raw/FRED

Specify which sequences to use:
    python scripts/build_dataset.py --fred-root data/raw/FRED \\
        --train 0 1 2 3 4 5 6 7 8 \\
        --val   9 \\
        --test-split

Show statistics without writing anything:
    python scripts/build_dataset.py --fred-root data/raw/FRED --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)       # hardlink — no extra disk space
    except OSError:
        shutil.copy2(src, dst)  # fallback for cross-drive or permission issues


def _sorted_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def _collect_frames(
    seq_dir: Path,
    modality: str,
    exclude_removed: bool = True,
) -> list[tuple[Path, Path]]:
    """Return list of (image_path, label_path) for a sequence.

    Frames listed in Removed_frames/ are excluded when exclude_removed=True.
    """
    if modality == "rgb":
        img_dir = seq_dir / "RGB"
        lbl_dir = seq_dir / "RGB_YOLO"
    else:
        img_dir = seq_dir / "Event" / "Frames"
        lbl_dir = seq_dir / "Event_YOLO"

    removed_stems: set[str] = set()
    if exclude_removed and (seq_dir / "Removed_frames").exists():
        removed_stems = {p.stem for p in (seq_dir / "Removed_frames").iterdir()}

    pairs: list[tuple[Path, Path]] = []
    for img in _sorted_images(img_dir):
        if img.stem in removed_stems:
            continue
        lbl = lbl_dir / (img.stem + ".txt")
        if lbl.exists():
            pairs.append((img, lbl))
    return pairs


def build_split(
    seq_dirs: list[Path],
    out_img_dir: Path,
    out_lbl_dir: Path,
    modality: str,
    dry_run: bool = False,
) -> int:
    """Populate one split (train/val/test). Returns frame count."""
    if not dry_run:
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for seq_dir in seq_dirs:
        pairs = _collect_frames(seq_dir, modality)
        prefix = seq_dir.name  # e.g. "0", "1" — prevents stem collisions across sequences
        for img_path, lbl_path in pairs:
            dst_img = out_img_dir / f"{prefix}_{img_path.name}"
            dst_lbl = out_lbl_dir / f"{prefix}_{lbl_path.stem}.txt"
            if not dry_run:
                _link_or_copy(img_path, dst_img)
                shutil.copy2(lbl_path, dst_lbl)  # labels are tiny (<100 bytes each)
            total += 1
    return total


def write_data_yaml(out_dir: Path, modality: str, has_test: bool) -> Path:
    config = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "drone"},
    }
    if has_test:
        config["test"] = "images/test"
    yaml_path = out_dir / "data.yaml"
    with yaml_path.open("w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return yaml_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fred-root", default="data/raw/FRED", help="Path to FRED root (contains train/, test/)")
    p.add_argument("--out-dir", default=None, help="Output directory. Defaults to data/processed/yolo_<modality>")
    p.add_argument("--modality", choices=["rgb", "event"], default="rgb")
    p.add_argument("--train", nargs="+", metavar="SEQ_ID", default=None,
                   help="Sequence IDs to use for training. Default: all in train/ except --val.")
    p.add_argument("--val", nargs="+", metavar="SEQ_ID", default=None,
                   help="Sequence IDs to hold out as validation. Default: last sequence alphabetically.")
    p.add_argument("--test-split", action="store_true",
                   help="Also include FRED test/ sequences in the output test split.")
    p.add_argument("--dry-run", action="store_true", help="Print what would be done without writing files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fred_root = Path(args.fred_root)
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"data/processed/yolo_{args.modality}")

    train_root = fred_root / "train"
    test_root = fred_root / "test"

    if not train_root.exists():
        raise SystemExit(f"ERROR: {train_root} does not exist. Run scripts/download_fred.py first.")

    all_train_seqs = sorted(
        (p for p in train_root.iterdir() if p.is_dir()),
        key=lambda p: int(p.name) if p.name.isdigit() else 0,
    )

    # Determine val split
    if args.val:
        val_ids = set(args.val)
        val_seqs = [s for s in all_train_seqs if s.name in val_ids]
        train_seqs = [s for s in all_train_seqs if s.name not in val_ids]
    else:
        # Default: hold out the last sequence as val
        val_seqs = all_train_seqs[-1:]
        train_seqs = all_train_seqs[:-1]

    if args.train:
        train_ids = set(args.train)
        train_seqs = [s for s in train_seqs if s.name in train_ids]

    test_seqs: list[Path] = []
    if args.test_split and test_root.exists():
        test_seqs = sorted(
            (p for p in test_root.iterdir() if p.is_dir()),
            key=lambda p: int(p.name) if p.name.isdigit() else 0,
        )

    print(f"Modality : {args.modality}")
    print(f"Train    : {[s.name for s in train_seqs]}")
    print(f"Val      : {[s.name for s in val_seqs]}")
    print(f"Test     : {[s.name for s in test_seqs]}")
    print(f"Output   : {out_dir}")
    if args.dry_run:
        print("[DRY RUN — no files written]")

    n_train = build_split(train_seqs, out_dir / "images/train", out_dir / "labels/train",
                          args.modality, args.dry_run)
    n_val   = build_split(val_seqs,   out_dir / "images/val",   out_dir / "labels/val",
                          args.modality, args.dry_run)
    n_test  = build_split(test_seqs,  out_dir / "images/test",  out_dir / "labels/test",
                          args.modality, args.dry_run) if test_seqs else 0

    if not args.dry_run:
        yaml_path = write_data_yaml(out_dir, args.modality, bool(test_seqs))
        print(f"\ndata.yaml written to: {yaml_path}")

    print(f"\nFrames — train: {n_train}  val: {n_val}  test: {n_test}  total: {n_train+n_val+n_test}")


if __name__ == "__main__":
    main()
