from __future__ import annotations

import argparse
import bisect
import re
from collections import defaultdict
from pathlib import Path
from PIL import Image


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def parse_coordinates(path: Path):
    rows = []
    if not path.exists():
        print(f"[WARN] missing coordinate file: {path}")
        return rows

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        t_str, rest = line.split(":", 1)
        try:
            t = float(t_str.strip())
        except ValueError:
            continue

        parts = [p.strip() for p in rest.split(",")]
        if len(parts) < 4:
            continue

        try:
            x1, y1, x2, y2 = map(float, parts[:4])
        except ValueError:
            continue

        rows.append((t, x1, y1, x2, y2))

    return rows


def rgb_abs_time(path: Path) -> float:
    """
    RGB filename examples:
        Video_68_16_55_42.257651.jpg
        16_55_42.257651.jpg

    The timestamp is the final HH_MM_SS.microseconds pattern in the filename.
    """
    m = re.search(r"(?:^|_)(\d{2})_(\d{2})_(\d{2}\.\d+)$", path.stem)
    if not m:
        raise ValueError(f"Cannot parse RGB timestamp: {path.name}")

    h = int(m.group(1))
    minute = int(m.group(2))
    sec = float(m.group(3))
    return h * 3600 + minute * 60 + sec


def rgb_time_seconds(path: Path, first_abs_time: float) -> float:
    return rgb_abs_time(path) - first_abs_time


def event_time_seconds(path: Path) -> float:
    """
    Event filename examples:
        Video_0_frame_98332350.png
        Video_154_100032333.png

    The timestamp is the final integer in the filename.
    Convert microseconds to seconds.
    """
    m = re.search(r"frame_(\d+)$", path.stem)
    if not m:
        m = re.search(r"_(\d+)$", path.stem)
    if not m:
        raise ValueError(f"Cannot parse Event timestamp: {path.name}")
    return float(m.group(1)) / 1_000_000.0


def to_yolo_line(x1, y1, x2, y2, img_w, img_h):
    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))

    if x2 <= x1 or y2 <= y1:
        return None

    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h

    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def nearest_index(sorted_values, value):
    pos = bisect.bisect_left(sorted_values, value)
    candidates = []
    if pos < len(sorted_values):
        candidates.append(pos)
    if pos > 0:
        candidates.append(pos - 1)
    return min(candidates, key=lambda i: abs(sorted_values[i] - value)) if candidates else None


def generate_labels(image_dir: Path, coord_path: Path, out_dir: Path, modality: str, tolerance: float):
    images = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    coords = parse_coordinates(coord_path)

    out_dir.mkdir(parents=True, exist_ok=True)

    if not images:
        print(f"[WARN] no images found in {image_dir}")
        return

    for img in images:
        (out_dir / f"{img.stem}.txt").write_text("")

    if not coords:
        print(f"[WARN] no coordinates in {coord_path}")
        return

    with Image.open(images[0]) as im:
        img_w, img_h = im.size

    if modality == "rgb":
        first_abs = rgb_abs_time(images[0])
        image_times = [rgb_time_seconds(p, first_abs) for p in images]
    elif modality == "event":
        image_times = [event_time_seconds(p) for p in images]
    else:
        raise ValueError(modality)

    positive_by_image = defaultdict(list)

    for t, x1, y1, x2, y2 in coords:
        idx = nearest_index(image_times, t)
        if idx is None:
            continue

        dt = abs(image_times[idx] - t)
        if dt > tolerance:
            continue

        line = to_yolo_line(x1, y1, x2, y2, img_w, img_h)
        if line is not None:
            positive_by_image[idx].append(line)

    positive_files = 0
    positive_boxes = 0

    for idx, lines in positive_by_image.items():
        label_path = out_dir / f"{images[idx].stem}.txt"
        label_path.write_text("\n".join(lines) + "\n")
        positive_files += 1
        positive_boxes += len(lines)

    print(
        f"{modality.upper():5s}: images={len(images)}, "
        f"positive_files={positive_files}, boxes={positive_boxes}, out={out_dir}"
    )


def process_sequence(seq_dir: Path, tolerance: float):
    print(f"\n=== Processing sequence {seq_dir.name}: {seq_dir} ===")

    generate_labels(
        image_dir=seq_dir / "RGB",
        coord_path=seq_dir / "coordinates_rgb.txt",
        out_dir=seq_dir / "RGB_YOLO",
        modality="rgb",
        tolerance=tolerance,
    )

    generate_labels(
        image_dir=seq_dir / "Event" / "Frames",
        coord_path=seq_dir / "coordinates.txt",
        out_dir=seq_dir / "Event_YOLO",
        modality="event",
        tolerance=tolerance,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fred-root", default="data/raw/FRED")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--seqs", nargs="+", required=True)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    root = Path(args.fred_root)
    for seq in args.seqs:
        seq_dir = root / args.split / str(seq)
        if not seq_dir.exists():
            print(f"[WARN] missing sequence: {seq_dir}")
            continue
        process_sequence(seq_dir, args.tolerance)


if __name__ == "__main__":
    main()
