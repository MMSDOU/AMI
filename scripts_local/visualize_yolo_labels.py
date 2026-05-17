from pathlib import Path
import argparse
import random
import cv2


def draw_yolo(image_path: Path, label_path: Path, out_path: Path):
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[SKIP] cannot read image: {image_path}")
        return

    h, w = img.shape[:2]

    lines = []
    if label_path.exists():
        text = label_path.read_text().strip()
        if text:
            lines = text.splitlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = parts
        xc = float(xc) * w
        yc = float(yc) * h
        bw = float(bw) * w
        bh = float(bh) * h

        x1 = int(xc - bw / 2)
        y1 = int(yc - bh / 2)
        x2 = int(xc + bw / 2)
        y2 = int(yc + bh / 2)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"class {cls}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--modality", choices=["rgb", "event"], required=True)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    root = Path("/root/autodl-tmp/FRED") / args.split / args.seq

    if args.modality == "rgb":
        img_dir = root / "RGB"
        label_dir = root / "RGB_YOLO"
        exts = ["*.jpg", "*.jpeg", "*.png"]
    else:
        img_dir = root / "Event" / "Frames"
        label_dir = root / "Event_YOLO"
        exts = ["*.png", "*.jpg", "*.jpeg"]

    images = []
    for ext in exts:
        images.extend(img_dir.glob(ext))

    images = sorted(images)

    if not images:
        raise SystemExit(f"No images found in {img_dir}")

    # Prefer images that have non-empty labels
    labelled = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists() and label_path.stat().st_size > 0:
            labelled.append(image_path)

    pool = labelled if labelled else images
    sample = random.sample(pool, min(args.n, len(pool)))

    out_dir = (
        Path("/root/autodl-tmp/ami-group3/debug_label_vis")
        / args.split
        / args.seq
        / args.modality
    )

    for image_path in sample:
        label_path = label_dir / f"{image_path.stem}.txt"
        out_path = out_dir / image_path.name
        draw_yolo(image_path, label_path, out_path)

    print(f"Images found: {len(images)}")
    print(f"Images with non-empty labels: {len(labelled)}")
    print(f"Saved visualizations to: {out_dir}")


if __name__ == "__main__":
    main()
