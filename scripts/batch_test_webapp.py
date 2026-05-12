"""Batch-test the running webapp by POSTing several images and saving results.

Proves the webapp handles many uploads without crashing, and produces a
results gallery in docs/images/webapp_results/ for slides / report.

Run AFTER `python app/webapp.py` is running on http://127.0.0.1:8000
    python scripts/batch_test_webapp.py
"""

from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
URL  = "http://127.0.0.1:8000/detect"
OUT  = ROOT / "docs" / "images" / "webapp_results"
OUT.mkdir(parents=True, exist_ok=True)

# Pick 6 test frames: 3 from seq 101 (with drone visible), 3 from seq 102.
# Frames known to have drones based on training labels.
TEST_FRAMES = [
    ("seq101_known_hit", "data/raw/FRED/test/101/RGB/Video_101_18_31_21.633642.jpg", 0.05),
    ("seq101_first",     "data/raw/FRED/test/101/RGB/Video_101_18_31_06.032617.jpg", 0.05),
    ("seq102_first",     "data/raw/FRED/test/102/RGB/Video_102_18_33_22.211447.jpg", 0.05),
    ("seq102_b",         "data/raw/FRED/test/102/RGB/Video_102_18_33_22.244781.jpg", 0.05),
    ("seq102_c",         "data/raw/FRED/test/102/RGB/Video_102_18_33_22.278116.jpg", 0.05),
]

DATA_URL_RE = re.compile(rb'src="data:image/png;base64,([^"]+)"')
DET_LINE_RE = re.compile(r"<b>(\d+) detection")


def post_one(label: str, img_path: Path, conf: float) -> tuple[bool, str]:
    if not img_path.exists():
        return False, "file not found"
    try:
        with img_path.open("rb") as f:
            r = requests.post(
                URL,
                files={"image": (img_path.name, f, "image/jpeg")},
                data={"confidence": str(conf)},
                timeout=30,
            )
    except Exception as e:
        return False, f"HTTP error: {e}"

    if r.status_code != 200:
        return False, f"HTTP {r.status_code}"

    # Extract the second data URL (overlay) from response HTML
    matches = DATA_URL_RE.findall(r.content)
    if len(matches) < 2:
        return False, "no overlay image in response"
    overlay_b64 = matches[1]
    overlay_png = base64.b64decode(overlay_b64)

    out_path = OUT / f"{label}_conf{int(conf*100):02d}.png"
    out_path.write_bytes(overlay_png)

    det_match = DET_LINE_RE.search(r.text)
    n_dets = det_match.group(1) if det_match else "0"
    return True, f"saved {out_path.name} ({len(overlay_png)//1024} KB, {n_dets} dets)"


def main() -> None:
    print(f"Testing {URL} with {len(TEST_FRAMES)} images")
    print(f"Saving results to {OUT}\n")

    ok = fail = 0
    for label, p, conf in TEST_FRAMES:
        if p is None:
            print(f"[SKIP] {label} (no path)")
            continue
        path = ROOT / p
        good, msg = post_one(label, path, conf)
        flag = "OK" if good else "FAIL"
        print(f"[{flag}] {label}: {msg}")
        ok += int(good); fail += int(not good)

    print(f"\nDone. {ok} OK / {fail} failed.")
    if fail == 0:
        print("Webapp survived all uploads — no crash.")
    else:
        print("Some uploads failed — check terminal where webapp.py is running.")
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
