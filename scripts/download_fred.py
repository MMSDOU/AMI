"""Download FRED dataset into data/raw/FRED.

The FRED dataset is hosted on Google Drive (per the project website); the
authors do not provide a programmatic download URL. This script prints the
manual steps until that changes — a teammate can run it, follow the prompts,
and verify their layout in one go.
"""

from __future__ import annotations

import argparse
from pathlib import Path

WEBSITE = "https://miccunifi.github.io/FRED/"
GITHUB = "https://github.com/miccunifi/FRED"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        default="data/raw/FRED",
        help="Destination folder for the dataset (default: data/raw/FRED).",
    )
    args = parser.parse_args()
    target = Path(args.target).resolve()
    target.mkdir(parents=True, exist_ok=True)

    print("FRED is not yet downloadable via a public URL.")
    print()
    print("Steps:")
    print(f"  1. Open {WEBSITE} and follow the 'Download' link to Google Drive.")
    print(f"  2. Read {GITHUB} for any access instructions / form.")
    print(f"  3. Place the train/ and test/ folders (or .zip files) under:")
    print(f"       {target}")
    print()
    print("Expected layout after download (see docs/data_format.md):")
    print(f"  {target}/train/000/, {target}/train/001/, ...")
    print(f"  {target}/test/100/,  {target}/test/101/,  ...")


if __name__ == "__main__":
    main()
