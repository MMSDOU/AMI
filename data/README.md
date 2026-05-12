# `data/`

This directory holds the FRED dataset and any derived artefacts. Nothing in
here is committed to git.

```
data/
├── raw/         # FRED as downloaded (train/, test/, .zip files)
├── processed/   # cached resized frames, voxel grids, etc.
└── external/    # any third-party data (e.g. a pretrained reconstruction set)
```

To populate `raw/`, run `python scripts/download_fred.py` and follow the
printed instructions. Then `python scripts/prepare_data.py` to verify and
unzip.
