# Contributing

Welcome. This project is solo-maintained right now but built so a teammate
can join with minimal handover.

## Getting started

1. Clone the repo and create a Python 3.13 virtualenv:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   `requirements.txt` includes the PyTorch CUDA 12.4 index, so the GPU
   torch wheel is fetched automatically — no separate `pip install torch`.
   > **VS Code:** after creating the venv, press `Ctrl+Shift+P` → "Python: Select Interpreter"
   > and choose the `.venv\Scripts\python.exe` entry so IntelliSense resolves correctly.

2. Make sure the FRED dataset is reachable as `data\raw\FRED` from the repo
   root. The convention is to keep the bytes outside the project tree (e.g.
   `c:\projects\fred data`) and expose them via an NTFS junction:
   ```powershell
   mklink /J "data\raw\FRED" "c:\projects\fred data"
   ```
   Junctions take zero disk space, don't need admin, and remove cleanly with
   `rmdir data\raw\FRED` (deletes the link only, not the data).
3. Read [`docs/project_plan.md`](docs/project_plan.md) front to back —
   it is the single source of truth for phase status.
4. Pick a workstream from the table at the bottom of the project plan and
   open an MR titled `[<stream>] <task>`.

## Workflow

- **Branching:** one feature per branch, branched off `main`. Branch names:
  `<stream>/<short-description>` (e.g. `data/fred-loader-fixes`).
- **Commits:** imperative mood, present tense (`add baseline detector`, not
  `added baseline detector`).
- **Merge requests:** every MR must update `docs/project_plan.md` if it
  changes the status of any phase item. Update `README.md` if it changes the
  Phase-1 checklist statuses.
- **Tests:** if you touch `src/data/` or `src/training/`, add or extend a
  test in `tests/`.

## House rules

- Pin dependency versions in `requirements.txt`. Never `pip install` a
  bare package without a version.
- Large files (FRED data, model checkpoints, `.hdf5`, `.zip`, `.mp4`) do
  **not** get committed — they live under `data/` which is gitignored.
- Configs go in `configs/*.yaml`, not as constants in code.

## Communication

- All design decisions are recorded in `docs/`. If a decision is not
  written down, assume it has not been made yet.
- Open an issue for anything you want to discuss before coding.
