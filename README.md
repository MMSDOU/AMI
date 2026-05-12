# Hybrid Vision — Drone Detection (AMI 2026)

A drone-detection system that fuses **RGB** and **event-camera** data from the
[FRED dataset](https://miccunifi.github.io/FRED/), exposed as a FastAPI web
app with synchronised video playback. Built for the TUM Applied Machine
Intelligence 2026 block course.

## Final results (FRED test split — held-out sequences 101, 102)

| Method | test mAP@0.5 | Notes |
|--------|--------------|-------|
| RGB-only YOLOv8s-p2 | 0.081 | drones are too small in RGB; precision collapses |
| **Event-only YOLOv8s-p2** | **0.750** | best single-modality result; 9× over RGB |
| Late Fusion (NMS-merge of RGB + Event) | 0.703 | available in the web UI for comparison |

Event-only is the winning method. Late fusion underperforms event-only because
RGB's many false positives hurt the merged precision more than its rare
contributions recover — same finding as the FRED paper (Magrini et al., ACMMM 2025).

## Quickstart — local development (GPU)

```powershell
# 1. Python 3.13 venv
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Expose the FRED dataset (single source of truth, no copies on disk).
mklink /J "data\raw\FRED" "<path-to-your-fred-data>"

# 3. (Optional — only needed to re-train) Build the Ultralytics dataset.
python scripts/build_dataset.py --modality event --train 0 1 2 4 6 7 8 10 13 14 15 --val 3 5 9 11 12 --test-split

# 4. Launch the web app — opens at http://127.0.0.1:8000
.\.venv\Scripts\python.exe app/webapp.py
```

The web app auto-detects GPU and falls back to CPU. ffmpeg must be on `PATH`
for the browser-playable H.264 re-encoding step (install via WinGet:
`winget install Gyan.FFmpeg`).

## Quickstart — Docker (recommended for sharing / final delivery)

The Docker image is **self-contained**: trained weights and demo videos are
baked in, so anyone can run the demo without downloading the FRED dataset.

```bash
docker compose up --build
# then open http://localhost:8000
```

Or smoke-test in one command:
```bash
bash scripts/docker_smoketest.sh
```

The container is CPU-only (final image ~3.3 GB — torch+cpu wheels are the
bulk of it) and runs inference at 5-10 fps which is sufficient for the
assessor's demo. No `nvidia-container-toolkit` needed.

## How to demo the web UI

1. Open the homepage. The header shows the active device (CUDA or CPU).
2. Stay on the **Video mode** tab (default).
3. Download the two pre-built demo videos shown at the bottom of the form:
   `RGB_seq101.mp4` + `Event_seq101.mp4` — both built from FRED test sequence
   101 with frame-level timestamp synchronisation (see
   [docs/data_format.md](docs/data_format.md) for the format spec).
4. Upload both videos. Choose detection mode: **Fusion** (default), **RGB only**,
   or **Event only**.
5. Click **Run detection**. On CPU this takes ~2-3 min for the 109-second demo
   video (~1641 frame pairs).
6. The result page shows three HTML5 videos — RGB input, Event input,
   Detection output — with **synchronised playback**: click *Play all* /
   *Pause all* / *Restart all*, or play/pause/scrub any single video and the
   other two follow automatically.

## Web UI — accepted input format

| Field | Spec |
|-------|------|
| RGB video | MP4 (H.264 preferred; mp4v re-encoded automatically by ffmpeg) |
| Event video | MP4 (same fps and frame count as RGB) |
| Resolution | Any — internally resized to 640 px wide |
| Length | Any — first `min(len_rgb, len_event)` frames are processed |
| Synchronisation | Frame *i* in RGB.mp4 must correspond to frame *i* in Event.mp4 |

Use `scripts/make_paired_videos.py` to build a synchronised pair from a FRED
sequence directory.

## Repository layout

```
.
├── app/                          # FastAPI web app (UI + playback)
├── configs/                      # YAML configs for training
├── data/                         # FRED dataset (gitignored)
├── docs/                         # Plan, architecture, results, demo inputs
│   ├── demo_inputs/              # RGB.mp4 + Event.mp4 sync pairs for live demo
│   └── results/                  # JSON dumps from each evaluation run
├── runs/detect/                  # Training outputs and trained model weights
├── scripts/                      # Dataset build, paired video make, demo, eval
├── src/
│   ├── data/                     # FRED loader + timestamp-sync helpers
│   ├── models/                   # BaselineDetector + LateFusionDetector
│   ├── reconstruction/           # E2VID + second method (Phase 5 — pending)
│   ├── training/                 # train / evaluate / evaluate_fusion
│   └── utils/                    # visualize + video_encoder (ffmpeg helpers)
└── tests/
```

## Phase status

| Phase | Status |
|-------|--------|
| 1 — Foundation (repo, deps, baseline scaffold) | done |
| 2 — RGB baseline trained | done — 0.081 test mAP@0.5 |
| 3 — Mid-term presentation prep | done |
| 4 — Event-only + Late Fusion + interactive web UI | **done** — 0.750 / 0.703 test mAP |
| 5 — Event reconstruction comparison (E2VID + 2nd method) | pending |
| Final delivery — Docker container + report | Docker done, report in progress |

## Project context

- **Course:** TUM AMI Block Course 2026
- **Dataset:** [FRED — Florence RGB-Event Drone Dataset](https://miccunifi.github.io/FRED/) ([paper](https://arxiv.org/pdf/2506.05163))
- **Deliverable dates:** mid-term 2026-05-28, final presentation 2026-07-09,
  final report + software 2026-07-16

## For teammates joining the project

Read these in order:

1. [`docs/project_plan.md`](docs/project_plan.md) — phase plan + exit criteria
2. [`docs/architecture.md`](docs/architecture.md) — system diagram and data flow
3. [`docs/data_format.md`](docs/data_format.md) — FRED layout + webapp input spec
4. [`docs/results.md`](docs/results.md) — all training runs and final numbers
5. [`CONTRIBUTING.md`](CONTRIBUTING.md) — local setup and contribution flow
