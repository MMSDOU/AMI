# Hybrid Vision: Drone Detection (AMI 2026)

A drone-detection system that fuses **RGB** and **event-camera** data from the
[FRED dataset](https://miccunifi.github.io/FRED/), exposed as a FastAPI web
app with synchronised video playback. Built for the TUM Applied Machine
Intelligence 2026 block course.

---

## Try the app on your PC in 3 steps (no coding needed)

You only need Docker. The image is self-contained: trained models and a
demo video pair are baked in, so you do **not** need to download FRED.

### Step 1: install Docker Desktop

- **Windows / Mac:** download from https://www.docker.com/products/docker-desktop/
  and install. After install, open Docker Desktop once and let it finish setup
  (on Windows it will also install WSL2 if needed; you may have to reboot).
- **Linux:** `curl -fsSL https://get.docker.com | sh`

Verify Docker is running by opening a terminal and typing:
```
docker --version
```
If you see a version number, you are ready.

### Step 2: get this project and start the container

```
git clone https://gitlab.lrz.de/krupakar.duvva/ami-group3.git
cd ami-group3
docker compose up --build 
```
Note : Admin access required for docker compose up --build ( use sudo or run as administrator in Windows).

The first time, the build takes about 3 minutes. Subsequent starts are instant.
You will see `Uvicorn running on http://0.0.0.0:8000` when it is ready.

### Step 3: open the app and run a demo


1. Open `http://localhost:8000` in your browser.
2. On the home page, two **pre-built demo videos** are listed at the bottom of
   the form: `RGB_seq101.mp4` and `Event_seq101.mp4`. Click each link to
   download them to your computer. (or else you can see the videos in the repo under docs/demo_inputs, there you can find RGB and Event demo videos for testing) upload them and test
3. In the upload form, attach both files (one to the RGB slot, one to the
   Event slot).
4. Keep **Fusion** selected as the detection mode and click **Run detection**.
   Processing takes about 1 to 2 minutes on GPU, i dont know about CPU how much time it gonna take.
5. You will get three videos back: the RGB input, the Event input, and the
   detection output with bounding boxes. The three videos play in sync. Use
   **Play all**, **Pause all**, **Restart all**, or click play / pause /
   scrub on any single video and the other two follow automatically.

That is the full demo. No source code reading required.

To stop the container, press `Ctrl+C` in the terminal where it is running, or
run `docker compose down` from the project folder.

To run docker again use command : 

```
docker compose up -d
```

---

## Final results (FRED test split: held-out sequences 101, 102)

| Method | test mAP@0.5 | Notes |
|--------|--------------|-------|
| RGB-only YOLOv8s-p2 | 0.081 | drones are too small in RGB; precision collapses |
| **Event-only YOLOv8s-p2** | **0.750** | best single-modality result; 9× over RGB |
| Late Fusion (NMS-merge of RGB + Event) | 0.703 | available in the web UI for comparison |

Event-only is the winning method. Late fusion underperforms event-only because
RGB's many false positives hurt the merged precision more than its rare
contributions recover. Same finding as the FRED paper (Magrini et al.,
ACMMM 2025).
From the FRED paper (Magrini et al., ACMMM 2025 — Florence RGB-Event Drone Dataset):Paper baselines (test set, mAP@0.5):
  RGB-only YOLO    : 0.352
  Event-only YOLO  : 0.877   ← best result in the entire paper
  ER-DETR fusion   : 0.786   ← UNDERPERFORMS event-only

the above results of ours are just for baseline structure we need to do better.



---

## Web UI: accepted input format

| Field | Spec |
|-------|------|
| RGB video | MP4 (H.264 preferred; mp4v re-encoded automatically by ffmpeg) |
| Event video | MP4 (same fps and frame count as RGB) |
| Resolution | Any (internally resized to 640 px wide) |
| Length | Any (first `min(len_rgb, len_event)` frames are processed) |
| Synchronisation | Frame *i* in RGB.mp4 must correspond to frame *i* in Event.mp4 |

To build a compliant pair from a FRED sequence directory, run
`scripts/make_paired_videos.py`.

---

## Local development (only if you want to retrain or modify the code)

You need an NVIDIA GPU and Python 3.13 for GPU training. Everything else
(inference, the web app, evaluation) works on CPU too.

```powershell
# 1. Python 3.13 venv
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Expose the FRED dataset (no copies on disk).
mklink /J "data\raw\FRED" "<path-to-your-fred-data>"

# 3. (Optional, only for re-training) Build the Ultralytics dataset.
python scripts/build_dataset.py --modality event --train 0 1 2 4 6 7 8 10 13 14 15 --val 3 5 9 11 12 --test-split

# 4. Launch the web app at http://127.0.0.1:8000
.\.venv\Scripts\python.exe app/webapp.py
```

The web app auto-detects GPU and falls back to CPU. ffmpeg must be on `PATH`
for the browser-playable H.264 re-encoding step. On Windows you can install
it with WinGet: `winget install Gyan.FFmpeg`.

---

## Repository layout

```
.
├── app/                          # FastAPI web app (UI + playback)
├── configs/                      # YAML configs for training
├── data/                         # FRED dataset (gitignored)
├── docs/                         # Plan, architecture, results, demo inputs
│   ├── demo_inputs/              # RGB.mp4 + Event.mp4 sync pairs for the demo
│   └── results/                  # JSON dumps from each evaluation run
├── runs/detect/                  # Training outputs and trained model weights
├── scripts/                      # Dataset build, paired video make, demo, eval
├── src/
│   ├── data/                     # FRED loader + timestamp-sync helpers
│   ├── models/                   # BaselineDetector + LateFusionDetector
│   ├── reconstruction/           # E2VID + second method (Phase 5: pending)
│   ├── training/                 # train / evaluate / evaluate_fusion
│   └── utils/                    # visualize + video_encoder (ffmpeg helpers)
└── tests/
```

---

## Phase status

| Phase | Status |
|-------|--------|
| 1: Foundation (repo, deps, baseline scaffold) | done |
| 2: RGB baseline trained | done (0.081 test mAP@0.5) |
| 3: Mid-term presentation prep | done |
| 4: Event-only + Late Fusion + interactive web UI | **done** (0.750 / 0.703 test mAP) |
| 5: Event reconstruction comparison (E2VID + 2nd method) | pending |
| Final delivery: Docker container + report | Docker done, report in progress |
NOTE: RGB model and Event model should be trained on total dataset, at present i did only with 16zip files, so still we are pending on getting perfect models and also another method for comparing the results.
-->please read project description throughly to understand what to do for this project. if time persists please read fred published paper as well, to learn.

---

## Project context

- **Course:** TUM AMI Block Course 2026
- **Dataset:** [FRED: Florence RGB-Event Drone Dataset](https://miccunifi.github.io/FRED/) ([paper](https://arxiv.org/pdf/2506.05163))
- **Deliverable dates:** mid-term 2026-05-28, final presentation 2026-07-09,
  final report + software 2026-07-16

---

## For teammates joining the project

Read these in order:

1. [`docs/project_plan.md`](docs/project_plan.md) for the phase plan and exit criteria
2. [`docs/architecture.md`](docs/architecture.md) for the system diagram and data flow
3. [`docs/data_format.md`](docs/data_format.md) for the FRED layout and webapp input spec
4. [`docs/results.md`](docs/results.md) for all training runs and final numbers
5. [`CONTRIBUTING.md`](CONTRIBUTING.md) for local setup and contribution flow
