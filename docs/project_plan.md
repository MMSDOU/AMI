# Project Plan — AMI 2026 Hybrid Vision

> Living document. Update at the end of every working session so any teammate
> joining mid-stream can see what's done, what's next, and why.

## Goal

Build a **Hybrid Vision drone-detection** system that fuses synchronised RGB and
event-camera data from the [FRED dataset](https://miccunifi.github.io/FRED/),
expose it through a web interface, and compare it to a baseline that runs on
event-to-intensity reconstructions (E2VID + one newer method). Deliver as a
Docker container so it runs out of the box.

## Key dates

| Date         | Milestone                                 |
| ------------ | ----------------------------------------- |
| 2026-05-01   | Project kick-off (today)                  |
| 2026-05-28   | Mid-term presentation (10 min)            |
| 2026-07-09   | Final presentation (10 min)               |
| 2026-07-16   | Final report + software submission        |

## Phase plan

The project is divided into six phases. Each phase has an exit criterion;
do not start the next phase until all exit criteria of the current one are met.

### Phase 1 — Foundation (today → ~2026-05-08)

Bootstrap the repo so a teammate can clone it and contribute on day one.
Maps directly to the eight items the lead author listed as the must-have foundation:

1. **GitLab repository** — wait for LRZ-provided URL; until then the local
   repo is the source of truth. Push to LRZ GitLab as soon as it is provisioned.
2. **`requirements.txt`** — pinned dependency versions.
3. **Folder structure** — `src/`, `app/`, `docs/`, `scripts/`, `configs/`,
   `tests/`, `notebooks/`, `data/`.
4. **Baseline detector model** — script wrapping a pretrained YOLO (RGB-only)
   so an end-to-end "image in → bbox out" pipeline exists from day one.
5. **Event data loader** — `FREDDataset` returning synchronised RGB + event
   frame + bbox annotations.
6. **Web app (FastAPI)** — file-selector + detection overlay; playback added in Phase 4.
7. **Demo screenshot** — captured from the web app.
8. **System architecture diagram** — Mermaid diagram in `docs/architecture.md`.

**Exit:** all eight items present and linked from `README.md`; running
`docker compose up` opens the web app locally on http://localhost:8000.

### Phase 2 — Data pipeline & evaluation harness (~2026-05-09 → 2026-05-19)

- Download a single FRED training sequence end-to-end.
- Confirm assumptions in `docs/data_format.md` against the real layout; fix
  the loader if anything diverges.
- Implement the train/val/test split exactly as FRED ships it.
- Implement evaluation: COCO-style mAP, per-class AP, IoU at 0.5 / 0.5:0.95.
- First end-to-end training run of the RGB-only baseline (small subset) to
  prove the harness works.

**Exit:** `python -m src.training.evaluate` prints a mAP number for the
RGB baseline on FRED test sequences.

> **Status: COMPLETE (2026-05-03).** baseline_v3 trained (seqs 0,1,2,4,6,7,8,10,13,14,15 train,
> seqs 3,5,9,11,12 val, 50 epochs YOLOv8s-p2, SGD lr=0.001, cos-lr) and evaluated on FRED
> test seqs 101+102: **test mAP@0.5 = 0.081** (2× v1's 0.040). Val best = 0.278 at epoch 11.
> Recall improved from 0.052 → 0.297; the P2 head detects the tiny drones that P3 missed.
> Checkpoint: `runs/detect/runs/detect/baseline_v3-2/weights/best.pt`.

### Phase 3 — Mid-term checkpoint (~2026-05-20 → 2026-05-28)

- Train the RGB-only baseline on the full training split.
- Capture demo screenshot + recorded short video from the web app.
- Build the mid-term presentation slides covering: team/work split, pipeline,
  models we plan to use, biggest risks.

**Exit:** mid-term presentation delivered on 2026-05-28.

> **Status: scoped as docs/presentation only.** All code work for the mid-term
> demo already finished in Phase 4. Slides will be drafted by the lead author
> before 2026-05-28.

### Phase 4 — Event modality + Late Fusion + interactive web UI (~2026-05-03 → 2026-05-11)

Strategy revision after FRED-paper review: their event-only YOLO scores
0.877 mAP@0.5 vs RGB-only 0.352, and their dual-backbone ER-DETR fusion
*underperforms* event-only. So: train event-only first, only attempt fusion
if event-only leaves real headroom.

- Build the event-frame dataset mirroring the RGB split (`scripts/build_dataset.py --modality event`).
- Train YOLOv8s-p2 on event frames with the same hyperparameters as baseline-v3.
- Implement late-fusion (NMS-merge of RGB-v3 + event-v1 predictions) in
  `src/models/fusion.py`.
- Custom evaluator (`src/training/evaluate_fusion.py`) for fair apples-to-apples
  comparison of RGB / Event / Fusion on the same paired-frame pipeline.
- Rebuild the web app as a FastAPI service with **video upload, ffmpeg H.264
  re-encoding, 3-panel synchronised playback** (the prof's required deliverable).
- Fix the variable-digit numeric-sort bug for event filenames (`src/data/fred_sync.py`).

**Exit:** web app exposes RGB / Event / Fusion modes with playback controls,
and `docs/results.md` reports the three test-set mAP numbers.

> **Status: COMPLETE (2026-05-11).**
> - Event-only YOLOv8s-p2: **test mAP@0.5 = 0.750** (val 0.804). 9.3× over RGB.
> - Late Fusion (NMS-merge): **test mAP@0.5 = 0.703** — *underperforms* event-only by ~4 pts.
> - Web app live with synced playback (see `app/webapp.py`).
> - Winning method: event-only. Same finding as the FRED paper.

### Phase 5 — Reconstruction comparison (~2026-06-20 → 2026-07-03)

- Integrate **E2VID** (Rebecq et al., 2019) — wrapper around their pretrained
  weights to convert raw events into intensity images.
- Integrate one newer reconstruction method (candidates: ET-Net, FireNet,
  SPADE-E2VID — pick after a quick literature scan).
- Train the **same detector architecture** (RGB-only baseline) on the
  reconstructed intensity images for each method.
- Compare reconstruction-based detector vs hybrid-fusion detector vs RGB-only
  baseline in `docs/results.md`.

**Exit:** comparison table published in the report draft.

### Phase 6 — Polish & submission (~2026-07-04 → 2026-07-16)

- Web app polish: dual-video playback, frame scrubber, model selector
  (RGB-only / hybrid / reconstruction-based).
- Docker image fully reproducible (pinned base image, deterministic build).
- Final presentation rehearsal (different speaker than mid-term, per course rule).
- Final report (PDF) finished and proofread.

**Exit:** final report and Docker submission uploaded by 2026-07-16.

> **Status: Docker COMPLETE (2026-05-11).** Self-contained `hybrid-vision:phase4`
> image — baked-in weights (~42 MB), pre-built demo videos (~24 MB), ffmpeg for
> browser-playable H.264 output, CPU-only torch (~1.5 GB final image, no
> nvidia-container-toolkit required on assessor's host). See
> `scripts/docker_smoketest.sh`. Remaining: final presentation slides, final
> report PDF.

## Workstream split (when the team grows)

If a teammate joins, here is how the work cleaves naturally — each stream
owns ~2 phases of effort and can run in parallel after Phase 2.

| Stream                   | Owns                                                                |
| ------------------------ | ------------------------------------------------------------------- |
| **Data & evaluation**    | FRED loader, evaluation harness, results tracking                   |
| **Modeling**             | Baseline detector, hybrid fusion variants, training loop            |
| **Reconstruction**       | E2VID + second method, reconstruction-based detector                |
| **App & Docker**         | FastAPI web UI, Dockerfile, docker-compose, demo recording          |
| **Docs & presentation**  | Mid-term + final slides, final report, architecture doc upkeep      |

Until a teammate joins, the lead author owns all five streams; Phase 1 is set up so
that splitting later is mechanical rather than disruptive.

## Risks (top three to watch)

1. **Event data volume.** The raw event HDF5 files are large; if disk or
   compute becomes a bottleneck, fall back to FRED's pre-rendered event frames.
2. **Synchronisation drift between RGB and events.** Trust FRED's provided
   sync first; verify by spot-checking a few annotated frames before training.
3. **E2VID reconstruction speed.** Reconstructing events to intensity for the
   full test set may be slow on a single GPU — plan to cache outputs to disk.
