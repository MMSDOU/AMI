# System Architecture

## Overview

The system has three deployable surfaces:

1. **Training pipeline** — reads FRED, builds the YOLO dataset, trains
   `baseline-v3` (RGB) and `baseline_event_v1` (Event) detectors. Run from
   the local Python venv.
2. **Evaluation pipeline** — runs `model.val()` per modality plus a custom
   timestamp-paired loop for the late-fusion case. Produces `docs/results/*.json`.
3. **Demo web app** — FastAPI service that accepts paired RGB + Event MP4
   uploads, runs detection, and returns three synchronised HTML5 videos with
   playback controls. Delivered as a Docker container.

## High-level data flow

```mermaid
flowchart LR
    subgraph FRED["FRED dataset (host fs)"]
        RGB[RGB frames]
        EVF[Event frames]
        ANN[YOLO labels]
        RAW[Raw event stream<br/>not used]
    end

    subgraph Build["scripts/build_dataset.py"]
        DS[Ultralytics-format<br/>train / val / test splits]
    end

    subgraph Train["src/training/train.py"]
        T1[YOLOv8s-p2 RGB<br/>baseline-v3]
        T2[YOLOv8s-p2 Event<br/>baseline_event_v1]
    end

    subgraph WeightsStore["runs/detect/runs/detect/"]
        W1[(best.pt RGB<br/>21 MB)]
        W2[(best.pt Event<br/>21 MB)]
    end

    subgraph App["app/webapp.py (FastAPI)"]
        UPLOAD[RGB.mp4 + Event.mp4<br/>upload]
        ENC[ffmpeg H.264<br/>re-encode]
        FUSE[LateFusionDetector<br/>NMS-merge of RGB + Event]
        OUT[Detection.mp4<br/>+ summary]
        UI[3 HTML5 videos<br/>with synced playback]
    end

    RGB --> DS
    EVF --> DS
    ANN --> DS
    RAW -.unused.-> DS

    DS --> T1 --> W1
    DS --> T2 --> W2

    W1 --> FUSE
    W2 --> FUSE
    UPLOAD --> ENC --> FUSE --> OUT --> UI
```

## Inference path inside the web app

```mermaid
sequenceDiagram
    participant U as User
    participant S as FastAPI webapp
    participant F as ffmpeg
    participant R as RGB model
    participant E as Event model
    participant N as NMS merger

    U->>S: POST /process-videos<br/>(RGB.mp4 + Event.mp4, mode=fusion)
    S->>F: re-encode uploads to H.264
    loop For each frame pair i
        S->>R: predict(rgb[i])  ->  boxes_rgb
        S->>E: predict(event[i]) -> boxes_event
        alt mode == fusion
            S->>N: NMS(boxes_rgb + boxes_event, IoU=0.5)
            N-->>S: fused boxes
        end
        S->>S: draw boxes on the chosen panel frame
        S->>S: write annotated frame to detection.mp4
    end
    S->>F: re-encode detection.mp4 to H.264
    S-->>U: HTML page with 3 <video class="sync"> tags<br/>(JS keeps them in lock-step)
```

## Component responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Data | [`src/data/fred_loader.py`](../src/data/fred_loader.py) | Read a FRED sequence — yields synchronised `(rgb, event_frame, bbox)` tuples |
| Data | [`src/data/fred_sync.py`](../src/data/fred_sync.py) | **Correct** numeric-sort for event frames + timestamp-based pairing |
| Models | [`src/models/baseline.py`](../src/models/baseline.py) | `BaselineDetector` — thin wrapper over Ultralytics YOLO with device pinning |
| Models | [`src/models/fusion.py`](../src/models/fusion.py) | `LateFusionDetector` — runs RGB + Event detectors, NMS-merges their predictions |
| Training | [`src/training/train.py`](../src/training/train.py) | Generic YOLO training driver — used for both RGB and Event runs |
| Training | [`src/training/evaluate.py`](../src/training/evaluate.py) | Ultralytics `val()` wrapper — per-modality COCO-style mAP |
| Training | [`src/training/evaluate_fusion.py`](../src/training/evaluate_fusion.py) | Custom paired-frame evaluator — fair comparison of RGB / Event / Fusion |
| App | [`app/webapp.py`](../app/webapp.py) | FastAPI service — upload, process, return 3-panel synced playback |
| App | [`src/utils/video_encoder.py`](../src/utils/video_encoder.py) | ffmpeg subprocess wrapper — H.264 re-encode for browser playback |
| App | [`src/utils/visualize.py`](../src/utils/visualize.py) | Bounding-box overlay drawing |
| Scripts | [`scripts/build_dataset.py`](../scripts/build_dataset.py) | Convert FRED → Ultralytics layout via hardlinks |
| Scripts | [`scripts/make_paired_videos.py`](../scripts/make_paired_videos.py) | Generate the canonical RGB.mp4 + Event.mp4 demo input pair |
| Scripts | [`scripts/make_demo_video.py`](../scripts/make_demo_video.py) | Generate the standalone side-by-side comparison video |
| Scripts | [`scripts/verify_detection.py`](../scripts/verify_detection.py) | Sanity-check that detection actually fires on known drone frames |

## Why this layout

- **Loader is the single source of truth for synchronisation.** `fred_sync.py`
  fixes the variable-digit numeric sort bug that bit us early on (alphabetic
  sort puts `100032333` before `99999000`). Every consumer goes through
  `pair_by_time(...)` to guarantee aligned frame pairs.
- **Detection logic is data-only.** `LateFusionDetector` calls two
  `BaselineDetector`s and merges their outputs with a pure-NumPy NMS pass —
  no torch tricks, no custom backward, easy to swap with a real fusion model
  if Phase 5 needs a true dual-backbone approach.
- **ffmpeg is mandatory at the boundary, not the core.** Re-encoding only
  happens at the web-app I/O layer so the model pipeline stays
  format-agnostic.
- **The web app is a thin viewer.** It loads weights once at startup, then
  per-request it only does I/O + inference + draw. Synchronised playback is
  entirely client-side JavaScript hooked to `play` / `pause` / `seeked`
  events on the three `<video class="sync">` tags.

## Deployment

```mermaid
flowchart TB
    A[python:3.13.2-slim-bookworm] --> B[apt: libgl1 libglib2.0-0 ffmpeg]
    B --> C[pip install requirements-docker.txt<br/>CPU torch]
    C --> D[COPY src app scripts configs]
    D --> E[COPY *.pt weights<br/>~42 MB total]
    E --> F[COPY docs/demo_inputs/<br/>~24 MB pre-built pairs]
    F --> G[hybrid-vision:phase4<br/>~1.5 GB image]
    G --> H[uvicorn app.webapp:app --host 0.0.0.0 --port 8000]
```

The container is self-contained: the assessor needs only `docker compose up
--build`. No FRED dataset download required for the demo (pre-built sample
pair is baked in). Inference runs on CPU at ~5-10 fps which is sufficient
for the demo video.

## What changes if Phase 5 (event reconstruction) lands

`src/reconstruction/` is reserved for two reconstruction methods (E2VID +
one newer). Their output — reconstructed intensity frames from raw events —
will feed a new `BaselineDetector` instance trained on those reconstructions.
The web app will gain a fourth detection mode for the comparison, and the
results table in `docs/results.md` will gain two new rows. No changes to
the loader / fusion / playback layers are required.
