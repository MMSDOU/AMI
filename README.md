# Hybrid Vision — AMI 2026

**Event-camera reconstruction and drone detection using E2VID and FireNet.**

> AMI 2026 Course Project · FRED Dataset · PyTorch · Docker

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Quick Start](#quick-start)
4. [Event Reconstruction](#event-reconstruction)
5. [Web Demo](#web-demo)
6. [Evaluation](#evaluation)
7. [Project Structure](#project-structure)
8. [Requirements](#requirements)

---

## Overview

Traditional RGB cameras fail in challenging conditions — motion blur, high dynamic range, low light.
Event cameras address these limitations by asynchronously reporting per-pixel brightness changes at microsecond resolution.

This project reconstructs conventional intensity frames from raw event streams using two pretrained networks — **E2VID** and **FireNet** — then wraps the full pipeline in a browser-accessible demo.

| Component | Goal | Method |
|-----------|------|--------|
| Reconstruction | Convert raw events → intensity frames | E2VID · FireNet (inference only) |
| Evaluation | Compare reconstruction quality | YOLOv8 mAP on reconstructed frames |
| Web Demo | Interactive upload & visualisation | FastAPI · HTML/JS · Docker |

---

## Dataset

**FRED — Florence RGB-Event Drone Dataset**  
Homepage: <https://miccunifi.github.io/FRED/>

| Property | Value |
|----------|-------|
| Sensor | RGB camera + DAVIS event camera (synchronised) |
| Content | Outdoor drone flights, varied backgrounds |
| Format | RGB frames (JPEG) · Events (x, y, t, p) · YOLO labels |
| Split | Official train / test |

Expected on-disk layout after download:

```
data/FRED/
├── train/
│   └── sequences/
│       ├── seq_001/
│       │   ├── rgb/          # 000001.jpg …
│       │   ├── events/       # events.npy  (x y t p)
│       │   └── labels/       # 000001.txt  (YOLO format)
│       └── …
└── test/
    └── sequences/
        └── …
```

Download helper:

```bash
bash scripts/download_data.sh
```

If your event files are in a different format (e.g. `.h5` or structured arrays), convert them first:

```bash
python scripts/convert_events_to_npy.py --input <path> --output data/FRED/
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/Dark-Fantasy-K/AMI-KK.git
cd AMI-KK

# Launch the web demo (API + frontend, single service)
docker compose up
```

Open <http://localhost:5000> in your browser.

---

## Event Reconstruction

Two pretrained networks are available — both run in **inference-only** mode, no retraining needed.

---

### E2VID

**Paper**: Rebecq et al., *"Events-to-Video: Bringing Modern Computer Vision to Event Cameras"*, CVPR 2019 / TPAMI 2021  
**Repo**: <https://github.com/uzh-rpg/rpg_e2vid>

#### Architecture

```
Voxel Grid         Recurrent UNet
(5 × H × W)  ──►  head (Conv)
                    │
                   enc[0]  ConvLSTM  stride=2  →  H/2 ,  64 ch
                   enc[1]  ConvLSTM  stride=2  →  H/4 , 128 ch
                   enc[2]  ConvLSTM  stride=2  →  H/8 , 256 ch
                    │
                  ResBlock × 2  (bottleneck)
                    │
                   dec[0]  ×2 upsample  →  H/4 , 128 ch  ⊕ skip enc[1]
                   dec[1]  ×2 upsample  →  H/2 ,  64 ch  ⊕ skip enc[0]
                   dec[2]  ×2 upsample  →  H   ,  32 ch  ⊕ skip head
                    │
                   pred (1×1 Conv) + Sigmoid
                    │
               Reconstructed Frame (H × W, float32)
```

**Key design choices**:
- Input is a **voxel grid** (5 time bins, bilinear interpolation) — preserves temporal structure within each inter-frame interval.
- **Recurrent hidden states** (ConvLSTM) carry context across frames — crucial for smooth reconstruction of slow-moving content.
- **Sum skip connections** from each encoder level prevent information loss from strided convolutions.
- Checkpoint parameter names match the official rpg_e2vid repo — the pretrained weights load without remapping.

Pretrained weights: `reconstruct/e2vid/pretrained/E2VID_lightweight.pth.tar`

---

### FireNet

**Paper**: Scheerlinck et al., *"Fast Image Reconstruction with an Event Camera"*, WACV 2020  
**Repo**: <https://github.com/cedric-scheerlinck/rpg_e2vid> (firenet branch)

#### Architecture

```
Voxel Grid         FireNet
(5 × H × W)  ──►  head  (Conv → BN → ReLU)
                    │
                   G1  ConvLSTM  (16 ch, full resolution)
                   G2  ConvLSTM
                   G3  ConvLSTM
                    │
                   pred  (1×1 Conv) + Sigmoid
                    │
               Reconstructed Frame (H × W, float32)
```

**Comparison with E2VID**:

| Aspect | E2VID | FireNet |
|--------|-------|---------|
| Architecture | UNet (encoder-decoder) | Linear chain |
| Parameters | ~5 M | ~0.1 M |
| Downsampling | 3× stride-2 conv | None |
| Spatial context | Multi-scale via FPN | Single scale |
| Speed | Slower | **Faster** |
| Quality (typical) | Higher | Good for fast motion |

FireNet trades reconstruction quality for speed — useful when latency matters more than fine detail.

Pretrained weights: `reconstruct/firenet/pretrained/firenet_1000.pth.tar`

---

## Web Demo

Upload a raw event file (`.npy`) and get back a reconstructed video with optional bounding-box overlays.

### Service

| Item | Value |
|------|-------|
| Image | `kkdocking/e2vid:latest` |
| Port | `5000` |
| Frontend | `http://localhost:5000` |
| API docs | `http://localhost:5000/docs` |

```bash
docker compose up
```

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/reconstruct` | Reconstruct frames from events (E2VID or FireNet) |
| `POST` | `/api/event_preview` | Render raw event frames without a model |
| `POST` | `/api/full_job` | Run both reconstruction and event preview in parallel |
| `GET`  | `/api/status/{job_id}` | Poll job progress |
| `GET`  | `/api/video/{job_id}` | Download finished MP4 |
| `GET`  | `/api/frame/{job_id}/{index}` | Stream individual frames during inference |

**`POST /api/reconstruct` form fields:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | `.npy` | required | Event array `(N, 4)` — columns `[t, x, y, p]` |
| `model` | string | `e2vid` | `e2vid` or `firenet` |
| `events_per_frame` | int | `0` | Events per output frame; `0` = auto (`0.35 × W × H`) |
| `coord_file` | text | optional | `coordinates.txt` for ground-truth bbox overlay |

**Coordinate file format** (one bbox per line):
```
13.533198: 1245.77, 410.62, 1281.63, 462.98, 1, Betafpv air75
```

---

## Evaluation

After reconstruction, compare E2VID vs FireNet using YOLOv8n as a frozen baseline detector:

```bash
python evaluation/compare.py \
    --fred_root      data/FRED \
    --e2vid_frames   <path/to/e2vid/output> \
    --firenet_frames <path/to/firenet/output>
```

Sample output:

```
==============================================================
  FRED Detection Comparison
==============================================================
Method                               mAP@0.5     mAP@0.5:0.95    Time (s)
-----------------------------------  ----------  --------------  ----------
E2VID → YOLOv8 (COCO)               0.XXXX      0.XXXX          XX.X
FireNet → YOLOv8 (COCO)             0.XXXX      0.XXXX          XX.X
==============================================================
```

The mAP difference between rows reflects purely reconstruction quality — no detector fine-tuning is involved.

---

## Project Structure

```
AMI-KK/
├── app/
│   ├── server.py                    # FastAPI app (port 5000)
│   └── static/
│       └── index.html               # Single-page frontend
├── data/
│   └── FRED/                        # Mount dataset here
│       ├── train/
│       └── test/
├── evaluation/
│   ├── compare.py                   # E2VID vs FireNet mAP table
│   └── detect_on_frames.py          # YOLOv8 inference + mAP on reconstructed frames
├── notebooks/
│   └── e2vid_colab.ipynb            # Colab notebook for E2VID experiments
├── preprocessing/
│   ├── dataset.py                   # FREDDataset (PyTorch)
│   └── event_processor.py           # events → voxel grid / event frame
├── reconstruct/
│   ├── e2vid/                       # E2VID (rpg_e2vid integration)
│   │   ├── model/                   # Network definition
│   │   ├── utils/                   # Event loading, voxel grid, frame I/O
│   │   ├── pretrained/              # E2VID_lightweight.pth.tar
│   │   ├── image_reconstructor.py
│   │   └── run_reconstruction.py
│   └── firenet/                     # FireNet
│       ├── model/                   # Network definition
│       ├── utils/                   # Shared utilities
│       ├── pretrained/              # firenet_1000.pth.tar
│       ├── image_reconstructor.py
│       ├── run_reconstruction.py
│       └── run_reconstruction_npy.py  # .npy-native entry point (used by server)
├── scripts/
│   ├── convert_events_to_npy.py    # Convert event formats to plain .npy
│   └── download_data.sh            # FRED dataset download
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Requirements

| Component | Version |
|-----------|---------|
| Python | 3.10+ |
| PyTorch | 2.0+ |
| CUDA | 11.8+ (optional — CPU fallback available) |
| Docker + Compose | 24+ |

Install Python dependencies:

```bash
pip install -r requirements.txt
# PyTorch with CUDA (adjust cu121 as needed):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## License

MIT — see `LICENSE`.

---

*AMI 2026 · Hybrid Vision Project*
