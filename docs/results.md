# Experiment Results

All experiments evaluated on FRED val/test data. mAP is COCO-style.

## Baseline — RGB-only YOLOv8s-p2

Val column = metrics on val split (seqs 3,5,9,11,12). Test column = metrics on held-out test seqs 101+102.

| Run | Train seqs | Val seqs | Epochs | val mAP@0.5 | val P | val R | **test mAP@0.5** | test P | test R | Notes |
|-----|------------|---------|--------|-------------|-------|-------|------------------|--------|--------|-------|
| smoke-train | 0 (leaky) | 0 (leaky) | 10 | 0.448 | 0.443 | 0.669 | n/a | n/a | n/a | Leaky split — proves harness only, not a valid result |
| baseline-v1 | 0–8 | 9 | 30 | 0.094 | 0.370 | 0.126 | **0.040** | 0.274 | 0.052 | Phase 2 honest baseline; best val at epoch 2 |
| baseline-v3 | 0,1,2,4,6,7,8,10,13,14,15 | 3,5,9,11,12 | 50 | 0.278 | 0.553 | 0.365 | **0.081** | 0.089 | 0.297 | YOLOv8s-p2 + SGD lr=0.001 + cos-lr; best epoch 11 |

## Phase 4 — Event-only and Hybrid Fusion

Strategy: FRED paper (Magrini et al., ACMMM 2025) shows event-only YOLO scores 0.877 mAP@0.5
vs RGB-only 0.352 — event is the dominant modality. Trained event-only first; NMS late-fusion
adds complementary RGB signal on top.

### Event-only — YOLOv8s-p2 on Event/Frames

| Run | Train seqs | Val seqs | Epochs | val mAP@0.5 | val P | val R | **test mAP@0.5** | test P | test R | Notes |
|-----|------------|----------|--------|-------------|-------|-------|------------------|--------|--------|-------|
| baseline_event_v1 | 0,1,2,4,6,7,8,10,13,14,15 | 3,5,9,11,12 | 30 | **0.804** | 0.828 | 0.764 | **0.750** | 0.809 | 0.735 | YOLOv8s-p2 SGD lr=0.001 cos-lr batch=16; best epoch 30 |

**Event-only is 9.3× better than RGB on test (0.750 vs 0.081).**

### Hybrid Late-Fusion — NMS merge of RGB v3 + Event v1

| Run | Fusion type | test mAP@0.5 | mAR@100 | Notes |
|-----|-------------|--------------|---------|-------|
| hybrid-late | NMS-merge (IoU=0.5) of baseline_v3 + baseline_event_v1 | **0.703** | 0.847 | Evaluated via custom timestamp-paired pipeline (`src/training/evaluate_fusion.py`) on 6848 paired frames |

**Fusion underperforms event-only** by 4.3 mAP points. Reason: RGB precision is so low
(0.089) that merging RGB false positives into event predictions hurts overall AP more
than it helps recover missed drones. Same finding as Magrini et al. ACMMM 2025 (their
ER-DETR fusion 0.786 < event-only YOLO 0.877).

### Apples-to-apples on the same evaluation pipeline (6848 paired test frames, IoU=0.5)

| Method | mAP@0.5 | mAR@100 |
|--------|---------|---------|
| RGB-only   | 0.030 | 0.213 |
| **Event-only** | **0.746** | **0.878** |
| Late Fusion | 0.703 | 0.847 |

## Summary — best result per modality

| Method | Modality | test mAP@0.5 | test P | test R |
|--------|----------|-------------|--------|--------|
| baseline-v3 | RGB only | 0.081 | 0.089 | 0.297 |
| **baseline_event_v1** | Event only | **0.750** | **0.809** | **0.735** |
| hybrid-late | RGB + Event (fusion) | 0.703 | — | — |

**Winning method: event-only YOLOv8s-p2.** Fusion implemented and offered in the
web UI for comparison, but is not the recommended deployment configuration.

## Event Reconstruction — Phase 5 (planned)

| Run | Reconstruction | Sequences | Epochs | mAP@0.5 |
|-----|----------------|-----------|--------|---------|
| e2vid-baseline | E2VID | TBD | TBD | — |
| second-method  | TBD | TBD | TBD | — |

## Weights location

| Experiment | Path |
|---|---|
| smoke-train | `runs/detect/runs/baseline_smoke/weights/best.pt` |
| baseline-v1 | `runs/detect/runs/baseline_v1/weights/best.pt` |
| baseline-v3 | `runs/detect/runs/detect/baseline_v3-2/weights/best.pt` |
| baseline_event_v1 | `runs/detect/runs/detect/baseline_event_v1-2/weights/best.pt` |
