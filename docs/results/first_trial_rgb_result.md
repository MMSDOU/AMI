# First Trial RGB-only Result

## Environment

| Item | Value |
|---|---|
| Server | AutoDL / SeeTeaCloud remote server |
| GPU | NVIDIA GeForce RTX 5090 |
| CUDA reported by PyTorch | 12.8 |
| PyTorch | 2.8.0+cu128 |
| Ultralytics | 8.4.45 |
| Model architecture | YOLOv8s-p2 |
| Pretrained weight | yolov8s.pt |
| Image size | 640 |
| Batch size | 8 |
| Epochs | 50 |
| Learning rate | 0.001 |
| LR schedule | cosine learning rate |

## Dataset Split Used in First Trial

| Split | Sequence IDs |
|---|---|
| Train | 0, 1, 2, 7, 10, 11, 13, 14, 15, 19, 22 |
| Validation | 3, 16, 17, 18, 23 |
| Test | 154, 162 |

## Dataset Size After Build

| Split | Images |
|---|---:|
| Train | 37017 |
| Validation | 19820 |
| Test | 7174 |
| Total | 60612 |

This first trial used the available local FRED split after manual dataset repair and preprocessing. The validation split is not the same as the original held-out 101/102 test split, so the result should not be directly compared with the original project result table.

## RGB-only Training Setup

| Parameter | Value |
|---|---|
| Modality | RGB-only |
| Data yaml | data/processed/yolo_rgb/data.yaml |
| Model | yolov8s-p2.yaml |
| Pretrained | yolov8s.pt |
| Run name | baseline_rgb_available_trial |

## Final Validation Result

| Metric | Value |
|---|---:|
| Precision | 0.477 |
| Recall | 0.317 |
| mAP@0.5 | 0.3393 |
| mAP@0.5:0.95 | 0.1181 |

## Best Weight Path on Server

runs/detect/runs/detect/baseline_rgb_available_trial/weights/best.pt

## Notes

The RGB-only result is lower than the Event-only result. This is expected because drones are very small in RGB frames and are easily confused with background objects, sky noise, and distant visual structures.
