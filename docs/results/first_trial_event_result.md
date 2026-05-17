# First Trial Event-only Result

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

## Event-only Training Setup

| Parameter | Value |
|---|---|
| Modality | Event-only |
| Data yaml | data/processed/yolo_event/data.yaml |
| Model | yolov8s-p2.yaml |
| Pretrained | yolov8s.pt |
| Run name | baseline_event_available_trial-2 |

## Final Validation Result

| Metric | Value |
|---|---:|
| Precision | 0.542 |
| Recall | 0.709 |
| mAP@0.5 | 0.4975 |
| mAP@0.5:0.95 | 0.2471 |

## Best Weight Path on Server

runs/detect/runs/detect/baseline_event_available_trial-2/weights/best.pt

## Notes

The Event-only baseline performed better than the RGB-only baseline in this first trial. Visual inspection of generated labels suggests that Event labels are generally aligned with visible event targets. The relatively low precision is likely related to small-object detection difficulty and false positives from event-frame noise.
