# Full Event-only Result: 100 Train Sequences

## Setup

| Item | Value |
|---|---|
| Modality | Event-only |
| Model | YOLOv8s-p2 |
| Pretrained weight | yolov8s.pt |
| Epochs | 50 |
| Batch size | 8 |
| Image size | 640 |
| Learning rate | 0.001 |
| LR schedule | cosine learning rate |
| Run name | full_event_100seq |

## Weight Path

runs/detect/runs/detect/full_event_100seq/weights/best.pt

## Notes

This run used the completed 100-sequence train set after manual dataset repair and preprocessing. The model completed all 50 epochs and saved both best.pt and last.pt.
