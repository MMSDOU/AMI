# Full Event-only Result: 100 Train Sequences

This document records the completed full Event-only training run after the full FRED train set was repaired, extracted, and preprocessed.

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
| Training output directory | runs/detect/runs/detect/full_event_100seq |

## Dataset

This run used the completed 100-sequence train set after manual dataset repair and preprocessing.

| Item | Value |
|---|---:|
| Available train sequences | 100 |
| Completed epochs | 50 |
| Model checkpoint saved | yes |
| best.pt saved | yes |
| last.pt saved | yes |

## Best Epoch Result

The best epoch is selected by the highest validation mAP@0.5.

| Metric | Value |
|---|---:|
| Best epoch | 3 |
| Precision | 0.48714 |
| Recall | 0.75675 |
| mAP@0.5 | 0.48183 |
| mAP@0.5:0.95 | 0.22382 |

## Last Epoch Result

| Metric | Value |
|---|---:|
| Last epoch | 50 |
| Precision | 0.51781 |
| Recall | 0.59387 |
| mAP@0.5 | 0.43558 |
| mAP@0.5:0.95 | 0.21415 |

## Weight Paths

| Checkpoint | Path |
|---|---|
| Best weight | runs/detect/runs/detect/full_event_100seq/weights/best.pt |
| Last weight | runs/detect/runs/detect/full_event_100seq/weights/last.pt |

## Notes

The full Event-only model completed all 50 epochs successfully. The best validation mAP@0.5 was reached early at epoch 3, while the final epoch had slightly lower mAP but higher precision. This suggests that the model started to overfit or lose recall after the early best checkpoint.

The best checkpoint should be used for later evaluation and fusion experiments:

runs/detect/runs/detect/full_event_100seq/weights/best.pt
