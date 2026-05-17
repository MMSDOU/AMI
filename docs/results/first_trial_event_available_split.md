# First Trial: Event-only Available Split

This run used the available FRED train/test sequences on the AutoDL server.

## Model

- Modality: Event-only
- Model: YOLOv8s-p2
- Pretrained weights: yolov8s.pt
- Epochs: 50
- Batch size: 8
- Image size: 640
- Device: NVIDIA GeForce RTX 5090

## Dataset

- Train images: 37017
- Validation images: 19820
- Test images: 7174

## Final validation result

- mAP@0.5: 0.4975
- mAP@0.5:0.95: 0.2471

## Notes

This is the first completed Event-only baseline run after fixing the local preprocessing pipeline and dataset structure issues. The result is based on the currently available split and should not be directly compared with the original held-out 101/102 test result.
