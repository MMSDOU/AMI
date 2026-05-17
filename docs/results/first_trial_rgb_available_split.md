# First Trial: RGB-only Available Split

This run used the available FRED train/test sequences on the AutoDL server.

## Model

- Modality: RGB-only
- Model: YOLOv8s-p2
- Pretrained weights: yolov8s.pt
- Epochs: 50
- Batch size: 8
- Image size: 640
- Device: NVIDIA GeForce RTX 5090

## Dataset

- Validation images: 19820
- Validation instances: 14748

## Final validation result

- mAP@0.5: 0.3393
- mAP@0.5:0.95: 0.1181

## Notes

This is the first completed RGB-only baseline run on the currently available split. The RGB-only result is lower than the Event-only result, which is expected because the drones are very small in RGB frames and false positives are more likely.
