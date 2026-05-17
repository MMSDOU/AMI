# First Trial Summary: Available Split

This summary records the first completed baseline runs on the currently available FRED split on the AutoDL server.

## Results

| Method | mAP@0.5 | mAP@0.5:0.95 | Notes |
|---|---:|---:|---|
| Event-only YOLOv8s-p2 | 0.4975 | 0.2471 | Better single-modality result in this first trial |
| RGB-only YOLOv8s-p2 | 0.3393 | 0.1181 | Lower result; drones are very small in RGB |

## Notes

These results are based on the available server-side split and should not be directly compared with the original held-out 101/102 test result. The goal of this first trial was to verify the preprocessing, dataset build, and training pipeline.
