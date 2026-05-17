#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/root/autodl-tmp/ami-group3"
FRED_DIR="/root/autodl-tmp/FRED"

TRAIN_ZIP_DIR="$FRED_DIR/raw_zips/train"
TEST_ZIP_DIR="$FRED_DIR/raw_zips/test"

TRAIN_DIR="$FRED_DIR/train"
TEST_DIR="$FRED_DIR/test"

LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"

# Current available split
TRAIN_ALL=(0 1 2 3 7 10 11 13 14 15 16 17 18 19 22 23)
TRAIN_IDS=(0 1 2 7 10 11 13 14 15 19 22)
VAL_IDS=(3 16 17 18 23)
TEST_IDS=(154 162)

cd "$PROJECT_DIR"

echo "============================================================"
echo "[START] first trial available split at $(date)"
echo "Project: $PROJECT_DIR"
echo "FRED:    $FRED_DIR"
echo "============================================================"

echo
echo "===== Step 0: check required project files ====="
test -f scripts/build_dataset.py
test -f scripts_local/generate_yolo_from_coordinates.py
test -f src/training/train.py
test -f src/training/evaluate.py

mkdir -p data/raw
ln -s "$FRED_DIR" data/raw/FRED 2>/dev/null || true

echo
echo "===== Step 1: check required zip files ====="

for i in "${TRAIN_ALL[@]}"; do
    test -s "$TRAIN_ZIP_DIR/${i}.zip" || {
        echo "ERROR: missing train/${i}.zip"
        exit 1
    }
    echo "[OK] train/${i}.zip"
done

for i in "${TEST_IDS[@]}"; do
    test -s "$TEST_ZIP_DIR/${i}.zip" || {
        echo "ERROR: missing test/${i}.zip"
        exit 1
    }
    echo "[OK] test/${i}.zip"
done

echo
echo "===== Step 2: unzip required sequences ====="

mkdir -p "$TRAIN_DIR" "$TEST_DIR"

for i in "${TRAIN_ALL[@]}"; do
    if [ -d "$TRAIN_DIR/$i" ]; then
        echo "[SKIP] train/$i already extracted"
    else
        echo "[UNZIP] train/$i"
        unzip -q -n "$TRAIN_ZIP_DIR/${i}.zip" -d "$TRAIN_DIR"
    fi
done

for i in "${TEST_IDS[@]}"; do
    if [ -d "$TEST_DIR/$i" ]; then
        echo "[SKIP] test/$i already extracted"
    else
        echo "[UNZIP] test/$i"
        unzip -q -n "$TEST_ZIP_DIR/${i}.zip" -d "$TEST_DIR"
    fi
done

echo
echo "===== Step 3: generate YOLO labels from coordinates ====="

python scripts_local/generate_yolo_from_coordinates.py \
  --fred-root data/raw/FRED \
  --split train \
  --seqs "${TRAIN_ALL[@]}" \
  2>&1 | tee "$LOG_DIR/preprocess_train_available.log"

python scripts_local/generate_yolo_from_coordinates.py \
  --fred-root data/raw/FRED \
  --split test \
  --seqs "${TEST_IDS[@]}" \
  2>&1 | tee "$LOG_DIR/preprocess_test_available.log"

echo
echo "===== Step 4: build RGB and Event Ultralytics datasets ====="

python scripts/build_dataset.py \
  --fred-root data/raw/FRED \
  --modality rgb \
  --train "${TRAIN_IDS[@]}" \
  --val "${VAL_IDS[@]}" \
  --test-split \
  2>&1 | tee "$LOG_DIR/build_rgb_available.log"

python scripts/build_dataset.py \
  --fred-root data/raw/FRED \
  --modality event \
  --train "${TRAIN_IDS[@]}" \
  --val "${VAL_IDS[@]}" \
  --test-split \
  2>&1 | tee "$LOG_DIR/build_event_available.log"

echo
echo "===== Step 5: verify processed dataset counts ====="

echo "[RGB counts]"
find data/processed/yolo_rgb/images/train -type f | wc -l
find data/processed/yolo_rgb/labels/train -type f | wc -l
find data/processed/yolo_rgb/images/val -type f | wc -l
find data/processed/yolo_rgb/labels/val -type f | wc -l
find data/processed/yolo_rgb/images/test -type f | wc -l || true
find data/processed/yolo_rgb/labels/test -type f | wc -l || true

echo "[Event counts]"
find data/processed/yolo_event/images/train -type f | wc -l
find data/processed/yolo_event/labels/train -type f | wc -l
find data/processed/yolo_event/images/val -type f | wc -l
find data/processed/yolo_event/labels/val -type f | wc -l
find data/processed/yolo_event/images/test -type f | wc -l || true
find data/processed/yolo_event/labels/test -type f | wc -l || true

echo
echo "===== Step 6: check GPU ====="

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    raise SystemExit("ERROR: No GPU available. Switch AutoDL to GPU mode before training.")
PY

echo
echo "===== Step 7: train Event-only model ====="

python -m src.training.train \
  --data data/processed/yolo_event/data.yaml \
  --model yolov8s-p2.yaml \
  --pretrained ./yolov8s.pt \
  --lr0 0.001 \
  --epochs 50 \
  --batch 8 \
  --imgsz 640 \
  --device 0 \
  --cos-lr \
  --name baseline_event_available_trial \
  2>&1 | tee "$LOG_DIR/train_event_available_trial.log"

echo
echo "===== Step 8: train RGB-only model ====="

python -m src.training.train \
  --data data/processed/yolo_rgb/data.yaml \
  --model yolov8s-p2.yaml \
  --pretrained ./yolov8s.pt \
  --lr0 0.001 \
  --epochs 50 \
  --batch 8 \
  --imgsz 640 \
  --device 0 \
  --cos-lr \
  --name baseline_rgb_available_trial \
  2>&1 | tee "$LOG_DIR/train_rgb_available_trial.log"

echo
echo "===== Step 9: evaluate Event-only model ====="

python -m src.training.evaluate \
  --weights runs/detect/baseline_event_available_trial/weights/best.pt \
  --data data/processed/yolo_event/data.yaml \
  --split test \
  --device 0 \
  --out docs/results/event_available_trial_test.json \
  2>&1 | tee "$LOG_DIR/evaluate_event_available_trial.log"

echo
echo "===== Step 10: evaluate RGB-only model ====="

python -m src.training.evaluate \
  --weights runs/detect/baseline_rgb_available_trial/weights/best.pt \
  --data data/processed/yolo_rgb/data.yaml \
  --split test \
  --device 0 \
  --out docs/results/rgb_available_trial_test.json \
  2>&1 | tee "$LOG_DIR/evaluate_rgb_available_trial.log"

echo
echo "===== Step 11: fusion sanity check ====="

find runs/detect -name best.pt -type f | sort

python - <<'PY'
from pathlib import Path
from src.models.fusion import LateFusionDetector

rgb = Path("runs/detect/baseline_rgb_available_trial/weights/best.pt")
event = Path("runs/detect/baseline_event_available_trial/weights/best.pt")

print("rgb weight exists:", rgb.exists(), rgb)
print("event weight exists:", event.exists(), event)

if not rgb.exists() or not event.exists():
    raise SystemExit("ERROR: Missing RGB/Event weights for fusion.")

detector = LateFusionDetector(
    rgb_weights=rgb,
    event_weights=event,
    confidence=0.25,
    iou_threshold=0.5,
    device="cuda:0",
)

print("Fusion detector initialized successfully.")
PY

echo
echo "============================================================"
echo "[DONE] first trial available split finished at $(date)"
echo "Logs saved in: $LOG_DIR"
echo "============================================================"
