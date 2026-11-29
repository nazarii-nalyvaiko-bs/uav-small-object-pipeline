#!/usr/bin/env bash
# Run on Massed Compute GPU (Linux + CUDA) to train & evaluate v0 (raw) and v1 (cleaned).
# Usage: bash scripts/gpu_run_v0_v1.sh
set -euo pipefail

echo "=== 1. Check GPU ==="
nvidia-smi

echo "=== 2. Install Python dependencies ==="
pip install -q --upgrade pip
pip install -q "ultralytics>=8.3.0" "opencv-python-headless>=4.10.0" "matplotlib>=3.9.0" "pyyaml>=6.0.2" "tqdm>=4.66.0" "scipy>=1.13.0"

echo "=== 3. Download & audit VisDrone (fast datacenter net) ==="
python3 -u src/00_download_visdrone.py
python3 -u src/01_audit_clean.py

echo "=== 4. Train v0 (raw VisDrone, YOLO11n, imgsz=1024, 40 epochs) ==="
python3 -u src/02_train_eval.py train \
  --data configs/visdrone_raw.yaml \
  --name v0_raw \
  --epochs 40 \
  --imgsz 1024 \
  --batch 32 \
  --seed 42 \
  --device 0 \
  --workers 8

echo "=== 5. Train v1 (cleaned VisDrone, identical hyperparams) ==="
python3 -u src/02_train_eval.py train \
  --data configs/visdrone_clean.yaml \
  --name v1_clean \
  --epochs 40 \
  --imgsz 1024 \
  --batch 32 \
  --seed 42 \
  --device 0 \
  --workers 8

echo "=== 6. Evaluate BOTH on the exact same locked val ==="
python3 -u src/02_train_eval.py eval \
  --weights runs/detect/v0_raw/weights/best.pt \
  --data configs/visdrone_raw.yaml \
  --imgsz 1024 \
  --device 0 \
  --out runs/eval_v0_raw.json

python3 -u src/02_train_eval.py eval \
  --weights runs/detect/v1_clean/weights/best.pt \
  --data configs/visdrone_raw.yaml \
  --imgsz 1024 \
  --device 0 \
  --out runs/eval_v1_clean.json

echo "=== DONE! Download runs/detect/v0_raw/weights/best.pt, runs/detect/v1_clean/weights/best.pt, and runs/eval_*.json, then TERMINATE GPU! ==="
