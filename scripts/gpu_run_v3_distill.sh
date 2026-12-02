#!/usr/bin/env bash
# Run on Massed Compute GPU:
#   1) Rebuild VisDrone v1_clean + v2_synth datasets deterministically (seed=42)
#   2) Train YOLO11s teacher (40 epochs, 1024px) & eval on locked val
#   3) Distill YOLO11s -> YOLO11n student via CWD (P3-weighted) + Foreground Logit KD
#   4) Eval distilled student on exact same locked val
set -euo pipefail

echo "=== [1/5] Download & prepare VisDrone v1_clean + v2_synth ==="
if [ ! -d "data/raw/VisDrone2019-DET-val" ]; then
  python3 -u src/00_download_visdrone.py
fi
if [ ! -d "data/v1_clean/images/train" ]; then
  python3 -u src/01_audit_clean.py
fi
if [ ! -d "data/v2_synth/images/train" ]; then
  python3 -u src/04_synthetic_gen.py \
    --target-classes truck van bus car \
    --class-weights 0.40 0.35 0.20 0.05 \
    --num-images 1600 \
    --min-pastes 4 \
    --max-pastes 10 \
    --min-size 14 \
    --max-size 34 \
    --blur-prob 0.35 \
    --noise-prob 0.30 \
    --seed 42
fi

echo "=== [2/5] Train YOLO11s teacher (40 epochs, imgsz=1024) ==="
python3 -u src/07_distill_train.py teacher \
  --model yolo11s.pt \
  --data configs/visdrone_synth.yaml \
  --name teacher_11s \
  --epochs 40 \
  --imgsz 1024 \
  --batch 16 \
  --seed 42 \
  --device 0 \
  --workers 8

echo "=== [3/5] Evaluate YOLO11s teacher on locked val ==="
python3 -u src/02_train_eval.py eval \
  --weights runs/detect/teacher_11s/weights/best.pt \
  --data configs/visdrone_raw.yaml \
  --imgsz 1024 \
  --device 0 \
  --out runs/eval_teacher_11s.json

echo "=== [4/5] Distill YOLO11s -> YOLO11n student (CWD + Logit KD, 40 epochs) ==="
python3 -u src/07_distill_train.py distill \
  --teacher runs/detect/teacher_11s/weights/best.pt \
  --student yolo11n.pt \
  --data configs/visdrone_synth.yaml \
  --name v3_distill_11n \
  --epochs 40 \
  --imgsz 1024 \
  --batch 24 \
  --seed 42 \
  --device 0 \
  --workers 8 \
  --cwd-weight 10.0 \
  --logit-weight 1.0

echo "=== [5/5] Evaluate distilled YOLO11n on exact same locked val ==="
python3 -u src/02_train_eval.py eval \
  --weights runs/detect/v3_distill_11n/weights/best.pt \
  --data configs/visdrone_raw.yaml \
  --imgsz 1024 \
  --device 0 \
  --out runs/eval_v3_distill_11n.json

echo "=== ALL DISTILLATION RUNS COMPLETE ==="
