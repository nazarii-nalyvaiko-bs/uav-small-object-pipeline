#!/usr/bin/env bash
# Run on Massed Compute GPU to generate v2_synth (data-driven from v1 error analysis) and train+eval v2.
set -euo pipefail

echo "=== 1. Generate targeted synthetic data (truck=0.40, van=0.35, bus=0.20, car=0.05) ==="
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

echo "=== 2. Train v2_synth (identical hyperparams to v0/v1) ==="
python3 -u src/02_train_eval.py train \
  --data configs/visdrone_synth.yaml \
  --name v2_synth \
  --epochs 40 \
  --imgsz 1024 \
  --batch 32 \
  --seed 42 \
  --device 0 \
  --workers 8

echo "=== 3. Evaluate v2_synth on the exact same locked val ==="
python3 -u src/02_train_eval.py eval \
  --weights runs/detect/v2_synth/weights/best.pt \
  --data configs/visdrone_raw.yaml \
  --imgsz 1024 \
  --device 0 \
  --out runs/eval_v2_synth.json

echo "=== V2 DONE! ==="
