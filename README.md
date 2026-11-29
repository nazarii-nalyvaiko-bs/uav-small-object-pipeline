# UAV Small-Object Detection: Data-Centric CV Pipeline & Edge INT8 Quantization

> **Engineering question:** How much can we improve small-object UAV vehicle detection (`<32 px`, `VisDrone2019-DET`) **without increasing model size (`YOLO11n`, 2.6M params, 5.28 MB)** — purely through dataset auditing, cleaning, and train-only synthetic data — and what is the real accuracy/latency tradeoff when quantized to `ONNX INT8` for edge CPU deployment?

<!-- Optional: add 3-min video walkthrough link here before publishing -->
<!-- **3-min Technical Walkthrough:** [Watch on YouTube / Loom](LINK) -->

---

## 1. Key Results (Locked `VisDrone2019-DET val`, 548 images, `imgsz=1024`, `max_det=500`)

All training runs (`v0`, `v1`, `v2`) start from the exact same `yolo11n.pt` weights with identical hyperparameters (`40 epochs`, `imgsz=1024`, `batch=32`, `seed=42`, `cos_lr=True`) and are evaluated on the **same untouched `val` split**.

### Data-Centric Iterations (Model Size Fixed at `5.28 MB`)

| Version | Data Change | `mAP@50` | `mAP@50:95` | `Precision` | `Recall <32px` (unseen seqs) | **`Vehicles <32px` Recall** |
|---|---|---:|---:|---:|---:|---:|
| *`zero-shot` (COCO)* | *Pretrained `yolo11n.pt`, no fine-tuning (`car/truck/bus` only)* | *—* | *—* | *—* | *—* | *`0.2230` (`truck: 3.1%`)* |
| **`v0_raw`** | Naive VisDrone → YOLO conversion | `0.4270` | `0.2528` | `0.5396` | `0.4259` | `0.5807` |
| **`v1_clean`** | + Safe masking of `ignored regions` (40.9% of train) & `<4px` noise filter | `0.4237` | `0.2502` | `0.5247` | `0.4398` (`+1.39%`) | `0.6042` (`+2.35%`) |
| **`v2_synth`** | + 1,600 targeted synthetic frames (`11,193` small `truck/van/bus/car` pasted from `train` only) | `0.4239` | `0.2514` | `0.5353` | **`0.4460`** (`+2.01%`) | **`0.6125`** (`+3.18%`) |

### Edge Export & Quantization (`v2_synth`, `1024×1024`, Apple M5 CPU)

| Format | Model Size | CPU Latency | CPU FPS | Speedup | `mAP@50` | `mAP@50:95` |
|---|---:|---:|---:|---:|---:|---:|
| **`PyTorch FP32`** (`best.pt`) | `5.28 MB` | `68.7 ms` | `14.6` | `1.00×` | `0.4240` | `0.2514` |
| **`ONNX FP32`** (`best.onnx`) | `10.39 MB` | `44.8 ms` | `22.3` | **`1.53×`** | **`0.4256`** | **`0.2522`** |
| **`ONNX INT8 Static PTQ`** (`best_int8.onnx`, 59 Detect-head decode nodes kept `FP32`) | **`3.35 MB`** (`3.1×` smaller) | **`38.0 ms`** | **`26.3`** | **`1.81×`** | `0.4038` (`-2.18%`) | `0.2339` |

---

## 2. Dataset Audit (`01_audit_clean.py`)

Before touching any model, auditing `VisDrone2019-DET` (`6,471` train / `548` val) surfaced four concrete failure traps:

1. **Small objects dominate:** `60.5%` of train boxes (`207,524 / 343,204`) and **`68.6%` of val boxes** (`26,575 / 38,759`) have `sqrt(area) < 32 px`. At default `imgsz=640`, a 20 px vehicle shrinks to ~6 px.
2. **Unmasked `ignored regions` poison training:** `8,813` ignored regions (`class 0`) appear in **`40.9%` of train images (`2,648` frames)**. Standard YOLO converters drop those label rows while leaving real unannotated vehicles in the pixels, penalizing the detector for finding distant cars. In `v1_clean`, we fill ignored regions with neutral gray `(114, 114, 114)` on `train` **while restoring overlapping valid GT pixels**, and keep `val` completely untouched.
3. **Severe vehicle imbalance:** `car: 144,866` vs `van: 24,956` (`5.8×` less), `truck: 12,875` (`11.2×` less), `bus: 5,926` (`24.4×` less).
4. **Sequence overlap in the official split:** Checking video-sequence filename prefixes revealed **24 shared sequences** between official `train` and `val`. We keep the official `val` locked for comparability, and additionally report `Recall <32px` on **unseen sequences only** (`02_train_eval.py`).

![Dataset Audit](assets/01_dataset_stats.png)

---

## 3. Error Analysis (`03_error_analysis.py`)

Evaluating `v1_clean` on locked `val` (`conf=0.25, IoU=0.5, max_det=500`) pinpointed where errors actually occur:

- **`89.1%` of all False Negatives (`13,155 / 14,762`)** are small objects `<32 px` (`7,846` `<16px`, `5,309` `16–32px`, vs only `1,607` `>=32px`).
- **Vehicle miss rates:** `car: 17.7%`, `van: 22.6%`, `bus: 33.9%`, **`truck: 43.1%`**.
- **#1 class confusion:** `van → car` (`680` errors), followed by `truck → car` (`105`).
- **VisDrone `val` label noise exposed visually:** Several top-confidence "Background FPs" (`0.84–0.90`) and "confusions" (`GT=car / Pred=truck 0.92`) are actually **unlabeled or mislabeled real vehicles in `val`** (see blue flatbed truck labeled `car` and unlabeled blue hatchback below).

![Baseline Error Analysis](assets/02_baseline_errors.png)

---

## 4. Targeted Synthetic Data Pipeline (`04_synthetic_gen.py`)

Driven directly by the error analysis above, we built a **strictly train-only** copy-paste compositing pipeline:

- **Zero leakage:** Source crops are extracted **strictly from `train`**, filtered for clean, non-truncated, non-heavily-occluded vehicles (`>=24 px`), then downscaled to `14–34 px`.
- **Sampling weights matched to error rates:** `truck=0.40`, `van=0.35`, `bus=0.20`, `car=0.05` (`1,600` new frames, `11,193` pasted small vehicles).
- **Physical plausibility:** Avoids the top 28% sky band, avoids overlapping existing GT boxes (`IoU == 0`), rejects pasting onto `v1` gray masked zones, applies local luminance alignment, soft feathered alpha borders, and probabilistic directional motion blur + sensor noise.

![Synthetic Samples](assets/03_synthetic_samples.png)

### Qualitative Before / After on Locked `val` (`v0_raw` vs `v2_synth`)

Notice Row 1 (dusk) and Row 2 (distant traffic queue): `v0_raw` stops detecting cars halfway down the road where unmasked `ignored regions` suppressed small-object confidence, while `v2_synth` recovers the full distant vehicle column.

![Before After Val Comparison](assets/04_before_after_val.png)

---

## 5. Honest Engineering Takeaways & Next Steps

### What worked
- **Small-vehicle recall improved monotonically (`+3.18%`, `58.1% → 61.3%`)** and unseen-sequence `<32 px` recall grew **`+2.01%`** on the exact same `5.28 MB` `YOLO11n`.
- **Partial INT8 quantization (`QDQ`, per-channel, train-only 100-frame calibration, 59 `Detect` box-decoding nodes kept `FP32`)** cut model size `3.1×` (`10.39 → 3.35 MB`) and accelerated CPU inference **`1.81×`** (`68.7 → 38.0 ms`) with only `-2.18%` `mAP@50` drop.

### What didn't improve (and why)
- **Overall `mAP@50` stayed flat (`0.427 → 0.424`)**: two real causes — (1) `val` retains `1,378` unmasked `ignored regions` across `62%` of frames plus unlabeled vehicles, so higher distant recall is penalized as lower `Precision` on `val`; (2) naive random placement without road/ground segmentation occasionally places vehicles on non-drivable surfaces (visible in `03_synthetic_samples.png`), and downscaling `bus` to `14–34 px` caused `-1.8%` AP drop on `bus`.

### Concrete next iterations
1. **Road/ground-mask constrained placement + class-specific scale ranges** (keep `bus` `>=28 px`, paste only on drivable surfaces).
2. **Knowledge distillation (`YOLO11m` teacher → `YOLO11n` student)** + **QAT (Quantization-Aware Training)** to recover the `-2.18%` INT8 PTQ drop without increasing edge latency.
3. **SAHI / tiled inference** at high altitudes (`>150 m`) where targets fall below `12 px`.

---

## 6. Reproduce

```bash
# 1. Setup environment (Python 3.12 via uv)
uv sync --python 3.12

# 2. Download VisDrone2019-DET & run audit + v0/v1 dataset prep
uv run src/00_download_visdrone.py
uv run src/01_audit_clean.py

# 3. Train & evaluate v0 (raw) and v1 (cleaned) — GPU recommended (~18 min each on RTX 6000 Ada)
uv run src/02_train_eval.py train --data configs/visdrone_raw.yaml --name v0_raw --epochs 40 --imgsz 1024 --batch 32
uv run src/02_train_eval.py train --data configs/visdrone_clean.yaml --name v1_clean --epochs 40 --imgsz 1024 --batch 32
uv run src/02_train_eval.py eval --weights runs/detect/v0_raw/weights/best.pt --data configs/visdrone_raw.yaml --out runs/eval_v0_raw.json
uv run src/02_train_eval.py eval --weights runs/detect/v1_clean/weights/best.pt --data configs/visdrone_raw.yaml --out runs/eval_v1_clean.json

# 4. Run error analysis on v1_clean
uv run src/03_error_analysis.py --weights runs/detect/v1_clean/weights/best.pt --data configs/visdrone_raw.yaml

# 5. Generate train-only targeted synthetic data & train/eval v2_synth
uv run src/04_synthetic_gen.py --target-classes truck van bus car --class-weights 0.40 0.35 0.20 0.05 --num-images 1600
uv run src/02_train_eval.py train --data configs/visdrone_synth.yaml --name v2_synth --epochs 40 --imgsz 1024 --batch 32
uv run src/02_train_eval.py eval --weights runs/detect/v2_synth/weights/best.pt --data configs/visdrone_raw.yaml --out runs/eval_v2_synth.json

# 6. Export ONNX FP32, run INT8 static PTQ, and benchmark on CPU
uv run src/05_export_quantize.py --weights runs/detect/v2_synth/weights/best.pt --data configs/visdrone_raw.yaml
```
