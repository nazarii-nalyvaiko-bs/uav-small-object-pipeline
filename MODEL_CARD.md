# Model Card: `uav-small-object-pipeline` (YOLO11n VisDrone-DET Edge Detector)

## 1. Model Overview
- **Task:** Aerial (UAV) small & distant vehicle/object detection (10 VisDrone classes; primary KPI: `Vehicles <32px Recall` across `car`, `van`, `truck`, `bus`).
- **Base Architecture:** `YOLO11n` (2.6M parameters, `5.28 MB` PyTorch FP32, `3.35 MB` ONNX INT8 Static PTQ).
- **Input Contract:** Static `1×3×1024×1024` RGB `float32` normalized to `[0, 1]` with aspect-ratio-preserving letterbox (`pad = 114`).
- **Output Contract:** `1×14×21504` `float32` (`4` box coordinates `[cx, cy, w, h]` + `10` class probabilities across P3/P4/P5 strides `[8, 16, 32]`).
- **Intended Deployment:** Onboard edge CPU / ARM / NVIDIA Jetson perception pipelines for daylight UAV reconnaissance and target cueing.

## 2. Training & Evaluation Data
- **Dataset:** `VisDrone2019-DET` (`6,471` train images / `548` locked validation images, `10` object classes).
- **Audited Failure Modes & Mitigations:**
  - **Small-object skew:** `68.6%` of val targets have `sqrt(area) < 32 px`; trained and evaluated at `imgsz=1024` (vs default `640`) so a `20 px` vehicle retains ~`14 px` instead of collapsing to `6 px`.
  - **Ignored-region poisoning:** `40.9%` of train frames contain unannotated `ignored regions`. Masked with neutral gray `(114, 114, 114)` on `train` only while restoring overlapping valid ground-truth boxes; `val` left 100% untouched.
  - **Sequence overlap leakage:** Audited video-sequence prefixes and found **24 shared video sequences** between official `train` and `val`. Official `val` is kept locked for comparability, while **unseen-sequence `<32px` Recall** is tracked separately as the true generalization metric.
  - **Class imbalance (`11.2×` car:truck):** Generated `1,600` train-only OpenCV copy-paste synthetic frames (`11,193` pasted small vehicles with luminance alignment, feathered alpha masks, motion blur, and sensor noise) with zero validation leakage.

## 3. Quantitative Performance (Locked Val, `1024×1024`, `max_det=500`)

| Variant | Weights | `mAP@50` | `mAP@50:95` | `Precision` | `Unseen-Seq <32px Recall` | `Vehicles <32px Recall` |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot COCO `YOLO11n` | `5.28 MB` | - | - | - | - | `22.30%` |
| `v0_raw` (naive VisDrone) | `5.28 MB` | `0.4270` | `0.2528` | `0.5396` | `42.59%` | `58.07%` |
| `v1_clean` (+ ignored masking) | `5.28 MB` | `0.4237` | `0.2502` | `0.5247` | `43.98%` | `60.42%` |
| `v2_synth` (+ train-only synthetic) | `5.28 MB` | `0.4239` | `0.2514` | `0.5353` | `44.60%` | **`61.25%`** |
| `teacher_11s` (`YOLO11s` teacher ceiling) | `18.32 MB` | **`0.4955`** | **`0.3005`** | **`0.6008`** | **`53.38%`** | **`68.87%`** |
| `v3_distill_11n` (`11s -> 11n` CWD + Logit KD) | `5.28 MB` | `0.4219` | `0.2503` | **`0.5481`** | **`44.77%`** | `60.99%` |
| `v2_synth` ONNX INT8 Static PTQ | `3.35 MB` | `0.4038` | `0.2339` | - | - | - |

**Controlled KD Ablation Note:** Online CWD (`P3=0.50, P4=0.30, P5=0.20`, `cwd_weight=10.0`) + Foreground-Masked Logit KD (`logit_weight=1.0`) over 40 epochs raised `YOLO11n` `Precision` by **`+1.28%`** (`0.5353 -> 0.5481`, highest among all `5.28 MB` runs) and `Unseen-Seq <32px Recall` to a new best (`44.77%`, `+2.18%` over `v0_raw`), while `mAP@50` remained flat (`0.4219` vs `0.4239`) despite the `+7.16%` teacher ceiling. Root cause: constant KD loss during the final 10 `close_mosaic` epochs acts as a regularizer rather than allowing final box-loss convergence, and `YOLO11n`'s 64-channel P3 neck hits a capacity ceiling at `1024px`. `v2_synth` remains the default edge checkpoint while `v3_distill_11n` is preferred when lower false-alarm rate (`+1.28%` precision) is prioritized.

## 4. Edge Quantization & C++17 ONNX Runtime Verification (Apple Silicon CPU, `1024×1024`, 40 runs)
- **Quantization Policy:** Static INT8 PTQ (`QDQ`, `QUInt8` activations, `QInt8` per-channel weights, `MinMax` calibration on `100` train-only frames). All `59` non-Conv Detect-head box/DFL decoding ops (`model.23`) are pinned to `FP32` to prevent catastrophic `<32px` localization collapse.
- **C++17 Parity vs Python ONNX Runtime (exact same input tensor):**
  - `ONNX FP32`: `84/84` detections, `25/25` top class matches, max confidence diff `4.9e-5`, max box diff `0.0001 px`.
  - `ONNX INT8`: `95` vs `96` detections (1 boundary threshold tie), IoU-matched top-24 max confidence diff `4.9e-5`, max box diff `0.0000 px`.

| Runtime & Format | Model Size | Inference Mean / p95 | Decode + NMS | End-to-End (Infer + NMS) | E2E FPS |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 (Python) | `5.28 MB` | `68.7 ms` | — | — | `14.6` |
| Python ONNX Runtime FP32 | `10.39 MB` | `38.37 / 39.66 ms` | `13.05 ms` | `51.42 ms` | `19.45` |
| **C++17 ONNX Runtime FP32** | `10.39 MB` | `58.71 / 61.29 ms` | **`0.10 ms`** | `58.82 ms` | `17.00` |
| Python ONNX Runtime INT8 | `3.35 MB` | `28.34 / 30.72 ms` | `15.27 ms` | `43.61 ms` | `22.93` |
| **C++17 ONNX Runtime INT8** | **`3.35 MB`** | `35.11 / 37.72 ms` | **`0.10 ms`** | **`35.21 ms`** | **`28.40`** |

*Pure C++17 bilinear letterbox + NCHW normalization takes `3.75 ms` on a full VisDrone frame. C++ decode + class-aware NMS cuts postprocessing latency by **159×** (`15.27 ms -> 0.096 ms`), lifting end-to-end INT8 throughput to **28.4 FPS** with tight p95 tail latency (`37.7 ms`).*

## 5. Known Limitations & Risks
- **Daylight RGB only:** Not validated on thermal (LWIR/MWIR) or night/low-light imagery without domain adaptation.
- **No temporal state in standalone detector:** Single-frame detection drops under motion blur or brief occlusion; pair with Kalman + ByteTrack / CSRT temporal tracking (`uav-last-mile-tracking`).
- **INT8 mAP tradeoff (`-2.18%`):** Static PTQ loses `~2.2%` `mAP@50` on tiny targets; recover via QAT or FP16 on NVIDIA Jetson TensorRT where Tensor Cores accelerate FP16 natively.
- **Bus class scale tradeoff:** Pasting `14–34 px` buses slightly shifted bus scale bias; keep synthetic object size distributions class-conditioned in future iterations.
