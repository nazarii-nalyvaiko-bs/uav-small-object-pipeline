"""Block 5: Export YOLO11n to ONNX FP32, apply INT8 Static PTQ (onnxruntime), and benchmark CPU latency vs mAP.

Key production quantization detail:
- Calibration images are sampled STRICTLY from `train` (zero val leakage).
- Quantizing the final Detect box-decoding head (`model.23` DFL/bbox ops) to INT8 destroys localization
  on <32px objects. We keep backbone + neck Convs in INT8 (QDQ format) and exclude the final decode tail
  from quantization — standard edge deployment practice.

Usage:
  python src/05_export_quantize.py \
    --weights runs/detect/v2_synth/weights/best.pt \
    --data configs/visdrone_raw.yaml \
    --calib-dir data/v1_clean/images/train \
    --imgsz 1024 \
    --calib-count 100 \
    --out runs/onnx_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def letterbox_preprocess(img_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    """Standard YOLO letterbox + BGR->RGB + [0,1] + NCHW float32 preprocessing."""
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(chw, axis=0)


class TrainCalibrationReader(CalibrationDataReader):
    """Feeds train-only calibration images into ONNXRuntime static PTQ."""

    def __init__(self, image_paths: list[Path], input_name: str, imgsz: int):
        self.image_paths = image_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = iter(self.image_paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        while True:
            try:
                p = next(self._iter)
            except StopIteration:
                return None
            img = cv2.imread(str(p))
            if img is None:
                continue
            return {self.input_name: letterbox_preprocess(img, self.imgsz)}

    def rewind(self) -> None:
        self._iter = iter(self.image_paths)


def find_detect_head_tail_nodes(onnx_path: Path) -> list[str]:
    """Exclude final Detect bbox/DFL decode ops in model.23 from INT8 to preserve small-box accuracy."""
    model = onnx.load(str(onnx_path))
    excluded = []
    for node in model.graph.node:
        name = node.name or ""
        # Keep Conv layers quantized, exclude final DFL/decoding math in the Detect head (model.23)
        if "/model.23/" in name and node.op_type not in ("Conv",):
            excluded.append(name)
        elif node.op_type in ("Sigmoid", "Softmax", "Concat", "Reshape", "Transpose", "Split"):
            if "/model.23/" in name:
                excluded.append(name)
    return sorted(set(excluded))


def benchmark_ort_cpu(onnx_path: Path, imgsz: int, warmup: int = 5, runs: int = 30) -> float:
    """Measure pure ONNXRuntime CPU inference latency (ms/frame)."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {input_name: dummy})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {input_name: dummy})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
    return round(elapsed_ms, 2)


def benchmark_pytorch_cpu(pt_path: Path, imgsz: int, warmup: int = 3, runs: int = 15) -> float:
    """Measure PyTorch CPU inference latency (ms/frame)."""
    import torch

    model = YOLO(str(pt_path)).model.to("cpu").eval()
    dummy = torch.rand(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
    return round((time.perf_counter() - t0) * 1000.0 / runs, 2)


def eval_ultralytics_map(model_path: Path, data_yaml: str, imgsz: int, device: str = "cpu") -> dict:
    model = YOLO(str(model_path), task="detect")
    m = model.val(data=data_yaml, imgsz=imgsz, split="val", max_det=500, device=device, verbose=False, plots=False)
    return {
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX FP32 + INT8 Static PTQ and benchmark.")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--data", default=str(ROOT / "configs" / "visdrone_raw.yaml"))
    parser.add_argument("--calib-dir", default=str(ROOT / "data" / "v1_clean" / "images" / "train"))
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--calib-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "runs" / "onnx_benchmark.json"))
    args = parser.parse_args()

    pt_path = Path(args.weights).resolve()
    out_dir = pt_path.parent

    # 1. Export FP32 ONNX
    print(f"[1/4] Exporting {pt_path.name} -> ONNX FP32 (imgsz={args.imgsz})...")
    model = YOLO(str(pt_path))
    onnx_fp32_path = Path(
        model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False)
    ).resolve()

    # 2. Pre-process + INT8 Static PTQ using train-only calibration set
    onnx_prep_path = out_dir / f"{onnx_fp32_path.stem}_prep.onnx"
    onnx_int8_path = out_dir / f"{onnx_fp32_path.stem}_int8.onnx"

    print(f"[2/4] Running quant_pre_process -> {onnx_prep_path.name}...")
    quant_pre_process(str(onnx_fp32_path), str(onnx_prep_path), skip_symbolic_shape=False)

    calib_all = sorted(Path(args.calib_dir).glob("*.jpg"))
    rng = random.Random(args.seed)
    calib_imgs = rng.sample(calib_all, min(args.calib_count, len(calib_all)))

    sess_tmp = ort.InferenceSession(str(onnx_prep_path), providers=["CPUExecutionProvider"])
    input_name = sess_tmp.get_inputs()[0].name
    excluded_nodes = find_detect_head_tail_nodes(onnx_prep_path)
    print(f"[3/4] Static INT8 PTQ ({len(calib_imgs)} train calib images, {len(excluded_nodes)} head tail nodes kept FP32)...")

    reader = TrainCalibrationReader(calib_imgs, input_name=input_name, imgsz=args.imgsz)
    quantize_static(
        model_input=str(onnx_prep_path),
        model_output=str(onnx_int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=excluded_nodes,
        per_channel=True,
    )
    onnx_prep_path.unlink(missing_ok=True)

    # 3. Benchmark size, CPU latency, and locked-val mAP
    print("[4/4] Benchmarking PyTorch FP32 vs ONNX FP32 vs ONNX INT8 on locked val...")
    results = {}
    for label, path, is_pt in [
        ("pytorch_fp32", pt_path, True),
        ("onnx_fp32", onnx_fp32_path, False),
        ("onnx_int8_ptq", onnx_int8_path, False),
    ]:
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        lat_ms = benchmark_pytorch_cpu(path, args.imgsz) if is_pt else benchmark_ort_cpu(path, args.imgsz)
        val_m = eval_ultralytics_map(path, args.data, args.imgsz, device="cpu")
        results[label] = {
            "path": str(path),
            "size_mb": size_mb,
            "cpu_ms_per_frame": lat_ms,
            **val_m,
        }
        print(
            f"  {label:14s} | {size_mb:5.2f} MB | {lat_ms:6.1f} ms/frame | "
            f"mAP@50: {val_m['mAP50']:.4f} | mAP@50:95: {val_m['mAP50_95']:.4f}"
        )

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_json}")


if __name__ == "__main__":
    main()
