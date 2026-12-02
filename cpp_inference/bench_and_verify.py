"""Verify numerical parity between Python ONNX Runtime and C++17 ONNX Runtime
and benchmark FP32 vs INT8 CPU latency (mean / p50 / p95 / FPS).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
CPP_BIN = ROOT / "cpp_inference" / "uav_infer"


def letterbox_nchw(img_bgr: np.ndarray, imgsz: int = 1024) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)[None]


def py_decode_nms(out: np.ndarray, conf_thresh: float = 0.25, iou_thresh: float = 0.60, max_det: int = 500):
    # out: [1, 14, 21504]
    pred = out[0]
    scores = pred[4:, :]
    cls_ids = np.argmax(scores, axis=0)
    confs = scores[cls_ids, np.arange(scores.shape[1])]
    keep_mask = confs > conf_thresh
    if not np.any(keep_mask):
        return []
    cx, cy, bw, bh = pred[0, keep_mask], pred[1, keep_mask], pred[2, keep_mask], pred[3, keep_mask]
    x1, y1, x2, y2 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5
    confs = confs[keep_mask]
    cls_ids = cls_ids[keep_mask]
    order = np.argsort(-confs)
    kept = []
    suppressed = np.zeros(len(order), dtype=bool)
    for idx_i in range(len(order)):
        if suppressed[idx_i]:
            continue
        i = order[idx_i]
        kept.append((int(cls_ids[i]), float(confs[i]), [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])]))
        if len(kept) >= max_det:
            break
        for idx_j in range(idx_i + 1, len(order)):
            if suppressed[idx_j]:
                continue
            j = order[idx_j]
            if cls_ids[j] != cls_ids[i]:
                continue
            ix1 = max(x1[i], x1[j])
            iy1 = max(y1[i], y1[j])
            ix2 = min(x2[i], x2[j])
            iy2 = min(y2[i], y2[j])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_i = max(0.0, x2[i] - x1[i]) * max(0.0, y2[i] - y1[i])
            area_j = max(0.0, x2[j] - x1[j]) * max(0.0, y2[j] - y1[j])
            iou = inter / (area_i + area_j - inter) if (area_i + area_j - inter) > 0 else 0.0
            if iou > iou_thresh:
                suppressed[idx_j] = True
    return kept


def bench_python(model_path: Path, inp: np.ndarray, warmup: int = 5, runs: int = 30) -> dict:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {in_name: inp})
    infer_ms, post_ms = [], []
    final_dets = []
    for r in range(runs):
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: inp})[0]
        t1 = time.perf_counter()
        dets = py_decode_nms(out)
        t2 = time.perf_counter()
        infer_ms.append((t1 - t0) * 1000.0)
        post_ms.append((t2 - t1) * 1000.0)
        if r == runs - 1:
            final_dets = dets
    mean_i = float(np.mean(infer_ms))
    mean_p = float(np.mean(post_ms))
    return {
        "infer_mean_ms": round(mean_i, 4),
        "infer_p50_ms": round(float(np.percentile(infer_ms, 50)), 4),
        "infer_p95_ms": round(float(np.percentile(infer_ms, 95)), 4),
        "postproc_nms_mean_ms": round(mean_p, 4),
        "e2e_infer_nms_ms": round(mean_i + mean_p, 4),
        "fps": round(1000.0 / (mean_i + mean_p), 2),
        "num_detections": len(final_dets),
        "top_detections": final_dets[:25],
    }


def main() -> None:
    val_imgs = sorted((ROOT / "data" / "raw" / "VisDrone2019-DET-val" / "images").glob("*.jpg"))
    if not val_imgs:
        val_imgs = sorted((ROOT / "data" / "v1_clean" / "images" / "train").glob("*.jpg"))
    sample_img = val_imgs[0]
    img_bgr = cv2.imread(str(sample_img))
    inp = letterbox_nchw(img_bgr, 1024)

    models = {
        "onnx_fp32": ROOT / "runs" / "detect" / "v2_synth" / "weights" / "best.onnx",
        "onnx_int8": ROOT / "runs" / "detect" / "v2_synth" / "weights" / "best_int8.onnx",
    }

    report = {"sample_image": sample_img.name, "imgsz": 1024, "runs": 40, "models": {}}

    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "input.bin"
        inp.tofile(bin_path)

        ppm_path = Path(td) / "input.ppm"
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        with open(ppm_path, "wb") as f:
            f.write(f"P6\n{img_rgb.shape[1]} {img_rgb.shape[0]}\n255\n".encode())
            f.write(img_rgb.tobytes())

        for key, mpath in models.items():
            py_res = bench_python(mpath, inp, warmup=5, runs=40)
            cpp_out = subprocess.check_output(
                [str(CPP_BIN), "--model", str(mpath), "--input", str(bin_path), "--warmup", "5", "--runs", "40"],
                text=True,
            )
            cpp_res = json.loads(cpp_out)

            # Also run pure C++ PPM end-to-end (including C++ bilinear letterbox!)
            cpp_ppm_out = subprocess.check_output(
                [str(CPP_BIN), "--model", str(mpath), "--input", str(ppm_path), "--warmup", "3", "--runs", "10"],
                text=True,
            )
            cpp_ppm = json.loads(cpp_ppm_out)

            # Numerical parity on top detections (IoU-matched to handle tied INT8 uint8 score ordering)
            py_top = py_res["top_detections"]
            cpp_top = cpp_res["top_detections"]
            n_cmp = min(len(py_top), len(cpp_top))
            max_conf_diff = 0.0
            max_box_diff = 0.0
            cls_matches = 0
            used_cpp = set()
            for i in range(n_cmp):
                p_cls, p_conf, p_box = py_top[i]
                best_j, best_iou = -1, -1.0
                for j, c_det in enumerate(cpp_top):
                    if j in used_cpp or c_det["cls"] != p_cls:
                        continue
                    cb = c_det["xyxy"]
                    ix1, iy1 = max(p_box[0], cb[0]), max(p_box[1], cb[1])
                    ix2, iy2 = min(p_box[2], cb[2]), min(p_box[3], cb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    ai = max(0.0, p_box[2] - p_box[0]) * max(0.0, p_box[3] - p_box[1])
                    aj = max(0.0, cb[2] - cb[0]) * max(0.0, cb[3] - cb[1])
                    iou = inter / (ai + aj - inter) if (ai + aj - inter) > 0 else 0.0
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j >= 0 and best_iou >= 0.90:
                    used_cpp.add(best_j)
                    cls_matches += 1
                    c_det = cpp_top[best_j]
                    max_conf_diff = max(max_conf_diff, abs(p_conf - c_det["conf"]))
                    max_box_diff = max(max_box_diff, max(abs(a - b) for a, b in zip(p_box, c_det["xyxy"])))

            report["models"][key] = {
                "size_mb": round(mpath.stat().st_size / (1024 * 1024), 2),
                "python_ort": {k: v for k, v in py_res.items() if k != "top_detections"},
                "cpp_ort": {k: v for k, v in cpp_res.items() if k != "top_detections"},
                "cpp_ppm_preproc_ms": round(cpp_ppm["preproc_ms"], 3),
                "cpp_ppm_num_detections": cpp_ppm["num_detections"],
                "parity_bit_exact_tensor": {
                    "py_num_dets": py_res["num_detections"],
                    "cpp_num_dets": cpp_res["num_detections"],
                    "top_compared": n_cmp,
                    "cls_matches": cls_matches,
                    "max_conf_abs_diff": round(max_conf_diff, 6),
                    "max_box_px_diff": round(max_box_diff, 4),
                },
            }

    out_path = ROOT / "runs" / "cpp_onnx_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
