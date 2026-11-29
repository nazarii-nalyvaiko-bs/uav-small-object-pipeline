"""Generate assets/04_before_after_val.png: side-by-side comparison of v0_raw vs v2_synth on locked val.

Finds real locked-val frames where v2_synth detects small (<32px) vehicles that v0_raw missed
(strictly verified against GT at IoU >= 0.5) and renders clean zoomed before/after crops.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VAL_IMG_DIR = ROOT / "data" / "v0_raw" / "images" / "val"
VAL_LBL_DIR = ROOT / "data" / "v0_raw" / "labels" / "val"
V0_WEIGHTS = ROOT / "runs" / "detect" / "v0_raw" / "weights" / "best.pt"
V2_WEIGHTS = ROOT / "runs" / "detect" / "v2_synth" / "weights" / "best.pt"
OUT_FIG = ROOT / "assets" / "04_before_after_val.png"

CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
VEHICLE_IDS = {3, 4, 5, 8}  # car, van, truck, bus


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)


def load_gt(lbl_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, cls = [], []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if len(p) != 5:
            continue
        c = int(p[0])
        cx, cy, bw, bh = map(float, p[1:])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        cls.append(c)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.array(boxes, dtype=np.float32), np.array(cls, dtype=np.int32)


def matched_gt_mask(pred_boxes: np.ndarray, pred_cls: np.ndarray, gt_boxes: np.ndarray, gt_cls: np.ndarray) -> np.ndarray:
    m = np.zeros(len(gt_boxes), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return m
    im = iou_matrix(pred_boxes, gt_boxes)
    for pi in range(len(pred_boxes)):
        same = (gt_cls == pred_cls[pi]) & (~m)
        if not np.any(same):
            continue
        cand = np.where(same, im[pi], -1.0)
        bg = int(np.argmax(cand))
        if cand[bg] >= 0.5:
            m[bg] = True
    return m


def predict_sorted(model: YOLO, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = model.predict(img, imgsz=1024, conf=0.25, iou=0.6, max_det=500, device="mps", verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
    c = r.boxes.cls.cpu().numpy().astype(np.int32)
    s = r.boxes.conf.cpu().numpy().astype(np.float32)
    o = np.argsort(-s)
    return b[o], c[o], s[o]


def main() -> None:
    m0 = YOLO(str(V0_WEIGHTS))
    m2 = YOLO(str(V2_WEIGHTS))

    candidates = []
    img_paths = sorted(VAL_IMG_DIR.glob("*.jpg"))
    for p in img_paths[::3]:  # stride 3 across val for fast diverse search (~183 frames)
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_b, gt_c = load_gt(VAL_LBL_DIR / f"{p.stem}.txt", w, h)
        if len(gt_b) == 0:
            continue
        p0_b, p0_c, _ = predict_sorted(m0, img)
        p2_b, p2_c, _ = predict_sorted(m2, img)
        hit0 = matched_gt_mask(p0_b, p0_c, gt_b, gt_c)
        hit2 = matched_gt_mask(p2_b, p2_c, gt_b, gt_c)

        # Find small (<32px) vehicles gained by v2 over v0
        gained = []
        for gi in range(len(gt_b)):
            if hit2[gi] and not hit0[gi] and int(gt_c[gi]) in VEHICLE_IDS:
                s = float(np.sqrt((gt_b[gi][2] - gt_b[gi][0]) * (gt_b[gi][3] - gt_b[gi][1])))
                if 14.0 <= s <= 32.0:
                    gained.append((gi, s))
        if len(gained) >= 2:
            candidates.append((len(gained), p, gained, gt_b, gt_c, p0_b, p0_c, p2_b, p2_c))

    candidates.sort(key=lambda x: -x[0])
    picked, seen_seq = [], set()
    for item in candidates:
        seq = item[1].stem.split("_")[0]
        if seq in seen_seq:
            continue
        seen_seq.add(seq)
        picked.append(item)
        if len(picked) == 3:
            break

    fig, axes = plt.subplots(3, 2, figsize=(13, 12), dpi=150)
    for row, (n_gain, p, gained, gt_b, gt_c, p0_b, p0_c, p2_b, p2_c) in enumerate(picked):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        # Center crop around the first gained small vehicle
        gi0, s0 = gained[0]
        gx1, gy1, gx2, gy2 = gt_b[gi0]
        cx, cy = int((gx1 + gx2) / 2), int((gy1 + gy2) / 2)
        half = 180
        x1, y1 = max(0, cx - half), max(0, cy - half)
        x2, y2 = min(w, cx + half), min(h, cy + half)

        for col, (title_prefix, pb, pc) in enumerate([("v0_raw (baseline)", p0_b, p0_c), ("v2_synth (cleaned + synth)", p2_b, p2_c)]):
            crop = img[y1:y2, x1:x2].copy()
            # Draw gained target GT outlines in subtle yellow dashed/thin
            for gidx, _ in gained:
                b = gt_b[gidx]
                if b[2] > x1 and b[0] < x2 and b[3] > y1 and b[1] < y2:
                    cv2.rectangle(crop, (int(b[0] - x1), int(b[1] - y1)), (int(b[2] - x1), int(b[3] - y1)), (0, 220, 255), 1)
            # Draw model vehicle predictions in green
            for b, c in zip(pb, pc):
                if int(c) not in VEHICLE_IDS:
                    continue
                if b[2] > x1 and b[0] < x2 and b[3] > y1 and b[1] < y2:
                    cv2.rectangle(crop, (int(b[0] - x1), int(b[1] - y1)), (int(b[2] - x1), int(b[3] - y1)), (0, 230, 0), 2)
            axes[row, col].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axes[row, col].set_title(
                f"{title_prefix} | {p.stem} (+{n_gain} small <32px vehicles caught)" if col == 1 else f"{title_prefix} | {p.stem}",
                fontsize=9.5,
                fontweight="bold",
            )
            axes[row, col].axis("off")

    fig.suptitle("Locked Val Qualitative Comparison: v0_raw vs v2_synth (Green=Pred Vehicles, Yellow=Gained <32px GT)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT_FIG} ({len(picked)} diverse val sequences)")


if __name__ == "__main__":
    main()
