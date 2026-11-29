"""Block 3: Systematic Error Analysis (FP / FN / Class Confusion) on locked VisDrone val.

Usage:
  python src/03_error_analysis.py \
    --weights runs/detect/v1_clean/weights/best.pt \
    --data configs/visdrone_raw.yaml \
    --out-json runs/error_analysis_v1.json \
    --out-fig assets/02_baseline_errors.png
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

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
VEHICLE_CLASSES = {"car", "van", "truck", "bus"}


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)


def load_yolo_gt_xyxy(label_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    boxes, classes = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        boxes.append([(cx - bw / 2.0) * img_w, (cy - bh / 2.0) * img_h, (cx + bw / 2.0) * img_w, (cy + bh / 2.0) * img_h])
        classes.append(cls_id)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int32)


def size_bucket(box: np.ndarray) -> str:
    s = float(np.sqrt(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])))
    if s < 16.0:
        return "<16px"
    if s < 32.0:
        return "16-32px"
    return ">=32px"


def crop_context(img: np.ndarray, box: np.ndarray, pad: int = 90) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape[:2]
    x1 = max(0, int(box[0]) - pad)
    y1 = max(0, int(box[1]) - pad)
    x2 = min(w, int(box[2]) + pad)
    y2 = min(h, int(box[3]) + pad)
    return img[y1:y2, x1:x2].copy(), (x1, y1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis on locked VisDrone val.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default=str(ROOT / "configs" / "visdrone_raw.yaml"))
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-json", default=str(ROOT / "runs" / "error_analysis.json"))
    parser.add_argument("--out-fig", default=str(ROOT / "assets" / "02_baseline_errors.png"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    val_img_dir = base / cfg["val"]
    val_lbl_dir = base / cfg["val"].replace("images", "labels")

    model = YOLO(args.weights)

    totals = Counter()
    fn_by_size = Counter()
    fn_by_class = Counter()
    gt_by_class = Counter()
    fp_by_class = Counter()
    confusion_pairs = Counter()

    # Keep best visual examples: (score, img_path, title, box_focus, extra_box_or_none)
    fn_examples: list[tuple[float, Path, str, np.ndarray]] = []
    conf_examples: list[tuple[float, Path, str, np.ndarray, np.ndarray]] = []
    fp_examples: list[tuple[float, Path, str, np.ndarray]] = []

    img_paths = sorted(val_img_dir.glob("*.jpg"))
    for img_path in tqdm(img_paths, desc="Error Analysis"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        gt_boxes, gt_cls = load_yolo_gt_xyxy(val_lbl_dir / f"{img_path.stem}.txt", img_w, img_h)

        res = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=0.6, max_det=500, verbose=False, device=args.device)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pred_cls = res.boxes.cls.cpu().numpy().astype(np.int32)
            pred_conf = res.boxes.conf.cpu().numpy().astype(np.float32)
            order = np.argsort(-pred_conf)
            pred_boxes, pred_cls, pred_conf = pred_boxes[order], pred_cls[order], pred_conf[order]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=np.int32)
            pred_conf = np.zeros((0,), dtype=np.float32)

        for c in gt_cls:
            gt_by_class[CLASS_NAMES[int(c)]] += 1

        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        pred_matched = np.zeros(len(pred_boxes), dtype=bool)
        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)

        # 1. Exact class-matched TP
        for p_idx in range(len(pred_boxes)):
            if len(gt_boxes) == 0:
                break
            same_cls = (gt_cls == pred_cls[p_idx]) & (~gt_matched)
            if not np.any(same_cls):
                continue
            cand = np.where(same_cls, iou_mat[p_idx], -1.0)
            best_g = int(np.argmax(cand))
            if cand[best_g] >= args.iou:
                gt_matched[best_g] = True
                pred_matched[p_idx] = True
                totals["TP"] += 1

        # 2. Class confusion (overlapping unmatched GT with different class) vs Background FP
        for p_idx in range(len(pred_boxes)):
            if pred_matched[p_idx]:
                continue
            unmatched_gt = ~gt_matched
            if len(gt_boxes) > 0 and np.any(unmatched_gt):
                cand = np.where(unmatched_gt, iou_mat[p_idx], -1.0)
                best_g = int(np.argmax(cand))
                if cand[best_g] >= args.iou:
                    gt_name = CLASS_NAMES[int(gt_cls[best_g])]
                    pr_name = CLASS_NAMES[int(pred_cls[p_idx])]
                    confusion_pairs[f"{gt_name} -> {pr_name}"] += 1
                    totals["ClassConfusion"] += 1
                    gt_matched[best_g] = True
                    pred_matched[p_idx] = True
                    if gt_name in VEHICLE_CLASSES and len(conf_examples) < 50:
                        conf_examples.append((
                            float(pred_conf[p_idx]),
                            img_path,
                            f"Confusion: GT={gt_name} / Pred={pr_name} ({pred_conf[p_idx]:.2f})",
                            gt_boxes[best_g],
                            pred_boxes[p_idx],
                        ))
                    continue

            # Pure background FP
            pr_name = CLASS_NAMES[int(pred_cls[p_idx])]
            fp_by_class[pr_name] += 1
            totals["BackgroundFP"] += 1
            if pr_name in VEHICLE_CLASSES and pred_conf[p_idx] >= 0.55 and len(fp_examples) < 50:
                fp_examples.append((
                    float(pred_conf[p_idx]),
                    img_path,
                    f"Background FP: {pr_name} ({pred_conf[p_idx]:.2f})",
                    pred_boxes[p_idx],
                ))

        # 3. Remaining unmatched GTs = False Negatives (missed detections)
        for g_idx in range(len(gt_boxes)):
            if gt_matched[g_idx]:
                continue
            gt_name = CLASS_NAMES[int(gt_cls[g_idx])]
            b = size_bucket(gt_boxes[g_idx])
            fn_by_size[b] += 1
            fn_by_class[gt_name] += 1
            totals["FN"] += 1
            if gt_name in ("van", "truck", "bus", "car") and b == "16-32px" and len(fn_examples) < 50:
                area = float((gt_boxes[g_idx][2] - gt_boxes[g_idx][0]) * (gt_boxes[g_idx][3] - gt_boxes[g_idx][1]))
                fn_examples.append((
                    area,
                    img_path,
                    f"Missed small {gt_name} ({int(np.sqrt(area))}px)",
                    gt_boxes[g_idx],
                ))

    # Build summary JSON
    miss_rate_by_class = {
        c: round(fn_by_class[c] / max(1, gt_by_class[c]), 4)
        for c in CLASS_NAMES
    }
    report = {
        "weights": args.weights,
        "totals": dict(totals),
        "fn_by_size": dict(fn_by_size),
        "fn_by_class": dict(fn_by_class),
        "miss_rate_by_class": miss_rate_by_class,
        "fp_by_class": dict(fp_by_class),
        "top_10_confusions": confusion_pairs.most_common(10),
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render 2x3 visual failure grid (2 missed small vehicles, 2 class confusions, 2 high-conf background FPs)
    fn_examples.sort(key=lambda x: -x[0])
    conf_examples.sort(key=lambda x: -x[0])
    fp_examples.sort(key=lambda x: -x[0])

    # Pick unique images per panel for diversity
    def pick_unique(items: list, k: int) -> list:
        picked, seen = [], set()
        for it in items:
            if it[1] not in seen:
                picked.append(it)
                seen.add(it[1])
            if len(picked) == k:
                break
        return picked

    panels = []
    for item in pick_unique(fn_examples, 2):
        panels.append(("fn", item))
    for item in pick_unique(conf_examples, 2):
        panels.append(("conf", item))
    for item in pick_unique(fp_examples, 2):
        panels.append(("fp", item))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=150)
    axes_flat = axes.ravel()
    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= len(panels):
            ax.axis("off")
            continue
        kind, item = panels[ax_idx]
        img = cv2.imread(str(item[1]))
        if kind == "fn":
            _, _, title, box = item
            crop, (ox, oy) = crop_context(img, box, pad=80)
            cv2.rectangle(crop, (int(box[0] - ox), int(box[1] - oy)), (int(box[2] - ox), int(box[3] - oy)), (0, 220, 255), 2)
        elif kind == "conf":
            _, _, title, gt_b, pr_b = item
            crop, (ox, oy) = crop_context(img, gt_b, pad=80)
            cv2.rectangle(crop, (int(gt_b[0] - ox), int(gt_b[1] - oy)), (int(gt_b[2] - ox), int(gt_b[3] - oy)), (0, 220, 0), 2)
            cv2.rectangle(crop, (int(pr_b[0] - ox), int(pr_b[1] - oy)), (int(pr_b[2] - ox), int(pr_b[3] - oy)), (0, 0, 255), 2)
        else:
            _, _, title, box = item
            crop, (ox, oy) = crop_context(img, box, pad=80)
            cv2.rectangle(crop, (int(box[0] - ox), int(box[1] - oy)), (int(box[2] - ox), int(box[3] - oy)), (0, 0, 255), 2)

        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Baseline Error Analysis on Locked Val (Yellow=Missed FN, Green=GT, Red=FP/Wrong Class)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_fig = Path(args.out_fig)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print("\n================ ERROR ANALYSIS ================")
    print(f"Totals: {dict(totals)}")
    print(f"FN by size: {dict(fn_by_size)}")
    print("Vehicle miss rates -> " + ", ".join(f"{c}: {miss_rate_by_class[c]*100:.1f}%" for c in ("car", "van", "truck", "bus")))
    print("Top confusions ->", confusion_pairs.most_common(6))
    print(f"[saved] {out_json} & {out_fig}")


if __name__ == "__main__":
    main()
