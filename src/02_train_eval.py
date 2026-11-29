from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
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
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)


def load_yolo_gt_xyxy(
    label_path: Path, img_w: int, img_h: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load normalized YOLO labels as pixel xyxy boxes and integer class ids."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    boxes = []
    classes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        boxes.append([x1, y1, x2, y2])
        classes.append(cls_id)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int32)


def get_size_bucket(box_xyxy: np.ndarray) -> str:
    w = max(0.0, float(box_xyxy[2] - box_xyxy[0]))
    h = max(0.0, float(box_xyxy[3] - box_xyxy[1]))
    s = float(np.sqrt(w * h))
    if s < 16.0:
        return "<16px"
    if s < 32.0:
        return "16-32px"
    return ">=32px"


def run_train(args: argparse.Namespace) -> None:
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        device=args.device,
        workers=args.workers,
        patience=15,
        cos_lr=True,
        save=True,
        plots=True,
    )


def evaluate_size_buckets(
    model: YOLO,
    val_img_dir: Path,
    val_lbl_dir: Path,
    imgsz: int,
    conf: float,
    iou_match: float,
    device: str | None,
    leaked_seqs: set[str],
) -> dict:
    """Compute class-aware Recall by object size bucket (<16px, 16-32px, <32px, >=32px) and unseen-seq subset."""
    buckets = ["<16px", "16-32px", ">=32px"]
    counts = {
        scope: {b: {"gt": 0, "tp": 0} for b in buckets}
        for scope in ("all_val", "unseen_seqs_only", "vehicles_all_val")
    }

    img_paths = sorted(val_img_dir.glob("*.jpg"))
    for img_path in tqdm(img_paths, desc="Size-bucket eval"):
        seq_id = img_path.stem.split("_")[0]
        is_unseen = seq_id not in leaked_seqs

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        gt_boxes, gt_cls = load_yolo_gt_xyxy(
            val_lbl_dir / f"{img_path.stem}.txt", img_w, img_h
        )
        res = model.predict(
            img, imgsz=imgsz, conf=conf, iou=0.6, verbose=False, device=device
        )[0]

        if res.boxes is not None and len(res.boxes) > 0:
            pred_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pred_cls = res.boxes.cls.cpu().numpy().astype(np.int32)
            pred_conf = res.boxes.conf.cpu().numpy().astype(np.float32)
            order = np.argsort(-pred_conf)
            pred_boxes, pred_cls = pred_boxes[order], pred_cls[order]
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=np.int32)

        # Greedy 1-to-1 class-aware matching (highest-confidence predictions first)
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        if len(pred_boxes) > 0 and len(gt_boxes) > 0:
            iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
            for p_idx in range(len(pred_boxes)):
                same_cls = (gt_cls == pred_cls[p_idx]) & (~gt_matched)
                if not np.any(same_cls):
                    continue
                cand_ious = np.where(same_cls, iou_mat[p_idx], -1.0)
                best_gt = int(np.argmax(cand_ious))
                if cand_ious[best_gt] >= iou_match:
                    gt_matched[best_gt] = True

        for g_idx in range(len(gt_boxes)):
            b = get_size_bucket(gt_boxes[g_idx])
            hit = int(gt_matched[g_idx])
            counts["all_val"][b]["gt"] += 1
            counts["all_val"][b]["tp"] += hit
            if is_unseen:
                counts["unseen_seqs_only"][b]["gt"] += 1
                counts["unseen_seqs_only"][b]["tp"] += hit
            if CLASS_NAMES[gt_cls[g_idx]] in VEHICLE_CLASSES:
                counts["vehicles_all_val"][b]["gt"] += 1
                counts["vehicles_all_val"][b]["tp"] += hit

    def summarize(d: dict) -> dict:
        out = {}
        for b in buckets:
            gt, tp = d[b]["gt"], d[b]["tp"]
            out[b] = {
                "gt": gt,
                "tp": tp,
                "recall": round(tp / gt, 4) if gt > 0 else 0.0,
            }
        lt32_gt = d["<16px"]["gt"] + d["16-32px"]["gt"]
        lt32_tp = d["<16px"]["tp"] + d["16-32px"]["tp"]
        out["<32px"] = {
            "gt": lt32_gt,
            "tp": lt32_tp,
            "recall": round(lt32_tp / lt32_gt, 4) if lt32_gt > 0 else 0.0,
        }
        return out

    return {scope: summarize(d) for scope, d in counts.items()}


def run_eval(args: argparse.Namespace) -> None:
    data_cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    base_path = Path(data_cfg["path"])
    val_img_dir = base_path / data_cfg["val"]
    val_lbl_dir = base_path / data_cfg["val"].replace("images", "labels")

    audit_path = ROOT / "data" / "audit_summary.json"
    leaked_seqs = set()
    if audit_path.exists():
        leaked_seqs = set(
            json.loads(audit_path.read_text(encoding="utf-8")).get(
                "sequence_overlap_train_val", []
            )
        )

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        split="val",
        max_det=500,
        device=args.device,
        verbose=False,
        plots=False,
    )

    per_class_ap50 = {}
    if hasattr(metrics.box, "ap50") and metrics.box.ap50 is not None:
        cls_indices = getattr(metrics.box, "ap_class_index", range(len(metrics.box.ap50)))
        for cls_idx, ap in zip(cls_indices, metrics.box.ap50):
            cls_idx = int(cls_idx)
            if cls_idx < len(CLASS_NAMES):
                per_class_ap50[CLASS_NAMES[cls_idx]] = round(float(ap), 4)

    bucket_metrics = evaluate_size_buckets(
        model=model,
        val_img_dir=val_img_dir,
        val_lbl_dir=val_lbl_dir,
        imgsz=args.imgsz,
        conf=args.conf,
        iou_match=0.5,
        device=args.device,
        leaked_seqs=leaked_seqs,
    )

    report = {
        "weights": str(args.weights),
        "weights_size_mb": round(Path(args.weights).stat().st_size / (1024 * 1024), 2),
        "imgsz": args.imgsz,
        "conf_for_bucket_recall": args.conf,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_ap50": per_class_ap50,
        "size_buckets": bucket_metrics,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[saved] {out_path}")

    print("\n================ EVAL REPORT ================")
    print(f"Weights: {report['weights']} ({report['weights_size_mb']} MB)")
    print(
        f"mAP@50: {report['mAP50']:.4f} | mAP@50:95: {report['mAP50_95']:.4f} | P: {report['precision']:.4f} | R: {report['recall']:.4f}"
    )
    print(
        f"Recall <32px (all val): {bucket_metrics['all_val']['<32px']['recall']:.4f} | "
        f"Unseen seqs only: {bucket_metrics['unseen_seqs_only']['<32px']['recall']:.4f} | "
        f"Vehicles <32px: {bucket_metrics['vehicles_all_val']['<32px']['recall']:.4f}"
    )
    print(
        "Vehicles AP@50 -> "
        + ", ".join(
            f"{c}: {per_class_ap50.get(c, 0.0):.4f}"
            for c in ("car", "van", "truck", "bus")
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate YOLO11n on VisDrone splits."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data", required=True)
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--model", default="yolo11n.pt")
    p_train.add_argument("--epochs", type=int, default=40)
    p_train.add_argument("--imgsz", type=int, default=1024)
    p_train.add_argument("--batch", type=int, default=32)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="0")
    p_train.add_argument("--workers", type=int, default=8)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--weights", required=True)
    p_eval.add_argument("--data", required=True)
    p_eval.add_argument("--imgsz", type=int, default=1024)
    p_eval.add_argument("--conf", type=float, default=0.25)
    p_eval.add_argument("--device", default=None)
    p_eval.add_argument("--out", default=None)

    args = parser.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
