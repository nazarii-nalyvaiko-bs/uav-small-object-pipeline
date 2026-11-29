from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_TRAIN = ROOT / "data" / "raw" / "VisDrone2019-DET-train"
RAW_VAL = ROOT / "data" / "raw" / "VisDrone2019-DET-val"
V0_DIR = ROOT / "data" / "v0_raw"
V1_DIR = ROOT / "data" / "v1_clean"
QA_DIR = ROOT / "data" / "qa_v1_samples"
ASSETS_DIR = ROOT / "assets"
CONFIGS_DIR = ROOT / "configs"

# Standard VisDrone 10 classes (raw category 1..10 -> YOLO class 0..9)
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

MASK_COLOR = (114, 114, 114)
MIN_BOX_SIDE_PX = 4.0


def parse_visdrone_ann(
    ann_path: Path,
) -> list[tuple[int, int, int, int, int, int, int, int]]:
    rows = []
    with ann_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip().rstrip(",")
            if not line:
                continue
            parts = [int(float(x)) for x in line.split(",")[:8]]
            if len(parts) == 8:
                rows.append(tuple(parts))
    return rows


def to_yolo_line(
    cls_id: int, x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int
) -> str | None:
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    nw = bw / img_w
    nh = bh / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def mask_ignored_regions_safely(
    img: np.ndarray,
    ignored_boxes: list[tuple[int, int, int, int]],
    valid_boxes: list[tuple[int, int, int, int]],
) -> np.ndarray:
    if not ignored_boxes:
        return img
    h, w = img.shape[:2]
    masked = img.copy()

    for x, y, bw, bh in ignored_boxes:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 > x1 and y2 > y1:
            masked[y1:y2, x1:x2] = MASK_COLOR

    for x, y, bw, bh in valid_boxes:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 > x1 and y2 > y1:
            masked[y1:y2, x1:x2] = img[y1:y2, x1:x2]

    return masked


def audit_and_convert_split(split_name: str, raw_dir: Path) -> dict:
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    img_paths = sorted(img_dir.glob("*.jpg"))

    for base in (V0_DIR, V1_DIR):
        (base / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    stats = {
        "split": split_name,
        "num_images": len(img_paths),
        "sequences": set(),
        "resolutions": Counter(),
        "total_raw_rows": 0,
        "ignored_regions": 0,
        "images_with_ignored": 0,
        "others_class": 0,
        "invalid_or_zero_boxes": 0,
        "clipped_boxes": 0,
        "tiny_boxes_lt4px": 0,
        "class_counts": Counter(),
        "size_buckets_sqrt_area": Counter(),
        "masked_train_images": 0,
    }

    example_mask_pair = None
    qa_candidates: list[
        tuple[
            Path, list[tuple[int, int, int, int]], list[tuple[int, int, int, int, int]]
        ]
    ] = []

    for img_path in tqdm(img_paths, desc=f"Audit+Convert [{split_name}]"):
        stem = img_path.stem
        seq_id = stem.split("_")[0]
        stats["sequences"].add(seq_id)

        ann_path = ann_dir / f"{stem}.txt"
        if not ann_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        stats["resolutions"][f"{img_w}x{img_h}"] += 1

        rows = parse_visdrone_ann(ann_path)
        stats["total_raw_rows"] += len(rows)

        ignored_boxes: list[tuple[int, int, int, int]] = []
        valid_boxes_xywh: list[tuple[int, int, int, int]] = []
        valid_boxes_with_cls: list[tuple[int, int, int, int, int]] = []
        v0_lines: list[str] = []
        v1_lines: list[str] = []

        for x, y, bw, bh, score, cat, trunc, occ in rows:
            if cat == 0:
                stats["ignored_regions"] += 1
                if bw > 0 and bh > 0:
                    ignored_boxes.append((x, y, bw, bh))
                continue
            if cat == 11:
                stats["others_class"] += 1
                continue
            if cat < 1 or cat > 10:
                stats["invalid_or_zero_boxes"] += 1
                continue

            if bw <= 0 or bh <= 0:
                stats["invalid_or_zero_boxes"] += 1
                continue

            x1, y1, x2, y2 = float(x), float(y), float(x + bw), float(y + bh)
            if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
                stats["clipped_boxes"] += 1

            yolo_cls = cat - 1
            yolo_line = to_yolo_line(yolo_cls, x1, y1, x2, y2, img_w, img_h)
            if yolo_line is None:
                stats["invalid_or_zero_boxes"] += 1
                continue

            v0_lines.append(yolo_line)

            eff_w = max(0.0, min(float(img_w), x2) - max(0.0, x1))
            eff_h = max(0.0, min(float(img_h), y2) - max(0.0, y1))
            sqrt_area = float(np.sqrt(eff_w * eff_h))

            stats["class_counts"][CLASS_NAMES[yolo_cls]] += 1
            if sqrt_area < 16.0:
                stats["size_buckets_sqrt_area"]["<16px"] += 1
            elif sqrt_area < 32.0:
                stats["size_buckets_sqrt_area"]["16-32px"] += 1
            elif sqrt_area < 64.0:
                stats["size_buckets_sqrt_area"]["32-64px"] += 1
            else:
                stats["size_buckets_sqrt_area"][">=64px"] += 1

            is_tiny = eff_w < MIN_BOX_SIDE_PX and eff_h < MIN_BOX_SIDE_PX
            if is_tiny:
                stats["tiny_boxes_lt4px"] += 1

            if split_name == "train" and (is_tiny or score == 0):
                continue

            v1_lines.append(yolo_line)
            valid_boxes_xywh.append((x, y, bw, bh))
            valid_boxes_with_cls.append((yolo_cls, x, y, bw, bh))

        if ignored_boxes:
            stats["images_with_ignored"] += 1

        ensure_symlink(img_path, V0_DIR / "images" / split_name / img_path.name)
        (V0_DIR / "labels" / split_name / f"{stem}.txt").write_text(
            "\n".join(v0_lines), encoding="utf-8"
        )

        if split_name == "val":
            ensure_symlink(img_path, V1_DIR / "images" / split_name / img_path.name)
            (V1_DIR / "labels" / split_name / f"{stem}.txt").write_text(
                "\n".join(v0_lines), encoding="utf-8"
            )
        else:
            v1_img_dst = V1_DIR / "images" / split_name / img_path.name
            if ignored_boxes:
                masked_img = mask_ignored_regions_safely(
                    img, ignored_boxes, valid_boxes_xywh
                )
                if v1_img_dst.is_symlink():
                    v1_img_dst.unlink()
                cv2.imwrite(
                    str(v1_img_dst), masked_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                )
                stats["masked_train_images"] += 1

                # Pick a clean, visually clear example for the README figure
                if (
                    example_mask_pair is None
                    and len(ignored_boxes) >= 2
                    and img_w >= 1200
                ):
                    example_mask_pair = (
                        img.copy(),
                        masked_img.copy(),
                        ignored_boxes,
                        valid_boxes_with_cls,
                    )
            else:
                ensure_symlink(img_path, v1_img_dst)

            (V1_DIR / "labels" / split_name / f"{stem}.txt").write_text(
                "\n".join(v1_lines), encoding="utf-8"
            )
            qa_candidates.append((v1_img_dst, ignored_boxes, valid_boxes_with_cls))

    # Save 30 random QA samples for visual inspection (train only)
    if split_name == "train" and qa_candidates:
        QA_DIR.mkdir(parents=True, exist_ok=True)
        rng = random.Random(42)
        with_ign = [c for c in qa_candidates if c[1]]
        sample_set = rng.sample(with_ign, min(20, len(with_ign))) + rng.sample(
            qa_candidates, min(10, len(qa_candidates))
        )
        for idx, (img_p, ign_boxes, gt_boxes) in enumerate(sample_set[:30]):
            vis = cv2.imread(str(img_p))
            for x, y, bw, bh in ign_boxes:
                cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
            for cls_id, x, y, bw, bh in gt_boxes:
                cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 220, 0), 1)
            cv2.imwrite(str(QA_DIR / f"qa_{idx:02d}_{img_p.name}"), vis)

    return stats, example_mask_pair


def write_yaml_configs() -> None:
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    names_map = {i: name for i, name in enumerate(CLASS_NAMES)}

    raw_cfg = {
        "path": str(V0_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names_map,
    }
    clean_cfg = {
        "path": str(V1_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names_map,
    }
    (CONFIGS_DIR / "visdrone_raw.yaml").write_text(
        yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8"
    )
    (CONFIGS_DIR / "visdrone_clean.yaml").write_text(
        yaml.safe_dump(clean_cfg, sort_keys=False), encoding="utf-8"
    )


def plot_audit_figure(train_stats: dict, mask_pair: tuple | None) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=150)

    # Panel 1: Class distribution
    classes = CLASS_NAMES
    counts = [train_stats["class_counts"].get(c, 0) for c in classes]
    colors = [
        "#2563eb" if c in ("car", "van", "truck", "bus") else "#94a3b8" for c in classes
    ]
    axes[0].barh(classes[::-1], counts[::-1], color=colors[::-1])
    axes[0].set_title(
        "VisDrone Train Class Distribution\n(blue = target vehicle classes)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Bounding Boxes")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel 2: Object size buckets (sqrt(area))
    buckets = ["<16px", "16-32px", "32-64px", ">=64px"]
    b_counts = [train_stats["size_buckets_sqrt_area"].get(b, 0) for b in buckets]
    total = max(1, sum(b_counts))
    b_pcts = [100.0 * c / total for c in b_counts]
    b_colors = ["#dc2626", "#f97316", "#3b82f6", "#10b981"]
    bars = axes[1].bar(buckets, b_pcts, color=b_colors)
    for bar, pct, cnt in zip(bars, b_pcts, b_counts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.0,
            f"{pct:.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    small_pct = b_pcts[0] + b_pcts[1]
    axes[1].set_ylim(0, max(b_pcts) + 12)
    axes[1].set_title(
        f"Object Size sqrt(area)\n{small_pct:.1f}% are small (<32 px)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_ylabel("% of all objects")
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Ignored region masking example
    if mask_pair is not None:
        orig, masked, ign_boxes, _ = mask_pair
        vis = masked.copy()
        for x, y, bw, bh in ign_boxes:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
        axes[2].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[2].set_title(
            "v1 Cleaning: Masked Ignored Regions\n(red outline = masked, valid GT kept)",
            fontsize=11,
            fontweight="bold",
        )
        axes[2].axis("off")
    else:
        axes[2].axis("off")

    plt.tight_layout()
    out_path = ASSETS_DIR / "01_dataset_stats.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    train_stats, mask_pair = audit_and_convert_split("train", RAW_TRAIN)
    val_stats, _ = audit_and_convert_split("val", RAW_VAL)

    overlap_seqs = sorted(train_stats["sequences"] & val_stats["sequences"])
    write_yaml_configs()
    plot_audit_figure(train_stats, mask_pair)

    # Convert sets to counts/lists for JSON
    summary = {
        "train": {
            **train_stats,
            "sequences": len(train_stats["sequences"]),
            "resolutions": dict(train_stats["resolutions"].most_common(5)),
            "class_counts": dict(train_stats["class_counts"]),
            "size_buckets_sqrt_area": dict(train_stats["size_buckets_sqrt_area"]),
        },
        "val": {
            **val_stats,
            "sequences": len(val_stats["sequences"]),
            "resolutions": dict(val_stats["resolutions"].most_common(5)),
            "class_counts": dict(val_stats["class_counts"]),
            "size_buckets_sqrt_area": dict(val_stats["size_buckets_sqrt_area"]),
        },
        "sequence_overlap_train_val": overlap_seqs,
    }
    summary_path = ROOT / "data" / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Crisp console report
    print("\n================ VISDRONE AUDIT SUMMARY ================")
    for name, s in [("TRAIN", summary["train"]), ("VAL", summary["val"])]:
        total_valid = sum(s["size_buckets_sqrt_area"].values())
        lt32 = s["size_buckets_sqrt_area"].get("<16px", 0) + s[
            "size_buckets_sqrt_area"
        ].get("16-32px", 0)
        print(
            f"\n[{name}] {s['num_images']} images | {s['sequences']} unique sequences | top res: {s['resolutions']}"
        )
        print(
            f"  Valid boxes: {total_valid:,} | <32px: {lt32:,} ({100.0 * lt32 / max(1, total_valid):.1f}%)"
        )
        print(
            f"  Ignored regions (cls 0): {s['ignored_regions']:,} across {s['images_with_ignored']:,} images "
            f"({100.0 * s['images_with_ignored'] / max(1, s['num_images']):.1f}%)"
        )
        print(
            f"  Others (cls 11): {s['others_class']:,} | Clipped: {s['clipped_boxes']:,} | Tiny <4px: {s['tiny_boxes_lt4px']:,} | Invalid: {s['invalid_or_zero_boxes']:,}"
        )
        if name == "TRAIN":
            print(f"  v1 masked train images written: {s['masked_train_images']:,}")
        print(
            f"  Vehicles -> car: {s['class_counts'].get('car', 0):,}, van: {s['class_counts'].get('van', 0):,}, truck: {s['class_counts'].get('truck', 0):,}, bus: {s['class_counts'].get('bus', 0):,}"
        )
    print(
        f"\n[LEAKAGE CHECK] Train/Val shared video sequences: {len(overlap_seqs)} {overlap_seqs[:5]}"
    )
    print(f"[QA] 30 visual check frames saved to: {QA_DIR}")
    print(
        f"[CONFIGS] Written: {CONFIGS_DIR / 'visdrone_raw.yaml'} & {CONFIGS_DIR / 'visdrone_clean.yaml'}"
    )


if __name__ == "__main__":
    main()
