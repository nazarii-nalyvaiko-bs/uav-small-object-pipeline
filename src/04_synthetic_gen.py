"""Block 4: Train-only copy-paste synthetic data generator for small UAV vehicles.

Key anti-leak & realism guarantees:
1. Crop bank is built STRICTLY from `data/raw/VisDrone2019-DET-train` (zero val access).
2. Source crops are filtered for clean, non-truncated, non-heavily-occluded vehicles (>=24px),
   then scaled DOWN to small-object sizes (14-34px) so textures stay physically plausible.
3. Never pastes over existing GT boxes (IoU == 0), never pastes on masked gray ignored regions,
   and avoids the top 30% sky band.
4. Applies local luminance matching, soft feathered alpha edges, and probabilistic UAV motion blur / noise.
5. Writes `data/v2_synth` (all v1_clean train + N synthetic frames, locked val) + `assets/03_synthetic_samples.png` + 30 QA frames.
"""

from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_TRAIN = ROOT / "data" / "raw" / "VisDrone2019-DET-train"
V0_DIR = ROOT / "data" / "v0_raw"
V1_DIR = ROOT / "data" / "v1_clean"
V2_DIR = ROOT / "data" / "v2_synth"
QA_DIR = ROOT / "data" / "qa_v2_synth"
ASSETS_DIR = ROOT / "assets"
CONFIGS_DIR = ROOT / "configs"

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
NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def parse_visdrone_ann(ann_path: Path) -> list[tuple[int, int, int, int, int, int, int, int]]:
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


def build_crop_bank(
    target_classes: list[str],
    max_per_class: int = 800,
    min_src_side: int = 24,
    seed: int = 42,
) -> dict[int, list[np.ndarray]]:
    """Extract clean, unoccluded vehicle crops STRICTLY from raw VisDrone train."""
    rng = random.Random(seed)
    target_ids = {NAME_TO_ID[c] for c in target_classes}
    bank: dict[int, list[np.ndarray]] = defaultdict(list)

    img_paths = sorted((RAW_TRAIN / "images").glob("*.jpg"))
    rng.shuffle(img_paths)

    for img_path in tqdm(img_paths, desc="Building train-only crop bank"):
        if all(len(bank[cid]) >= max_per_class for cid in target_ids):
            break
        ann_path = RAW_TRAIN / "annotations" / f"{img_path.stem}.txt"
        if not ann_path.exists():
            continue
        rows = parse_visdrone_ann(ann_path)
        candidates = []
        for x, y, bw, bh, score, cat, trunc, occ in rows:
            if cat < 1 or cat > 10:
                continue
            yolo_cls = cat - 1
            if yolo_cls not in target_ids or len(bank[yolo_cls]) >= max_per_class:
                continue
            # Keep only clean, non-truncated, non-heavily-occluded crops of decent source resolution
            if score == 0 or trunc != 0 or occ == 2:
                continue
            if bw < min_src_side or bh < min_src_side or bw > 220 or bh > 220:
                continue
            aspect = max(bw / max(1, bh), bh / max(1, bw))
            if aspect > 4.0:
                continue
            candidates.append((yolo_cls, x, y, bw, bh))

        if not candidates:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        for yolo_cls, x, y, bw, bh in candidates:
            if len(bank[yolo_cls]) >= max_per_class:
                continue
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + bw), min(img_h, y + bh)
            if x2 - x1 < min_src_side or y2 - y1 < min_src_side:
                continue
            bank[yolo_cls].append(img[y1:y2, x1:x2].copy())

    for cid in sorted(target_ids):
        print(f"  [crop bank] {CLASS_NAMES[cid]}: {len(bank[cid])} clean source crops")
    return bank


def load_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        out.append((cid, x1, y1, x2, y2))
    return out


def boxes_overlap(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float], pad: float = 2.0) -> bool:
    return not (
        b1[2] + pad <= b2[0]
        or b1[0] - pad >= b2[2]
        or b1[3] + pad <= b2[1]
        or b1[1] - pad >= b2[3]
    )


def apply_uav_degradations(crop: np.ndarray, rng: random.Random, blur_prob: float, noise_prob: float) -> np.ndarray:
    out = crop.astype(np.float32)
    # Random horizontal flip
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    # Directional motion blur (simulating drone vibration / flight speed)
    if rng.random() < blur_prob:
        k = rng.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)
    # Subtle Gaussian sensor noise
    if rng.random() < noise_prob:
        sigma = rng.uniform(3.0, 9.0)
        noise = np.random.normal(0.0, sigma, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0.0, 255.0)
    return out.astype(np.uint8)


def soft_feather_mask(h: int, w: int) -> np.ndarray:
    """Create a smooth feathered mask (1 inside, tapering to 0 at 2px border) to avoid hard paste seams."""
    mask = np.ones((h, w), dtype=np.float32)
    border = max(1, min(3, min(h, w) // 6))
    mask[:border, :] = 0.0
    mask[-border:, :] = 0.0
    mask[:, :border] = 0.0
    mask[:, -border:] = 0.0
    k = border * 2 + 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    if mask.max() > 0:
        mask = np.clip(mask / mask.max(), 0.0, 1.0)
    return mask[:, :, None]


def is_masked_gray_region(patch: np.ndarray) -> bool:
    """Reject pasting inside v1's neutral-gray (114,114,114) masked ignored regions."""
    diff = np.abs(patch.astype(np.int16) - 114).mean()
    std = patch.astype(np.float32).std()
    return diff < 6.0 and std < 4.0


def paste_crop_realistic(
    canvas: np.ndarray,
    crop: np.ndarray,
    x1: int,
    y1: int,
) -> None:
    ch, cw = crop.shape[:2]
    roi = canvas[y1 : y1 + ch, x1 : x1 + cw].astype(np.float32)
    c_f = crop.astype(np.float32)

    # Gentle photometric luminance alignment toward local background
    bg_luma = float(roi.mean())
    crop_luma = float(c_f.mean())
    if crop_luma > 1.0:
        ratio = np.clip(bg_luma / crop_luma, 0.72, 1.35)
        gain = 1.0 + 0.35 * (ratio - 1.0)
        c_f = np.clip(c_f * gain, 0.0, 255.0)

    alpha = soft_feather_mask(ch, cw)
    blended = alpha * c_f + (1.0 - alpha) * roi
    canvas[y1 : y1 + ch, x1 : x1 + cw] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate train-only synthetic small UAV vehicle frames.")
    parser.add_argument("--target-classes", nargs="+", default=["van", "truck", "bus", "car"])
    parser.add_argument("--class-weights", nargs="+", type=float, default=[0.35, 0.35, 0.20, 0.10])
    parser.add_argument("--num-images", type=int, default=1600, help="Number of synthetic train frames to add")
    parser.add_argument("--min-pastes", type=int, default=4)
    parser.add_argument("--max-pastes", type=int, default=10)
    parser.add_argument("--min-size", type=int, default=14, help="Min target sqrt(area) in px")
    parser.add_argument("--max-size", type=int, default=34, help="Max target sqrt(area) in px")
    parser.add_argument("--blur-prob", type=float, default=0.35)
    parser.add_argument("--noise-prob", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert len(args.target_classes) == len(args.class_weights), "target-classes and class-weights length mismatch"
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    # 1. Build crop bank strictly from raw train
    bank = build_crop_bank(args.target_classes, seed=args.seed)
    target_ids = [NAME_TO_ID[c] for c in args.target_classes]

    # 2. Prepare v2_synth directories (symlink all v1_clean train + locked val)
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (V2_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Link locked val
    for p in (V0_DIR / "images" / "val").glob("*.jpg"):
        ensure_symlink(p, V2_DIR / "images" / "val" / p.name)
    for p in (V0_DIR / "labels" / "val").glob("*.txt"):
        ensure_symlink(p, V2_DIR / "labels" / "val" / p.name)

    # Link all v1_clean train images & labels
    v1_train_imgs = sorted((V1_DIR / "images" / "train").glob("*.jpg"))
    for p in tqdm(v1_train_imgs, desc="Linking v1_clean train"):
        ensure_symlink(p, V2_DIR / "images" / "train" / p.name)
        lbl = V1_DIR / "labels" / "train" / f"{p.stem}.txt"
        if lbl.exists():
            ensure_symlink(lbl, V2_DIR / "labels" / "train" / lbl.name)

    # 3. Generate N synthetic images by pasting onto random v1_clean train backgrounds
    QA_DIR.mkdir(parents=True, exist_ok=True)
    bg_pool = list(v1_train_imgs)
    rng.shuffle(bg_pool)

    total_pasted = 0
    readme_examples: list[tuple[np.ndarray, list[tuple[int, int, int, int, int]]]] = []

    for idx in tqdm(range(args.num_images), desc="Generating synthetic frames"):
        bg_path = bg_pool[idx % len(bg_pool)]
        canvas = cv2.imread(str(bg_path))
        if canvas is None:
            continue
        img_h, img_w = canvas.shape[:2]
        existing = load_yolo_boxes(V1_DIR / "labels" / "train" / f"{bg_path.stem}.txt", img_w, img_h)
        occupied = [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in existing]
        new_boxes: list[tuple[int, int, int, int, int]] = []

        n_pastes = rng.randint(args.min_pastes, args.max_pastes)
        y_min_band = int(img_h * 0.28)  # avoid top sky band

        for _ in range(n_pastes):
            cid = rng.choices(target_ids, weights=args.class_weights, k=1)[0]
            if not bank[cid]:
                continue
            src_crop = rng.choice(bank[cid])
            sh, sw = src_crop.shape[:2]

            # Scale DOWN to target small-object sqrt(area)
            target_s = rng.uniform(args.min_size, args.max_size)
            cur_s = float(np.sqrt(sw * sh))
            scale = min(1.0, target_s / max(1.0, cur_s))
            nw = max(8, int(round(sw * scale)))
            nh = max(8, int(round(sh * scale)))
            if nw >= img_w - 4 or nh >= img_h - y_min_band - 4:
                continue

            resized = cv2.resize(src_crop, (nw, nh), interpolation=cv2.INTER_AREA)
            resized = apply_uav_degradations(resized, rng, args.blur_prob, args.noise_prob)

            # Try up to 20 random non-overlapping, non-masked positions
            placed = False
            for _attempt in range(20):
                px = rng.randint(2, img_w - nw - 2)
                py = rng.randint(y_min_band, img_h - nh - 2)
                cand = (float(px), float(py), float(px + nw), float(py + nh))
                if any(boxes_overlap(cand, occ, pad=3.0) for occ in occupied):
                    continue
                if is_masked_gray_region(canvas[py : py + nh, px : px + nw]):
                    continue
                paste_crop_realistic(canvas, resized, px, py)
                occupied.append(cand)
                new_boxes.append((cid, px, py, px + nw, py + nh))
                total_pasted += 1
                placed = True
                break

        if not new_boxes:
            continue

        out_stem = f"synth_{idx:05d}_{bg_path.stem}"
        out_img = V2_DIR / "images" / "train" / f"{out_stem}.jpg"
        out_lbl = V2_DIR / "labels" / "train" / f"{out_stem}.txt"
        cv2.imwrite(str(out_img), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        lines = []
        for cid, x1, y1, x2, y2 in existing:
            cx = (x1 + x2) / 2.0 / img_w
            cy = (y1 + y2) / 2.0 / img_h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}")
        for cid, x1, y1, x2, y2 in new_boxes:
            cx = (x1 + x2) / 2.0 / img_w
            cy = (y1 + y2) / 2.0 / img_h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}")
        out_lbl.write_text("\n".join(lines), encoding="utf-8")

        # Save first 30 QA frames (green=original GT, blue=synthetic pastes)
        if idx < 30:
            vis = canvas.copy()
            for _, x1, y1, x2, y2 in existing:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 210, 0), 1)
            for cid, x1, y1, x2, y2 in new_boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 2)
            cv2.imwrite(str(QA_DIR / f"qa_synth_{idx:02d}.jpg"), vis)

        if len(readme_examples) < 6 and len(new_boxes) >= 3:
            readme_examples.append((canvas.copy(), new_boxes))

    # Write configs/visdrone_synth.yaml
    names_map = {i: name for i, name in enumerate(CLASS_NAMES)}
    synth_cfg = {
        "path": str(V2_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names_map,
    }
    (CONFIGS_DIR / "visdrone_synth.yaml").write_text(yaml.safe_dump(synth_cfg, sort_keys=False), encoding="utf-8")

    # Render assets/03_synthetic_samples.png (6 zoomed crops centered on pasted objects)
    if readme_examples:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=150)
        for ax, (img, nboxes) in zip(axes.ravel(), readme_examples):
            cid, x1, y1, x2, y2 = nboxes[0]
            h, w = img.shape[:2]
            cx1, cy1 = max(0, x1 - 110), max(0, y1 - 110)
            cx2, cy2 = min(w, x2 + 110), min(h, y2 + 110)
            crop = img[cy1:cy2, cx1:cx2].copy()
            for bcid, bx1, by1, bx2, by2 in nboxes:
                if bx2 > cx1 and bx1 < cx2 and by2 > cy1 and by1 < cy2:
                    cv2.rectangle(crop, (bx1 - cx1, by1 - cy1), (bx2 - cx1, by2 - cy1), (255, 80, 0), 2)
                    cv2.putText(
                        crop,
                        f"synth:{CLASS_NAMES[bcid]}",
                        (max(0, bx1 - cx1), max(12, by1 - cy1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 110, 0),
                        1,
                        cv2.LINE_AA,
                    )
            ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            ax.axis("off")
        fig.suptitle("Targeted Small-Object Synthetic Samples (Train-Only Crops, Blended + UAV Blur/Noise)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "03_synthetic_samples.png", bbox_inches="tight")
        plt.close(fig)

    print(f"\n[DONE] Generated {args.num_images} synthetic frames ({total_pasted:,} pasted small vehicles).")
    print(f"[QA] 30 visual check frames -> {QA_DIR}")
    print(f"[CONFIG] {CONFIGS_DIR / 'visdrone_synth.yaml'}")


if __name__ == "__main__":
    main()
