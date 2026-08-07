import argparse
import json
import os
import random
import sys
from pathlib import Path

# Fix PYTHONPATH to avoid local empty ultralytics directory shadowing
_LOCAL_ULTRALYTICS = "/data/home/tg100043/baseline/basline/ultralytics"
for _p in list(sys.path):
    if _LOCAL_ULTRALYTICS in _p:
        sys.path.remove(_p)
os.chdir("/tmp")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ============================================================
# Fix all random seeds for reproducibility
# ============================================================
SEED = 42


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


set_all_seeds(SEED)


def load_gt_mask(label_path: Path, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if not label_path.exists():
        return mask

    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        if coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        pts[:, 0] = np.clip(np.round(pts[:, 0] * (w - 1)), 0, w - 1)
        pts[:, 1] = np.clip(np.round(pts[:, 1] * (h - 1)), 0, h - 1)
        pts = pts.astype(np.int32)
        if pts.shape[0] >= 3:
            cv2.fillPoly(mask, [pts], 1)
    return mask


def predict_mask(result, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if result.masks is None or len(result.masks.xy) == 0:
        return mask

    for poly in result.masks.xy:
        pts = np.asarray(poly, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        pts[:, 0] = np.clip(np.round(pts[:, 0]), 0, w - 1)
        pts[:, 1] = np.clip(np.round(pts[:, 1]), 0, h - 1)
        pts = pts.astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to best.pt")
    parser.add_argument("--data-root", type=str, required=True, help="Dataset root path")
    parser.add_argument("--split", type=str, default="test", help="Dataset split, e.g. test")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    image_dir = data_root / args.split / "images"
    label_dir = data_root / args.split / "labels"
    out_dir = Path(args.out_dir)
    pred_mask_dir = out_dir / "pred_masks"
    pred_mask_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in exts])
    if not image_paths:
        raise RuntimeError(f"No images found in {image_dir}")

    model = YOLO(args.model)

    tp = np.uint64(0)
    fp = np.uint64(0)
    fn = np.uint64(0)
    per_image_lines = ["image,tp,fp,fn,iou,dice,precision,recall"]

    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        h, w = img.shape[:2]

        label_path = label_dir / f"{img_path.stem}.txt"
        gt_mask = load_gt_mask(label_path, h, w)

        result = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            retina_masks=True,
            verbose=False,
            save=False,
        )[0]
        pred_mask = predict_mask(result, h, w)

        # Save pure segmentation mask only: black background + white disease area.
        cv2.imwrite(str(pred_mask_dir / f"{img_path.stem}.png"), pred_mask * 255)

        tp_i = np.uint64(np.logical_and(pred_mask == 1, gt_mask == 1).sum())
        fp_i = np.uint64(np.logical_and(pred_mask == 1, gt_mask == 0).sum())
        fn_i = np.uint64(np.logical_and(pred_mask == 0, gt_mask == 1).sum())
        tp += tp_i
        fp += fp_i
        fn += fn_i

        iou_i = float(tp_i / (tp_i + fp_i + fn_i)) if (tp_i + fp_i + fn_i) > 0 else 0.0
        dice_i = float((2 * tp_i) / (2 * tp_i + fp_i + fn_i)) if (2 * tp_i + fp_i + fn_i) > 0 else 0.0
        pre_i = float(tp_i / (tp_i + fp_i)) if (tp_i + fp_i) > 0 else 0.0
        rec_i = float(tp_i / (tp_i + fn_i)) if (tp_i + fn_i) > 0 else 0.0

        per_image_lines.append(
            f"{img_path.name},{int(tp_i)},{int(fp_i)},{int(fn_i)},{iou_i:.6f},{dice_i:.6f},{pre_i:.6f},{rec_i:.6f}"
        )

        if idx % 20 == 0 or idx == len(image_paths):
            print(f"[{idx}/{len(image_paths)}] processed")

    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    dice = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    metrics = {
        "images": len(image_paths),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "formula": {
            "iou": "TP / (TP + FP + FN)",
            "dice": "2TP / (2TP + FP + FN)",
            "precision": "TP / (TP + FP)",
            "recall": "TP / (TP + FN)",
        },
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "per_image_metrics.csv").write_text("\n".join(per_image_lines) + "\n", encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Pred masks: {pred_mask_dir}")
    print(f"Metrics: {out_dir / 'metrics.json'}")
    print(f"Per-image metrics: {out_dir / 'per_image_metrics.csv'}")


if __name__ == "__main__":
    main()
