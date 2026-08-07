#!/usr/bin/env python3
"""
Training script for YOLO11-seg on Mural Disease Segmentation.

Dataset : CrackSegFormer Mural_seg_standardized (PNG masks → YOLO txt)
Model   : yolo11s-seg.pt
Seed    : 42 (fixed everywhere)
Monitor : pixel-level disease IoU (early stopping, patience=20)
Optim   : AdamW
Epochs  : 200

Output per epoch:
  [DiseaseIoU] IoU / Dice / Precision / Recall (pixel-level on val set)
"""
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# ============================================================
# CLI: python train_mural_seg.py [--seed 42]
# ============================================================
_SEED = 42
_argv = sys.argv[1:]
if "--seed" in _argv:
    _idx = _argv.index("--seed")
    _SEED = int(_argv[_idx + 1])

# ============================================================
# PYTHONPATH — remove local empty ultralytics dir
# ============================================================
_LOCAL = "/data/home/tg100043/baseline/basline/ultralytics"
for _p in list(sys.path):
    if _LOCAL in _p:
        sys.path.remove(_p)

WORKSPACE = "/data/home/tg100043/workspace/yolo11_mural"
os.makedirs(WORKSPACE, exist_ok=True)
os.chdir(WORKSPACE)

# ============================================================
# ALL random seeds
# ============================================================
SEED = _SEED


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

# after seeds: import ultralytics
from ultralytics import YOLO                          # noqa: E402
from ultralytics.utils.callbacks import base as cb    # noqa: E402

# ============================================================
# Paths
# ============================================================
DATA_YAML = (
    "/data/home/tg100043/baseline/basline/ultralytics/data/mural_crackseg.yaml"
)
MODEL_PATH = (
    "/data/home/tg100043/baseline/basline/ultralytics/yolo11s-seg.pt"
)
DATA_ROOT = Path(
    "/data/home/tg100043/baseline/basline/CrackSegFormer/dataset/"
    "Mural_seg_standardized"
)
PROJECT_DIR = "/data/home/tg100043/baseline/basline/ultralytics/runs/segment"
RUN_NAME = f"yolo11s_mural_seed{SEED}"

# ============================================================
# Pixel-level metric helpers (GT = PNG mask)
# ============================================================


def load_gt_mask_png(label_dir: Path, stem: str) -> np.ndarray:
    png_path = label_dir / f"{stem}.png"
    if not png_path.exists():
        return np.zeros((512, 512), dtype=np.uint8)
    mask = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros((512, 512), dtype=np.uint8)
    return (mask > 127).astype(np.uint8)


def predict_mask_from_result(result, h: int, w: int) -> np.ndarray:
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


def compute_pixel_metrics(
    yolo_model,
    image_dir: Path,
    label_dir: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
) -> dict:
    """Pixel-level IoU/Dice/Precision/Recall using PNG-mask ground truth."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = sorted(
        [p for p in image_dir.iterdir() if p.suffix.lower() in exts]
    )
    if not image_paths:
        raise RuntimeError(f"No images in {image_dir}")

    tp = np.uint64(0)
    fp = np.uint64(0)
    fn = np.uint64(0)
    per_image_lines = ["image,tp,fp,fn,iou,dice,precision,recall"]

    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_mask = load_gt_mask_png(label_dir, img_path.stem)

        result = yolo_model.predict(
            source=str(img_path),
            imgsz=imgsz, conf=conf, iou=iou,
            retina_masks=True, verbose=False, save=False,
        )[0]
        pred_mask = predict_mask_from_result(result, h, w)

        if pred_mask.shape[:2] != gt_mask.shape[:2]:
            pred_mask = cv2.resize(
                pred_mask, (gt_mask.shape[1], gt_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        tp_i = np.uint64(np.logical_and(pred_mask == 1, gt_mask == 1).sum())
        fp_i = np.uint64(np.logical_and(pred_mask == 1, gt_mask == 0).sum())
        fn_i = np.uint64(np.logical_and(pred_mask == 0, gt_mask == 1).sum())
        tp += tp_i; fp += fp_i; fn += fn_i

        d_iou = tp_i + fp_i + fn_i
        d_dice = 2 * tp_i + fp_i + fn_i
        per_image_lines.append(
            f"{img_path.name},{int(tp_i)},{int(fp_i)},{int(fn_i)},"
            f"{float(tp_i / d_iou) if d_iou else 0:.6f},"
            f"{float(2 * tp_i / d_dice) if d_dice else 0:.6f},"
            f"{float(tp_i / (tp_i + fp_i)) if (tp_i + fp_i) else 0:.6f},"
            f"{float(tp_i / (tp_i + fn_i)) if (tp_i + fn_i) else 0:.6f}"
        )

    d_iou = tp + fp + fn
    d_dice = 2 * tp + fp + fn
    return {
        "images": len(image_paths),
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "iou": float(tp / d_iou) if d_iou else 0.0,
        "dice": float(2 * tp / d_dice) if d_dice else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "per_image_csv": "\n".join(per_image_lines) + "\n",
    }


# ============================================================
# DiseaseIoU Callback  (deepcopy-safe — no YOLO instance stored)
# ============================================================

class DiseaseIoUCallback:
    """Pixel-level disease IoU evaluator + early-stopping controller.

    IMPORTANT: this class stores ONLY plain data (paths, scalars, lists).
    It does NOT hold a YOLO model reference, so it survives deepcopy
    (which ultralytics runs on ``default_callbacks`` whenever a new
    model or trainer is created).
    """

    def __init__(
        self,
        val_image_dir: Path,
        val_label_dir: Path,
        patience: int = 20,
        min_delta: float = 1e-4,
    ):
        self.val_image_dir = str(val_image_dir)  # store as str — safe
        self.val_label_dir = str(val_label_dir)
        self.patience = patience
        self.min_delta = min_delta

        self.best_iou: float = -1.0
        self.best_epoch: int = 0
        self.counter: int = 0
        self.metrics_history: list = []

    def __call__(self, trainer) -> None:
        epoch = trainer.epoch + 1

        # Build a YOLO wrapper from the latest saved checkpoint.
        # This is the safest way to get a predict()-capable model
        # without holding a reference to the training model (which
        # would break deepcopy).
        last_pt = Path(trainer.save_dir) / "weights" / "last.pt"
        if not last_pt.is_file():
            print("[DiseaseIoU] last.pt not found — skipping")
            return
        eval_model = YOLO(str(last_pt))

        print(f"\n{'=' * 60}")
        print(f"[DiseaseIoU] Pixel-level val eval — epoch {epoch}")
        print(f"{'=' * 60}")

        metrics = compute_pixel_metrics(
            eval_model,
            Path(self.val_image_dir),
            Path(self.val_label_dir),
        )
        current_iou = metrics["iou"]

        print(
            f"[DiseaseIoU] IoU={current_iou:.6f}  "
            f"Dice={metrics['dice']:.6f}  "
            f"Precision={metrics['precision']:.6f}  "
            f"Recall={metrics['recall']:.6f}"
        )

        if current_iou > (self.best_iou + self.min_delta):
            self.best_iou = current_iou
            self.best_epoch = epoch
            self.counter = 0
            print(
                f"[DiseaseIoU] ^ New best disease IoU: {current_iou:.6f} "
                f"(epoch {epoch})"
            )
        else:
            self.counter += 1
            print(
                f"[DiseaseIoU] v No improvement for {self.counter} epochs "
                f"(best: {self.best_iou:.6f} at epoch {self.best_epoch})"
            )

        trainer.fitness = current_iou  # for YOLO logs

        self.metrics_history.append({
            "epoch": epoch,
            "iou": metrics["iou"],
            "dice": metrics["dice"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "tp": metrics["tp"], "fp": metrics["fp"], "fn": metrics["fn"],
        })

        hist_path = Path(trainer.save_dir) / "disease_iou_metrics.json"
        hist_path.write_text(json.dumps({
            "best_iou": self.best_iou,
            "best_epoch": self.best_epoch,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "history": self.metrics_history,
        }, indent=2), encoding="utf-8")

        if self.counter >= self.patience:
            print(
                f"[DiseaseIoU] STOP — no improvement for {self.patience} epochs."
            )
            trainer.stop = True

        print(f"{'=' * 60}\n")


# ============================================================
# Main
# ============================================================


def main() -> None:
    print("=" * 60)
    print("YOLO11s-seg  Mural Disease Segmentation")
    print(f"Model:      yolo11s-seg.pt")
    print(f"Data:       {DATA_YAML}")
    print(f"Seed:       {SEED}")
    print(f"Early stop: disease IoU, patience=20")
    print(f"Optimizer:  AdamW, 500 epochs, batch=32")
    print("=" * 60)

    for p in [DATA_YAML, MODEL_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")

    val_image_dir = DATA_ROOT / "val" / "images"
    val_label_dir = DATA_ROOT / "val" / "labels"
    assert val_image_dir.is_dir(), f"Missing: {val_image_dir}"
    assert val_label_dir.is_dir(), f"Missing: {val_label_dir}"

    # ---- build callback (deepcopy-safe — no YOLO ref inside) ----
    disease_iou_cb = DiseaseIoUCallback(
        val_image_dir=val_image_dir,
        val_label_dir=val_label_dir,
        patience=20,
        min_delta=1e-4,
    )

    # Register on global default_callbacks so the trainer picks it up.
    # The callback stores only plain data, so deepcopy works fine.
    cb.default_callbacks.setdefault("on_fit_epoch_end", [])
    cb.default_callbacks["on_fit_epoch_end"].append(disease_iou_cb)

    # ---- load model ----
    model = YOLO(MODEL_PATH)

    # ---- train ----
    print("\nStarting training...\n")
    model.train(
        data=DATA_YAML,
        epochs=500,
        imgsz=640,
        batch=32,
        device=0,
        workers=8,
        seed=SEED,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.01, lrf=0.01,
        momentum=0.937, weight_decay=0.0005,
        warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
        cos_lr=False,
        auto_augment="randaugment",
        degrees=0.0, translate=0.1, scale=0.5, shear=0.0,
        perspective=0.0, flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.0, copy_paste=0.0, erasing=0.4,
        box=7.5, cls=0.5, dfl=1.5,
        overlap_mask=True, mask_ratio=4,
        patience=200,  # YOLO built-in off → our callback handles it
        save=True, save_period=-1,
        val=True, plots=True,
        project=PROJECT_DIR, name=RUN_NAME, exist_ok=True,
    )

    # ================================================================
    # CLEANUP: remove our callback from global default_callbacks
    # before creating any new YOLO instance (otherwise deepcopy of
    # default_callbacks will try to copy stale training objects).
    # ================================================================
    if disease_iou_cb in cb.default_callbacks.get("on_fit_epoch_end", []):
        cb.default_callbacks["on_fit_epoch_end"].remove(disease_iou_cb)

    # ================================================================
    # Test-set evaluation with best checkpoint
    # ================================================================
    print("\n" + "=" * 60)
    print("Test-set evaluation (best.pt)")
    print("=" * 60)

    best_pt = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    if not best_pt.is_file():
        print(f"WARNING: best.pt not found at {best_pt}")
        return

    test_image_dir = DATA_ROOT / "test" / "images"
    test_label_dir = DATA_ROOT / "test" / "labels"
    if not test_image_dir.is_dir() or not test_label_dir.is_dir():
        print("WARNING: test split not found, skipping.")
        return

    best_model = YOLO(str(best_pt))
    test_metrics = compute_pixel_metrics(
        best_model, test_image_dir, test_label_dir
    )

    print("\n--- Test Set (disease pixel-level) ---")
    print(
        f"Images:     {test_metrics['images']}\n"
        f"TP:         {test_metrics['tp']}\n"
        f"FP:         {test_metrics['fp']}\n"
        f"FN:         {test_metrics['fn']}\n"
        f"IoU:        {test_metrics['iou']:.6f}\n"
        f"Dice:       {test_metrics['dice']:.6f}\n"
        f"Precision:  {test_metrics['precision']:.6f}\n"
        f"Recall:     {test_metrics['recall']:.6f}"
    )

    test_out_dir = Path(PROJECT_DIR) / RUN_NAME / "test_eval"
    test_out_dir.mkdir(parents=True, exist_ok=True)
    (test_out_dir / "metrics.json").write_text(json.dumps({
        **{k: v for k, v in test_metrics.items() if k != "per_image_csv"},
        "formula": {
            "iou": "TP / (TP + FP + FN)",
            "dice": "2TP / (2TP + FP + FN)",
            "precision": "TP / (TP + FP)",
            "recall": "TP / (TP + FN)",
        },
    }, indent=2), encoding="utf-8")
    (test_out_dir / "per_image_metrics.csv").write_text(
        test_metrics["per_image_csv"], encoding="utf-8"
    )
    print(f"\nTest metrics saved → {test_out_dir}")
    print("\nDone!")


if __name__ == "__main__":
    main()
