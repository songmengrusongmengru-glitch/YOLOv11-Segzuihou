#!/usr/bin/env python3
"""
Convert PNG mask labels to YOLO segmentation polygon format.

Reads 8-bit grayscale PNG masks from each split's labels/ directory
and writes YOLO-format .txt files (one per image) containing:
    class_id x1 y1 x2 y2 ... xn yn
with coordinates normalized to [0, 1].

The original PNG masks are left untouched; new .txt files are written
into the same labels/ directory.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# ---- fix PYTHONPATH to avoid local empty ultralytics dir ----
_LOCAL = "/data/home/tg100043/baseline/basline/ultralytics"
for _p in list(sys.path):
    if _LOCAL in _p:
        sys.path.remove(_p)
# CWD doesn't matter for this script; stay where we are
if os.getcwd().startswith("/tmp"):
    os.chdir(os.environ.get("HOME", "/data/home/tg100043"))

DATA_ROOT = Path("/data/home/tg100043/baseline/basline/CrackSegFormer/dataset/Mural_seg_standardized")
SPLITS = ["train", "val", "test"]


def mask_to_yolo_polygons(mask_path: Path, save_path: Path, img_size: int = 512) -> int:
    """Convert one PNG mask to a YOLO polygon .txt file.

    Returns the number of contours written.
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return 0

    # Binary threshold: any pixel > 127 counts as foreground (disease)
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float32)
        # Normalize to [0, 1]
        pts[:, 0] /= img_size
        pts[:, 1] /= img_size
        # Clamp to [0, 1] to be safe
        pts = np.clip(pts, 0.0, 1.0)
        line = "0 " + " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in pts])
        lines.append(line)

    save_path.write_text("\n".join(lines), encoding="utf-8")
    return len(lines)


def main() -> None:
    print(f"Data root: {DATA_ROOT}")
    for split in SPLITS:
        label_dir = DATA_ROOT / split / "labels"
        if not label_dir.is_dir():
            print(f"  [{split}] SKIP — labels dir not found")
            continue

        png_files = sorted(label_dir.glob("*.png"))
        if not png_files:
            print(f"  [{split}] SKIP — no PNG files found")
            continue

        print(f"  [{split}] Converting {len(png_files)} masks...")
        count = 0
        for png_path in png_files:
            txt_path = label_dir / f"{png_path.stem}.txt"
            n = mask_to_yolo_polygons(png_path, txt_path)
            count += 1
            if count % 100 == 0 or count == len(png_files):
                print(f"    {count}/{len(png_files)} done")

        print(f"  [{split}] ✓ {len(png_files)} masks → YOLO .txt")

    print("\nDone! All splits converted.")


if __name__ == "__main__":
    main()
