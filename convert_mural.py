import cv2
import os
from pathlib import Path

def mask_to_yolo(mask_path, save_path):
    # 读取 L 模式单通道图
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None: return
    
    # 二值化提取轮廓
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    results = []
    for cnt in contours:
        if len(cnt) < 3: continue
        # 坐标归一化 (x/512, y/512)
        pts = cnt.reshape(-1, 2) / 512.0
        # 格式：类别ID(0) x1 y1 x2 y2 ...
        line = "0 " + " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in pts])
        results.append(line)
    
    with open(save_path, 'w') as f:
        f.write("\n".join(results))

# 遍历 train, val, test
data_root = Path("/root/lanyun-tmp/basline/MuralDH/Mural_seg_standardized")
for split in ['train', 'val', 'test']:
    print(f"正在处理: {split}")
    mask_dir = data_root / split / 'labels'
    txt_dir = data_root / split / 'labels_yolo_txt'
    txt_dir.mkdir(exist_ok=True)
    
    for mask_file in mask_dir.glob("*.png"):
        mask_to_yolo(mask_file, txt_dir / f"{mask_file.stem}.txt")

print("转换完成！")