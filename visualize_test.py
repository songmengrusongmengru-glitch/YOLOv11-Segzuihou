import os
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path

def create_four_pane_viz(model_path, data_path, save_dir, num_samples=20):
    # 1. 加载模型
    model = YOLO(model_path)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. 定义路径
    test_img_dir = Path(data_path) / 'test/images'
    test_gt_dir = Path(data_path) / 'test/labels_original_png' # 引用你之前的原始标签
    
    # 3. 获取测试图片列表
    img_files = sorted(list(test_img_dir.glob("*.png")))[:num_samples] # 随机取前几个测试
    
    print(f"正在为 {len(img_files)} 张测试图片生成四宫格可视化...")
    
    for img_file in img_files:
        filename = img_file.stem
        gt_file = test_gt_dir / f"{filename}.png"
        
        if not gt_file.exists():
            print(f"警告: 找不到 Ground Truth: {gt_file}")
            continue
            
        # A. 加载原图 (RGB)
        img_rgb = Image.open(img_file).convert('RGB')
        
        # B. 加载 Ground Truth (L 模式, {0, 255} -> {0, 1})
        gt_mask = np.array(Image.open(gt_file).convert('L'))
        gt_mask[gt_mask > 127] = 1 # 阈值化，确保只有0和1
        
        # C. 模型推理 (Mask 预测)
        results = model.predict(img_file, conf=0.25, imgsz=512, verbose=False)
        pred_res = results[0]
        
        # 获取预测 Mask (0, 1)，调整为 512x512
        if pred_res.masks is not None:
            pred_mask = pred_res.masks.data[0].cpu().numpy() # 取第一个实例的Mask
            pred_mask = cv2.resize(pred_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        else:
            pred_mask = np.zeros((512, 512), dtype=np.uint8)
            
        pred_mask = (pred_mask > 0.5).astype(np.uint8) # 阈值化

        # D. 计算 Overlay (混淆颜色)
        # 绿色: True Positive (TP), GT=1, Pred=1
        # 红色: False Positive (FP), GT=0, Pred=1 (误检)
        # 蓝色: False Negative (FN), GT=1, Pred=0 (漏检)
        overlay_img = np.array(img_rgb).copy()
        
        # TP: 绿色 (0, 255, 0)
        tp = np.logical_and(gt_mask == 1, pred_mask == 1)
        overlay_img[tp] = np.array([0, 255, 0]) * 0.5 + overlay_img[tp] * 0.5
        
        # FP: 红色 (255, 0, 0)
        fp = np.logical_and(gt_mask == 0, pred_mask == 1)
        overlay_img[fp] = np.array([255, 0, 0]) * 0.7 + overlay_img[fp] * 0.3
        
        # FN: 蓝色 (0, 0, 255)
        fn = np.logical_and(gt_mask == 1, pred_mask == 0)
        overlay_img[fn] = np.array([0, 0, 255]) * 0.7 + overlay_img[fn] * 0.3
        
        # E. 使用 Matplotlib 拼接四个面板
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        plt.subplots_adjust(wspace=0.01) # 减小面板间距
        
        # 1. 原图
        axes[0].imshow(img_rgb)
        axes[0].set_title("Image", fontsize=14)
        axes[0].axis('off')
        
        # 2. GT Mask
        # 使用 seaborn 的黑白 colormap
        axes[1].imshow(gt_mask, cmap='gray') 
        axes[1].set_title("Ground Truth", fontsize=14)
        axes[1].axis('off')
        
        # 3. Pred Mask
        axes[2].imshow(pred_mask, cmap='gray')
        axes[2].set_title("Predicted Mask", fontsize=14)
        axes[2].axis('off')
        
        # 4. Overlay (with Color Key)
        axes[3].imshow(overlay_img)
        axes[3].set_title("Overlay (TP:Gr FP:Rd FN:Bl)", fontsize=14)
        axes[3].axis('off')
        
        # 保存可视化
        save_path = save_dir / f"{filename}_viz.png"
        plt.savefig(save_path, dpi=100, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig) # 释放显存
        
    print(f"所有可视化已保存至: {save_dir}")

# --- 主程序 ---
if __name__ == "__main__":
    # 你训练出的 best.pt 的真实路径
    MODEL_PATH = "Mural_Segmentation/yolo11_mural_v1/weights/best.pt"
    # 数据集根目录绝对路径
    DATA_PATH = "/root/lanyun-tmp/basline/ultralytics/data/Mural_seg_standardized"
    # 可视化结果保存目录
    SAVE_DIR = "Test_Visualization_Results"
    # 测试数量
    NUM_SAMPLES = 152 # 全部测试

    create_four_pane_viz(MODEL_PATH, DATA_PATH, SAVE_DIR, NUM_SAMPLES)