"""
EDA — 安全帽数据集探索性分析
==============================
产出:
  - bbox 尺寸分布图 (小/中/大目标比例)
  - bbox 宽高比分布图
  - 每图目标数量分布
  - bbox 中心点热力图
  - 标签质量检查报告
用法: python eda.py
"""

import os
import yaml
import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

# 设置中文字体（Windows 用 SimHei）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_yaml(yaml_path="data.yaml"):
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def parse_label(label_path, img_w, img_h):
    """解析单个 YOLO label 文件, 返回 bbox 列表 (x1,y1,x2,y2,w,h)"""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id, cx, cy, w, h = map(float, parts)
            # YOLO 归一化坐标 → 像素坐标
            x1 = (cx - w/2) * img_w
            y1 = (cy - h/2) * img_h
            x2 = (cx + w/2) * img_w
            y2 = (cy + h/2) * img_h
            bw = w * img_w
            bh = h * img_h
            boxes.append({
                "class": int(cls_id),
                "cx_norm": cx, "cy_norm": cy,
                "w_norm": w, "h_norm": h,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "w_px": bw, "h_px": bh,
                "area_px": bw * bh
            })
    return boxes


def analyze_dataset(cfg):
    """主分析函数"""
    output_dir = Path("eda_output")
    output_dir.mkdir(exist_ok=True)

    # 自动发现数据集路径
    dataset_root = Path(cfg.get("path", "dataset"))
    if not dataset_root.exists():
        # fallback: 从 yaml 里的相对路径推导
        dataset_root = Path("dataset")

    names = cfg.get("names", ["head"])
    nc = cfg.get("nc", len(names))

    print(f"{'='*60}")
    print(f"数据集分析: {cfg.get('roboflow', {}).get('project', 'Unknown')}")
    print(f"类别数: {nc}, 类别名: {names}")
    print(f"{'='*60}")

    # ==== 遍历所有 split ====
    for split in ["train", "valid", "test"]:
        split_label_dir = dataset_root / split / "labels"
        split_image_dir = dataset_root / split / "images"

        if not split_label_dir.exists():
            print(f"  [跳过] {split}: 目录不存在 ({split_label_dir})")
            continue

        label_files = sorted(split_label_dir.glob("*.txt"))
        if not label_files:
            print(f"  [跳过] {split}: 无标签文件")
            continue

        # 统计容器
        all_areas = []
        all_aspect_ratios = []
        all_centers = []          # (cx_norm, cy_norm)
        objs_per_image = []
        bbox_sizes_px = []        # (w_px, h_px)
        empty_images = 0
        total_boxes = 0
        outlier_boxes = 0         # 越界 bbox
        class_counts = defaultdict(int)

        for lf in label_files:
            # 找到对应图片获取尺寸
            stem = lf.stem
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]:
                candidate = split_image_dir / f"{stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            if img_path is None:
                continue

            # 读图片尺寸（只读头，不解码全图，快）
            img = cv2.imread(str(img_path))
            if img is None:
                # 有些图可能损坏，用默认尺寸
                img_h, img_w = 640, 640
            else:
                img_h, img_w = img.shape[:2]

            boxes = parse_label(str(lf), img_w, img_h)
            objs_per_image.append(len(boxes))
            if len(boxes) == 0:
                empty_images += 1

            for b in boxes:
                total_boxes += 1
                class_counts[b["class"]] += 1
                all_areas.append(b["area_px"])
                if b["h_px"] > 0:
                    all_aspect_ratios.append(b["w_px"] / b["h_px"])
                all_centers.append((b["cx_norm"], b["cy_norm"]))
                bbox_sizes_px.append((b["w_px"], b["h_px"]))

                # 越界检测
                if b["x1"] < -5 or b["y1"] < -5 or b["x2"] > img_w+5 or b["y2"] > img_h+5:
                    outlier_boxes += 1

        # ==== 打印摘要 ====
        print(f"\n{'─'*50}")
        print(f"  [{split.upper()}] 图片: {len(label_files)} | 总框数: {total_boxes} | 空图: {empty_images}")
        print(f"  每图目标: min={min(objs_per_image):.0f}, max={max(objs_per_image):.0f}, "
              f"mean={np.mean(objs_per_image):.1f}, median={np.median(objs_per_image):.0f}")
        if len(all_areas) > 0:
            areas = np.array(all_areas)
            print(f"  bbox area (px^2): min={areas.min():.0f}, max={areas.max():.0f}, "
                  f"mean={areas.mean():.0f}, median={np.median(areas):.0f}")
            # COCO standard: <32^2 = small, 32^2~96^2 = medium, >96^2 = large
            small = (areas < 32*32).sum()
            medium = ((areas >= 32*32) & (areas < 96*96)).sum()
            large = (areas >= 96*96).sum()
            print(f"  small(<32^2): {small} ({100*small/len(areas):.1f}%) | "
                  f"medium(32^2~96^2): {medium} ({100*medium/len(areas):.1f}%) | "
                  f"large(>96^2): {large} ({100*large/len(areas):.1f}%)")
        if class_counts:
            for cid, cnt in sorted(class_counts.items()):
                print(f"  类别 [{cid}] {names[cid] if cid < len(names) else '?'}: {cnt}")
        if outlier_boxes > 0:
            print(f"  [!] Outlier bbox: {outlier_boxes} ({100*outlier_boxes/max(total_boxes,1):.2f}%)")

        # ==== 绘图 ====
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f"数据集 EDA — {split.upper()}  ({len(label_files)} images)", fontsize=14)

        # 1. bbox 面积分布（对数坐标）
        if len(all_areas) > 0:
            ax = axes[0, 0]
            ax.hist(np.log10(np.array(all_areas) + 1), bins=50, color='steelblue', edgecolor='white', alpha=0.85)
            ax.set_title("bbox 面积分布 (log10)")
            ax.set_xlabel("log10(area px^2)")
            ax.set_ylabel("数量")

        # 2. 宽高比分布
        if len(all_aspect_ratios) > 0:
            ax = axes[0, 1]
            ar = np.array(all_aspect_ratios)
            ar = np.clip(ar, 0.1, 3.0)  # 裁剪极端值
            ax.hist(ar, bins=40, color='darkorange', edgecolor='white', alpha=0.85)
            ax.axvline(x=1.0, color='red', linestyle='--', alpha=0.5)
            ax.set_title("bbox 宽高比分布")
            ax.set_xlabel("宽/高")
            ax.set_ylabel("数量")

        # 3. 每图目标数分布
        ax = axes[0, 2]
        ax.hist(objs_per_image, bins=range(0, max(objs_per_image)+2), color='forestgreen', edgecolor='white', alpha=0.85)
        ax.set_title("每图目标数量分布")
        ax.set_xlabel("目标数")
        ax.set_ylabel("图片数")

        # 4. bbox 尺寸散点图 (w vs h)
        if len(bbox_sizes_px) > 0:
            ax = axes[1, 0]
            sizes = np.array(bbox_sizes_px)
            # 采样避免太密（最多5000点）
            sample_idx = np.random.choice(len(sizes), min(5000, len(sizes)), replace=False)
            ax.scatter(sizes[sample_idx, 0], sizes[sample_idx, 1], alpha=0.3, s=2, c='steelblue')
            # COCO 分界线
            ax.axhline(y=32, color='orange', linestyle='--', alpha=0.7, label='small<32')
            ax.axvline(x=32, color='orange', linestyle='--', alpha=0.7)
            ax.axhline(y=96, color='red', linestyle='--', alpha=0.7, label='medium<96')
            ax.axvline(x=96, color='red', linestyle='--', alpha=0.7)
            ax.set_title("bbox 宽×高 散点图")
            ax.set_xlabel("宽 (px)")
            ax.set_ylabel("高 (px)")
            ax.legend(fontsize=8)

        # 5. bbox 中心点热力图
        if len(all_centers) > 0:
            ax = axes[1, 1]
            centers = np.array(all_centers)
            heatmap, xedges, yedges = np.histogram2d(
                centers[:, 0], centers[:, 1], bins=30, range=[[0, 1], [0, 1]]
            )
            ax.imshow(heatmap.T, origin='lower', cmap='hot', aspect='auto',
                       extent=[0, 1, 0, 1])
            ax.set_title("bbox 中心点热力图")
            ax.set_xlabel("归一化 x")
            ax.set_ylabel("归一化 y")

        # 6. 类别分布
        ax = axes[1, 2]
        cls_labels = [names[c] if c < len(names) else f"cls_{c}" for c in sorted(class_counts.keys())]
        cls_vals = [class_counts[c] for c in sorted(class_counts.keys())]
        bars = ax.bar(cls_labels, cls_vals, color=['steelblue', 'darkorange', 'forestgreen'][:len(cls_labels)])
        ax.set_title("类别分布")
        ax.set_ylabel("数量")
        for bar, val in zip(bars, cls_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+10, str(val),
                    ha='center', fontsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        save_path = output_dir / f"eda_{split}.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  图表已保存: {save_path}")

    # ==== 汇总报告 ====
    print(f"\n{'='*60}")
    print(f"EDA 完成! 图表保存在: {output_dir.resolve()}")
    print(f"{'='*60}")
    return output_dir


if __name__ == "__main__":
    cfg = load_yaml("data.yaml")
    analyze_dataset(cfg)
