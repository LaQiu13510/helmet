"""
错误分析与模型诊断
====================
功能:
  1. 在测试集上推理，计算误检(FP)和漏检(FN)
  2. 按目标尺寸分桶统计 mAP
  3. 可视化最差的 N 个预测结果
  4. 绘制 PR 曲线补充分析

用法:
  python error_analysis.py --weights runs/experiments/A1_baseline_noaug/weights/best.pt
  python error_analysis.py --weights runs/train/exp/weights/best.pt --conf 0.25
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def xywh2xyxy(box, img_w, img_h):
    """YOLO 标签 (cls cx cy w h) 归一化 → 像素坐标 (x1 y1 x2 y2)"""
    cx, cy, w, h = box[1], box[2], box[3], box[4]
    x1 = (cx - w/2) * img_w
    y1 = (cy - h/2) * img_h
    x2 = (cx + w/2) * img_w
    y2 = (cy + h/2) * img_h
    return [x1, y1, x2, y2]


def compute_iou(boxA, boxB):
    """两个 bbox 的 IoU"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    denom = boxAArea + boxBArea - interArea
    return interArea / denom if denom > 0 else 0


def match_predictions(gt_boxes, pred_boxes, iou_thresh=0.5):
    """
    匹配 GT 和预测框，返回 TP/FP/FN
    返回: (tp_preds, fp_preds, fn_gts)
    """
    tp_preds = [False] * len(pred_boxes)
    matched_gt = [False] * len(gt_boxes)

    for pi, pred in enumerate(pred_boxes):
        best_iou = 0
        best_gi = -1
        for gi, gt in enumerate(gt_boxes):
            if matched_gt[gi]:
                continue
            iou = compute_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_thresh and best_gi >= 0:
            tp_preds[pi] = True
            matched_gt[best_gi] = True

    fp_preds = [not tp for tp in tp_preds]
    fn_gts = [not m for m in matched_gt]

    return tp_preds, fp_preds, fn_gts


def classify_size(area_px):
    """COCO 目标尺寸分类"""
    if area_px < 32 * 32:
        return "small"
    elif area_px < 96 * 96:
        return "medium"
    else:
        return "large"


def run_error_analysis(weights_path, data_yaml="data.yaml", conf=0.25, iou_thresh=0.5,
                       output_dir="error_analysis_output"):
    """主分析流程"""
    import yaml
    from ultralytics import YOLO

    os.makedirs(output_dir, exist_ok=True)

    # 加载模型
    print(f"加载模型: {weights_path}")
    model = YOLO(weights_path)

    # 加载数据配置
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", ["head"])

    # 确定测试集路径
    dataset_root = Path("dataset")
    test_img_dir = dataset_root / "test" / "images"
    test_label_dir = dataset_root / "test" / "labels"

    if not test_img_dir.exists():
        print(f"错误: 测试集目录不存在 {test_img_dir}")
        return

    img_files = sorted(test_img_dir.glob("*"))
    img_files = [f for f in img_files if f.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}]
    print(f"测试图片数: {len(img_files)}")

    # ==== 逐图分析 ====
    image_results = []          # 每张图的详细结果
    all_fp_examples = []        # 误检案例
    all_fn_examples = []        # 漏检案例
    size_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "total_gt": 0})

    for img_path in tqdm(img_files, desc="推理中"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        # 读取 GT 标签
        label_path = test_label_dir / f"{img_path.stem}.txt"
        gt_boxes = []
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    bbox = xywh2xyxy([cls_id] + [float(x) for x in parts[1:5]], img_w, img_h)
                    area = (bbox[2]-bbox[0]) * (bbox[3]-bbox[1])
                    gt_boxes.append({
                        "class": cls_id,
                        "bbox": bbox,
                        "area": area,
                        "size": classify_size(area),
                    })

        # 模型推理
        results = model(img_path, conf=conf, verbose=False)
        pred_boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes.cls)):
                cls_id = int(boxes.cls[i].item())
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                conf_val = boxes.conf[i].item()
                area = (xyxy[2]-xyxy[0]) * (xyxy[3]-xyxy[1])
                pred_boxes.append({
                    "class": cls_id,
                    "bbox": xyxy,
                    "conf": conf_val,
                    "area": area,
                    "size": classify_size(area),
                })

        # 匹配
        tp_preds, fp_preds, fn_gts = match_predictions(gt_boxes, pred_boxes, iou_thresh)

        # 记录结果
        image_results.append({
            "image": img_path.name,
            "w": img_w, "h": img_h,
            "num_gt": len(gt_boxes),
            "num_pred": len(pred_boxes),
            "num_tp": sum(tp_preds),
            "num_fp": sum(fp_preds),
            "num_fn": sum(fn_gts),
        })

        # 收集 FP/FN 样本
        for pi, is_fp in enumerate(fp_preds):
            if is_fp:
                all_fp_examples.append({
                    "image": str(img_path),
                    "pred_bbox": pred_boxes[pi]["bbox"],
                    "pred_conf": pred_boxes[pi]["conf"],
                    "size": pred_boxes[pi]["size"],
                    "img_w": img_w, "img_h": img_h,
                })
        for gi, is_fn in enumerate(fn_gts):
            if is_fn:
                all_fn_examples.append({
                    "image": str(img_path),
                    "gt_bbox": gt_boxes[gi]["bbox"],
                    "size": gt_boxes[gi]["size"],
                    "img_w": img_w, "img_h": img_h,
                })

        # 按尺寸统计
        for pi, is_tp in enumerate(tp_preds):
            size_stats[pred_boxes[pi]["size"]]["tp"] += int(is_tp)
            size_stats[pred_boxes[pi]["size"]]["fp"] += int(not is_tp)
        for gi, is_fn in enumerate(fn_gts):
            size_stats[gt_boxes[gi]["size"]]["fn"] += int(is_fn)
            size_stats[gt_boxes[gi]["size"]]["total_gt"] += 1
        for gt in gt_boxes:
            size_stats[gt["size"]]["total_gt"] += 1

    # ==== 汇总统计 ====
    total_gt = sum(r["num_gt"] for r in image_results)
    total_pred = sum(r["num_pred"] for r in image_results)
    total_tp = sum(r["num_tp"] for r in image_results)
    total_fp = sum(r["num_fp"] for r in image_results)
    total_fn = sum(r["num_fn"] for r in image_results)

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)

    print(f"\n{'='*60}")
    print(f"错误分析结果 (conf={conf}, iou={iou_thresh})")
    print(f"{'='*60}")
    print(f"  GT 总数: {total_gt}  |  预测总数: {total_pred}")
    print(f"  TP: {total_tp}  |  FP: {total_fp}  |  FN: {total_fn}")
    print(f"  Precision: {precision:.4f}  |  Recall: {recall:.4f}")

    # 按尺寸统计
    print(f"\n  按目标尺寸分析:")
    print(f"  {'尺寸':<10} {'GT数':>6} {'TP':>6} {'FP':>6} {'FN':>6} {'Precision':>10} {'Recall':>10}")
    print(f"  {'─'*60}")
    for size in ["small", "medium", "large"]:
        s = size_stats[size]
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        print(f"  {size:<10} {s['total_gt']:>6} {s['tp']:>6} {s['fp']:>6} {s['fn']:>6} {p:>10.4f} {r:>10.4f}")

    # FP 置信度分布
    fp_confs = [e["pred_conf"] for e in all_fp_examples]
    if fp_confs:
        print(f"\n  FP 置信度: min={min(fp_confs):.3f}, max={max(fp_confs):.3f}, mean={np.mean(fp_confs):.3f}")

    # ==== 可视化 ====
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f"错误分析 — {Path(weights_path).parent.parent.name}", fontsize=14)

    # 1. FP 按置信度分布
    ax = axes[0, 0]
    if fp_confs:
        ax.hist(fp_confs, bins=30, color='coral', edgecolor='white', alpha=0.85)
        ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='conf=0.5')
        ax.set_title(f"FP 置信度分布 (共 {len(fp_confs)} 个)")
        ax.set_xlabel("置信度")
        ax.set_ylabel("数量")
        ax.legend()
    else:
        ax.set_title("FP 置信度分布 (无数据)")

    # 2. 每图 FP 数量分布
    ax = axes[0, 1]
    fp_per_img = [r["num_fp"] for r in image_results]
    ax.hist(fp_per_img, bins=range(0, max(fp_per_img)+2), color='coral', edgecolor='white', alpha=0.85)
    ax.set_title(f"每图 FP 数量分布 (max={max(fp_per_img)})")
    ax.set_xlabel("FP 数量")
    ax.set_ylabel("图片数")

    # 3. 每图 FN 数量分布
    ax = axes[0, 2]
    fn_per_img = [r["num_fn"] for r in image_results]
    ax.hist(fn_per_img, bins=range(0, max(fn_per_img)+2), color='steelblue', edgecolor='white', alpha=0.85)
    ax.set_title(f"每图 FN 数量分布 (max={max(fn_per_img)})")
    ax.set_xlabel("FN 数量")
    ax.set_ylabel("图片数")

    # 4. 按目标尺寸的 Precision/Recall
    ax = axes[1, 0]
    sizes = ["small", "medium", "large"]
    x = np.arange(len(sizes))
    width = 0.35
    precisions = []
    recalls = []
    for size in sizes:
        s = size_stats[size]
        precisions.append(s["tp"] / max(s["tp"] + s["fp"], 1))
        recalls.append(s["tp"] / max(s["tp"] + s["fn"], 1))
    bars1 = ax.bar(x - width/2, precisions, width, label='Precision', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width/2, recalls, width, label='Recall', color='darkorange', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(sizes)
    ax.set_ylim(0, 1.05)
    ax.set_title("按目标尺寸的 Precision & Recall")
    ax.set_ylabel("值")
    ax.legend()
    for bar, val in zip(bars1, precisions):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{val:.2f}', ha='center', fontsize=9)
    for bar, val in zip(bars2, recalls):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{val:.2f}', ha='center', fontsize=9)

    # 5. 预测数 vs GT 数散点图
    ax = axes[1, 1]
    gt_nums = [r["num_gt"] for r in image_results]
    pred_nums = [r["num_pred"] for r in image_results]
    ax.scatter(gt_nums, pred_nums, alpha=0.4, s=10, c='steelblue')
    max_val = max(max(gt_nums), max(pred_nums)) + 1
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='理想 (pred=gt)')
    ax.set_xlabel("GT 目标数")
    ax.set_ylabel("预测目标数")
    ax.set_title("预测数 vs 真实数")
    ax.legend()

    # 6. 汇总饼图
    ax = axes[1, 2]
    labels = ['TP', 'FP', 'FN']
    sizes_pie = [total_tp, total_fp, total_fn]
    colors = ['limegreen', 'coral', 'steelblue']
    ax.pie(sizes_pie, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.set_title(f"检测结果分布 (总预测:{total_pred})")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = os.path.join(output_dir, "error_analysis.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  图表已保存: {save_path}")

    # ==== 可视化最差的 N 张图 ====
    visualize_worst_cases(image_results, test_img_dir, output_dir, top_n=16)

    # ==== 保存详细数据 ====
    report = {
        "model": weights_path,
        "conf_threshold": conf,
        "iou_threshold": iou_thresh,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "precision": precision,
        "recall": recall,
        "size_stats": dict(size_stats),
        "num_fp_examples": len(all_fp_examples),
        "num_fn_examples": len(all_fn_examples),
    }
    report_path = os.path.join(output_dir, "error_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  报告已保存: {report_path}")
    return report


def visualize_worst_cases(image_results, test_img_dir, output_dir, top_n=16):
    """可视化 FP/FN 最多的图片，每行4张，最多4行"""
    # 按 FP+FN 数量排序
    sorted_results = sorted(image_results, key=lambda r: r["num_fp"] + r["num_fn"], reverse=True)
    worst = sorted_results[:top_n]

    if len(worst) == 0:
        return

    cols = min(4, len(worst))
    rows = (len(worst) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    fig.suptitle("错误最多的图片 (数字=FP/FN)", fontsize=14)

    for idx, r in enumerate(worst):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]

        img_path = test_img_dir / r["image"]
        img = cv2.imread(str(img_path))
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
        ax.set_title(f"GT:{r['num_gt']} | FP:{r['num_fp']} | FN:{r['num_fn']}\n{r['image'][:30]}", fontsize=9)
        ax.axis('off')

    # 隐藏多余的子图
    for idx in range(len(worst), rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = os.path.join(output_dir, "worst_cases.png")
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  最差样例已保存: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 错误分析")
    parser.add_argument("--weights", type=str, required=True,
                        help="训练好的模型权重路径, 例如 runs/experiments/A1_baseline_noaug/weights/best.pt")
    parser.add_argument("--data", type=str, default="data.yaml",
                        help="数据集配置 yaml")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="置信度阈值 (默认 0.25)")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU 匹配阈值 (默认 0.5)")
    parser.add_argument("--output", type=str, default="error_analysis_output",
                        help="输出目录")
    args = parser.parse_args()

    from multiprocessing import freeze_support
    freeze_support()
    run_error_analysis(
        weights_path=args.weights,
        data_yaml=args.data,
        conf=args.conf,
        iou_thresh=args.iou,
        output_dir=args.output,
    )
