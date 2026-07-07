"""
训练实验脚本 — 多配置对比训练
================================
对比维度:
  1. 增强策略: 无增强 vs 基础增强 vs Mosaic+MixUp
  2. 模型规模: nano

产出: runs/experiments/ 下每组实验独立目录 + 结果汇总表

用法:
  python train_experiments.py
  # 或在命令行指定单组实验:
  python train_experiments.py --group augment   # 只跑增强对比
  python train_experiments.py --group model     # 只跑模型对比

注意: RTX 3050 Laptop (4GB) 显存有限, batch=8, workers=0
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

# Windows 多进程保护 — 必须放在 import torch/ultralytics 之前
if __name__ != "__main__":
    # 子进程不需要执行训练代码
    pass


def get_default_configs():
    """返回所有实验配置"""
    base_config = {
        "data": "data.yaml",
        "epochs": 100,
        "imgsz": 640,
        "batch": 8,            # 4GB 显存推荐
        "workers": 0,          # Windows spawn 兼容
        "device": 0,
        "patience": 20,        # 早停
        "save": True,
        "save_period": 10,
        "exist_ok": True,
    }

    experiments = []

    # ====== 实验组 A: 增强策略对比 ======
    # A1: 无增强 baseline
    exp_a1 = base_config.copy()
    exp_a1.update({
        "name": "A1_baseline_noaug",
        "model": "yolo26n.pt",
        "augment": False,     # 关闭所有增强
        "mosaic": 0.0,
        "mixup": 0.0,
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
        "flipud": 0.0, "fliplr": 0.0,
        "scale": 0.0, "translate": 0.0,
    })
    experiments.append(exp_a1)

    # A2: 基础增强 (翻转 + HSV)
    exp_a2 = base_config.copy()
    exp_a2.update({
        "name": "A2_basic_aug",
        "model": "yolo26n.pt",
        "augment": True,
        "mosaic": 0.0,        # 不开 Mosaic
        "mixup": 0.0,
        "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
        "flipud": 0.0, "fliplr": 0.5,
        "scale": 0.5, "translate": 0.1,
    })
    experiments.append(exp_a2)

    # A3: Mosaic + MixUp 增强 (YOLO 默认)
    exp_a3 = base_config.copy()
    exp_a3.update({
        "name": "A3_mosaic_mixup",
        "model": "yolo26n.pt",
        "augment": True,
        "mosaic": 1.0,
        "mixup": 0.1,
        "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
        "flipud": 0.0, "fliplr": 0.5,
        "scale": 0.5, "translate": 0.1,
    })
    experiments.append(exp_a3)

    # ====== 实验组 B: 不同输入分辨率 ======
    # B1: 640 (baseline)
    exp_b1 = base_config.copy()
    exp_b1.update({
        "name": "B1_imgsz640",
        "model": "yolo26n.pt",
        "imgsz": 640,
    })
    experiments.append(exp_b1)

    # B2: 416 (更快)
    exp_b2 = base_config.copy()
    exp_b2.update({
        "name": "B2_imgsz416",
        "model": "yolo26n.pt",
        "imgsz": 416,
        "batch": 12,           # 较小尺寸可以增大 batch
    })
    experiments.append(exp_b2)

    return experiments


def run_experiment(config, project_dir=None):
    """执行单组训练实验"""
    from ultralytics import YOLO

    if project_dir is None:
        project_dir = str(Path.cwd() / "runs" / "experiments")

    exp_name = config.pop("name")
    model_path = config.pop("model")

    print(f"\n{'='*60}")
    print(f"▶ 开始实验: {exp_name}")
    print(f"  模型: {model_path}")
    print(f"  配置: {json.dumps(config, indent=2, ensure_ascii=False)}")
    print(f"{'='*60}")

    model = YOLO(model_path)
    results = model.train(
        project=project_dir,
        name=exp_name,
        **config
    )

    # 收集关键指标
    metrics = {
        "experiment": exp_name,
        "model": model_path,
        "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
        "mAP50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
        "precision": float(results.results_dict.get("metrics/precision(B)", 0)),
        "recall": float(results.results_dict.get("metrics/recall(B)", 0)),
    }

    return metrics


def run_all_experiments(experiments, project_dir=None):
    """顺序执行所有实验，汇总结果"""
    if project_dir is None:
        project_dir = str(Path.cwd() / "runs" / "experiments")
    all_metrics = []

    for i, exp in enumerate(experiments, 1):
        print(f"\n{'#'*60}")
        print(f"# 实验进度: {i}/{len(experiments)}")
        print(f"{'#'*60}")
        try:
            metrics = run_experiment(exp.copy(), project_dir)
            all_metrics.append(metrics)
        except Exception as e:
            print(f"  ✗ 实验失败: {e}")
            all_metrics.append({
                "experiment": exp.get("name", "unknown"),
                "model": exp.get("model", "?"),
                "mAP50": "FAILED",
                "mAP50_95": "FAILED",
                "error": str(e),
            })

    # 保存结果汇总
    summary_path = Path(project_dir) / "experiments_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    # 打印汇总表
    print(f"\n{'='*70}")
    print(f"实验结果汇总")
    print(f"{'='*70}")
    print(f"{'实验名称':<25} {'模型':<12} {'mAP@50':>8} {'mAP@50:95':>10} {'Precision':>10} {'Recall':>8}")
    print(f"{'─'*70}")
    for m in all_metrics:
        exp = m.get("experiment", "?")[:24]
        mdl = m.get("model", "?")[:11]
        if m.get("mAP50") == "FAILED":
            print(f"{exp:<25} {mdl:<12} {'FAILED':>8}")
        else:
            print(f"{exp:<25} {mdl:<12} {m['mAP50']:>8.4f} {m['mAP50_95']:>10.4f} {m['precision']:>10.4f} {m['recall']:>8.4f}")
    print(f"{'─'*70}")
    print(f"详细结果: {summary_path.resolve()}")
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="YOLO 训练对比实验")
    parser.add_argument("--group", type=str, default="all",
                        choices=["all", "augment", "model", "resolution"],
                        help="运行哪组实验")
    parser.add_argument("--project", type=str, default=None,
                        help="实验输出目录 (默认 runs/experiments)")
    args = parser.parse_args()

    all_exps = get_default_configs()

    # 按组筛选
    group_map = {
        "augment":    ["A1", "A2", "A3"],
        "resolution": ["B1", "B2"],
        "model":      [],   # 只有一个模型文件，暂无对比
    }

    if args.group != "all":
        prefixes = group_map.get(args.group, [])
        exps = [e for e in all_exps if any(e["name"].startswith(p) for p in prefixes)]
        if not exps:
            print(f"实验组 '{args.group}' 无匹配实验")
            return
    else:
        exps = all_exps

    print(f"共 {len(exps)} 组实验待执行")
    for e in exps:
        print(f"  - {e['name']}: model={e.get('model','?')}, epochs={e.get('epochs','?')}")
    print()

    run_all_experiments(exps, args.project)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
