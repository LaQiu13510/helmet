# 安全帽佩戴检测 (Hard Hat Detection)

基于 YOLO 的实时目标检测系统，用于识别工作场景中工人是否佩戴安全帽。

## 项目概述

- **任务**: 单类目标检测 (head/安全帽)
- **数据集**: [Hard Hat Workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers/dataset/14) (Public Domain)
- **标注数**: 7035 张图片，train/valid/test = 4916/1413/706
- **模型**: YOLO26n (nano, 2.6M params, 6.1 GFLOPs)
- **输入尺寸**: 640×640
- **设备**: NVIDIA GeForce RTX 3050 Laptop GPU (4GB)

## 项目结构

```
├── data.yaml              # 数据集配置
├── dataset/               # 数据集 (需自行下载)
│   ├── train/
│   ├── valid/
│   └── test/
├── eda.py                 # ① 数据集探索性分析
├── train.py               # ② 单次训练（简易）
├── train_experiments.py   # ② 多配置对比实验（推荐）
├── error_analysis.py      # ③ 错误分析与模型诊断
├── export_inference.py    # ④ 模型导出 + 推理速度对比
├── demo.py                # ⑤ Gradio Web 推理 Demo
├── runs/                  # 训练输出（.gitignore）
└── README.md
```

## 环境配置

```bash
# 1. 安装 ultralytics (推荐从源码安装最新版)
git clone https://github.com/ultralytics/ultralytics
cd ultralytics
pip install -e .

# 2. 安装其他依赖
pip install matplotlib opencv-python tqdm pyyaml onnxruntime gradio

# 3. 下载预训练权重 (YOLO26n 或 YOLO11n)
# 放入项目目录
```

## 快速开始

```bash
# Step 1: 数据分析
python eda.py

# Step 2: 训练对比实验
python train_experiments.py --group augment

# Step 3: 错误分析
python error_analysis.py --weights runs/experiments/A3_mosaic_mixup/weights/best.pt

# Step 4: 导出 ONNX + 速度对比
python export_inference.py --weights runs/experiments/A3_mosaic_mixup/weights/best.pt --export onnx --benchmark

# Step 5: 启动 Web Demo
python demo.py --weights runs/experiments/A3_mosaic_mixup/weights/best.pt
# 浏览器打开 http://127.0.0.1:7860
```

## 实验设计

### 增强策略对比（消融实验）

| 实验 | 增强策略 | 目的 |
|------|----------|------|
| A1  | 无增强 | Baseline |
| A2  | HSV + 翻转 + 缩放 | 基础增强 |
| A3  | Mosaic + MixUp | YOLO 标准增强 |

### 输入分辨率对比

| 实验 | 输入尺寸 | Batch | 目的 |
|------|----------|-------|------|
| B1  | 640 | 8 | Baseline |
| B2  | 416 | 12 | 速度优化 |

### 训练参数

- Epochs: 100
- Optimizer: AdamW (auto)
- Early Stopping: patience=20
- 单卡 RTX 3050 Laptop 4GB

## 使用说明

### ① `eda.py` — 数据分析

```bash
python eda.py
# 输出: eda_output/eda_train.png, eda_output/eda_valid.png, eda_output/eda_test.png
```

包含：bbox尺寸分布、宽高比分布、每图目标数、中心点热力图、类别分布

### ② `train_experiments.py` — 训练实验

```bash
python train_experiments.py --group augment    # 只跑增强对比(3组)
python train_experiments.py --group resolution # 只跑分辨率对比(2组)
python train_experiments.py                    # 全部实验
# 输出: runs/experiments/ 下每组独立目录 + experiments_summary.json
```

### ② `train.py` — 简易单次训练

```bash
python train.py
# 输出: runs/detect/train/ (YOLO 默认输出目录)
```

### ③ `error_analysis.py` — 错误分析

```bash
python error_analysis.py --weights runs/experiments/A3_mosaic_mixup/weights/best.pt
python error_analysis.py --weights best.pt --conf 0.25 --iou 0.5
# 输出: error_analysis_output/error_analysis.png + error_report.json
```

包含：FP/FN统计、按目标尺寸分桶mAP、最差预测可视化

### ④ `export_inference.py` — 导出与推理

```bash
# 导出 ONNX
python export_inference.py --weights best.pt --export onnx

# 速度对比 (PyTorch vs ONNX)
python export_inference.py --weights best.pt --benchmark

# 单图推理
python export_inference.py --weights best.pt --image test.jpg

# 视频推理
python export_inference.py --weights best.pt --video input.mp4 --output result.mp4
```

### ⑤ `demo.py` — Web Demo

```bash
python demo.py --weights runs/experiments/A3_mosaic_mixup/weights/best.pt
# http://127.0.0.1:7860
```

## 技术栈

| 类别 | 技术 |
|------|------|
| 模型框架 | Ultralytics YOLO |
| 深度学习 | PyTorch 2.5 + CUDA 12.1 |
| 数据处理 | OpenCV, NumPy |
| 可视化 | Matplotlib, Seaborn |
| 部署 | ONNX Runtime, Gradio |
| 实验管理 | 自建 JSON 汇总 + 目录规范 |

## 数据集来源

[Hard Hat Workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers) — Northeastern University China, License: Public Domain

## License

本项目代码 MIT License。数据集为 Public Domain。
