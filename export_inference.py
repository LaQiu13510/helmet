"""
模型导出 + 推理速度对比 + 单图/视频推理
============================================
功能:
  1. 导出 ONNX / OpenVINO / TensorRT
  2. 对比 PyTorch vs ONNX 推理速度
  3. 对单张图片/视频做推理并保存结果

用法:
  # 导出 + 速度对比
  python export_inference.py --weights runs/experiments/A1_baseline_noaug/weights/best.pt --export onnx

  # 推理单张图片
  python export_inference.py --weights best.pt --image test.jpg

  # 推理视频
  python export_inference.py --weights best.pt --video input.mp4 --output output.mp4

注意: TensorRT 需要 NVIDIA GPU + tensorrt 包, 若无则跳过
"""

import os
import sys
import time
import argparse
from pathlib import Path

import cv2
import numpy as np


def export_model(weights_path, formats=("onnx",)):
    """
    导出模型到指定格式
    formats: "onnx", "openvino", "engine" (TensorRT), "tflite"
    """
    from ultralytics import YOLO

    model = YOLO(weights_path)
    results = {}
    for fmt in formats:
        try:
            print(f"导出 {fmt} ...")
            exported_path = model.export(format=fmt, half=True, simplify=True)
            results[fmt] = str(exported_path)
            print(f"  ✓ {fmt}: {exported_path}")
        except Exception as e:
            print(f"  ✗ {fmt}: {e}")
            results[fmt] = None
    return results


def benchmark_speed(weights_path, iterations=100, imgsz=640):
    """
    对比 PyTorch 与 ONNX 推理速度
    返回: {pytorch_fps, onnx_fps, ...}
    """
    from ultralytics import YOLO
    import onnxruntime as ort

    results = {}

    # ---- PyTorch ----
    print(f"\nPyTorch 速度测试 ({iterations} 次推理)...")
    model = YOLO(weights_path)
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # 预热
    for _ in range(10):
        _ = model(dummy, verbose=False)

    torch_times = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = model(dummy, verbose=False)
        torch_times.append(time.perf_counter() - t0)

    torch_avg = np.mean(torch_times) * 1000  # ms
    torch_fps = 1000 / torch_avg
    results["pytorch_ms"] = round(torch_avg, 2)
    results["pytorch_fps"] = round(torch_fps, 1)

    # ---- ONNX ----
    onnx_path = weights_path.replace(".pt", ".onnx")
    if os.path.exists(onnx_path):
        print(f"ONNX 速度测试 ({iterations} 次推理)...")
        session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])

        # YOLO ONNX 需要预处理
        input_name = session.get_inputs()[0].name
        img = cv2.resize(dummy, (imgsz, imgsz))
        img = img.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0

        # 预热
        for _ in range(10):
            _ = session.run(None, {input_name: img})

        onnx_times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = session.run(None, {input_name: img})
            onnx_times.append(time.perf_counter() - t0)

        onnx_avg = np.mean(onnx_times) * 1000  # ms
        onnx_fps = 1000 / onnx_avg
        results["onnx_ms"] = round(onnx_avg, 2)
        results["onnx_fps"] = round(onnx_fps, 1)
    else:
        print("  跳过 ONNX 测试 (文件不存在, 请先 --export onnx)")
        results["onnx_ms"] = None
        results["onnx_fps"] = None

    # ---- 打印对比 ----
    print(f"\n{'='*50}")
    print(f"推理速度对比 (imgsz={imgsz}, iter={iterations})")
    print(f"{'='*50}")
    print(f"  PyTorch:  {torch_avg:.2f} ms  |  {torch_fps:.1f} FPS")
    if results["onnx_fps"] is not None:
        print(f"  ONNX:     {onnx_avg:.2f} ms  |  {onnx_fps:.1f} FPS")
        speedup = onnx_fps / torch_fps
        print(f"  加速比:   {speedup:.2f}x")
    print(f"{'='*50}")
    return results


def infer_image(weights_path, image_path, output_path=None, conf=0.25):
    """单张图片推理并保存结果"""
    from ultralytics import YOLO

    model = YOLO(weights_path)
    results = model(image_path, conf=conf)

    if len(results) > 0:
        annotated = results[0].plot()

        if output_path is None:
            output_path = f"inference_{Path(image_path).stem}.jpg"

        cv2.imwrite(output_path, annotated)
        print(f"结果已保存: {output_path}")

        # 打印检测结果
        if results[0].boxes is not None:
            boxes = results[0].boxes
            print(f"检测到 {len(boxes.cls)} 个目标:")
            for i in range(len(boxes.cls)):
                cls_id = int(boxes.cls[i].item())
                conf_val = boxes.conf[i].item()
                xyxy = boxes.xyxy[i].cpu().numpy()
                print(f"  [{i+1}] 类别={cls_id}, 置信度={conf_val:.3f}, "
                      f"位置=({xyxy[0]:.0f},{xyxy[1]:.0f},{xyxy[2]:.0f},{xyxy[3]:.0f})")
    return results


def infer_video(weights_path, video_path, output_path, conf=0.25, show_fps=True):
    """视频推理并保存"""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    model = YOLO(weights_path)
    print(f"视频推理: {video_path}")
    print(f"  分辨率: {width}x{height}  |  帧率: {fps_in:.1f}  |  总帧数: {total_frames}")

    frame_idx = 0
    t0_total = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model(frame, conf=conf, verbose=False)
        annotated = results[0].plot() if len(results) > 0 else frame

        if show_fps:
            elapsed = time.perf_counter() - t0_total
            current_fps = frame_idx / elapsed if elapsed > 0 else 0
            cv2.putText(annotated, f"FPS: {current_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        out.write(annotated)

        if frame_idx % 100 == 0:
            pct = 100 * frame_idx / total_frames
            print(f"  进度: {frame_idx}/{total_frames} ({pct:.1f}%)")

    cap.release()
    out.release()
    total_time = time.perf_counter() - t0_total
    print(f"完成! 平均 FPS: {frame_idx/total_time:.1f}, 输出: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="YOLO 导出与推理")
    parser.add_argument("--weights", type=str, required=True,
                        help="模型权重路径 (.pt)")
    parser.add_argument("--export", type=str, nargs="+", default=[],
                        choices=["onnx", "openvino", "engine", "tflite"],
                        help="导出格式, 例如: --export onnx")
    parser.add_argument("--benchmark", action="store_true",
                        help="运行速度对比测试")
    parser.add_argument("--image", type=str, default=None,
                        help="推理单张图片")
    parser.add_argument("--video", type=str, default=None,
                        help="推理视频")
    parser.add_argument("--output", type=str, default=None,
                        help="推理输出路径")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="置信度阈值")
    parser.add_argument("--show", action="store_true",
                        help="显示推理结果窗口")
    args = parser.parse_args()

    # 1. 导出
    if args.export:
        export_model(args.weights, args.export)

    # 2. 速度对比
    if args.benchmark:
        benchmark_speed(args.weights)

    # 3. 图片推理
    if args.image:
        out_path = args.output or f"inference_{Path(args.image).stem}.jpg"
        infer_image(args.weights, args.image, out_path, args.conf)

    # 4. 视频推理
    if args.video:
        out_path = args.output or f"inference_{Path(args.video).stem}_result.mp4"
        infer_video(args.weights, args.video, out_path, args.conf, show_fps=True)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
