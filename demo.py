"""
安全帽检测 Web Demo (Gradio)
===============================
功能:
  - 上传图片/视频 → 实时检测 → 下载结果
  - 可调置信度阈值

用法:
  python demo.py --weights runs/experiments/A3_mosaic_mixup_cont/weights/best.pt

访问: 浏览器打开 http://127.0.0.1:7860
加 --share 生成公网链接
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def create_demo(weights_path, server_name="127.0.0.1", server_port=7860, share=False):
    import gradio as gr
    from ultralytics import YOLO

    print(f"加载模型: {weights_path}")
    model = YOLO(weights_path)

    def detect_image(image, conf_threshold):
        """图片检测"""
        if image is None:
            return None, "请上传一张图片"

        results = model(image, conf=conf_threshold, verbose=False)

        if len(results) > 0 and results[0].boxes is not None:
            num_det = len(results[0].boxes.cls)
            annotated = results[0].plot()

            # 生成检测报告
            info_lines = [f"检测到 {num_det} 个目标\n"]
            for i, (cls_id, conf, xyxy) in enumerate(zip(
                results[0].boxes.cls.cpu().numpy(),
                results[0].boxes.conf.cpu().numpy(),
                results[0].boxes.xyxy.cpu().numpy()
            ), 1):
                info_lines.append(
                    f"[{i}] 置信度={conf:.2%}  位置=({xyxy[0]:.0f},{xyxy[1]:.0f},{xyxy[2]:.0f},{xyxy[3]:.0f})"
                )
            info_text = "\n".join(info_lines)
        else:
            annotated = image
            info_text = "未检测到目标"

        return annotated, info_text

    def detect_video(video_path, conf_threshold):
        """视频检测，返回处理后视频路径"""
        if video_path is None:
            return None, "请上传一个视频"

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "无法打开视频"

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25  # 兜底默认帧率
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 限制最多处理30秒视频，避免内存溢出
        max_frames = min(total_frames, int(fps * 30))
        fps_out = fps

        output_path = "demo_video_output.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps_out, (width, height))

        import time
        frame_idx = 0
        start_time = time.time()
        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            results = model(frame, conf=conf_threshold, verbose=False)
            annotated = results[0].plot() if len(results) > 0 else frame

            # 添加帧计数器
            cv2.putText(annotated, f"Frame: {frame_idx}/{max_frames}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            out.write(annotated)

        cap.release()
        out.release()
        elapsed = time.time() - start_time
        duration = frame_idx / fps if fps > 0 else 0
        info = (f"处理完成 | 总帧: {frame_idx} | 视频长度: {duration:.1f}s | "
                f"耗时: {elapsed:.1f}s | 输出: {output_path}")
        return output_path, info

    # ====== 构建 UI ======
    title = """
    <div align="center">
    <h1>🪖 安全帽佩戴检测系统</h1>
    <p>基于 YOLO 的实时目标检测 | Hard Hat Detection</p>
    </div>
    """

    with gr.Blocks(title="安全帽检测 Demo", theme=gr.themes.Soft()) as app:
        gr.HTML(title)

        with gr.Tabs():
            # ---- 图片检测 ----
            with gr.TabItem("📷 图片检测"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(type="numpy", label="上传图片")
                        conf_slider_img = gr.Slider(0.1, 0.9, value=0.25, step=0.05,
                                                     label="置信度阈值")
                        detect_btn = gr.Button("🔍 开始检测", variant="primary")

                    with gr.Column(scale=1):
                        image_output = gr.Image(type="numpy", label="检测结果")
                        text_output = gr.Textbox(label="检测详情", lines=8, max_lines=15)

                detect_btn.click(
                    fn=detect_image,
                    inputs=[image_input, conf_slider_img],
                    outputs=[image_output, text_output],
                )

                gr.Examples(
                    examples=[[str(p), 0.25] for p in sorted(Path("dataset/test/images").glob("*"))[:6]],
                    inputs=[image_input, conf_slider_img],
                    label="示例图片 (来自测试集)",
                )

            # ---- 视频检测 ----
            with gr.TabItem("🎬 视频检测"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="上传视频")
                        conf_slider_vid = gr.Slider(0.1, 0.9, value=0.25, step=0.05,
                                                     label="置信度阈值")
                        detect_vid_btn = gr.Button("🔍 开始检测", variant="primary")

                    with gr.Column(scale=1):
                        video_output = gr.Video(label="检测结果")
                        vid_text_output = gr.Textbox(label="状态", lines=3)

                detect_vid_btn.click(
                    fn=detect_video,
                    inputs=[video_input, conf_slider_vid],
                    outputs=[video_output, vid_text_output],
                )

        gr.Markdown("""
        ---
        ### 说明
        - **模型**: YOLO 目标检测，单类 (`head`) 安全帽检测
        - **置信度阈值**: 越高越严格（检测更少但更准），越低越宽松（检测更多但可能误报）
        - 检测结果可直接右键保存
        """)

    print(f"\n启动 Gradio Demo...")
    print(f"  本地地址: http://{server_name}:{server_port}")
    if share:
        print(f"  公网链接: 会生成临时分享链接")
    print(f"  按 Ctrl+C 停止\n")

    app.launch(server_name=server_name, server_port=server_port, share=share)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="安全帽检测 Web Demo")
    parser.add_argument("--weights", type=str, required=True,
                        help="模型权重路径, 例如 best.pt")
    parser.add_argument("--port", type=int, default=7860,
                        help="服务端口 (默认 7860)")
    parser.add_argument("--share", action="store_true",
                        help="生成 Gradio 公网分享链接")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="绑定地址 (默认 127.0.0.1)")
    args = parser.parse_args()

    from multiprocessing import freeze_support
    freeze_support()
    create_demo(
        weights_path=args.weights,
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
