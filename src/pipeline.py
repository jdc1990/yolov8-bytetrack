"""
检测+跟踪串联主流程。

用法：
    python src/pipeline.py --source 0           # 摄像头
    python src/pipeline.py --source video.mp4   # 视频文件
    python src/pipeline.py --source 0 --config configs/infer.yaml  # 指定配置
    python src/pipeline.py --source video.mp4 --save outputs/result.mp4  # 保存结果
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import yaml
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detector import YOLODetector
from src.tracker import ByteTrackerWrapper
from src.visualization import draw_tracks

# 如果没有安装bytetrack，ByteTrackerWrapper会自动fallback到SimpleByteTrack
# 这里不需要额外处理


def load_config(config_path: str) -> dict:
    """加载YAML配置文件。"""
    if not os.path.exists(config_path):
        print(f"⚠️ 配置文件不存在，使用默认配置: {config_path}")
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8目标检测 + ByteTrack多目标跟踪"
    )
    parser.add_argument(
        "--source", type=str, default="0",
        help="视频源：0=摄像头，路径=视频文件，rtsp=流地址"
    )
    parser.add_argument(
        "--config", type=str, default="configs/infer.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--weights", type=str, default="weights/yolov8n.pt",
        help="模型权重路径"
    )
    parser.add_argument(
        "--save", type=str, default="",
        help="保存路径，如 outputs/result.mp4（为空则不保存）"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="置信度阈值"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45,
        help="NMS IoU阈值"
    )
    parser.add_argument(
        "--device", type=str, default="mps",
        help="推理设备：mps / cpu"
    )
    parser.add_argument(
        "--track-thresh", type=float, default=0.5,
        help="跟踪阈值"
    )
    parser.add_argument(
        "--show", action="store_true", default=True,
        help="实时显示（关闭用 --no-show）"
    )
    parser.add_argument(
        "--no-show", dest="show", action="store_false",
    )
    return parser.parse_args()


def run_pipeline(
    source: str,
    weights: str,
    config_path: str = "configs/infer.yaml",
    save_path: str = "",
    conf: float = 0.25,
    iou_thresh: float = 0.45,
    device: str = "mps",
    track_thresh: float = 0.5,
    show: bool = True,
) -> None:
    """
    检测+跟踪主流程。

    Args:
        source: 视频源（0=摄像头，文件路径，RTSP流）
        weights: YOLO权重文件路径
        config_path: 配置文件路径
        save_path: 保存路径（空则不保存）
        conf: 置信度阈值
        iou_thresh: NMS IoU阈值
        device: 推理设备
        track_thresh: 跟踪阈值
        show: 是否显示窗口
    """
    # 加载配置
    config = load_config(config_path)

    # 合并配置优先级：命令行参数 > 配置文件 > 默认值
    conf_threshold = conf or config.get("detector", {}).get("conf_threshold", 0.25)
    iou_threshold = iou_thresh or config.get("detector", {}).get("iou_threshold", 0.45)
    track_thresh_cfg = track_thresh or config.get("tracker", {}).get("track_thresh", 0.5)
    track_buffer = config.get("tracker", {}).get("track_buffer", 30)
    match_thresh = config.get("tracker", {}).get("match_thresh", 0.8)
    vis_cfg = config.get("visualization", {})

    print("=" * 50)
    print("YOLOv8 + ByteTrack 多目标跟踪系统")
    print("=" * 50)
    print(f"  视频源:     {source}")
    print(f"  权重文件:   {weights}")
    print(f"  设备:       {device}")
    print(f"  置信度阈值: {conf_threshold}")
    print(f"  IoU阈值:    {iou_threshold}")
    print(f"  跟踪阈值:   {track_thresh_cfg}")
    print("=" * 50)

    # 初始化检测器
    print("🔧 初始化检测器...")
    detector = YOLODetector(
        weights=weights,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        device=device,
    )
    print("✅ 检测器就绪")

    # 初始化跟踪器
    print("🔧 初始化跟踪器...")
    tracker = ByteTrackerWrapper(
        track_thresh=track_thresh_cfg,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
    )
    print("✅ 跟踪器就绪")

    # 打开视频源
    if source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"❌ 无法打开视频源: {source}")
        return

    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"📹 视频信息: {width}×{height} @ {fps:.0f}fps")

    # 初始化视频写入器
    writer = None
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        print(f"💾 正在保存结果: {save_path}")

    # FPS计算
    fps_text = 0.0
    frame_count = 0
    start_time = time.time()

    print("🚀 开始推理，按 Q 退出...")
    print("-" * 50)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 检测
        boxes, scores, classes = detector.detect(frame)

        # 跟踪
        tracks = tracker.update(boxes, scores, classes)

        # 可视化
        frame_vis = draw_tracks(
            frame.copy(),
            tracks,
            show_labels=vis_cfg.get("show_labels", True),
            show_conf=vis_cfg.get("show_conf", True),
            line_thickness=vis_cfg.get("line_thickness", 2),
        )

        # 显示FPS
        frame_count += 1
        if frame_count % 10 == 0:
            elapsed = time.time() - start_time
            fps_text = frame_count / elapsed

        cv2.putText(
            frame_vis,
            f"FPS: {fps_text:.1f}  Tracks: {len(tracks)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        # 写入视频
        if writer:
            writer.write(frame_vis)

        # 显示
        if show:
            cv2.imshow("YOLOv8 + ByteTrack", frame_vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # Q 或 ESC
                break

    # 清理
    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    print()
    print("=" * 50)
    print(f"✅ 推理完成！共处理 {frame_count} 帧")
    print(f"   平均 FPS: {fps_text:.1f}")
    if save_path:
        print(f"   结果已保存: {save_path}")
    print("=" * 50)


if __name__ == "__main__":
    args = parse_args()

    run_pipeline(
        source=args.source,
        weights=args.weights,
        config_path=args.config,
        save_path=args.save,
        conf=args.conf,
        iou_thresh=args.iou,
        device=args.device,
        track_thresh=args.track_thresh,
        show=args.show,
    )
