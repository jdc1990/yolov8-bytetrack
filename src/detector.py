"""
YOLOv8 目标检测器封装。
提供统一的检测接口，返回格式化的检测结果。
"""
import os
import time
from typing import Tuple, List, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from utils.nms import nms


class YOLODetector:
    """
    YOLOv8 检测器封装类。

    支持：
    - PyTorch 模型（.pt）
    - ONNX 模型（.onnx）
    - Mac M系列GPU（MPS）加速

    Attributes:
        model: YOLO 模型实例
        conf_threshold: 置信度阈值
        iou_threshold: NMS IoU 阈值
        device: 推理设备
    """

    def __init__(
        self,
        weights: str = "weights/yolov8n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "mps",
        imgsz: int = 640,
    ):
        """
        初始化检测器。

        Args:
            weights: 模型权重路径
            conf_threshold: 置信度阈值，低于此值的检测框会被过滤
            iou_threshold: NMS IoU 阈值，用于去除重叠框
            device: 推理设备，"mps"/"cuda"/"cpu"
            imgsz: 输入图像尺寸
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

        # 处理设备：Mac M4 用 "mps"，否则自动选择
        if device == "mps" and not torch.backends.mps.is_available():
            print("⚠️ MPS 不可用，回退到 CPU")
            self.device = "cpu"
        else:
            self.device = device

        # 加载模型
        if not os.path.exists(weights):
            raise FileNotFoundError(f"权重文件不存在: {weights}，请运行 python scripts/download_weights.py")
        self.model = YOLO(weights)
        self.model.to(self.device)

        # 预热模型（首次推理较慢）
        self._warmup()

    def _warmup(self):
        """预热模型，跳过冷启动开销。"""
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(3):
            self._detect_frame(dummy)

    def _detect_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对单帧进行检测（内部方法）。

        Args:
            frame: BGR格式图像，shape=(H, W, 3)

        Returns:
            boxes: 检测框，shape=(N, 4)，格式 [x1, y1, x2, y2]
            scores: 置信度，shape=(N,)
            classes: 类别ID，shape=(N,)
        """
        results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)[0]

        boxes = results.boxes.xyxy.cpu().numpy()       # [x1, y1, x2, y2]
        scores = results.boxes.conf.cpu().numpy()       # 置信度
        classes = results.boxes.cls.cpu().numpy().astype(int)  # 类别ID

        return boxes, scores, classes

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对单帧进行检测，对外接口。

        Args:
            frame: BGR格式图像

        Returns:
            boxes: 检测框 [x1, y1, x2, y2]，shape=(N, 4)
            scores: 置信度，shape=(N,)
            classes: 类别ID，shape=(N,)
        """
        boxes, scores, classes = self._detect_frame(frame)

        # 过滤低置信度（双重保险，model内部也会过滤）
        mask = scores >= self.conf_threshold
        return boxes[mask], scores[mask], classes[mask]

    def detect_batch(self, frames: List[np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        批量检测。

        Args:
            frames: BGR图像列表

        Returns:
            检测结果列表，每个元素为 (boxes, scores, classes)
        """
        results = self.model(frames, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)

        outputs = []
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            mask = scores >= self.conf_threshold
            outputs.append((boxes[mask], scores[mask], classes[mask]))

        return outputs

    def get_class_names(self) -> List[str]:
        """获取COCO数据集80类的名称列表。"""
        return self.model.names

    def get_fps(self, frame: np.ndarray, warmup: int = 10) -> float:
        """
        测试推理帧率。

        Args:
            frame: 测试用图像
            warmup: 预热次数

        Returns:
            FPS（每秒帧数）
        """
        for _ in range(warmup):
            self._detect_frame(frame)

        start = time.time()
        for _ in range(50):
            self._detect_frame(frame)
        elapsed = time.time() - start

        return 50 / elapsed
