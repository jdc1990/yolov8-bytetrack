"""
可视化工具：绘制检测框、跟踪轨迹、标签等。
"""
import random
from typing import List, Optional

import cv2
import numpy as np


# COCO 80类颜色映射（随机生成固定seed的颜色）
random.seed(42)
_COCO_COLORS = [
    (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
    for _ in range(80)
]
random.seed()


def get_color(class_id: int) -> tuple:
    """根据类别ID获取固定颜色，同一类别颜色一致。"""
    return _COCO_COLORS[class_id % 80]


def draw_box(
    image: np.ndarray,
    box: List[float],
    label: str = "",
    color: tuple = (0, 255, 0),
    thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """
    在图像上绘制一个边界框和标签。

    Args:
        image: 输入图像（BGR格式）
        box: 边界框 [x1, y1, x2, y2]
        label: 标签文字
        color: BGR颜色
        thickness: 线宽
        font_scale: 字体缩放

    Returns:
        绘制后的图像
    """
    x1, y1, x2, y2 = map(int, box)
    x1, x2 = max(0, x1), min(image.shape[1], x2)
    y1, y2 = max(0, y1), min(image.shape[0], y2)

    # 绘制矩形框
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    # 绘制标签背景
    if label:
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        cv2.rectangle(
            image,
            (x1, y1 - label_h - baseline - 4),
            (x1 + label_w, y1),
            color,
            -1,  # 填充
        )
        # 绘制标签文字
        cv2.putText(
            image,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
        )

    return image


def draw_tracks(
    image: np.ndarray,
    tracks: List[dict],
    show_labels: bool = True,
    show_conf: bool = True,
    show_id: bool = True,
    line_thickness: int = 2,
    font_scale: float = 0.5,
    class_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    在图像上绘制跟踪结果。

    Args:
        image: 输入图像（BGR格式）
        tracks: 跟踪结果列表，每个元素为 dict：
            {
                'track_id': int,
                'bbox': [x1, y1, x2, y2],
                'score': float,
                'class_id': int,
            }
        show_labels: 是否显示类别标签
        show_conf: 是否显示置信度
        show_id: 是否显示跟踪ID
        line_thickness: 线宽
        font_scale: 字体缩放
        class_names: 类别名称列表

    Returns:
        绘制后的图像
    """
    img = image.copy()

    for track in tracks:
        bbox = track["bbox"]
        track_id = track["track_id"]
        score = track["score"]
        cls_id = track.get("class_id", 0)

        color = get_color(cls_id)

        # 构建标签
        label_parts = []
        if show_id:
            label_parts.append(f"ID:{track_id}")
        if show_labels and class_names:
            label_parts.append(class_names[cls_id])
        if show_conf:
            label_parts.append(f"{score:.2f}")

        label = " ".join(label_parts) if label_parts else ""

        draw_box(img, bbox, label, color, line_thickness, font_scale)

    return img


def draw_detections(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    show_labels: bool = True,
    show_conf: bool = True,
    line_thickness: int = 2,
    font_scale: float = 0.5,
    class_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    在图像上绘制检测结果（不包含跟踪ID）。

    Args:
        image: 输入图像
        boxes: 检测框 (N, 4) [x1, y1, x2, y2]
        scores: 置信度 (N,)
        classes: 类别ID (N,)
        其他参数同上

    Returns:
        绘制后的图像
    """
    img = image.copy()

    for box, score, cls_id in zip(boxes, scores, classes):
        color = get_color(int(cls_id))
        label_parts = []
        if show_labels and class_names:
            label_parts.append(class_names[int(cls_id)])
        if show_conf:
            label_parts.append(f"{score:.2f}")
        label = " ".join(label_parts)

        draw_box(img, box.tolist(), label, color, line_thickness, font_scale)

    return img


def create_grid_visualization(
    frames: List[np.ndarray],
    labels: Optional[List[str]] = None,
    grid_size: Optional[tuple] = None,
) -> np.ndarray:
    """
    将多帧图像拼接成网格，便于对比展示。

    Args:
        frames: 图像列表
        labels: 每个图像的标签列表
        grid_size: 网格尺寸 (rows, cols)，自动计算则传入None

    Returns:
        拼接后的网格图像
    """
    if not frames:
        raise ValueError("frames 不能为空")

    n = len(frames)
    if labels and len(labels) != n:
        raise ValueError("labels 数量必须与 frames 一致")

    # 自动计算网格尺寸
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
    else:
        rows, cols = grid_size

    # 确保网格够大
    if rows * cols < n:
        rows = int(np.ceil(n / cols))

    # 统一图像尺寸
    h, w = frames[0].shape[:2]
    resized = []
    for frame in frames:
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        resized.append(frame)

    # 拼接
    row_imgs = []
    for i in range(rows):
        row = resized[i * cols : (i + 1) * cols]
        while len(row) < cols:
            # 用黑边填充
            row.append(np.zeros_like(resized[0]))
        row_imgs.append(np.hstack(row))

    grid = np.vstack(row_imgs)

    # 添加标签
    if labels:
        for i, label in enumerate(labels):
            r, c = i // cols, i % cols
            x, y = c * w + 5, r * h + 20
            cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return grid
