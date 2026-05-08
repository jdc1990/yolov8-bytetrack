"""
边界框（Bounding Box）工具函数。
提供格式转换、面积计算、裁剪等辅助功能。
"""
import numpy as np


def xyxy2xywh(boxes: np.ndarray) -> np.ndarray:
    """
    将边界框从 [x1, y1, x2, y2] 格式转换为 [x, y, w, h] 格式。

    Args:
        boxes: 边界框数组，shape=(N, 4)，格式 [x1, y1, x2, y2]

    Returns:
        格式 [x, y, w, h] 的边界框，shape=(N, 4)
            x, y: 框左上角坐标
            w, h: 框的宽和高

    Example:
        >>> xyxy2xywh(np.array([[10, 20, 50, 60]]))
        array([[10., 20., 40., 40.]])
    """
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    w = x2 - x1
    h = y2 - y1
    return np.stack([x1, y1, w, h], axis=1)


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    """
    将边界框从 [x, y, w, h] 格式转换为 [x1, y1, x2, y2] 格式。

    Args:
        boxes: 边界框数组，shape=(N, 4)，格式 [x, y, w, h]

    Returns:
        格式 [x1, y1, x2, y2] 的边界框，shape=(N, 4)

    Example:
        >>> xywh2xyxy(np.array([[10, 20, 40, 40]]))
        array([[10., 20., 50., 60.]])
    """
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return np.stack([x1, y1, x2, y2], axis=1)


def box_area(boxes: np.ndarray) -> np.ndarray:
    """
    计算边界框面积。

    Args:
        boxes: 边界框数组，shape=(N, 4)，格式 [x1, y1, x2, y2]

    Returns:
        面积数组，shape=(N,)

    Example:
        >>> box_area(np.array([[0, 0, 10, 10]]))
        array([100.])
    """
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return (x2 - x1) * (y2 - y1)


def clip_boxes(
    boxes: np.ndarray,
    image_shape: tuple,
) -> np.ndarray:
    """
    将边界框裁剪到图像边界内，防止越界。

    Args:
        boxes: 边界框数组，shape=(N, 4)，格式 [x1, y1, x2, y2]
        image_shape: 图像尺寸 (height, width)

    Returns:
        裁剪后的边界框数组

    Example:
        >>> boxes = np.array([[-5, -5, 50, 50]])
        >>> clip_boxes(boxes, (30, 40))
        array([[0., 0., 40., 30.]])
    """
    h, w = image_shape[:2]
    boxes = boxes.copy()
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)  # x坐标
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)  # y坐标
    return boxes


def scale_boxes(
    boxes: np.ndarray,
    original_shape: tuple,
    target_shape: tuple,
) -> np.ndarray:
    """
    将边界框从原图尺寸映射到目标尺寸（用于处理图像resize）。

    Args:
        boxes: 边界框数组，shape=(N, 4)，格式 [x1, y1, x2, y2]
        original_shape: 原图尺寸 (height, width)
        target_shape: 目标尺寸 (height, width)

    Returns:
        缩放后的边界框数组

    Example:
        >>> boxes = np.array([[0, 0, 640, 640]])
        >>> scale_boxes(boxes, (1080, 1920), (640, 640))
        array([[0., 0., 640., 640.]])
    """
    orig_h, orig_w = original_shape[:2]
    target_h, target_w = target_shape[:2]

    scale_x = target_w / orig_w
    scale_y = target_h / orig_h

    boxes = boxes.copy()
    boxes[:, [0, 2]] *= scale_x  # x坐标缩放
    boxes[:, [1, 3]] *= scale_y  # y坐标缩放
    return boxes


def filter_small_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    min_area: float = 10.0,
) -> tuple:
    """
    过滤掉面积过小的边界框。

    Args:
        boxes: 边界框数组 (N, 4)
        scores: 置信度数组 (N,)
        min_area: 最小面积阈值

    Returns:
        (filtered_boxes, filtered_scores): 过滤后的框和置信度
    """
    areas = box_area(boxes)
    mask = areas >= min_area
    return boxes[mask], scores[mask]


if __name__ == "__main__":
    # 测试 xyxy <-> xywh 转换
    box_xyxy = np.array([[10, 20, 50, 60]], dtype=np.float32)
    box_xywh = xyxy2xywh(box_xyxy)
    assert np.allclose(xywh2xyxy(box_xywh), box_xyxy), "格式转换应可逆"

    # 测试面积计算
    assert np.isclose(box_area(box_xyxy)[0], 40 * 40)

    # 测试裁剪
    clipped = clip_boxes(np.array([[-5, -5, 50, 50]]), (30, 40))
    assert clipped[0, 0] == 0 and clipped[0, 2] == 40
    assert clipped[0, 1] == 0 and clipped[0, 3] == 30

    print("✅ 所有 box_tools 单元测试通过！")
