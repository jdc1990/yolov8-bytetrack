"""
IoU（Intersection over Union）手写实现。

IoU = 两框交集面积 / 两框并集面积
是目标检测中衡量两个边界框重叠程度的核心指标。

面试常考点：能手写 IoU 计算。
"""
import numpy as np


def iou(box1: np.ndarray, box2: np.ndarray, eps: float = 1e-6) -> float:
    """
    计算两个边界框之间的IoU。

    IoU公式：
        IoU = Area(intersection) / Area(union)
             = Area(intersection) / (Area(box1) + Area(box2) - Area(intersection))

    Args:
        box1: 边界框1，格式 [x1, y1, x2, y2]
        box2: 边界框2，格式 [x1, y1, x2, y2]
        eps: 极小值，防止除零

    Returns:
        IoU值，范围 [0, 1]

    Example:
        >>> box1 = np.array([0, 0, 10, 10])
        >>> box2 = np.array([5, 5, 15, 15])
        >>> iou(box1, box2)
        0.1428...
    """
    # 计算交集区域坐标
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # 计算交集面积（如果不相交则为0）
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    # 计算各自面积
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # 计算并集面积
    union_area = area1 + area2 - inter_area

    # 计算IoU
    return inter_area / (union_area + eps)


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    计算两组边界框之间的IoU矩阵。

    用于批量计算，适用于NMS、匹配等场景。

    Args:
        boxes1: 检测框组1，shape=(N, 4)，格式 [x1, y1, x2, y2]
        boxes2: 检测框组2，shape=(M, 4)，格式 [x1, y1, x2, y2]
        eps: 极小值，防止除零

    Returns:
        iou_matrix: IoU矩阵，shape=(N, M)
            iou_matrix[i, j] 表示 boxes1[i] 和 boxes2[j] 之间的IoU

    Example:
        >>> boxes1 = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
        >>> boxes2 = np.array([[5, 5, 15, 15]])
        >>> box_iou(boxes1, boxes2)
        array([[0.1428..., 0.    ],
               [0.     , 0.1428...]])
    """
    n = boxes1.shape[0]
    m = boxes2.shape[0]

    # 计算各框面积
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])  # (N,)
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])  # (M,)

    # 广播计算交集区域坐标
    # boxes1[:, None, :] 扩展为 (N, 1, 4)
    # boxes2[None, :, :] 扩展为 (1, M, 4)
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])    # 左上角 (N, M, 2)
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])    # 右下角 (N, M, 2)

    # 计算交集宽高
    wh = np.clip(rb - lt, 0, None)                               # (N, M, 2)
    inter_area = wh[:, :, 0] * wh[:, :, 1]                        # (N, M,)

    # 计算并集面积
    union_area = area1[:, None] + area2[None, :] - inter_area      # (N, M,)

    # IoU矩阵
    return inter_area / (union_area + eps)


def giou(box1: np.ndarray, box2: np.ndarray, eps: float = 1e-6) -> float:
    """
    计算GIoU（Generalized IoU）。

    GIoU解决了IoU的两个问题：
    1. 当两框不相交时，IoU=0，无法衡量远近
    2. IoU无法衡量非包含关系下的对齐程度

    GIoU = IoU - (C - (A ∪ B)) / C
    其中 C 是包围 A 和 B 的最小外接矩形

    Args:
        box1, box2: 边界框 [x1, y1, x2, y2]
        eps: 极小值

    Returns:
        GIoU值，范围 [-1, 1]
    """
    # 计算IoU
    iou_val = iou(box1, box2)

    # 计算包围盒 C
    x1_min = min(box1[0], box2[0])
    y1_min = min(box1[1], box2[1])
    x2_max = max(box1[2], box2[2])
    y2_max = max(box1[3], box2[3])

    c_area = (x2_max - x1_min) * (y2_max - y1_min)

    # 计算IoU
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - iou_val * (area1 + area2 - iou_val + eps)  # 简化处理

    # GIoU
    giou_val = iou_val - (c_area - union_area) / (c_area + eps)
    return giou_val


# ============================================================================
# 单元测试
# ============================================================================
if __name__ == "__main__":
    # 测试1：完全重合
    box1 = np.array([0, 0, 10, 10])
    box2 = np.array([0, 0, 10, 10])
    assert abs(iou(box1, box2) - 1.0) < 1e-6, "完全重合应该 IoU=1"

    # 测试2：部分重叠
    box1 = np.array([0, 0, 10, 10])
    box2 = np.array([5, 5, 15, 15])
    expected_iou = 25 / 175  # 交集25 / 并集175
    assert abs(iou(box1, box2) - expected_iou) < 1e-6, f"部分重叠应该 IoU={expected_iou:.4f}"

    # 测试3：不相交
    box1 = np.array([0, 0, 5, 5])
    box2 = np.array([10, 10, 15, 15])
    assert abs(iou(box1, box2) - 0.0) < 1e-6, "不相交应该 IoU=0"

    # 测试4：批量IoU矩阵
    boxes1 = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    boxes2 = np.array([[5, 5, 15, 15], [25, 25, 35, 35]])
    iou_matrix = box_iou(boxes1, boxes2)
    assert iou_matrix.shape == (2, 2), "IoU矩阵形状应该为 (2, 2)"
    assert abs(iou_matrix[0, 1]) < 1e-6, "不相交应为0"

    print("✅ 所有 IoU 单元测试通过！")
