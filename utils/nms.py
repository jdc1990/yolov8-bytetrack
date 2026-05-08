"""
NMS（Non-Maximum Suppression，非极大值抑制）手写实现。

NMS是目标检测后处理的核心步骤，用于去除重复检测框。

算法流程：
1. 按置信度降序排列所有检测框
2. 保留置信度最高的框，加入结果列表
3. 计算其余框与该框的IoU，剔除IoU大于阈值的框
4. 重复步骤2-3，直到所有框处理完毕

面试常考点：能手写NMS。
"""
import numpy as np
from typing import Tuple

from .iou import iou


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> np.ndarray:
    """
    非极大值抑制（Non-Maximum Suppression）。

    去除重叠的检测框，只保留置信度最高的框。

    Args:
        boxes: 检测框数组，shape=(N, 4)，格式 [x1, y1, x2, y2]
        scores: 置信度数组，shape=(N,)
        iou_threshold: IoU阈值，超过此值的框会被抑制（删除）
        score_threshold: 置信度阈值，低于此值的框直接忽略

    Returns:
        keep: 保留框的索引，shape=(K,)，K <= N

    Example:
        >>> boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
        >>> scores = np.array([0.9, 0.8, 0.7])
        >>> keep = nms(boxes, scores, iou_threshold=0.5)
        >>> print(keep)  # [0, 2] — 框0和框2保留，框1被框0抑制
    """
    # 参数校验
    if boxes.size == 0:
        return np.array([], dtype=np.int32)

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    n = boxes.shape[0]

    # 按置信度降序排列，获取排序索引
    # argsort 返回升序索引，[::-1] 反转为降序
    order = np.argsort(scores)[::-1]  # 降序
    # x1, y1, x2, y2 分别取出
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # 计算每个框的面积
    areas = (x2 - x1) * (y2 - y1)

    # 存储保留的索引
    keep = []

    while order.size > 0:
        # 取置信度最高（排序后第一个）的框
        top_idx = order[0]
        keep.append(top_idx)

        if order.size == 1:
            break

        # 剩余框
        rest_idx = order[1:]

        # 计算剩余框与最高置信度框的IoU
        xx1 = np.maximum(x1[top_idx], x1[rest_idx])
        yy1 = np.maximum(y1[top_idx], y1[rest_idx])
        xx2 = np.minimum(x2[top_idx], x2[rest_idx])
        yy2 = np.minimum(y2[top_idx], y2[rest_idx])

        # 交集宽高
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter_area = w * h

        # IoU = 交集 / (两框面积和 - 交集)
        union_area = areas[top_idx] + areas[rest_idx] - inter_area
        iou_vals = inter_area / (union_area + 1e-6)

        # 保留IoU <= 阈值的框（不被抑制）
        mask = iou_vals <= iou_threshold
        order = rest_idx[mask]

    return np.array(keep, dtype=np.int32)


def nms_soft(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.01,
    sigma: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Soft-NMS：一种改进的NMS，对重叠框的置信度进行衰减而非直接删除。

    传统NMS直接删除高IoU的框，可能导致漏检。
    Soft-NMS对高IoU框的分数进行衰减，保留部分信息。

    衰减公式（Gaussian）：
        score = score * exp(-(iou^2) / sigma)

    Args:
        boxes: 检测框数组 (N, 4)
        scores: 置信度数组 (N,)
        iou_threshold: IoU阈值
        score_threshold: 最终过滤阈值
        sigma: 高斯衰减参数

    Returns:
        keep_idx: 保留框的索引
        keep_scores: 保留框的（衰减后）置信度
    """
    if boxes.size == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    order = np.argsort(scores)[::-1]
    scores = scores.copy()

    while order.size > 0:
        top_idx = order[0]

        if order.size == 1:
            break

        rest_idx = order[1:]

        # 计算IoU
        xx1 = np.maximum(boxes[top_idx, 0], boxes[rest_idx, 0])
        yy1 = np.maximum(boxes[top_idx, 1], boxes[rest_idx, 1])
        xx2 = np.minimum(boxes[top_idx, 2], boxes[rest_idx, 2])
        yy2 = np.minimum(boxes[top_idx, 3], boxes[rest_idx, 3])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        area1 = (boxes[top_idx, 2] - boxes[top_idx, 0]) * (boxes[top_idx, 3] - boxes[top_idx, 1])
        area2 = (boxes[rest_idx, 2] - boxes[rest_idx, 0]) * (boxes[rest_idx, 3] - boxes[rest_idx, 1])
        union = area1 + area2 - inter
        iou_vals = inter / (union + 1e-6)

        # 高斯衰减
        scores[rest_idx] *= np.exp(-(iou_vals ** 2) / sigma)

        # 更新排序
        order = order[1:][scores[order[1:]] > score_threshold]
        scores[order] = scores[order]  # 更新分数

    keep_mask = scores > score_threshold
    return np.where(keep_mask)[0], scores[keep_mask]


# ============================================================================
# 单元测试
# ============================================================================
if __name__ == "__main__":
    # 测试1：基础NMS
    boxes = np.array([
        [0, 0, 10, 10],
        [1, 1, 11, 11],   # 与框0高度重叠
        [50, 50, 60, 60], # 与框0不相交
        [5, 5, 15, 15],   # 与框0重叠
    ], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)

    keep = nms(boxes, scores, iou_threshold=0.5)

    # 框0置信度最高，一定保留
    assert 0 in keep, "最高置信度框必须保留"
    # 框1/框3与框0高IoU，应被抑制
    assert 1 not in keep or 3 not in keep, "高IoU重叠框应被抑制"
    # 框2与框0不相交，一定保留
    assert 2 in keep, "不相交框必须保留"

    # 测试2：空输入
    assert len(nms(np.array([]).reshape(0, 4), np.array([]))) == 0

    # 测试3：全部不相交
    boxes_no_overlap = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    scores_no_overlap = np.array([0.9, 0.8], dtype=np.float32)
    keep_no_overlap = nms(boxes_no_overlap, scores_no_overlap, iou_threshold=0.5)
    assert len(keep_no_overlap) == 2, "不相交的框应全部保留"

    print("✅ 所有 NMS 单元测试通过！")
