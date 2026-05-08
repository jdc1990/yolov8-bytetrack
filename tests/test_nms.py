"""
NMS 和 IoU 单元测试。
运行方式：pytest tests/test_nms.py -v
"""
import numpy as np
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.iou import iou, box_iou, giou
from utils.nms import nms, nms_soft


class TestIoU:
    """IoU 单元测试。"""

    def test_perfect_overlap(self):
        """完全重合的框，IoU 应为 1。"""
        box1 = np.array([0, 0, 10, 10])
        box2 = np.array([0, 0, 10, 10])
        assert abs(iou(box1, box2) - 1.0) < 1e-6

    def test_partial_overlap(self):
        """部分重叠的框。"""
        box1 = np.array([0, 0, 10, 10])
        box2 = np.array([5, 5, 15, 15])
        # 交集: 5×5=25, 各自面积: 100, 并集: 175
        expected = 25 / 175
        assert abs(iou(box1, box2) - expected) < 1e-4

    def test_no_overlap(self):
        """不相交的框，IoU 应为 0。"""
        box1 = np.array([0, 0, 5, 5])
        box2 = np.array([10, 10, 15, 15])
        assert abs(iou(box1, box2)) < 1e-6

    def test_one_contains_other(self):
        """一个框包含另一个。"""
        outer = np.array([0, 0, 20, 20])
        inner = np.array([5, 5, 15, 15])
        # 交集: 100, 并集: 400
        expected = 100 / 400
        assert abs(iou(outer, inner) - expected) < 1e-6

    def test_box_iou_matrix(self):
        """批量IoU矩阵计算。"""
        boxes1 = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        boxes2 = np.array([[5, 5, 15, 15], [25, 25, 35, 35]], dtype=np.float32)
        iou_matrix = box_iou(boxes1, boxes2)
        assert iou_matrix.shape == (2, 2)
        # 对角线应有值，非对角线应为0
        assert iou_matrix[0, 1] < 1e-6
        assert iou_matrix[1, 0] < 1e-6

    def test_giou(self):
        """GIoU 计算。"""
        box1 = np.array([0, 0, 10, 10])
        box2 = np.array([5, 5, 15, 15])
        g = giou(box1, box2)
        assert -1 <= g <= 1


class TestNMS:
    """NMS 单元测试。"""

    def test_basic_nms(self):
        """基础NMS测试：最高置信度框保留，低IoU框保留，高IoU框抑制。"""
        boxes = np.array([
            [0, 0, 10, 10],    # 框0
            [1, 1, 11, 11],   # 框1：与框0高IoU
            [50, 50, 60, 60], # 框2：与框0不相交
            [5, 5, 15, 15],   # 框3：与框0重叠
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)

        keep = nms(boxes, scores, iou_threshold=0.5)

        # 框0必须保留（置信度最高）
        assert 0 in keep
        # 框2必须保留（不相交）
        assert 2 in keep
        # 框1或框3至少一个被抑制
        assert len(keep) <= 3

    def test_empty_input(self):
        """空输入应返回空索引。"""
        keep = nms(np.array([]).reshape(0, 4), np.array([]))
        assert len(keep) == 0

    def test_no_overlap_all_kept(self):
        """所有框不相交，全部保留。"""
        boxes = np.array([
            [0, 0, 10, 10],
            [20, 20, 30, 30],
            [50, 50, 60, 60],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms(boxes, scores, iou_threshold=0.5)
        assert len(keep) == 3

    def test_all_overlapping(self):
        """所有框完全重叠，只保留置信度最高的。"""
        boxes = np.array([
            [0, 0, 10, 10],
            [0, 0, 10, 10],
            [0, 0, 10, 10],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms(boxes, scores, iou_threshold=0.5)
        assert len(keep) == 1
        assert keep[0] == 0

    def test_soft_nms_decay(self):
        """Soft-NMS：重叠框分数应被衰减。"""
        boxes = np.array([
            [0, 0, 10, 10],
            [1, 1, 11, 11],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)

        keep_idx, keep_scores = nms_soft(boxes, scores, iou_threshold=0.5)

        # Soft-NMS 不直接删除框，而是衰减分数
        assert len(keep_idx) >= 1
        # 重叠框分数应被衰减（低于原始0.8）
        assert keep_scores[1] < 0.8


class TestBoxTools:
    """box_tools 单元测试。"""

    def test_xyxy2xywh(self):
        from utils.box_tools import xyxy2xywh, xywh2xyxy
        box = np.array([[10, 20, 50, 60]])
        xywh = xyxy2xywh(box)
        assert np.allclose(xywh, [[10, 20, 40, 40]])
        # 转换回来应一致
        assert np.allclose(xywh2xyxy(xywh), box)

    def test_box_area(self):
        from utils.box_tools import box_area
        box = np.array([[0, 0, 10, 10]])
        assert np.isclose(box_area(box)[0], 100)

    def test_clip_boxes(self):
        from utils.box_tools import clip_boxes
        box = np.array([[-5, -5, 50, 50]])
        clipped = clip_boxes(box, (30, 40))
        assert clipped[0, 0] == 0 and clipped[0, 2] == 40
        assert clipped[0, 1] == 0 and clipped[0, 3] == 30

    def test_filter_small_boxes(self):
        from utils.box_tools import filter_small_boxes
        boxes = np.array([[0, 0, 3, 3], [0, 0, 10, 10]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        fb, fs = filter_small_boxes(boxes, scores, min_area=10)
        assert len(fb) == 1
        assert fs[0] == 0.8
