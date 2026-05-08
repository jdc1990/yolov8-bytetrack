"""
ByteTrack 跟踪器封装。
将 ByteTrack 集成进来，提供统一的跟踪接口。
ByteTrack 核心逻辑来自：https://github.com/ifzhang/ByteTrack
"""
from typing import Tuple, List, Optional

import numpy as np

try:
    from bytetrack import ByteTracker as _ByteTracker
    BYTETRACK_AVAILABLE = True
except ImportError:
    BYTETRACK_AVAILABLE = False
    _ByteTracker = None


class ByteTrackerWrapper:
    """
    ByteTrack 跟踪器封装类。

    ByteTrack 特点：
    - 高召回率：使用低置信度检测框辅助跟踪
    - 两层匹配：高置信度框优先匹配，再用低置信度框二次匹配
    - 卡尔曼滤波：预测目标运动轨迹

    Attributes:
        track_thresh: 跟踪阈值，高于此置信度的检测框直接参与跟踪
        track_buffer: 轨迹缓冲帧数
        match_thresh: IoU 匹配阈值
        max_time_lost: 轨迹最大消失帧数
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
        min_box_area: float = 10,
        device: str = "mps",
    ):
        """
        初始化跟踪器。

        Args:
            track_thresh: 跟踪阈值，检测置信度 > 此值时直接用于跟踪
            track_buffer: 轨迹缓冲，轨迹消失后保留帧数再删除
            match_thresh: IoU 匹配阈值
            frame_rate: 视频帧率，用于计算时间
            min_box_area: 最小框面积，过小的框会被过滤
            device: 推理设备（当前版本未使用，预留接口）
        """
        if not BYTETRACK_AVAILABLE:
            print("⚠️ ByteTrack 官方库未安装，将使用手写简化版 SimpleByteTrack")
            self.use_simple = True
            self.simple_tracker = SimpleByteTrack(
                track_thresh=track_thresh,
                match_thresh=match_thresh,
                max_time_lost=track_buffer,
                min_box_area=min_box_area,
                debug=True,  # 开启调试日志
            )
            return
        else:
            self.use_simple = False

        self.track_thresh = track_thresh
        self.frame_rate = frame_rate
        self.min_box_area = min_box_area

        # ByteTracker 参数
        # track_thresh: 高于该阈值的检测框直接用于跟踪
        # match_thresh: 匈牙利匹配时的IoU阈值
        # track_buffer: 轨迹消失后保留多少帧
        # max_time_lost: 等价于 track_buffer
        self.tracker = _ByteTracker(
            track_thresh=track_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            frame_rate=frame_rate,
            min_box_area=min_box_area,
        )

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        frame_idx: Optional[int] = None,
    ) -> List[dict]:
        """
        更新跟踪器，对外主接口。

        将检测框输入跟踪器，返回带ID的跟踪结果。

        Args:
            boxes: 检测框，shape=(N, 4)，格式 [x1, y1, x2, y2]
            scores: 检测置信度，shape=(N,)
            classes: 类别ID，shape=(N,)
            frame_idx: 当前帧编号（可选）

        Returns:
            tracks: 跟踪结果列表，每个元素为 dict：
                {
                    'track_id': int,       # 目标ID
                    'bbox': [x1, y1, x2, y2],  # 跟踪框
                    'score': float,         # 跟踪置信度
                    'class_id': int,        # 类别ID
                }
        """
        if getattr(self, 'use_simple', False):
            return self.simple_tracker.update(boxes, scores, classes)

        # ByteTrack 官方库接口
        dets = np.concatenate([boxes, scores[:, np.newaxis], classes[:, np.newaxis]], axis=1)
        tracks = self.tracker.update(dets)

        # 解析结果
        results = []
        for track in tracks:
            x1, y1, x2, y2, track_id, score, cls_id = track
            results.append({
                "track_id": int(track_id),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "score": float(score),
                "class_id": int(cls_id),
            })

        return results

    def reset(self):
        """重置跟踪器，清空所有轨迹。"""
        if getattr(self, 'use_simple', False):
            self.simple_tracker.reset()
        else:
            self.tracker.reset()


class SimpleByteTrack:
    """
    手写简化版 ByteTrack。

    包含核心流程：
    1. 卡尔曼滤波预测下一帧位置
    2. IoU匹配：检测框 ↔ 已有轨迹（匹配则更新，未匹配新建/删除）
    3. 超过 max_time_lost 帧未更新的轨迹自动删除

    简化说明（相对于完整 ByteTrack）：
    - 仅用高置信度检测框参与匹配（简化二层匹配逻辑）
    - 匀速运动模型代替卡尔曼滤波协方差矩阵
    - IoU匹配代替匈牙利算法

    如需完整功能，建议安装官方 ByteTrack 库：pip install bytetracker
    """

    def __init__(
        self,
        track_thresh: float = 0.25,
        match_thresh: float = 0.3,
        max_time_lost: int = 30,
        min_box_area: float = 10,
        debug: bool = False,
    ):
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = max_time_lost
        self.min_box_area = min_box_area
        self.debug = debug
        self.tracks = []     # 活跃轨迹列表
        self.track_id = 1    # 下一个新轨迹的ID（从1开始）
        self.frame_idx = 0   # 当前帧计数

    def predict(self, track: dict) -> np.ndarray:
        """
        卡尔曼滤波预测（简化版）。
        假设匀速运动模型。

        Args:
            track: 轨迹字典

        Returns:
            预测框 [x1, y1, x2, y2]
        """
        bbox = track["bbox"]
        vx = track.get("vx", 0)
        vy = track.get("vy", 0)

        # 匀速运动预测
        x1, y1, x2, y2 = bbox
        return np.array([x1 + vx, y1 + vy, x2 + vx, y2 + vy])

    def update(self, boxes, scores, classes) -> List[dict]:
        """
        完整跟踪流程（简化版 ByteTrack）。

        核心流程：
        1. 卡尔曼滤波预测已有轨迹的下一帧位置
        2. IoU匹配：检测框 ↔ 已有轨迹
        3. 匹配成功的轨迹更新bbox，未匹配的创建新轨迹
        4. 超过 max_time_lost 帧未更新的轨迹删除

        Args:
            boxes: 检测框 (N, 4) [x1,y1,x2,y2]
            scores: 置信度 (N,)
            classes: 类别ID (N,)

        Returns:
            tracks: 带ID的跟踪结果
        """
        if len(boxes) == 0:
            self.tracks = []
            self.frame_idx += 1
            return []

        # 按 track_thresh 过滤：低于阈值的检测框不参与跟踪
        mask = scores >= self.track_thresh
        dets = np.concatenate([boxes[mask], scores[mask][:, None], classes[mask][:, None]], axis=1)
        valid_n = len(dets)

        if self.debug:
            print(f"  [调试] 帧{self.frame_idx}: {valid_n}个有效检测, {len(self.tracks)}条旧轨迹")

        # 卡尔曼滤波预测已有轨迹的下一帧位置
        for track in self.tracks:
            track["bbox"] = self.predict(track).tolist()
            track["age"] = track.get("age", 0) + 1
            track["time_since_update"] = track.get("time_since_update", 0) + 1

        # IoU匹配：已有轨迹 ↔ 检测框
        matched_det_indices = set()  # 已匹配的检测框索引（相对于valid_boxes）
        retained_tracks = []         # 保留的轨迹

        for track in self.tracks:
            # 跳过太久没更新的轨迹
            if track["time_since_update"] > self.max_time_lost:
                continue

            # 在未匹配的检测框中找IoU最大的
            best_iou = self.match_thresh
            best_idx = -1
            for i in range(valid_n):
                det_box = dets[i, :4]
                area = det_box[2] * det_box[3]
                if area < self.min_box_area:
                    continue
                iou_val = self._iou_single(det_box, np.array(track["bbox"]))
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_idx = i

            if best_idx >= 0:
                # 匹配成功，更新轨迹
                matched_det_indices.add(best_idx)
                det = dets[best_idx]
                track["bbox"] = det[:4].tolist()
                track["score"] = float(det[4])
                track["class_id"] = int(det[5])
                track["time_since_update"] = 0
                # 更新速度估计（简化：只估算x,y中心点速度）
                old_bbox = np.array(track["bbox"])
                new_bbox = det[:4]
                track["vx"] = float(new_bbox[0] - old_bbox[0])
                track["vy"] = float(new_bbox[1] - old_bbox[1])
                retained_tracks.append(track)
                if self.debug:
                    print(f"    ID{track['track_id']} 匹配成功 IoU={best_iou:.2f}")
            else:
                # 未匹配但仍在缓冲期内：保留轨迹（卡尔曼预测位置）
                retained_tracks.append(track)

        # 未匹配的检测框 → 创建新轨迹
        for i in range(valid_n):
            if i in matched_det_indices:
                continue
            det = dets[i]
            det_box = det[:4]
            area = det_box[2] * det_box[3]
            if area < self.min_box_area:
                continue
            new_track = {
                "track_id": self.track_id,
                "bbox": det_box.tolist(),
                "score": float(det[4]),
                "class_id": int(det[5]),
                "age": 1,
                "time_since_update": 0,
                "vx": 0,
                "vy": 0,
            }
            retained_tracks.append(new_track)
            if self.debug:
                print(f"    新建轨迹 ID{self.track_id}")
            self.track_id += 1

        self.tracks = retained_tracks
        self.frame_idx += 1

        return retained_tracks

    def _iou_single(self, box, pred_box) -> float:
        """计算两个框的IoU。"""
        x1 = max(box[0], pred_box[0])
        y1 = max(box[1], pred_box[1])
        x2 = min(box[2], pred_box[2])
        y2 = min(box[3], pred_box[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def reset(self):
        """重置跟踪器，清空所有轨迹，ID从1重新开始。"""
        self.tracks = []
        self.track_id = 1
        self.frame_idx = 0


