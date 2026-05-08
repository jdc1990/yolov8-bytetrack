# YOLOv8目标检测与ByteTrack多目标跟踪

**基于YOLOv8和ByteTrack的多目标检测与跟踪系统，支持视频流/摄像头实时推理。**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 效果演示

![demo](assets/demo.gif)

*上图：在自定义视频上的检测+跟踪效果示例。*

---

## 项目亮点

- **YOLOv8n模型**：轻量高效，支持训练、推理、导出全流程
- **NMS/IoU手写实现**：核心算法不调库，深入理解原理
- **ByteTrack跟踪**：高召回率多目标跟踪，检测+跟踪级联设计
- **ONNX部署**：模型导出与推理加速，支持嵌入式平台部署
- **完整工程结构**：模块化封装、单元测试、配置文件

---

## 技术栈

```
Python 3.10+    PyTorch 2.0+      Ultralytics YOLOv8
ByteTrack       OpenCV 4.x        ONNX Runtime
NumPy
```

---

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/你的用户名/yolov8-bytetrack.git
cd yolov8-bytetrack
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 下载权重文件

```bash
python scripts/download_weights.py
```

### 4. 运行

```bash
# 摄像头实时推理
python src/pipeline.py --source 0

# 视频文件推理
python src/pipeline.py --source your_video.mp4

# 指定配置文件
python src/pipeline.py --source 0 --config configs/infer.yaml
```

---

## 项目结构

```
yolov8-bytetrack/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── src/
│   ├── __init__.py
│   ├── detector.py      # YOLO检测器封装
│   ├── tracker.py       # ByteTrack跟踪器封装
│   ├── pipeline.py      # 检测+跟踪串联主流程
│   └── visualization.py # 可视化工具
├── utils/
│   ├── __init__.py
│   ├── iou.py           # IoU手写实现
│   ├── nms.py           # NMS手写实现
│   └── box_tools.py     # BBox工具函数
├── configs/
│   └── infer.yaml       # 推理配置
├── scripts/
│   └── download_weights.py  # 权重下载脚本
├── tests/
│   └── test_nms.py      # NMS单元测试
├── weights/              # 存放权重文件（不提交到Git）
│   └── .gitkeep
├── datasets/             # 数据集说明
│   └── README.md
└── assets/              # 效果演示图
    └── demo.gif
```

---

## 核心模块说明

### 检测器 (detector.py)

YOLO检测器封装，支持：
- 模型加载（.pt / .onnx）
- 推理（NMS后处理）
- 结果解析（boxes, scores, classes）

### 跟踪器 (tracker.py)

ByteTrack跟踪器封装，实现：
- 检测框与跟踪轨迹关联
- 卡尔曼滤波预测
- 匈牙利算法匹配
- 轨迹生命周期管理

### 工具函数 (utils/)

- `iou.py`：两组边界框IoU计算，手写实现
- `nms.py`：非极大值抑制，手写实现，支持单图和多图
- `box_tools.py`：边界框格式转换、面积计算等辅助函数

---

## 算法原理

### NMS（非极大值抑制）

1. 按置信度对所有检测框降序排列
2. 保留置信度最高的框，加入结果列表
3. 计算其余框与该框的IoU，剔除IoU大于阈值的框
4. 重复以上步骤，直到所有框处理完毕

### IoU（交并比）

```
IoU = Intersection / Union
    = 两框交集面积 / 两框并集面积
```

### ByteTrack跟踪流程

```
检测框输入
    ↓
 Kalman滤波预测下一帧位置
    ↓
 第一层匹配：高置信度检测框 ↔ 已有轨迹（IoU匹配）
    ↓
 未匹配检测框 → 第二层匹配：低置信度检测框 ↔ 未匹配轨迹
    ↓
 新建轨迹 / 删除消失轨迹
    ↓
 输出带ID的跟踪结果
```

---

## 配置说明

`configs/infer.yaml`:

```yaml
detector:
  weights: "weights/yolov8n.pt"
  conf_threshold: 0.25
  iou_threshold: 0.45
  device: "mps"       # mps/mps/cpu

tracker:
  track_thresh: 0.5
  track_buffer: 30     # 轨迹最大消失帧数
  match_thresh: 0.8    # IoU匹配阈值
  frame_rate: 30

visualization:
  show_labels: true
  show_conf: true
  line_thickness: 2
```

---

## 参考

- [YOLOv8 Official](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [Ultralytics Docs](https://docs.ultralytics.com/)

---

## License

MIT License
