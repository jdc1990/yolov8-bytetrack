# 数据集说明

本项目使用的数据集说明。

## 数据集来源

### 方式一：COCO128（推荐，快速验证）

使用 `ultralytics` 内置的 COCO128 数据集，适合快速验证训练流程：

```bash
# 自动下载（约 5MB），无需手动下载
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="coco128.yaml", epochs=30, imgsz=640)
```

### 方式二：KITTI 数据集（正式训练）

KITTI 是自动驾驶领域最常用的数据集，包含 2D/3D 目标检测、深度估计、车道线等多个任务。

下载地址：https://www.cvlibs.net/datasets/kitti/

**推荐下载**：`object detection` 开发包（约 12GB），包含：
- 训练集图片（7481张）
- 标注文件
- 类别：Car、Pedestrian、Cyclist 等

**格式转换**：KITTI 标注需转换为 YOLO 格式（.txt，每行：`class_id x_center y_center width height`，归一化到 0-1）

```bash
# 格式转换工具
# 搜索 "kitti2yolo github"，有现成脚本
pip install kitti2yolo
kitti2yolo -i /path/to/kitti -o /path/to/output
```

### 方式三：自定义数据集

将图片和标注放在以下结构中：

```
my_dataset/
├── images/
│   ├── train/    # 训练图片
│   └── val/      # 验证图片
└── labels/
    ├── train/    # 训练标注（YOLO格式）
    └── val/      # 验证标注（YOLO格式）
```

对应 `data.yaml`：

```yaml
path: ./my_dataset
train: images/train
val: images/val
nc: 3  # 你的类别数
names: ['car', 'pedestrian', 'cyclist']  # 类别名称
```

## 标注工具推荐

- **LabelImg**：`pip install labelImg && labelImg`
- **CVAT**：https://cvat.org（支持在线标注）
- **Label Studio**：https://labelstudio.io

## 注意事项

1. 请勿将数据集图片提交到 GitHub（大文件 + 版权问题）
2. `.gitkeep` 文件用于保持空目录结构
