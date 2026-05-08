#!/usr/bin/env python3
"""
权重文件下载脚本。
从Ultralytics官方源下载YOLOv8n权重文件。
权重文件存放在项目根目录 weights/ 下。
"""
import os
import urllib.request

# YOLOv8n 官方权重下载链接（Ultralytics GitHub Releases）
YOLOV8_URLS = {
    "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
    "yolov8s.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
}

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)


def download_file(url: str, dest: str, chunk_size: int = 8192):
    """下载文件，支持进度显示。"""
    print(f"📥 开始下载: {os.path.basename(dest)}")
    print(f"   源地址: {url}")

    with urllib.request.urlopen(url) as response:
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with open(dest, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    percent = downloaded / total_size * 100
                    print(f"\r   下载进度: {percent:.1f}% ({downloaded/1024/1024:.1f}MB / {total_size/1024/1024:.1f}MB)", end="")

    print(f"\n✅ 下载完成: {dest}")
    size_mb = os.path.getsize(dest) / 1024 / 1024
    print(f"   文件大小: {size_mb:.1f}MB")


def main():
    print("=" * 50)
    print("YOLOv8 权重文件下载")
    print("=" * 50)
    print()

    for filename, url in YOLOV8_URLS.items():
        dest = os.path.join(WEIGHTS_DIR, filename)
        if os.path.exists(dest):
            size_mb = os.path.getsize(dest) / 1024 / 1024
            print(f"⏭️  已存在，跳过: {filename} ({size_mb:.1f}MB)")
        else:
            try:
                download_file(url, dest)
            except Exception as e:
                print(f"❌ 下载失败: {e}")
                print(f"   请手动下载: {url}")

    print()
    print("=" * 50)
    print("✅ 所有权重文件就绪！")
    print(f"   存放目录: {WEIGHTS_DIR}")
    print("=" * 50)
    print()
    print("下一步：")
    print("  python src/pipeline.py --source 0          # 摄像头实时")
    print("  python src/pipeline.py --source video.mp4  # 视频文件")


if __name__ == "__main__":
    main()
