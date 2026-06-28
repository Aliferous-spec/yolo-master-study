# -*- coding: utf-8 -*-
"""
YOLOv8 目标检测 Demo
YOLO-Master 犀牛鸟 2025 学习笔记
"""

# 安装依赖：pip install ultralytics
from ultralytics import YOLO

# 加载预训练的 YOLOv8n 模型（nano 版本，最小最快）
model = YOLO('yolov8n.pt')

# 对图片进行目标检测
results = model('https://ultralytics.com/images/bus.jpg')

# 显示检测结果
results[0].show()

# 保存检测结果到文件
results[0].save('output_bus.jpg')
print("✅ 检测完成！结果已保存到 output_bus.jpg")
