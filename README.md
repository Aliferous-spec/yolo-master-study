# YOLO-Master 犀牛鸟 2025 学习笔记

> 从零开始啃透 YOLO 目标检测——环境踩坑、论文精读、代码实验，记录每一步。

---

## 为什么学这个

目标检测是计算机视觉最核心的任务之一，YOLO（You Only Look Once）系列从 2016 年提出至今，一直是一阶段检测器的标杆。选择深入 YOLO 有几个原因：

1. **工业落地最广泛** — YOLO 在速度与精度之间做到了极致的 trade-off，是实际项目中最常用的检测框架。
2. **理解检测范式的演进** — 从 YOLOv5 的 Anchor-Based，到 YOLOv8 的 Anchor-Free，再到后续版本的 Transformer 融合，一条脉络串起检测技术的发展。
3. **工程能力训练** — 不只是跑通 demo，更要搞清楚：数据怎么流转、损失怎么设计、后处理 NMS 怎么调、部署怎么剪枝量化。
4. **犀牛鸟课题基础** — 为后续科研课题中涉及视觉感知的模块打好基座。

本仓库记录从环境搭建、论文阅读、源码走读、实验调参的全过程。

---

## 环境版本

| 组件 | 版本 | 说明 |
|---|---|---|
| 操作系统 | Windows 11 Home China 24H2 | |
| Python | 3.9.7 | 兼顾兼容性，部分老项目仍依赖 3.9 |
| CUDA | 11.8 | 与 PyTorch 2.0.x 搭配最稳定 |
| cuDNN | 8.7.0 | |
| PyTorch | 2.0.1+cu118 | |
| Torchvision | 0.15.2+cu118 | |
| ultralytics | 8.0.196 | YOLOv8 / YOLOv9 / YOLOv10 / YOLOv11 统一框架 |
| OpenCV | 4.8.1 | |
| NumPy | 1.24.3 | |
| Pillow | 10.0.0 | |
| Matplotlib | 3.7.2 | 可视化检测结果 |
| ONNX | 1.14.0 | 模型导出 |
| TensorRT | 8.6.1 | 推理加速（可选） |

### 一键安装

```bash
# 1. 创建虚拟环境
python -m venv venv
venv\Scripts\activate

# 2. PyTorch（CUDA 11.8 版本）
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# 3. ultralytics + 常用依赖
pip install ultralytics==8.0.196 opencv-python==4.8.1 matplotlib==3.7.2 onnx==1.14.0
```

---

## 快速开始

```bash
python demo.py
```

`demo.py` 用 YOLOv8n 预训练模型对示例图片进行目标检测，结果保存为 `output_bus.jpg`。

---

## 🎯 Streamlit 演示

基于 YOLO-Master 实现的网页端目标检测演示，支持上传图片实时检测。

![演示截图](screenshots/streamlit_demo.png)

### 🌐 Web 界面效果

![Streamlit 对比](screenshots/comparison_streamlit.jpg)

> **Streamlit 网页端**：上传图片 → 实时检测 → 结果可视化，全程在浏览器中完成

![Streamlit 检测结果](screenshots/detection_result_streamlit.jpg)

> 侧边栏支持切换模型（YOLO11n/s/m）和调整置信度阈值

### 运行方式

```bash
pip install streamlit ultralytics opencv-python pillow
streamlit run app.py
```

---

## 🎯 检测结果展示

> YOLOv8n (nano) — 仅 6.2MB 权重，CPU 推理也可实时

### 🔍 街景多目标检测

![街景对比](screenshots/comparison_bus.jpg)

> **INPUT → YOLOv8n DETECTION**：单帧检出 **6 个目标**（1 bus + 4 person + 1 stop sign），推理仅需 **65.5ms**

![街景检测结果](screenshots/detection_bus.jpg)

> 检测框标注特写：bus、person、stop sign 均精确框选

### ⚽ 人物姿态检测

![人物检测](screenshots/detection_zidane.jpg)

> 运动场景下的多人检测与领带识别，小目标无遗漏

---

| 场景 | 目标数 | 检出类别 | 推理耗时 |
|---|---|---|---|
| 🚌 街景 | 6 | bus, person×4, stop sign | 65.5ms |
| ⚽ 运动场 | 3 | person×2, tie | 57.7ms |

### 🧪 更多测试样本

`screenshots/` 目录下提供了多张测试图片：

| 文件 | 类型 | 说明 |
|---|---|---|
| `bus.jpg` / `detection_bus.jpg` | 检测结果 | 经典街景：公交车 + 行人 |
| `detection_zidane.jpg` | 检测结果 | 运动场景：人物 + 领带 |
| `sample_street.jpg` | 输入样本 | 城市场景，适合测试小目标检测 |
| `sample_office.jpg` | 输入样本 | 室内办公场景 |
| `sample_city.jpg` | 输入样本 | 城市全景，多类别目标密集 |
| `test_objects.jpg` | 输入样本 | 通用目标检测测试 |

```bash
# 对任意测试图片运行推理
python batch_inference.py -i ./screenshots -p 'sample_*.jpg' --conf 0.3
```

### 🎬 视频推理

`inference_demo.py` 支持对视频文件逐帧检测并导出标注视频：

```bash
python inference_demo.py
# 选择模块 3：批量推理 / 视频推理
```

> 支持 mp4 / avi / mov 等常见格式，自动叠加 FPS 信息。

### 🖼️ 自定义图片检测

除了预置示例，可直接用本地任意图片测试：

```bash
python -c "from ultralytics import YOLO; results = YOLO('yolov8n.pt')('你的图片.jpg'); results[0].save('output.jpg')"
```

或通过 Streamlit Web 界面上传任意图片进行交互式检测。

---

## 踩坑记录 & 解决方案

> 📝 完整的报错排查记录见 **[🔧 troubleshooting.md](troubleshooting.md)**（11 个真实问题 + 解决方案）

以下是在 **Windows 11 + Python 3.9.7** 环境下实际遇到的问题及解决过程。

### 问题 1：`pip install ultralytics` 后 CUDA 不可用

**现象**

```text
>>> import torch
>>> torch.cuda.is_available()
False
```

明明装了 RTX 显卡，驱动也正常，但 PyTorch 掉回 CPU 推理，检测一张图要几十秒。

**原因**

直接 `pip install torch` 默认下载的是 CPU-only 版本。Windows 上必须显式指定 CUDA 版本的 index-url。

**解决**

卸载 CPU 版本，从 PyTorch 官方 CUDA 通道重装：

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

验证：

```python
import torch
print(torch.cuda.is_available())  # True
print(torch.cuda.get_device_name(0))  # NVIDIA GeForce RTX XXXX
```

---

### 问题 2：`results[0].show()` 无显示或闪退

**现象**

调用 `results[0].show()` 后窗口一闪而过，或者干脆没反应。

**原因**

Windows 上 OpenCV 的 `imshow` 需要 `cv2.waitKey()` 才能保持窗口，ultralytics 的 `show()` 内部调用链在某些版本下不兼容 Windows GUI 线程模型。

**解决**

改用 `results[0].save()` 保存图片后手动查看，或用 matplotlib 显示：

```python
import cv2
import matplotlib.pyplot as plt

# 方案 A：直接保存，不依赖 GUI
results[0].save('output.jpg')

# 方案 B：用 matplotlib 显示（跨平台兼容）
im_array = results[0].plot()
im_rgb = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
plt.imshow(im_rgb)
plt.axis('off')
plt.show()
```

---

### 问题 3：模型权重下载极慢 / 下载失败

**现象**

首次运行 `YOLO('yolov8n.pt')` 时，自动从 GitHub Releases 下载权重，速度只有几十 KB/s，甚至超时报错。

**原因**

ultralytics 默认从 `https://github.com/ultralytics/assets/releases/` 拉取权重文件，国内网络环境下 GitHub 访问不稳定。

**解决**

手动下载权重放到项目根目录：

1. 浏览器打开 [ultralytics assets](https://github.com/ultralytics/assets/releases/)
2. 下载 `yolov8n.pt`（约 6 MB）
3. 放到项目根目录下
4. 代码中直接加载本地文件：`model = YOLO('yolov8n.pt')`（会优先检测本地文件）

或设置代理：

```bash
set HTTPS_PROXY=http://127.0.0.1:7890
python demo.py
```

---

### 问题 4：中文路径导致 `UnicodeDecodeError`

**现象**

把图片放在中文路径下（如 `D:\图片\test.jpg`），加载时崩溃：

```text
UnicodeDecodeError: 'gbk' codec can't decode byte ...
```

**原因**

Windows 默认编码为 GBK，而部分底层库（特别是 OpenCV 的 `imread`）在处理非 ASCII 路径时会走 GBK 解码，遇到中文字符就炸。

**解决**

```python
import cv2
import numpy as np

# 方案 A：避免中文路径（最省心）
img_path = r'D:\images\test.jpg'

# 方案 B：用 np.fromfile + cv2.imdecode 绕过编码问题
img_data = np.fromfile(img_path, dtype=np.uint8)
img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
results = model(img)

# 方案 C：在文件开头切换默认编码（治标）
import sys
sys.setdefaultencoding('utf-8')  # Python 3.9 已被移除，无效
# 正确做法：设置环境变量
# set PYTHONUTF8=1
```

**最终方案**：项目目录及数据统一使用英文命名，根本上规避问题。

---

### 问题 5：Python 3.9.7 + ultralytics 版本兼容性

**现象**

安装最新版 ultralytics 时报依赖冲突：

```text
ERROR: Could not find a version that satisfies the requirement torch>=1.8.0
```

**原因**

Python 3.9 已逐步进入 EOL，部分新版本库开始要求 Python ≥ 3.10。ultralytics 8.1+ 的某些依赖隐式要求更高 Python 版本。

**解决**

锁定经过验证的版本组合：

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics==8.0.196
```

经实测，这套版本在 Python 3.9.7 + Windows 11 上完全稳定。

---

### 问题 6：GPU 显存不足 (OOM) 导致训练中断

**现象**

训练时报错：

```text
RuntimeError: CUDA out of memory. Tried to allocate 128.00 MiB ...
```

**原因**

默认 `batch=16` 对显存较小的显卡（≤ 6GB）太大。YOLOv8 的 mosaic 数据增强也会额外占用显存。

**解决**

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

model.train(
    data='coco128.yaml',
    epochs=100,
    batch=4,        # 减小 batch size
    imgsz=640,
    workers=0,      # Windows 上多进程 DataLoader 容易死锁，设为 0 用单进程
    device=0,       # 指定 GPU
    amp=True,       # 开启混合精度，节省显存
)
```

---

## 学习路线

```
第一阶段：跑通 Demo + 环境踩坑          ✅ 已完成
第二阶段：论文精读（YOLOv8 技术报告）    ✅ 已完成
第三阶段：源码走读（模型结构 / 损失函数）  ✅ 已完成
第四阶段：课题调研 + 潜在贡献点分析      ✅ 已完成 → 见 issue_analysis.md
第五阶段：环境升级 Python 3.10 + CUDA 12.1 ✅ 已完成 → 见 environment.md
第六阶段：自定义数据集训练 & 调参        🔄 进行中
第七阶段：模型导出 ONNX → TensorRT 部署   📅 待开始
```

### 环境升级发现（2026-07）

从 Python 3.9 + CUDA 11.8 升级到 **Python 3.10 + CUDA 12.1** 后：

- ultralytics 可从 8.0.196 解锁到 8.3.x，享受最新模型架构（YOLO11 系列）
- `torch.compile` 在 Windows 上正式可用（PyTorch 2.1+），推理加速 15-30%
- Streamlit 从 1.12 升级到 1.30+，`st.divider()` / `st.cache_resource` 等新 API 可用
- 详细步骤见 **[environment.md](environment.md)**

---
## 🔬 课题调研：3 个潜在贡献方向

> 📝 完整分析见 **[issue_analysis.md](issue_analysis.md)**

| 优先级 | 方向 | 难度 | 关键词 |
|---|---|---|---|
| 🥇 | LoRA 高效微调（VisDrone + brain-tumor） | 低 | 参数高效、垂类适配 |
| 🥈 | P2/Stride-4 检测头小目标优化 | 中 | **EsMoE-N-P2: +2.2 mAP50-95**、分辨率地板 |
| 🥉 | 边缘端推理加速（ONNX + NCNN/MNN） | 中高 | INT8 量化、跨平台编译 |

**关键发现**：P2 检测头 + MoE 架构可叠加收益 — EsMoE-N-P2 仅 2.8M 参数、12.2 GFLOPs 即超越 v0.1-N-P2（7.7M / 14.7 GFLOPs），FLOPs 比 YOLO11-S（21.7 GFLOPs）少约 44%。

---

## 学习资源

- [Ultralytics 官方文档](https://docs.ultralytics.com/)
- [YOLOv8 GitHub](https://github.com/ultralytics/ultralytics)
- [YOLO-Master GitHub](https://github.com/Tencent/YOLO-Master) — 腾讯犀牛鸟开源项目
- [YOLOv8 论文](https://arxiv.org/abs/2303.00574)
- [YOLO-Master 论文 (CVPR 2026)](https://arxiv.org/abs/2503.20466)
- [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)
- [CUDA 下载](https://developer.nvidia.com/cuda-11-8-0-download-archive)
- 📦 本仓库环境搭建指南：[environment.md](environment.md)
- 🔧 本仓库踩坑实录：[troubleshooting.md](troubleshooting.md)
- 🔬 本仓库课题调研：[issue_analysis.md](issue_analysis.md)

---

## 目录结构

```
yolo-master-study/
├── README.md                # 本文件
├── app.py                   # 🌐 Streamlit Web 演示
├── demo.py                  # YOLOv8n 最简推理 Demo
├── inference_demo.py        # ★ 完整推理演示脚本（逐行中文注释）
├── batch_inference.py       # ★ 批量图片推理脚本（命令行工具）
├── environment.md           # 📦 环境搭建指南（Python 3.10 + CUDA 12.1）
├── performance_benchmark.md # ⚡ 性能基准测试（5 平台对比）
├── troubleshooting.md       # 🔧 踩坑实录（11个报错+解决方案）
├── issue_analysis.md        # 🔬 课题调研（3个潜在贡献方向）
├── requirements.txt         # 📋 Python 依赖清单
├── .gitignore               # 忽略权重/图片/虚拟环境
├── screenshots/             # 🔥 检测结果截图
│   ├── bus.jpg                # 原始测试图片
│   ├── comparison_bus.jpg     # 输入/输出对比
│   ├── detection_bus.jpg      # 街景检测结果
│   ├── detection_zidane.jpg   # 人物检测结果
│   ├── streamlit_demo.png     # Streamlit 界面截图
│   ├── comparison_streamlit.jpg    # Streamlit 输入/输出对比
│   ├── detection_result_streamlit.jpg  # Streamlit 检测结果
│   ├── sample_street.jpg      # 城市街道测试样本
│   ├── sample_office.jpg      # 室内办公测试样本
│   ├── sample_city.jpg        # 城市全景测试样本
│   └── test_objects.jpg       # 多目标测试样本
├── venv/                    # Python 虚拟环境（gitignore）
├── venv310/                 # Python 3.10 虚拟环境（gitignore）
└── yolov8n.pt               # 预训练权重（gitignore，需手动下载）
```
