# Environment Setup — Python 3.10 + PyTorch 2.x + CUDA

> 从零搭建 YOLO 目标检测开发环境，覆盖 Windows 11 下的完整流程与常见坑。

---

## 为什么升级到 Python 3.10 + PyTorch 2.x

| 对比项 | 旧环境（Python 3.9 + PyTorch 2.0） | 新环境（Python 3.10 + PyTorch 2.x） |
|---|---|---|
| Python 支持周期 | 3.9 已于 2025-10 终止安全维护 | 3.10 安全维护至 2026-10 |
| ultralytics 兼容性 | 最高锁定 8.0.196，8.1+ 有依赖冲突 | 可安装 ultralytics ≥ 8.3，享受最新特性 |
| PyTorch 版本 | 2.0.x，无 `torch.compile` 2.0 加速 | 2.1+ 支持 `torch.compile`、FlashAttention-2 |
| CUDA 选择 | 仅 CUDA 11.8 | CUDA 11.8 / 12.1 / 12.4 均可 |
| torch.compile | 实验性，Windows 支持不完整 | 2.1+ 正式支持，Windows 可用 |
| AMP 混合精度 | 基础支持 | `torch.amp` 统一 API，更稳定 |

---

## 前置检查

### 1. 确认显卡 & 驱动

```powershell
# 查看显卡型号
nvidia-smi
```

输出示例：

```text
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 555.99       Driver Version: 555.99       CUDA Version: 12.5     |
|-------------------------------+----------------------+----------------------+
| GPU  Name            TCC/WDDM | Bus-Id        Disp.A | Volatile Uncorr. ECC |
|   0  NVIDIA GeForce RTX 4060  | 00000000:01:00.0  On |                  N/A |
+-----------------------------------------------------------------------------+
```

关键信息：
- **CUDA Version** — 驱动支持的最高 CUDA 版本，实际安装的 CUDA Toolkit 不能超过此值
- **Driver Version** — 建议 ≥ 525.60（CUDA 12.0 最低要求）

### 2. 确认 Python 版本

```powershell
python --version
# Python 3.10.11 或更高 3.10.x
```

如果尚未安装 Python 3.10：[python.org/downloads](https://www.python.org/downloads/release/python-31011/) 下载 Windows x64 installer，安装时勾选 **"Add Python to PATH"**。

---

## 方案选择：CUDA 11.8 vs CUDA 12.x

| | CUDA 11.8 | CUDA 12.1 / 12.4 |
|---|---|---|
| PyTorch 支持 | 2.0 / 2.1 / 2.2 / 2.3 | 2.1 / 2.2 / 2.3 / 2.4+ |
| 兼容性 | 最广，老卡（GTX 10 系）也能用 | 仅 Compute Capability ≥ 5.0 |
| 新特性 | — | FlashAttention-2、CUDA Graph 增强 |
| 推荐场景 | 兼容优先、多机器统一环境 | 新项目、RTX 30 系及以上 |

> **本项目推荐 CUDA 12.1**（PyTorch 2.3 官方预编译 whl 的默认版本），同时保留 CUDA 11.8 方案供老硬件选择。

---

## CUDA 12.1 + PyTorch 2.3（推荐）

### Step 1：安装 CUDA Toolkit 12.1

从 [NVIDIA CUDA 12.1 Archive](https://developer.nvidia.com/cuda-12-1-0-download-archive) 下载，选择 **Windows → x86_64 → exe (local)**。

安装选项：
- 选择 **自定义（高级）**
- 如果已安装新版显卡驱动，**取消勾选** Driver Components（避免降级驱动）
- 其余组件保持默认

验证安装：

```powershell
nvcc --version
# nvcc: NVIDIA (R) Cuda compiler driver
# Built on Wed_Mar_8_16:19:38_PST_2023
# Cuda compilation tools, release 12.1, V12.1.105
```

### Step 2：安装 cuDNN

1. 访问 [NVIDIA cuDNN Archive](https://developer.nvidia.com/cudnn-archive)（需注册 NVIDIA 账号）
2. 下载 **cuDNN for CUDA 12.x** → cuDNN Library for Windows
3. 解压后将 `bin`、`include`、`lib` 文件夹内容合并到 CUDA Toolkit 安装目录：
   ```powershell
   # 默认安装路径
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\
   ```

### Step 3：创建虚拟环境

```powershell
# 在项目根目录执行
python -m venv venv310
venv310\Scripts\activate

# 确认 Python 版本
python --version  # Python 3.10.x

# 升级 pip
python -m pip install --upgrade pip setuptools wheel
```

### Step 4：安装 PyTorch

```powershell
# PyTorch 2.3.1 + CUDA 12.1
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
```

### Step 5：安装 YOLO 生态

```powershell
# ultralytics（YOLOv8/v9/v10/v11 统一框架）
pip install ultralytics==8.3.107

# 图像处理
pip install opencv-python==4.10.0 matplotlib==3.9.2 pillow==10.4.0

# 模型导出
pip install onnx==1.17.0 onnxruntime-gpu==1.18.0  # GPU 推理

# 可选：TensorRT 推理加速
pip install tensorrt==10.4.0 --index-url https://pypi.nvidia.com

# 可选：开发辅助
pip install ipykernel jupyter notebook
```

### Step 6：验证 GPU 可用

```python
import sys
import torch
import ultralytics

print(f"Python:    {sys.version}")                      # Python 版本号
print(f"PyTorch:   {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version:   {torch.version.cuda}")
print(f"GPU:            {torch.cuda.get_device_name(0)}")
print(f"ultralytics:    {ultralytics.__version__}")

# 快速推理测试
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
results = model('https://ultralytics.com/images/bus.jpg')
print(f"Detection: {len(results[0].boxes)} objects found")
```

预期输出：

```text
Python:    3.10.11
PyTorch:   2.3.1+cu121
CUDA available: True
CUDA version:   12.1
GPU:            NVIDIA GeForce RTX 4060
ultralytics:    8.3.107
Detection: 4 objects found
```

---

## CUDA 11.8 + PyTorch 2.0（备选 — 老硬件兼容）

适用于 GTX 10 系列或需要与旧项目保持一致的场景。

```powershell
# 1. CUDA Toolkit 11.8
# 下载：https://developer.nvidia.com/cuda-11-8-0-download-archive
# cuDNN 8.7.0 for CUDA 11.x

# 2. 虚拟环境
python -m venv venv
venv\Scripts\activate

# 3. PyTorch 2.0.1 + CUDA 11.8
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# 4. ultralytics
pip install ultralytics==8.0.196 opencv-python==4.8.1 matplotlib==3.7.2 onnx==1.14.0
```

---

## 版本兼容性速查表

| Python | PyTorch | CUDA | ultralytics | torchvision | 状态 |
|---|---|---|---|---|---|
| 3.10 | 2.4.0 | 12.4 | ≥ 8.3 | 0.19.0 | 最新 |
| **3.10** | **2.3.1** | **12.1** | **8.3.x** | **0.18.1** | **✅ 推荐** |
| 3.10 | 2.1.2 | 12.1 | 8.1.x – 8.2.x | 0.16.2 | 稳定 |
| 3.9 | 2.0.1 | 11.8 | ≤ 8.0.196 | 0.15.2 | 旧环境（见 README） |

---

## 常见问题

### Q1: `torch.cuda.is_available()` 返回 False

**原因排序**：
1. 安装了 CPU-only 的 PyTorch → 卸载后从 `cu121`/`cu118` 索引重装
2. CUDA Toolkit 版本与 PyTorch 预编译版本不匹配
3. 显卡驱动过旧 → `nvidia-smi` 检查驱动版本

```powershell
# 排查：查看当前 PyTorch 的 CUDA 编译标签
pip show torch | findstr Version
python -c "import torch; print(torch.version.cuda or 'CPU-only build')"
```

### Q2: `nvcc --version` 报错 "不是内部或外部命令"

CUDA Toolkit 安装后需手动将 `bin` 目录加入 PATH：

```powershell
# 添加到当前会话（需替换为你自己的安装路径）
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin;" + $env:PATH
```

### Q3: ultralytics 安装时 `ERROR: No matching distribution`

**原因**：Python 3.10 环境下 ultralytics 最新版要求 PyTorch ≥ 2.1。  
**解决**：先装 PyTorch，再装 ultralytics（按上述顺序）。

### Q4: OpenCV `imshow` 闪退 / 无响应

Windows 下常见，见 README 踩坑记录问题 2。

### Q5: `pip install tensorrt` 失败

TensorRT Python wheel 仅通过 NVIDIA PyPI 索引分发，且需要系统已安装 TensorRT SDK：

```powershell
# 方式 A：从 NVIDIA 官方索引安装
pip install tensorrt --index-url https://pypi.nvidia.com

# 方式 B：下载 .whl 手动安装
# https://developer.nvidia.com/tensorrt/download
```

如仅做训练和 ONNX 导出，TensorRT 非必需，可跳过。

---

## 依赖文件

项目根目录附 `requirements.txt`，可直接一键安装：

```powershell
pip install -r requirements.txt
```

`requirements.txt` 内容参考：

```text
# PyTorch（根据 CUDA 版本二选一）
# --index-url https://download.pytorch.org/whl/cu121
torch==2.3.1
torchvision==0.18.1
torchaudio==2.3.1

# YOLO
ultralytics==8.3.107

# 图像 & 可视化
opencv-python==4.10.0
matplotlib==3.9.2
pillow==10.4.0

# 导出 & 部署
onnx==1.17.0
# onnxruntime-gpu==1.18.0  # 需要时取消注释

# 开发
ipykernel
```

---

## 环境切换

如果同时维护 Python 3.9（旧 README 环境）和 Python 3.10（本文档环境）：

```powershell
# Python 3.9 + CUDA 11.8（旧，兼容老项目）
venv\Scripts\activate

# Python 3.10 + CUDA 12.1（新，推荐）
venv310\Scripts\activate
```

两个 venv 互不干扰，在 `.gitignore` 中均已排除。

---

## 参考链接

- [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)
- [PyTorch 历史版本 Wheel 索引](https://download.pytorch.org/whl/)
- [NVIDIA CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive)
- [NVIDIA cuDNN Archive](https://developer.nvidia.com/cudnn-archive)
- [Ultralytics 官方文档](https://docs.ultralytics.com/)
- [Ultralytics PyPI](https://pypi.org/project/ultralytics/)
