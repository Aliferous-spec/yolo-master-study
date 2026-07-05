# -*- coding: utf-8 -*-                                          # 声明文件编码为 UTF-8，支持中文注释和路径
"""
YOLO-Master 推理演示脚本 (inference_demo.py)
==============================================
功能：演示 YOLOv8 模型的多种推理模式，每行附中文注释。
涵盖：
  1. 单张图片推理
  2. 批量图片推理
  3. 视频文件推理
  4. 摄像头实时推理（可选）
  5. 结果可视化与保存
  6. 常用参数调优说明

作者：YOLO-Master 犀牛鸟 2025 学习笔记
"""

# ============================================================================
# 第 0 步：导入依赖库
# ============================================================================

import cv2                                                         # OpenCV：图像读取、预处理、显示、视频流处理
import torch                                                        # PyTorch：检查 CUDA 是否可用，确认推理设备
from ultralytics import YOLO                                       # ultralytics 官方库：一行代码加载 YOLO 模型并推理
import os                                                           # os：拼接文件路径、检查文件是否存在
import glob                                                         # glob：用通配符批量匹配图片文件（如 "*.jpg"）
import time                                                         # time：统计推理耗时，评估模型速度
from pathlib import Path                                            # Path：面向对象的路径操作，比 os.path 更现代

# ============================================================================
# 第 1 步：环境检测 —— 确认 GPU / CPU 状态
# ============================================================================

def check_environment():
    """
    打印当前运行环境信息：PyTorch 版本、CUDA 是否可用、GPU 型号。
    这一步很重要：如果 CUDA 不可用，推理会退回到 CPU，速度慢 10-50 倍。
    """
    print("=" * 60)                                                 # 打印分隔线，让输出更整洁
    print("🔍 环境检测")                                             # 标题：用 emoji 增强可读性
    print("=" * 60)                                                 # 分隔线
    print(f"PyTorch 版本: {torch.__version__}")                     # f-string 格式化输出 PyTorch 版本号
    print(f"CUDA 可用: {torch.cuda.is_available()}")                # 布尔值：True=有 GPU，False=只能用 CPU
    if torch.cuda.is_available():                                   # 如果 CUDA 可用（检测到 NVIDIA 显卡 + CUDA 驱动）
        print(f"GPU 型号: {torch.cuda.get_device_name(0)}")         # 输出 GPU 名称，如 "NVIDIA GeForce RTX 3060"
        print(f"GPU 数量: {torch.cuda.device_count()}")             # 多卡环境下显示可用 GPU 数量
        print(f"当前设备: cuda:0")                                  # 默认使用第 0 号 GPU
    else:                                                           # 如果 CUDA 不可用
        print("⚠️  未检测到 GPU，将使用 CPU 推理（速度较慢）")        # 警告用户推理会很慢
    print("=" * 60)                                                 # 分隔线收尾
    print()                                                         # 空行，让输出更透气

# ============================================================================
# 第 2 步：加载模型
# ============================================================================

def load_model(model_path='yolov8n.pt', device=None):
    """
    加载 YOLOv8 预训练模型。

    参数:
        model_path: 权重文件路径。
                    - 'yolov8n.pt' → nano（最小，~6MB，适合 CPU / 边缘设备）
                    - 'yolov8s.pt' → small（~22MB）
                    - 'yolov8m.pt' → medium（~52MB）
                    - 'yolov8l.pt' → large（~88MB）
                    - 'yolov8x.pt' → xlarge（~136MB，精度最高）
        device:     指定推理设备。
                    - None  → 自动选择（优先 GPU）
                    - 'cpu' → 强制 CPU
                    - 0     → 指定第 0 号 GPU
                    - 'mps' → Apple Silicon Metal 加速（macOS）

    返回:
        model: 加载好的 YOLO 模型对象，可直接调用 model(source) 进行推理。
    """
    print(f"📦 正在加载模型: {model_path}")                          # 提示用户正在加载哪个权重文件
    model = YOLO(model_path)                                        # 核心 API！YOLO() 构造函数会自动下载/加载权重
    if device is not None:                                          # 如果用户手动指定了设备（如 device='cpu' 或 device=0）
        model.to(device)                                            # 将模型参数移动到指定设备上
    print(f"✅ 模型加载完成，设备: {model.device}")                   # 确认模型已就绪，并打印当前使用的设备
    return model                                                    # 返回模型对象，供后续推理使用

# ============================================================================
# 第 3 步：单张图片推理 —— 最基础用法
# ============================================================================

def inference_single_image(model, image_path, save=True, show=False):
    """
    对单张图片进行目标检测。

    参数:
        model:      YOLO 模型对象
        image_path: 图片路径（支持本地路径、URL、PIL Image、numpy array）
        save:       是否保存结果图片
        show:       是否弹出窗口显示结果

    返回:
        results: ultralytics 的 Results 对象列表，包含检测框、类别、置信度等
    """
    print(f"🖼️  推理单张图片: {image_path}")                         # 告诉用户正在处理哪张图片

    t_start = time.time()                                           # 记录推理开始时间（用于统计 FPS）

    # ---------- 核心：一行推理 ----------
    results = model(image_path)                                     # ★ 把图片传给模型，返回 Results 对象列表
    # model() 内部自动完成了：图像预处理 → 前向传播 → 后处理(NMS) → 返回结构化结果

    t_infer = time.time() - t_start                                 # 计算推理耗时 = 结束时间 - 开始时间
    print(f"⏱️  推理耗时: {t_infer:.3f}s")                           # 打印耗时，保留 3 位小数

    # ---------- 解析结果 ----------
    result = results[0]                                             # 因为只传了一张图，取第一个（也是唯一一个）结果
    boxes = result.boxes                                            # boxes 属性：所有检测到的目标框
    if boxes is not None:                                           # 如果检测到了目标（boxes 不为空）
        print(f"📊 检测到 {len(boxes)} 个目标:")                     # 打印检测到的目标总数
        for i, box in enumerate(boxes):                             # 遍历每一个检测框
            cls_id = int(box.cls[0])                                # box.cls 是类别 ID 的 tensor，转成 Python int
            cls_name = result.names[cls_id]                         # result.names 是 ID → 类别名的字典，如 {0: 'person', ...}
            conf = float(box.conf[0])                               # box.conf 是置信度 tensor，转成 float
            xyxy = box.xyxy[0].tolist()                             # box.xyxy 是 [x1, y1, x2, y2] 坐标，转成 Python 列表
            # 打印每个检测框的详细信息
            print(f"  [{i+1}] {cls_name} | 置信度: {conf:.2f} | "
                  f"坐标: ({xyxy[0]:.0f}, {xyxy[1]:.0f}) → ({xyxy[2]:.0f}, {xyxy[3]:.0f})")
    else:                                                           # 如果 boxes 为 None（一张图都没检测到东西）
        print("⚠️  未检测到任何目标")                                  # 提示用户这张图是空的

    # ---------- 可视化 ----------
    if save:                                                        # 如果要求保存结果
        save_dir = "runs/inference"                                 # 设置保存目录（ultralytics 默认命名规则）
        result.save(filename=os.path.basename(image_path))          # 保存带检测框的图片，文件名与原始图片一致
        print(f"💾 结果已保存到 runs/detect/predict/")               # 告诉用户保存位置

    if show:                                                        # 如果要求弹窗显示结果
        result.show()                                               # 调用 OpenCV imshow 显示检测结果图片

    return results                                                  # 返回完整结果列表，方便后续进一步处理

# ============================================================================
# 第 4 步：批量图片推理 —— 一次处理多张图
# ============================================================================

def inference_batch_images(model, image_dir, pattern="*.jpg"):
    """
    批量处理一个文件夹里的所有图片。

    参数:
        model:      YOLO 模型对象
        image_dir:  图片文件夹路径
        pattern:    文件匹配模式，默认 "*.jpg"，也可用 "*.png" 或 "*.*"
    """
    # glob.glob 用通配符找所有匹配的图片文件
    image_files = glob.glob(os.path.join(image_dir, pattern))       # 拼接路径 + 通配符，得到匹配文件列表
    if len(image_files) == 0:                                       # 如果没找到任何文件
        print(f"⚠️  在 {image_dir} 中未找到 {pattern} 文件")          # 提示用户检查路径和匹配模式
        return                                                      # 直接返回，不继续执行

    print(f"📁 批量推理：共 {len(image_files)} 张图片")               # 告知用户发现了多少张图片
    print("-" * 60)                                                 # 分隔线

    total_time = 0                                                  # 累计总推理时间（用于算平均速度）
    total_objects = 0                                               # 累计检测到的目标总数（用于统计）

    for i, img_path in enumerate(image_files):                     # 遍历每张图片，i 是索引，img_path 是完整路径
        t_start = time.time()                                       # 记录这张图的推理开始时间

        results = model(img_path)                                   # ★ 核心推理（与单张完全一样）

        t_elapsed = time.time() - t_start                            # 这张图的推理耗时
        total_time += t_elapsed                                     # 累加到总时间
        n_objects = len(results[0].boxes) if results[0].boxes else 0 # 这张图检测到的目标数量（boxes 可能为 None）
        total_objects += n_objects                                 # 累加到总目标数

        filename = os.path.basename(img_path)                       # 只取文件名（去掉目录前缀），输出更清爽
        print(f"[{i+1}/{len(image_files)}] {filename} → "
              f"{n_objects} 个目标, {t_elapsed:.3f}s")               # 每张图的进度 + 检测结果 + 耗时

    # ---------- 汇总统计 ----------
    avg_time = total_time / len(image_files)                        # 计算平均每张图片的推理时间
    print("-" * 60)
    print(f"📊 汇总: {len(image_files)} 张图片, "
          f"共 {total_objects} 个目标, "
          f"平均耗时 {avg_time:.3f}s/张, "
          f"约 {1/avg_time:.1f} FPS")                                # FPS = 每秒处理多少张图片

# ============================================================================
# 第 5 步：视频文件推理 —— 逐帧检测
# ============================================================================

def inference_video(model, video_path, save=True, show_fps=True):
    """
    对视频文件逐帧进行目标检测。

    参数:
        model:     YOLO 模型对象
        video_path: 视频文件路径（支持 mp4 / avi / mov 等常见格式）
        save:      是否导出带检测框的新视频
        show_fps:  是否在输出的视频上叠加 FPS 文字
    """
    print(f"🎬 视频推理: {video_path}")                               # 告诉用户正在处理的视频

    # ultralytics 一行搞定视频推理！
    # stream=True 表示逐帧流式处理（不会一次性把整个视频加载到内存）
    results = model(video_path, stream=True)                        # ★ stream=True 是关键参数：返回生成器，按需读取每一帧

    # 如果要求保存，用 VideoWriter 写视频
    writer = None                                                   # 先置为 None，后面按需创建
    if save:
        cap = cv2.VideoCapture(video_path)                          # 用 OpenCV 打开视频，获取视频属性（帧率、宽高）
        fps = int(cap.get(cv2.CAP_PROP_FPS))                        # 读取视频原始帧率（FPS）
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))              # 读取视频宽度（像素）
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))            # 读取视频高度（像素）
        cap.release()                                               # 读取完属性后释放资源

        # 生成输出文件名：原文件名 + _result + 原扩展名
        out_name = os.path.splitext(video_path)[0] + "_result.mp4"  # 如 "demo.mp4" → "demo_result.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')                    # fourcc 编码器：mp4v = MPEG-4 编码
        writer = cv2.VideoWriter(out_name, fourcc, fps, (width, height))  # 创建 VideoWriter 对象
        print(f"📹 输出视频: {out_name}")                             # 告知用户输出路径

    frame_count = 0                                                 # 帧计数器
    t_start_all = time.time()                                       # 全局开始时间

    for result in results:                                          # 遍历每一帧的检测结果（stream=True 模式下是惰性求值）
        frame_count += 1                                            # 帧计数器 +1

        if writer is not None:                                      # 如果启用了视频保存
            annotated_frame = result.plot()                         # plot() 方法：在原始帧上绘制检测框和标签，得到 numpy 数组
            writer.write(annotated_frame)                           # 把标注后的帧写入输出视频

        # 每处理 30 帧打印一次进度（避免刷屏）
        if frame_count % 30 == 0:                                   # 取模运算：frame_count 是 30 的整数倍时打印
            elapsed = time.time() - t_start_all                     # 已消耗的总时间
            print(f"  已处理 {frame_count} 帧, "
                  f"耗时 {elapsed:.1f}s, "
                  f"当前速度约 {frame_count/elapsed:.1f} FPS")       # 实时 FPS = 已处理帧数 / 已耗时

    # ---------- 收尾 ----------
    total_time = time.time() - t_start_all                           # 总处理时间
    print(f"✅ 视频推理完成: {frame_count} 帧, "
          f"总耗时 {total_time:.1f}s, "
          f"平均 {frame_count/total_time:.1f} FPS")                  # 最终平均 FPS

    if writer is not None:                                          # 如果创建了 VideoWriter
        writer.release()                                            # 释放 VideoWriter 资源（保证视频文件正确写入磁盘）
        print(f"💾 视频已保存到 {out_name}")                          # 确认保存

# ============================================================================
# 第 6 步：推理参数详解 —— 如何调参获得更好的检测效果
# ============================================================================

def inference_with_params(model, image_path):
    """
    演示 YOLO 推理时常用的参数及其含义。
    理解这些参数对实际部署至关重要！
    """
    print("🔧 参数调优演示")                                         # 标题
    print("-" * 60)

    # ---------- 参数 1: conf (confidence threshold) ----------
    # 置信度阈值：模型只保留置信度 > conf 的检测框
    # 调低 → 更多框（可能包含误检）；调高 → 更少框（可能漏检）
    print("1️⃣  置信度阈值 (conf):")
    print("   - 默认 0.25：保留置信度 ≥ 25% 的框")
    print("   - 调高到 0.5：过滤掉不确定的框，减少误检")
    print("   - 调低到 0.1：保留更多框，适合召回率优先的场景")

    results_default = model(image_path)                             # 默认 conf=0.25
    results_strict = model(image_path, conf=0.5)                    # 严格模式：只保留高置信度的框
    results_loose = model(image_path, conf=0.05)                    # 宽松模式：几乎保留所有可能的框

    n_default = len(results_default[0].boxes) if results_default[0].boxes else 0
    n_strict = len(results_strict[0].boxes) if results_strict[0].boxes else 0
    n_loose = len(results_loose[0].boxes) if results_loose[0].boxes else 0

    print(f"   conf=0.25 → {n_default} 个框 (默认)")
    print(f"   conf=0.50 → {n_strict} 个框 (严格)")
    print(f"   conf=0.05 → {n_loose} 个框 (宽松)")
    print()

    # ---------- 参数 2: iou (IoU threshold for NMS) ----------
    # IoU 阈值：非极大值抑制 (NMS) 的合并阈值
    # 两个检测框的 IoU > iou 时，保留置信度高的，删除另一个
    # 调低 → 删更多（框更少，重叠更少）；调高 → 删更少（框更多，可能重叠）
    print("2️⃣  NMS IoU 阈值 (iou):")
    print("   - 默认 0.7：IoU ≥ 0.7 的重复框会被移除")
    print("   - 调高到 0.9：几乎不移除，适合密集场景（如人群）")
    print("   - 调低到 0.3：激进去重，每个目标只保留一个框")

    results_nms_high = model(image_path, iou=0.9)                   # 高 IoU 阈值→保留更多框
    n_nms_high = len(results_nms_high[0].boxes) if results_nms_high[0].boxes else 0
    print(f"   iou=0.7 → {n_default} 个框 (默认 NMS)")
    print(f"   iou=0.9 → {n_nms_high} 个框 (宽松 NMS)")
    print()

    # ---------- 参数 3: imgsz (input image size) ----------
    # 输入尺寸：推理前图片会被缩放到这个尺寸
    # 更大的尺寸 → 更多细节（小目标检测更好）→ 更慢
    # 更小的尺寸 → 更快 → 可能漏掉小目标
    print("3️⃣  输入尺寸 (imgsz):")
    print("   - 默认 640：640×640，速度和精度的平衡点")
    print("   - 320：更快但精度下降，适合大目标 / 实时场景")
    print("   - 1280：精度更高但更慢，适合小目标检测")
    print()

    # ---------- 参数 4: device ----------
    print("4️⃣  推理设备 (device):")
    print("   - device=0    → 使用第 0 号 GPU")
    print("   - device='cpu' → 强制 CPU 推理")
    print("   - device=None → 自动选择（优先 GPU）")
    print()

    # ---------- 参数 5: classes (filter by class) ----------
    print("5️⃣  类别过滤 (classes):")
    print("   - classes=0   → 只检测 person（人）")
    print("   - classes=[0,2] → 只检测 person 和 car")
    print("   - classes=None → 检测所有 80 类 COCO 目标")
    results_filtered = model(image_path, classes=0)                 # 只检测 person 类别（COCO 中 ID=0）
    n_filtered = len(results_filtered[0].boxes) if results_filtered[0].boxes else 0
    print(f"   全部类别 → {n_default} 个框")
    print(f"   只检测 person → {n_filtered} 个框")
    print()

    # ---------- 参数 6: half (FP16 半精度) ----------
    print("6️⃣  半精度推理 (half):")
    print("   - half=True  → FP16 推理，速度快 ~2x，显存减半，精度几乎无损")
    print("   - half=False → FP32 推理（默认），精度最高")
    print("   - ⚠️ 仅支持 CUDA 设备，CPU 上无效")
    print()

    return results_default                                          # 返回默认参数下的结果

# ============================================================================
# 第 7 步：导出模型为 ONNX —— 为部署做准备
# ============================================================================

def export_to_onnx(model, output_path="yolov8n.onnx"):
    """
    将 PyTorch 模型导出为 ONNX 格式，方便部署到：
      - TensorRT（NVIDIA GPU 推理加速）
      - ONNX Runtime（跨平台推理引擎）
      - OpenVINO（Intel 平台）
      - 移动端 / Web 端

    参数:
        model:      YOLO 模型对象
        output_path: 导出的 .onnx 文件路径
    """
    print(f"📤 导出 ONNX 模型: {output_path}")
    success = model.export(format="onnx")                           # ★ ultralytics 一行导出！支持 onnx/tensorrt/openvino/coreml 等
    if success:                                                     # 导出成功返回 True
        print(f"✅ ONNX 模型已导出: {Path(output_path).absolute()}") # 打印导出文件的绝对路径
    else:
        print("❌ ONNX 导出失败，请检查依赖: pip install onnx onnxruntime")
    return success

# ============================================================================
# 第 8 步：主函数 —— 把上述所有功能串起来
# ============================================================================

def main():
    """主函数：按顺序演示推理的各个功能。"""

    # --- 0. 检查环境 ---
    check_environment()                                             # 先看看 GPU 是否可用，心中有底

    # --- 1. 加载模型 ---
    # 换成 'yolov8s.pt' / 'yolov8m.pt' 能获得更高精度，但速度更慢
    model = load_model('yolov8n.pt')                                # 加载 nano 版本，6MB，速度最快

    # --- 2. 准备测试图片 ---
    # 优先使用本地 bus.jpg，如果没有就用 ultralytics 官方示例图片 URL
    test_image = "bus.jpg"                                          # 本地测试图片（已放在项目根目录）
    if not os.path.exists(test_image):                              # 如果本地文件不存在
        test_image = "https://ultralytics.com/images/bus.jpg"       # 改用网络图片（ultralytics 官方示例）
        print(f"⚠️  本地图片不存在，使用在线示例: {test_image}")

    # --- 3. 单张图片推理 ---
    print("\n" + "=" * 60)                                          # 大分隔线，区分不同模块
    print("📷 模块 1: 单张图片推理")
    print("=" * 60)
    inference_single_image(model, test_image, save=True, show=False) # 推理单张图，保存结果，不弹窗

    # --- 4. 参数调优演示 ---
    print("\n" + "=" * 60)
    print("🔧 模块 2: 推理参数调优")
    print("=" * 60)
    inference_with_params(model, test_image)                        # 展示 conf/iou/imgsz/classes 等参数效果

    # --- 5. 批量推理演示 ---
    print("\n" + "=" * 60)
    print("📁 模块 3: 批量图片推理")
    print("=" * 60)
    # 找一个有图片的目录进行批量推理
    test_dir = "."                                                  # 当前目录（项目根目录）
    jpg_files = glob.glob("*.jpg")                                  # 看看当前目录有没有 jpg 文件
    if len(jpg_files) >= 2:                                         # 如果是够 2 张图片（至少有一张 bus.jpg）
        inference_batch_images(model, test_dir, "*.jpg")            # 批量推理当前目录下所有 jpg
    else:                                                           # 图片不够
        print("⚠️  当前目录 jpg 图片不足 2 张，跳过批量推理演示")     # 跳过这一步

    # --- 6. ONNX 导出演示 ---
    print("\n" + "=" * 60)
    print("📤 模块 4: ONNX 模型导出")
    print("=" * 60)
    # 导出模型为 ONNX 格式，方便后续 TensorRT / ONNX Runtime 部署
    export_to_onnx(model, "yolov8n.onnx")

    # --- 结束 ---
    print("\n" + "=" * 60)
    print("🎉 所有推理演示完成！")
    print("=" * 60)
    print()
    print("📚 下一步学习建议：")
    print("   1. 试着自己换一张图片跑跑看")
    print("   2. 把 model 从 yolov8n.pt 换成 yolov8s.pt，观察精度变化")
    print("   3. 调 conf / iou 参数，感受检测框数量的变化")
    print("   4. 用导出的 ONNX 模型 + onnxruntime 做一次推理")
    print("   5. 写一个摄像头实时推理的脚本（参考 inference_video，把 video_path 换成 0）")
    print()

# ============================================================================
# 第 9 步：程序入口
# ============================================================================

if __name__ == "__main__":                                          # Python 标准写法：只有直接运行此文件时才执行 main()
    # 如果直接执行 python inference_demo.py → 运行所有演示
    # 如果被 import inference_demo → 只导入函数，不自动运行
    main()                                                          # 调用主函数
