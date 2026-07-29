# -*- coding: utf-8 -*-
"""
YOLO-Master 批量推理脚本 (batch_inference.py)
================================================
功能：对文件夹内所有图片进行目标检测，支持：
  1. 命令行参数灵活控制输入/输出/推理参数
  2. 递归遍历子文件夹
  3. 输出带检测框的图片 + JSON 汇总报告
  4. 按类别统计、耗时分析、置信度分布
  5. 支持多种图片格式（jpg / jpeg / png / bmp / webp / tiff）

用法示例：
  # 基础用法：处理 ./images 下所有 jpg，结果保存到 ./output
  python batch_inference.py --input-dir ./images

  # 指定输出目录 & 置信度阈值
  python batch_inference.py --input-dir ./images --output-dir ./results --conf 0.5

  # 递归处理所有子文件夹，只检测 person 和 car
  python batch_inference.py --input-dir ./images --recursive --classes 0 2

  # 使用更大的模型 + 更高输入分辨率
  python batch_inference.py --input-dir ./images --model yolov8m.pt --imgsz 1280

作者：YOLO-Master 犀牛鸟 2025 学习笔记
"""

# ============================================================================
# 第 0 步：导入依赖库
# ============================================================================

import argparse                                                         # 命令行参数解析，让脚本可以通过传参控制行为
import csv                                                              # 写入 CSV 汇总报告
import json                                                             # 写入 JSON 汇总报告
import os                                                               # 文件路径拼接、目录创建、文件存在检查
import glob                                                             # 通配符批量匹配图片文件
import time                                                             # 统计每张图和总体的推理耗时
import sys                                                              # 获取 Python 解释器信息，打印环境摘要
from pathlib import Path                                                # 面向对象的路径操作，比 os.path 更现代、更安全
from datetime import datetime                                           # 给输出文件名打时间戳，避免多次运行互相覆盖

import cv2                                                              # OpenCV：读取图片尺寸，辅助可视化
import torch                                                            # PyTorch：检测 CUDA 可用性，确认推理后端
from ultralytics import YOLO                                            # ultralytics 官方库：一行加载模型并推理


# ============================================================================
# 第 1 步：全局配置 & 常量
# ============================================================================

# 支持的图片后缀列表（YOLO 推理支持的常见格式）
SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif')

# COCO 数据集 80 个类别的中文名映射（用于输出报告时显示中文类别名）
COCO_CLASSES_ZH = {
    0: '人', 1: '自行车', 2: '汽车', 3: '摩托车', 4: '飞机',
    5: '公交车', 6: '火车', 7: '卡车', 8: '船', 9: '交通灯',
    10: '消防栓', 11: '停止标志', 12: '停车计时器', 13: '长椅', 14: '鸟',
    15: '猫', 16: '狗', 17: '马', 18: '羊', 19: '牛',
    20: '大象', 21: '熊', 22: '斑马', 23: '长颈鹿', 24: '背包',
    25: '雨伞', 26: '手提包', 27: '领带', 28: '手提箱', 29: '飞盘',
    30: '滑雪板', 31: '棒球棒', 32: '棒球手套', 33: '滑板', 34: '网球拍',
    35: '水瓶', 36: '酒杯', 37: '杯子', 38: '叉子', 39: '刀',
    40: '勺子', 41: '碗', 42: '香蕉', 43: '苹果', 44: '三明治',
    45: '橙子', 46: '西兰花', 47: '胡萝卜', 48: '热狗', 49: '披萨',
    50: '甜甜圈', 51: '蛋糕', 52: '椅子', 53: '沙发', 54: '盆栽',
    55: '床', 56: '餐桌', 57: '马桶', 58: '电视', 59: '笔记本电脑',
    60: '鼠标', 61: '遥控器', 62: '键盘', 63: '手机', 64: '微波炉',
    65: '烤箱', 66: '吐司机', 67: '水槽', 68: '冰箱', 69: '书',
    70: '钟', 71: '花瓶', 72: '剪刀', 73: '泰迪熊', 74: '吹风机',
    75: '牙刷', 76: '卷纸', 77: '盆栽植物', 78: '床尾凳', 79: '衣架',
}


# ============================================================================
# 第 2 步：命令行参数解析
# ============================================================================

def parse_args():
    """
    解析命令行参数，让脚本可以通过命令行灵活控制所有行为。
    每个参数都有合理的默认值，不传也能直接运行。
    """
    parser = argparse.ArgumentParser(
        description='YOLOv8 批量图片推理 — 对文件夹内所有图片进行目标检测',
        formatter_class=argparse.RawDescriptionHelpFormatter,           # 保留帮助信息中的换行格式
        epilog="""
使用示例:
  python batch_inference.py --input-dir ./images
  python batch_inference.py --input-dir ./images --conf 0.5 --output-dir ./results
  python batch_inference.py --input-dir ./images --recursive --model yolov8m.pt
  python batch_inference.py --input-dir ./images --classes 0 2 --save-txt
        """
    )

    # ---- 路径参数 ----
    parser.add_argument('--input-dir', '-i', type=str, default='./images',
                        help='输入图片文件夹路径（默认: ./images）')
    parser.add_argument('--output-dir', '-o', type=str, default=None,
                        help='输出结果文件夹路径（默认: ./output_batch_<时间戳>）')
    parser.add_argument('--pattern', '-p', type=str, default='*',
                        help='文件名匹配模式，如 "*.jpg" 或 "test_*"（默认: *，匹配所有支持格式）')

    # ---- 模型参数 ----
    parser.add_argument('--model', '-m', type=str, default='yolov8n.pt',
                        help='YOLO 模型权重路径（默认: yolov8n.pt，可选 yolov8s/m/l/x.pt）')
    parser.add_argument('--device', '-d', type=str, default=None,
                        help='推理设备: cpu / 0 / mps（默认: None=自动选择）')

    # ---- 推理参数 ----
    parser.add_argument('--conf', type=float, default=0.25,
                        help='置信度阈值，低于此值的检测框会被过滤（默认: 0.25）')
    parser.add_argument('--iou', type=float, default=0.7,
                        help='NMS 的 IoU 阈值，高于此值的重复框会被移除（默认: 0.7）')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='推理输入尺寸（默认: 640，可选 320/640/1280）')
    parser.add_argument('--classes', type=int, nargs='*', default=None,
                        help='只检测指定的 COCO 类别 ID，如 --classes 0 2 表示只检测人和车（默认: 全部 80 类）')
    parser.add_argument('--half', action='store_true',
                        help='启用 FP16 半精度推理（仅 CUDA 设备有效，速度 ~2x，精度几乎无损）')
    parser.add_argument('--augment', action='store_true',
                        help='启用测试时增强 TTA（Test-Time Augmentation，精度提升但更慢）')

    # ---- 行为开关 ----
    parser.add_argument('--recursive', '-r', action='store_true',
                        help='递归遍历输入目录下的所有子文件夹')
    parser.add_argument('--save-txt', action='store_true',
                        help='为每张图片保存 YOLO 格式的 txt 标签文件')
    parser.add_argument('--no-save-img', action='store_true',
                        help='不保存带检测框的标注图片（只出 JSON 报告）')
    parser.add_argument('--no-report', action='store_true',
                        help='不保存 JSON/CSV 汇总报告')
    parser.add_argument('--show', action='store_true',
                        help='每处理完一张图后弹出窗口显示结果（不推荐批量时使用）')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='静默模式：不打印每张图的详细信息，只输出进度条')

    return parser.parse_args()                                          # 解析 sys.argv 并返回 Namespace 对象


# ============================================================================
# 第 3 步：环境检测
# ============================================================================

def check_environment():
    """
    打印当前运行环境摘要：Python 版本、PyTorch 版本、CUDA 状态、GPU 型号。
    让用户在推理开始前确认环境是否正确。
    """
    print("=" * 60)
    print("🔍 环境检测")
    print("=" * 60)
    print(f"Python 版本:   {sys.version.split()[0]}")
    print(f"PyTorch 版本:  {torch.__version__}")
    print(f"CUDA 可用:     {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU 型号:      {torch.cuda.get_device_name(0)}")
        print(f"GPU 数量:      {torch.cuda.device_count()}")
        print(f"CUDA 版本:     {torch.version.cuda}")
    else:
        print("⚠️  未检测到 GPU，将使用 CPU 推理（速度较慢）")
    print("=" * 60)
    print()


# ============================================================================
# 第 4 步：收集待处理图片列表
# ============================================================================

def collect_images(input_dir, pattern='*', recursive=False):
    """
    遍历输入目录，收集所有符合格式的图片文件路径。

    参数:
        input_dir: 输入文件夹路径
        pattern:   文件名通配符（如 "*.jpg" 或 "test_*"）
        recursive: 是否递归遍历子文件夹

    返回:
        image_paths: 图片绝对路径的列表（已排序）
    """
    input_path = Path(input_dir)                                        # 转为 Path 对象，方便路径操作
    if not input_path.exists():                                         # 检查输入目录是否存在
        raise FileNotFoundError(f"❌ 输入目录不存在: {input_dir}")       # 目录不存在直接报错，中止运行
    if not input_path.is_dir():                                         # 检查是否为目录（不是文件）
        raise NotADirectoryError(f"❌ 输入路径不是目录: {input_dir}")

    image_paths = []                                                    # 存放所有匹配到的图片路径
    seen = set()                                                        # 去重用：避免同一张图片因多个后缀被重复添加

    # 如果用户传了明确的扩展名 pattern（如 "*.jpg"），只用这个 pattern
    # 否则，遍历所有支持的扩展名，分别匹配
    if pattern != '*' and any(pattern.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS):
        search_patterns = [pattern]                                     # 用户指定了具体格式，只搜这个
    else:
        # pattern 是 "*" 或其他不包含扩展名的通配符 → 为每个支持的格式生成搜索模式
        if pattern == '*':
            search_patterns = [f'*{ext}' for ext in SUPPORTED_EXTENSIONS]
        else:
            # 用户传了类似 "img_*" 的模式 → 拼上所有支持的后缀
            search_patterns = [f'{pattern}{ext}' for ext in SUPPORTED_EXTENSIONS]

    for search_pat in search_patterns:                                  # 遍历每种搜索模式
        if recursive:                                                   # 如果需要递归
            # Path.rglob() 递归匹配，**/search_pat
            found = list(input_path.rglob(search_pat))
        else:                                                           # 不需要递归
            # Path.glob() 只匹配当前目录
            found = list(input_path.glob(search_pat))

        for f in found:                                                 # 遍历找到的所有文件
            abs_path = str(f.resolve())                                 # 转为绝对路径字符串
            if abs_path not in seen:                                    # 如果还没添加过
                seen.add(abs_path)                                      # 加入去重集合
                image_paths.append(abs_path)                            # 加入结果列表

    image_paths.sort()                                                  # 按路径排序，保证运行顺序可复现
    return image_paths


# ============================================================================
# 第 5 步：加载模型
# ============================================================================

def load_model(model_path='yolov8n.pt', device=None, half=False):
    """
    加载 YOLOv8 预训练模型。

    参数:
        model_path: 权重文件路径或模型名
        device:     推理设备
        half:       是否启用 FP16 半精度

    返回:
        model: 已加载的 YOLO 模型对象
    """
    print(f"📦 正在加载模型: {model_path}")

    # 检查本地权重文件是否存在（ultralytics 会尝试自动下载，但提前告知用户更友好）
    if not Path(model_path).exists() and not model_path.startswith('yolov8'):
        print(f"⚠️  未找到本地权重文件: {model_path}，将尝试从 ultralytics 下载...")

    model = YOLO(model_path)                                            # ★ 核心 API：加载 YOLO 模型
    if device is not None:                                              # 如果用户指定了设备
        model.to(device)                                                # 手动切换到指定设备

    if half and device != 'cpu':                                        # FP16 半精度（仅非 CPU 设备有效）
        model.model.half()                                              # 将模型参数转换为 float16
        print("⚡ 已启用 FP16 半精度推理")

    print(f"✅ 模型加载完成 → 设备: {model.device}")
    return model


# ============================================================================
# 第 6 步：单张图片推理 & 结果解析
# ============================================================================

def process_single_image(model, image_path, args):
    """
    对单张图片进行目标检测，返回结构化的检测结果。

    参数:
        model:      YOLO 模型对象
        image_path: 图片绝对路径
        args:       命令行参数 Namespace

    返回:
        record: dict，包含图片路径、检测框列表、耗时、错误信息等
    """
    record = {                                                          # 初始化该图片的结果记录
        'image': image_path,                                            # 图片路径
        'filename': os.path.basename(image_path),                       # 纯文件名
        'status': 'ok',                                                 # 处理状态: ok / error / empty
        'num_objects': 0,                                               # 检测到的目标数量
        'inference_time_s': 0.0,                                        # 纯推理耗时（秒）
        'detections': [],                                               # 检测框详情列表
        'error': None,                                                  # 错误信息
    }

    try:
        # ---- 读取图片尺寸（用于报告）----
        img = cv2.imread(image_path)                                    # OpenCV 读取图片获取宽高
        if img is None:                                                 # 如果读不到（文件损坏/格式不支持）
            raise ValueError(f"无法读取图片（文件可能损坏或格式不支持）")
        h, w = img.shape[:2]                                            # shape: (高度, 宽度, 通道数)
        record['width'] = w
        record['height'] = h

        # ---- 核心推理 ----
        t0 = time.time()                                                # 计时开始
        results = model(
            image_path,
            conf=args.conf,                                             # 置信度阈值
            iou=args.iou,                                               # NMS IoU 阈值
            imgsz=args.imgsz,                                           # 输入尺寸
            classes=args.classes,                                       # 类别过滤（None=全部）
            half=args.half,                                             # FP16 半精度
            augment=args.augment,                                       # 测试时增强
            verbose=False,                                              # 关闭 ultralytics 内置打印，避免刷屏
        )
        record['inference_time_s'] = round(time.time() - t0, 4)         # 记录推理耗时（保留 4 位小数）

        # ---- 解析检测结果 ----
        result = results[0]                                             # 取第一个（也是唯一一个）结果
        boxes = result.boxes                                            # Boxes 对象
        if boxes is not None and len(boxes) > 0:                       # 如果有检测框
            record['num_objects'] = len(boxes)                          # 记录目标总数

            for box in boxes:                                           # 遍历每个检测框
                cls_id = int(box.cls[0])                                # 类别 ID（tensor → Python int）
                conf = round(float(box.conf[0]), 4)                     # 置信度（保留 4 位小数）
                xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]      # 边界框坐标 [x1, y1, x2, y2]
                cls_name = result.names[cls_id]                         # COCO 英文类别名
                cls_name_zh = COCO_CLASSES_ZH.get(cls_id, cls_name)     # 中文类别名（查不到就用英文）

                record['detections'].append({                           # 追加到检测列表
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'class_name_zh': cls_name_zh,
                    'confidence': conf,
                    'bbox': xyxy,                                       # [x1, y1, x2, y2]
                    'bbox_width': round(xyxy[2] - xyxy[0], 1),         # 框宽
                    'bbox_height': round(xyxy[3] - xyxy[1], 1),        # 框高
                })
        else:
            record['status'] = 'empty'                                  # 没有检测到目标

        # ---- 保存结果 ----
        if not args.no_save_img:                                        # 如果用户没有禁用图片保存
            # ultralytics 默认保存到 runs/detect/predictN/，这里我们手动保存到自定义目录
            annotated = result.plot()                                   # plot() 在图上绘制检测框，返回 numpy 数组
            out_img_path = os.path.join(args.output_dir, 'images', record['filename'])
            os.makedirs(os.path.dirname(out_img_path), exist_ok=True)   # 确保输出目录存在
            cv2.imwrite(out_img_path, annotated)                        # 写入标注后的图片
            record['output_image'] = out_img_path                       # 记录输出路径

        # ---- 保存 txt 标签 ----
        if args.save_txt and boxes is not None and len(boxes) > 0:     # 需要保存 YOLO 格式标签
            txt_dir = os.path.join(args.output_dir, 'labels')
            os.makedirs(txt_dir, exist_ok=True)
            txt_name = os.path.splitext(record['filename'])[0] + '.txt'
            txt_path = os.path.join(txt_dir, txt_name)
            with open(txt_path, 'w', encoding='utf-8') as f:            # YOLO 格式标签文件
                for det in record['detections']:
                    cls_id = det['class_id']
                    x1, y1, x2, y2 = det['bbox']
                    # YOLO 格式：归一化中心坐标 + 宽高
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    bbox_w = (x2 - x1) / w
                    bbox_h = (y2 - y1) / h
                    f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {bbox_w:.6f} {bbox_h:.6f}\n")
            record['output_label'] = txt_path

    except Exception as e:                                              # 捕获所有异常，不因一张图出错而中断整个批量任务
        record['status'] = 'error'
        record['error'] = str(e)

    return record


# ============================================================================
# 第 7 步：生成汇总报告
# ============================================================================

def generate_report(records, output_dir, total_time_s):
    """
    根据所有图片的检测结果，生成汇总统计报告（JSON + CSV + 终端打印）。

    参数:
        records:      每张图片的处理记录列表
        output_dir:   输出目录
        total_time_s: 整个批量推理的总耗时（秒）
    """
    n_total = len(records)                                              # 总共处理的图片数
    n_ok = sum(1 for r in records if r['status'] == 'ok')              # 成功处理的图片数
    n_empty = sum(1 for r in records if r['status'] == 'empty')        # 未检出目标的图片数
    n_error = sum(1 for r in records if r['status'] == 'error')        # 处理出错的图片数
    total_objects = sum(r['num_objects'] for r in records)              # 检测到的目标总数
    inference_times = [r['inference_time_s'] for r in records if r['status'] != 'error']

    # ---- 按类别统计 ----
    class_counter = {}                                                  # {class_name: count}
    class_confidences = {}                                              # {class_name: [conf1, conf2, ...]}
    for r in records:
        for det in r['detections']:
            cls_name = det['class_name']
            class_counter[cls_name] = class_counter.get(cls_name, 0) + 1
            if cls_name not in class_confidences:
                class_confidences[cls_name] = []
            class_confidences[cls_name].append(det['confidence'])

    # 按检测数量降序排列
    class_ranking = sorted(class_counter.items(), key=lambda x: x[1], reverse=True)

    # ---- 构建汇总数据 ----
    summary = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model': os.path.basename(args.model) if 'args' in dir() else 'yolov8n.pt',
        'total_images': n_total,
        'successful': n_ok,
        'empty': n_empty,
        'error': n_error,
        'total_objects': total_objects,
        'total_time_s': round(total_time_s, 2),
        'avg_time_per_image_s': round(sum(inference_times) / len(inference_times), 4) if inference_times else 0,
        'avg_fps': round(len(inference_times) / sum(inference_times), 2) if inference_times else 0,
        'class_distribution': {k: v for k, v in class_ranking},
        'class_avg_confidence': {
            k: round(sum(v) / len(v), 4) for k, v in class_confidences.items()
        },
        'per_image': records,                                           # 每张图的详细结果
    }

    # ---- 写 JSON 报告 ----
    json_path = os.path.join(output_dir, 'summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)             # ensure_ascii=False 保留中文不转义
    print(f"\n📄 JSON 报告已保存: {json_path}")

    # ---- 写 CSV 报告 ----
    csv_path = os.path.join(output_dir, 'summary.csv')
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:    # utf-8-sig BOM 让 Excel 正确识别中文
        writer = csv.writer(f)
        writer.writerow(['文件名', '状态', '目标数', '推理耗时(s)', '宽度', '高度', '错误信息'])
        for r in records:
            writer.writerow([
                r['filename'], r['status'], r['num_objects'],
                r['inference_time_s'], r.get('width', ''), r.get('height', ''),
                r.get('error', '')
            ])
    print(f"📊 CSV 报告已保存: {csv_path}")

    return summary


# ============================================================================
# 第 8 步：打印汇总报告到终端
# ============================================================================

def print_summary(summary):
    """
    把汇总统计以美观的格式打印到终端。
    """
    print()
    print("=" * 60)
    print("📊 批量推理汇总")
    print("=" * 60)
    print(f"  处理图片:   {summary['total_images']} 张")
    print(f"  成功:       {summary['successful']} 张")
    print(f"  无目标:     {summary['empty']} 张")
    if summary['error'] > 0:
        print(f"  出错:       {summary['error']} 张")
    print(f"  检出目标:   {summary['total_objects']} 个")
    print(f"  总耗时:     {summary['total_time_s']:.1f}s")
    print(f"  平均耗时:   {summary['avg_time_per_image_s']:.3f}s/张")
    print(f"  平均速度:   {summary['avg_fps']:.1f} FPS")
    print("-" * 60)
    print("🏆 检出类别 Top 10:")
    for i, (cls_name, count) in enumerate(summary['class_distribution'].items()):
        if i >= 10:                                                     # 只打印前 10 名
            break
        avg_conf = summary['class_avg_confidence'].get(cls_name, 0)
        zh_name = COCO_CLASSES_ZH.get(
            next((d['class_id'] for r in summary['per_image']
                  for d in r['detections'] if d['class_name'] == cls_name), None),
            ''
        )
        label = f"{cls_name} ({zh_name})" if zh_name else cls_name
        print(f"  {i+1:2d}. {label:<20s} → {count:4d} 个, 平均置信度 {avg_conf:.2%}")
    print("=" * 60)


# ============================================================================
# 第 9 步：主函数
# ============================================================================

def main():
    """主流程：串联参数解析 → 环境检测 → 收集图片 → 批量推理 → 生成报告"""

    global args                                                         # 让 generate_report 可访问 args
    args = parse_args()                                                 # 解析命令行参数

    # ---- 0. 环境检测 ----
    if not args.quiet:
        check_environment()

    # ---- 1. 设置输出目录 ----
    if args.output_dir is None:                                         # 用户未指定输出目录
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')            # 打时间戳避免覆盖之前的输出
        args.output_dir = f'./output_batch_{timestamp}'
    os.makedirs(args.output_dir, exist_ok=True)                         # 创建输出目录（含所有父级）
    print(f"📁 输出目录: {os.path.abspath(args.output_dir)}")

    # ---- 2. 收集待处理图片 ----
    print(f"🔍 正在扫描图片: {args.input_dir}")
    if args.recursive:
        print("   (递归模式: 包含所有子文件夹)")
    image_paths = collect_images(args.input_dir, args.pattern, args.recursive)

    if len(image_paths) == 0:
        print(f"⚠️  在 {args.input_dir} 中未找到匹配的图片文件")
        print(f"   支持的格式: {', '.join(SUPPORTED_EXTENSIONS)}")
        return                                                          # 没有图片，直接退出

    print(f"✅ 找到 {len(image_paths)} 张图片")
    print()

    # ---- 3. 加载模型 ----
    model = load_model(args.model, args.device, args.half)

    # ---- 4. 批量推理 ----
    print("-" * 60)
    print(f"🚀 开始批量推理 (conf={args.conf}, iou={args.iou}, imgsz={args.imgsz})")
    if args.classes:
        print(f"   🎯 类别过滤: 只检测 ID={args.classes}")
    if args.augment:
        print(f"   🔄 已启用测试时增强 (TTA)")
    print("-" * 60)

    records = []                                                        # 存放每张图的处理结果
    t_batch_start = time.time()                                         # 记录批量任务开始时间

    for i, img_path in enumerate(image_paths):                          # 遍历每张图片
        record = process_single_image(model, img_path, args)            # 推理单张图
        records.append(record)                                          # 收集结果

        if not args.quiet:                                              # 非静默模式 → 打印详细信息
            status_icon = {'ok': '✅', 'empty': '⚪', 'error': '❌'}.get(record['status'], '❓')
            n_obj = record['num_objects']
            t_inf = record['inference_time_s']
            filename = record['filename']

            # 如果文件名太长，截断显示（保留前 30 + ... + 后 10 字符）
            display_name = filename if len(filename) <= 45 else filename[:30] + '...' + filename[-10:]

            print(f"  [{i+1:4d}/{len(image_paths)}] {status_icon} "
                  f"{display_name:<45s} "
                  f"{n_obj:3d} 目标  {t_inf:.3f}s")

            if record['status'] == 'error' and not args.quiet:
                print(f"         ⚠️  错误: {record['error']}")

    # ---- 5. 汇总 ----
    total_time_s = time.time() - t_batch_start
    print("-" * 60)
    print(f"⏱️  总耗时: {total_time_s:.1f}s ({len(image_paths)} 张图片)")

    # ---- 6. 生成报告 ----
    if not args.no_report:
        summary = generate_report(records, args.output_dir, total_time_s)
        print_summary(summary)
    else:
        print("ℹ️  已跳过报告生成 (--no-report)")

    # ---- 7. 完成 ----
    print()
    print(f"🎉 批量推理完成！结果保存在: {os.path.abspath(args.output_dir)}")
    if not args.no_save_img:
        print(f"   标注图片 → {os.path.join(args.output_dir, 'images')}")
    if args.save_txt:
        print(f"   标签文件 → {os.path.join(args.output_dir, 'labels')}")


# ============================================================================
# 第 10 步：程序入口
# ============================================================================

if __name__ == "__main__":
    main()
