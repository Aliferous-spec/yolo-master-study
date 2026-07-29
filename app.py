import streamlit as st
from PIL import Image
from ultralytics import YOLO
import numpy as np
import cv2
import tempfile
import os

# ── 页面配置 ──
st.set_page_config(
    page_title="YOLO-Master 目标检测演示",
    page_icon="🎯",
    layout="wide"
)

# ── 标题 ──
st.title("🎯 YOLO-Master 目标检测演示")
st.markdown("**腾讯犀牛鸟 2025 · Aliferous-spec**")
st.markdown("上传一张图片，YOLO-Master 会自动检测图中的物体并标注出来。")
st.divider()

# ── 侧边栏 ──
with st.sidebar:
    st.header("⚙️ 参数设置")
    confidence = st.slider("置信度阈值", 0.1, 1.0, 0.25, 0.05,
                           help="只显示置信度高于此值的检测结果")
    model_choice = st.selectbox("选择模型", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"],
                                help="n=最快, s=均衡, m=最准确")
    st.divider()
    st.markdown("### 📖 关于")
    st.markdown("本项目是 [YOLO-Master](https://github.com/Tencent/YOLO-Master) 的学习演示。")
    st.markdown("作者：[Aliferous-spec](https://github.com/Aliferous-spec)")
    st.markdown("运行环境：CPU 推理模式")

# ── 加载模型 ──
@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

with st.spinner(f"加载模型 {model_choice} 中..."):
    model = load_model(model_choice)

# ── 上传图片 ──
uploaded_file = st.file_uploader(
    "📤 上传图片（支持 JPG、PNG、JPEG）",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # 读取图片
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 原始图片")
        st.image(image, use_container_width=True)

    # 推理
    with st.spinner("🔍 检测中..."):
        results = model(img_array, conf=confidence)
        result = results[0]

        # 绘制检测框
        annotated = result.plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    with col2:
        st.subheader("🎯 检测结果")
        st.image(annotated_rgb, use_container_width=True)

    # ── 检测统计 ──
    st.divider()
    st.subheader("📊 检测统计")

    boxes = result.boxes
    if len(boxes) == 0:
        st.warning("未检测到任何物体，尝试降低置信度阈值。")
    else:
        # 统计各类别数量
        class_counts = {}
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf_val = float(box.conf[0])
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

        # 显示统计卡片
        cols = st.columns(min(len(class_counts), 4))
        for i, (cls_name, count) in enumerate(class_counts.items()):
            with cols[i % 4]:
                st.metric(label=cls_name, value=f"{count} 个")

        st.success(f"✅ 共检测到 **{len(boxes)}** 个目标，涉及 **{len(class_counts)}** 个类别")

        # 详细列表
        with st.expander("📋 查看详细检测结果"):
            st.markdown("| 序号 | 类别 | 置信度 |")
            st.markdown("|------|------|--------|")
            for i, box in enumerate(boxes):
                cls_name = model.names[int(box.cls[0])]
                conf_val = float(box.conf[0])
                st.markdown(f"| {i+1} | {cls_name} | {conf_val:.2%} |")

else:
    # 没有上传图片时显示说明
    st.info("👆 请上传一张图片开始检测")
    st.markdown("""
    ### 使用方法
    1. 在左侧调整置信度阈值和模型大小
    2. 点击上方「Browse files」上传任意图片
    3. 等待检测完成，查看结果

    ### 支持的检测类别
    YOLO 模型支持 80 种常见物体，包括人、车、动物、家具等。
    """)
