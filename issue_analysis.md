# YOLO-Master Issues 深度调研：3 个潜在贡献点分析

> 对 [Tencent/YOLO-Master](https://github.com/Tencent/YOLO-Master) 开源仓库 Issues 区的系统调研，筛选出 3 个具有明确贡献路径的课题，涵盖训练优化、推理加速、架构改进三个方向。

---

## 调研方法

1. 遍历 YOLO-Master 仓库全部 Open Issues（截至 2026-07-20）
2. 按可复现性、任务边界清晰度、潜在收益三个维度评分
3. 对每个候选课题深入阅读 issue 正文、参考资料和关联 PR

---

## 课题一：垂类场景 LoRA 高效微调适配

| 字段 | 内容 |
|---|---|
| **Issue** | [#50](https://github.com/Tencent/YOLO-Master/issues/50) |
| **难度** | 低 |
| **标签** | 2026 犀牛鸟开源人才计划 |
| **提出者** | isLinXu |
| **状态** | Open（已有 PR #135） |

### 任务摘要

在两个差异显著的垂类场景（**VisDrone** 密集航拍 + **brain-tumor** 稀疏医学影像）上，对 YOLO-Master 实施 LoRA 高效微调，探索最佳秩配置与模块选择策略。

### 核心要求

- 创建 `examples/lora_examples/` 下的配置文件，覆盖 `lora_r`、`lora_alpha`、`lora_target_modules` 等关键参数
- **MoE 专项要求**：明确路由层（routing）是否纳入 LoRA 目标模块，给出注释理由
- 对比至少 3 个秩值（r=4, 8, 16），记录 mAP50-95、可训练参数量、训练时间、峰值 GPU 显存
- 训练限制在 20–50 epoch，模拟少样本快速迭代场景
- 撰写 README 指南：最佳秩推荐、模块选择建议、常见踩坑点

### 为什么值得做

1. **入门门槛低** — 不需要修改模型架构或损失函数，纯配置+实验驱动
2. **工程价值高** — LoRA 微调是垂直领域落地最常用的范式，产出的配置可直接复用
3. **覆盖两个极端场景** — 密集小目标 vs 稀疏单一目标，能暴露 LoRA 在不同数据分布下的行为差异
4. **MoE × LoRA 的结合尚无最佳实践** — 路由层是否微调是开放问题，实验结论有一定发表价值

### 潜在难点

- VisDrone 数据集较大（~10K 图片），20 epoch 内收敛需要仔细调学习率
- brain-tumor 是医学灰度图（单通道），YOLO 默认 RGB 输入需做通道适配
- MoE 路由层的 LoRA 注入位置（attention 内 vs 独立 expert router）需要阅读源码确定

---

## 课题二：垂类模型边缘端推理加速与一致性验证

| 字段 | 内容 |
|---|---|
| **Issue** | [#51](https://github.com/Tencent/YOLO-Master/issues/51) |
| **难度** | 中高 |
| **标签** | 2026 犀牛鸟开源人才计划 |
| **提出者** | isLinXu |
| **状态** | Open（已有 PR #97） |

### 任务摘要

将 YOLO-Master-EsMoE-N 训练/微调后导出为至少两种边缘端格式（**ONNX + NCNN** 或 **ONNX + MNN**），完成精度一致性验证与性能基准测试。

### 核心要求

- 在 VisDrone 或 SKU-110K 上完成模型训练/微调
- ONNX 导出 + onnxsim 简化，验证 opset 兼容性
- NCNN 转换（通过 pnnx）并验证参数文件
- **可选 INT8 量化**：校准集不少于 300 张图片
- 实现边缘端推理代码（Python 或 C++），包含：
  - 垂域图像预处理（SKU-110K 高分辨率 Resize + Letterbox；VisDrone 特定长宽比保留）
  - **领域特化 NMS 参数**（如 VisDrone 小目标需要更低 conf 阈值）
- CMake 构建，**至少两个平台**编译运行（Linux x86_64 + ARM64 / Jetson / Windows）
- 精度验证：≥500 张验证图，非量化 < 0.5% mAP 误差，INT8 < 1.0%
- 超差分析：逐层中间输出对比或逐图可视化差异
- 性能基准：延迟（ms/frame）、吞吐量（FPS），跨格式对比

### 为什么值得做

1. **全链路实战** — 从训练→导出→优化→部署→验证，完整经历模型落地的每个环节
2. **MoE 模型边缘部署是前沿课题** — EsMoE 的动态路由在边缘端的推理行为尚无公开 benchmark
3. **NCNN/MNN 生态的 YOLO-Master 支持** — 目前社区主要关注 ONNX，NCNN 的 pnnx 转换路径需要探索
4. **跨平台编译** — 产出可直接复用的 CMake 模板，降低后续贡献者的部署门槛

### 潜在难点

- pnnx 对 MoE 动态路由算子的支持程度未知，可能需要手写 NCNN 自定义层
- INT8 量化对 MoE 专家输出的数值精度影响需要逐专家校准
- SKU-110K 是高分辨率数据集（~2000×2000），预处理 pipeline 设计直接影响推理速度
- 跨平台编译涉及工具链差异（ARM NEON intrinsics、Jetson CUDA 版本等）

---

## 课题三：P2/Stride-4 检测头小目标优化

| 字段 | 内容 |
|---|---|
| **Issue** | [#98](https://github.com/Tencent/YOLO-Master/issues/98) |
| **难度** | 中 |
| **标签** | Analysis |
| **提出者** | skywalker-lt |
| **状态** | Open |

### 任务摘要

在 YOLO-Master 的 FPN/PAN 颈部向下扩展一层 stride-4（P2）检测头，解决标准 P3/P4/P5（stride 8/16/32）架构下 <8px 小目标无法被有效检测的"分辨率地板"问题。

### 核心发现（已有初步实验）

提出者已在 VisDrone 上完成 EsMoE-N-P2 / v0.1-N-P2 的验证实验：

| 模型 | Params | GFLOPs | mAP50 | mAP50-95 |
|---|---|---|---|---|
| EsMoE-N（baseline） | 2.69M | 8.8 | 0.350 | 0.203 |
| **EsMoE-N-P2** | **2.81M** | **12.2** | **0.381 (+0.031)** | **0.225 (+0.022)** |
| v0.1-N（baseline） | 7.52M | 9.9 | 0.344 | 0.201 |
| v0.1-N-P2 | 7.67M | 14.7 | 0.369 (+0.025) | 0.218 (+0.017) |

**关键结论**：
- EsMoE-N-P2 以 **1/3 参数量**（2.8M vs 7.7M）和 **17% 更少 FLOPs**（12.2 vs 14.7），超过 v0.1-N-P2 的 mAP
- 小类别（Pedestrian +0.038, People +0.042, Motor +0.034）收益最大
- **MoE 的参数效率与 P2 的分辨率增益可叠加**——两者解决正交瓶颈

### 待完成的工作

1. **S-Tier 对比**：P2 头的 EsMoE-S 在 VisDrone 上的 mAP 尚未跑，Pareto 前沿未完全绘制
2. **高分辨率训练稳定性**：1280 输入下 P2 头触发 assigner OOM 和 "epoch-2 NaN/router collapse"，需要修复
3. **P2 头配置标准化**：将 P2 变体作为可选 config 合入 `examples/`，提供 runtime-grafted EsMoE-N-P2 生成器
4. **更多小目标数据集验证**：在 COCO-small、DOTA 等数据集上复现增益

### 为什么值得做

1. **已量化的收益** — 不是"可能有效"，而是 +2.2 mAP50-95（VisDrone），直接可复现
2. **理论洞察清晰** — stride 与分辨率互为替代、MoE 与 P2 解决正交瓶颈，有明确的学术叙事
3. **工程改动可控** — 仅扩展 neck/head，不改 backbone，约 +4.8 GFLOPs（Nano），在实时推理范围内
4. **CVPR 2026 论文的已知局限** — 官方论文未包含 P2 变体，补充这块等于填补论文空白
5. **FLOPs 效率碾压 S-Tier** — 12.2 GFLOPs 的 EsMoE-N-P2 比最精简的 YOLO11-S（21.7 GFLOPs）少约 44%，比 YOLO-Master-S（34.7 GFLOPs）少约 65%，而后者仍使用 P3/P4/P5

### 潜在难点

- 1280 分辨率训练不稳定，需要在 assigner 或 router 层面做针对性修复
- Sparse-inference eval 路径在 EsMoE 上会坍缩至 ~0.01 mAP，必须用 `--no-sparse-eval`
- Train/test 分辨率必须严格一致，否则 mAP 显著下降

---

## 优先级建议

| 优先级 | 课题 | 理由 |
|---|---|---|
| 🥇 第一优先 | 课题一（LoRA） | 难度低、周期短（1–2 周）、产出明确（配置+实验表格），适合作为首个 PR 熟悉协作流程 |
| 🥈 第二优先 | 课题三（P2 Head） | 已有 baseline 代码和实验结果，核心工作是复现+补全+标准化，学术价值最高 |
| 🥉 第三优先 | 课题二（边缘推理） | 工程量大（跨平台编译+NCNN 适配+量化校准），但全链路经验最有长期价值 |

---

## 调研时间线

- **2026-06-29**：在 YOLO-Master 提交 [#58](https://github.com/Tencent/YOLO-Master/issues/58) 自我介绍，加入犀牛鸟计划
- **2026-07-14**：提交 [#119](https://github.com/Tencent/YOLO-Master/issues/119) Windows CPU 推理文档需求
- **2026-07-20**：完成 Issues 区系统性调研，筛选出以上 3 个潜在贡献点，记录于本文档

---

> 调研结论：YOLO-Master 的 Issues 区工作组织清晰（犀牛鸟标签体系 + 难度分级 + 认领机制），上述 3 个课题覆盖了**训练效率**（LoRA）、**部署加速**（NCNN/MNN/INT8）、**架构改进**（P2 Head）三个核心方向，可作为 2026 犀牛鸟开源贡献的候选路径。
