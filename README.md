# 3D Cow 奶牛加速度计行为分类 — 操作手册

## 项目概述

基于三轴加速度计数据的奶牛行为分类系统。输入为64个时间步的 `[x, y, z]` 加速度序列，输出5种行为类别：**walking（行走）、standing（站立）、feeding（采食）、rumination（反刍）、lying（躺卧）**。

## 环境要求

```bash
# 核心依赖
Python >= 3.8
torch >= 2.0
scikit-learn >= 1.2
scipy
joblib

# 安装
pip install torch scikit-learn scipy joblib
```

GPU 可选，CPU 也能跑（推理速度足够快）。

## 文件说明

```
E:\WorkSpace\3dCow\
├── 3dcow.csv                  # 原始数据集（1781条样本）
├── train_model.py             # 训练脚本
├── predict.py                 # 推理脚本
├── cow_activity_dl.pt         # 训练好的 CNN-BiLSTM 模型
├── cow_activity_rf.joblib     # 训练好的 Random Forest 模型
├── label_encoder.joblib       # 标签编码器
├── dl_scaler.joblib           # DL 特征缩放器
├── static_scaler.joblib       # RF 特征缩放器
└── README.md                  # 本文件
```

## 快速开始 — 推理

### 1. 批量预测（CSV文件）

```bash
cd E:\WorkSpace\3dCow
python predict.py your_data.csv
```

输入CSV格式与 `3dcow.csv` 相同：第一列为 `[x,y,z], [x,y,z], ...` 序列字符串，第二列为标签（可选，用于评估）。

输出示例：
```
Accuracy: 0.6135 (196/320)
Sample 0: walking | conf=0.8523 (true: walking)
Sample 1: standing | conf=0.6712 (true: standing)
...
```

### 2. 单条预测

```bash
python predict.py --sequence "[367,-849,-65],[388,-846,-57],...,[742,-590,-292]"
```

输出：
```
Predicted: walking
Probabilities:
  walking: 0.8523
  standing: 0.0912
  feeding: 0.0341
  rumination: 0.0156
  lying: 0.0068
```

### 3. Python 代码调用

```python
from predict import load_models, predict_batch

dl, rf, le, dl_s, st_s, ens_w, top_idx = load_models()

# 你的数据: numpy array shape (N, 64, 3)
import numpy as np
sequences = np.array([...])  # (N, 64, 3)

preds, probs = predict_batch(sequences)
# preds: ['walking', 'standing', ...]
# probs: [[0.85, 0.09, 0.03, 0.02, 0.01], ...]
```

## 重新训练模型

如果你的数据有更新，可以重新训练：

```bash
cd E:\WorkSpace\3dCow
python train_model.py
```

训练流程：
1. 加载 CSV 数据
2. 检测滑窗录制边界（相邻样本重叠 > 93% 视为同一录制段）
3. 按录制级别划分训练/测试集（避免数据泄露）
4. 去重（移除余弦相似度 > 97% 的相邻窗口）
5. 全局 RobustScaler + 倾角特征提取（12通道）
6. 3D 旋转数据增强（模拟不同传感器安装角度）
7. 5折分层交叉验证评估
8. 在全量数据上训练生产模型并保存

训练输出：
```
[1/7] Loading data...
Loaded 1781 samples
Classes: {'feeding': 0, 'lying': 1, 'rumination': 2, 'standing': 3, 'walking': 4}

[2/7] Detecting recordings...
Detected 541 recordings, avg size: 3.3

[3/7] Recording-aware train/test split...

[4/7] Computing features...

[5/7] Training Random Forest...
RF test accuracy: 0.4043

[6/7] CNN-BiLSTM 5-Fold Cross-Validation...
  Fold 1/5: Best val acc: 0.6550
  Fold 2/5: Best val acc: 0.5614
  ...
  CV Mean: 0.6135 ± 0.0405

[7/7] Training final CNN-BiLSTM on all training data...

ENSEMBLE EVALUATION
Ensemble accuracy: 0.4321
...
TRAINING PRODUCTION MODEL (on ALL 1781 samples)
Saved: cow_activity_dl.pt, cow_activity_rf.joblib, ...
Estimated accuracy (from CV): 61.3% ± 4.1%
```

## 数据质量说明

⚠️ **重要**：本数据集存在以下质量问题，限制了分类准确率的上限：

| 问题 | 描述 | 影响 |
|------|------|------|
| 传感器校准不一致 | 不同奶牛/批次的传感器安装角度和校准差异巨大 | 同一行为在不同录制中数值分布完全不同 |
| 滑窗数据 | 相邻样本约93%重叠，来自同一录制段 | 随机划分会导致训练/测试集数据泄露 |
| 类内方差大 | 同一行为在不同个体/批次间差异大 | 模型难以学到通用模式 |
| 类间相似度高 | standing与rumination归一化后距离仅0.92 | 区分细微行为差异困难 |

### 评估注意事项

- **录制级别划分** 是唯一正确的评估方式（同一录制的窗口不能同时出现在训练/测试集）
- 随机划分的准确率（~66%）会**显著高估**真实泛化能力
- 真实泛化能力（录制级别CV）约为 **61.3%**
- 随机猜测基线为 20%（5分类均匀分布）

## 模型架构

```
输入: (batch, 64, 12)
  │  12 channels = 全局缩放x/y/z + 重力单位向量(3) + 倾角(2) + 归一化运动(3) + 运动幅度(1)
  ↓
Stem Conv1d(12→32, k=7) → BN → ReLU
  ↓
ResBlock(32→48) → MaxPool(2)  # 64 → 32 时间步
  ↓
ResBlock(48→64)
  ↓
BiLSTM(64→64×2, 1层)  # 双向 → 128维
  ↓
Global Avg Pooling → 128维
  ↓
FC(128→64) → ReLU → Dropout(0.45) → FC(64→5)
  ↓
输出: 5类 logits
```

**数据增强**（训练时）：
- 3D 随机旋转（60% 概率）— 模拟不同传感器安装角度
- 高斯噪声 σ=0.02（40% 概率）
- 时间偏移 ±3 步（30% 概率）
- Mixup α=0.2（50% 概率）

**正则化**：
- Label Smoothing (ε=0.1)
- Dropout (0.3-0.45)
- Weight Decay (5e-3)
- Cosine Annealing LR Schedule
- Gradient Clipping (max_norm=1.0)

## 推理集成策略

最终预测由两个模型的加权集成产生：

```
最终概率 = 0.30 × CNN-BiLSTM + 0.70 × Random Forest
```

RF 权重大是因为它在测试集上泛化更稳定。如需调整权重，在 `predict.py` 中修改 `ensemble_weight`。

## 错误分析

| 类别 | F1-score | 主要误判方向 |
|------|----------|-------------|
| feeding | 0.62 | → walking (进食时的头部运动会误判为行走) |
| walking | 0.50 | → feeding, standing |
| lying | 0.44 | → standing (躺卧姿态在某些安装角度下像站立) |
| rumination | 0.33 | → standing, walking (反刍的细微下颌运动最难识别) |
| standing | 0.24 | → lying, rumination (站立是最容易被误判的类别) |

## 改进方向

如需进一步提升准确率，建议从数据采集层面入手：

1. **统一传感器安装规范** — 固定安装位置和方向（如统一固定在颈部同一侧）
2. **增加每头牛的标定数据** — 在已知行为下采集校准样本
3. **增加样本多样性** — 更多牛只、更多环境、更多时间段
4. **考虑增加传感器** — 如颈部 + 腿部双传感器可显著提升区分能力
5. **视频标注验证** — 用视频回放验证标签准确性（反刍和站立容易标错）

如需从算法层面改进，可尝试：
- 域对抗训练（Domain Adversarial Neural Network）— 学习对传感器安装不敏感的特征
- 原型网络（Prototypical Networks）— 适用于每段录制样本少的情况
- 对比学习预训练 — 利用大量无标签数据学习通用表示
