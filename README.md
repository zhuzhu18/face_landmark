# face_landmark — 人脸关键点检测与属性预测（离职交接文档）

> 本文档为项目交接文档，最后更新：2026-12。请接手同学**务必先通读「8. 已知问题与注意事项」**，里面有若干容易踩的坑。

## 1. 项目概述

轻量级人脸分析模型，单一 backbone（BlazeFace 结构）同时输出 6 路结果：

| 输出头 | 维度 | 含义 | 激活函数 |
|---|---|---|---|
| `landmarks` | 336 (=168×2) | 168 个人脸关键点，归一化坐标 (x,y) | 无（tanh 范围外不裁剪，训练时直接回归） |
| `pose` | 3 | 头部姿态 pitch / yaw / roll（度） | 无 |
| `visibility` | 106 | 每个关键点的可见性（0~1） | sigmoid |
| `confidence` | 1 | 是否人脸（用于过滤误检/遮挡） | sigmoid |
| `gender` | 1 | 性别（0/1） | sigmoid |
| `expression` | 3 | 表情三分类 logits | 无（配合 softmax + MultiClassFocalLoss） |

- 输入：192×192 RGB，归一化到 [-1,1]（mean=std=127.5）
- 模型大小：约 1.7MB（pth），适合端侧部署（已验证 ONNX / MNN 导出）
- 最终产线模型：`experiments/face_gender/models/net_200000.pth`（训练链的最后一环，见下）

## 2. 代码结构

```
face_landmark/
├── archs/
│   ├── blaze_util.py        # BlazeBlock（深度可分离卷积 + pooling shortcut）
│   ├── blazev2_arch.py      # BlazeFace 主网络：backbone + 6 个输出头
│   └── arch_util.py
├── data/
│   ├── face_landmarks_dataset.py      # 通用 CSV 标注数据集（曾用于 pose/visibility 训练）
│   ├── weighted_landmarks_dataset.py  # 带姿态加权的关键点数据集（关键点训练主力）
│   ├── face_confidence_dataset.py     # 置信度（file_name,confidence_score）
│   ├── face_gender_dataset.py         # 性别（file_name,Gender）
│   ├── face_expression_dataset.py     # 表情（file_name,expression）
│   ├── transforms.py / data_util.py / data_sampler.py / prefetch_dataloader.py
├── losses/
│   ├── wing_loss.py             # WingLoss（关键点/姿态）
│   ├── wing_with_weight_loss.py # WingWeightLoss（按姿态加权的 WingLoss）
│   ├── visibility_loss.py       # FocalLoss（二分类，用于 visibility/confidence/gender）
│   └── multiclass_loss.py       # MultiClassFocalLoss（表情三分类，logits 版）
├── models/
│   ├── face_landmark_model.py   # FaceLandmarkModel：训练循环、按需挂 loss、存/取权重
│   ├── base_model.py            # 优化器/调度器/EMA/断点续训等基础设施
│   └── lr_scheduler.py
├── utils/                       # registry（注册机制）、options（yml 解析）、logger 等
└── options/                     # 所有训练配置（yml）
train.py                 # 通用训练入口（landmark/pose/visibility/confidence/gender）
train_expression.py      # 表情专用入口：含三类别平衡下采样
train.sh                 # torch.distributed.launch 2 卡启动脚本
scripts/
├── demo.py              # 关键点+姿态+可见性可视化（dlib 人脸检测）
├── demo_pose.py         # 同上（带姿态显示）
├── demo_visibility.py   # 旧版（240 点模型，landmark_dim=480）
└── export.py            # 导出 ONNX（6 输出）；MNN 用 mnnconvert 再转
```

注册机制：所有 arch / dataset / loss / model 都通过 `face_landmark/utils/registry.py` 的装饰器注册，yml 里 `type:` 字符串直接索引到类。新增组件记得在对应包的 `__init__.py` 里 import，否则不会注册。

## 3. 模型结构要点

`face_landmark/archs/blazev2_arch.py`：

- backbone：5 组 BlazeBlock（`num_blocks=[3,3,3,3,2]`，`strides=[2,2,2,2,1]`，`expansions=[2,2,2,1,1]`），通道 16→32
- 每个头 = 若干 BlazeBlock + 1×1 conv + 3×3 conv 到目标维度
- **`set_grad()`（第 72 行）与 `train()`（第 79 行）实现了"冻结除某头外全部参数"**：当前写死为 `gender`（最后一次训练的是性别头）。**训练其他头前必须修改这两处的 'gender' 字符串**，详见第 8 节

## 4. 训练体系（重点）

### 4.1 分阶段训练链

本项目采用**逐头渐进训练**：从关键点主干开始，每个阶段加载上一阶段的权重（`path.pretrain_network`），冻结 backbone 与已训好的头，只训练新的头。完整链条（按时间顺序）：

```
train_face_landmarks (240点, train.yml)
  └→ train_face_pose (姿态, train_pose.yml)
       └→ train_landmarks_with_weight (240点加权, train_landmark_with_weight.yml)
            ├→ landmark198_with_weight   ← 198 点变体
            ├→ landmark272_with_weight   ← 272 点变体（mediapipe_eye_ext）
            ├→ landmark312_with_weight   ← 312 点变体（landmark_lips）
            └→ landmark168_with_weight   ← 168 点变体（face_168_landmark）
                 └→ face_visibility106   (可见性, train_visibility.yml)
                      └→ face_pose106    (106点姿态精调, train_pose.yml 复用改名)
                           └→ face_confidence106 (置信度, train_confidence.yml, 含 no_face 负样本)
                                └→ face_expression (表情, train_expression.yml + train_expression.py)
                                     └→ face_gender (性别, train_gender.yml)  ← 最终模型
```

### 4.2 各阶段配置对照表

| 实验 name | 配置文件 | Dataset | Loss | landmark_dim | 说明 |
|---|---|---|---|---|---|
| train_face_landmarks | train.yml | FaceLandmarksDataset | WingLoss | 480 | 最初 240 点训练（旧） |
| train_face_pose | train_pose.yml | FaceLandmarksDataset | WingLoss(pose) | 336 | 姿态头（早期） |
| train_landmarks_with_weight | train_landmark_with_weight.yml | WeightedLandmarksDataset | WingWeightLoss | 480 | 姿态加权 240 点 |
| landmark168_with_weight | landmark168_with_weight.yml | 同上 | 同上 | 336 | 168 点 |
| landmark198_with_weight | landmark198_with_weight.yml | 同上 | 同上 | 396 | 198 点 |
| landmark272_with_weight | landmark272_with_weight.yml | 同上 | 同上 | 544 | 272 点 |
| landmark312_with_weight | landmark312_with_weight.yml | 同上 | 同上 | 624 | 312 点 |
| face_visibility106 | train_visibility.yml | FaceLandmarksDataset | FocalLoss | 336 | 可见性头 |
| face_pose106 | train_pose.yml | FaceLandmarksDataset | WingLoss | 336 | 姿态头精调 |
| face_confidence106 | train_confidence.yml | FaceConfidenceDataset | FocalLoss | 336 | 置信度头 |
| face_expression | train_expression.yml | FaceExpressionDataset | MultiClassFocalLoss | 336 | 表情头 |
| face_gender | train_gender.yml | FaceGenderDataset | FocalLoss | 336 | 性别头，**最终模型** |

- 所有阶段统一：AdamW (lr 5e-4~1e-3, wd 1e-5) + CosineAnnealingLR，total_iter 200000，batch 64×2 卡
- 每阶段耗时约 3~4 小时（2×V100-32GB）
- 检查点每 2500 iter 存一次于 `experiments/<name>/models/net_*.pth`，另有 `net_latest.pth`；断点状态在 `experiments/<name>/training_states/`，`--auto_resume` 自动续训

### 4.3 关键点变体说明

168/198/272/312 点是同一模型在不同标注密度下的变体，区别只在 `landmark_dir` 指向的标注数据和 `landmark_dim`。它们是**平行的实验分支**（都从 train_landmarks_with_weight 初始化），不是串行关系。产线用的是 168 点（`landmark_dim=336`）。

### 4.4 表情类别平衡（train_expression.py）

表情三分类样本极不均衡（celeb 上 0 类 46578 / 1 类 45896 / 2 类仅 290，另有嘟嘴专集 pouted 2520 张全为 2 类）。`train_expression.py` 在合并数据集后把 0/1 类随机下采样到与 2 类等量再训练。**这是它独立于 train.py 存在的原因**。

## 5. 数据集说明

数据在训练机上，**不在 git 仓库内**（`.gitignore` 已排除所有权重）。

### 5.1 图片与标注根目录

```
/workspace/users/zzh/dataset/data2/          # 图片 + 属性 csv + 姿态/可见性标注
  ├── celeb/  custom/  train/  xhs1/          # 常规人脸
  ├── masked_faces/  zhedang_face/            # 口罩/遮挡
  ├── data3/maskface_0126/  data3/sideface_0126/
  ├── no_face/                                # 负样本（无人脸，训 confidence 用）
  └── pouted/                                 # 嘟嘴表情专集
/workspace/users/zzh/dataset/face_168_landmark/<name>/mediapipe_ext_out/   # 168 点标注
/workspace/users/zzh/dataset/mediapipe_eye_ext/<name>/mediapipe_ext_out/   # 272 点标注
/workspace/users/zzh/dataset/landmark_lips/<name>/mediapipe_ext_out/       # 312 点标注
/data/users/zzh/dataset/landmark_mediapipe_dlib/<name>/sensetime_ext_out/  # 198 点标注（旧盘路径）
```

### 5.2 标注格式（全部为 CSV，逐图一个文件）

| 类型 | 文件名模式 | 内容格式 |
|---|---|---|
| 关键点 | `combined_000001.csv`（celeb/train/xhs1）或 `combined_out_*.csv`（其余） | `point_index,x,y`，归一化 0~1 坐标，行数=点数 |
| 姿态 | `sensetime_pose_*.csv` 或 `sensetime_pose_out_*.csv`（masked 系） | `property,value`，pitch/yaw/roll 三行，单位度 |
| 可见性 | `sensetime_visibility_out_*.csv` | `point_index,value`，0/1 |
| 性别 | `face_attribute_discretization.csv`（每图集合一个总表） | `file_name,Gender`，0/1 |
| 表情 | `face_expression.csv` | `file_name,expression`，0/1/2（2=嘟嘴类） |
| 置信度 | `face_confidence.csv` | `filename,confidence_score`，正样本 1、负样本 0 |

**文件名前缀映射是硬编码在 Dataset 里的**（`weighted_landmarks_dataset.py` 第 32-44 行按 `opt['name']` 决定去哪个前缀）。新增数据集名称时需要同步改这里的分支，否则匹配不到标注。

### 5.3 姿态加权逻辑

`weighted_landmarks_dataset.py` 第 70 行：

```python
weight = 1 + 4 * (|pitch| + |yaw|) / 90
```

大姿态（侧脸/低头抬头）样本的 WingLoss 权重最高放大 5 倍，配合 `WingWeightLoss`（`loss * weight` 后取均值）。

## 6. 环境与运行

### 6.1 环境

- conda 环境：`/data/env/anaconda3/envs/zzh`（Python 3.8.16）
- 主要依赖：torch 2.4.1+cu118、torchvision 0.19.1、opencv 4.8.1、pandas 2.0.3、onnx 1.16、MNN 3.2.5（含 `mnnconvert`/`mnnquant` 命令行）
- 硬件：2× Tesla V100-PCIE-32GB
- 注意：该环境里 **dlib 因 GLIBC_2.29 缺失无法 import**，demo.py 顶部 `import dlib` 会直接崩（详见第 8 节）

### 6.2 训练

```bash
# train.sh 里改 -opt 指向配置文件即可
bash train.sh
# 等价于：
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
  --nproc_per_node=2 --master_port=4321 --master_addr=127.0.0.1 \
  train.py -opt face_landmark/options/train_gender.yml \
  --launcher pytorch --auto_resume
```

- 训练日志与配置快照落在 `experiments/<name>/`，tensorboard 默认关闭（yml 里 `use_tb_logger: false`）
- 断点续训：`--auto_resume` 会找 `experiments/<name>/training_states/` 下最大编号的 `.state`

### 6.3 推理 Demo

```bash
python scripts/demo.py --image scripts/face.png \
  --model experiments/face_gender/models/net_200000.pth --device cuda
```

demo 内置 dlib 人脸检测 → 裁剪扩边 20% → resize 192×192 → 归一化 → 推理 → 关键点映射回原图。`--no_face_detection` 可跳过检测。

### 6.4 导出部署

```bash
python scripts/export.py        # 导出 ONNX（输出名：landmarks/pose/visibility/confidence/gender/expression）
mnnconvert --framework ONNX --model blazeface.onnx --MNNModel blazeface.mnn --fp16
```

`export.py` 里的 `network_opt` 与权重路径是**硬编码**的（当前指向 face_gender 的 200000 权重），换模型时要手动改。

## 7. 产物与仓库

### 7.1 权重位置（仅存在于训练机，不入 git）

```
experiments/<name>/models/net_*.pth     # 每个阶段的全量检查点
pretrained_networks/                     # 历史预训练权重（已从 git 移除）
```

交接时建议把 `experiments/` 关键目录（至少各阶段的 `net_200000.pth`）打包传给接手人，总量约 3.3GB。

### 7.2 git 远程

- 远程仓库：`ssh://git@gitlab.weibo.cn:2222/zhihua19/face_landmark.git`（remote 名 `origin`，master 分支）
- 提交身份：本仓库局部配置 `zhuzhu18 <2678701546@qq.com>`（全局仍为工号身份，互不影响）

## 8. 已知问题与注意事项（接手必读）

1. **冻结逻辑写死在代码里**：`blazev2_arch.py` 的 `set_grad()`（只解冻名字以 `gender` 开头的参数）和 `train()`（冻结非 gender 头的 BN/Dropout）。**训练任何其他头之前，必须把这两处的 `'gender'` 改成目标头的名字**（如 `'expression'`、`'confidence_head'` 等，注意与参数命名前缀保持一致），否则会训错对象。这是最容易踩的坑。

2. **`FaceLandmarksDataset` 返回的标签 key 硬编码为 `'pose'`**（`face_landmarks_dataset.py` 第 69 行 `return {'img': ..., 'pose': visibility_tensor}`）。它被 pose 和 visibility 两个阶段复用，靠 `csv_dir` 指向不同标注目录区分。若要重新训练 visibility，需确认 `face_landmark_model.py` 中 `cri_visibility` 读取的字段名与 dataset 返回 key 一致（feed_data 会把非 img 字段 setattr 到 model 上）。

3. **文件名前缀映射按数据集名称硬编码**：`weighted_landmarks_dataset.py` / `face_landmarks_dataset.py` 中 `if opt['name'] in [...]` 决定 CSV 前缀剥哪种（`combined_` vs `combined_out_`、`sensetime_pose_` vs `sensetime_pose_out_`）。新增数据集名称时必须改这里的列表，否则样本配对数为 0（静默失败，训练集大小为 0 才会暴露）。

4. **dlib 在当前环境不可用**：GLIBC_2.29 缺失导致 `import dlib` 失败。demo 若要跑通，需换环境装 dlib，或改用其他人脸检测器（onnx 的 mnn 版 blazeface 检测模型在 `scripts/`，但注意已从 git 移除，仅存于训练机）。

5. **脚本内路径硬编码**：`export.py`（权重路径、输出名）、三个 demo 的 `network_opt`（landmark_dim 等结构参数，必须与权重匹配，strict=True 加载）。`demo_visibility.py` 还是旧 240 点结构（landmark_dim=480），与现产线 168 点不兼容。

6. **权重文件不入 git**：`.gitignore` 已排除 `*.pth/*.onnx/*.mnn/pretrained_networks/`。如需分享权重走网盘/内网拷贝。历史提交（`146b0de` 等）里仍残留旧权重 blob，但仓库总体仅 ~8MB，无碍。

7. **表情头样本极少**：2 类（嘟嘴）在 celeb 上只有 290 张，靠 pouted 专集（2520 张）+ 类平衡采样撑起。线上如果表情效果不稳，优先扩充 2 类数据，其次考虑给三分类头加深（当前 `expression_head_blocks: 1`）。

8. **置信度负样本**：`no_face/` 数据（crop 出的非人脸块）专门用于 confidence 头，防止关键点在非人脸区域输出现幻觉。如果换检测器/场景，这批负样本可能需要按新场景重新挖掘。

9. **EMA 未启用**：各配置 `ema_decay` 均为 0，保存的是裸 net。如需更稳的产出可开 EMA（yml `train.ema_decay`），代码已支持。

10. **验证集缺失**：所有训练都是 0 validation datasets，效果评估靠 demo 可视化肉眼检查。没有量化指标（NME/FR 等未实现），如需严谨评估需补一个 val 流程。

## 9. 后续可做方向（个人建议）

- 关键点监督目前全部来自 mediapipe/sensetime 伪标注，精度上限受限于标注源；有条件可用小批人工标注做校验集
- 6 个头目前逐个冻结训练，可尝试多任务联合微调（解开全部梯度，小 lr）看能否互相促进
- 312 点变体含唇部细节（landmark_lips），若做唇形/口型任务可从 `landmark312_with_weight` 分支继续
- 部署侧 fp16 MNN 已验证可行，进一步可做量化（mnnquant）与剪枝
