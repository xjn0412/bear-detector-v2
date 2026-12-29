# BEAR Detector v2 · White

[English](README.md) · [模型](#模型) · [实测对比](#实测对比) · [网络结构](#网络结构) · [Docker](#docker) · [安装](#安装) · [命令行与 Python](docs/guides/BEAR.md) · [历史模型](HISTORY.zh-CN.md) · [非商业免费使用](LICENSE.zh-CN.md) · [商业授权](COMMERCIAL.md)

[![BEAR v2 S 检测出 24 只北极熊幼崽，每个检测框标注类别 bear 和置信度，右上角显示总数。](assets/white-detected.jpg)](assets/white.jpg)

**White** 是 BEAR v2 的代号，灵感来自北极熊。BEAR v2 S 在这张 AI 生成的图片中检测出了全部 **24 只北极熊幼崽**。模型使用 COCO 的 `bear` 类别，置信度阈值为 0.50。

[查看原图](assets/white.jpg) · [检测框、类别与置信度](assets/white-detections.json) · [复现计数](#python)

BEAR v2 支持目标检测、视频跟踪、微调和模型导出。三款模型均使用 640 × 640 输入。选择 **T** 可获得最高的 BEAR 吞吐量，**S** 在速度与精度之间折中，**L** 的 COCO 精度最高。

**[v2.7.2 Docker 镜像](#docker)** · CUDA 12.8 和 13.0 版本均内置三款模型权重。[训练指南](docs/getting-started/ADAPTIVE.md)介绍了自定义数据集微调、COCO 训练和无效样本处理。[XVue CUDA 12.4](xvue/README.md) 使用独立的离线镜像。

## 模型

| 模型 | 参数量 | GFLOPs | COCO mAP | 吞吐量（张/秒） | FP16 权重 |
|---|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | 18.53M | 84.07 | **53.37** | 421.9 | [bear2t.pt · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | 51.37M | 225.89 | **58.53** | 171.2 | [bear2s.pt · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |
| [BEAR v2 L](docs/models/BEAR_V2_L_CONCAT.md) | 342.96M | 1,415.84 | **62.37** | 48.8 | [bear2l.pt · 687.8 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) |

检测训练使用 COCO train2017 标注，主干使用预训练或蒸馏权重。表中的 COCO mAP 是用发布版 FP16 权重在全部 5,000 张 COCO val2017 图片上以 FP32 推理测得的检测框 mAP50–95。S 使用第 90 轮的 EMA 权重，训练时验证得分为 58.59，发布版复测为 58.53。

吞吐量在 RTX 4090 上使用 PyTorch FP16 自动混合精度、批量 16 测得。GFLOPs 按单张 640 × 640 图片计算，每次乘加计为两次浮点运算。[计算脚本](tools/profile_v2.py) · [分项统计](validation/benchmarks/v2-compute.json)

[T & S · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [L · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/SHA256SUMS) · [许可和第三方声明](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/BEAR-notices.zip)

**现有 T、S、L 权重**沿用发布时的[许可与限制](licenses/PROVENANCE.md)。商用前须逐项确认授权。

## 实测对比

### COCO val2017 · 640 × 640

以下 15 个检测器是本轮迁移评测的起点，按框 mAP50–95 排序。BEAR v2 使用发布权重实测，其余模型引用各自官方结果。Objects365 列只记录检测器是否使用该数据集预训练，主干预训练和教师蒸馏另计。

| 模型 | 框 AP ↑ | 使用 Objects365 预训练 | 参数量 (M) | GFLOPs | 延迟 (ms) ↓ | 吞吐量 (张/秒) ↑ |
|---|---:|:---:|---:|---:|---:|---:|
| **BEAR v2 L** | **62.37** | 否 | 342.96 | 1415.84 | 27.71 | 48.8 |
| H2-DETR-X | 59.0 | 否 | 53.60 | 261 | 19.10 | 217.1 |
| **BEAR v2 S** | 58.53 | 否 | 51.37 | 225.89 | 28.02 | 171.2 |
| H2-DETR-L | 57.9 | 否 | 33.39 | 152 | 19.12 | 312.5 |
| YOLO26x | 57.5 | 是 | 58.99 | 194.4 | 13.66 | 267.0 |
| RT-DETRv4-X | 57.0 | 否 | 63.01 | 202 | 25.72 | 228.8 |
| H2-DETR-M | 56.0 | 否 | 20.00 | 99 | 16.15 | 411.0 |
| RT-DETRv4-L | 55.4 | 否 | 31.49 | 91 | 21.85 | 370.8 |
| YOLO26l | 55.0 | 是 | 26.30 | 86.8 | 13.60 | 496.4 |
| RT-DETRv4-M | 53.7 | 否 | 19.79 | 57 | 18.02 | 382.8 |
| **BEAR v2 T** | 53.37 | 否 | 18.53 | 84.07 | 19.13 | 421.9 |
| H2-DETR-S | 53.1 | 否 | 10.15 | 55 | 15.85 | 621.1 |
| YOLO26m | 53.1 | 是 | 21.90 | 68.4 | 9.82 | 598.8 |
| RT-DETRv4-S | 49.8 | 否 | 10.52 | 25 | 14.68 | 628.9 |
| YOLO26s | 48.6 | 是 | 10.01 | 20.9 | **9.52** | **1328.0** |

**Objects365 与权重选择**

- **BEAR v2** 和 [RT-DETRv4](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) 的检测标注来自 COCO train2017。[RT-DETRv4 论文](https://arxiv.org/html/2510.25257v2#S4.T1)列出了计算量和训练设置。
- [YOLO26](https://docs.ultralytics.com/models/yolo26/) 的四个型号均按照[官方配方](https://docs.ultralytics.com/guides/yolo26-training-recipe/)在 Objects365v1 上预训练 150 轮，再用 COCO 微调。表中使用默认检测头的 AP。
- [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/README.md#coco2017-validation-results) 同时报告了两种训练方案。本轮使用公开的仅 COCO 检测权重。另加 Objects365 预训练后，S、M、L、X 的官方 AP 分别为 **55.1、58.0、60.0、61.0**，对应权重在所引版本中未公开。

参数量与速度来自同一批权重。我们在 RTX 4090 上用 PyTorch FP16 自动混合精度测量前向推理，延迟按批量 1、吞吐量按批量 16 计算，均不含预处理和外部后处理。GFLOPs 来自 [BEAR 计算记录](validation/benchmarks/v2-compute.json)和各模型官方资料，统计口径可能不同。

[对比数据与权重 SHA-256](validation/benchmarks/coco-640.csv) · [测速方法与原始记录](validation/benchmarks/transfer-20261218/README.md#rtx-4090-inference)

<!-- transfer-results:start -->
### 迁移评测 · 14 个数据集

**BEAR v2 L** 的平均 mAP50–95 最高（**64.56**），**BEAR v2 S** 的平均 mAP50 最高（**89.28**）。每个数据集等权计入平均值。mAP50–95 对 IoU 从 0.50 至 0.95 的十个阈值取平均。

| 模型 | 平均 mAP50–95 ↑ | AP 排名 | 平均 mAP50 ↑ | AP50 排名 |
|---|---:|---:|---:|---:|
| BEAR v2 L | **64.56** | 1 | 89.15 | 2 |
| BEAR v2 S | 64.16 | 2 | **89.28** | 1 |
| BEAR v2 T | 63.03 | 3 | 87.71 | 5 |
| H2-DETR-X | 63.01 | 4 | 88.10 | 4 |
| H2-DETR-L | 62.95 | 5 | 88.48 | 3 |
| RT-DETRv4-X | 62.47 | 6 | 87.49 | 6 |
| H2-DETR-M | 61.65 | 7 | 86.98 | 8 |
| RT-DETRv4-L | 61.60 | 8 | 86.83 | 11 |
| H2-DETR-S | 61.30 | 9 | 87.12 | 7 |
| RT-DETRv4-M | 61.22 | 10 | 86.70 | 12 |
| RT-DETRv4-S | 60.77 | 11 | 86.36 | 14 |
| YOLO26x | 59.89 | 12 | 86.90 | 9 |
| YOLO26m | 59.33 | 13 | 86.86 | 10 |
| YOLO26l | 59.19 | 14 | 86.66 | 13 |
| YOLO26s | 56.88 | 15 | 84.89 | 15 |

YOLO26x 在 YOLO26 的四个尺寸中排名第一，取得 **59.89 mAP50–95**、**86.90 mAP50** 和 **63.96 AP75**。

本轮 56 项 YOLO26 实验从官方 COCO 预训练 S/M/L/X 权重出发，将各权重的 COCO 第二阶段配方用于迁移微调。训练种子为 46，使用 MuSGD，基准学习率为 0.00038，最多训练 200 轮，连续 100 轮验证 AP 未提升时早停。BEAR 的 42 项成绩沿用平方根批量缩放结果，初始化种子为 42、训练种子为 46、早停耐心值为 20 轮。H2-DETR 和 RT-DETRv4 的八款模型沿用种子 42 的历史成绩。

新一轮 YOLO26 实验使用训练器首次取得最高验证 AP 的权重。留出集采用 640 × 640 方形输入和 FP32 推理，无测试时增强，COCO 框 AP 评分每张图最多计入 100 个检测框。本次评测复用原有数据划分。NEU 先前参与过 BEAR 学习率筛选，单种子对比无法单独衡量训练配方的影响。

[YOLO26 评测方案](validation/benchmarks/transfer-20261227-yolo26/README.md) · [排名](validation/benchmarks/transfer-20261227-yolo26/summary.csv) · [YOLO26 的 56 项成绩](validation/benchmarks/transfer-20261227-yolo26/scores.csv) · [BEAR 的 42 项成绩](validation/benchmarks/transfer-20261226-sqrt/scores.csv) · [种子 42 的历史成绩](validation/benchmarks/transfer-20261219/scores.csv) · [历史记录](HISTORY.zh-CN.md)

<details>
<summary>查看各数据集的 mAP50–95（14 个数据集，15 款模型）</summary>

每列最高分用**粗体**标出。Maritime 和 Smoke 分别指 Aerial Maritime Drone 和 Wildfire Smoke。

| 模型 | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | **42.88** | 43.37 | 39.67 | **61.55** | 53.68 | **63.61** | **91.81** |
| BEAR v2 S | 42.45 | 47.67 | 39.76 | 61.00 | **55.98** | 58.92 | 90.46 |
| BEAR v2 T | 42.45 | 40.22 | **41.05** | 60.20 | 55.53 | 57.84 | 89.50 |
| H2-DETR-X | 42.08 | 42.37 | 36.57 | 59.22 | 52.92 | 60.04 | 89.89 |
| H2-DETR-L | 42.65 | 40.43 | 38.79 | 60.63 | 50.13 | 58.38 | 90.01 |
| RT-DETRv4-X | 40.89 | 39.92 | 36.68 | 60.44 | 50.39 | 55.21 | 89.86 |
| H2-DETR-M | 42.19 | 40.61 | 39.56 | 60.64 | 45.62 | 56.93 | 89.01 |
| RT-DETRv4-L | 41.77 | 36.48 | 39.45 | 59.66 | 51.55 | 53.90 | 89.67 |
| H2-DETR-S | 40.93 | 36.01 | 37.08 | 59.98 | 45.70 | 57.32 | 88.14 |
| RT-DETRv4-M | 41.53 | 39.70 | 37.55 | 60.05 | 49.60 | 54.53 | 88.80 |
| RT-DETRv4-S | 42.14 | 38.41 | 35.58 | 60.15 | 50.91 | 55.23 | 86.87 |
| YOLO26x | 34.25 | 48.63 | 35.74 | 55.45 | 47.09 | 57.21 | 84.46 |
| YOLO26m | 35.87 | 47.72 | 37.07 | 56.16 | 44.34 | 54.01 | 83.12 |
| YOLO26l | 35.36 | **48.80** | 35.49 | 54.34 | 44.92 | 53.86 | 84.63 |
| YOLO26s | 35.38 | 37.42 | 36.75 | 54.42 | 43.03 | 50.77 | 81.89 |

| 模型 | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 65.69 | **94.64** | 92.00 | **64.59** | 42.77 | **86.85** | 60.73 |
| BEAR v2 S | 64.90 | 94.38 | **94.07** | 62.63 | 43.92 | 82.88 | 59.23 |
| BEAR v2 T | 64.85 | 93.57 | 91.74 | 60.00 | 47.08 | 78.81 | 59.60 |
| H2-DETR-X | 64.85 | 93.31 | 93.10 | 62.69 | 41.61 | 83.39 | 60.03 |
| H2-DETR-L | 64.78 | 94.24 | 93.06 | 62.05 | 44.38 | 81.71 | 60.08 |
| RT-DETRv4-X | 65.35 | 93.48 | 92.85 | 60.23 | **47.55** | 80.52 | **61.23** |
| H2-DETR-M | 64.70 | 94.23 | 93.38 | 60.54 | 42.80 | 75.15 | 57.71 |
| RT-DETRv4-L | 63.54 | 93.11 | 90.30 | 61.66 | 44.50 | 76.71 | 60.16 |
| H2-DETR-S | 65.41 | 92.97 | 92.79 | 62.79 | 43.59 | 75.53 | 60.01 |
| RT-DETRv4-M | 64.49 | 92.76 | 88.11 | 60.20 | 45.79 | 74.31 | 59.62 |
| RT-DETRv4-S | **65.91** | 93.62 | 91.49 | 57.49 | 40.31 | 73.94 | 58.70 |
| YOLO26x | 61.76 | 90.83 | 88.44 | 59.20 | 45.53 | 69.18 | 60.67 |
| YOLO26m | 63.29 | 90.49 | 88.12 | 59.41 | 45.78 | 67.43 | 57.86 |
| YOLO26l | 61.83 | 90.42 | 90.29 | 58.69 | 44.44 | 67.78 | 57.79 |
| YOLO26s | 62.18 | 86.23 | 88.50 | 53.59 | 44.79 | 64.34 | 56.98 |

</details>

<details>
<summary>查看各数据集的 mAP50（14 个数据集，15 款模型）</summary>

每列最高分用**粗体**标出。Maritime 和 Smoke 分别指 Aerial Maritime Drone 和 Wildfire Smoke。

| 模型 | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | **75.81** | 86.79 | **75.64** | 89.97 | 88.63 | **92.39** | **99.39** |
| BEAR v2 S | 74.12 | 93.58 | 70.90 | 89.70 | **90.02** | 86.70 | 98.99 |
| BEAR v2 T | 74.37 | 81.99 | 75.06 | 88.39 | 88.75 | 87.00 | 98.17 |
| H2-DETR-X | 74.17 | 88.76 | 67.47 | 87.26 | 87.82 | 89.27 | 98.87 |
| H2-DETR-L | 74.86 | 85.31 | 70.50 | 90.11 | 84.71 | 87.90 | 99.03 |
| RT-DETRv4-X | 73.44 | 85.78 | 70.04 | **90.11** | 86.02 | 83.96 | 98.62 |
| H2-DETR-M | 73.16 | 85.89 | 72.72 | 89.02 | 79.59 | 87.62 | 98.86 |
| RT-DETRv4-L | 74.71 | 82.91 | 71.01 | 88.14 | 83.92 | 84.98 | 98.66 |
| H2-DETR-S | 72.80 | 83.04 | 70.55 | 88.78 | 84.01 | 87.14 | 98.31 |
| RT-DETRv4-M | 73.33 | 84.91 | 69.03 | 88.57 | 83.99 | 86.13 | 98.49 |
| RT-DETRv4-S | 74.46 | 84.64 | 72.19 | 88.89 | 83.09 | 85.39 | 96.86 |
| YOLO26x | 70.71 | 92.44 | 70.79 | 85.61 | 79.99 | 89.64 | 98.12 |
| YOLO26m | 71.68 | **93.64** | 67.00 | 87.73 | 81.69 | 89.08 | 97.48 |
| YOLO26l | 70.33 | 93.42 | 68.74 | 86.58 | 78.96 | 88.63 | 98.22 |
| YOLO26s | 70.32 | 80.36 | 69.22 | 85.04 | 77.71 | 83.79 | 97.08 |

| 模型 | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 92.39 | 99.83 | 95.84 | 88.04 | 70.15 | 99.26 | 93.97 |
| BEAR v2 S | 91.61 | 99.67 | 98.08 | 88.49 | 71.28 | 99.53 | 97.32 |
| BEAR v2 T | 91.41 | 99.93 | 97.00 | 84.90 | 70.41 | 94.16 | 96.46 |
| H2-DETR-X | 92.96 | 99.00 | 98.50 | 87.63 | 67.07 | 98.35 | 96.22 |
| H2-DETR-L | 92.56 | 99.84 | 98.22 | **89.74** | 68.75 | **99.72** | **97.54** |
| RT-DETRv4-X | **93.07** | 98.93 | 96.99 | 84.89 | 71.33 | 95.89 | 95.76 |
| H2-DETR-M | 92.46 | 99.67 | **98.54** | 87.36 | 70.19 | 89.49 | 93.16 |
| RT-DETRv4-L | 91.25 | 99.87 | 94.34 | 87.21 | 68.30 | 94.61 | 95.71 |
| H2-DETR-S | 92.51 | 99.80 | 98.06 | 88.89 | 70.60 | 90.95 | 94.19 |
| RT-DETRv4-M | 91.77 | 99.35 | 94.58 | 87.03 | 70.92 | 92.66 | 93.02 |
| RT-DETRv4-S | 92.50 | 99.78 | 98.04 | 82.30 | 64.90 | 90.31 | 95.62 |
| YOLO26x | 90.51 | **99.97** | 94.37 | 85.90 | **73.46** | 88.72 | 96.36 |
| YOLO26m | 89.81 | 99.94 | 93.75 | 87.76 | 71.47 | 89.29 | 95.70 |
| YOLO26l | 89.33 | 99.89 | 95.25 | 85.48 | 72.73 | 90.04 | 95.65 |
| YOLO26s | 90.56 | 98.80 | 95.34 | 79.69 | 71.84 | 93.43 | 95.25 |

</details>

<!-- transfer-results:end -->

## 网络结构

[![BEAR v2 双分支主干、三尺度融合和检测解码器](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

CNN 提取局部细节，视觉 Transformer（ViT）提供三个深度的特征。浅层特征上采样后与 CNN 特征拼接，形成 P3。中层和深层特征分别生成 P4 和 P5。三个尺度经双向融合后，DEIM 解码器使用 300 个目标查询预测类别和检测框。

## Docker

请根据主机的 NVIDIA 驱动选择兼容的 BEAR v2.7.2 镜像。

| CUDA | PyTorch | torchvision | 拉取命令 |
|---|---|---|---|
| 12.8 | 2.11.0 | 0.26.0 | `docker pull ghcr.io/xjn0412/bear-detector-v2:v2.7.2-cu128` |
| 13.0 | 2.12.0 | 0.27.0 | `docker pull ghcr.io/xjn0412/bear-detector-v2:v2.7.2` |

两个镜像都在 `/opt/bear/weights` 中内置了 T、S、L 三款 FP16 权重，无需另行下载或挂载。两个版本均支持微调、内置跟踪器和 ONNX 导出。

以下示例默认使用 CUDA 13。如需使用 CUDA 12.8，将 `TAG` 改为 `v2.7.2-cu128`。示例使用 NVIDIA GPU 离线推理，结果保存在当前目录下的 `runs/predict/`。

```bash
TAG=v2.7.2
IMAGE="ghcr.io/xjn0412/bear-detector-v2:$TAG"
docker pull "$IMAGE"
docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

COCO 和自定义数据集训练均**默认固定为 640 × 640**。如需在强增强阶段随机调整输入尺寸，可设置 `multiscale=true`。

验证时，在 IoU 0.50 下选择使各类别平均 F1 最高的统一置信度阈值，并报告对应的精确率与召回率。`training/summary.json` 中的 `f1` 和 `confidence` 分别记录平均 F1 和所选阈值。最佳权重仍按 mAP50–95 选择。

默认使用 `recipe=auto`（等同于 `recipe=transfer`）微调自定义数据集，连续 20 轮验证 AP 未提升时早停。使用 `recipe=coco` 仅加载骨干网络权重，重新初始化其余检测模块。使用 `recipe=auto25` 可沿用上一版的自动配方选择逻辑。v2.7.2 的两种方案均以 T、S、L 的 0.001、0.0005、0.0004 为基准，全局批量不超过 64 时乘以 √(batch / 64)，超过 64 时乘以 batch / 64。ViT 使用该值的 1/20。已发布的 COCO 权重保持不变。

默认启用 `ignore_invalid=true`。训练集和验证集中的无效样本会整张跳过，并记录原因。添加 `check=true` 可在训练前检查数据与 GPU 通信。使用 `ignore_invalid=false` 遇错即停。`batch` 为所有 GPU 完成一次梯度累积后参与参数更新的总图像数。省略 `lr0` 和 `lr` 即可自动调整学习率。

使用 `auto`、`transfer` 或 `coco` 时，省略 `accumulate` 即可在训练启动时按每张 GPU 的可用显存试跑。BEAR 保持全局批量不变，在预留显存的前提下选择所有卡都能容纳的最大可整除批量。例如 `batch=64` 使用两张卡，每卡能处理 16 张时，累积 2 次后更新权重。手动指定 `accumulate` 可跳过试跑。[查看显存试跑说明](docs/getting-started/ADAPTIVE.md#physical-batch)。

[自定义数据集自动微调](docs/getting-started/ADAPTIVE.md) · [CPU 推理、挂载数据集与可选的 TensorRT 和 Ultralytics 跟踪器](docs/getting-started/DOCKER_V2.md)

## 安装

请使用 Python 3.10 及以上版本，并提前安装相互兼容的 PyTorch 和 torchvision。首次运行会自动下载所选权重并校验 SHA-256。

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=bear2s.pt source=assets/white.jpg conf=0.50 device=cpu
```

标注图和 `results.jsonl` 保存在 `runs/predict/`。仅使用检测、训练和内置跟踪器时，可使用 `python -m pip install -e .` 安装。

## 命令行

```bash
bear predict model=bear2l.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml recipe=auto ignore_invalid=true device=0
bear export model=bear2s.pt format=onnx
```

使用 `python -m pip install -e ".[tracking]"` 安装扩展跟踪器。选择 `tracker=ultralytics-tracker` 可结合 BEAR 的 P3 特征保持目标 ID。还可选择 `bytetrack`、`botsort` 或默认的 `bear`。[跟踪器选择](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 精度和速度](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

下面的示例统计模型检测到的熊。每个检测框都显示类别名和置信度，例如 `bear 79.2%`。右上角显示总数。

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/white.jpg", conf=0.50, device="cpu")[0]
bears = [d for d in result["detections"] if d["name"] == "bear"]
for detection in bears:
    print(f"{detection['name']} {detection['score']:.1%}")
count = len(bears)
print(f"Polar bears: {count}")

for frame in model.track("video.mp4", tracker="bear", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

best = BEAR("bear2s.pt").train(data="data.yaml", recipe="auto", device=0)
detector = BEAR(best)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

训练支持 YOLO 检测数据集 YAML 和 COCO 2017 目录，需要 CUDA。推理和跟踪也支持 CPU。[数据集、输出与部署](docs/guides/BEAR.md) · [文档导航](docs/README.md)

## 许可与致谢

BEAR 原创代码及明确标注采用本许可的自有模型部分可[免费用于非商业用途](LICENSE.zh-CN.md)。企业内部生产、商业产品和服务须事先[申请并签署商业许可](COMMERCIAL.md)。第三方组件和历史发布保留各自条款。

感谢 DEIMv2、DEIM、D-FINE、RT-DETR、DINOv3、TinyFormer、ViT 和 ConvNeXt 团队。BEAR 集成了部分上游实现。[第三方声明](THIRD_PARTY.md) · [来源与权重记录](licenses/PROVENANCE.md)
