# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [模型与权重记录](#模型与权重记录) · [文档导航](docs/README.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector)

Bear v2 用 ConvNeXt 提取局部细节，用 DINOv3 ViT 提取全图特征。在 640 × 640 输入下，**Bear v2 L 在 COCO val2017 上达到 63.33 box AP，S 达到 58.82**。主干使用外部预训练，检测标注仅来自 COCO train2017。

## COCO 性能（640 × 640）

| 模型与权重 | 轮次 | AP50:95 | AP50 | AP75 | AP-small | 参数量 M（完整 / 部署） | 部署 GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| [L · 选定权重](docs/models/BEAR_V2_L.md) | 44 | **63.33** | 80.75 | 69.47 | 47.23 | 397.79 / 394.81 | 1,894.22 |
| [S · 12 月微调起点](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) | 105 | **58.82** | 76.31 | 64.54 | 40.69 | — | — |
| [S · 初版空间融合模型](validation/training/legacy-s-spatial-20261125/README.md) | 71 | 57.93 | 75.71 | 63.43 | 40.33 | 45.27 / 44.47 | 298.73 |

AP 为 COCO val2017 边界框指标，按 0–100 计分。GFLOPs 为部署模型单张图像前向计算量，一次乘加计两次浮点运算。仓库中有独立计算量记录的是 S 第 71 轮和 L 第 44 轮。[S 计算量记录](validation/training/legacy-s-spatial-20261125/deploy-profile.json) · [L 计算量记录](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json)

## 模型结构

| 组件 | S · 初版空间融合模型 | L · 选定模型 |
|---|---|---|
| 局部特征 | ConvNeXt-Small · P2/P3 | ConvNeXt-Large 输入层和前两个阶段 · P2/P3 |
| ViT 图像块特征 | ViT-S+/16 · 12 blocks · 40 × 40 × 384 | ViT-L/16 · 24 blocks · 40 × 40 × 1,024 |
| CNN–ViT 交换 | 宽 96，在第 3、6、9、12 层后交换 | 宽 192，在第 6、12、18、24 层后交换 |
| P2–P5 颈部 | 每层 192 通道 | 每层 384 通道 |
| 查询解码器 | 6 层 · 600 个查询 · 每尺度 6 个采样点 | 6 层 · 600 个查询 · 每尺度 6 个采样点 |

输入 640 × 640 时，解码器读取 160 × 160、80 × 80、40 × 40 和 20 × 20 四张特征图。每个 ViT 图像块通过交换模块读取对应区域内的 CNN 细节，再将上下文传回高分辨率特征图。[S 架构参数](validation/training/legacy-s-spatial-20261125/architecture.json) · [交换机制](validation/training/s-exchange-20261130/README.md) · [L 主干实现](validation/training/legacy-l-mix-20261125/vitl_spatial.py) · [L 第 44 轮配置](validation/training/legacy-l-mix-20261125/epoch44.yml)

### S 交换模块在 RTX 5090 上的开销

| 第 112 轮 | AP50:95 | AP-small | GFLOPs | PyTorch 单张延迟 |
|---|---:|---:|---:|---:|
| 关闭交换 | 58.400 | 41.367 | 289.65 | 18.89 ms |
| 开启交换 | 58.655 | 41.315 | 298.73 | 21.95 ms |

开启交换后，AP 提升 0.255 点，平均前向延迟增加 3.06 ms。两组使用相同的初始权重。计时从 GPU 上的输入图像到原始预测，采用 PyTorch eager、FP16 自动混合精度及受保护的 FP32 路径。[测速方法与逐轮记录](validation/training/s-exchange-20261130/README.md)

## 模型与权重记录

| 权重 | 配置、训练与权重信息 |
|---|---|
| L · E44 | [训练配置](validation/training/legacy-l-mix-20261125/epoch44.yml) · [逐轮指标](validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) · [权重大小与 SHA-256](docs/models/BEAR_V2_L.md) |
| S · E105 | [COCO 权重指标](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) · [下游微调结果、划分与权重哈希](validation/benchmarks/transfer-20261202/results.csv) |
| S · E71 | [模型记录](validation/training/legacy-s-spatial-20261125/README.md) · [全部 87 轮指标](validation/training/legacy-s-spatial-20261125/epochs.csv) |

当前私有仓库的发布页未列出可下载的权重文件。已有 L 权重的读者可用上表中的文件大小和 SHA-256 校验。[GitHub Releases](https://github.com/xjn0412/bear-detector-v2/releases)

## 跨数据集检测排名

**在十款模型共同评测的十个数据集上，L 的留出测试集平均 AP 为 55.69，S 为 53.56。** 各模型在各数据集上分别微调。先对同一模型系列在同一数据集上的多次结果取平均，再对十个数据集等权平均。归档的 188 条记录中，184 条用于排名，其余 4 条来自只有 S 评测的数据集。

| 排名 | 模型系列 | 测试记录数 | 覆盖数据集 | 平均 mAP50:95 | 平均 AP75 | 平均 AP50 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 18 | 10 | 55.69 | 60.59 | 85.15 |
| 2 | Bear v2 S | 26 | 14 | 53.56 | 56.99 | 82.78 |
| 3 | RT-DETRv4-L | 18 | 10 | 52.18 | 56.59 | 81.38 |
| 4 | RT-DETRv4-X | 18 | 10 | 51.47 | 55.03 | 80.23 |
| 5 | RT-DETRv4-M | 18 | 10 | 50.59 | 53.74 | 79.59 |
| 6 | RT-DETRv4-S | 18 | 10 | 50.18 | 53.29 | 79.47 |
| 7 | YOLO26m | 18 | 10 | 48.33 | 50.37 | 78.34 |
| 8 | YOLO26s | 18 | 10 | 48.32 | 50.98 | 78.92 |
| 9 | YOLO26l | 18 | 10 | 48.05 | 50.32 | 77.69 |
| 10 | YOLO26x | 18 | 10 | 47.81 | 50.13 | 76.82 |

记录数与覆盖数按全部 14 个数据集统计，排名按未舍入的 mAP50:95 计算。12 月评测（68 条）、原八集评测（80 条）与耐心值为 20 的工业评测（40 条）使用的权重版本和停训规则有所不同。[排名 CSV](validation/benchmarks/combined-rankings.csv) · [全部验证及测试记录](validation/benchmarks/combined-records.csv)

<details>
<summary>查看 S 和 L 在十个共同数据集上的测试 AP</summary>

| 数据集 | Bear v2 S | Bear v2 L |
|---|---:|---:|
| Aquarium | 54.18 | 62.31 |
| BCCD | 65.06 | 64.26 |
| CR7-DET | 57.19 | 57.90 |
| GC10-DET | 37.10 | 39.60 |
| KSDD2 | 48.64 | 51.84 |
| LoHi-WELD | 27.97 | 28.24 |
| Medical Pills | 80.92 | 80.68 |
| MinneApple | 42.36 | 46.62 |
| NEU-DET | 47.63 | 46.79 |
| RSOD | 74.53 | 78.72 |

[12 月评测划分与权重选择](validation/benchmarks/transfer-20261202/README.md) · [原八集评测](validation/benchmarks/cross-domain/README.md) · [工业四集记录](validation/benchmarks/industrial-comparison.csv)

</details>

## 项目指南

[V2 文档导航](docs/README.md) · [验证资料](validation/README.md) · [源码安装参考](docs/getting-started/INSTALL.zh-CN.md)

## 许可与致谢

项目基于 DEIMv2、DEIM、D-FINE、RT-DETR 与 DINOv3。使用时须遵守上游非商业条款及各权重的许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
