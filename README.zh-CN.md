# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [模型与权重记录](#模型与权重记录) · [文档导航](docs/README.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector)

在 COCO val2017 上，640 × 640 输入的 **BEAR v2 S 达到 58.02 box AP**，采用简单 C2–C3 CNN 与 DINOv3 ViT-S+/16。**BEAR v2 L 达到 63.33 box AP**，采用 ConvNeXt-L 与 ViT-L。两者均使用外部主干预训练，检测标注来自 COCO train2017。

## COCO 性能（640 × 640）

| 模型与权重 | 轮次 | AP50:95 | AP50 | AP75 | AP-small | 参数量 M（完整 / 部署） | 部署 GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| [L · 选定权重](docs/models/BEAR_V2_L.md) | 44 | **63.33** | 80.75 | 69.47 | 47.23 | 397.79 / 394.81 | 1,894.22 |
| [H+ · ViT-H+/16](validation/training/vit-hplus-coco640-20261210/README.md) | 43 | **63.06** | 81.08 | 68.61 | 48.45 | — | — |
| [S · CNN C2–C3](docs/models/BEAR_V2_S.md) | 57 | **58.02** | 75.77 | 63.07 | 39.09 | 50.40 / — | — |
| [T · ViT-T+](docs/models/BEAR_V2_T.md) | 131 | **53.36** | 70.57 | 57.96 | 34.75 | 18.53 / — | — |

[T 权重和推理](docs/models/BEAR_V2_T.md#weights-and-inference) · [实例分割与视频跟踪](docs/guides/INSTANCES.md)。T 的实验性分割头在 COCO val2017 上达到 39.33 mask AP。

AP 为 COCO val2017 边界框指标，按 0–100 计分。L 的计算量按每次乘加两次浮点运算统计。S 的参数量为完整模型参数量。[L 计算量记录](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json)

[下载当前 S 的权重并运行推理](docs/models/BEAR_V2_S.md#weights-and-inference)。[CUDA Graph 指南](docs/guides/SPATIAL_CUDA_GRAPH.md) 对应历史 Spatial S 和 L 配置。

## RTX 5090 推理性能（640 × 640）

| 模型 | B1 常规延迟 ms | B1 图回放延迟 ms | B1 图回放 p95 ms | B1 图回放 张/s | B8 常规 张/s | B8 图回放 张/s |
|---|---:|---:|---:|---:|---:|---:|
| Bear v2 Spatial S · neck 128 | 22.61 | 8.70 | 8.71 | 114.9 | 145.4 | 147.8 |
| Bear v2 Spatial L · E44 | 28.20 | 24.53 | 24.54 | 40.8 | 41.7 | 42.0 |
| YOLO26s | 5.81 | 1.19 | 1.19 | 838.1 | 1348.2 | 2207.6 |
| YOLO26m | 6.27 | 1.84 | 1.85 | 542.3 | 1017.9 | 1026.6 |
| YOLO26l | 9.05 | 2.56 | 2.56 | 391.3 | 800.6 | 811.5 |
| YOLO26x | 9.22 | 3.61 | 3.62 | 277.0 | 432.4 | 435.3 |
| RT-DETRv4-S | 11.22 | 2.28 | 2.28 | 438.7 | 700.2 | 1127.1 |
| RT-DETRv4-M | 14.21 | 3.15 | 3.15 | 317.7 | 567.4 | 673.2 |
| RT-DETRv4-L | 16.97 | 3.86 | 3.86 | 259.2 | 467.4 | 591.8 |
| RT-DETRv4-X | 19.72 | 5.03 | 5.03 | 198.8 | 371.3 | 378.6 |

B1 为单张延迟，B8 吞吐量按每批八张的实测耗时计算。十个模型均在同一张显卡上运行，包含部署时的检测后处理。表中的 Spatial S 为历史结构。[测试方法、权重与原始计时记录](validation/benchmarks/rtx5090-640-20261204/README.md)

E112 关闭交换的权重在 FP16 权重推理下，实测单张 **6.12 ms**，批量 8 吞吐量 **229.5 张/秒**，COCO val2017 实测 **58.34 box AP**。[FP16、轻量 P2 与交换模块消融测试](validation/benchmarks/spatial-s-exchange-p2-20261204/README.md)

## L 模型结构

| 组件 | L · E44 |
| --- | --- |
| 局部特征 | ConvNeXt-Large 输入层和前两个阶段 · P2/P3 |
| ViT 图像块特征 | ViT-L/16 · 24 blocks · 40 × 40 × 1,024 |
| CNN–ViT 交换 | 宽 192，在第 6、12、18、24 层后交换 |
| P2–P5 颈部 | 每层 384 通道 |
| 查询解码器 | 6 层 · 600 个查询 · 每尺度 6 个采样点 |

输入 640 × 640 时，解码器读取 160 × 160、80 × 80、40 × 40 和 20 × 20 四张特征图。[L 主干实现](validation/training/legacy-l-mix-20261125/vitl_spatial.py) · [L 第 44 轮配置](validation/training/legacy-l-mix-20261125/epoch44.yml)

## 模型与权重记录

| 权重 | 配置、训练与权重信息 |
|---|---|
| L · E44 | [训练配置](validation/training/legacy-l-mix-20261125/epoch44.yml) · [逐轮指标](validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) · [权重大小与 SHA-256](docs/models/BEAR_V2_L.md) |
| S · CNN C2–C3 | [配置](configs/V2-S.yml) · [EMA 权重与模型记录](docs/models/BEAR_V2_S.md) |
| T · ViT-T+ | [配置](configs/V2-T-ViT.yml) · [权重与模型记录](docs/models/BEAR_V2_T.md) · [132 轮验证结果](validation/training/bear-v2-t/epochs.csv) |
| 历史 Spatial S · E105 | [COCO 权重指标](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) · [下游微调结果、划分与权重哈希](validation/benchmarks/transfer-20261202/results.csv) |

当前 CNN C2–C3 权重可通过[下载脚本](tools/fetch_c2c3_s_weights.py)获取。历史备份见 [GitHub Releases](https://github.com/xjn0412/bear-detector-v2/releases)。

## 跨数据集检测排名

在十个共同数据集上，L 的留出测试集平均 AP 为 **55.69**，S E105 为 **54.05**。S 每个数据集取一次以 E105 为起点的微调结果。其他模型若在同一数据集有多次记录，先取平均，再对十个数据集等权平均。

| 排名 | 模型系列 | 测试记录数 | 覆盖数据集 | 平均 mAP50:95 | 平均 AP75 | 平均 AP50 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 18 | 10 | 55.69 | 60.59 | 85.15 |
| 2 | Bear v2 S · E105 | 14 | 14 | 54.05 | 57.82 | 83.37 |
| 3 | RT-DETRv4-L | 18 | 10 | 52.18 | 56.59 | 81.38 |
| 4 | RT-DETRv4-X | 18 | 10 | 51.47 | 55.03 | 80.23 |
| 5 | RT-DETRv4-M | 18 | 10 | 50.59 | 53.74 | 79.59 |
| 6 | RT-DETRv4-S | 18 | 10 | 50.18 | 53.29 | 79.47 |
| 7 | YOLO26m | 18 | 10 | 48.33 | 50.37 | 78.34 |
| 8 | YOLO26s | 18 | 10 | 48.32 | 50.98 | 78.92 |
| 9 | YOLO26l | 18 | 10 | 48.05 | 50.32 | 77.69 |
| 10 | YOLO26x | 18 | 10 | 47.81 | 50.13 | 76.82 |

排名使用 172 条留出测试记录。覆盖数另含 S E105 单独评测的四个数据集。[E105 微调记录与数据划分](validation/benchmarks/transfer-20261202/README.md) · [所有模型的原始记录](validation/benchmarks/combined-records.csv)

<details>
<summary>查看 S 和 L 在十个共同数据集上的测试 AP</summary>

| 数据集 | Bear v2 S · E105 | Bear v2 L |
|---|---:|---:|
| Aquarium | 55.43 | 62.31 |
| BCCD | 65.06 | 64.26 |
| CR7-DET | 56.92 | 57.90 |
| GC10-DET | 38.45 | 39.60 |
| KSDD2 | 50.46 | 51.84 |
| LoHi-WELD | 28.18 | 28.24 |
| Medical Pills | 80.92 | 80.68 |
| MinneApple | 42.12 | 46.62 |
| NEU-DET | 47.98 | 46.79 |
| RSOD | 75.00 | 78.72 |

[12 月评测划分与权重选择](validation/benchmarks/transfer-20261202/README.md) · [原八集评测](validation/benchmarks/cross-domain/README.md) · [工业四集记录](validation/benchmarks/industrial-comparison.csv)

</details>

## 项目指南

[V2 文档导航](docs/README.md) · [验证资料](validation/README.md) · [源码安装参考](docs/getting-started/INSTALL.zh-CN.md)

## 许可与致谢

项目基于 DEIMv2、DEIM、D-FINE、RT-DETR 与 DINOv3。使用时须遵守上游非商业条款及各权重的许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
