# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [权重下载](https://github.com/xjn0412/bear-detector-v2/releases) · [文档导航](docs/README.md) · [验证记录](validation/README.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 是私有目标检测项目。空间融合模型将 ConvNeXt 的局部细节与 DINOv3 ViT 的图像块特征融合，再交给 P2–P5 四尺度查询解码器。检测训练使用 COCO train2017，主干使用外部预训练权重。

**Bear V2 L 在 640 × 640 下取得 63.33 COCO val2017 AP**（第 44 轮）。检测训练仅用 COCO train2017 标注，未使用 Objects365 检测预训练。

## 跨数据集检测排名

共 **188 条下游测试记录、14 个不同数据集、10 款模型**，对应 104 个不同的模型系列与数据集组合。总榜按全部十款模型共同覆盖的 10 个数据集计算，使用 184 条记录。其余 4 条属于 Bear S 单独评测。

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

同一模型系列在同一数据集上的多轮评测先取算术平均，再对十个共同数据集等权平均，按未舍入的 mAP50:95 降序排名。AP75 和 AP50 采用相同权重。覆盖数包含 S 独有的 Brain Tumor、Open Images Airplane、Signature 和 Tiger；这些数据集的分数未参与横向排名。

记录来自 12 月评测（68）、原八集评测（80）和工业四集耐心值 20 的评测（40）。固定 100 轮的工业四集已包含在八集记录中。汇总反映各系列跨轮次的表现，Bear S 和 L 各自包含不同的 COCO 起始权重，停训设置也有所不同。

[下载总排名](validation/benchmarks/combined-rankings.csv) · [下载 188 条验证与测试记录](validation/benchmarks/combined-records.csv) · [12 月各数据集与权重](validation/benchmarks/transfer-20261202/README.md) · [原八集评测](validation/benchmarks/cross-domain/README.md) · [工业四集记录](validation/benchmarks/industrial-comparison.csv)

[L 发布权重与规模](docs/models/BEAR_V2_L.md) · [S 权重与规模](validation/training/legacy-s-spatial-20261125/README.md) · [S 交换实验](validation/training/s-exchange-20261130/README.md) · [COCO 验证成绩](validation/benchmarks/transfer-20261202/coco-checkpoints.csv)

## 快速开始

[源码安装](docs/getting-started/INSTALL.zh-CN.md) · [L 模型配置](validation/training/legacy-l-mix-20261125/epoch44.yml) · [文档导航与历史实验](docs/README.md)

## 许可与致谢

项目基于 DEIMv2、DEIM、D-FINE、RT-DETR 与 DINOv3。使用时须遵守上游非商业条款及各权重的许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
