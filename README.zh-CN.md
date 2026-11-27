# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [权重下载](https://github.com/xjn0412/bear-detector-v2/releases) · [文档导航](docs/README.md) · [验证记录](validation/README.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 是私有目标检测项目。空间融合模型将 ConvNeXt 的局部细节与 DINOv3 ViT 的图像块特征融合，再交给 P2–P5 四尺度查询解码器。检测训练使用 COCO train2017，主干使用外部预训练权重。

## 八个数据集的检测基准

十个检测器均从各自的 COCO 权重出发，在每个数据集上以 640 × 640、批量 8 微调 100 轮。按验证集 AP50:95 选择检查点，再在独立测试集上评估。每个数据集权重相同，按测试集平均 AP50:95 排序。

已完成 79/80 组。下表仅列出已完成全部八个测试集的九个模型。Bear v2 L 的 LoHi-WELD 测试结果待定。

| 模型 | 验证 AP | 测试 AP | 测试 AP50 | 测试 AP75 |
|---|---:|---:|---:|---:|
| Bear v2 S | 48.66 | 48.29 | 79.14 | 48.93 |
| RT-DETRv4-L | 48.29 | 47.62 | 78.31 | 49.39 |
| RT-DETRv4-X | 47.65 | 47.10 | 76.79 | 47.96 |
| RT-DETRv4-M | 47.17 | 45.67 | 76.11 | 46.20 |
| RT-DETRv4-S | 45.68 | 45.29 | 76.22 | 45.55 |
| YOLO26s | 44.47 | 42.81 | 74.76 | 42.35 |
| YOLO26m | 43.90 | 42.64 | 74.19 | 41.55 |
| YOLO26l | 44.37 | 42.38 | 73.45 | 41.52 |
| YOLO26x | 44.45 | 42.31 | 72.43 | 42.02 |

### 数据集

| 数据集 | 检测对象 | 验证 / 测试图像数 |
|---|---|---:|
| CR7-DET | 七类表面缺陷，包括凹痕和夹杂 | 410 / 410 |
| GC10-DET | 十类金属表面缺陷，包括孔洞和折痕 | 230 / 230 |
| NEU-DET | 六类钢材表面缺陷，包括划痕和氧化铁皮压入 | 181 / 181 |
| KSDD2 | 单类工业表面缺陷，含无缺陷样本 | 233 / 1,004 |
| Aquarium | 七类水族馆动物 | 127 / 63 |
| MinneApple | 果园中的单个苹果，含遮挡目标 | 122 / 331 |
| RSOD | 航拍图像中的飞机、储油罐、操场和立交桥 | 140 / 138 |
| LoHi-WELD | 机器人焊缝的四类缺陷，含低分辨率和高分辨率视图 | 425 / 605 |

[原四集成绩](validation/benchmarks/cross-domain/fixed100-progress.csv) · [新增四集成绩](validation/benchmarks/cross-domain/expansion-progress.csv) · [数据来源、划分与评分方法](validation/benchmarks/cross-domain/README.md)

## COCO val2017 检测精度

输入 640 × 640，在全部 5,000 张验证图像上评估。每行按边界框 AP50:95 选出最佳轮次，AP50 和小目标 AP 都取自同一轮。表内 AP 均按百分制表示。

| 模型 | 完整参数量 | GFLOPs/图 | 最佳轮次 | AP50:95 | AP50 | 小目标 AP |
|---|---:|---:|---:|---:|---:|---:|
| [Bear v2 L](docs/models/BEAR_V2_L.md) | 397.79M | [1,894.22](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json) | 44 | **63.33** | 80.75 | 47.23 |
| [S · ConvNeXt-Small + ViT-S+/16](validation/training/legacy-s-spatial-20261125/README.md) | 45.27M | [298.73](validation/training/legacy-s-spatial-20261125/deploy-profile.json) | 71 | **57.93** | 75.71 | 40.33 |

计算量按部署模型对单张 640 × 640 图像执行一次前向推理统计，每次乘加计为 2 FLOPs。

[L 模型与第 44 轮检查点](docs/models/BEAR_V2_L.md) · [S 全部 87 轮结果](validation/training/legacy-s-spatial-20261125/epochs.csv)

## 工业缺陷微调

每格依次为验证集 / 独立测试集的边界框 AP50:95，输入为 640。各模型在两个划分上均使用该数据集选定的微调检查点。

粗体表示该数据集上最高的测试集 AP50:95。

| 模型 | CR7-DET | GC10-DET | NEU-DET | KSDD2 | 四集平均 |
|---|---:|---:|---:|---:|---:|
| Bear v2 S | 59.40 / 57.33 | 36.52 / 36.43 | 50.06 / 47.45 | 46.57 / 47.73 | 48.14 / 47.23 |
| Bear v2 L | 59.35 / 57.90 | 37.91 / 39.60 | 51.33 / 46.79 | 49.24 / **51.84** | 49.46 / 49.03 |
| YOLO26s | 55.89 / 53.48 | 32.48 / 36.20 | 44.55 / 42.16 | 33.02 / 22.24 | 41.49 / 38.52 |
| YOLO26m | 55.27 / 54.16 | 31.97 / 34.52 | 45.93 / 44.65 | 28.17 / 18.29 | 40.33 / 37.90 |
| YOLO26l | 55.29 / 53.76 | 27.92 / 32.27 | 47.21 / 43.90 | 29.12 / 17.34 | 39.88 / 36.82 |
| YOLO26x | 53.99 / 51.80 | 29.21 / 31.14 | 47.33 / 45.91 | 27.21 / 11.07 | 39.44 / 34.98 |
| RT-DETRv4-S | 59.27 / 57.57 | 36.27 / 37.61 | 50.16 / 44.87 | 42.07 / 43.22 | 46.94 / 45.82 |
| RT-DETRv4-M | 59.36 / 57.11 | 36.45 / 41.13 | 49.92 / 47.46 | 45.23 / 38.26 | 47.74 / 45.99 |
| RT-DETRv4-L | 60.11 / 57.79 | 36.72 / **41.64** | 51.45 / **47.71** | 44.83 / 47.17 | 48.28 / 48.58 |
| RT-DETRv4-X | 59.32 / **57.98** | 36.09 / 37.21 | 51.06 / 46.90 | 39.78 / 42.43 | 46.56 / 46.13 |

以上为耐心值 20 的基线。平均列为四个数据集等权的验证 / 测试 AP50:95。[八个数据集说明与固定 100 轮评分方法](validation/benchmarks/cross-domain/README.md)

原四个数据集的 40 组固定 100 轮实验已完成。Bear v2 L 的四数据集测试集平均 AP 为 49.03，AP50 为 80.63，在十个模型中排名第一。[固定 100 轮结果及与耐心值 20 的比较](validation/benchmarks/cross-domain/README.md#original-four-datasets-at-100-epochs)

[全部 40 组验证与测试 AP、AP50、AP75](validation/benchmarks/industrial-comparison.csv) · [Bear 与 YOLO 的评测方法及推理速度](validation/benchmarks/spatial-industrial-20261125/README.md) · [RT-DETRv4 评测方法与检查点](validation/benchmarks/rtdetrv4-industrial/README.md)

## 模型与权重

| 系列 | 架构与记录 |
|---|---|
| Bear v2 L | ConvNeXt-L 与 ViT-L/16 在四个深度交换特征。[第 44 轮配置与权重校验值](docs/models/BEAR_V2_L.md) |
| 空间融合 S | ConvNeXt-Small 与 ViT-S+/16 通过 96 通道交换特征。解码器宽度为 192，使用 600 个查询。[架构、检查点与计算量](validation/training/legacy-s-spatial-20261125/README.md) |

## 快速开始

[源码安装](docs/getting-started/INSTALL.zh-CN.md) · [L 模型配置](validation/training/legacy-l-mix-20261125/epoch44.yml) · [文档导航与历史实验](docs/README.md)

## 许可与致谢

项目基于 DEIMv2、DEIM、D-FINE、RT-DETR 与 DINOv3。使用时须遵守上游非商业条款及各权重的许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
