# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [权重下载](https://github.com/xjn0412/bear-detector-v2/releases) · [文档导航](docs/README.md) · [验证记录](validation/README.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 是私有目标检测项目。空间融合模型将 ConvNeXt 的局部细节与 DINOv3 ViT 的图像块特征融合，再交给 P2–P5 四尺度查询解码器。检测训练使用 COCO train2017，主干使用外部预训练权重。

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

| 数据集 | Bear v2 S | Bear v2 L | YOLO26s | YOLO26m | YOLO26l | YOLO26x |
|---|---:|---:|---:|---:|---:|---:|
| CR7-DET | 59.40 / 57.33 | 59.35 / 57.90 | 55.89 / 53.48 | 55.27 / 54.16 | 55.29 / 53.76 | 53.99 / 51.80 |
| GC10-DET | 36.52 / 36.43 | 37.91 / 39.60 | 32.48 / 36.20 | 31.97 / 34.52 | 27.92 / 32.27 | 29.21 / 31.14 |
| NEU-DET | 50.06 / 47.45 | 51.33 / 46.79 | 44.55 / 42.16 | 45.93 / 44.65 | 47.21 / 43.90 | 47.33 / 45.91 |
| KSDD2 | 46.57 / 47.73 | 49.24 / 51.84 | 33.02 / 22.24 | 28.17 / 18.29 | 29.12 / 17.34 | 27.21 / 11.07 |

| 数据集 | RT-DETRv4-S | RT-DETRv4-M | RT-DETRv4-L | RT-DETRv4-X |
|---|---:|---:|---:|---:|
| CR7-DET | 59.27 / 57.57 | 59.36 / 57.11 | 60.11 / 57.79 | 59.32 / 57.98 |
| GC10-DET | 36.27 / 37.61 | 36.45 / 41.13 | 36.72 / 41.64 | 36.09 / 37.21 |
| NEU-DET | 50.16 / 44.87 | 49.92 / 47.46 | 51.45 / 47.71 | 51.06 / 46.90 |
| KSDD2 | 42.07 / 43.22 | 45.23 / 38.26 | 44.83 / 47.17 | 39.78 / 42.43 |

[评测方法、划分大小与全部六个模型](validation/benchmarks/spatial-industrial-20261125/README.md) · [全部 24 组精度、延迟与吞吐量](validation/benchmarks/spatial-industrial-20261125/comparison.csv) · [RT-DETRv4 S、M、L、X 微调评测结果](validation/benchmarks/rtdetrv4-industrial/README.md)

## 模型与权重

| 系列 | 架构与记录 |
|---|---|
| Bear v2 L | ConvNeXt-L 与 ViT-L/16 在四个深度交换特征。[第 44 轮配置与权重校验值](docs/models/BEAR_V2_L.md) |
| 空间融合 S | ConvNeXt-Small 与 ViT-S+/16 通过 96 通道交换特征。解码器宽度为 192，使用 600 个查询。[架构、检查点与计算量](validation/training/legacy-s-spatial-20261125/README.md) |

## 快速开始

[源码安装](docs/getting-started/INSTALL.zh-CN.md) · [L 模型配置](validation/training/legacy-l-mix-20261125/epoch44.yml) · [文档导航与历史实验](docs/README.md)

## 许可与致谢

项目基于 DEIMv2、DEIM、D-FINE、RT-DETR 与 DINOv3。使用时须遵守上游非商业条款及各权重的许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
