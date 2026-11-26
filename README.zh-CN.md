# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [文档导航](docs/README.md) · [验证记录](validation/README.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 是私有目标检测项目。空间融合模型将 ConvNeXt 的局部细节与 DINOv3 ViT 的图像块特征融合，再交给 P2–P5 四尺度查询解码器。检测训练使用 COCO train2017，主干使用外部预训练权重。

## COCO val2017 检测精度

输入 640 × 640，在全部 5,000 张验证图像上评估。每行按边界框 AP50:95 选出最佳轮次，AP50 和小目标 AP 都取自同一轮。表内 AP 均按百分制表示。

| 历史空间融合模型 | 完整参数量 | 最佳轮次 | AP50:95 | AP50 | 小目标 AP |
|---|---:|---:|---:|---:|---:|
| [L · 768 通道检测头](validation/training/legacy-l-mix-20261125/README.md) | 397.79M | 44 | **63.33** | 80.75 | 47.23 |
| [L · P2–P5 混合检测头](validation/training/legacy-l-mix-20261125/mix-epochs.csv) | 408.04M | 49 | 63.26 | 80.65 | 47.02 |
| [S · ConvNeXt-Small + ViT-S+/16](validation/training/legacy-s-spatial-20261125/README.md) | 45.27M | 71 | **57.93** | 75.71 | 40.33 |

两个 L 属于同一条训练路线，混合头分支记录到第 58 轮。S 记录到第 87 轮，部署模型为 **44.47M 参数、298.73 GFLOPs**。[L 训练分支与检查点](validation/training/legacy-l-mix-20261125/README.md) · [S 逐轮结果](validation/training/legacy-s-spatial-20261125/epochs.csv)

### 双分支原生 640 的 L 实验

轻量化 L 使用 ConvNeXt-Tiny 与 ViT-S/16，两路输入均为 640 × 640。部署模型为 **38.95M 参数、164.77 GFLOPs**。11 月 26 日的快照中，峰值学习率 2e-4 的实验记录到第 42 轮，第 42 轮取得最高 **53.98 AP**。学习率 1e-4 的实验记录到第 46 轮，第 43 轮取得最高 **52.94 AP**。[两组逐轮结果与计算量](validation/training/native640-l-20261126/README.md)

## 工业缺陷微调

每格依次为验证集 / 独立测试集的边界框 AP50:95，输入为 640。各模型在两个划分上均使用该数据集选定的微调检查点。

| 数据集 | Bear v2 S | Bear v2 L | YOLO26x |
|---|---:|---:|---:|
| CR7-DET | 59.40 / 57.33 | 59.35 / 57.90 | 53.99 / 51.80 |
| GC10-DET | 36.52 / 36.43 | 37.91 / 39.60 | 29.21 / 31.14 |
| NEU-DET | 50.06 / 47.45 | 51.33 / 46.79 | 47.33 / 45.91 |
| KSDD2 | 46.57 / 47.73 | 49.24 / 51.84 | 27.21 / 11.07 |

[评测方法、划分大小与全部六个模型](validation/benchmarks/spatial-industrial-20261125/README.md) · [全部 24 组精度、延迟与吞吐量](validation/benchmarks/spatial-industrial-20261125/comparison.csv)

## 模型与权重

| 系列 | 架构与记录 |
|---|---|
| 空间融合 L | ConvNeXt-L 的细节分支在四个深度与 ViT-L/16 交换特征。[主干、混合头配置与权重 SHA-256](validation/training/legacy-l-mix-20261125/README.md) |
| 空间融合 S | ConvNeXt-Small 与 ViT-S+/16 通过 96 通道交换特征。解码器宽度为 192，使用 600 个查询。[架构、检查点与计算量](validation/training/legacy-s-spatial-20261125/README.md) |
| 双分支原生 640 的 L | Tiny + ViT-S 主干接入 192 通道、300 个查询的解码器。[实验记录](validation/training/native640-l-20261126/README.md) |
| 早期池化上下文 T/S/B/L | ConvNeXt 接池化注意力和完整 P2–P5 特征金字塔。L 有 224.53M 完整参数，计算量为 783.99 GFLOPs。[架构与配置](docs/models/ARCHITECTURE_V2.md) · [L 前三轮验证](validation/training/v2-private-migration-20261117/L-epochs.csv) |

空间融合模型权重保存在私有训练环境中。L 的清单提供了归档权重的哈希。已公开的检测权重见 [Bear v1 发布页](https://github.com/xjn0412/bear-detector/releases)。

## 快速开始

训练池化上下文模型时，先按[源码安装指南](docs/getting-started/INSTALL.zh-CN.md)安装依赖，在 [L 配置](configs/V2-L.yml)中设置 COCO 路径，并准备好 DINOv3 主干权重。以下命令从克隆私有仓库开始。

```bash
git clone https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python tools/initialize.py --config configs/V2-L.yml --pretrained --output weights/v2-l-initial.pt
torchrun --standalone --nproc_per_node=8 tools/train_v2.py --config configs/V2-L.yml --checkpoint weights/v2-l-initial.pt --amp auto
```

[精度策略与训练选项](docs/models/ARCHITECTURE_V2.md) · [批大小测试](docs/benchmarks/V2_BATCH_CAPACITY.md) · [实现验证](validation/v2/README.md)

## 作者的话

Bear Detector 因作者喜欢熊而得名，也是七年计算机视觉经历的纪念，寄托着找到人生目标的愿望。

## 许可与致谢

项目基于 DEIMv2、DEIM、D-FINE、RT-DETR 与 DINOv3。使用时须遵守上游非商业条款及各权重的许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
