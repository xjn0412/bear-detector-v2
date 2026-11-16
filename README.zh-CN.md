# 🐻 Bear Detector v2

[English](README.md) | [简体中文](README.zh-CN.md) · [稳定版 v1](https://github.com/xjn0412/bear-detector/tree/main) · [架构与训练说明](docs/models/ARCHITECTURE_V2.md)

**完整 P2–P5 FPN/PAN、四尺度池化上下文注意力，以及四尺度查询解码器。**

v2 在此**独立私有仓库**中开发。未经作者明确授权，不公开代码、检查点或训练记录。稳定版 v1 保留在 [bear-detector](https://github.com/xjn0412/bear-detector)；v1 检测权重与 v2 架构不兼容。


**正式 COCO 训练：** L → B → S → T；8 张 RTX5090，每卡 batch4、全局 batch32、累积1，最多100轮、patience20。保留完整 P2 neck 和 AMP/FP32 数值保护。

| L 轮次 | 全局 batch | EMA mAP50:95 | mAP50 | 训练＋验证耗时 |
|---|---:|---:|---:|---:|
| 1 | 8 | 49.32% | 66.13% | 90.0 分钟 |
| 2 | 32 | 51.76% | 68.82% | 24.5 分钟 |
| 3 | 32 | **53.95%** | **71.27%** | 25.0 分钟 |

记录截至北京时间2026-11-17；最终结果及 v2 发布权重尚未完成。这是同一次恢复训练的轨迹，不是独立 batch 精度对照。[训练策略](docs/benchmarks/V2_COCO_TRAINING.md) · [batch 容量实测](docs/benchmarks/V2_BATCH_CAPACITY.md) · [逐轮记录](validation/training/v2-private-migration-20261117/L-epochs.csv)。

| 组件 | v2 配置 |
|---|---|
| 主干 | DINOv3 预训练 ConvNeXt T/S/B/L，输出四尺度 |
| 上下文 | 每尺度池化至20×20；共1600 tokens；两层256维、8头注意力 |
| 颈部 | 完整 P2–P5 自顶向下 FPN、自底向上 PAN，通道256 |
| 解码器 | 6层、300 queries；四尺度采样点4/4/2/2 |
| 数值保护 | 投影、上下文、解码器与损失 FP32；CNN/颈部使用检查后的 FP16 AMP；动态缩放与持续 FP32 回退 |
| V2-L，输入640 | **783.99 GFLOPs/图；完整224.53M /部署223.16M 参数** |

检测特征保持160²/80²/40²/20²，仅上下文分支池化。敏感运算在执行前进入 FP32；推理首个输入同时比较 AMP 与 FP32 的特征误差，因为下溢也可能产生有限的零值。这些保护不代表任意数据均无溢出、下溢，也不代表精度必然一致。

[架构、精度策略、初始化与训练命令](docs/models/ARCHITECTURE_V2.md)。配置：[Tiny](configs/V2-T.yml)、[Small](configs/V2-S.yml)、[Base](configs/V2-B.yml)、[Large](configs/V2-L.yml)。静态模板保留保守的 batch8 默认值；正式队列通过 `training-batch.json` 使用全局 batch32，并启用主干梯度检查点。v1 检测权重及现有已发布 Docker 镜像不包含此新架构。

[验证证据](validation/v2/README.md) · [原文档](docs/README.md) · [许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)

Bear Detector 因作者喜欢熊而得名，也是七年计算机视觉经历的纪念，希望未来能找到人生目标。v2 继续基于 DEIMv2 / DEIM / D-FINE / RT-DETR 与 DINOv3 集成；上游非商业及权重许可条款继续适用。
