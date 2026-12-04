# Bear Detector v2 documentation · 文档导航

[English homepage](../README.md) · [中文首页](../README.zh-CN.md) · [Validation records / 验证记录](../validation/README.md)

| Task / 主题 | Guide or evidence / 文档与数据 |
|---|---|
| Compare S and L at 640 / 对比 S 与 L | [COCO results and model records](../README.md) · [中文首页](../README.zh-CN.md) |
| Bear v2 L · epoch 44 | [Checkpoint size and checksum](models/BEAR_V2_L.md) · [Configuration](../validation/training/legacy-l-mix-20261125/epoch44.yml) · [Epoch history](../validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) |
| Bear v2 S · epoch 105 | [COCO metrics](../validation/benchmarks/transfer-20261202/coco-checkpoints.csv) · [December transfer results](../validation/benchmarks/transfer-20261202/README.md) |
| Bear v2 S · original spatial model / 初版空间融合模型 | [Architecture and profile](../validation/training/legacy-s-spatial-20261125/README.md) · [87 epochs](../validation/training/legacy-s-spatial-20261125/epochs.csv) |
| S exchange and RTX 5090 latency / S 交换与推理延迟 | [Epoch-112 ablation and timing protocol](../validation/training/s-exchange-20261130/README.md) |
| Transfer rankings / 迁移学习排名 | [Ten shared datasets](../validation/benchmarks/combined-rankings.csv) · [All validation and test records](../validation/benchmarks/combined-records.csv) |
| Compare industrial fine-tuning / 对比工业缺陷微调 | [Validation, test, latency and throughput](../validation/benchmarks/spatial-industrial-20261125/README.md) |
| Train the earlier pooled-context family / 训练早期池化上下文模型 | [Architecture, precision and commands](models/ARCHITECTURE_V2.md) · [COCO training policy](benchmarks/V2_COCO_TRAINING.md) · [Batch capacity](benchmarks/V2_BATCH_CAPACITY.md) |
| Check the pooled-context implementation / 查看早期模型验证 | [Numerical checks and compute profile](../validation/v2/README.md) |

[Archived native-640 training experiment](../validation/training/native640-l-20261126/README.md)

## Stable v1 reference · v1 参考资料

The following guides document the original Bear v1 releases, images and deployment benchmarks. / 以下指南对应 v1 的权重、镜像及部署评测。

| Topic / 主题 | English | 简体中文 |
|---|---|---|
| Ready-made Docker environment / Docker环境 | [Docker](getting-started/DOCKER.md) | [Docker指南](getting-started/DOCKER.zh-CN.md) |
| Source installation / 源码安装 | [Installation](getting-started/INSTALL.md) | [安装](getting-started/INSTALL.zh-CN.md) |
| Models, parameters and results / 模型、参数与结果 | [Model zoo](models/MODEL_ZOO.md) | [模型列表](models/MODEL_ZOO.zh-CN.md) |
| Download weights / 权重下载 | [Weights](models/WEIGHTS.md) | [权重](models/WEIGHTS.zh-CN.md) |
| COCO / YOLO fine-tuning / 微调 | [Fine-tuning](guides/FINETUNE.md) | [微调](guides/FINETUNE.zh-CN.md) |
| PyTorch prediction / PyTorch预测 | [Inference](guides/INFERENCE.md) | [推理](guides/INFERENCE.zh-CN.md) |
| ONNX / TensorRT export / 导出 | [Export](guides/EXPORT.md) | [导出](guides/EXPORT.zh-CN.md) |
| Architecture and precision / 架构与精度策略 | [Architecture](models/ARCHITECTURE.md) | [架构](models/ARCHITECTURE.zh-CN.md) |
| Benchmark protocol / 基准方法 | [Benchmarks](benchmarks/BENCHMARKS.md) | [基准](benchmarks/BENCHMARKS.zh-CN.md) |
| Comparison graphs, leaderboard and analysis / 比较图、排行榜与分析 | [Comparison](benchmarks/COMPARISON.md) | [比较](benchmarks/COMPARISON.zh-CN.md) |
| Fine-tuning benchmarks / 微调比较 | [B/L · three datasets](benchmarks/BEAR_L_TRANSFER.md) · [YOLO50/100](benchmarks/YOLO_LONG_BUDGET.md) | [B/L · 三组数据](benchmarks/BEAR_L_TRANSFER.zh-CN.md) · [YOLO50/100](benchmarks/YOLO_LONG_BUDGET.zh-CN.md) |
| Verified behavior and limits / 验证范围 | [Verification](benchmarks/VERIFICATION.md) | [验证](benchmarks/VERIFICATION.zh-CN.md) |

Shared references / 通用索引:

- [Command catalog / 命令索引](reference/TOOLS.md)
- [Repository map / 仓库结构](reference/REPOSITORY.md)
- [Epoch history / 逐轮记录](benchmarks/TRAINING_HISTORY.md)
- [Release notes / 发布说明](reference/RELEASE_NOTES.md)
- [Raw validation evidence / 原始验证资料](../validation/README.md)
- [Contributing / 贡献指南](../CONTRIBUTING.md)

The v1 releases include the selected T/S/B/L EMA weights. / v1 发布页提供 T/S/B/L 的最佳 EMA 权重。

Layout follows task-oriented documentation and model-zoo conventions used by [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [EdgeCrafter / ECDet](https://github.com/Intellindust-AI-Lab/EdgeCrafter) and [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2); this does not imply their code or licensing was copied.

- [FLOPs methodology / 计算量口径](benchmarks/COMPLEXITY.md) · [中文](benchmarks/COMPLEXITY.zh-CN.md)
- [Weight size audit / 权重大小审计](models/WEIGHT_SIZE.md) · [中文](models/WEIGHT_SIZE.zh-CN.md)

- [Final RTX5090 latency, memory and deployment accuracy](benchmarks/DEPLOYMENT5090.md) · [最终部署验证与测速](benchmarks/DEPLOYMENT5090.zh-CN.md)
