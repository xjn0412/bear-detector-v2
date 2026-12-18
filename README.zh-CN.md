# BEAR Detector v2

[English](README.md) · [模型](#模型) · [实测对比](#实测对比) · [网络结构](#网络结构) · [Docker](#docker) · [安装](#安装) · [命令行与 Python](docs/guides/BEAR.md) · [历史模型](HISTORY.zh-CN.md)

BEAR v2 支持目标检测、视频跟踪、微调和模型导出。三款模型均使用 640 × 640 输入。选择 **T** 可获得最高的 BEAR 吞吐量，**S** 在速度与精度之间折中，**L** 的 COCO 精度最高。

## 模型

| 模型 | 参数量 | GFLOPs | COCO mAP | 吞吐量（张/秒） | FP16 权重 |
|---|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | 18.53M | 84.07 | **53.37** | 421.9 | [bear2t.pt · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | 51.37M | 225.89 | **58.53** | 171.2 | [bear2s.pt · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |
| [BEAR v2 L](docs/models/BEAR_V2_L_CONCAT.md) | 342.96M | 1,415.84 | **62.37** | 48.8 | [bear2l.pt · 687.8 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) |

检测训练使用 COCO train2017 标注，主干使用预训练或蒸馏权重。表中的 COCO mAP 是用发布版 FP16 权重在全部 5,000 张 COCO val2017 图片上以 FP32 推理测得的检测框 mAP50–95。S 使用第 90 轮的 EMA 权重，训练时验证得分为 58.59，发布版复测为 58.53。

吞吐量在 RTX 4090 上使用 PyTorch FP16 自动混合精度、批量 16 测得。GFLOPs 按单张 640 × 640 图片计算，每次乘加计为两次浮点运算。[计算脚本](tools/profile_v2.py) · [分项统计](validation/benchmarks/v2-compute.json)

[T & S · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [L · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/SHA256SUMS) · [许可和第三方声明](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/BEAR-notices.zip)

## 实测对比

在包括 CR7-DET 和 KSDD2 在内的 14 个数据集上，**BEAR v2 L 在 15 款模型中排名第一**，平均 mAP50–95 为 61.96，mAP50 为 87.03。BEAR v2 S 和 H2-DETR-X 的 mAP50–95 分别为 60.99 和 59.74，位列第二和第三。

我们在每个数据集上分别微调各款模型，每次训练都从 COCO 权重开始。验证集 mAP 连续 10 轮未提高时停止训练，使用最佳权重评测留出集。

两列均为 14 个数据集的等权平均值。**mAP50–95** 对 IoU 阈值从 0.50 到 0.95、步长为 0.05 的检测框 AP 取平均。**mAP50** 使用 0.50 的 IoU 阈值。KSDD2 的检测框由缺陷掩码生成。每组实验使用一个随机种子，较小的差距可能随随机种子变化。

| 模型 | mAP50–95 ↑ | mAP50 ↑ |
|---|---:|---:|
| BEAR v2 L | **61.96** | **87.03** |
| BEAR v2 S | 60.99 | 86.05 |
| H2-DETR-X | 59.74 | 85.19 |
| H2-DETR-L | 59.65 | 84.90 |
| BEAR v2 T | 59.65 | 84.05 |
| H2-DETR-M | 59.42 | 84.63 |
| H2-DETR-S | 58.74 | 84.31 |
| RT-DETRv4-X | 58.62 | 82.11 |
| RT-DETRv4-L | 58.03 | 82.97 |
| RT-DETRv4-M | 56.69 | 82.47 |
| RT-DETRv4-S | 55.96 | 80.33 |
| YOLO26l | 52.45 | 81.05 |
| YOLO26s | 52.04 | 80.11 |
| YOLO26m | 51.59 | 79.93 |
| YOLO26x | 51.35 | 79.93 |

[评测方法与数据集](validation/benchmarks/transfer-20261218/README.md) · [总体精度](validation/benchmarks/transfer-20261218/summary.csv) · [全部 210 项结果](validation/benchmarks/transfer-20261218/scores.csv) · [逐轮记录](validation/benchmarks/transfer-20261218/epochs.csv)

### RTX 4090 推理性能

[![总体 mAP50–95 与 FP16 吞吐量](validation/benchmarks/transfer-20261218/tradeoff.svg)](validation/benchmarks/transfer-20261218/README.md#rtx-4090-inference)

<details>
<summary>全部 15 款模型的 FP16 和 FP32 测速结果</summary>

在 RTX 4090 上使用各模型的 COCO 权重和 640 × 640 输入测试前向推理。延迟使用批量 1，吞吐量使用批量 16。FP16 使用 PyTorch 自动混合精度，FP32 允许 TF32。计时不含数据预处理、外部后处理及跟踪。

| 模型 | FP16 ms ↓ | FP16 张/秒 ↑ | FP32 ms ↓ | FP32 张/秒 ↑ |
|---|---:|---:|---:|---:|
| BEAR v2 T | 19.13 | 421.9 | 16.32 | 220.6 |
| BEAR v2 S | 28.02 | 171.2 | 24.42 | 100.3 |
| BEAR v2 L | 27.71 | 48.8 | 44.88 | 24.8 |
| YOLO26s | **9.52** | **1328.0** | **7.89** | **815.5** |
| YOLO26m | 9.82 | 598.8 | 8.71 | 327.7 |
| YOLO26l | 13.60 | 496.4 | 12.46 | 270.1 |
| YOLO26x | 13.66 | 267.0 | 12.22 | 139.9 |
| RT-DETRv4-S | 14.68 | 628.9 | 11.76 | 504.9 |
| RT-DETRv4-M | 18.02 | 382.8 | 14.98 | 286.4 |
| RT-DETRv4-L | 21.85 | 370.8 | 17.49 | 219.0 |
| RT-DETRv4-X | 25.72 | 228.8 | 20.28 | 128.5 |
| H2-DETR-S | 15.85 | 621.1 | 13.03 | 326.4 |
| H2-DETR-M | 16.15 | 411.0 | 13.59 | 222.8 |
| H2-DETR-L | 19.12 | 312.5 | 15.57 | 157.9 |
| H2-DETR-X | 19.10 | 217.1 | 14.62 | 110.4 |

[吞吐量 CSV](validation/benchmarks/transfer-20261218/throughput.csv)

</details>

## 网络结构

[![BEAR v2 双分支主干、三尺度融合和检测解码器](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

CNN 提取局部细节，视觉 Transformer（ViT）提供三个深度的特征。浅层特征上采样后与 CNN 特征拼接，形成 P3。中层和深层特征分别生成 P4 和 P5。三个尺度经双向融合后，DEIM 解码器使用 300 个目标查询预测类别和检测框。

## Docker

CUDA 13 镜像在 `/opt/bear/weights` 中内置 T、S、L 三款 FP16 权重，无需另行下载或挂载权重。镜像支持离线推理、内置跟踪器和 ONNX 导出。使用 NVIDIA GPU 运行示例，结果保存在当前目录下的 `runs/predict/`。

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:v2.2.0
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:v2.2.0 \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

[CPU 推理、挂载数据集与可选的 TensorRT 和 Ultralytics 跟踪器](docs/getting-started/DOCKER_V2.md)

## 安装

请使用 Python 3.10 及以上版本，并提前安装相互兼容的 PyTorch 和 torchvision。首次运行会自动下载所选权重并校验 SHA-256。

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=bear2t.pt source=assets/bear-input.jpg
```

标注图和 `results.jsonl` 保存在 `runs/predict/`。仅使用检测、训练和内置跟踪器时，可使用 `python -m pip install -e .` 安装。

## 命令行

```bash
bear predict model=bear2l.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

使用 `python -m pip install -e ".[tracking]"` 安装扩展跟踪器。选择 `tracker=ultralytics-tracker` 可结合 BEAR 的 P3 特征保持目标 ID。还可选择 `bytetrack`、`botsort` 或默认的 `bear`。[跟踪器选择](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 精度和速度](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

```python
from bear import BEAR

model = BEAR("bear2l.pt")
result = model.predict("assets/bear-input.jpg", conf=0.35)[0]
print(result["detections"])

for frame in model.track("video.mp4", tracker="bear", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

last = BEAR("bear2s.pt").train(data="data.yaml", epochs=30, batch=8, lr0=1e-4, device=0)
detector = BEAR(last)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

训练支持 YOLO 检测数据集 YAML 和 COCO 2017 目录，需要 CUDA。推理和跟踪也支持 CPU。[数据集、输出与部署](docs/guides/BEAR.md) · [文档导航](docs/README.md)

## 许可

BEAR 使用 DEIMv2、DEIM、D-FINE、RT-DETR、DINOv3 和 TinyFormer 的相关组件。使用时请遵守上游非商业条款及权重许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
