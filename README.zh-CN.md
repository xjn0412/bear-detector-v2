# BEAR Detector v2

**基于 PyTorch 的目标检测与视频跟踪** · [English](README.md) · [安装](#安装) · [实测对比](#实测对比) · [命令行与 Python](docs/guides/BEAR.md) · [Docker](#docker) · [历史模型](HISTORY.zh-CN.md)

## 模型

**bear2t.pt** 参数量较小，**bear2s.pt** 在 COCO 上的检测精度更高。两款模型均使用 640 × 640 输入，输出原图像素坐标。

| 模型 | 主干网络 | 参数量 | 轮次 | 训练 mAP50–95 | 发布版 mAP50–95 | FP16 权重 |
|---|---|---:|---:|---:|---:|---|
| [bear2t.pt](docs/models/BEAR_V2_T.md) | ViT-T+ 与局部 CNN | 18.53M | 131 | 53.36 | **53.37** | [下载 · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [bear2s.pt](docs/models/BEAR_V2_S_CN33.md) | ConvNeXt-S + ViT-S+ | 51.37M | 90 | 58.59 | **58.53** | [下载 · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |

两款模型均以 FP16 格式发布，可直接用于推理、跟踪、微调和导出。表中列出所选轮次的 EMA 验证成绩及发布权重在全部 5,000 张 COCO val2017 图片上的独立复测成绩。检测训练使用 COCO train2017 标注及预训练或蒸馏主干。点击模型名称可查看逐轮记录。

[SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [许可和第三方声明](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/BEAR-notices.zip)

## Docker

镜像内含两款 FP16 模型、内置跟踪器和 ONNX 导出工具，可离线推理。使用 NVIDIA GPU 运行示例，结果保存在当前目录下的 `runs/predict/`。

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:cu130
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:cu130 \
  bear predict model=bear2s.pt source=/opt/bear/assets/bear-input.jpg half=true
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

## 实测对比

每款模型在八个数据集上分别微调。验证集检测框 AP 连续 10 轮未提高时停止训练，再用最佳权重评测留出集。**平均 AP** 为八项 mAP50–95 的等权平均值，**工业 AP** 为 NEU-DET、PCB 和 GC10-DET 三项的等权平均值。每组实验使用一个随机种子，精度评测使用 FP32 并启用 TF32。

| 模型 | 平均 AP ↑ | 工业 AP ↑ | AP50 ↑ | FP16 ms ↓ | FP16 张/秒 ↑ |
|---|---:|---:|---:|---:|---:|
| BEAR v2 S | **64.00** | **39.66** | **87.36** | 28.02 | 171.2 |
| BEAR v2 T | 61.31 | 35.79 | 83.72 | 19.13 | 421.9 |
| RT-DETRv4-L | 61.10 | 36.68 | 83.82 | 21.85 | 370.8 |
| RT-DETRv4-X | 60.59 | 39.10 | 81.93 | 25.72 | 228.8 |
| RT-DETRv4-M | 59.32 | 35.15 | 82.70 | 18.02 | 382.8 |
| RT-DETRv4-S | 58.79 | 32.63 | 80.77 | 14.68 | 628.9 |
| YOLO26x | 57.44 | 35.15 | 84.65 | 13.66 | 267.0 |
| YOLO26l | 57.36 | 36.44 | 84.30 | 13.60 | 496.4 |
| YOLO26m | 56.99 | 33.85 | 83.90 | 9.82 | 598.8 |
| YOLO26s | 56.38 | 32.69 | 82.41 | **9.52** | **1328.0** |

使用各模型的 COCO 权重，在同一张 RTX 4090 上以 640 × 640 输入测试 PyTorch 前向。延迟为单张耗时，吞吐量以每批 16 张测试。FP16 使用自动混合精度，FP32 允许 TF32。计时不含数据预处理、外部后处理及跟踪。

[![精度和 FP16 吞吐量](validation/benchmarks/transfer-20261218/tradeoff.svg)](validation/benchmarks/transfer-20261218/README.md)

<details>
<summary>各数据集检测框 AP</summary>

| 模型 | NEU-DET | PCB | GC10-DET | Aquarium | 非洲野生动物 | BCCD | 药片 | Penn–Fudan | 平均 AP ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 S | 40.26 | 39.32 | 39.39 | **55.24** | **89.16** | **63.92** | **93.77** | 90.96 | **64.00** |
| BEAR v2 T | **41.30** | 29.64 | 36.44 | 49.83 | 87.40 | 63.09 | 93.01 | 89.80 | 61.31 |
| RT-DETRv4-L | 39.04 | 35.62 | 35.37 | 49.80 | 87.87 | 56.97 | 92.40 | **91.74** | 61.10 |
| RT-DETRv4-X | 40.00 | 37.23 | **40.07** | 51.29 | 88.03 | 45.48 | 92.48 | 90.13 | 60.59 |
| RT-DETRv4-M | 41.22 | 29.48 | 34.75 | 49.65 | 86.10 | 56.93 | 90.63 | 85.81 | 59.32 |
| RT-DETRv4-S | 37.71 | 21.69 | 38.48 | 48.41 | 85.57 | 58.67 | 90.32 | 89.48 | 58.79 |
| YOLO26x | 32.57 | 40.48 | 32.39 | 49.35 | 81.00 | 58.66 | 86.33 | 78.74 | 57.44 |
| YOLO26l | 34.44 | **41.10** | 33.78 | 47.44 | 76.49 | 60.53 | 87.59 | 77.53 | 57.36 |
| YOLO26m | 33.59 | 38.80 | 29.15 | 47.51 | 78.76 | 60.35 | 86.96 | 80.83 | 56.99 |
| YOLO26s | 33.16 | 31.13 | 33.77 | 45.98 | 79.62 | 57.98 | 87.06 | 82.35 | 56.38 |

</details>

<details>
<summary>FP16 与 FP32 推理性能</summary>

| 模型 | FP16 ms ↓ | FP16 张/秒 ↑ | FP32 ms ↓ | FP32 张/秒 ↑ |
|---|---:|---:|---:|---:|
| BEAR v2 T | 19.13 | 421.9 | 16.32 | 220.6 |
| BEAR v2 S | 28.02 | 171.2 | 24.42 | 100.3 |
| YOLO26s | **9.52** | **1328.0** | **7.89** | **815.5** |
| YOLO26m | 9.82 | 598.8 | 8.71 | 327.7 |
| YOLO26l | 13.60 | 496.4 | 12.46 | 270.1 |
| YOLO26x | 13.66 | 267.0 | 12.22 | 139.9 |
| RT-DETRv4-S | 14.68 | 628.9 | 11.76 | 504.9 |
| RT-DETRv4-M | 18.02 | 382.8 | 14.98 | 286.4 |
| RT-DETRv4-L | 21.85 | 370.8 | 17.49 | 219.0 |
| RT-DETRv4-X | 25.72 | 228.8 | 20.28 | 128.5 |

</details>

[评测方法与代码](validation/benchmarks/transfer-20261218/README.md) · [吞吐量 CSV](validation/benchmarks/transfer-20261218/throughput.csv) · [全部 80 项结果](validation/benchmarks/transfer-20261218/scores.csv) · [汇总 CSV](validation/benchmarks/transfer-20261218/summary.csv)

## 命令行

```bash
bear predict model=bear2s.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

使用 `python -m pip install -e ".[tracking]"` 安装扩展跟踪器。选择 `tracker=ultralytics-tracker` 可结合 BEAR 的 P3 特征保持目标 ID。还可选择 `bytetrack`、`botsort` 或默认的 `bear`。[跟踪器选择](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 精度和速度](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

```python
from bear import BEAR

model = BEAR("bear2s.pt")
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
