# BEAR Detector v2

**基于 PyTorch 的目标检测与视频跟踪** · [English](README.md) · [实测对比](#实测对比) · [命令行与 Python](docs/guides/BEAR.md) · [Docker](docs/getting-started/DOCKER_V2.md) · [历史模型](HISTORY.zh-CN.md)

## 模型

**bear2t.pt** 参数量较小，**bear2s.pt** 在 COCO 上的检测精度更高。两款模型均使用 640 × 640 输入，输出原图像素坐标。

| 模型 | 主干网络 | 参数量 | 轮次 | 训练 mAP50–95 | 发布版 mAP50–95 | FP16 权重 |
|---|---|---:|---:|---:|---:|---|
| [bear2t.pt](docs/models/BEAR_V2_T.md) | ViT-T+ 与局部 CNN | 18.53M | 131 | 53.36 | **53.37** | [37.4 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/bear2t-fp16/checkpoint) |
| [bear2s.pt](docs/models/BEAR_V2_S_CN33.md) | ConvNeXt-S + ViT-S+ | 51.37M | 90 | 58.59 | **58.53** | [103.3 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/bear2s-fp16/checkpoint) |

两款模型均以 FP16 格式发布，可直接用于推理、跟踪、微调和导出。表中列出所选轮次的 EMA 验证成绩及发布权重在全部 5,000 张 COCO val2017 图片上的独立复测成绩。检测训练使用 COCO train2017 标注及预训练或蒸馏主干。点击模型名称可查看逐轮记录。

## 实测对比

在同一张 RTX 4090 上以 640 × 640 输入测试 PyTorch 前向。延迟为单张耗时，吞吐量为批量 16 时每秒处理的图片数。FP16 使用自动混合精度，FP32 允许 TF32。计时不含数据预处理、外部后处理及跟踪。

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

[评测方法与代码](validation/benchmarks/transfer-20261218/README.md) · [吞吐量 CSV](validation/benchmarks/transfer-20261218/throughput.csv)

## 安装

请使用 Python 3.10 及以上版本，并提前安装相互兼容的 PyTorch 和 torchvision。首次运行会通过 Git 自动下载权重并校验 SHA-256，需要仓库读取权限。

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export,tracking]"
bear predict model=bear2t.pt source=assets/bear-input.jpg
```

标注图和 `results.jsonl` 保存在 `runs/predict/`。仅使用检测、训练和内置跟踪器时，可使用 `python -m pip install -e .` 安装。

## 命令行

```bash
bear predict model=bear2s.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=ultralytics-tracker
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

使用 `tracker=ultralytics-tracker` 可结合 BEAR 的 P3 特征保持目标 ID。还可选择 `bytetrack`、`botsort` 或默认的 `bear`。[跟踪器选择](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 精度和速度](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/bear-input.jpg", conf=0.35)[0]
print(result["detections"])

for frame in model.track("video.mp4", tracker="ultralytics-tracker", stream=True, save=True):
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
