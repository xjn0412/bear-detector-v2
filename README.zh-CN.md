# BEAR Detector v2

**基于 PyTorch 的目标检测与视频跟踪** · [English](README.md) · [命令行与 Python](docs/guides/BEAR.md) · [Docker](docs/getting-started/DOCKER_V2.md) · [历史模型](HISTORY.zh-CN.md)

## 模型

**bear2t.pt** 参数量较小，**bear2s.pt** 在 COCO 上的检测精度更高。两款模型均使用 640 × 640 输入，输出原图像素坐标。

| 模型 | 主干网络 | 参数量 | 轮次 | mAP50–95 | AP50 | AP75 | 小目标 AP | 权重 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [bear2t.pt](docs/models/BEAR_V2_T.md) | ViT-T+ 与局部 CNN | 18.53M | 131 | **53.36** | 70.57 | 57.96 | 34.75 | [74.6 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/t-coco-20261218/checkpoint) |
| [bear2s.pt](docs/models/BEAR_V2_S_CN33.md) | ConvNeXt-S + ViT-S+ | 51.37M | 90 | **58.59** | 76.12 | 63.88 | 40.16 | [206.2 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/s-cn33-20261218/checkpoint) |

表中数据来自所选轮次的 EMA 验证记录，采用 COCO val2017 边界框 AP，满分为 100。检测训练使用 COCO train2017 标注，主干使用预训练或蒸馏权重。发布权重经 FP32 独立复测，T 为 **53.37**，S 为 **58.54**。点击模型名称可查看逐轮记录及复测命令。

## 安装

请使用 Python 3.10 及以上版本，并提前安装相互兼容的 PyTorch 和 torchvision。首次运行会通过 Git 自动下载权重并校验 SHA-256，需要仓库读取权限。

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=bear2t.pt source=assets/bear-input.jpg
```

标注图和 `results.jsonl` 保存在 `runs/predict/`。无需导出时，可使用 `python -m pip install -e .` 安装。

## 命令行

```bash
bear predict model=bear2s.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 device=0
bear export model=bear2s.pt format=onnx
bear export model=bear2s.pt format=pt half=true
```

使用 `half=true` 可在 CUDA 推理与跟踪中启用混合精度。导出 PT 时，同一参数可将文件大小减半。[FP16 精度实测](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model("assets/bear-input.jpg", conf=0.35)[0]
print(result["detections"])

for frame in model.track("video.mp4", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

last = BEAR("bear2s.pt").train(data="data.yaml", epochs=30, batch=8, device=0)
detector = BEAR(last)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

训练支持 YOLO 检测数据集 YAML 和 COCO 2017 目录，需要 CUDA。推理和跟踪也支持 CPU。[数据集、输出与部署](docs/guides/BEAR.md) · [文档导航](docs/README.md)

## 许可

BEAR 使用 DEIMv2、DEIM、D-FINE、RT-DETR、DINOv3 和 TinyFormer 的相关组件。使用时请遵守上游非商业条款及权重许可。[许可证](LICENSE.md) · [第三方声明](THIRD_PARTY.md)
