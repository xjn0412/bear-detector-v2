# BEAR Detector v2

**Object detection and video tracking in PyTorch** · [简体中文](README.zh-CN.md) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md)

## Models

Choose **T** for the smaller model or **S** for higher COCO accuracy. Both accept 640 × 640 inputs and return boxes in the original image coordinates.

| Model | Backbone | Params | Epoch | mAP50–95 | AP50 | AP75 | AP small | Weights |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | ViT-T+ with local CNN | 18.53M | 131 | **53.36** | 70.57 | 57.96 | 34.75 | [74.6 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/t-coco-20261218/checkpoint) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | ConvNeXt-S + ViT-S+ | 51.37M | 90 | **58.59** | 76.12 | 63.88 | 40.16 | [206.2 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/s-cn33-20261218/checkpoint) |

Scores are COCO val2017 box AP from the selected EMA epochs, on a 0–100 scale. The detectors use COCO train2017 annotations and pretrained or distilled backbones. Independent FP32 evaluations of the packaged weights scored **53.37** for T and **58.54** for S. Each model page links to the full training log and evaluation command.

## Install

Use Python 3.10+ with a matching PyTorch and torchvision installation. Clone the repository with Git access so the first run can fetch and verify the selected weights.

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=t source=assets/bear-input.jpg
```

Open `runs/predict/` for the annotated image and `results.jsonl`. For detection and training alone, install with `python -m pip install -e .`.

## Command line

```bash
bear predict model=s source=images/ conf=0.35
bear track model=t source=video.mp4
bear train model=s data=data.yaml epochs=30 batch=8 device=0
bear export model=s format=onnx
```

## Python

```python
from bear import BEAR

model = BEAR("s")
result = model("assets/bear-input.jpg", conf=0.35)[0]
print(result["detections"])

for frame in model.track("video.mp4", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

last = BEAR("s").train(data="data.yaml", epochs=30, batch=8, device=0)
detector = BEAR(last)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

Training supports YOLO detection YAML and COCO 2017 directories on CUDA. Prediction and tracking also run on CPU. [Dataset layout, output formats and deployment](docs/guides/BEAR.md) · [Documentation](docs/README.md)

## License

BEAR builds on DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3 and TinyFormer. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
