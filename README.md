# BEAR Detector v2

**Object detection and video tracking in PyTorch** · [简体中文](README.zh-CN.md) · [Benchmarks](#benchmarks) · [CLI & Python](docs/guides/BEAR.md) · [Docker](docs/getting-started/DOCKER_V2.md) · [Model history](HISTORY.md)

## Models

Choose **bear2t.pt** for the smaller model or **bear2s.pt** for higher COCO accuracy. Both accept 640 × 640 inputs and return boxes in the original image coordinates.

| Model | Backbone | Params | Epoch | Training AP | Release AP | FP16 weights |
|---|---|---:|---:|---:|---:|---|
| [bear2t.pt](docs/models/BEAR_V2_T.md) | ViT-T+ with local CNN | 18.53M | 131 | 53.36 | **53.37** | [37.4 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/bear2t-fp16/checkpoint) |
| [bear2s.pt](docs/models/BEAR_V2_S_CN33.md) | ConvNeXt-S + ViT-S+ | 51.37M | 90 | 58.59 | **58.53** | [103.3 MB](https://github.com/xjn0412/bear-detector-v2/tree/weights/bear2s-fp16/checkpoint) |

Both downloads contain FP16 weights for prediction, tracking, fine-tuning and export. Training AP is the selected EMA epoch’s score. Release AP is the independent evaluation of the downloadable weights on all 5,000 COCO val2017 images. Both report box mAP50–95 at 640 × 640. The detectors use COCO train2017 annotations and pretrained or distilled backbones.

## Benchmarks

One RTX 4090, 640 × 640 inputs. Latency is measured at batch 1 and throughput at batch 16. FP16 uses PyTorch autocast and FP32 allows TF32. Timings cover the model forward pass and exclude preprocessing, external postprocessing and tracking.

| Model | FP16 ms ↓ | FP16 img/s ↑ | FP32 ms ↓ | FP32 img/s ↑ |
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

[Protocol and code](validation/benchmarks/transfer-20261218/README.md) · [Throughput CSV](validation/benchmarks/transfer-20261218/throughput.csv)

## Install

Use Python 3.10+ with a matching PyTorch and torchvision installation. Clone the repository with Git access so the first run can fetch and verify the selected weights.

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export,tracking]"
bear predict model=bear2t.pt source=assets/bear-input.jpg
```

Open `runs/predict/` for the annotated image and `results.jsonl`. For detection, training and the built-in tracker, install with `python -m pip install -e .`.

## Command line

```bash
bear predict model=bear2s.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=ultralytics-tracker
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

Use `tracker=ultralytics-tracker` for appearance matching with BEAR’s P3 features. You can also select `bytetrack`, `botsort` or the built-in default `bear`. [Choosing a tracker](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 accuracy and speed](docs/guides/BEAR.md#fp16-weights-and-inference)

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

Training supports YOLO detection YAML and COCO 2017 directories on CUDA. Prediction and tracking also run on CPU. [Dataset layout, output formats and deployment](docs/guides/BEAR.md) · [Documentation](docs/README.md)

## License

BEAR builds on DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3 and TinyFormer. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
