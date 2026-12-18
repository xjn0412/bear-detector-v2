# BEAR Detector v2

**Object detection and video tracking in PyTorch** · [简体中文](README.zh-CN.md) · [Install](#install) · [Benchmarks](#benchmarks) · [CLI & Python](docs/guides/BEAR.md) · [Docker](#docker) · [Model history](HISTORY.md)

## Models

Choose **bear2t.pt** for the smaller model or **bear2s.pt** for higher COCO accuracy. Both accept 640 × 640 inputs and return boxes in the original image coordinates.

| Model | Backbone | Params | Epoch | Training AP | Release AP | FP16 weights |
|---|---|---:|---:|---:|---:|---|
| [bear2t.pt](docs/models/BEAR_V2_T.md) | ViT-T+ with local CNN | 18.53M | 131 | 53.36 | **53.37** | [Download · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [bear2s.pt](docs/models/BEAR_V2_S_CN33.md) | ConvNeXt-S + ViT-S+ | 51.37M | 90 | 58.59 | **58.53** | [Download · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |

Both downloads contain FP16 weights for prediction, tracking, fine-tuning and export. Training AP is the selected EMA epoch’s score. Release AP is the independent evaluation of the downloadable weights on all 5,000 COCO val2017 images. Both report box mAP50–95 at 640 × 640. The detectors use COCO train2017 annotations and pretrained or distilled backbones.

[SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [Licenses and notices](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/BEAR-notices.zip)

## Docker

The CUDA 13 image includes both models, the built-in tracker and ONNX export. Run this offline example on an NVIDIA GPU to save predictions under `runs/predict/`.

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:cu130
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:cu130 \
  bear predict model=bear2s.pt source=/opt/bear/assets/bear-input.jpg half=true
```

[CPU example, dataset mounts, optional TensorRT and Ultralytics trackers](docs/getting-started/DOCKER_V2.md)

## Install

Use Python 3.10+ with a matching PyTorch and torchvision installation. BEAR downloads the selected weights on first use and verifies their SHA-256.

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=bear2t.pt source=assets/bear-input.jpg
```

Open `runs/predict/` for the annotated image and `results.jsonl`. For detection, training and the built-in tracker, install with `python -m pip install -e .`.

## Benchmarks

Each model was fine-tuned separately on five datasets. After 10 epochs without improvement in validation AP, we evaluated the best checkpoint on held-out images. **Mean AP** weights all five datasets equally. **Industrial AP** averages the steel and PCB tasks. Both measure box mAP50–95. Each run used one seed and FP32 evaluation with TF32 enabled.

| Model | Mean AP ↑ | Industrial AP ↑ | AP50 ↑ | FP16 ms ↓ | FP16 img/s ↑ |
|---|---:|---:|---:|---:|---:|
| BEAR v2 S | **65.65** | **39.79** | **88.23** | 28.02 | 171.2 |
| BEAR v2 T | 63.37 | 35.47 | 84.58 | 19.13 | 421.9 |
| RT-DETRv4-L | 63.15 | 37.33 | 85.72 | 21.85 | 370.8 |
| RT-DETRv4-X | 61.06 | 38.62 | 80.97 | 25.72 | 228.8 |
| RT-DETRv4-M | 60.81 | 35.35 | 83.43 | 18.02 | 382.8 |
| YOLO26l | 60.24 | 37.77 | 87.47 | 13.60 | 496.4 |
| YOLO26m | 60.10 | 36.19 | 87.09 | 9.82 | 598.8 |
| RT-DETRv4-S | 59.57 | 29.70 | 80.64 | 14.68 | 628.9 |
| YOLO26x | 59.35 | 36.52 | 87.19 | 13.66 | 267.0 |
| YOLO26s | 58.34 | 32.15 | 84.35 | **9.52** | **1328.0** |

One RTX 4090, 640 × 640 inputs. Latency is measured at batch 1 and throughput at batch 16. FP16 uses PyTorch autocast and FP32 allows TF32. Timings cover the model forward pass and exclude preprocessing, external postprocessing and tracking.

<details>
<summary>Box AP by dataset</summary>

| Model | NEU-DET | PCB | BCCD | Pills | Penn–Fudan | Mean AP ↑ |
|---|---:|---:|---:|---:|---:|---:|
| BEAR v2 S | 40.26 | 39.32 | **63.92** | **93.77** | 90.96 | **65.65** |
| BEAR v2 T | **41.30** | 29.64 | 63.09 | 93.01 | 89.80 | 63.37 |
| RT-DETRv4-L | 39.04 | 35.62 | 56.97 | 92.40 | **91.74** | 63.15 |
| RT-DETRv4-X | 40.00 | 37.23 | 45.48 | 92.48 | 90.13 | 61.06 |
| RT-DETRv4-M | 41.22 | 29.48 | 56.93 | 90.63 | 85.81 | 60.81 |
| YOLO26l | 34.44 | **41.10** | 60.53 | 87.59 | 77.53 | 60.24 |
| YOLO26m | 33.59 | 38.80 | 60.35 | 86.96 | 80.83 | 60.10 |
| RT-DETRv4-S | 37.71 | 21.69 | 58.67 | 90.32 | 89.48 | 59.57 |
| YOLO26x | 32.57 | 40.48 | 58.66 | 86.33 | 78.74 | 59.35 |
| YOLO26s | 33.16 | 31.13 | 57.98 | 87.06 | 82.35 | 58.34 |

</details>

<details>
<summary>FP16 and FP32 inference speed</summary>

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

</details>

[Protocol and code](validation/benchmarks/transfer-20261218/README.md) · [Throughput CSV](validation/benchmarks/transfer-20261218/throughput.csv) · [All 50 results](validation/benchmarks/transfer-20261218/scores.csv) · [Summary CSV](validation/benchmarks/transfer-20261218/summary.csv)

## Command line

```bash
bear predict model=bear2s.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

Install `python -m pip install -e ".[tracking]"` to enable the additional trackers. Use `tracker=ultralytics-tracker` for appearance matching with BEAR’s P3 features. You can also select `bytetrack`, `botsort` or the built-in default `bear`. [Choosing a tracker](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 accuracy and speed](docs/guides/BEAR.md#fp16-weights-and-inference)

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

Training supports YOLO detection YAML and COCO 2017 directories on CUDA. Prediction and tracking also run on CPU. [Dataset layout, output formats and deployment](docs/guides/BEAR.md) · [Documentation](docs/README.md)

## License

BEAR builds on DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3 and TinyFormer. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
