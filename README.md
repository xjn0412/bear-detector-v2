# BEAR Detector v2

[简体中文](README.zh-CN.md) · [Models](#models) · [Docker](#docker) · [Install](#install) · [Benchmarks](#benchmarks) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md)

BEAR v2 supports object detection, video tracking, fine-tuning and export at 640 × 640. Choose **T** for the highest BEAR throughput, **S** for a balance of speed and accuracy, or **L** for the highest COCO AP.

## Models

| Model | Params | Training AP (epoch) | Release AP | Transfer AP | FP16 img/s | FP16 weights |
|---|---:|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | 18.53M | 53.36 (131) | **53.37** | 61.31 | 421.9 | [bear2t.pt · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | 51.37M | 58.59 (90) | **58.53** | 64.00 | 171.2 | [bear2s.pt · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |
| [BEAR v2 L](docs/models/BEAR_V2_L_CONCAT.md) | 342.96M | 62.36 (51) | **62.37** | 65.08 | 48.8 | [bear2l.pt · 687.8 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) |

Training AP is the selected EMA validation score. Release AP uses the downloadable FP16 weights with FP32 inference on all 5,000 COCO val2017 images. Transfer AP is the mean after independent fine-tuning on [eight datasets](#benchmarks). All AP values use box mAP50–95. Throughput uses PyTorch FP16 autocast at batch 16 on an RTX 4090. Detection training uses COCO train2017 labels and pretrained or distilled backbones.

[T & S · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [L · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/SHA256SUMS) · [Licenses and notices](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/BEAR-notices.zip)

## Docker

The CUDA 13 image bundles all three FP16 models in `/opt/bear/weights`, plus the built-in tracker and ONNX export. No separate weight download or mount is needed. Run this offline example on an NVIDIA GPU to save predictions under `runs/predict/`.

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:v2.2.0
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:v2.2.0 \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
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

**BEAR v2 L led the eight-dataset average at 65.08 AP.** Its largest gain over S was on Aquarium (+6.58 AP). The industrial averages were close (39.76 for L, 39.66 for S), and S processed 3.5 times as many images per second at batch 16.

We fine-tuned 11 models (BEAR v2 T, S and L, four YOLO26 sizes and four RT-DETRv4 sizes) on eight datasets, stopped after 10 consecutive epochs without higher validation AP and evaluated the best checkpoint on held-out images. **Mean AP** averages box mAP50–95 equally across all eight datasets. **Industrial AP** averages NEU-DET, PCB and GC10-DET. Each run used one seed and FP32 evaluation with TF32 enabled.

| Model | Mean AP ↑ | Industrial AP ↑ | AP50 ↑ | FP16 ms ↓ | FP16 img/s ↑ |
|---|---:|---:|---:|---:|---:|
| BEAR v2 L | **65.08** | **39.76** | **88.29** | 27.71 | 48.8 |
| BEAR v2 S | 64.00 | 39.66 | 87.36 | 28.02 | 171.2 |
| BEAR v2 T | 61.31 | 35.79 | 83.72 | 19.13 | 421.9 |
| RT-DETRv4-L | 61.10 | 36.68 | 83.82 | 21.85 | 370.8 |
| RT-DETRv4-X | 60.59 | 39.10 | 81.93 | 25.72 | 228.8 |
| RT-DETRv4-M | 59.32 | 35.15 | 82.70 | 18.02 | 382.8 |
| RT-DETRv4-S | 58.79 | 32.63 | 80.77 | 14.68 | 628.9 |
| YOLO26x | 57.44 | 35.15 | 84.65 | 13.66 | 267.0 |
| YOLO26l | 57.36 | 36.44 | 84.30 | 13.60 | 496.4 |
| YOLO26m | 56.99 | 33.85 | 83.90 | 9.82 | 598.8 |
| YOLO26s | 56.38 | 32.69 | 82.41 | **9.52** | **1328.0** |

We timed the original COCO models on one RTX 4090 with 640 × 640 inputs. Latency is measured at batch 1 and throughput at batch 16. FP16 uses PyTorch autocast and FP32 allows TF32. Timings cover the model forward pass and exclude preprocessing, external postprocessing and tracking.

[![Mean AP and FP16 throughput](validation/benchmarks/transfer-20261218/tradeoff.svg)](validation/benchmarks/transfer-20261218/README.md)

<details>
<summary>Box AP by dataset</summary>

| Model | NEU-DET | PCB | GC10-DET | Aquarium | Wildlife | BCCD | Pills | Penn–Fudan | Mean AP ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 40.70 | 40.77 | 37.81 | **61.82** | **90.08** | **64.30** | **93.91** | 91.24 | **65.08** |
| BEAR v2 S | 40.26 | 39.32 | 39.39 | 55.24 | 89.16 | 63.92 | 93.77 | 90.96 | 64.00 |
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
<summary>FP16 and FP32 inference speed</summary>

| Model | FP16 ms ↓ | FP16 img/s ↑ | FP32 ms ↓ | FP32 img/s ↑ |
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

</details>

[Protocol and code](validation/benchmarks/transfer-20261218/README.md) · [Throughput CSV](validation/benchmarks/transfer-20261218/throughput.csv) · [All 88 results](validation/benchmarks/transfer-20261218/scores.csv) · [Summary CSV](validation/benchmarks/transfer-20261218/summary.csv)

## Command line

```bash
bear predict model=bear2l.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml epochs=30 batch=8 imgsz=640 lr0=0.0001 device=0
bear export model=bear2s.pt format=onnx
```

Install `python -m pip install -e ".[tracking]"` to enable the additional trackers. Use `tracker=ultralytics-tracker` for appearance matching with BEAR’s P3 features. You can also select `bytetrack`, `botsort` or the built-in default `bear`. [Choosing a tracker](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 accuracy and speed](docs/guides/BEAR.md#fp16-weights-and-inference)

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

Training supports YOLO detection YAML and COCO 2017 directories on CUDA. Prediction and tracking also run on CPU. [Dataset layout, output formats and deployment](docs/guides/BEAR.md) · [Documentation](docs/README.md)

## License

BEAR builds on DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3 and TinyFormer. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
