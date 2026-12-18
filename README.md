# BEAR Detector v2

[简体中文](README.zh-CN.md) · [Models](#models) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Docker](#docker) · [Install](#install) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md)

BEAR v2 supports object detection, video tracking, fine-tuning and export at 640 × 640. Choose **T** for the highest BEAR throughput, **S** for a balance of speed and accuracy, or **L** for the highest COCO AP.

## Models

| Model | Parameters | GFLOPs | COCO mAP | Throughput (img/s) | FP16 weights |
|---|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | 18.53M | 84.07 | **53.37** | 421.9 | [bear2t.pt · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | 51.37M | 225.89 | **58.53** | 171.2 | [bear2s.pt · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |
| [BEAR v2 L](docs/models/BEAR_V2_L_CONCAT.md) | 342.96M | 1,415.84 | **62.37** | 48.8 | [bear2l.pt · 687.8 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) |

Detection training used COCO train2017 labels with pretrained or distilled backbones. COCO mAP is box mAP50–95 on all 5,000 COCO val2017 images using the downloadable FP16 weights with FP32 inference. S uses the epoch 90 EMA checkpoint, which scored 58.59 during training and 58.53 after conversion.

Throughput uses PyTorch FP16 autocast on an RTX 4090 at batch 16. GFLOPs are per 640 × 640 image, counting two operations per multiply-accumulate. [Profiling script](tools/profile_v2.py) · [Operation counts](validation/benchmarks/v2-compute.json)

[T & S · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [L · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/SHA256SUMS) · [Licenses and notices](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/BEAR-notices.zip)

## Benchmarks

**BEAR v2 L led the 15 models** with 61.96 mAP50–95 and 87.03 mAP50 across 14 datasets, including CR7-DET and KSDD2. BEAR v2 S ranked second with 60.99 mAP50–95, followed by H2-DETR-X with 59.74.

We fine-tuned each model from its COCO weights separately on each dataset. Training stopped after 10 consecutive epochs without higher validation mAP. We scored the best checkpoint on held-out images.

Both columns give each dataset equal weight. **mAP50–95** averages box AP across IoU thresholds from 0.50 to 0.95. **mAP50** uses IoU 0.50. KSDD2 boxes were derived from defect masks. All runs used one seed, so small differences are uncertain.

| Model | mAP50–95 ↑ | mAP50 ↑ |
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

[Protocol and datasets](validation/benchmarks/transfer-20261218/README.md) · [Overall scores](validation/benchmarks/transfer-20261218/summary.csv) · [All 210 runs](validation/benchmarks/transfer-20261218/scores.csv) · [Epoch logs](validation/benchmarks/transfer-20261218/epochs.csv)

### RTX 4090 inference

[![Overall mAP50–95 and FP16 throughput](validation/benchmarks/transfer-20261218/tradeoff.svg)](validation/benchmarks/transfer-20261218/README.md#rtx-4090-inference)

<details>
<summary>FP16 and FP32 timings for all 15 models</summary>

We timed forward passes of the original COCO models at 640 × 640. Latency uses batch 1 and throughput uses batch 16. FP16 uses PyTorch autocast. FP32 allows TF32. Timings exclude preprocessing, external postprocessing and tracking.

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
| H2-DETR-S | 15.85 | 621.1 | 13.03 | 326.4 |
| H2-DETR-M | 16.15 | 411.0 | 13.59 | 222.8 |
| H2-DETR-L | 19.12 | 312.5 | 15.57 | 157.9 |
| H2-DETR-X | 19.10 | 217.1 | 14.62 | 110.4 |

[Throughput CSV](validation/benchmarks/transfer-20261218/throughput.csv)

</details>

## Architecture

[![BEAR v2 parallel backbones, three-scale fusion and detection decoder](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

The local CNN preserves fine detail. BEAR upsamples early vision transformer (ViT) features and concatenates them with the CNN features to form P3. Middle and late ViT features supply P4 and P5. After top-down and bottom-up fusion, a DEIM decoder uses 300 object queries to predict classes and boxes.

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
