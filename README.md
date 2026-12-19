# BEAR Detector v2

[简体中文](README.zh-CN.md) · [Models](#models) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Docker](#docker) · [Install](#install) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md) · [Free non-commercial use](LICENSE.md) · [Commercial licensing](COMMERCIAL.md)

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

**Existing T, S and L downloads** retain their [release terms](licenses/PROVENANCE.md). Commercial deployment requires separate clearance for the exact weights.

## Benchmarks

**A new transfer benchmark is underway.** Each of the 15 models starts from its COCO weights on each of the same 14 dataset splits, for 210 independent runs. YOLO26, H2-DETR and RT-DETRv4 use their respective trainers. BEAR v2 adjusts its fine-tuning settings by model size and training image count.

Every run stops after 20 consecutive epochs without a strict increase in validation box mAP50–95. We evaluate the best checkpoint on held-out images and will publish the ranking once all 210 results are verified.

[Current protocol](validation/benchmarks/transfer-20261219/README.md) · [Previous ranking and per-dataset results](HISTORY.md)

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

## License and acknowledgments

BEAR’s original code and explicitly designated BEAR-owned model materials are [free for non-commercial use](LICENSE.md). Internal production, commercial products and services require a [separate signed commercial license](COMMERCIAL.md). Third-party components and previous releases retain their own terms.

We thank the teams behind DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3, TinyFormer, ViT and ConvNeXt. BEAR incorporates upstream implementations. [Third-party notices](THIRD_PARTY.md) · [Source and weight provenance](licenses/PROVENANCE.md)
