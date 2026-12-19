# BEAR Detector v2 · White

[简体中文](README.zh-CN.md) · [Models](#models) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Docker](#docker) · [Install](#install) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md) · [Free non-commercial use](LICENSE.md) · [Commercial licensing](COMMERCIAL.md)

[![BEAR v2 S detects 24 polar bear cubs in the snow. Each box shows its confidence score, and the total appears in the upper right.](assets/white-detected.jpg)](assets/white.jpg)

The polar bear inspired BEAR v2’s codename, **White**. BEAR v2 S detected **all 24 cubs** in this AI-generated scene using the COCO `bear` class at a confidence threshold of 0.50.

[Original image](assets/white.jpg) · [Boxes and scores](assets/white-detections.json) · [Reproduce the count](#python)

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

### COCO val2017 · 640 × 640

These 15 detectors initialize the transfer runs below. Rows are sorted by box mAP50–95. We evaluated the released BEAR v2 weights and use the authors’ published AP for the other models. The Objects365 column tracks detector pretraining separately from backbone pretraining and teacher distillation.

| Model | Box AP ↑ | Objects365 used | Params (M) | GFLOPs | Latency (ms) ↓ | Images/s ↑ |
|---|---:|:---:|---:|---:|---:|---:|
| **BEAR v2 L** | **62.37** | No | 342.96 | 1415.84 | 27.71 | 48.8 |
| H2-DETR-X | 59.0 | No | 53.60 | 261 | 19.10 | 217.1 |
| **BEAR v2 S** | 58.53 | No | 51.37 | 225.89 | 28.02 | 171.2 |
| H2-DETR-L | 57.9 | No | 33.39 | 152 | 19.12 | 312.5 |
| YOLO26x | 57.5 | Yes | 58.99 | 194.4 | 13.66 | 267.0 |
| RT-DETRv4-X | 57.0 | No | 63.01 | 202 | 25.72 | 228.8 |
| H2-DETR-M | 56.0 | No | 20.00 | 99 | 16.15 | 411.0 |
| RT-DETRv4-L | 55.4 | No | 31.49 | 91 | 21.85 | 370.8 |
| YOLO26l | 55.0 | Yes | 26.30 | 86.8 | 13.60 | 496.4 |
| RT-DETRv4-M | 53.7 | No | 19.79 | 57 | 18.02 | 382.8 |
| **BEAR v2 T** | 53.37 | No | 18.53 | 84.07 | 19.13 | 421.9 |
| H2-DETR-S | 53.1 | No | 10.15 | 55 | 15.85 | 621.1 |
| YOLO26m | 53.1 | Yes | 21.90 | 68.4 | 9.82 | 598.8 |
| RT-DETRv4-S | 49.8 | No | 10.52 | 25 | 14.68 | 628.9 |
| YOLO26s | 48.6 | Yes | 10.01 | 20.9 | **9.52** | **1328.0** |

**Objects365 and checkpoint selection**

- **BEAR v2** and [RT-DETRv4](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) use COCO train2017 detection labels. The [RT-DETRv4 paper](https://arxiv.org/html/2510.25257v2#S4.T1) reports the training setup and compute costs.
- [YOLO26](https://docs.ultralytics.com/models/yolo26/) uses 150 epochs of Objects365v1 pretraining before COCO fine-tuning for all four sizes, following the [official recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe/). The table uses default-head AP.
- [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/README.md#coco2017-validation-results) reports both settings. We use its public COCO-only detection checkpoints. With Objects365 pretraining, the authors report **55.1, 58.0, 60.0 and 61.0 AP** for S, M, L and X respectively. The cited release omits those weights.

We counted parameters and timed the same checkpoints on an RTX 4090 with PyTorch FP16 autocast. Latency uses batch 1 and throughput uses batch 16. Both measure the forward pass only. GFLOPs come from the [BEAR profile](validation/benchmarks/v2-compute.json) and upstream reports, whose counting conventions can differ.

[Comparison CSV and checkpoint hashes](validation/benchmarks/coco-640.csv) · [Timing method and raw measurements](validation/benchmarks/transfer-20261218/README.md#rtx-4090-inference)

<!-- transfer-results:start -->

### Transfer benchmark · 14 datasets

**A new transfer benchmark is underway.** Each of the 15 models starts from its COCO weights on each of the same 14 dataset splits, for 210 independent runs. YOLO26, H2-DETR and RT-DETRv4 use their respective trainers. BEAR v2 adjusts its fine-tuning settings by model size and training image count.

Every run stops after 20 consecutive epochs without a strict increase in validation box mAP50–95. We evaluate the best checkpoint on held-out images and will publish the ranking once all 210 results are verified.

[Current protocol](validation/benchmarks/transfer-20261219/README.md) · [Previous ranking and per-dataset results](HISTORY.md)

<!-- transfer-results:end -->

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
bear predict model=bear2s.pt source=assets/white.jpg conf=0.50 device=cpu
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

This example counts the detected bears. The banner shows each detection’s confidence as a percentage and the total count in the upper right.

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/white.jpg", conf=0.50, device="cpu")[0]
count = sum(d["name"] == "bear" for d in result["detections"])
print(f"Polar bears: {count}")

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
