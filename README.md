# BEAR Detector v2 · White

[简体中文](README.zh-CN.md) · [Models](#models) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Docker](#docker) · [Install](#install) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md) · [Free non-commercial use](LICENSE.md) · [Commercial licensing](COMMERCIAL.md)

[![BEAR v2 S detects 24 polar bear cubs in the snow. Each box shows the class bear and its confidence score, and the total appears in the upper right.](assets/white-detected.jpg)](assets/white.jpg)

The polar bear inspired BEAR v2’s codename, **White**. BEAR v2 S detected **all 24 cubs** in this AI-generated scene using the COCO `bear` class at a confidence threshold of 0.50.

[Original image](assets/white.jpg) · [Boxes, classes and scores](assets/white-detections.json) · [Reproduce the count](#python)

BEAR v2 supports object detection, video tracking, fine-tuning and export at 640 × 640. Choose **T** for the highest BEAR throughput, **S** for a balance of speed and accuracy, or **L** for the highest COCO AP.

**[v2.7.2 Docker images](#docker)** · CUDA 12.8 and 13.0 with all three checkpoints. The [training guide](docs/getting-started/ADAPTIVE.md) covers custom fine-tuning, COCO training and invalid samples. [XVue for CUDA 12.4](xvue/README.md) uses a separate offline image.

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

**BEAR v2 L** led on mAP50–95 (**64.56**) and **BEAR v2 S** led on mAP50 (**89.28**). Each held-out dataset contributes equally. For each dataset, mAP50–95 averages box AP over ten IoU thresholds from 0.50 to 0.95.

| Model | Mean mAP50–95 ↑ | AP rank | Mean mAP50 ↑ | AP50 rank |
|---|---:|---:|---:|---:|
| BEAR v2 L | **64.56** | 1 | 89.15 | 2 |
| BEAR v2 S | 64.16 | 2 | **89.28** | 1 |
| BEAR v2 T | 63.03 | 3 | 87.71 | 5 |
| H2-DETR-X | 63.01 | 4 | 88.10 | 4 |
| H2-DETR-L | 62.95 | 5 | 88.48 | 3 |
| RT-DETRv4-X | 62.47 | 6 | 87.49 | 6 |
| H2-DETR-M | 61.65 | 7 | 86.98 | 8 |
| RT-DETRv4-L | 61.60 | 8 | 86.83 | 11 |
| H2-DETR-S | 61.30 | 9 | 87.12 | 7 |
| RT-DETRv4-M | 61.22 | 10 | 86.70 | 12 |
| RT-DETRv4-S | 60.77 | 11 | 86.36 | 14 |
| YOLO26x | 59.89 | 12 | 86.90 | 9 |
| YOLO26m | 59.33 | 13 | 86.86 | 10 |
| YOLO26l | 59.19 | 14 | 86.66 | 13 |
| YOLO26s | 56.88 | 15 | 84.89 | 15 |

YOLO26x led the four YOLO26 sizes with **59.89 mAP50–95**, **86.90 mAP50** and **63.96 AP75**.

The 56 YOLO26 runs fine-tuned official COCO pretrained S/M/L/X weights using each checkpoint’s COCO stage-2 settings adapted to transfer. They used seed 46, MuSGD with a base learning rate of 0.00038, a 200-epoch cap and 100 epochs of early stopping patience. The 42 BEAR rows retain the square-root batch scaling results with initialization seed 42, training seed 46 and patience 20. The eight H2-DETR and RT-DETRv4 rows retain their historical seed-42 results.

The new YOLO26 runs selected the earliest checkpoint with the highest native validation AP. Held-out scores use COCO box AP with 100 detections per image for scoring, square 640 × 640 FP32 inference and no test-time augmentation. The benchmark reuses the existing splits. NEU previously informed BEAR learning-rate screening, and single-seed comparisons do not isolate the effect of the training recipe.

[YOLO26 protocol](validation/benchmarks/transfer-20261227-yolo26/README.md) · [Rankings](validation/benchmarks/transfer-20261227-yolo26/summary.csv) · [56 YOLO26 scores](validation/benchmarks/transfer-20261227-yolo26/scores.csv) · [42 BEAR scores](validation/benchmarks/transfer-20261226-sqrt/scores.csv) · [Historical seed-42 scores](validation/benchmarks/transfer-20261219/scores.csv) · [Previous results](HISTORY.md)

<details>
<summary>mAP50–95 by dataset (14 datasets, 15 models)</summary>

The highest score in each column is **bold**. Maritime and Smoke refer to Aerial Maritime Drone and Wildfire Smoke.

| Model | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | **42.88** | 43.37 | 39.67 | **61.55** | 53.68 | **63.61** | **91.81** |
| BEAR v2 S | 42.45 | 47.67 | 39.76 | 61.00 | **55.98** | 58.92 | 90.46 |
| BEAR v2 T | 42.45 | 40.22 | **41.05** | 60.20 | 55.53 | 57.84 | 89.50 |
| H2-DETR-X | 42.08 | 42.37 | 36.57 | 59.22 | 52.92 | 60.04 | 89.89 |
| H2-DETR-L | 42.65 | 40.43 | 38.79 | 60.63 | 50.13 | 58.38 | 90.01 |
| RT-DETRv4-X | 40.89 | 39.92 | 36.68 | 60.44 | 50.39 | 55.21 | 89.86 |
| H2-DETR-M | 42.19 | 40.61 | 39.56 | 60.64 | 45.62 | 56.93 | 89.01 |
| RT-DETRv4-L | 41.77 | 36.48 | 39.45 | 59.66 | 51.55 | 53.90 | 89.67 |
| H2-DETR-S | 40.93 | 36.01 | 37.08 | 59.98 | 45.70 | 57.32 | 88.14 |
| RT-DETRv4-M | 41.53 | 39.70 | 37.55 | 60.05 | 49.60 | 54.53 | 88.80 |
| RT-DETRv4-S | 42.14 | 38.41 | 35.58 | 60.15 | 50.91 | 55.23 | 86.87 |
| YOLO26x | 34.25 | 48.63 | 35.74 | 55.45 | 47.09 | 57.21 | 84.46 |
| YOLO26m | 35.87 | 47.72 | 37.07 | 56.16 | 44.34 | 54.01 | 83.12 |
| YOLO26l | 35.36 | **48.80** | 35.49 | 54.34 | 44.92 | 53.86 | 84.63 |
| YOLO26s | 35.38 | 37.42 | 36.75 | 54.42 | 43.03 | 50.77 | 81.89 |

| Model | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 65.69 | **94.64** | 92.00 | **64.59** | 42.77 | **86.85** | 60.73 |
| BEAR v2 S | 64.90 | 94.38 | **94.07** | 62.63 | 43.92 | 82.88 | 59.23 |
| BEAR v2 T | 64.85 | 93.57 | 91.74 | 60.00 | 47.08 | 78.81 | 59.60 |
| H2-DETR-X | 64.85 | 93.31 | 93.10 | 62.69 | 41.61 | 83.39 | 60.03 |
| H2-DETR-L | 64.78 | 94.24 | 93.06 | 62.05 | 44.38 | 81.71 | 60.08 |
| RT-DETRv4-X | 65.35 | 93.48 | 92.85 | 60.23 | **47.55** | 80.52 | **61.23** |
| H2-DETR-M | 64.70 | 94.23 | 93.38 | 60.54 | 42.80 | 75.15 | 57.71 |
| RT-DETRv4-L | 63.54 | 93.11 | 90.30 | 61.66 | 44.50 | 76.71 | 60.16 |
| H2-DETR-S | 65.41 | 92.97 | 92.79 | 62.79 | 43.59 | 75.53 | 60.01 |
| RT-DETRv4-M | 64.49 | 92.76 | 88.11 | 60.20 | 45.79 | 74.31 | 59.62 |
| RT-DETRv4-S | **65.91** | 93.62 | 91.49 | 57.49 | 40.31 | 73.94 | 58.70 |
| YOLO26x | 61.76 | 90.83 | 88.44 | 59.20 | 45.53 | 69.18 | 60.67 |
| YOLO26m | 63.29 | 90.49 | 88.12 | 59.41 | 45.78 | 67.43 | 57.86 |
| YOLO26l | 61.83 | 90.42 | 90.29 | 58.69 | 44.44 | 67.78 | 57.79 |
| YOLO26s | 62.18 | 86.23 | 88.50 | 53.59 | 44.79 | 64.34 | 56.98 |

</details>

<details>
<summary>mAP50 by dataset (14 datasets, 15 models)</summary>

The highest score in each column is **bold**. Maritime and Smoke refer to Aerial Maritime Drone and Wildfire Smoke.

| Model | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | **75.81** | 86.79 | **75.64** | 89.97 | 88.63 | **92.39** | **99.39** |
| BEAR v2 S | 74.12 | 93.58 | 70.90 | 89.70 | **90.02** | 86.70 | 98.99 |
| BEAR v2 T | 74.37 | 81.99 | 75.06 | 88.39 | 88.75 | 87.00 | 98.17 |
| H2-DETR-X | 74.17 | 88.76 | 67.47 | 87.26 | 87.82 | 89.27 | 98.87 |
| H2-DETR-L | 74.86 | 85.31 | 70.50 | 90.11 | 84.71 | 87.90 | 99.03 |
| RT-DETRv4-X | 73.44 | 85.78 | 70.04 | **90.11** | 86.02 | 83.96 | 98.62 |
| H2-DETR-M | 73.16 | 85.89 | 72.72 | 89.02 | 79.59 | 87.62 | 98.86 |
| RT-DETRv4-L | 74.71 | 82.91 | 71.01 | 88.14 | 83.92 | 84.98 | 98.66 |
| H2-DETR-S | 72.80 | 83.04 | 70.55 | 88.78 | 84.01 | 87.14 | 98.31 |
| RT-DETRv4-M | 73.33 | 84.91 | 69.03 | 88.57 | 83.99 | 86.13 | 98.49 |
| RT-DETRv4-S | 74.46 | 84.64 | 72.19 | 88.89 | 83.09 | 85.39 | 96.86 |
| YOLO26x | 70.71 | 92.44 | 70.79 | 85.61 | 79.99 | 89.64 | 98.12 |
| YOLO26m | 71.68 | **93.64** | 67.00 | 87.73 | 81.69 | 89.08 | 97.48 |
| YOLO26l | 70.33 | 93.42 | 68.74 | 86.58 | 78.96 | 88.63 | 98.22 |
| YOLO26s | 70.32 | 80.36 | 69.22 | 85.04 | 77.71 | 83.79 | 97.08 |

| Model | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 92.39 | 99.83 | 95.84 | 88.04 | 70.15 | 99.26 | 93.97 |
| BEAR v2 S | 91.61 | 99.67 | 98.08 | 88.49 | 71.28 | 99.53 | 97.32 |
| BEAR v2 T | 91.41 | 99.93 | 97.00 | 84.90 | 70.41 | 94.16 | 96.46 |
| H2-DETR-X | 92.96 | 99.00 | 98.50 | 87.63 | 67.07 | 98.35 | 96.22 |
| H2-DETR-L | 92.56 | 99.84 | 98.22 | **89.74** | 68.75 | **99.72** | **97.54** |
| RT-DETRv4-X | **93.07** | 98.93 | 96.99 | 84.89 | 71.33 | 95.89 | 95.76 |
| H2-DETR-M | 92.46 | 99.67 | **98.54** | 87.36 | 70.19 | 89.49 | 93.16 |
| RT-DETRv4-L | 91.25 | 99.87 | 94.34 | 87.21 | 68.30 | 94.61 | 95.71 |
| H2-DETR-S | 92.51 | 99.80 | 98.06 | 88.89 | 70.60 | 90.95 | 94.19 |
| RT-DETRv4-M | 91.77 | 99.35 | 94.58 | 87.03 | 70.92 | 92.66 | 93.02 |
| RT-DETRv4-S | 92.50 | 99.78 | 98.04 | 82.30 | 64.90 | 90.31 | 95.62 |
| YOLO26x | 90.51 | **99.97** | 94.37 | 85.90 | **73.46** | 88.72 | 96.36 |
| YOLO26m | 89.81 | 99.94 | 93.75 | 87.76 | 71.47 | 89.29 | 95.70 |
| YOLO26l | 89.33 | 99.89 | 95.25 | 85.48 | 72.73 | 90.04 | 95.65 |
| YOLO26s | 90.56 | 98.80 | 95.34 | 79.69 | 71.84 | 93.43 | 95.25 |

</details>

<!-- transfer-results:end -->

## Architecture

[![BEAR v2 parallel backbones, three-scale fusion and detection decoder](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

The local CNN preserves fine detail. BEAR upsamples early vision transformer (ViT) features and concatenates them with the CNN features to form P3. Middle and late ViT features supply P4 and P5. After top-down and bottom-up fusion, a DEIM decoder uses 300 object queries to predict classes and boxes.

## Docker

Choose the BEAR v2.7.2 image that your host’s NVIDIA driver supports.

| CUDA | PyTorch | torchvision | Pull command |
|---|---|---|---|
| 12.8 | 2.11.0 | 0.26.0 | `docker pull ghcr.io/xjn0412/bear-detector-v2:v2.7.2-cu128` |
| 13.0 | 2.12.0 | 0.27.0 | `docker pull ghcr.io/xjn0412/bear-detector-v2:v2.7.2` |

Both images include the T, S and L FP16 weights in `/opt/bear/weights`, so you can skip downloading or mounting weights. Both support fine-tuning, the built-in tracker and ONNX export.

The example uses CUDA 13 by default. For CUDA 12.8, set `TAG` to `v2.7.2-cu128`. It runs offline on an NVIDIA GPU and saves predictions under `runs/predict/`.

```bash
TAG=v2.7.2
IMAGE="ghcr.io/xjn0412/bear-detector-v2:$TAG"
docker pull "$IMAGE"
docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

**Training defaults to 640 × 640** for both COCO and custom datasets. Set `multiscale=true` to vary training input sizes during strong augmentation.

Validation reports precision and recall at the confidence threshold that maximizes mean F1 across classes at IoU 0.50. Look for `f1` and `confidence` in `training/summary.json`. Checkpoint selection still uses mAP50–95.

For custom datasets, `recipe=auto` uses `recipe=transfer` and stops after 20 epochs without a validation AP improvement. Choose `recipe=coco` to load only the backbone and initialize the remaining detector layers afresh. Use `recipe=auto25` for the previous recipe selection logic. Both recipes use batch-64 peak rates of 0.001 (T), 0.0005 (S) and 0.0004 (L). In v2.7.2, multiply by √(batch / 64) through batch 64 and by batch / 64 above 64. The ViT uses 1/20 of that rate. The released COCO weights are unchanged.

By default, `ignore_invalid=true` skips entire invalid samples in training and validation and records the reasons. Add `check=true` to audit the data and test GPU communication before training. Use `ignore_invalid=false` to fail on the first invalid sample. `batch` counts images per optimizer update across all GPUs and accumulation steps. Omit `lr0` and `lr` for automatic rate scaling.

For `auto`, `transfer` and `coco`, omit `accumulate` to probe available GPU memory at startup. BEAR keeps the global batch fixed and uses the largest tested divisor that fits every GPU with headroom. For example, `batch=64` on two GPUs with room for 16 images each uses two accumulation steps. See [how the probe works](docs/getting-started/ADAPTIVE.md#physical-batch).

[Fine-tune a custom dataset](docs/getting-started/ADAPTIVE.md) · [CPU example, dataset mounts, optional TensorRT and Ultralytics trackers](docs/getting-started/DOCKER_V2.md)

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
bear train model=bear2s.pt data=data.yaml recipe=auto ignore_invalid=true device=0
bear export model=bear2s.pt format=onnx
```

Install `python -m pip install -e ".[tracking]"` to enable the additional trackers. Use `tracker=ultralytics-tracker` for appearance matching with BEAR’s P3 features. You can also select `bytetrack`, `botsort` or the built-in default `bear`. [Choosing a tracker](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 accuracy and speed](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

This example counts the detected bears. Each box shows the class name and confidence, such as `bear 79.2%`. The upper right shows the total count.

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/white.jpg", conf=0.50, device="cpu")[0]
bears = [d for d in result["detections"] if d["name"] == "bear"]
for detection in bears:
    print(f"{detection['name']} {detection['score']:.1%}")
count = len(bears)
print(f"Polar bears: {count}")

for frame in model.track("video.mp4", tracker="bear", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

best = BEAR("bear2s.pt").train(data="data.yaml", recipe="auto", device=0)
detector = BEAR(best)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

[Adaptive fine-tuning](docs/getting-started/ADAPTIVE.md) selects rates and augmentation from the training split and returns the best validation checkpoint. Training supports YOLO detection YAML and COCO 2017 directories on CUDA. Prediction and tracking also run on CPU. [Dataset layout, output formats and deployment](docs/guides/BEAR.md) · [Documentation](docs/README.md)

## License and acknowledgments

BEAR’s original code and explicitly designated BEAR-owned model materials are [free for non-commercial use](LICENSE.md). Internal production, commercial products and services require a [separate signed commercial license](COMMERCIAL.md). Third-party components and previous releases retain their own terms.

We thank the teams behind DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3, TinyFormer, ViT and ConvNeXt. BEAR incorporates upstream implementations. [Third-party notices](THIRD_PARTY.md) · [Source and weight provenance](licenses/PROVENANCE.md)
