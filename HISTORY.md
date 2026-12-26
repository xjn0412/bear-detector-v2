# BEAR v2 model and benchmark history

[Current models](README.md) · [中文存档](HISTORY.zh-CN.md)

## December 19, 2026 optimized transfer benchmark

The [previous seed-42 benchmark](validation/benchmarks/transfer-20261219-full/README.md) measured mean mAP50–95 of 61.66, 63.13 and 64.06 for T, S and L. The [December 26 benchmark](validation/benchmarks/transfer-20261226-sqrt/README.md) changed training seed, effective batches and learning rates.

## December 19, 2026 original transfer benchmark and COCO comparison

The [original comparison and all 210 scores](validation/benchmarks/transfer-20261219/README.md) are archived here. The [current benchmark](README.md#benchmarks) replaces all 42 earlier BEAR results with runs using the optimized recipe.

### COCO val2017 · 640 × 640

These 15 detectors supplied the starting weights for the archived transfer benchmark. Rows are sorted by box mAP50–95. We evaluated the released BEAR v2 weights and use the authors’ published AP for the other models. The Objects365 column tracks detector pretraining separately from backbone pretraining and teacher distillation.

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

## December 19, 2026 partial continuation

[16 completed industrial runs](validation/benchmarks/transfer-20261218/continued-industrial.csv) continued the shared-recipe checkpoints with patience 20. The continuation ended before the entire matrix was complete. These measurements are archived separately and excluded from the fresh transfer ranking.

## December 18, 2026 transfer benchmark with one shared recipe and patience 10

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

<details>
<summary>mAP50–95 by dataset (14 datasets, 15 models)</summary>

**Bold** marks the highest score in each column. Maritime and Smoke refer to Aerial Maritime Drone and Wildfire Smoke.

| Model | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 40.70 | 40.77 | 37.81 | 58.50 | 37.47 | **61.82** | **90.08** |
| BEAR v2 S | 40.26 | 39.32 | 39.39 | 58.99 | 38.20 | 55.24 | 89.16 |
| H2-DETR-X | 40.19 | 37.31 | 35.85 | 58.63 | 43.28 | 55.96 | 86.48 |
| H2-DETR-L | 41.03 | 35.25 | 38.31 | 58.18 | 42.65 | 54.49 | 87.64 |
| BEAR v2 T | **41.30** | 29.64 | 36.44 | **59.12** | 47.13 | 49.83 | 87.40 |
| H2-DETR-M | 41.00 | 32.20 | 38.61 | 57.16 | 46.91 | 53.80 | 87.96 |
| H2-DETR-S | 40.65 | 31.25 | 37.72 | 58.13 | **47.35** | 51.03 | 86.94 |
| RT-DETRv4-X | 40.00 | 37.23 | **40.07** | 58.12 | 44.96 | 51.29 | 88.03 |
| RT-DETRv4-L | 39.04 | 35.62 | 35.37 | 57.45 | 45.22 | 49.80 | 87.87 |
| RT-DETRv4-M | 41.22 | 29.48 | 34.75 | 57.58 | 42.72 | 49.65 | 86.10 |
| RT-DETRv4-S | 37.71 | 21.69 | 38.48 | 57.25 | 42.78 | 48.41 | 85.57 |
| YOLO26l | 34.44 | **41.10** | 33.78 | 52.57 | 27.44 | 47.44 | 76.49 |
| YOLO26s | 33.16 | 31.13 | 33.77 | 53.50 | 26.97 | 45.98 | 79.62 |
| YOLO26m | 33.59 | 38.80 | 29.15 | 52.56 | 17.36 | 47.51 | 78.76 |
| YOLO26x | 32.57 | 40.48 | 32.39 | 51.31 | 14.56 | 49.35 | 81.00 |

| Model | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 64.30 | **93.91** | 91.24 | **63.50** | **46.01** | 82.24 | 59.15 |
| BEAR v2 S | 63.92 | 93.77 | 90.96 | 59.96 | 43.44 | **82.60** | 58.72 |
| H2-DETR-X | 62.75 | 93.54 | 89.02 | 57.58 | 41.04 | 78.25 | 56.55 |
| H2-DETR-L | 63.51 | 93.47 | 90.20 | 56.22 | 39.24 | 80.89 | 54.05 |
| BEAR v2 T | 63.09 | 93.01 | 89.80 | 53.47 | 42.85 | 81.12 | **60.86** |
| H2-DETR-M | **64.89** | 93.56 | 91.21 | 55.99 | 43.68 | 68.81 | 56.07 |
| H2-DETR-S | 63.09 | 92.58 | 90.21 | 56.54 | 43.32 | 72.80 | 50.81 |
| RT-DETRv4-X | 45.48 | 92.48 | 90.13 | 55.75 | 40.55 | 80.07 | 56.49 |
| RT-DETRv4-L | 56.97 | 92.40 | **91.74** | 54.18 | 43.50 | 70.83 | 52.38 |
| RT-DETRv4-M | 56.93 | 90.63 | 85.81 | 56.76 | 38.77 | 67.95 | 55.32 |
| RT-DETRv4-S | 58.67 | 90.32 | 89.48 | 54.76 | 35.72 | 66.42 | 56.12 |
| YOLO26l | 60.53 | 87.59 | 77.53 | 50.26 | 34.14 | 58.75 | 52.27 |
| YOLO26s | 57.98 | 87.06 | 82.35 | 45.61 | 40.34 | 55.91 | 55.12 |
| YOLO26m | 60.35 | 86.96 | 80.83 | 46.58 | 39.16 | 59.24 | 51.48 |
| YOLO26x | 58.66 | 86.33 | 78.74 | 47.61 | 40.90 | 52.34 | 52.67 |

</details>

<details>
<summary>mAP50 by dataset (14 datasets, 15 models)</summary>

**Bold** marks the highest score in each column. Maritime and Smoke refer to Aerial Maritime Drone and Wildfire Smoke.

| Model | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 74.28 | 83.62 | 73.35 | 87.83 | 70.79 | **91.02** | **99.03** |
| BEAR v2 S | 73.34 | 81.15 | 73.29 | **88.45** | 68.50 | 86.44 | 97.98 |
| H2-DETR-X | 71.51 | 79.70 | 69.44 | 88.35 | 77.43 | 84.68 | 97.04 |
| H2-DETR-L | 73.76 | 74.16 | 71.13 | 87.38 | 74.96 | 84.26 | 97.55 |
| BEAR v2 T | 72.37 | 64.92 | 69.22 | 87.81 | 81.57 | 80.76 | 96.84 |
| H2-DETR-M | 72.46 | 71.25 | 73.08 | 86.65 | 79.62 | 84.38 | 97.57 |
| H2-DETR-S | 72.88 | 67.72 | 69.80 | 87.33 | **82.63** | 81.30 | 97.81 |
| RT-DETRv4-X | 71.75 | 77.93 | **73.35** | 86.89 | 73.60 | 79.82 | 97.47 |
| RT-DETRv4-L | 71.39 | 77.87 | 64.59 | 86.62 | 78.39 | 79.55 | 97.82 |
| RT-DETRv4-M | **74.85** | 64.25 | 68.98 | 86.41 | 77.87 | 79.38 | 96.09 |
| RT-DETRv4-S | 71.07 | 51.14 | 69.88 | 85.89 | 75.31 | 76.59 | 96.46 |
| YOLO26l | 70.50 | **88.40** | 65.77 | 84.55 | 63.49 | 77.84 | 93.47 |
| YOLO26s | 70.40 | 67.81 | 66.75 | 84.86 | 56.93 | 76.06 | 94.72 |
| YOLO26m | 68.32 | 83.52 | 60.72 | 83.80 | 44.80 | 79.55 | 95.48 |
| YOLO26x | 69.00 | 85.51 | 62.54 | 81.98 | 35.66 | 83.09 | 95.64 |

| Model | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 89.80 | **99.97** | 95.21 | **86.80** | **70.79** | 99.46 | **96.46** |
| BEAR v2 S | 92.06 | 99.69 | 94.93 | 86.57 | 68.36 | **99.72** | 94.20 |
| H2-DETR-X | 90.62 | 99.72 | 96.31 | 82.22 | 66.95 | 95.25 | 93.44 |
| H2-DETR-L | 91.97 | 99.85 | 95.50 | 82.75 | 63.24 | **99.72** | 92.44 |
| BEAR v2 T | 91.62 | 98.87 | 95.15 | 81.19 | 69.63 | 94.14 | 92.65 |
| H2-DETR-M | **92.41** | 99.69 | **98.32** | 81.66 | 69.73 | 83.50 | 94.45 |
| H2-DETR-S | 91.17 | 99.94 | 95.79 | 83.06 | 68.67 | 92.21 | 89.98 |
| RT-DETRv4-X | 60.46 | 99.74 | 94.95 | 81.14 | 64.58 | 94.86 | 92.97 |
| RT-DETRv4-L | 82.36 | 99.94 | 97.02 | 78.30 | 68.91 | 90.25 | 88.61 |
| RT-DETRv4-M | 87.40 | 98.00 | 92.63 | 81.62 | 65.54 | 86.16 | 95.34 |
| RT-DETRv4-S | 85.47 | 97.93 | 97.61 | 80.89 | 58.71 | 85.85 | 91.89 |
| YOLO26l | 91.19 | 98.80 | 88.46 | 80.51 | 59.41 | 80.41 | 91.91 |
| YOLO26s | 90.33 | 98.62 | 94.61 | 73.57 | 69.22 | 82.20 | 95.46 |
| YOLO26m | 89.83 | 99.10 | 94.68 | 77.40 | 65.68 | 82.30 | 93.90 |
| YOLO26x | 88.93 | 99.74 | 92.77 | 78.75 | 63.45 | 91.12 | 90.87 |

</details>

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

## Earlier model releases

This snapshot preserves the previous release, its checkpoint choices and its benchmarks.

At 640 × 640 on COCO val2017, **BEAR v2 S scores 58.02 box AP** with a simple C2–C3 CNN and DINOv3 ViT-S+/16. **BEAR v2 L scores 63.33 box AP** with ConvNeXt-L and ViT-L. Both use external backbone pretraining and COCO train2017 detection annotations.

## COCO performance at 640 × 640

| Model and checkpoint | Epoch | AP50:95 | AP50 | AP75 | AP-small | Params M (full / deploy) | Deploy GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| [L · selected](docs/models/BEAR_V2_L.md) | 44 | **63.33** | 80.75 | 69.47 | 47.23 | 397.79 / 394.81 | 1,894.22 |
| [H+ · ViT-H+/16](validation/training/vit-hplus-coco640-20261210/README.md) | 43 | **63.06** | 81.08 | 68.61 | 48.45 | — | — |
| [S · CNN C2–C3](docs/models/BEAR_V2_S.md) | 57 | **58.02** | 75.77 | 63.07 | 39.09 | 50.40 / — | — |

AP is COCO val2017 box AP on a 0–100 scale. The L profile counts two FLOPs per multiply–accumulate. The S row gives the full parameter count. [L compute profile](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json)

[Download the selected S weights and run inference](docs/models/BEAR_V2_S.md#weights-and-inference). The [CUDA Graph guide](docs/guides/SPATIAL_CUDA_GRAPH.md) covers the historical Spatial S and L configurations.

## RTX 5090 inference at 640 × 640

| Model | B1 eager ms | B1 graph ms | B1 graph p95 ms | B1 graph img/s | B8 eager img/s | B8 graph img/s |
|---|---:|---:|---:|---:|---:|---:|
| Bear v2 Spatial S · neck 128 | 22.61 | 8.70 | 8.71 | 114.9 | 145.4 | 147.8 |
| Bear v2 Spatial L · E44 | 28.20 | 24.53 | 24.54 | 40.8 | 41.7 | 42.0 |
| YOLO26s | 5.81 | 1.19 | 1.19 | 838.1 | 1348.2 | 2207.6 |
| YOLO26m | 6.27 | 1.84 | 1.85 | 542.3 | 1017.9 | 1026.6 |
| YOLO26l | 9.05 | 2.56 | 2.56 | 391.3 | 800.6 | 811.5 |
| YOLO26x | 9.22 | 3.61 | 3.62 | 277.0 | 432.4 | 435.3 |
| RT-DETRv4-S | 11.22 | 2.28 | 2.28 | 438.7 | 700.2 | 1127.1 |
| RT-DETRv4-M | 14.21 | 3.15 | 3.15 | 317.7 | 567.4 | 673.2 |
| RT-DETRv4-L | 16.97 | 3.86 | 3.86 | 259.2 | 467.4 | 591.8 |
| RT-DETRv4-X | 19.72 | 5.03 | 5.03 | 198.8 | 371.3 | 378.6 |

B1 is single-image latency. B8 throughput is measured with eight images per forward pass. All ten models ran on the same GPU with native deployed postprocessing. The Spatial S rows describe the archived architecture. [Protocol, checkpoints and raw timing results](validation/benchmarks/rtx5090-640-20261204/README.md)

The verified E112 exchange-off checkpoint runs at **6.12 ms** per image and **229.5 images/s** at batch eight using FP16 weights, with **58.34 box AP** on COCO val2017. [FP16, lighter P2 and exchange ablations](validation/benchmarks/spatial-s-exchange-p2-20261204/README.md)

## L architecture

| Component | L · E44 |
| --- | --- |
| Local features | ConvNeXt-Large stem and first two stages · P2/P3 |
| ViT patch features | ViT-L/16 · 24 blocks · 40 × 40 × 1,024 |
| CNN–ViT exchange | 192 channels after blocks 6, 12, 18, 24 |
| P2–P5 neck | 384 channels per level |
| Query decoder | 6 layers · 600 queries · 6 sampling points per level |

At 640 × 640, the decoder reads four grids of 160 × 160, 80 × 80, 40 × 40 and 20 × 20. [L backbone implementation](validation/training/legacy-l-mix-20261125/vitl_spatial.py) · [L epoch-44 configuration](validation/training/legacy-l-mix-20261125/epoch44.yml)

## Model records

| Checkpoint | Configuration, training and weights |
|---|---|
| L · E44 | [Configuration](validation/training/legacy-l-mix-20261125/epoch44.yml) · [Epoch history](validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) · [Checkpoint size and SHA-256](docs/models/BEAR_V2_L.md) |
| S · CNN C2–C3 | [Configuration](configs/V2-S.yml) · [EMA weights, model and training record](docs/models/BEAR_V2_S.md) |
| Historical Spatial S · E105 | [COCO checkpoint metrics](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) · [Downstream runs, split sizes and checkpoint hashes](validation/benchmarks/transfer-20261202/results.csv) |

The selected CNN C2–C3 weights are available through the [checkpoint downloader](tools/fetch_c2c3_s_weights.py). Earlier backups are available in [GitHub Releases](https://github.com/xjn0412/bear-detector-v2/releases).

## Cross-dataset detection rankings

Across the ten shared datasets, L averages **55.69** held-out test AP and historical Spatial S E105 averages **54.05**. S contributes one E105 fine-tuning run per dataset. For the other models, repeated runs are averaged within each dataset. Each of the ten datasets then receives equal weight.

| Rank | Model family | Test records | Datasets covered | Mean mAP50:95 | Mean AP75 | Mean AP50 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 18 | 10 | 55.69 | 60.59 | 85.15 |
| 2 | Bear v2 S · E105 | 14 | 14 | 54.05 | 57.82 | 83.37 |
| 3 | RT-DETRv4-L | 18 | 10 | 52.18 | 56.59 | 81.38 |
| 4 | RT-DETRv4-X | 18 | 10 | 51.47 | 55.03 | 80.23 |
| 5 | RT-DETRv4-M | 18 | 10 | 50.59 | 53.74 | 79.59 |
| 6 | RT-DETRv4-S | 18 | 10 | 50.18 | 53.29 | 79.47 |
| 7 | YOLO26m | 18 | 10 | 48.33 | 50.37 | 78.34 |
| 8 | YOLO26s | 18 | 10 | 48.32 | 50.98 | 78.92 |
| 9 | YOLO26l | 18 | 10 | 48.05 | 50.32 | 77.69 |
| 10 | YOLO26x | 18 | 10 | 47.81 | 50.13 | 76.82 |

The ranking uses 172 held-out records. The coverage columns also count four additional datasets evaluated with S E105. [E105 runs and splits](validation/benchmarks/transfer-20261202/README.md) · [Source records for all models](validation/benchmarks/combined-records.csv)

<details>
<summary>S and L test AP on each shared dataset</summary>

| Dataset | Bear v2 S · E105 | Bear v2 L |
|---|---:|---:|
| Aquarium | 55.43 | 62.31 |
| BCCD | 65.06 | 64.26 |
| CR7-DET | 56.92 | 57.90 |
| GC10-DET | 38.45 | 39.60 |
| KSDD2 | 50.46 | 51.84 |
| LoHi-WELD | 28.18 | 28.24 |
| Medical Pills | 80.92 | 80.68 |
| MinneApple | 42.12 | 46.62 |
| NEU-DET | 47.98 | 46.79 |
| RSOD | 75.00 | 78.72 |

[December splits and checkpoint selection](validation/benchmarks/transfer-20261202/README.md) · [Original eight datasets](validation/benchmarks/cross-domain/README.md) · [Industrial records](validation/benchmarks/industrial-comparison.csv)

</details>

## Project guides

[V2 documentation](docs/README.md) · [Validation archive](validation/README.md) · [Source installation reference](docs/getting-started/INSTALL.md)

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](licenses/DEIMv2-legacy.md) · [Third-party notices](THIRD_PARTY.md)
