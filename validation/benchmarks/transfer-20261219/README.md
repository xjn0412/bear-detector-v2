# Transfer benchmark · December 19, 2026

[Models](../../../README.md#models) · [Archive](../../../HISTORY.md) · [Split definitions](../transfer-20261218/README.md)

[Model rankings](summary.csv) · [Held-out scores](scores.csv) · [Validation curves](epochs.csv) · [Previous benchmark](https://github.com/xjn0412/bear-detector-v2/tree/0282d9494e8961585f2000bed481cfcc1e9e1b9a/validation/benchmarks/transfer-20261218)

## Held-out detection results

**H2-DETR-X** led on mAP50–95 (**63.01**). **H2-DETR-L** led on mAP50 (**88.48**). Each score is the equal-weight mean of 14 held-out datasets. For each dataset, mAP50–95 averages box AP over ten IoU thresholds from 0.50 to 0.95. AP50 uses IoU 0.50. The 210 runs covered **14,329 epochs** in total, ranging from 21 to 167 per run. Every model covers the same 14 datasets. We used one seed (42), so the ranking does not measure variation between seeds.

| Model | Mean mAP50–95 ↑ | AP rank | Mean mAP50 ↑ | AP50 rank |
|---|---:|---:|---:|---:|
| H2-DETR-X | **63.01** | 1 | 88.10 | 2 |
| H2-DETR-L | 62.95 | 2 | **88.48** | 1 |
| RT-DETRv4-X | 62.47 | 3 | 87.49 | 3 |
| BEAR v2 L | 62.27 | 4 | 86.80 | 7 |
| H2-DETR-M | 61.65 | 5 | 86.98 | 5 |
| RT-DETRv4-L | 61.60 | 6 | 86.83 | 6 |
| H2-DETR-S | 61.30 | 7 | 87.12 | 4 |
| RT-DETRv4-M | 61.22 | 8 | 86.70 | 8 |
| RT-DETRv4-S | 60.77 | 9 | 86.36 | 9 |
| BEAR v2 S | 60.29 | 10 | 85.06 | 10 |
| BEAR v2 T | 58.52 | 11 | 82.86 | 11 |
| YOLO26l | 54.65 | 12 | 82.50 | 12 |
| YOLO26m | 54.09 | 13 | 80.12 | 15 |
| YOLO26s | 53.74 | 14 | 81.31 | 13 |
| YOLO26x | 53.65 | 15 | 80.81 | 14 |

<details>
<summary>mAP50–95 by dataset (14 datasets, 15 models)</summary>

The highest score in each column is **bold**. Maritime and Smoke refer to Aerial Maritime Drone and Wildfire Smoke.

| Model | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| H2-DETR-X | 42.08 | 42.37 | 36.57 | 59.22 | **52.92** | 60.04 | 89.89 |
| H2-DETR-L | **42.65** | 40.43 | 38.79 | 60.63 | 50.13 | 58.38 | 90.01 |
| RT-DETRv4-X | 40.89 | 39.92 | 36.68 | 60.44 | 50.39 | 55.21 | 89.86 |
| BEAR v2 L | 40.30 | 36.27 | 35.86 | 59.46 | 52.86 | **60.17** | **90.69** |
| H2-DETR-M | 42.19 | 40.61 | 39.56 | **60.64** | 45.62 | 56.93 | 89.01 |
| RT-DETRv4-L | 41.77 | 36.48 | 39.45 | 59.66 | 51.55 | 53.90 | 89.67 |
| H2-DETR-S | 40.93 | 36.01 | 37.08 | 59.98 | 45.70 | 57.32 | 88.14 |
| RT-DETRv4-M | 41.53 | 39.70 | 37.55 | 60.05 | 49.60 | 54.53 | 88.80 |
| RT-DETRv4-S | 42.14 | 38.41 | 35.58 | 60.15 | 50.91 | 55.23 | 86.87 |
| BEAR v2 S | 40.12 | 29.98 | 36.86 | 58.55 | 47.32 | 55.64 | 89.62 |
| BEAR v2 T | 40.80 | 26.50 | **39.58** | 58.08 | 44.83 | 47.84 | 88.34 |
| YOLO26l | 38.86 | 45.71 | 33.38 | 55.78 | 28.08 | 53.58 | 83.16 |
| YOLO26m | 35.16 | **49.35** | 32.13 | 56.66 | 25.62 | 54.07 | 81.25 |
| YOLO26s | 35.70 | 40.37 | 28.66 | 56.12 | 27.48 | 53.01 | 83.71 |
| YOLO26x | 36.42 | 46.71 | 29.78 | 55.90 | 27.85 | 53.23 | 83.65 |

| Model | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| H2-DETR-X | 64.85 | 93.31 | 93.10 | 62.69 | 41.61 | 83.39 | 60.03 |
| H2-DETR-L | 64.78 | 94.24 | 93.06 | 62.05 | 44.38 | 81.71 | 60.08 |
| RT-DETRv4-X | 65.35 | 93.48 | 92.85 | 60.23 | **47.55** | 80.52 | **61.23** |
| BEAR v2 L | 64.61 | **94.76** | 92.88 | 59.98 | 39.76 | **87.24** | 57.02 |
| H2-DETR-M | 64.70 | 94.23 | **93.38** | 60.54 | 42.80 | 75.15 | 57.71 |
| RT-DETRv4-L | 63.54 | 93.11 | 90.30 | 61.66 | 44.50 | 76.71 | 60.16 |
| H2-DETR-S | 65.41 | 92.97 | 92.79 | **62.79** | 43.59 | 75.53 | 60.01 |
| RT-DETRv4-M | 64.49 | 92.76 | 88.11 | 60.20 | 45.79 | 74.31 | 59.62 |
| RT-DETRv4-S | **65.91** | 93.62 | 91.49 | 57.49 | 40.31 | 73.94 | 58.70 |
| BEAR v2 S | 63.45 | 92.30 | 92.12 | 55.16 | 41.68 | 81.91 | 59.33 |
| BEAR v2 T | 62.39 | 92.52 | 89.51 | 56.67 | 37.52 | 76.00 | 58.74 |
| YOLO26l | 61.14 | 89.82 | 90.21 | 52.31 | 36.60 | 40.98 | 55.48 |
| YOLO26m | 62.34 | 89.44 | 88.11 | 51.57 | 37.86 | 37.60 | 56.12 |
| YOLO26s | 61.37 | 89.68 | 88.84 | 52.83 | 34.79 | 41.66 | 58.20 |
| YOLO26x | 61.69 | 89.44 | 90.03 | 50.07 | 35.13 | 34.65 | 56.52 |

</details>

<details>
<summary>mAP50 by dataset (14 datasets, 15 models)</summary>

The highest score in each column is **bold**. Maritime and Smoke refer to Aerial Maritime Drone and Wildfire Smoke.

| Model | NEU-DET | PCB | GC10-DET | CR7-DET | KSDD2 | Aquarium | Wildlife |
|---|---:|---:|---:|---:|---:|---:|---:|
| H2-DETR-X | 74.17 | 88.76 | 67.47 | 87.26 | **87.82** | 89.27 | 98.87 |
| H2-DETR-L | **74.86** | 85.31 | 70.50 | 90.11 | 84.71 | 87.90 | **99.03** |
| RT-DETRv4-X | 73.44 | 85.78 | 70.04 | **90.11** | 86.02 | 83.96 | 98.62 |
| BEAR v2 L | 72.47 | 79.59 | 69.52 | 88.58 | 83.38 | **91.04** | 98.98 |
| H2-DETR-M | 73.16 | 85.89 | 72.72 | 89.02 | 79.59 | 87.62 | 98.86 |
| RT-DETRv4-L | 74.71 | 82.91 | 71.01 | 88.14 | 83.92 | 84.98 | 98.66 |
| H2-DETR-S | 72.80 | 83.04 | 70.55 | 88.78 | 84.01 | 87.14 | 98.31 |
| RT-DETRv4-M | 73.33 | 84.91 | 69.03 | 88.57 | 83.99 | 86.13 | 98.49 |
| RT-DETRv4-S | 74.46 | 84.64 | 72.19 | 88.89 | 83.09 | 85.39 | 96.86 |
| BEAR v2 S | 71.40 | 67.32 | 67.83 | 88.42 | 81.86 | 85.12 | 98.80 |
| BEAR v2 T | 71.96 | 58.52 | **72.87** | 86.73 | 78.59 | 78.26 | 96.99 |
| YOLO26l | 72.99 | 91.51 | 67.03 | 85.32 | 60.42 | 84.98 | 96.85 |
| YOLO26m | 69.45 | **92.96** | 66.54 | 86.02 | 55.84 | 84.99 | 95.74 |
| YOLO26s | 71.05 | 85.74 | 59.57 | 85.75 | 58.60 | 83.93 | 96.43 |
| YOLO26x | 69.02 | 92.44 | 60.52 | 85.95 | 60.58 | 83.92 | 96.78 |

| Model | BCCD | Pills | Penn–Fudan | Pothole | Maritime | Raccoon | Smoke |
|---|---:|---:|---:|---:|---:|---:|---:|
| H2-DETR-X | 92.96 | 99.00 | 98.50 | 87.63 | 67.07 | 98.35 | 96.22 |
| H2-DETR-L | 92.56 | 99.84 | 98.22 | **89.74** | 68.75 | 99.72 | **97.54** |
| RT-DETRv4-X | **93.07** | 98.93 | 96.99 | 84.89 | **71.33** | 95.89 | 95.76 |
| BEAR v2 L | 92.00 | **99.97** | 96.10 | 85.79 | 64.77 | **100.00** | 92.98 |
| H2-DETR-M | 92.46 | 99.67 | **98.54** | 87.36 | 70.19 | 89.49 | 93.16 |
| RT-DETRv4-L | 91.25 | 99.87 | 94.34 | 87.21 | 68.30 | 94.61 | 95.71 |
| H2-DETR-S | 92.51 | 99.80 | 98.06 | 88.89 | 70.60 | 90.95 | 94.19 |
| RT-DETRv4-M | 91.77 | 99.35 | 94.58 | 87.03 | 70.92 | 92.66 | 93.02 |
| RT-DETRv4-S | 92.50 | 99.78 | 98.04 | 82.30 | 64.90 | 90.31 | 95.62 |
| BEAR v2 S | 91.25 | 98.80 | 96.23 | 83.04 | 67.39 | 96.89 | 96.52 |
| BEAR v2 T | 91.57 | 99.44 | 93.97 | 81.88 | 61.85 | 91.06 | 96.33 |
| YOLO26l | 89.57 | 98.61 | 95.29 | 79.52 | 63.57 | 75.63 | 93.73 |
| YOLO26m | 89.32 | 98.75 | 93.77 | 77.38 | 66.85 | 51.89 | 92.14 |
| YOLO26s | 89.66 | 98.91 | 95.43 | 84.26 | 66.15 | 68.61 | 94.31 |
| YOLO26x | 90.99 | 98.61 | 94.78 | 76.94 | 63.41 | 63.83 | 93.59 |

</details>

## Reading the data

- [summary.csv](summary.csv) ranks the two means separately using unrounded scores on a 0–100 scale. The tables display two decimal places. Bold marks the highest score in each metric.
- [scores.csv](scores.csv) has one row per model and dataset. The held-out metrics are `ap`, `ap50` and `ap75`. The `val_ap` column records the validation score used for checkpoint selection. The split sizes count images. The columns `source`, `manifest`, `sha256` and `teacher` contain SHA-256 digests of the starting weights, split manifest, selected weights and teacher weights, respectively. Schedule lengths are in epochs and warmup is in optimizer steps. Empty fields indicate settings that the trainer did not record or use.
- [epochs.csv](epochs.csv) contains the validation box AP, best epoch so far and elapsed seconds for every epoch. Epoch numbers start at 1 within each run. The final row of each run is 20 epochs after the first occurrence of its maximum validation AP.

We matched all 15 starting checkpoints against the [COCO checkpoint hashes](../coco-640.csv). We verified the selected checkpoint and split hashes, the complete epoch sequences and the stopping rule on all 210 pairs. The [archived results](https://github.com/xjn0412/bear-detector-v2/blob/0282d9494e8961585f2000bed481cfcc1e9e1b9a/HISTORY.md) use a different training protocol and are excluded from these means.

## Protocol

The benchmark covers BEAR v2 T/S/L, YOLO26 S/M/L/X, H2-DETR S/M/L/X and RT-DETRv4 S/M/L/X. Each model starts from its COCO checkpoint independently for each of the 14 datasets. The original split manifests identify images by SHA-256 of decoded BGR pixels. We use a single seed (42). Training settings are fixed before looking at held-out results.

Each run evaluates validation box mAP50–95 every epoch. The first strictly highest value wins. Ties count toward patience. Training ends when the epoch number reaches the best epoch plus 20, including on nonindustrial datasets. The learning rate stays at its final scheduled value if training extends past the nominal schedule. The selected weights are evaluated on the held-out split with pycocotools at 640 × 640. We average each model’s 14 dataset scores with equal weight.

## Baselines

Each baseline uses its upstream training code. Single-GPU batches and the common stopping rule adapt the published schedules. Validation uses each trainer’s native box AP, so preprocessing, confidence filtering and rounding can differ. The final test uses the same COCO metric for all families. YOLO uses square letterboxing and native prediction with confidence 0.001, IoU 0.7 and at most 300 detections. DETR models use a direct resize and the 300 highest class scores across queries.

- [YOLO26](https://docs.ultralytics.com/modes/train/) uses Ultralytics 8.4.245 with its default optimizer selection, augmentation, EMA, 100-epoch learning-rate schedule and batch 16. The stopping callback selects the best validation box AP.
- [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694) uses each size’s COCO configuration, checkpoint tuning, AMP, EMA, native transforms, SciPy assignment and the upstream learning rates.
- [RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292) uses its size-specific tuning config, AMP, EMA and adaptive distillation. The frozen [DINOv3 ViT-B/16 LVD-1689M](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) teacher is loaded via timm 1.0.22. The original teacher preprocessing and normalized patch-token interface are retained. Learning rates and the EMA update rate scale by batch / 32. EMA warmup scales inversely and LR warmup is capped at three epochs.

H2-DETR and RT-DETRv4 use batch 16 for S/M and 8 for L/X. If a batch of 16 exceeds GPU memory, the runner restarts that pair at batch 8 and records the actual setting.

## BEAR v2

BEAR uses AdamW with weight decay 0.0001 on multidimensional parameters, gradient clipping at 1.0, BF16 backbone and encoder autocast, and an FP32 decoder. Validation uses the current model weights. The learning rate warms up linearly, then follows cosine decay to 10% of its peak. Each image has a 50% chance of a horizontal flip. Brightness varies uniformly around 1.0.

| Model | Batch | Base head and neck LR | Base backbone / head ratio |
|---|---:|---:|---:|
| T | 16 | 0.0004 | 0.20 |
| S | 16 | 0.0003 | 0.12 |
| L | 8 | 0.0002 | 0.06 |

Multiply the base head LR by the image-count factor. Multiply that adjusted LR by the model’s backbone ratio and the additional backbone factor to obtain the backbone LR. Warmup is capped at 250 optimizer steps.

| Training images | LR factor | Additional backbone factor | Warmup epochs | Schedule epochs | Brightness |
|---|---:|---:|---:|---:|---:|
| Under 400 | 0.50 | 0.40 | 2 | 60 | ±5% |
| 400–1,499 | 0.75 | 0.70 | 3 | 80 | ±10% |
| 1,500 or more | 1.00 | 1.00 | 4 | 100 | ±15% |

## Dataset splits

| Dataset | Key | Train | Validation | Held out |
|---|---|---:|---:|---:|
| NEU-DET | neu | 1223 | 216 | 360 |
| PCB | pcb | 452 | 60 | 181 |
| GC10-DET | gc10 | 1845 | 224 | 224 |
| CR7-DET | cr7 | 3267 | 407 | 407 |
| KSDD2 | ksdd2 | 2098 | 233 | 1004 |
| Aquarium | aquarium | 448 | 127 | 63 |
| Wildlife | wildlife | 1027 | 220 | 216 |
| BCCD | bccd | 205 | 87 | 72 |
| Pills | pills | 336 | 59 | 112 |
| Penn–Fudan | penn | 82 | 14 | 74 |
| Pothole | pothole | 465 | 133 | 67 |
| Maritime | maritime | 371 | 105 | 32 |
| Raccoon | raccoon | 150 | 29 | 17 |
| Smoke | smoke | 516 | 147 | 74 |

KSDD2 uses bounding boxes derived from defect masks. For the original split definitions, see the [dataset documentation](../transfer-20261218/README.md).
