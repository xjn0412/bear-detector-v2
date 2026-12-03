# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Weights](https://github.com/xjn0412/bear-detector-v2/releases) · [Documentation](docs/README.md) · [Validation records](validation/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 is a private object detection project. Its spatial models combine ConvNeXt detail features with DINOv3 ViT patch tokens and feed a four-scale P2–P5 query decoder. Detection training uses COCO train2017. The backbones use external pretraining.

**Bear v2 L reaches 63.33 AP on COCO val2017** (epoch 44, 640 × 640, COCO train2017 detection supervision, no Objects365 detector pretraining). Bear L and S take the first two places in both the December six-dataset and original eight-dataset transfer suites.

[Suite rankings](#cross-dataset-detection-rankings) · [December results](#december-results-by-dataset) · [COCO](#coco-val2017-detection-ranking) · [Original eight datasets](#results-by-dataset-original-eight)

## Cross-dataset detection rankings

Cells give equal-weight mean held-out box AP50:95 and within-suite rank. Unrounded means determine rank. December uses patience 30, S epoch 105 and L epoch 44. The eight-dataset suite used a 100-epoch budget (one run stopped at 97), historical spatial S and L initialized from the epoch-49 mixed head. Both industrial columns cover CR7, GC10, NEU and KSDD2. The fixed-100 four form a subset of the eight.

| Detector | Six · December | Eight · 100-epoch budget | Industrial four · 100 epochs | Industrial four · patience 20 |
|---|---:|---:|---:|---:|
| Bear v2 L | **60.28** (#1) | **51.39** (#1) | **49.03** (#1) | **49.03** (#1) |
| Bear v2 S | **57.79** (#2) | **48.29** (#2) | **47.23** (#3) | **47.23** (#3) |
| YOLO26x | 55.97 (#3) | 42.31 (#10) | 36.14 (#10) | 34.98 (#10) |
| YOLO26l | 55.52 (#4) | 42.38 (#9) | 36.91 (#9) | 36.82 (#9) |
| YOLO26m | 55.28 (#5) | 42.64 (#8) | 37.90 (#8) | 37.90 (#8) |
| RT-DETRv4-X | 54.90 (#6) | 47.10 (#4) | 46.13 (#4) | 46.13 (#4) |
| YOLO26s | 54.90 (#7) | 42.81 (#7) | 38.60 (#7) | 38.52 (#7) |
| RT-DETRv4-L | 54.82 (#8) | 47.62 (#3) | 48.58 (#2) | 48.58 (#2) |
| RT-DETRv4-M | 53.89 (#9) | 45.67 (#5) | 45.99 (#5) | 45.99 (#5) |
| RT-DETRv4-S | 53.10 (#10) | 45.29 (#6) | 45.82 (#6) | 45.82 (#6) |

[All suite means and ranks (CSV)](validation/benchmarks/suite-mean-rankings.csv) · [80 eight-dataset records](validation/benchmarks/cross-domain/eight-dataset-results.csv) · [40 industrial patience-20 records](validation/benchmarks/industrial-comparison.csv)

## December results by dataset

Ten detectors cover all six shared datasets. Bear L leads on Aquarium, LoHi-WELD, MinneApple and RSOD. Bear S leads on BCCD and Medical Pills. Cells give test AP50:95.

| Dataset | Bear v2 L | Bear v2 S | YOLO26x | YOLO26l | YOLO26m | RT-DETRv4-X | YOLO26s | RT-DETRv4-L | RT-DETRv4-M | RT-DETRv4-S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aquarium | 62.65 | 55.43 | 53.65 | 52.33 | 52.33 | 48.91 | 51.29 | 50.04 | 48.29 | 45.26 |
| BCCD | 64.26 | 65.06 | 61.40 | 60.96 | 61.85 | 60.39 | 62.40 | 60.61 | 59.19 | 59.18 |
| LoHi-WELD | 28.72 | 28.18 | 26.07 | 26.16 | 25.61 | 26.92 | 26.17 | 26.98 | 24.86 | 26.07 |
| Medical Pills | 80.68 | 80.92 | 80.48 | 80.68 | 80.33 | 78.34 | 78.14 | 78.95 | 79.88 | 80.21 |
| MinneApple | 46.35 | 42.12 | 42.19 | 41.89 | 41.47 | 39.23 | 41.60 | 39.04 | 37.86 | 35.84 |
| RSOD | 79.04 | 75.00 | 72.03 | 71.07 | 70.07 | 75.61 | 69.79 | 73.28 | 73.27 | 72.07 |

<details>
<summary>All 14 evaluations of the new Bear S</summary>

| Dataset | Test images | Selected epoch | Val AP | Test AP | Test AP50 | Test AP75 |
|---|---:|---:|---:|---:|---:|---:|
| aquarium | 63 | 7 | 54.28 | 55.43 | 83.38 | 59.92 |
| bccd | 72 | 11 | 63.67 | 65.06 | 91.10 | 74.97 |
| brain-tumor | 137 | 10 | 78.08 | 71.45 | 95.02 | 83.30 |
| cr7 | 410 | 7 | 59.44 | 56.92 | 85.76 | 59.52 |
| gc10 | 230 | 15 | 36.17 | 38.45 | 70.89 | 35.94 |
| ksdd2 | 1004 | 97 | 47.94 | 50.46 | 81.00 | 55.43 |
| lohi-weld | 605 | 8 | 26.13 | 28.18 | 65.28 | 18.44 |
| medical-pills | 18 | 11 | 79.08 | 80.92 | 99.94 | 98.86 |
| minneapple | 331 | 8 | 44.13 | 42.12 | 78.30 | 41.39 |
| neu-det | 181 | 16 | 49.13 | 47.98 | 79.73 | 49.33 |
| oi-airplane | 36 | 15 | 88.35 | 83.93 | 91.96 | 87.39 |
| rsod | 138 | 9 | 72.87 | 75.00 | 98.33 | 84.37 |
| signature | 29 | 4 | 100.00 | 100.00 | 100.00 | 100.00 |
| tiger-box | 44 | 39 | 87.13 | 84.77 | 100.00 | 100.00 |

Across these 14 datasets, S achieves **62.91** mean held-out AP. The other nine detectors do not cover all 14.

</details>

[All 68 validation/test records](validation/benchmarks/transfer-20261202/results.csv) · [Splits, epochs, checkpoints and protocol](validation/benchmarks/transfer-20261202/README.md)

## COCO val2017 detection ranking

The same ten detectors are ranked by bounding-box AP50:95 on COCO val2017 (5,000 images, 80 classes, input size 640). AP is in points on a 0–100 scale. Bear scores come from this project’s evaluations. The other scores come from the model authors, whose evaluation implementations can differ.

| Rank | Model | AP50:95 | AP50 | AP75 | Evaluation source |
|---:|---|---:|---:|---:|---|
| 1 | Bear v2 L | 63.33 | 80.75 | 69.47 | [Project · epoch 44](docs/models/BEAR_V2_L.md) |
| 2 | Bear v2 S (E105) | 58.82 | 76.31 | 64.54 | [Project validation](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) |
| 3 | YOLO26x | 57.5 | — | — | [Ultralytics](https://docs.ultralytics.com/models/yolo26/#performance-metrics) |
| 4 | RT-DETRv4-X | 57.0 | 74.6 | 62.1 | [RT-DETRv4 authors](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) |
| 5 | RT-DETRv4-L | 55.4 | 73.0 | 60.3 | [RT-DETRv4 authors](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) |
| 6 | YOLO26l | 55.0 | — | — | [Ultralytics](https://docs.ultralytics.com/models/yolo26/#performance-metrics) |
| 7 | RT-DETRv4-M | 53.7 | 71.0 | 58.4 | [RT-DETRv4 authors](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) |
| 8 | YOLO26m | 53.1 | — | — | [Ultralytics](https://docs.ultralytics.com/models/yolo26/#performance-metrics) |
| 9 | RT-DETRv4-S | 49.8 | 67.1 | 54.0 | [RT-DETRv4 authors](https://github.com/AIMIA-PKU/RT-DETRv4/blob/55fefaaed7efe2a5f72d0a18fd4e05965e35c292/README.md) |
| 10 | YOLO26s | 48.6 | — | — | [Ultralytics](https://docs.ultralytics.com/models/yolo26/#performance-metrics) |

YOLO26 entries use the standard validation AP column in the Ultralytics detection table. A dash means the cited table omits that metric. Bear v2 L’s COCO entry uses its best epoch-44 checkpoint. The eight-dataset fine-tunes started from its mixed-head epoch-49 checkpoint, which scored 63.2607 COCO AP. [L checkpoint comparison](validation/training/legacy-l-mix-20261125/README.md)

**S exchange experiment.** At epoch 112, enabling CNN–ViT exchange raised COCO AP from **58.400 to 58.655** and mean batch-one RTX 5090 forward latency from **18.89 to 21.95 ms**. [Matched results and compute costs](validation/training/s-exchange-20261130/README.md)

## Results by dataset (original eight)

Expand a dataset for validation and held-out test scores, sorted by that dataset’s test AP50:95.

<details>
<summary><strong>CR7-DET</strong> · RT-DETRv4-X · 57.97 test AP (10/10)</summary>

Seven kinds of surface defect, including inclusions, dents, oil spots and pits. Validation / test images · 410 / 410.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | RT-DETRv4-X | 59.32 | 89.07 | 61.97 | 57.97 | 88.26 | 60.34 |
| 2 | Bear v2 L | 59.35 | 89.53 | 60.90 | 57.90 | 87.67 | 60.49 |
| 3 | RT-DETRv4-L | 60.11 | 90.41 | 62.22 | 57.79 | 88.17 | 59.10 |
| 4 | RT-DETRv4-S | 59.27 | 88.95 | 61.42 | 57.57 | 88.32 | 57.89 |
| 5 | Bear v2 S | 59.40 | 88.90 | 59.84 | 57.33 | 86.78 | 58.49 |
| 6 | RT-DETRv4-M | 59.36 | 88.42 | 61.69 | 57.11 | 86.32 | 59.22 |
| 7 | YOLO26m | 55.27 | 86.12 | 57.07 | 54.16 | 85.09 | 54.90 |
| 8 | YOLO26l | 55.29 | 85.20 | 57.29 | 53.76 | 85.35 | 53.93 |
| 9 | YOLO26s | 55.89 | 87.35 | 56.15 | 53.48 | 86.27 | 53.12 |
| 10 | YOLO26x | 54.66 | 85.12 | 55.48 | 53.16 | 84.42 | 53.23 |

</details>

<details>
<summary><strong>GC10-DET</strong> · RT-DETRv4-L · 41.64 test AP (10/10)</summary>

Ten metallic surface defects, including holes, creases and oil spots. Validation / test images · 230 / 230.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | RT-DETRv4-L | 36.72 | 69.51 | 34.12 | 41.64 | 71.33 | 44.64 |
| 2 | RT-DETRv4-M | 36.45 | 73.03 | 33.50 | 41.13 | 73.07 | 42.01 |
| 3 | Bear v2 L | 37.91 | 73.65 | 32.56 | 39.60 | 71.50 | 41.03 |
| 4 | RT-DETRv4-S | 36.27 | 70.58 | 32.79 | 37.61 | 68.91 | 39.80 |
| 5 | RT-DETRv4-X | 36.09 | 68.95 | 38.07 | 37.21 | 65.36 | 36.97 |
| 6 | Bear v2 S | 36.52 | 69.25 | 34.54 | 36.43 | 66.35 | 36.11 |
| 7 | YOLO26s | 32.48 | 65.12 | 27.21 | 36.20 | 65.53 | 35.75 |
| 8 | YOLO26m | 31.97 | 63.84 | 25.79 | 34.52 | 64.91 | 30.96 |
| 9 | YOLO26x | 31.91 | 69.04 | 25.75 | 34.41 | 67.85 | 33.38 |
| 10 | YOLO26l | 29.88 | 65.21 | 23.45 | 32.62 | 64.93 | 29.94 |

</details>

<details>
<summary><strong>NEU-DET</strong> · RT-DETRv4-L · 47.71 test AP (10/10)</summary>

Six steel surface defects, including crazing, rolled-in scale and scratches. Validation / test images · 181 / 181.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | RT-DETRv4-L | 51.45 | 80.75 | 55.34 | 47.71 | 79.53 | 48.85 |
| 2 | RT-DETRv4-M | 49.92 | 77.81 | 53.04 | 47.46 | 77.95 | 49.59 |
| 3 | Bear v2 S | 50.06 | 78.48 | 54.43 | 47.45 | 80.32 | 45.35 |
| 4 | RT-DETRv4-X | 51.06 | 80.35 | 56.24 | 46.90 | 75.60 | 49.62 |
| 5 | Bear v2 L | 51.33 | 80.08 | 54.12 | 46.79 | 79.50 | 47.78 |
| 6 | YOLO26x | 47.33 | 78.20 | 50.19 | 45.91 | 79.41 | 45.62 |
| 7 | RT-DETRv4-S | 50.16 | 80.97 | 53.73 | 44.87 | 75.65 | 42.95 |
| 8 | YOLO26m | 45.93 | 76.30 | 48.44 | 44.65 | 78.80 | 45.56 |
| 9 | YOLO26l | 47.21 | 77.27 | 51.92 | 43.90 | 78.30 | 43.00 |
| 10 | YOLO26s | 44.92 | 77.21 | 46.49 | 42.47 | 76.93 | 42.47 |

</details>

<details>
<summary><strong>KSDD2</strong> · Bear v2 L · 51.84 test AP (10/10)</summary>

One industrial surface-defect class. The splits also contain defect-free images. Validation / test images · 233 / 1,004.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 49.24 | 84.66 | 46.94 | 51.84 | 83.83 | 56.98 |
| 2 | Bear v2 S | 46.57 | 88.33 | 49.84 | 47.73 | 76.95 | 49.12 |
| 3 | RT-DETRv4-L | 44.83 | 77.95 | 46.08 | 47.17 | 75.02 | 52.76 |
| 4 | RT-DETRv4-S | 42.07 | 81.87 | 43.47 | 43.22 | 74.90 | 45.06 |
| 5 | RT-DETRv4-X | 39.78 | 66.84 | 51.40 | 42.43 | 69.61 | 41.26 |
| 6 | RT-DETRv4-M | 45.23 | 75.43 | 51.96 | 38.26 | 70.77 | 34.09 |
| 7 | YOLO26s | 33.02 | 70.89 | 32.54 | 22.24 | 52.66 | 15.68 |
| 8 | YOLO26m | 28.17 | 61.91 | 22.24 | 18.29 | 46.50 | 9.20 |
| 9 | YOLO26l | 29.12 | 57.93 | 24.33 | 17.34 | 41.74 | 10.16 |
| 10 | YOLO26x | 27.21 | 48.80 | 25.03 | 11.07 | 30.69 | 5.63 |

</details>

<details>
<summary><strong>Aquarium Combined</strong> · Bear v2 L · 61.97 test AP (10/10)</summary>

Seven aquarium animal classes photographed at two aquariums. Validation / test images · 127 / 63.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 62.98 | 89.66 | 67.99 | 61.97 | 89.56 | 69.48 |
| 2 | YOLO26x | 52.71 | 81.43 | 54.88 | 53.65 | 83.87 | 57.49 |
| 3 | Bear v2 S | 52.76 | 80.18 | 56.31 | 52.94 | 79.37 | 57.20 |
| 4 | YOLO26l | 51.06 | 80.61 | 52.86 | 52.33 | 83.50 | 55.56 |
| 5 | YOLO26m | 50.61 | 79.14 | 52.31 | 52.33 | 83.23 | 55.28 |
| 6 | YOLO26s | 51.09 | 79.93 | 51.16 | 51.29 | 82.14 | 53.99 |
| 7 | RT-DETRv4-X | 52.22 | 77.28 | 54.81 | 50.13 | 81.49 | 52.99 |
| 8 | RT-DETRv4-L | 51.46 | 79.54 | 52.94 | 49.23 | 80.74 | 51.60 |
| 9 | RT-DETRv4-M | 50.54 | 77.49 | 53.01 | 48.32 | 78.52 | 50.46 |
| 10 | RT-DETRv4-S | 45.95 | 73.21 | 45.78 | 46.66 | 74.24 | 49.82 |

</details>

<details>
<summary><strong>MinneApple</strong> · Bear v2 L · 46.88 test AP (10/10)</summary>

Individual apples in orchard scenes with fruit clusters and occlusion. Validation / test images · 122 / 331.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 45.84 | 87.41 | 43.01 | 46.88 | 83.76 | 48.82 |
| 2 | Bear v2 S | 44.51 | 86.95 | 40.14 | 42.61 | 79.54 | 42.57 |
| 3 | YOLO26x | 43.89 | 86.10 | 40.20 | 42.19 | 77.32 | 42.29 |
| 4 | YOLO26l | 43.88 | 86.33 | 40.33 | 41.89 | 77.38 | 41.62 |
| 5 | YOLO26m | 43.15 | 85.92 | 37.76 | 41.47 | 78.23 | 40.20 |
| 6 | YOLO26s | 41.91 | 84.22 | 36.04 | 40.82 | 75.83 | 39.96 |
| 7 | RT-DETRv4-X | 41.03 | 82.88 | 36.08 | 39.66 | 73.99 | 38.67 |
| 8 | RT-DETRv4-M | 40.34 | 81.87 | 35.61 | 37.80 | 71.08 | 36.93 |
| 9 | RT-DETRv4-L | 41.56 | 83.31 | 37.08 | 36.94 | 71.37 | 34.98 |
| 10 | RT-DETRv4-S | 38.01 | 80.98 | 30.45 | 35.85 | 69.51 | 33.61 |

</details>

<details>
<summary><strong>RSOD</strong> · Bear v2 L · 78.39 test AP (10/10)</summary>

Aircraft, oil tanks, playgrounds and overpasses in aerial images. The benchmark uses the 936 annotated images. Validation / test images · 140 / 138.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 77.08 | 98.85 | 89.63 | 78.39 | 98.33 | 90.85 |
| 2 | RT-DETRv4-X | 75.95 | 96.70 | 86.33 | 75.46 | 96.99 | 86.17 |
| 3 | Bear v2 S | 72.78 | 98.23 | 79.14 | 74.06 | 99.13 | 83.99 |
| 4 | RT-DETRv4-L | 74.66 | 97.67 | 85.66 | 73.82 | 97.36 | 85.64 |
| 5 | YOLO26x | 73.17 | 98.44 | 82.37 | 72.03 | 94.36 | 81.81 |
| 6 | RT-DETRv4-M | 72.22 | 96.94 | 79.94 | 71.33 | 95.32 | 81.05 |
| 7 | YOLO26l | 73.47 | 97.56 | 85.18 | 71.07 | 94.47 | 81.22 |
| 8 | RT-DETRv4-S | 69.15 | 94.21 | 77.44 | 70.35 | 96.73 | 78.98 |
| 9 | YOLO26m | 72.12 | 96.83 | 82.73 | 70.07 | 96.24 | 80.05 |
| 10 | YOLO26s | 71.47 | 97.06 | 79.87 | 69.79 | 96.66 | 80.93 |

</details>

<details>
<summary><strong>LoHi-WELD</strong> · Bear v2 S · 27.764 test AP (10/10)</summary>

Four robotic weld-bead defects across low- and high-resolution camera views. Validation / test images · 425 / 605.

| Rank | Model | Val AP | Val AP50 | Val AP75 | Test AP | Test AP50 | Test AP75 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Bear v2 S | 26.63 | 62.87 | 16.35 | 27.764 | 64.71 | 18.63 |
| 2 | Bear v2 L | 26.97 | 63.64 | 17.52 | 27.758 | 64.51 | 19.47 |
| 3 | RT-DETRv4-X | 25.77 | 61.68 | 15.82 | 27.002 | 63.05 | 17.69 |
| 4 | RT-DETRv4-L | 25.51 | 60.17 | 16.47 | 26.631 | 62.93 | 17.55 |
| 5 | RT-DETRv4-S | 24.51 | 59.23 | 14.93 | 26.177 | 61.48 | 16.31 |
| 6 | YOLO26s | 24.97 | 60.52 | 15.39 | 26.170 | 62.10 | 16.93 |
| 7 | YOLO26l | 25.05 | 60.51 | 14.69 | 26.162 | 61.96 | 16.69 |
| 8 | YOLO26x | 24.66 | 59.81 | 14.82 | 26.074 | 61.55 | 16.71 |
| 9 | YOLO26m | 23.97 | 58.37 | 13.88 | 25.611 | 60.55 | 16.23 |
| 10 | RT-DETRv4-M | 23.26 | 55.36 | 14.37 | 23.931 | 55.88 | 16.23 |

</details>

[Dataset sources and split definitions](validation/benchmarks/cross-domain/README.md) · [Original four CSV](validation/benchmarks/cross-domain/fixed100-progress.csv) · [Expansion CSV](validation/benchmarks/cross-domain/expansion-progress.csv)

## Release checkpoint profiles on COCO val2017

Best recorded checkpoints on the 5,000-image validation split at 640 × 640. AP is in points. Each row reports all metrics from the epoch selected by bbox AP50:95.

| Model | Full params | GFLOPs/image | Best epoch | AP50:95 | AP50 | AP-small |
|---|---:|---:|---:|---:|---:|---:|
| [Bear v2 L](docs/models/BEAR_V2_L.md) | 397.79M | [1,894.22](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json) | 44 | **63.33** | 80.75 | 47.23 |
| [S · ConvNeXt-Small + ViT-S+/16](validation/training/legacy-s-spatial-20261125/README.md) | 45.27M | [298.73](validation/training/legacy-s-spatial-20261125/deploy-profile.json) | 71 | **57.93** | 75.71 | 40.33 |

GFLOPs count one deployed forward pass per 640 × 640 image, with two FLOPs per multiply–accumulate.

[L model and epoch-44 checkpoint](docs/models/BEAR_V2_L.md) · [All 87 S epochs](validation/training/legacy-s-spatial-20261125/epochs.csv)

## Models and checkpoints

| Model family | Architecture and records |
|---|---|
| Bear v2 L | ConvNeXt-L and ViT-L/16 exchange features at four depths. [Epoch-44 configuration and checkpoint checksum](docs/models/BEAR_V2_L.md) |
| Spatial S | A 96-channel exchange connects ConvNeXt-Small and ViT-S+/16. The 192-channel decoder uses 600 queries. [Architecture, checkpoints and compute](validation/training/legacy-s-spatial-20261125/README.md) |

## Historical industrial benchmarks

<details>
<summary>Original four datasets, patience-20 baseline and fixed-100 comparison</summary>

Validation / held-out test bbox AP50:95 at 640. The comparison uses the benchmark’s selected fine-tuned checkpoint for each model and dataset.

Bold marks the highest held-out test AP50:95 on each dataset.

| Model | CR7-DET | GC10-DET | NEU-DET | KSDD2 | Four-dataset mean |
|---|---:|---:|---:|---:|---:|
| Bear v2 S | 59.40 / 57.33 | 36.52 / 36.43 | 50.06 / 47.45 | 46.57 / 47.73 | 48.14 / 47.23 |
| Bear v2 L | 59.35 / 57.90 | 37.91 / 39.60 | 51.33 / 46.79 | 49.24 / **51.84** | 49.46 / 49.03 |
| YOLO26s | 55.89 / 53.48 | 32.48 / 36.20 | 44.55 / 42.16 | 33.02 / 22.24 | 41.49 / 38.52 |
| YOLO26m | 55.27 / 54.16 | 31.97 / 34.52 | 45.93 / 44.65 | 28.17 / 18.29 | 40.33 / 37.90 |
| YOLO26l | 55.29 / 53.76 | 27.92 / 32.27 | 47.21 / 43.90 | 29.12 / 17.34 | 39.88 / 36.82 |
| YOLO26x | 53.99 / 51.80 | 29.21 / 31.14 | 47.33 / 45.91 | 27.21 / 11.07 | 39.44 / 34.98 |
| RT-DETRv4-S | 59.27 / 57.57 | 36.27 / 37.61 | 50.16 / 44.87 | 42.07 / 43.22 | 46.94 / 45.82 |
| RT-DETRv4-M | 59.36 / 57.11 | 36.45 / 41.13 | 49.92 / 47.46 | 45.23 / 38.26 | 47.74 / 45.99 |
| RT-DETRv4-L | 60.11 / 57.79 | 36.72 / **41.64** | 51.45 / **47.71** | 44.83 / 47.17 | 48.28 / 48.58 |
| RT-DETRv4-X | 59.32 / **57.98** | 36.09 / 37.21 | 51.06 / 46.90 | 39.78 / 42.43 | 46.56 / 46.13 |

The mean column gives equally weighted validation / test AP50:95 across the four patience-20 benchmarks. [Eight dataset descriptions and fixed-100 scoring](validation/benchmarks/cross-domain/README.md)

The fixed-100 comparison is complete for all 40 original runs. Bear v2 L leads the four-dataset held-out mean with 49.03 AP and 80.63 AP50. [Fixed-100 results and comparison with patience 20](validation/benchmarks/cross-domain/README.md#original-four-datasets-at-100-epochs)

[Validation and test AP, AP50 and AP75 for all 40 runs](validation/benchmarks/industrial-comparison.csv) · [Bear and YOLO protocol and inference speed](validation/benchmarks/spatial-industrial-20261125/README.md) · [RT-DETRv4 protocol and checkpoints](validation/benchmarks/rtdetrv4-industrial/README.md)

</details>

## Get started

[Source installation](docs/getting-started/INSTALL.md) · [L model configuration](validation/training/legacy-l-mix-20261125/epoch44.yml) · [Documentation and experiment archive](docs/README.md)

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
