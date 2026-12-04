# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Model records](#model-records) · [Documentation](docs/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

Bear v2 combines ConvNeXt features for local detail with DINOv3 ViT features for scene context. At 640 × 640, **Bear v2 L reaches 63.33 box AP** on COCO val2017 and **Bear v2 S reaches 58.82**. Both use external backbone pretraining and COCO train2017 as their only source of detection annotations.

## COCO performance at 640 × 640

| Model and checkpoint | Epoch | AP50:95 | AP50 | AP75 | AP-small | Params M (full / deploy) | Deploy GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| [L · selected](docs/models/BEAR_V2_L.md) | 44 | **63.33** | 80.75 | 69.47 | 47.23 | 397.79 / 394.81 | 1,894.22 |
| [S · December transfer checkpoint](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) | 105 | **58.82** | 76.31 | 64.54 | 40.69 | — | — |
| [S · original spatial model](validation/training/legacy-s-spatial-20261125/README.md) | 71 | 57.93 | 75.71 | 63.43 | 40.33 | 45.27 / 44.47 | 298.73 |

AP is COCO val2017 box AP on a 0–100 scale. GFLOPs count one deployed forward per image at two FLOPs per multiply–accumulate. The archive provides a compute profile for S epoch 71 and L epoch 44. [S profile](validation/training/legacy-s-spatial-20261125/deploy-profile.json) · [L profile](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json)

## Architecture

| Component | S · original spatial model | L · selected model |
|---|---|---|
| Local features | ConvNeXt-Small · P2/P3 | ConvNeXt-Large stem and first two stages · P2/P3 |
| ViT patch features | ViT-S+/16 · 12 blocks · 40 × 40 × 384 | ViT-L/16 · 24 blocks · 40 × 40 × 1,024 |
| CNN–ViT exchange | 96 channels after blocks 3, 6, 9, 12 | 192 channels after blocks 6, 12, 18, 24 |
| P2–P5 neck | 192 channels per level | 384 channels per level |
| Query decoder | 6 layers · 600 queries · 6 sampling points per level | 6 layers · 600 queries · 6 sampling points per level |

At 640 × 640, the decoder reads four grids of 160 × 160, 80 × 80, 40 × 40 and 20 × 20. The exchange gives each ViT patch access to the CNN detail within its footprint and sends context back to the fine grids. [S architecture](validation/training/legacy-s-spatial-20261125/architecture.json) · [Exchange design](validation/training/s-exchange-20261130/README.md) · [L backbone implementation](validation/training/legacy-l-mix-20261125/vitl_spatial.py) · [L epoch-44 configuration](validation/training/legacy-l-mix-20261125/epoch44.yml)

### S exchange cost on RTX 5090

| Epoch 112 | AP50:95 | AP-small | GFLOPs | PyTorch batch-1 latency |
|---|---:|---:|---:|---:|
| Exchange off | 58.400 | 41.367 | 289.65 | 18.89 ms |
| Exchange on | 58.655 | 41.315 | 298.73 | 21.95 ms |

Enabling exchange gained 0.255 AP and added 3.06 ms to the mean forward time. Both runs used the same starting weights. Timing covers eager PyTorch from a resident GPU image to raw predictions with FP16 autocast and protected FP32 paths. [Timing protocol and epoch history](validation/training/s-exchange-20261130/README.md)

## Model records

| Checkpoint | Configuration, training and weights |
|---|---|
| L · E44 | [Configuration](validation/training/legacy-l-mix-20261125/epoch44.yml) · [Epoch history](validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) · [Checkpoint size and SHA-256](docs/models/BEAR_V2_L.md) |
| S · E105 | [COCO checkpoint metrics](validation/benchmarks/transfer-20261202/coco-checkpoints.csv) · [Downstream runs, split sizes and checkpoint hashes](validation/benchmarks/transfer-20261202/results.csv) |
| S · E71 | [Model record](validation/training/legacy-s-spatial-20261125/README.md) · [All 87 epochs](validation/training/legacy-s-spatial-20261125/epochs.csv) |

The private repository currently lists no downloadable release assets. The L checkpoint record includes the expected file size and SHA-256 for verifying an existing copy. [GitHub Releases](https://github.com/xjn0412/bear-detector-v2/releases)

## Cross-dataset detection rankings

**Across the ten shared datasets, L averages 55.69 held-out test AP and S averages 53.56.** Each model was fine-tuned on each dataset. Repeated runs are averaged within each model family and dataset, then the ten datasets receive equal weight. The ranking uses 184 of the archive’s 188 records. The remaining four cover S-only datasets.

| Rank | Model family | Test records | Datasets covered | Mean mAP50:95 | Mean AP75 | Mean AP50 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 18 | 10 | 55.69 | 60.59 | 85.15 |
| 2 | Bear v2 S | 26 | 14 | 53.56 | 56.99 | 82.78 |
| 3 | RT-DETRv4-L | 18 | 10 | 52.18 | 56.59 | 81.38 |
| 4 | RT-DETRv4-X | 18 | 10 | 51.47 | 55.03 | 80.23 |
| 5 | RT-DETRv4-M | 18 | 10 | 50.59 | 53.74 | 79.59 |
| 6 | RT-DETRv4-S | 18 | 10 | 50.18 | 53.29 | 79.47 |
| 7 | YOLO26m | 18 | 10 | 48.33 | 50.37 | 78.34 |
| 8 | YOLO26s | 18 | 10 | 48.32 | 50.98 | 78.92 |
| 9 | YOLO26l | 18 | 10 | 48.05 | 50.32 | 77.69 |
| 10 | YOLO26x | 18 | 10 | 47.81 | 50.13 | 76.82 |

The record and coverage columns include all 14 datasets. Ranking uses unrounded mAP50:95. Checkpoint versions and stopping rules vary across the December suite (68 records), the original eight-dataset suite (80), and the industrial patience-20 suite (40). [Ranking CSV](validation/benchmarks/combined-rankings.csv) · [All validation and test records](validation/benchmarks/combined-records.csv)

<details>
<summary>S and L test AP on each shared dataset</summary>

| Dataset | Bear v2 S | Bear v2 L |
|---|---:|---:|
| Aquarium | 54.18 | 62.31 |
| BCCD | 65.06 | 64.26 |
| CR7-DET | 57.19 | 57.90 |
| GC10-DET | 37.10 | 39.60 |
| KSDD2 | 48.64 | 51.84 |
| LoHi-WELD | 27.97 | 28.24 |
| Medical Pills | 80.92 | 80.68 |
| MinneApple | 42.36 | 46.62 |
| NEU-DET | 47.63 | 46.79 |
| RSOD | 74.53 | 78.72 |

[December splits and checkpoint selection](validation/benchmarks/transfer-20261202/README.md) · [Original eight datasets](validation/benchmarks/cross-domain/README.md) · [Industrial records](validation/benchmarks/industrial-comparison.csv)

</details>

## Project guides

[V2 documentation](docs/README.md) · [Validation archive](validation/README.md) · [Source installation reference](docs/getting-started/INSTALL.md)

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
