# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Model records](#model-records) · [Documentation](docs/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

At 640 × 640 on COCO val2017, **BEAR v2 S scores 58.02 box AP** with a simple C2–C3 CNN and DINOv3 ViT-S+/16. **BEAR v2 L scores 63.33 box AP** with ConvNeXt-L and ViT-L. Both use external backbone pretraining and COCO train2017 detection annotations.

## COCO performance at 640 × 640

| Model and checkpoint | Epoch | AP50:95 | AP50 | AP75 | AP-small | Params M (full / deploy) | Deploy GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| [L · selected](docs/models/BEAR_V2_L.md) | 44 | **63.33** | 80.75 | 69.47 | 47.23 | 397.79 / 394.81 | 1,894.22 |
| [H+ · ViT-H+/16](validation/training/vit-hplus-coco640-20261210/README.md) | 43 | **63.06** | 81.08 | 68.61 | 48.45 | — | — |
| [S · CNN C2–C3](docs/models/BEAR_V2_S.md) | 57 | **58.02** | 75.77 | 63.07 | 39.09 | 50.40 / — | — |
| [T · ViT-T+](docs/models/BEAR_V2_T.md) | 131 | **53.36** | 70.57 | 57.96 | 34.75 | 18.53 / — | — |

[Download T and run inference](docs/models/BEAR_V2_T.md#weights-and-inference) · [Instance masks and video tracking](docs/guides/INSTANCES.md). The experimental T mask head scored 39.33 mask AP on COCO val2017.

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
| T · ViT-T+ | [Configuration](configs/V2-T-ViT.yml) · [Weights and model record](docs/models/BEAR_V2_T.md) · [132 validation epochs](validation/training/bear-v2-t/epochs.csv) |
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

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
