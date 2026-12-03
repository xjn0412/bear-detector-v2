# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Weights](https://github.com/xjn0412/bear-detector-v2/releases) · [Documentation](docs/README.md) · [Validation records](validation/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 is a private object detection project. Its spatial models combine ConvNeXt detail features with DINOv3 ViT patch tokens and feed a four-scale P2–P5 query decoder. Detection training uses COCO train2017. The backbones use external pretraining.

**Bear v2 L reaches 63.33 box AP on COCO val2017 at 640 × 640** (epoch 44), using COCO train2017 detection supervision without Objects365 detection pretraining.

## Cross-dataset detection rankings

The archive contains **188 held-out transfer evaluation records across 14 distinct datasets and ten model families** (104 unique family–dataset pairs). All ten models cover ten datasets. Their 184 records contribute to the ranking. Four additional S-only records contribute to coverage.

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

Average the recorded test scores within each model family and dataset, then average the ten shared datasets equally. Rank by unrounded mAP50:95. AP75 and AP50 use the same weights. Coverage includes Brain Tumor, Open Images Airplane, Signature and Tiger for S only.

Sources are the December transfer suite (68 records), the original eight-dataset suite (80), and the industrial patience-20 suite (40). The fixed-100 industrial subset already appears in the eight-dataset suite. This is a family-level summary across checkpoint versions and stopping protocols.

[Ranking CSV](validation/benchmarks/combined-rankings.csv) · [All 188 validation/test records](validation/benchmarks/combined-records.csv) · [December splits and checkpoints](validation/benchmarks/transfer-20261202/README.md) · [Original eight datasets](validation/benchmarks/cross-domain/README.md) · [Industrial records](validation/benchmarks/industrial-comparison.csv)

[L model and complexity](docs/models/BEAR_V2_L.md) · [S model and complexity](validation/training/legacy-s-spatial-20261125/README.md) · [S exchange ablation](validation/training/s-exchange-20261130/README.md) · [COCO checkpoint metrics](validation/benchmarks/transfer-20261202/coco-checkpoints.csv)

## Get started

[Source installation](docs/getting-started/INSTALL.md) · [L model configuration](validation/training/legacy-l-mix-20261125/epoch44.yml) · [Documentation and experiment archive](docs/README.md)

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
