# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Weights](https://github.com/xjn0412/bear-detector-v2/releases) · [Documentation](docs/README.md) · [Validation records](validation/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 is a private object detection project. Its spatial models combine ConvNeXt detail features with DINOv3 ViT patch tokens and feed a four-scale P2–P5 query decoder. Detection training uses COCO train2017. The backbones use external pretraining.

## Performance on COCO val2017

Best recorded checkpoints on the 5,000-image validation split at 640 × 640. AP is in points. Each row reports all metrics from the epoch selected by bbox AP50:95.

| Model | Full params | GFLOPs/image | Best epoch | AP50:95 | AP50 | AP-small |
|---|---:|---:|---:|---:|---:|---:|
| [Bear v2 L](docs/models/BEAR_V2_L.md) | 397.79M | [1,894.22](validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json) | 44 | **63.33** | 80.75 | 47.23 |
| [S · ConvNeXt-Small + ViT-S+/16](validation/training/legacy-s-spatial-20261125/README.md) | 45.27M | [298.73](validation/training/legacy-s-spatial-20261125/deploy-profile.json) | 71 | **57.93** | 75.71 | 40.33 |

GFLOPs count one deployed forward pass per 640 × 640 image, with two FLOPs per multiply–accumulate.

[L model and epoch-44 checkpoint](docs/models/BEAR_V2_L.md) · [All 87 S epochs](validation/training/legacy-s-spatial-20261125/epochs.csv)

## Industrial defect fine-tuning

Validation / held-out test bbox AP50:95 at 640. The comparison uses the benchmark’s selected fine-tuned checkpoint for each model and dataset.

| Dataset | Bear v2 S | Bear v2 L | YOLO26s | YOLO26m | YOLO26l | YOLO26x |
|---|---:|---:|---:|---:|---:|---:|
| CR7-DET | 59.40 / 57.33 | 59.35 / 57.90 | 55.89 / 53.48 | 55.27 / 54.16 | 55.29 / 53.76 | 53.99 / 51.80 |
| GC10-DET | 36.52 / 36.43 | 37.91 / 39.60 | 32.48 / 36.20 | 31.97 / 34.52 | 27.92 / 32.27 | 29.21 / 31.14 |
| NEU-DET | 50.06 / 47.45 | 51.33 / 46.79 | 44.55 / 42.16 | 45.93 / 44.65 | 47.21 / 43.90 | 47.33 / 45.91 |
| KSDD2 | 46.57 / 47.73 | 49.24 / 51.84 | 33.02 / 22.24 | 28.17 / 18.29 | 29.12 / 17.34 | 27.21 / 11.07 |

| Dataset | RT-DETRv4-S | RT-DETRv4-M | RT-DETRv4-L | RT-DETRv4-X |
|---|---:|---:|---:|---:|
| CR7-DET | 59.27 / 57.57 | 59.36 / 57.11 | 60.11 / 57.79 | 59.32 / 57.98 |
| GC10-DET | 36.27 / 37.61 | 36.45 / 41.13 | 36.72 / 41.64 | 36.09 / 37.21 |
| NEU-DET | 50.16 / 44.87 | 49.92 / 47.46 | 51.45 / 47.71 | 51.06 / 46.90 |
| KSDD2 | 42.07 / 43.22 | 45.23 / 38.26 | 44.83 / 47.17 | 39.78 / 42.43 |

[Protocol, split sizes and all six models](validation/benchmarks/spatial-industrial-20261125/README.md) · [AP, latency and throughput for all 24 runs](validation/benchmarks/spatial-industrial-20261125/comparison.csv) · [RT-DETRv4 S, M, L and X fine-tuning results](validation/benchmarks/rtdetrv4-industrial/README.md)

## Models and checkpoints

| Model family | Architecture and records |
|---|---|
| Bear v2 L | ConvNeXt-L and ViT-L/16 exchange features at four depths. [Epoch-44 configuration and checkpoint checksum](docs/models/BEAR_V2_L.md) |
| Spatial S | A 96-channel exchange connects ConvNeXt-Small and ViT-S+/16. The 192-channel decoder uses 600 queries. [Architecture, checkpoints and compute](validation/training/legacy-s-spatial-20261125/README.md) |

## Get started

[Source installation](docs/getting-started/INSTALL.md) · [L model configuration](validation/training/legacy-l-mix-20261125/epoch44.yml) · [Documentation and experiment archive](docs/README.md)

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
