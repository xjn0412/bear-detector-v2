# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Weights](https://github.com/xjn0412/bear-detector-v2/releases) · [Documentation](docs/README.md) · [Validation records](validation/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 is a private object detection project. Its spatial models combine ConvNeXt detail features with DINOv3 ViT patch tokens and feed a four-scale P2–P5 query decoder. Detection training uses COCO train2017. The backbones use external pretraining.

## Eight-dataset detection benchmark

Each of the ten detectors starts from its own COCO checkpoint and trains for 100 epochs per dataset at 640 × 640 and batch 8. Validation AP50:95 selects the checkpoint for held-out testing. Each dataset has equal weight, and models are sorted by mean test AP50:95.

79 of 80 runs are complete. The table includes the nine models with all eight held-out results. Bear v2 L is awaiting its LoHi-WELD test result.

| Model | Val AP | Test AP | Test AP50 | Test AP75 |
|---|---:|---:|---:|---:|
| Bear v2 S | 48.66 | 48.29 | 79.14 | 48.93 |
| RT-DETRv4-L | 48.29 | 47.62 | 78.31 | 49.39 |
| RT-DETRv4-X | 47.65 | 47.10 | 76.79 | 47.96 |
| RT-DETRv4-M | 47.17 | 45.67 | 76.11 | 46.20 |
| RT-DETRv4-S | 45.68 | 45.29 | 76.22 | 45.55 |
| YOLO26s | 44.47 | 42.81 | 74.76 | 42.35 |
| YOLO26m | 43.90 | 42.64 | 74.19 | 41.55 |
| YOLO26l | 44.37 | 42.38 | 73.45 | 41.52 |
| YOLO26x | 44.45 | 42.31 | 72.43 | 42.02 |

### Datasets

| Dataset | What is detected | Validation / test images |
|---|---|---:|
| CR7-DET | Seven surface defects, including dents and inclusions | 410 / 410 |
| GC10-DET | Ten metal surface defects, including holes and creases | 230 / 230 |
| NEU-DET | Six steel surface defects, including scratches and rolled-in scale | 181 / 181 |
| KSDD2 | One surface-defect class, with defect-free samples | 233 / 1,004 |
| Aquarium | Seven aquarium animal classes | 127 / 63 |
| MinneApple | Individual apples in orchards, including occluded fruit | 122 / 331 |
| RSOD | Aircraft, oil tanks, playgrounds and overpasses in aerial images | 140 / 138 |
| LoHi-WELD | Four robotic weld-bead defects in low- and high-resolution views | 425 / 605 |

[Original four results](validation/benchmarks/cross-domain/fixed100-progress.csv) · [Expansion results](validation/benchmarks/cross-domain/expansion-progress.csv) · [Dataset sources, splits and scoring](validation/benchmarks/cross-domain/README.md)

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

## Models and checkpoints

| Model family | Architecture and records |
|---|---|
| Bear v2 L | ConvNeXt-L and ViT-L/16 exchange features at four depths. [Epoch-44 configuration and checkpoint checksum](docs/models/BEAR_V2_L.md) |
| Spatial S | A 96-channel exchange connects ConvNeXt-Small and ViT-S+/16. The 192-channel decoder uses 600 queries. [Architecture, checkpoints and compute](validation/training/legacy-s-spatial-20261125/README.md) |

## Get started

[Source installation](docs/getting-started/INSTALL.md) · [L model configuration](validation/training/legacy-l-mix-20261125/epoch44.yml) · [Documentation and experiment archive](docs/README.md)

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
