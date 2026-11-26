# 🐻 Bear Detector v2

[English](README.md) · [简体中文](README.zh-CN.md) · [Documentation](docs/README.md) · [Validation records](validation/README.md) · [Stable v1](https://github.com/xjn0412/bear-detector)

Bear Detector v2 is a private object detection project. Its spatial models combine ConvNeXt detail features with DINOv3 ViT patch tokens and feed a four-scale P2–P5 query decoder. Detection training uses COCO train2017. The backbones use external pretraining.

## Performance on COCO val2017

Best recorded checkpoints on the 5,000-image validation split at 640 × 640. AP is in points. Each row reports all metrics from the epoch selected by bbox AP50:95.

| Historical spatial model | Full params | Best epoch | AP50:95 | AP50 | AP-small |
|---|---:|---:|---:|---:|---:|
| [L · 768-channel head](validation/training/legacy-l-mix-20261125/README.md) | 397.79M | 44 | **63.33** | 80.75 | 47.23 |
| [L · P2–P5 mixed head](validation/training/legacy-l-mix-20261125/mix-epochs.csv) | 408.04M | 49 | 63.26 | 80.65 | 47.02 |
| [S · ConvNeXt-Small + ViT-S+/16](validation/training/legacy-s-spatial-20261125/README.md) | 45.27M | 71 | **57.93** | 75.71 | 40.33 |

The two L rows belong to the same training lineage. The mixed-head branch reached epoch 58. The S history extends through epoch 87 and includes a deployment profile of **44.47M parameters and 298.73 GFLOPs**. [L checkpoint lineage](validation/training/legacy-l-mix-20261125/README.md) · [S epoch history](validation/training/legacy-s-spatial-20261125/epochs.csv)

### Native-640 L experiment

This smaller L pairs ConvNeXt-Tiny with ViT-S/16. Both branches use 640 × 640 input. It has **38.95M deployed parameters and 164.77 GFLOPs**. The November 26 snapshot covers 42 epochs at peak LR 2e-4 (best **53.98 AP** at epoch 42) and 46 epochs at 1e-4 (best **52.94 AP** at epoch 43). [Both training histories and compute profile](validation/training/native640-l-20261126/README.md)

## Industrial defect fine-tuning

Validation / held-out test bbox AP50:95 at 640. The comparison uses the benchmark’s selected fine-tuned checkpoint for each model and dataset.

| Dataset | Bear v2 S | Bear v2 L | YOLO26x |
|---|---:|---:|---:|
| CR7-DET | 59.40 / 57.33 | 59.35 / 57.90 | 53.99 / 51.80 |
| GC10-DET | 36.52 / 36.43 | 37.91 / 39.60 | 29.21 / 31.14 |
| NEU-DET | 50.06 / 47.45 | 51.33 / 46.79 | 47.33 / 45.91 |
| KSDD2 | 46.57 / 47.73 | 49.24 / 51.84 | 27.21 / 11.07 |

[Protocol, split sizes and all six models](validation/benchmarks/spatial-industrial-20261125/README.md) · [AP, latency and throughput for all 24 runs](validation/benchmarks/spatial-industrial-20261125/comparison.csv)

## Models and checkpoints

| Model family | Architecture and records |
|---|---|
| Spatial L | ConvNeXt-L detail stages and ViT-L/16 exchange features at four depths. [Backbone, mixed-head config and checkpoint SHA-256 hashes](validation/training/legacy-l-mix-20261125/README.md) |
| Spatial S | A 96-channel exchange connects ConvNeXt-Small and ViT-S+/16. The 192-channel decoder uses 600 queries. [Architecture, checkpoints and compute](validation/training/legacy-s-spatial-20261125/README.md) |
| Native-640 L | A 192-channel decoder with 300 queries follows the Tiny + ViT-S backbone. [Experiment record](validation/training/native640-l-20261126/README.md) |
| Earlier pooled-context T/S/B/L | ConvNeXt features feed pooled attention and a full P2–P5 neck. L has 224.53M full parameters and 783.99 GFLOPs. [Architecture and configs](docs/models/ARCHITECTURE_V2.md) · [First three L epochs](validation/training/v2-private-migration-20261117/L-epochs.csv) |

Spatial checkpoints are held privately. The L manifest identifies the archived files by hash. Public detector downloads belong to [Bear v1](https://github.com/xjn0412/bear-detector/releases).

## Get started

For the pooled-context implementation, follow the [source installation guide](docs/getting-started/INSTALL.md), set the COCO paths in the [L configuration](configs/V2-L.yml), and use DINOv3 backbone weights. The commands below start from a fresh private checkout.

```bash
git clone https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python tools/initialize.py --config configs/V2-L.yml --pretrained --output weights/v2-l-initial.pt
torchrun --standalone --nproc_per_node=8 tools/train_v2.py --config configs/V2-L.yml --checkpoint weights/v2-l-initial.pt --amp auto
```

[Precision policy and training options](docs/models/ARCHITECTURE_V2.md) · [Batch capacity](docs/benchmarks/V2_BATCH_CAPACITY.md) · [Implementation verification](validation/v2/README.md)

## A personal note

Bear Detector takes its name from the author's love of bears. It marks seven years of work in computer vision and the hope of finding a goal in life.

## License and acknowledgments

The project builds on DEIMv2, DEIM, D-FINE, RT-DETR and DINOv3. Upstream non-commercial and weight-specific terms apply. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY.md)
