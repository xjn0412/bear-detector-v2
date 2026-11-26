# Bear v2 spatial S

The historical S pairs DINOv3 ConvNeXt-Small spatial features with a 12-block ViT-S+/16. Its 96-channel exchange connects the two backbones. The four-scale pyramid and six-layer decoder use 192 channels, with 600 detection queries and six sampling points per scale.

## COCO val2017 at 640

The run used COCO train2017 detection supervision and calibrated EMA validation. AP is reported in points on the 0–100 scale. The best checkpoint is selected by bbox AP50:95.

| Checkpoint | Epoch | AP50:95 | AP50 | AP75 | AP-small |
|---|---:|---:|---:|---:|---:|
| Best | 71 | 57.9300 | 75.7101 | 63.4308 | 40.3259 |
| Last recorded | 87 | 57.8942 | 75.6726 | 63.4453 | 39.8678 |

[All 87 epochs](epochs.csv) include the effective global batch. The training architecture has 45,271,224 parameters. The deployed forward has 44,470,435 parameters and uses 298.7332 GFLOPs per 640 × 640 image, counting two FLOPs per MAC. [Architecture record](architecture.json) · [Deployment profile](deploy-profile.json)

The training run stores its best EMA in `best.pt` and its resumable state in `last.pth`. This directory contains the metrics and profiles.
