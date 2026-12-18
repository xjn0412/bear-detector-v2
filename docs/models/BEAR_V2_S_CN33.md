# BEAR v2 S · ConvNeXt-S + ViT-S+

[Configuration](../../configs/V2-S-CN33.yml) · [Backbone](../../small_backbone.py) · [100 validation epochs](../../validation/training/bear-v2-s-cn33/epochs.csv) · [Usage](../guides/BEAR.md)

## COCO val2017 at 640 × 640

| Evaluation | Box AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Best training validation, EMA epoch 90 | 58.59429 | 76.11856 | 63.87992 | 40.15985 | 63.26992 | 75.82182 |
| Independent evaluation of the packaged EMA | 58.53909 | 76.05962 | 63.82590 | 40.12639 | 63.18808 | 75.82125 |

The headline AP comes from the epoch log. The separate FP32 run evaluated the reconstructed checkpoint on all 5,000 images with batch 16, 300 predictions per image and pycocotools. It scored 0.055 AP points lower. Both rows use the 0–100 scale.

## Checkpoint

The release combines the eight EMA shards from epoch 90. It contains the full detector state without optimizer state. Use `bear2s.pt` to select the corresponding configuration automatically.

```bash
bear download model=bear2s.pt
bear predict model=bear2s.pt source=assets/bear-input.jpg
python tools/eval_v2_coco.py --model bear2s.pt --coco /data/coco --device cuda
```

[Weight manifest](https://github.com/xjn0412/bear-detector-v2/blob/weights/s-cn33-20261218/checkpoint/manifest.json) · 66 ordered parts · 206,215,908 bytes

SHA-256 for `bear2s.pt` is `3b703c60d97ec0c9b9edb9ba27edcdd21547b416d2963d309cd96112c2c31fc3`.

## Architecture

The full detector has 51,370,488 parameters. ConvNeXt-S supplies local features through C3. The ViT-S+/16 branch supplies three 40 × 40 grids after blocks 6, 9 and 12.

| Level | Construction | Output at 640 |
|---|---|---|
| P3 | Upsample block 6, concatenate with C3, project 576 channels to 256 | 80 × 80 × 256 |
| P4 | Project block 9 from 384 channels | 40 × 40 × 256 |
| P5 | Downsample block 12 and project from 384 channels | 20 × 20 × 256 |

The neck applies attention at P5 and fuses the three scales in both directions. The six-layer DEIM decoder uses 300 queries and 3, 6 and 3 sampling points at P3, P4 and P5 respectively.
