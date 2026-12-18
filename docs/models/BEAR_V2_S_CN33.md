# BEAR v2 S · ConvNeXt-S + ViT-S+

[Configuration](../../configs/V2-S-CN33.yml) · [Backbone](../../small_backbone.py) · [100 validation epochs](../../validation/training/bear-v2-s-cn33/epochs.csv) · [Usage](../guides/BEAR.md)

## COCO val2017 at 640 × 640

| Evaluation | Box AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Best training validation, EMA epoch 90 | 58.59429 | 76.11856 | 63.87992 | 40.15985 | 63.26992 | 75.82182 |
| Archived FP32 EMA | 58.53909 | 76.05962 | 63.82590 | 40.12639 | 63.18808 | 75.82125 |
| FP16 release | 58.53359 | 76.06000 | 63.83276 | 40.13136 | 63.17866 | 75.81252 |

The release row uses downloaded FP16 weights with default inference arithmetic. Both packaged checkpoints were evaluated on all 5,000 images with batch 16, 300 predictions per image and pycocotools. AP uses the 0–100 scale.

## Checkpoint

The release combines the eight EMA shards from epoch 90. It contains the full detector state without optimizer state. Use `bear2s.pt` to select the corresponding configuration automatically.

[Download bear2s.pt](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) · [Checksums and licenses](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.1.0)

```bash
bear download model=bear2s.pt
bear predict model=bear2s.pt source=assets/bear-input.jpg
python tools/eval_v2_coco.py --model bear2s.pt --coco /data/coco --device cuda
```

[Weight manifest](https://github.com/xjn0412/bear-detector-v2/blob/weights/bear2s-fp16/checkpoint/manifest.json) · 33 ordered parts · 103,298,061 bytes

SHA-256 for `bear2s.pt` is `3e20eb2363673052d0630da044125f916d6879d55687088e356fecef4b01ecc5`.

## Architecture

The full detector has 51,370,488 parameters. ConvNeXt-S supplies local features through C3. The ViT-S+/16 branch supplies three 40 × 40 grids after blocks 6, 9 and 12.

| Level | Construction | Output at 640 |
|---|---|---|
| P3 | Upsample block 6, concatenate with C3, project 576 channels to 256 | 80 × 80 × 256 |
| P4 | Project block 9 from 384 channels | 40 × 40 × 256 |
| P5 | Downsample block 12 and project from 384 channels | 20 × 20 × 256 |

The neck applies attention at P5 and fuses the three scales in both directions. The six-layer DEIM decoder uses 300 queries and 3, 6 and 3 sampling points at P3, P4 and P5 respectively.
