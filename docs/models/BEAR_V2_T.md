# BEAR v2 T

[Configuration](../../configs/V2-T-ViT.yml) · [Backbone and neck](../../tiny_backbone.py) · [132 validation epochs](../../validation/training/bear-v2-t/epochs.csv) · [Training, tracking and export](../guides/BEAR.md)

## COCO val2017 results at 640 × 640

| Evaluation | Box AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Selected EMA, epoch 131 | 53.3644 | 70.57 | 57.96 | 34.75 | 57.58 | 71.40 |
| Final validation, epoch 132 | 53.3630 | 70.56 | 57.87 | 34.82 | 57.62 | 71.25 |
| Archived FP32 EMA | 53.36855 | 70.58 | 57.97 | 34.75 | 57.59 | 71.40 |
| FP16 release | 53.36594 | 70.58 | 57.96 | 34.86 | 57.59 | 71.40 |

The release row uses the downloaded FP16 weights with default inference arithmetic, 5,000 images, 300 detections per image, batch 16 and pycocotools. Scores use a 0–100 scale.

## Weights and inference

Use `configs/V2-T-ViT.yml` for these weights. The existing `configs/V2-T.yml` describes the older four-scale ConvNeXt-T model.

Follow the [installation instructions](../../README.md#install), then run these commands from the repository root.

[Download bear2t.pt](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) · [Checksums and licenses](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.1.0)

```bash
bear download model=bear2t.pt
bear predict model=bear2t.pt source=assets/bear-input.jpg
python tools/eval_v2_coco.py --model bear2t.pt --coco /data/coco --device cuda
```

The [weight branch](https://github.com/xjn0412/bear-detector-v2/tree/weights/bear2t-fp16/checkpoint) stores 12 ordered parts. The downloader checks SHA-256 and refuses to overwrite different weights. Set `BEAR_REMOTE` to select a different Git remote. The package holds all 763 EMA model tensors in `model`, the one-based epoch and box AP. It can initialize inference or a fresh fine-tune. Resuming the optimizer requires the original training checkpoint.

| File | SHA-256 |
|---|---|
| FP16 `bear2t.pt`, 37,417,035 bytes | `ad854dce042d5f9145bf783534b517d1d3ab7f770375e1e78d89aafdc87915ce` |
| Archived FP32 EMA, 74,608,459 bytes | `aa8fbd3fa9fb5767069c6881c531b65b8441ef88cb4dc077aefd33b10e4d5be5` |
| Original `best_stg2.pth` | `2726a628915c6a10bd895df54d1329cba59a94c13686d5fd44b228c5f07714bf` |
| Initial distilled ViT-T+ | `bfec9e76752d8a6e6e1efce5f86ab0fe77886bf9239d307963cc2f662287b946` |

The training log identifies epoch 131 by its zero-based index 130. Stage-two EMA refreshes reload the first-stage epoch counter, so the original checkpoint metadata carries a stale counter. The exported epoch follows the evaluation log.

## Architecture and training

BEAR v2 T is the local name for our non-PBM TinyFormer-M run with a ViT-B-distilled ViT-T+ student. It has 18,533,910 parameters. The independent detector integration reuses the repository ViT and DEIM decoder. The adapter and pyramid fusion follow [TinyFormer](https://github.com/mmpmmpmmpjosh/TinyFormer).

| Stage | Operation |
|---|---|
| Visual transformer | 16-pixel patches, width 256, 12 blocks, 4 heads. Blocks 4, 8 and 12 supply 40 × 40 grids. |
| Local branch | Three 3 × 3 stride-2 convolutions with SyncBN and GELU, widths 16, 16, 32. |
| Pyramid inputs | Concatenate local and upsampled early tokens at stride 8. Project middle tokens at stride 16 and downsample late tokens to stride 32. All outputs have 256 channels. |
| Neck | Attention at stride 32, then top-down and bottom-up sum fusion. Each fusion block concatenates two chained CSP outputs and the bypass in that order. Each CSP layer has three bottlenecks. |
| Decoder | Four layers, 256 channels, 512-wide FFN, 300 queries and [3, 6, 3] sampling points. |

The detection run used COCO train2017, 8 RTX 4090 GPUs, batch 16 per GPU, AdamW, 500 warmup steps, peak rates 5e-5 for the ViT and 1e-3 elsewhere, and a flat phase through epoch 64 followed by cosine decay to half the peak. Strong augmentation stopped after epoch 120. The initial EMA decay was 0.9996. The supplied detector config builds the model without external initialization files. Training from random initialization will not reproduce the distilled initialization.

See [third-party notices](../../THIRD_PARTY.md) for upstream terms.
