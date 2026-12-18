# BEAR v2 T

[Configuration](../../configs/V2-T-ViT.yml) · [Backbone and neck](../../tiny_backbone.py) · [132 validation epochs](../../validation/training/bear-v2-t/epochs.csv) · [Instance masks and video tracking](../guides/INSTANCES.md)

## COCO val2017 results at 640 × 640

| Evaluation | Box AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Selected EMA, epoch 131 | 53.3644 | 70.57 | 57.96 | 34.75 | 57.58 | 71.40 |
| Final validation, epoch 132 | 53.3630 | 70.56 | 57.87 | 34.82 | 57.62 | 71.25 |
| Independent PyTorch FP32 evaluation of the exported EMA | 53.36855 | 70.58 | 57.97 | 34.75 | 57.59 | 71.40 |

The model table uses the original training log. The separate evaluation used the integrated model, 5,000 images, 300 detections per image, batch 16 and pycocotools. The two evaluations differ by 0.0041 AP. Scores use a 0–100 scale.

## Weights and inference

Use `configs/V2-T-ViT.yml` for these weights. The existing `configs/V2-T.yml` describes the older four-scale ConvNeXt-T model.

In a clone with read access to this private repository, install the [base dependencies](../../requirements.txt) and matching PyTorch and torchvision. Run from the repository root.

```bash
python tools/fetch_t_weights.py
python tools/predict.py --config configs/V2-T-ViT.yml \
  --checkpoint weights/bear-v2-t.pt --classes configs/coco-classes.json \
  --image assets/bear-input.jpg --device cpu --output results/bear-v2-t.json

# The COCO root must contain val2017/ and annotations/instances_val2017.json.
python tools/eval_t_coco.py --coco /data/coco --device cuda
```

The [weight branch](https://github.com/xjn0412/bear-detector-v2/tree/weights/t-coco-20261218/checkpoint) stores 24 ordered parts. The downloader checks SHA-256 and refuses to overwrite different weights. It accepts `--remote` for a remote other than origin. The package holds all 763 EMA model tensors in `model`, the one-based epoch and box AP. It can initialize inference or a fresh fine-tune. Resuming the optimizer requires the original training checkpoint.

| File | SHA-256 |
|---|---|
| Exported `bear-v2-t.pt`, 74,608,459 bytes | `aa8fbd3fa9fb5767069c6881c531b65b8441ef88cb4dc077aefd33b10e4d5be5` |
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
