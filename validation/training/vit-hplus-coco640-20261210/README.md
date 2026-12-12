# BEAR ViT-H+ · COCO 640

The best EMA validation scored **63.06 box AP at epoch 43**. Training stopped during epoch 50 of 58. Epoch 49 was the last completed validation. The last recorded optimizer update was 45,951 (epoch 50, step 675 of 924).

| Validation | Epoch | AP50:95 | AP50 | AP75 | AP-small | AP-medium | AP-large |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best | 43 | 63.06 | 81.08 | 68.61 | 48.45 | 68.06 | 79.01 |
| Last completed | 49 | 62.92 | 80.99 | 68.48 | 48.54 | 67.84 | 78.26 |

## Model and training

- COCO train2017 training and val2017 box evaluation at 640 × 640. Metrics above use the 0–100 scale.
- DINOv3 ViT-H+/16 initialized from LVD-1689M pretraining, width 1,280. ViT blocks 16, 24 and 32 supply the three scales. A parallel CNN supplies stride-8 detail through gated fusion. The neck applies attention at strides 16 and 32. The six-layer DEIM decoder uses 300 queries.
- Eight RTX 5090 GPUs, eight images per GPU, two-step gradient accumulation, effective batch size 128. AdamW, BF16 autocast, FSDP, EMA validation, base learning rates 0.00001 for ViT and 0.0005 for new parameters.

[All 49 completed epochs (CSV)](epochs.csv) · [Original training and validation events (compressed JSONL)](progress.jsonl.gz)
