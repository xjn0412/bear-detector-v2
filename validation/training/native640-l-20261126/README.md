# Bear L at native 640 · November 26, 2026

Both the ConvNeXt-Tiny and ViT-S/16 branches receive 640 × 640 input. The ViT grid is 40 × 40, with 10 × 10 windows and global attention at blocks 3, 6, 9 and 12. The four-scale decoder uses width 192 and 300 queries. The deployed model has 38,946,019 parameters and uses 164.7674 GFLOPs per image. The initialization record identifies the parent checkpoint and tensor transfer. [Deployment profile](deploy-profile.json)

## COCO validation snapshot

Each row covers one training trajectory on eight RTX 5090 GPUs. The two histories have independent epoch numbers. The AP50, AP75 and AP-small columns come from the epoch with the highest AP50:95 in that history.

| Peak LR | Last epoch included | Last AP50:95 | Best epoch | Best AP50:95 | AP50 | AP75 | AP-small |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | 46 | 52.7338 | 43 | 52.9420 | 70.5304 | 57.4659 | 34.5870 |
| 2e-4 | 42 | 53.9836 | 42 | 53.9836 | 71.7692 | 58.7052 | 35.9884 |

[Epochs at peak LR 1e-4](lr-1e-4-epochs.csv) · [Epochs at peak LR 2e-4](lr-2e-4-epochs.csv). Each CSV includes the effective global batch for that epoch. These are interim results on COCO val2017.
