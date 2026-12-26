# BEAR v2 transfer benchmark · December 26, 2026

[Per-dataset BEAR scores](scores.csv) · [All model rankings](summary.csv) · [Training guide](../../../docs/getting-started/ADAPTIVE.md) · [Previous BEAR comparison](../transfer-20261219-full/README.md)

| Model | Mean AP50–95 | Mean AP50 | Mean AP75 |
|---|---:|---:|---:|
| BEAR v2 L | 64.56 | 89.15 | 68.12 |
| BEAR v2 S | 64.16 | 89.28 | 67.06 |
| BEAR v2 T | 63.03 | 87.71 | 66.25 |

Each mean gives equal weight to the [14 held-out splits](../transfer-20261219/README.md#dataset-splits). Scores are on a 0–100 scale. The 42 BEAR rows cover the complete model-by-dataset grid. Each row records the split manifest, selected checkpoint and prediction SHA-256 values. The other 168 rows come from the [historical seed-42 runs](../transfer-20261219/scores.csv), including the original YOLO26 trainer settings.

## Training and evaluation

We started from COCO detector weights with initialization seed 42 and training seed 46. We used fixed 640 × 640 inputs, BF16 with an FP32 decoder, AdamW, at most 200 epochs and patience 20. We selected the earliest checkpoint with the highest validation box AP50–95, revalidated the saved checkpoint and measured held-out box AP with pycocotools at maxDets 100 without test-time augmentation. Across the 42 training histories there were 1,992 epochs.

Training splits with fewer than 400 images used effective batch 16. Splits with 400–1,499 images used 32 and larger splits used 64. Head, detector and local CNN peak rates were 0.001, 0.0005 and 0.0004 for T, S and L respectively at batch 64, scaled by √(effective batch / 64). ViT used one twentieth of the peak. The original single-GPU microbatches were 8 for T/S and 4 for L.

The physical batch and accumulation columns describe the initial plan. Two L runs switched to distributed training after their selected checkpoints. CR7 selected epoch 23 and resumed on two GPUs at epoch 37, then four at epoch 40. Aquarium selected epoch 29 and resumed on four GPUs at epoch 36. Effective batches remained 64 and 32 respectively. Distributed execution can affect numerical results.

## Interpretation

We trained 41 new runs. T on NEU reused the matching checkpoint (0.001 anchor and ViT ratio 1/20) from an earlier learning-rate screen and evaluated it on the held-out split. NEU validation informed recipe development. The splits have been used before. These single-seed results are exploratory and do not establish independent generalization or isolate the effect of changing the learning rate. The COCO scores of the released weights are unchanged.

Run `python validation/benchmarks/transfer-20261226-sqrt/tables.py` from the repository root at this revision to validate the saved rows, rebuild the CSV rankings from unrounded scores and regenerate both front-page tables. The script runs without training or inference. It updates the numerical tables only.
