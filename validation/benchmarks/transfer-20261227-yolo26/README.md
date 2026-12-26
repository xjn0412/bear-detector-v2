# YOLO26 COCO stage-2 transfer benchmark

The 27 December 2026 benchmark covers 56 fresh runs across YOLO26 S, M, L and X and the existing 14 datasets. [scores.csv](scores.csv) records the per-dataset held-out results and [summary.csv](summary.csv) ranks the 15 detectors by mean AP over the 14 datasets, weighting datasets equally. The ranking retains the [42 BEAR seed-46 results](../transfer-20261226-sqrt/scores.csv) and the historical H2-DETR and RT-DETRv4 rows. The [historical seed-42 scores](../transfer-20261219/scores.csv) also contain the previous YOLO26 runs.

## Training and evaluation

- Ultralytics 8.4.245 ran offline on eight RTX 4090 GPUs. S/M/L/X started from the corresponding official COCO pretrained checkpoints and used their size-specific COCO stage-2 learning-rate schedule, loss and augmentation settings adapted to transfer. All runs used MuSGD, base LR 0.00038, seed 46, 640-pixel training, a 200-epoch cap and 100 epochs of patience.
- Physical batches were 32, 16, 8 and 4 for S, M, L and X. Gradient accumulation gave a nominal batch of 128 after warmup. NEU-DET and GC10-DET started first, with X first for each dataset. The other datasets started as GPUs became free.
- Split manifests match the existing train, validation and held-out partitions. Each checkpoint was selected at the first epoch attaining the highest native validation AP. Inference used FP32, square 640 × 640 letterboxing, confidence 0.001, IoU 0.7, maximum 300 predictions and no test-time augmentation. Scores are percentages from pycocotools box AP, AP50 and AP75 with maxDets 100. All 56 results were reproduced from saved predictions.
- During the YOLO26 X Pills evaluation, seven native boxes clipped to zero height also had negative widths. They were encoded with zero width for COCO scoring. The raw output was preserved, and detection scores, order and counts were retained. The same selected checkpoint and inference settings were used.
- The new runs use one training seed and reuse the existing splits. Differences from the historical seed-42 YOLO26 runs reflect the benchmark configurations together, so they cannot isolate the effect of the recipe.

Regenerate the tables from the repository root.

```bash
python3 validation/benchmarks/transfer-20261226-sqrt/tables.py --yolo validation/benchmarks/transfer-20261227-yolo26/scores.csv
```
