# BEAR v2 optimized transfer benchmark · December 19, 2026

[Front page](../../../README.md#benchmarks) · [42 BEAR results](scores.csv) · [Rankings](summary.csv) · [Benchmark history](../../../HISTORY.md)

## How we measured transfer

We fine-tuned BEAR v2 T, S and L separately on each of the [14 dataset splits](../transfer-20261219/README.md#dataset-splits). All 42 runs used the optimized recipe (recorded as `full` in the CSV) with augmentation, adaptive optimization and seed 42. The global batch was 16 for T and S and 8 for L. Training covered 2,234 epochs in total.

We chose the first checkpoint with the highest validation box mAP50–95, stopped after 20 consecutive epochs without improvement and evaluated that checkpoint on the held-out split. Each model has one result for every dataset. We verified the starting weights, split manifests, checkpoint hashes, validation curves and stopping rule. The 16 validation controls, separate Docker checks and learning-rate trials are excluded. The full experiment used a fixed recipe choice. The automatic trainer can select a different recipe.

## Comparison with 12 reference detectors

The three BEAR rows use all 42 new scores. The other 12 models retain their 168 [previously measured scores](../transfer-20261219/scores.csv) on the same splits. Each dataset contributes equally. We rank unrounded means on a 0–100 scale and display two decimal places. Small differences can vary with the random seed.

| Model | Mean mAP50–95 ↑ | AP rank | Mean mAP50 ↑ | AP50 rank |
| --- | ---: | ---: | ---: | ---: |
| BEAR v2 L | **64.06** | 1 | **88.52** | 1 |
| BEAR v2 S | 63.13 | 2 | 88.13 | 3 |
| H2-DETR-X | 63.01 | 3 | 88.10 | 4 |
| H2-DETR-L | 62.95 | 4 | 88.48 | 2 |
| RT-DETRv4-X | 62.47 | 5 | 87.49 | 5 |
| BEAR v2 T | 61.66 | 6 | 86.38 | 10 |
| H2-DETR-M | 61.65 | 7 | 86.98 | 7 |
| RT-DETRv4-L | 61.60 | 8 | 86.83 | 8 |
| H2-DETR-S | 61.30 | 9 | 87.12 | 6 |
| RT-DETRv4-M | 61.22 | 10 | 86.70 | 9 |
| RT-DETRv4-S | 60.77 | 11 | 86.36 | 11 |
| YOLO26l | 54.65 | 12 | 82.50 | 12 |
| YOLO26m | 54.09 | 13 | 80.12 | 15 |
| YOLO26s | 53.74 | 14 | 81.31 | 13 |
| YOLO26x | 53.65 | 15 | 80.81 | 14 |

## Reading the files

- [scores.csv](scores.csv) lists the new held-out `ap` (IoU 0.50–0.95), `ap50` and `ap75`, validation AP, epoch counts, split sizes and training settings. The `source`, `manifest` and `sha256` fields identify the starting weights, split and selected checkpoint.
- [summary.csv](summary.csv) records both rankings and identifies the source of each row. For the original reference trainers and checkpoint choices, see the [earlier protocol](../transfer-20261219/README.md#protocol).
