# December 2026 transfer benchmark

At 640 × 640, ten detectors completed held-out evaluation on six common datasets. Bear v2 L (the GitHub epoch-44 COCO checkpoint) leads at **60.28** mean test box AP50:95. The new Bear v2 S (COCO epoch 105) follows at **57.79**. The S checkpoint also completed eight additional datasets, giving 14 S results and **68 distinct model–dataset results** overall.

## Protocol and coverage

Each detector was fine-tuned separately on each dataset at batch 8 with a 100-epoch cap. The December suite used patience 30. The four original industrial S runs adopted patience 30 partway through training, so their actual stopping epochs can exceed the best epoch by more than 30. The validation run selected the checkpoint and held-out tests used that checkpoint. S validation values come from the selected epoch's calibrated EMA validation log. Other models' validation values are the recorded evaluations of their selected checkpoints. Scores are on a 0–100 scale. SHA-256 values in the CSV identify the selected downstream weights.

The six-way dataset intersection was verified against all train, validation and test image lists, categories and box annotations (annotation IDs may be renumbered). Each dataset counts once in the ranking. The earlier [eight-dataset ranking](../cross-domain/README.md) uses a different dataset set and stopping protocol.

## Ten-model ranking on the six shared datasets

| Rank | Detector | Validation AP | Test AP | Test AP50 | Test AP75 |
|---|---:|---:|---:|---:|---:|
| 1 | Bear v2 L | 59.24 | 60.28 | 88.35 | 66.59 |
| 2 | Bear v2 S (E105) | 56.69 | 57.79 | 86.05 | 62.99 |
| 3 | YOLO26x | 55.74 | 55.97 | 84.58 | 61.37 |
| 4 | YOLO26l | 55.59 | 55.52 | 84.42 | 61.05 |
| 5 | YOLO26m | 55.07 | 55.28 | 84.68 | 60.51 |
| 6 | RT-DETRv4-X | 55.55 | 54.90 | 83.90 | 60.28 |
| 7 | YOLO26s | 54.97 | 54.90 | 84.79 | 60.56 |
| 8 | RT-DETRv4-L | 55.17 | 54.82 | 83.16 | 60.67 |
| 9 | RT-DETRv4-M | 53.86 | 53.89 | 81.24 | 59.09 |
| 10 | RT-DETRv4-S | 52.62 | 53.10 | 80.99 | 58.19 |

## Held-out test AP by dataset

| Dataset | Bear v2 L | Bear v2 S (E105) | YOLO26x | YOLO26l | YOLO26m | RT-DETRv4-X | YOLO26s | RT-DETRv4-L | RT-DETRv4-M | RT-DETRv4-S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aquarium | 62.65 | 55.43 | 53.65 | 52.33 | 52.33 | 48.91 | 51.29 | 50.04 | 48.29 | 45.26 |
| BCCD | 64.26 | 65.06 | 61.40 | 60.96 | 61.85 | 60.39 | 62.40 | 60.61 | 59.19 | 59.18 |
| LoHi-WELD | 28.72 | 28.18 | 26.07 | 26.16 | 25.61 | 26.92 | 26.17 | 26.98 | 24.86 | 26.07 |
| Medical Pills | 80.68 | 80.92 | 80.48 | 80.68 | 80.33 | 78.34 | 78.14 | 78.95 | 79.88 | 80.21 |
| MinneApple | 46.35 | 42.12 | 42.19 | 41.89 | 41.47 | 39.23 | 41.60 | 39.04 | 37.86 | 35.84 |
| RSOD | 79.04 | 75.00 | 72.03 | 71.07 | 70.07 | 75.61 | 69.79 | 73.28 | 73.27 | 72.07 |

## All 14 Bear v2 S results

| Dataset | Train / val / test images | Trained epochs | Selected epoch | Val AP | Test AP | Test AP50 | Test AP75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aquarium | 448 / 127 / 63 | 37 | 7 | 54.28 | 55.43 | 83.38 | 59.92 |
| BCCD | 205 / 87 / 72 | 41 | 11 | 63.67 | 65.06 | 91.10 | 74.97 |
| Brain Tumor | 848 / 130 / 137 | 40 | 10 | 78.08 | 71.45 | 95.02 | 83.30 |
| CR7-DET | 3261 / 410 / 410 | 57 | 7 | 59.44 | 56.92 | 85.76 | 59.52 |
| GC10-DET | 1833 / 230 / 230 | 99 | 15 | 36.17 | 38.45 | 70.89 | 35.94 |
| KSDD2 | 2098 / 233 / 1004 | 100 | 97 | 47.94 | 50.46 | 81.00 | 55.43 |
| LoHi-WELD | 1467 / 425 / 605 | 38 | 8 | 26.13 | 28.18 | 65.28 | 18.44 |
| Medical Pills | 75 / 16 / 18 | 41 | 11 | 79.08 | 80.92 | 99.94 | 98.86 |
| MinneApple | 548 / 122 / 331 | 38 | 8 | 44.13 | 42.12 | 78.30 | 41.39 |
| NEU-DET | 1437 / 181 / 181 | 100 | 16 | 49.13 | 47.98 | 79.73 | 49.33 |
| Open Images Airplane | 168 / 36 / 36 | 45 | 15 | 88.35 | 83.93 | 91.96 | 87.39 |
| RSOD | 658 / 140 / 138 | 39 | 9 | 72.87 | 75.00 | 98.33 | 84.37 |
| Signature | 116 / 27 / 29 | 34 | 4 | 100.00 | 100.00 | 100.00 | 100.00 |
| Tiger (boxes) | 170 / 42 / 44 | 69 | 39 | 87.13 | 84.77 | 100.00 | 100.00 |

The 14-dataset S-only mean is **62.91 test AP**. Ten-model rankings use the six datasets all ten completed. [Suite means and ranks](../suite-mean-rankings.csv)

## Split notes for the six added datasets

- **BCCD.** Official VOC image splits, exact pixel duplicates removed with priority test then val then train [Source](https://github.com/Shenggan/BCCD_Dataset)
- **Brain Tumor.** Custom grouped filename-prefix split, seed 42, exact RGB duplicates removed. Patient identities unverified. [Source](https://github.com/ultralytics/assets/releases/download/v0.0.0/brain-tumor.zip)
- **Medical Pills.** Custom chronological split of the released Frame sequence, with three unused images at each boundary. One sequence; measures within-sequence transfer. [Source](https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip)
- **Open Images Airplane.** Custom positive-image single-class subset from Open Images V5 validation. SHA256 ordering with bear-airplane-v1 prefix. At most one image per author across all splits; exact RGB duplicates excluded. Nonzero rotation, groups, depictions and inside labels excluded; download cap 850000 bytes per image. [Source](https://storage.googleapis.com/openimages/web/download_v5.html)
- **Signature.** Custom chronological split of the released Frame sequence, with three unused images at each boundary. One sequence; measures within-sequence transfer. [Source](https://github.com/ultralytics/assets/releases/download/v0.0.0/signature.zip)
- **Tiger (boxes).** Custom chronological split of the released Frame sequence, with three unused images at each boundary. Exact pixel duplicates removed before conversion. One sequence; measures within-sequence transfer. [Source](https://github.com/ultralytics/assets/releases/download/v0.0.0/tiger-pose.zip)

[All 68 results, split sizes, epochs and checkpoint hashes](results.csv) · [COCO validation checkpoints](coco-checkpoints.csv)
