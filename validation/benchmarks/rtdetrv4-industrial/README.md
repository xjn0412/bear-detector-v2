# RT-DETRv4 industrial defect benchmark

Sixteen fine-tuning runs compare S, M, L and X on the same industrial splits used for Bear v2 and YOLO26. All 16 runs completed held-out testing. The archive contains 579 validation epochs.

[Recorded validation epochs](epochs.csv) · [Bear v2 and YOLO26 results](../spatial-industrial-20261125/README.md)

| Dataset | Classes | Training images | Validation images | Held-out test images |
|---|---:|---:|---:|---:|
| CR7-DET | 7 | 3,261 | 410 | 410 |
| GC10-DET | 10 | 1,833 | 230 | 230 |
| NEU-DET | 6 | 1,437 | 181 | 181 |
| KSDD2 | 1 | 2,098 | 233 | 1,004 |

## Completed results

| Dataset | Size | Selected epoch | Validation AP | Test AP |
|---|---|---:|---:|---:|
| CR7-DET | S | [8](runs/cr7/S/epochs.json) | 59.27 | 57.57 |
| CR7-DET | M | [10](runs/cr7/M/epochs.json) | 59.36 | 57.11 |
| CR7-DET | L | [7](runs/cr7/L/epochs.json) | 60.11 | 57.79 |
| CR7-DET | X | [9](runs/cr7/X/epochs.json) | 59.32 | 57.98 |
| GC10-DET | S | [27](runs/gc10/S/epochs.json) | 36.27 | 37.61 |
| GC10-DET | M | [18](runs/gc10/M/epochs.json) | 36.45 | 41.13 |
| GC10-DET | L | [11](runs/gc10/L/epochs.json) | 36.72 | 41.64 |
| GC10-DET | X | [14](runs/gc10/X/epochs.json) | 36.09 | 37.21 |
| NEU-DET | S | [31](runs/neu-det/S/epochs.json) | 50.16 | 44.87 |
| NEU-DET | M | [12](runs/neu-det/M/epochs.json) | 49.92 | 47.46 |
| NEU-DET | L | [28](runs/neu-det/L/epochs.json) | 51.45 | 47.71 |
| NEU-DET | X | [13](runs/neu-det/X/epochs.json) | 51.06 | 46.90 |
| KSDD2 | S | [14](runs/ksdd2/S/epochs.json) | 42.07 | 43.22 |
| KSDD2 | M | [7](runs/ksdd2/M/epochs.json) | 45.23 | 38.26 |
| KSDD2 | L | [24](runs/ksdd2/L/epochs.json) | 44.83 | 47.17 |
| KSDD2 | X | [26](runs/ksdd2/X/epochs.json) | 39.78 | 42.43 |

[Validation and test AP50:95, AP50 and AP75](comparison.csv) · [Selected checkpoint and split hashes](provenance.json)

## Protocol

- Initialize from each size's released COCO EMA checkpoint. Reinitialize the dataset-specific class heads and denoising class embeddings. Fine-tune using the industrial training labels, with the external teacher disabled.
- Use 640 × 640 RGB inputs, native RT-DETRv4 input scaling, random horizontal flips, batch 8, seed 42, AdamW and FP16 mixed-precision training. The peak fine-tuning learning rate is 0.0001 with a three-epoch warmup and cosine decay. Each run has a 100-epoch limit and stops after 20 consecutive epochs without a validation AP improvement.
- Evaluate the EMA detector on every validation image after each epoch. Choose the highest validation bbox AP50:95, reload those weights and repeat validation before evaluating the held-out test split. The same selected checkpoint supplies AP50:95, AP50 and AP75. Evaluation uses FP32, COCO bbox metrics, up to 100 detections per image, and AP in percentage points.
- Verify all three split annotation hashes against the established benchmark. Positive annotation IDs preserve every image and defect annotation. The per-epoch file records validation only. Its `seconds` column includes training and validation.

The implementation uses upstream revision `55fefaaed7efe2a5f72d0a18fd4e05965e35c292`. All four downloaded checkpoints match the upstream-checkpoint SHA-256 records. [Model source](https://github.com/AIMIA-PKU/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292) · [Checkpoint hashes](https://github.com/yyq19990828/DETR-series/blob/main/configs/checkpoints/rtdetrv4_coco.yml)
