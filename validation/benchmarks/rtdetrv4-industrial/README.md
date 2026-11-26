# RT-DETRv4 industrial defect benchmark

Sixteen fine-tuning runs compare S, M, L and X on the same industrial splits used for Bear v2 and YOLO26. Training is in progress. The first eight runs have completed at least one validation epoch. Held-out test scores become available after checkpoint selection.

[Recorded validation epochs](epochs.csv) · [Bear v2 and YOLO26 results](../spatial-industrial-20261125/README.md)

| Dataset | Classes | Training images | Validation images | Held-out test images |
|---|---:|---:|---:|---:|
| CR7-DET | 7 | 3,261 | 410 | 410 |
| GC10-DET | 10 | 1,833 | 230 | 230 |
| NEU-DET | 6 | 1,437 | 181 | 181 |
| KSDD2 | 1 | 2,098 | 233 | 1,004 |

## Protocol

- Initialize from each size's released COCO EMA checkpoint. Reinitialize the dataset-specific class heads and denoising class embeddings. Fine-tune using the industrial training labels, with the external teacher disabled.
- Use 640 × 640 RGB inputs, native RT-DETRv4 input scaling, random horizontal flips, batch 8, seed 42, AdamW and FP16 mixed-precision training. The peak fine-tuning learning rate is 0.0001 with a three-epoch warmup and cosine decay. Each run has a 100-epoch limit and stops after 20 consecutive epochs without a validation AP improvement.
- Evaluate the EMA detector on every validation image after each epoch. Choose the highest validation bbox AP50:95, reload those weights and repeat validation before evaluating the held-out test split. The same selected checkpoint supplies AP50:95, AP50 and AP75. Evaluation uses FP32, COCO bbox metrics, up to 100 detections per image, and AP in percentage points.
- Verify all three split annotation hashes against the established benchmark. Positive annotation IDs preserve every image and defect annotation. The per-epoch file records validation only. Its `seconds` column includes training and validation.

The implementation uses upstream revision `55fefaaed7efe2a5f72d0a18fd4e05965e35c292`. All four downloaded checkpoints match the upstream-checkpoint SHA-256 records. [Model source](https://github.com/AIMIA-PKU/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292) · [Checkpoint hashes](https://github.com/yyq19990828/DETR-series/blob/main/configs/checkpoints/rtdetrv4_coco.yml)
