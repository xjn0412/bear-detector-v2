# Industrial defect fine-tuning · Bear v2 S and L

Four datasets, six models and separate validation and test scores. Each cell gives validation / test bbox AP50:95 in points. YOLO26x was evaluated from the archived fine-tuned checkpoint for each dataset.

| Dataset | Bear v2 S | Bear v2 L | YOLO26s | YOLO26m | YOLO26l | YOLO26x |
|---|---:|---:|---:|---:|---:|---:|
| CR7-DET | 59.40 / 57.33 | 59.35 / 57.90 | 55.89 / 53.48 | 55.27 / 54.16 | 55.29 / 53.76 | 53.99 / 51.80 |
| GC10-DET | 36.52 / 36.43 | 37.91 / 39.60 | 32.48 / 36.20 | 31.97 / 34.52 | 27.92 / 32.27 | 29.21 / 31.14 |
| NEU-DET | 50.06 / 47.45 | 51.33 / 46.79 | 44.55 / 42.16 | 45.93 / 44.65 | 47.21 / 43.90 | 47.33 / 45.91 |
| KSDD2 | 46.57 / 47.73 | 49.24 / 51.84 | 33.02 / 22.24 | 28.17 / 18.29 | 29.12 / 17.34 | 27.21 / 11.07 |

| Dataset | Validation images | Test images |
|---|---:|---:|
| CR7-DET | 410 | 410 |
| GC10-DET | 230 | 230 |
| NEU-DET | 181 | 181 |
| KSDD2 | 233 | 1,004 |

The benchmark assembly checks each split's annotation hash and image count, and checks the selected checkpoint hash against both evaluation reports. Both splits use the benchmark evaluator at 640. The latency columns measure FP32 inference on an RTX 5090, from a decoded RGB array through CPU detections, excluding file I/O and image decoding. Median and p95 refer to batch 1.

[All 24 rows with AP50, AP75, latency and throughput](comparison.csv)
