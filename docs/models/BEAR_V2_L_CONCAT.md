# BEAR v2 L · ViT-L/16 with a ConvNeXt local branch

[Configuration](../../configs/V2-L-Concat.yml) · [Backbone and pyramid](../../large_backbone.py) · [COCO training records](../../validation/training/bear-v2-l-concat/epochs.csv) · [CLI and Python](../guides/BEAR.md)

## Weights

[Download bear2l.pt](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) · [Checksums and licenses](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.2.0)

```bash
bear download model=bear2l.pt
bear predict model=bear2l.pt source=assets/bear-input.jpg
python tools/eval_v2_coco.py --model bear2l.pt --coco /data/coco --device cuda
```

The 687,841,565-byte FP16 checkpoint includes all 342,957,608 parameters and the detector buffers. Its SHA-256 is `de3a85ae52685da50e0f9795ecf5deede82f760bda04e636918e6e91a6793f4e`. It initializes inference or a new fine-tune. Continuing the original optimizer schedule requires the training shards.

## COCO val2017 at 640 × 640

| Evaluation | Box AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Training validation, EMA 0.9996 at epoch 51 | 62.35653 | 80.06591 | 68.29422 | 45.44264 | 67.62054 | 79.11468 |
| FP16 weights, FP32 inference | 62.36715 | 80.07678 | 68.28674 | 45.45209 | 67.61542 | 79.10069 |
| FP16 weights, mixed inference | 62.35904 | 80.06763 | 68.28872 | 45.45147 | 67.60709 | 79.09226 |

Both release evaluations used all 5,000 validation images, batch 16 and pycocotools. The mixed run used CUDA autocast for the feature extractor and FP32 for the decoder with zero fallbacks. The separate speed benchmark times full-model autocast.

The full COCO training run lasted 58 epochs. Epoch 51 had the highest recorded box AP. The training validator used BF16 autocast. The linked CSV gives scores on a 0–1 scale and lists each evaluated weight source separately. The slow EMA and raw parameters were evaluated less often than the fast EMA.

The release combines eight FSDP shards in rank order, restores the convolution memory layout and keeps the running statistics of the selected EMA. The original detector and release implementation produced identical query logits and boxes on a fixed random input with the same converted weights.

## Architecture

The DINOv3 ViT-L backbone supplies normalized features after blocks 12, 18 and 24. Each 40 × 40 grid has 1,024 channels. A ConvNeXt stem and two stages with three blocks each supply an 80 × 80 local feature map. P3 concatenates the local features with the upsampled first ViT projection, then uses a 1 × 1 projection and normalization. The middle tap feeds P4. The final tap is average pooled to form P5.

The 384-channel pyramid applies self-attention at P4 and P5. Four CSP fusion stages each use four residual bottlenecks. The six-layer decoder has 300 queries, six attention heads and a 1,536-wide feed-forward layer. The large backbone recomputes ViT activations during training to fit the transfer benchmark on a 24 GB GPU.

The configuration provides the model definition and fine-tuning defaults. The original COCO run used a separate distributed trainer with an effective batch of 128. Detection annotations came from COCO train2017. The ViT branch uses DINOv3 pretraining from Meta. See [license](../../LICENSE.md) and [third-party notices](../../THIRD_PARTY.md).

## Transfer and throughput

The [12-dataset comparison](../../validation/benchmarks/transfer-20261218/README.md) recorded **64.29 mean AP** and **39.76 industrial AP** for L. Each run started from the COCO release above and stopped after 10 consecutive epochs without a higher validation AP. The table reports held-out box AP from the best validation checkpoint.

| Dataset | Best epoch | Total epochs | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|---:|
| NEU-DET | 10 | 20 | 40.70 | 74.28 | 41.04 |
| PCB | 18 | 28 | 40.77 | 83.62 | 31.45 |
| GC10-DET | 7 | 17 | 37.81 | 73.35 | 30.52 |
| Aquarium | 5 | 15 | 61.82 | 91.02 | 68.41 |
| Wildlife | 2 | 12 | 90.08 | 99.03 | 94.78 |
| BCCD | 4 | 14 | 64.30 | 89.80 | 73.67 |
| Pills | 34 | 44 | 93.91 | 99.97 | 98.97 |
| Penn–Fudan | 9 | 19 | 91.24 | 95.21 | 94.26 |
| Pothole | 12 | 22 | 63.50 | 86.80 | 72.93 |
| Aerial Maritime Drone | 7 | 17 | 46.01 | 70.79 | 48.65 |
| Raccoon | 6 | 16 | 82.24 | 99.46 | 89.09 |
| Wildfire Smoke | 4 | 14 | 59.15 | 96.46 | 63.95 |

The COCO detector took 27.71 ms per image at batch 1 and processed 48.8 images/s at batch 16 on an RTX 4090. These are forward-only PyTorch FP16 autocast measurements at 640 × 640.
