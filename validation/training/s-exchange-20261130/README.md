# Bear v2 S · CNN–ViT exchange on COCO

Enabling four local exchanges raised best COCO val2017 box AP from **58.400 to 58.655**. Both branches peaked at epoch 112. On one RTX 5090, enabling exchange increased mean batch-one inference latency from **18.89 to 21.95 ms** (+16.2%). For a latency-sensitive S deployment, exchange-off is the better trade. The enabled checkpoint gives the highest observed AP and a larger gain at IoU 0.75.

## Experiment

Both branches started from identical detector weights with DINOv3-pretrained ConvNeXt-Small and ViT-S+/16 backbones. Detection training used COCO train2017 at 640 × 640, seed 42, four RTX 5090 GPUs per branch, batch 16 per GPU and gradient accumulation of two (effective batch 128). Calibrated EMA weights were evaluated every epoch on all 5,000 COCO val2017 images at 640 without test-time augmentation.

With exchange enabled, blocks 3, 6, 9 and 12 connect the ViT’s 40×40 grid of 384-channel patch tokens to the stride-4 and stride-8 CNN features through a 96-channel local attention module. In the off branch these modules are frozen and bypassed. Both branches still feed CNN detail and ViT features into the four-scale neck and detector. This comparison measures the additional bidirectional exchange.

## Accuracy

AP values are points on a 0–100 scale. The predefined endpoint was epoch 100. Both runs subsequently continued beyond that endpoint.

| Epoch | Exchange | AP50–95 | AP50 | AP75 | AP-small |
|---:|---|---:|---:|---:|---:|
| 100 | Off | 58.218 | 75.633 | 63.836 | 40.665 |
| 100 | On | 58.488 | 75.937 | 64.159 | 41.345 |
| 112 · best for both | Off | 58.400 | 75.853 | 63.666 | 41.367 |
| 112 · best for both | On | **58.655** | **76.009** | **64.449** | 41.315 |
| 117 · last common epoch | Off | 58.331 | 75.809 | 63.557 | 40.775 |
| 117 · last common epoch | On | 58.548 | 75.903 | 64.296 | 41.247 |

At epoch 100, exchange gained **0.270 AP** and **0.680 AP-small**. At the shared peak, it gained **0.255 AP** and **0.783 AP75**. AP-small at that epoch was **0.053 lower**, so a small-object gain depends on the checkpoint. Exchange-on finished at epoch 117. Exchange-off continued to epoch 166 and finished at 57.313 AP. The final epochs represent different training budgets. These are single-seed results.

[Full validation and timing history for all 283 completed epochs](epochs.csv)

## Cost at 640

| Measurement | Exchange off | Exchange on | Change |
|---|---:|---:|---:|
| Trainable parameters | 44,412,406 | 45,271,222 | +858,816 |
| Counted GFLOPs per image | 289.65 | 298.73 | +3.1% |
| Batch-one mean forward latency | 18.89 ms | 21.95 ms | +16.2% |
| Batch-one median / p95 | 18.83 / 18.98 ms | 21.80 / 21.93 ms | |
| Median training time per epoch, E101–117 | 16.83 min | 19.94 min | +18.5% |
| Logged train + validation through E112 | 138.19 GPU-hours | 193.32 GPU-hours | +39.9% |

Inference used the two epoch-112 checkpoints on the same idle RTX 5090, PyTorch 2.12.0+cu130, eager deployed forward, batch one and FP16 autocast with the model’s FP32 paths. Both models used the same resident COCO image. CUDA events measured four rounds of 60 forwards per branch, alternating which branch ran first, after 30 warm-ups and five settling forwards per round. Latency runs from GPU input to raw predictions and excludes preprocessing, transfers and postprocessing. TRT and larger inference batches require separate measurements.

GFLOPs count the CPU FP32 deployed graph at 640 using two operations per multiply–accumulate and seven per bilinear grid-sampled output element. Most elementwise work and memory traffic are excluded. Exchange-on used an FP32 fallback during earlier training. From epoch 71 it used output scaling with FP32-protected exchange under AMP. E101–117 captures sustained training under that later recipe. Cumulative GPU-hours include the earlier precision differences and exclude downtime and checkpoint I/O.

Best checkpoint SHA-256 values at epoch 112 are `c4ec00bd59d172361d59353f06954eb6beb22020e0c752e2499c5c0c38cb6ede` (on) and `7a020503203253473a264b96d2e318b86b971b9753172c4b2afe3bf0d685288d` (off).

## Matched CUDA Graph benchmark at 640 × 640

Both saved epoch-112 checkpoints were verified against the SHA-256 values above. The off preset bypasses all four exchanges and retains the original 192-channel neck. Each checkpoint ran on the same RTX 5090 in separate batch-one and batch-eight processes. GPU timing includes decoding the model outputs into detections. Image preprocessing, transfers to the GPU and graph capture are outside the timed region.

| E112 checkpoint | Eager B1 ms | Graph B1 ms | Graph B1 p95 ms | Eager B8 img/s | Graph B8 ms/batch | Graph B8 img/s |
|---|---:|---:|---:|---:|---:|---:|
| Exchange off | 19.39 | 7.39 | 7.40 | 172.1 | 45.70 | 175.0 |
| Exchange on | 22.27 | 9.07 | 9.08 | 138.0 | 57.16 | 140.0 |

Disabling exchange reduced batch-one graph latency by 18.5% and increased batch-eight graph throughput by 25.1%. Both models used FP16 autocast, their protected FP32 paths and TF32 disabled. Each backend used 15 warm-ups followed by 3 rounds of 30 timed forwards with resident GPU inputs. Both passed finite-output and eager/graph comparisons on the COCO image and its horizontal flip.

[Exchange-off inference preset](../../../configs/inference/spatial-s-e112-off.yml) · [Per-round and percentile measurements](rtx5090-e112-timing.json) · [Reproduction harness](../../benchmarks/rtx5090-640-20261204/benchmark.py)
