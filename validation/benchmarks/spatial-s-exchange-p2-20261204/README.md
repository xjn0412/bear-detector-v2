# Spatial S exchange and stride-4 neck benchmark

## Verified E112 checkpoint and exchange-off candidates

| Model / deployment | B1 eager ms | B1 graph ms | B1 graph p95 ms | B1 graph img/s | B8 eager img/s | B8 graph ms/batch | B8 graph img/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| E112 off · original neck 192 | 19.39 | 7.39 | 7.40 | 135.3 | 172.1 | 45.70 | 175.0 |
| E112 on · original neck 192 | 22.27 | 9.07 | 9.08 | 110.2 | 138.0 | 57.16 | 140.0 |
| E112 off donor · neck 128 | 19.66 | 7.11 | 7.12 | 140.6 | 182.4 | 43.05 | 185.8 |
| E112 off donor · neck 128, light P2 | 19.72 | 6.93 | 6.93 | 144.3 | 189.4 | 41.55 | 192.5 |
| E112 off donor · neck 128, light P2, TF32 | 19.61 | 6.29 | 6.29 | 159.1 | 201.4 | 38.99 | 205.2 |

The first two rows load the original exchange-off and exchange-on E112 weights strictly. Their recorded COCO val2017 AP is 58.400 and 58.655 respectively. E112 uses a 192-channel neck. The final three rows are speed tests before fine-tuning: the 128-channel candidate transferred 36,483,192 shape-compatible parameters from the exchange-off donor and initialized the remaining parameters with seed 42. The light P2 variant was derived from that initialization. These three rows have no measured trained AP. [E112 checkpoint hashes and original COCO accuracy](../../training/s-exchange-20261130/README.md)

## FP16-weight inference and numerical stability

| Model / precision | GFLOPs | B1 graph ms | B8 graph img/s | Verified COCO AP | AP-small |
|---|---:|---:|---:|---:|---:|
| E112 off, standard mixed precision | 289.65 | 7.39 | 175.0 | 58.410 | 41.396 |
| E112 off, FP16 weights, original logit | 289.65 | 6.11 | 230.4 | 58.323 | 41.243 |
| E112 off, FP16 weights, log difference | 289.65 | 6.12 | 229.5 | 58.340 | 41.273 |
| Off-128 light P2, FP16 weights, log difference | 213.99 | 5.57 | 267.2 | — | — |
| YOLO26s, benchmark precision | 20.93 | 1.19 | 2207.8 | — | — |
| RT-DETRv4-S, benchmark precision | 25.52 | 2.29 | 1124.8 | — | — |

The E112-off FP16 rows use the same original checkpoint. Projections, convolutions, linear layers and decoder use FP16 weights and activation tensors. RMSNorm computes statistics in FP32 and returns the original activation dtype. CUDA kernels may accumulate internally in wider precision. The decoder regression-scale constant is converted to FP16 to keep deformable sampling grids and feature tensors in matching dtypes.

The original inverse-sigmoid computes a ratio before taking its logarithm. At a probability of exactly 1 and the existing epsilon of 1e-5, the FP16 ratio overflowed. Subtracting the two logarithms gave a finite 11.5078 using the same clipping convention. The log-difference row exercises this change throughout validation. All three E112 runs evaluated 5,000 COCO val2017 images through deployment. The 128-channel light-P2 exchange-off configuration was timed before fine-tuning.

In a 64-image probe the largest magnitude of any floating-point parameter of the deployed E112-off model was 18.50. The largest observed ViT block output magnitude was 4,951.98, in block 11. Squaring a value this large directly in FP16 overflows. Wider normalization statistics preserve range. FLOPs for all three families use the same CPU counter on deployed 640 × 640 forwards, two operations per multiply–accumulate and seven per bilinear grid-sampled output. [Observed ranges](ranges.json)

```sh
python tools/predict.py --half-off --config configs/inference/spatial-s-e112-off.yml \
  --checkpoint /path/to/E112-off.pt --image /path/to/image.jpg --output detections.json
```

For speed testing, add `--half-off` to the benchmark command below. Use one captured backend per inference stream.

## Ablations on the same S-128 E1 donor

| Model / deployment | B1 eager ms | B1 graph ms | B1 graph p95 ms | B1 graph img/s | B8 eager img/s | B8 graph ms/batch | B8 graph img/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| S-128 E1 · original | 22.47 | 8.72 | 8.73 | 114.6 | 145.8 | 54.05 | 148.0 |
| S-128 E1 · TF32 | 22.43 | 7.82 | 7.83 | 127.8 | 158.4 | 49.69 | 161.0 |
| S-128 E1 · fused exchange | 22.24 | 8.46 | 8.47 | 118.2 | 153.8 | 51.20 | 156.3 |
| S-128 E1 · fused exchange + TF32 | 22.28 | 7.56 | 7.56 | 132.3 | 168.2 | 46.71 | 171.3 |
| S-128 E1 · light P2 | 23.03 | 8.58 | 8.58 | 116.6 | 149.5 | 52.67 | 151.9 |
| S-128 E1 · light P2 + fused exchange + TF32 | 22.15 | 7.38 | 7.38 | 135.5 | 173.9 | 45.18 | 177.1 |

The control, TF32 and fused-exchange configurations all use the same paused first-epoch EMA weight. The two light-P2 rows use the same one-time channel-pruned version of that checkpoint. No optimizer steps were taken for any ablation. TF32 permits reduced-mantissa FP32 matmul and convolution throughout the inference process. Protected exchange reductions remain FP32. The fused kernel reads projected P2/P3 keys and values at their native strides and reduces attention over the 20 cells directly, avoiding explicit window packing and concatenation. It was tested at batch 1 and 8, with NCHW and channels-last tensors and head blends 0, 0.37 and 1. The maximum absolute error against the unfused FP32 reduction on those inputs was below 0.000001.

### COCO val2017 accuracy after deployment

| S-128 E1 deployment | Box AP | AP50 | AP75 | AP-small | Δ AP vs. control |
|---|---:|---:|---:|---:|---:|
| S-128 E1 · original | 46.328 | 64.269 | 50.271 | 27.285 | 0.000 |
| S-128 E1 · TF32 | 46.327 | 64.248 | 50.279 | 27.299 | -0.001 |
| S-128 E1 · fused exchange | 46.304 | 64.234 | 50.232 | 27.284 | -0.024 |
| S-128 E1 · fused exchange + TF32 | 46.322 | 64.259 | 50.285 | 27.342 | -0.006 |
| S-128 E1 · light P2 | 42.336 | 59.784 | 45.917 | 21.950 | -3.992 |
| S-128 E1 · light P2 + fused exchange + TF32 | 42.337 | 59.802 | 45.910 | 21.915 | -3.991 |

Each evaluation used the same 5,000 validation images with CUDA Graph replay, batch eight, FP16 autocast and the configured 600 predictions per image. AP is standard COCO bounding-box AP, in points. These are direct deployment evaluations of a first-epoch checkpoint and its pruned derivative.

## Matched detector comparison

| Model / deployment | B1 eager ms | B1 graph ms | B1 graph p95 ms | B1 graph img/s | B8 eager img/s | B8 graph ms/batch | B8 graph img/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| E112 off donor · neck 128, light P2, TF32 | 19.61 | 6.29 | 6.29 | 159.1 | 201.4 | 38.99 | 205.2 |
| E112 off · original neck 192 | 19.39 | 7.39 | 7.40 | 135.3 | 172.1 | 45.70 | 175.0 |
| S-128 E1 · light P2 + fused exchange + TF32 | 22.15 | 7.38 | 7.38 | 135.5 | 173.9 | 45.18 | 177.1 |
| Bear v2 L E44 | 28.06 | 24.52 | 24.53 | 40.8 | 41.7 | 190.58 | 42.0 |
| YOLO26s | 5.66 | 1.19 | 1.20 | 838.4 | 1351.4 | 3.62 | 2207.8 |
| YOLO26m | 6.28 | 1.84 | 1.85 | 542.2 | 1017.7 | 7.79 | 1026.3 |
| YOLO26l | 9.04 | 2.55 | 2.56 | 391.5 | 801.1 | 9.87 | 810.9 |
| YOLO26x | 9.34 | 3.61 | 3.62 | 276.9 | 432.3 | 18.38 | 435.2 |
| RT-DETRv4-S | 11.35 | 2.29 | 2.29 | 437.4 | 707.0 | 7.11 | 1124.8 |
| RT-DETRv4-M | 14.23 | 3.16 | 3.16 | 316.7 | 574.2 | 11.90 | 672.1 |
| RT-DETRv4-L | 17.09 | 3.86 | 3.87 | 258.8 | 467.5 | 13.54 | 590.8 |
| RT-DETRv4-X | 19.67 | 5.03 | 5.04 | 198.6 | 371.1 | 21.16 | 378.1 |

All speed measurements ran on the same single idle RTX 5090, driver 610.43.02, PyTorch 2.12.0+cu130. Each model and batch ran in a fresh process. The tests used the same COCO image, CUDA events, 15 warm-ups and three rounds of 30 forwards per mode. Device timing covers resident input through final GPU detection selection. Image preparation, host transfers and graph capture are outside the timed region. The TF32 flag is enabled only on explicitly marked Bear rows. The L, YOLO26 and RT-DETRv4 reference rows use the published comparison's precision settings. [Original protocol and checkpoint sources](../rtx5090-640-20261204/README.md)

## Architecture and reproduction

The P2 grid stays at 160 × 160 with 128 output channels. Only the two internal branches of the final top-down CSP fusion change from 80 to 48 channels. For migration, each branch keeps the 48 channels with the strongest batch-normalization-folded output projection norms. P3–P5, PAN and the detector head keep their existing widths. The changed P2 block counts 13.343 GFLOPs per image versus 29.701 in the control. The deployed totals at 640 are 239.435 GFLOPs for S-128 exchange-on, 223.078 with light P2, 230.352 with exchange off and 213.994 with both light P2 and exchange off.

From the repository root:

```sh
# Reproduce the verified original exchange-off row.
python validation/benchmarks/rtx5090-640-20261204/benchmark.py \
  --family bear --source . --config configs/inference/spatial-s-e112-off.yml \
  --checkpoint /path/to/E112-off.pt --image /path/to/000000000139.jpg \
  --batch 8 --output e112-off-b8.json

# Build the exchange-off 128-channel speed-test weights.
python tools/prepare_spatial_s_off128.py --checkpoint /path/to/E112-off.pt --output off128.pt
python tools/prepare_spatial_s_p2lite.py --checkpoint off128.pt --output off128lite.pt

# Time the light P2 configuration, with TF32 enabled.
python validation/benchmarks/rtx5090-640-20261204/benchmark.py \
  --family bear --source . --config configs/inference/spatial-s-neck128-p2lite-off.yml \
  --checkpoint off128lite.pt --image /path/to/000000000139.jpg \
  --batch 8 --tf32 --output off128lite-tf32-b8.json
```

For the fused exchange-on configuration, supply `configs/inference/spatial-s-neck128-fused.yml` with a native S-128 checkpoint. To combine it with light P2, first run the P2 weight converter on that checkpoint and select `spatial-s-neck128-p2lite-fused.yml`. The Triton kernel uses the standard PyTorch CUDA installation's Triton dependency. The portable path is used during training or CPU evaluation.

[Raw timing with weight hashes](timing.json) · [COCO validation results](coco.json) · [Arithmetic profiles](profiles.json)
