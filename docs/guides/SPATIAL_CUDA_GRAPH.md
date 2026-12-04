# CUDA Graph inference for Bear v2 Spatial S and L

Use `torch-cuda-graph` to replay the spatial detector at 640 × 640. It captures the model forward once, precomputes the fixed positional terms and FP16 ViT projection weights, and retains the FP32 decoder. Each replay accepts a new image batch and produces independent output tensors. The deployment backend then applies the configured detection postprocessor using each image's original size.

## Choose the configuration that matches the weights

| Model | Configuration | Weight verification |
|---|---|---|
| S · E105 architecture | [spatial-s-e105.yml](../../configs/inference/spatial-s-e105.yml) | Reconstructed 96-channel P2 fusion bottleneck, 44,826,744 parameters. Tested with seeded initialization. The 58.8222-AP donor weights were unavailable. |
| S · E112 exchange-on | [spatial-s-e112.yml](../../configs/inference/spatial-s-e112.yml) | Verified 120-channel P2 fusion bottleneck, 45,271,224 parameters. [Checkpoint checksum](../../validation/training/s-exchange-20261130/README.md) |
| S · 128-channel neck | [spatial-s-neck128.yml](../../configs/inference/spatial-s-neck128.yml) | 40,598,008 parameters. Tested with seeded initialization. |
| L · E44 | [spatial-l-e44.yml](../../configs/inference/spatial-l-e44.yml) | Verified 768-wide queries and 384-wide readout, 397,790,616 parameters. [Checkpoint checksum](../models/BEAR_V2_L.md) |

Supply a matching local checkpoint. The loader checks the state dictionary strictly. Each inference preset includes the COCO postprocessor with 600 queries.

## Reuse a captured graph

From a repository checkout with PyTorch and the project dependencies installed, put `tools` on the Python path. The example consumes a normalized CUDA FP32 image batch shaped `[B, 3, 640, 640]` and an integer CUDA tensor shaped `[B, 2]` containing original widths and heights.

```python
import sys
sys.path.insert(0, "tools")
from deployment_backend import load_backend

infer, num_classes, metadata = load_backend(
    "torch-cuda-graph", "configs/inference/spatial-l-e44.yml", "L-E44.pt"
)
labels, boxes_xyxy, scores = infer(images, original_sizes)
```

Keep the returned callable alive across frames. The first call captures on the current device for the input batch size. Subsequent calls on the same stream replay it. A new batch size replaces the capture. Create a new backend when replacing weights, and use one backend per inference worker. Capture and warm-up are one-time costs for a fixed batch.

The prediction, validation and benchmark commands also accept the backend. For example, with the S E112 checkpoint:

```bash
python tools/predict.py --cuda-graph \
  --config configs/inference/spatial-s-e112.yml --checkpoint S-E112.pt \
  --image image.jpg --output detections.json

python tools/benchmark_latency.py --backend torch-cuda-graph --batch-size 4 \
  --config configs/inference/spatial-s-e112.yml --checkpoint S-E112.pt \
  --image image.jpg --output cuda-graph-timing.json
```

## RTX 5090 measurements

Mean latency per batch and images per second on a single RTX 5090 per model, using PyTorch 2.12.0+cu130, FP16 autocast, GPU-resident 640 × 640 inputs and raw box and class outputs. Eager and graph timings alternated on the same GPU after warm-up, with 140 timed forwards per mode for batch one and 48 for batch four. Graph timing includes copying the input and returning independently owned outputs. Both timings exclude preprocessing, host transfers, detection postprocessing and capture. The benchmark CLI above includes detection postprocessing.

| Model and weights | Batch | Eager ms | Graph ms | Eager images/s | Graph images/s |
|---|---:|---:|---:|---:|---:|
| S · E105 architecture, initialized | 1 | 22.10 | 8.81 | 45.3 | 113.6 |
| S · E105 architecture, initialized | 4 | 27.61 | 26.63 | 144.9 | 150.2 |
| S · E112, trained | 1 | 21.51 | 9.02 | 46.5 | 110.9 |
| S · E112, trained | 4 | 28.34 | 27.32 | 141.2 | 146.4 |
| S · 128-channel neck, initialized | 1 | 22.95 | 8.70 | 43.6 | 114.9 |
| S · 128-channel neck, initialized | 4 | 27.03 | 26.04 | 148.0 | 153.6 |
| L · E44, trained | 1 | 27.59 | 24.36 | 36.2 | 41.1 |
| L · E44, trained | 4 | 88.69 | 86.85 | 45.1 | 46.1 |

Raw boxes and class logits matched eager execution bit for bit on 64 COCO val2017 images at each tested batch size for all four presets. At batch one, both trained checkpoints also matched their original training checkouts bit for bit on all 5,000 COCO val2017 images. Final detection labels, boxes and scores also matched through batch-size changes from one to two and back.
