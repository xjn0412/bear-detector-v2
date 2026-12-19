# Transfer benchmark · December 19, 2026

[Models](../../../README.md#models) · [Archive](../../../HISTORY.md) · [Split definitions](../transfer-20261218/README.md)

## Protocol

The benchmark covers BEAR v2 T/S/L, YOLO26 S/M/L/X, H2-DETR S/M/L/X and RT-DETRv4 S/M/L/X. Each model starts from its COCO checkpoint independently for each of the 14 datasets. The original split manifests identify images by SHA-256 of decoded BGR pixels. We use a single seed (42). Training settings are fixed before looking at held-out results.

Each run evaluates validation box mAP50–95 every epoch. The first strictly highest value wins. Ties count toward patience. Training ends when the epoch number reaches the best epoch plus 20, including on nonindustrial datasets. The learning rate stays at its final scheduled value if training extends past the nominal schedule. The selected weights are evaluated on the held-out split with pycocotools at 640 × 640. We will average each model’s 14 dataset scores with equal weight.

## Baselines

Each baseline uses its upstream training code. Single-GPU batches and the common stopping rule adapt the published schedules. Validation uses each trainer’s native box AP, so preprocessing, confidence filtering and rounding can differ. The final test uses the same COCO metric for all families. YOLO uses square letterboxing and native prediction with confidence 0.001, IoU 0.7 and at most 300 detections. DETR models use a direct resize and the 300 highest class scores across queries.

- [YOLO26](https://docs.ultralytics.com/modes/train/) uses Ultralytics 8.4.245 with its default optimizer selection, augmentation, EMA, 100-epoch learning-rate schedule and batch 16. The stopping callback selects the best validation box AP.
- [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694) uses each size’s COCO configuration, checkpoint tuning, AMP, EMA, native transforms, SciPy assignment and the upstream learning rates.
- [RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292) uses its size-specific tuning config, AMP, EMA and adaptive distillation. The frozen [DINOv3 ViT-B/16 LVD-1689M](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) teacher is loaded via timm 1.0.22. The original teacher preprocessing and normalized patch-token interface are retained. Learning rates and the EMA update rate scale by batch / 32. EMA warmup scales inversely and LR warmup is capped at three epochs.

H2-DETR and RT-DETRv4 use batch 16 for S/M and 8 for L/X. If a batch of 16 exceeds GPU memory, the runner restarts that pair at batch 8 and records the actual setting.

## BEAR v2

BEAR uses AdamW with weight decay 0.0001 on multidimensional parameters, gradient clipping at 1.0, BF16 backbone and encoder autocast, and an FP32 decoder. Validation uses the current model weights. The learning rate warms up linearly, then follows cosine decay to 10% of its peak. Each image has a 50% chance of a horizontal flip. Brightness varies uniformly around 1.0.

| Model | Batch | Base head and neck LR | Base backbone / head ratio |
|---|---:|---:|---:|
| T | 16 | 0.0004 | 0.20 |
| S | 16 | 0.0003 | 0.12 |
| L | 8 | 0.0002 | 0.06 |

Multiply the base head LR by the image-count factor. Multiply that adjusted LR by the model’s backbone ratio and the additional backbone factor to obtain the backbone LR. Warmup is capped at 250 optimizer steps.

| Training images | LR factor | Additional backbone factor | Warmup epochs | Schedule epochs | Brightness |
|---|---:|---:|---:|---:|---:|
| Under 400 | 0.50 | 0.40 | 2 | 60 | ±5% |
| 400–1,499 | 0.75 | 0.70 | 3 | 80 | ±10% |
| 1,500 or more | 1.00 | 1.00 | 4 | 100 | ±15% |

## Training image counts

| Dataset | Images |
|---|---:|
| cr7 | 3267 |
| ksdd2 | 2098 |
| gc10 | 1845 |
| neu | 1223 |
| wildlife | 1027 |
| smoke | 516 |
| pothole | 465 |
| pcb | 452 |
| aquarium | 448 |
| maritime | 371 |
| pills | 336 |
| bccd | 205 |
| raccoon | 150 |
| penn | 82 |
