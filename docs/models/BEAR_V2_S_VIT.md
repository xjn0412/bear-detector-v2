# BEAR v2 S with a single ViT-S+ backbone

This configuration tests whether one DINOv3 ViT-S+/16 can supply all four scales of the [spatial S detector](../../validation/training/legacy-s-spatial-20261125/README.md). It preserves the spatial S neck and decoder widths, queries and sampling pattern. The ViT is frozen by default. The scale projections, neck and head are trainable.

```mermaid
flowchart TD
    I["640 × 640 RGB"] --> V["DINOv3 ViT-S+/16 · 12 blocks · 40 × 40 patch grid · width 384"]
    V -->|"Block 3"| A["1×1 conv → pixel shuffle ×4 · 32 → 192 channels"]
    V -->|"Block 6"| B["1×1 conv → pixel shuffle ×2 · 64 → 192 channels"]
    V -->|"Block 12"| C["1×1 projection · 384 → 192 channels"]
    C -->|"2×2 average pool"| D["P5 · 20 × 20"]
    A -->|"P2 · 160 × 160"| N["192-channel neck · top-down FPN + bottom-up PAN"]
    B -->|"P3 · 80 × 80"| N
    C -->|"P4 · 40 × 40"| N
    D --> N
    N --> H["6 decoder layers · 600 queries · width 192 · FFN 1024 · 6 points per scale"]
    H --> O["600 class-score vectors and boxes"]
```

The three taps share a single forward pass. On P2 and P3 the first convolution predicts separate channels for each subpatch position. Pixel shuffle rearranges those channels into a finer grid and a pointwise projection maps each cell to width 192. These two grids derive their spatial information from stride-16 patches. Small-object localization is the main accuracy question for COCO evaluation.

| Deployed inference at 640 × 640 | GFLOPs | Parameters |
|---|---:|---:|
| Spatial S with exchange | 298.73 | 44,470,435 |
| ViT-only S | 262.58 | 42,237,571 |

The CPU FP32 profile counts two FLOPs per MAC and seven per bilinearly sampled output. The new model spends 139.31 GFLOPs on the ViT, 1.65 on scale projections, 112.76 on the neck and 8.86 on the decoder. Accuracy and latency have yet to be measured.

From the repository root, initialize the detector with DINOv3 weights or run the architecture-only profile.

```sh
python tools/initialize.py --config configs/V2-S-ViT.yml --pretrained --output runs/s-vit/initial.pt
python tools/profile_model.py --config configs/V2-S-ViT.yml --output runs/s-vit/profile.json
```

The initialization command also accepts `--backbone-weights PATH` for a local timm-compatible ViT-S+/16 checkpoint. The config uses the standard `tools/train_v2.py` launcher with `--checkpoint runs/s-vit/initial.pt`.
