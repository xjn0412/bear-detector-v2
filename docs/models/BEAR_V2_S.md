# BEAR v2 S · CNN C2–C3

The selected S model pairs a simple RGB convolutional branch with DINOv3 ViT-S+/16. It has 50,403,424 parameters and produces 300 detections per image. [Configuration](../../configs/V2-S.yml) · [Backbone](../../cnn_c2c3_backbone.py)

## COCO val2017 at 640 × 640

| Completed epoch | Box AP | AP50 | AP75 | AP-small | AP-medium | AP-large |
|---:|---:|---:|---:|---:|---:|---:|
| 57 | 58.02 | 75.77 | 63.07 | 39.09 | 62.72 | 75.67 |

These are the training run’s EMA validation metrics at zero-based log epoch 56. The stage-two solver resets its internal epoch counter when it reloads the first-stage checkpoint. The selected `best_stg2.pth` was saved with internal `last_epoch=53`. The previous Spatial S E105 recorded 58.82 AP. Its transfer and speed measurements are archived separately.

## Architecture

| Path | Operation at 640 × 640 |
|---|---|
| Local RGB branch | Three stride-2 convolutions produce 320×320×48, C2 at 160×160×96 and C3 at 80×80×192. Each uses SyncBatchNorm and GELU. |
| C2 and C3 | A stride-2 depthwise convolution and pointwise projection align C2 with C3. A learned channel gate scales the shortcut before addition. A 1×1 projection produces 256 channels. |
| ViT branch | Blocks 6, 9 and 12 each supply a 40×40×384 patch grid, independently projected to 256 channels. |
| Three neck inputs | The block-6 map is upsampled to 80×80 and added to the gated CNN feature. Block 9 gives 40×40. Block 12 is downsampled to 20×20. Each output uses SyncBatchNorm. |
| Neck and head | The 256-channel hybrid encoder applies attention at stride 32 and fuses three scales through CSP blocks. The six-layer DEIM decoder uses 300 queries and sampling points [3, 6, 3]. |

## Weights and inference

From a clone with read access to `xjn0412/bear-detector-v2`, run the following commands.

```bash
python tools/fetch_c2c3_s_weights.py
python tools/predict.py --config configs/V2-S.yml \
  --checkpoint weights/bear-v2-s-c2c3-coco-ema.pt --classes configs/coco-classes.json \
  --image assets/bear-input.jpg --device cpu --output results/bear-v2-s.json
```

The download reconstructs and verifies the original tensor dtypes and values in a 202,352,699-byte PyTorch package. Its `model` entry contains all 996 EMA state tensors for strict loading, inference and fresh fine-tuning. The parent training checkpoint contains the optimizer and scaler.

| Artifact | SHA-256 |
|---|---|
| Published EMA package | `5918d475faa6200d783875f7daabf77ed767b4bebcc510095ced3ead48beceec` |
| Parent training checkpoint, `best_stg2.pth` | `3c5ec07e7b661f6271834d9d6b5787c360e46b7f8e2f4bf3b18785c2e3c93b48` |

[Archived Spatial S E105](../../configs/inference/spatial-s-e105.yml) · [Earlier pooled-context S configuration](../../configs/archive/pooled-v2-s.yml)
