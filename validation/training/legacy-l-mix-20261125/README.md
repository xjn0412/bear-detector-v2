# Bear v2 L spatial backbone and mixed 768-channel head

This record covers COCO detection fine-tuning at 640 × 640 on eight RTX 5090 GPUs. The final architecture started from the full-head epoch 48 checkpoint. Training stopped during epoch 59 on November 25, 2026. Epoch 58 is the last validated and resumable checkpoint.

| Checkpoint | Epoch | mAP50:95 | AP50 | AP-small |
|---|---:|---:|---:|---:|
| Earlier width-768 run, lineage best | 44 | 63.3315 | 80.7469 | 47.2264 |
| P2–P5 mixed head, branch best | 49 | 63.2607 | 80.6464 | 47.0185 |
| P2–P5 mixed head, final | 58 | 63.0263 | 80.3625 | 46.4356 |

All scores are AP points on the 5,000-image COCO val2017 split using calibrated EMA weights. The mixed branch peaked 0.0708 AP below the earlier best. These successive fine-tunes do not isolate the effect of the mixer.

The earlier width-768 model has 397,790,616 full parameters in its migration log. The mixed-head continuation has 408,035,740 full parameters.

## Architecture at 640

The backbone uses the ConvNeXt-L stem and first two stages for spatial detail, plus a DINOv3 ViT-L/16 with a 40 × 40 grid of 1,024-channel patch tokens. Four exchanges, after ViT blocks 6, 12, 18 and 24, couple the tokens to the 192-channel P2 and P3 detail branches. Each patch attends to its 16 P2 and four P3 cells using four heads. The last exchange includes a detail FFN.

| Level | Grid | Neck output | Backbone input to the mixer |
|---|---|---:|---|
| P2 | 160 × 160 | 384 | P2 detail, 192 → 384 |
| P3 | 80 × 80 | 384 | P3 detail, 192 → 384 |
| P4 | 40 × 40 | 384 | Final ViT grid, 1,024 → 384 |
| P5 | 20 × 20 | 384 | 2 × 2 average pooling of the projected P4 ViT grid |

The four-scale FPN/PAN feeds a 768-channel projection at each level. The lower 384 channels pass through from the projected neck. The upper 384 interpolate between the projected neck and backbone with one learned scalar per level. The initial coefficients ramp from zero to 0.05 over 100 optimizer updates. At epoch 58 the EMA coefficients were 0.0485, 0.0506, 0.0518 and 0.0515, in P2–P5 order.

The decoder has six layers, 600 detection queries, 100 training denoising queries, six cross-attention sampling points per level and a 2,048-channel FFN. The migrated model has 408,035,740 parameters, including 540,676 mixer parameters. Initialization preserved the parent raw and EMA predictions in the migration check. Epoch 58 used physical batch 8 per GPU, global batch 64, and recorded 1,848 optimizer updates with zero skipped. Training took 3,219 seconds and validation took 85 seconds.

## Run records

The three histories have separate epoch numbering where the training branches overlap. Follow the earlier width-768 run through epoch 44, the full-head continuation through epoch 48, then the mixed-head run through epoch 58.

- [Earlier width-768 history](ancestor-width768-epochs.csv)
- [Full-head continuation history](parent-fullhead-epochs.csv)
- [Mixed-head history](mix-epochs.csv)
- [Mixed-head configuration, with relative dataset and output paths](train-640.yml)
- [Spatial backbone and pyramid](vitl_spatial.py)
- [Per-scale mixer](feature_mix.py)
- [Checkpoint SHA-256 manifest](checkpoints.sha256)
