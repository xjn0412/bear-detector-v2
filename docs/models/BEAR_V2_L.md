# Bear v2 L

The selected Bear v2 L is the width-768 epoch-44 calibrated EMA checkpoint. It pairs ConvNeXt-L spatial detail with ViT-L/16 and has 397,790,616 full parameters.

| COCO val2017 at 640 | AP50:95 | AP50 | AP75 | AP-small |
|---|---:|---:|---:|---:|
| 5,000 images | 63.3315 | 80.7469 | 69.4660 | 47.2264 |

The deployed epoch-44 checkpoint measures **1,894.22 GFLOPs per image** on a batch of one at 640 × 640. The CPU profile uses FP32 and counts two FLOPs per multiply–accumulate. [Operator counts](../../validation/training/legacy-l-mix-20261125/epoch44-deploy-profile.json) · [Counting conventions](../benchmarks/COMPLEXITY.md)

Weight releases for this private repository are listed under [Releases](https://github.com/xjn0412/bear-detector-v2/releases). Use the size and checksum below to verify the file.

| Checkpoint | Value |
|---|---|
| Original file | `width768-e39/run/best.pt` |
| Size | 1,592,674,865 bytes |
| SHA-256 | `0a057726dbe9728a0a748d846c50e086855b8a505dd536ebc8e77266d2acb906` |

### Checkpoint size

The epoch-44 file stores one calibrated EMA model state, the epoch and metadata. It contains 398,005,096 FP32 values, including model buffers. At four bytes each, they account for 1,592,020,384 bytes. The ViT-L/16 branch alone uses 1.212 GB, or 76.1% of the file. The decoder uses 194.2 MB, the pyramid 140.6 MB, and the rest of the backbone 45.0 MB. These sizes use decimal units.

The configuration below comes from the selected epoch-44 run. Dataset and output paths are relative to the checkout. The archived mixed-head continuation uses a different configuration.

[Epoch-44 configuration](../../validation/training/legacy-l-mix-20261125/epoch44.yml) · [Epoch history](../../validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) · [Training lineage](../../validation/training/legacy-l-mix-20261125/README.md)
