# Bear v2 L

The selected Bear v2 L is the width-768 epoch-44 calibrated EMA checkpoint. It pairs ConvNeXt-L spatial detail with ViT-L/16 and has 397,790,616 full parameters.

| COCO val2017 at 640 | AP50:95 | AP50 | AP75 | AP-small |
|---|---:|---:|---:|---:|
| 5,000 images | 63.3315 | 80.7469 | 69.4660 | 47.2264 |

Weight releases for this private repository are listed under [Releases](https://github.com/xjn0412/bear-detector-v2/releases). Use the size and checksum below to verify the file.

| Checkpoint | Value |
|---|---|
| Original file | `width768-e39/run/best.pt` |
| Size | 1,592,674,865 bytes |
| SHA-256 | `0a057726dbe9728a0a748d846c50e086855b8a505dd536ebc8e77266d2acb906` |

The configuration below comes from the selected epoch-44 run. Dataset and output paths are relative to the checkout. The archived mixed-head continuation uses a different configuration.

[Epoch-44 configuration](../../validation/training/legacy-l-mix-20261125/epoch44.yml) · [Epoch history](../../validation/training/legacy-l-mix-20261125/ancestor-width768-epochs.csv) · [Training lineage](../../validation/training/legacy-l-mix-20261125/README.md)
