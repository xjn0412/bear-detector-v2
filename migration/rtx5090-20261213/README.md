# RTX 5090 selected model backup

[Private release](https://github.com/xjn0412/bear-detector-v2/releases/tag/rtx5090-20261213) · [SHA-256 checksums](SHA256SUMS)

These are the best validated S-F and ViT-H+ detectors from the December 10–12 runs. The exports preserve the EMA tensors in their original precision, combine all eight FSDP shards, and include the normalization buffers. The model files are ready for inference or fine-tuning. Exact continuation of the old optimizer schedule would require the original training state.

| Model | Epoch | Original AP | Reloaded AP | AP50 | AP75 | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-H+ | 43 | 63.0581 | 63.0580 | 81.08 | 68.61 | 48.45 | 68.05 | 79.01 |
| S-F, C2 gate | 57 | 57.4297 | 57.4277 | 74.98 | 62.67 | 39.96 | 62.27 | 75.76 |

The reloaded columns use a separate COCO val2017 evaluation at 640 × 640 with four RTX 5090s, BF16 autocast and four images per GPU. AP is reported on the 0–100 scale. Both exports matched the original box AP to two decimal places. The original runs used eight GPUs.

## Restore

Run the commands in an empty directory with GitHub CLI access to the private repository. Allow about 10 GB of free disk space for the parts and the reassembled model.

```bash
gh release download rtx5090-20261213 --repo xjn0412/bear-detector-v2
echo '7e0bda1fa35abfe81b084e04e5d0f54aa495e57cc51e0ac208f3bb917dd7a27f  training-source-metrics.tar.gz' | sha256sum -c -
tar -xzf training-source-metrics.tar.gz
cat hplus-e43-ema.safetensors.part?? > hplus-e43-ema.safetensors
sha256sum -c src/models.sha256
```

Use a Python 3.12 environment with the dependencies in `src/versions.txt`. The original PyTorch wheels used CUDA 13.0. Run these CPU checks separately to load every tensor with strict key matching and validate finite detector outputs.

```bash
python src/check_model.py sf-e57-ema.safetensors
python src/check_model.py hplus-e43-ema.safetensors
```

The archive contains separate inference definitions in `src/inference`, the original experiment code and progress logs, the DEIMv2 dependencies, and the non-PBM TinyFormer-X source and recipe. The inference definitions skip the initialization checkpoint because each export already includes its trained backbone. The original training scripts retain their server paths. Adapt those paths before retraining.

Only the two selected EMA models are included. Raw images, downloadable backbone initialization weights, other experimental checkpoints and optimizer states are excluded. The active TinyFormer-X run was in its first epoch during capture. Its training weights are excluded. See the [earlier private backup](https://github.com/xjn0412/bear-detector-v2/releases/tag/rtx5090-essentials-20261209) for older models.
