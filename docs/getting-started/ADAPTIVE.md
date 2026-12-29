# Training BEAR v2.7

Use **`recipe=auto`** for a custom dataset. It selects `transfer` for T, S and L, including when your custom annotations use COCO format. Choose **`recipe=coco`** explicitly to start a COCO 2017 detector run with a fresh neck and decoder. The CLI, Python API and [Docker images](DOCKER_V2.md) share these defaults.

| Setting | Custom fine-tuning | COCO 2017 training |
|---|---|---|
| Starting weights | Pretrained detector with reset class layers | Backbone only |
| Effective batch for T / S / L | 16, 32 or 64 by training count | 128 for each model |
| Epoch limit for T / S / L | 200 for each model | 132 / 100 / 60 |
| Early stopping | 20 epochs without a higher validation AP | Off |
| Training resolution | Fixed 640 × 640 by default | Fixed 640 × 640 by default |
| Validation | 640, no test-time augmentation | 640, no test-time augmentation |

Both recipes select the first checkpoint with the highest validation box AP50–95. Keep a separate test split for the final comparison. Transfer uses training seed 46 and initialization seed 42. COCO uses 42 for both. Published COCO scores refer to the original weights.

## Train on a mounted dataset

Put data.yaml and all referenced images and labels under the mounted directory. Relative paths are resolved from the YAML file. A typical layout has images/train, images/val, labels/train and labels/val. A COCO directory with train2017, val2017 and annotations/instances_{train,val}2017.json is also supported.

```yaml
path: .
train: images/train
val: images/val
names: [scratch, dent]
```

Use a fresh output name. The source build downloads the COCO checkpoints on first use. The release image includes them. Pull the image once before training offline.

```bash
IMAGE=ghcr.io/xjn0412/bear-detector-v2:v2.7.2
docker pull "$IMAGE"
docker run --rm --network none --gpus all --shm-size=8g -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0 recipe=auto ignore_invalid=true output=runs/parts
docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=runs/parts/training/best.pth source=images/val device=0
```

```python
from bear import BEAR

best = BEAR("bear2s.pt").train(data="data.yaml", recipe="auto",
                              domain="defect", ignore_invalid=True, device=0)
detector = BEAR(best)
```

## Training resolution

New COCO and transfer runs use **640 × 640** throughout training. Mosaic, zoom and cropping still vary object sizes. To vary the model input too, pass `multiscale=true` on the CLI or `multiscale=True` to `BEAR.train()`. During strong augmentation, BEAR then chooses a side length from 480 to 800 in steps of 32 per optimizer update. Validation stays at 640 × 640.

The original v2.6.0 COCO image enabled multiscale by default. Pull the [rebuilt image](DOCKER_V2.md) or set `multiscale=false` explicitly on the original image. Check the `multiscale` field in the run’s `recipe.json`. Resuming a run keeps its saved setting.

## Check the data before training

```bash
bear train model=bear2s.pt data=data.yaml device=0 check=true output=runs/audit
```

`check=true` prepares the data and initial weights and checks GPU communication. It requires CUDA. Use a different output directory for training. The scan decodes images in both training and validation and leaves your originals in place.

| Setting | Behavior |
|---|---|
| `ignore_invalid=true` (default) | Skip unreadable images. If any box has an invalid class, nonfinite coordinates, nonpositive size or invalid bounds, skip the whole image so unlabeled objects do not become background. |
| `ignore_invalid=false` or `strict_labels=true` | Stop on the first invalid sample or missing YOLO label. Strict mode takes precedence. |
| `missing=skip` (default) | Exclude images with missing YOLO label files. An empty label file means intentional background. |
| `missing=background` | Keep images with absent YOLO labels as background. Use only when your dataset follows that convention. |

The scan removes duplicate YOLO rows and clips small boundary rounding errors up to 1e-6 in normalized YOLO coordinates or 0.011 pixels in COCO. An unusable class schema or a split with no trainable objects still stops the run.

- For YOLO, open `yolo/scan.json` for counts and `yolo/audit.csv` for filenames and reasons.
- For COCO, inspect `train_scan.json`, `train_audit.csv`, `val_scan.json` and `val_audit.csv` in the run directory. Orphan annotations are logged separately.
- Before comparing models, confirm they retained exactly the same validation images. Report any exclusions. For a full COCO validation benchmark use strict mode and investigate any failure.

## Custom training schedule

After the data audit, the number of retained training images determines the default effective batch and schedule. The schedule can reach its floor before training stops. Set `epochs` to override the limit or `patience` to change early stopping.

| Training images | Effective batch | Schedule in epochs | Final LR as % of peak |
|---|---:|---:|---:|
| Under 400 | 16 | 90 | 20% |
| 400–1,499 | 32 | 70 | 25% |
| 1,500–4,999 | 64 | 50 | 35% |
| 5,000–19,999 | 64 | 45 | 40% |
| 20,000 or more | 64 | 40 | 50% |

## Peak learning rates for transfer and COCO

The classifier, detector and local CNN share the same peak. For effective batch B ≤ 64, both recipes use **peak = anchor × √(B / 64)**. For B > 64, they use **peak = anchor × B / 64**. The ViT uses **peak / 20**. The `lr_policy` field in `recipe.json` records `sqrt`, `linear` or `manual`. The table rounds for display.

| Effective batch | T | S | L |
|---|---:|---:|---:|
| 16 | 0.00050000 | 0.00025000 | 0.00020000 |
| 32 | 0.00070711 | 0.00035355 | 0.00028284 |
| 64 (anchor) | 0.00100000 | 0.00050000 | 0.00040000 |
| 96 | 0.00150000 | 0.00075000 | 0.00060000 |
| 128 (COCO default) | 0.00200000 | 0.00100000 | 0.00080000 |
| 256 | 0.00400000 | 0.00200000 | 0.00160000 |

An explicit `lr0` or `lr` supplies the final peak directly. The ViT ratio still applies. Inspect `recipe.json` for the full-precision rates, effective batch, accumulation and training seed. A resumed run uses its saved plan.

### Transfer schedule and augmentation

Warmup lasts up to three epochs or 2,000 updates, capped at a quarter of the schedule. The learning rate stays flat until about 45% of the schedule, then decays toward the floor. Strong augmentation ends at about 85% or earlier if validation AP stalls.

For tiny objects with a median equivalent side below 32 px at 640, BEAR uses targeted crops and disables Mosaic and MixUp. Both are also disabled if over half the images are backgrounds. Splits below 400 images use a lighter profile. For industrial defects, use `domain=defect` to reduce color and scale changes on larger splits. Enable `flipud=true` only if upside-down examples make sense.

Use `limit=2` for a two-epoch trial that preserves the planned schedule. To compare against the v2.5 selection logic on identical splits and starting weights, run the following command.

```bash
bear train model=bear2s.pt data=data.yaml device=0 batch=16 recipes=transfer,auto25
```

Each recipe gets a separate directory. The first contains the audit. See `comparison.csv` for results. The previous `balanced`, `tuned`, `baseline`, `cap`, `augment` and `legacy` options remain available.

## COCO 2017

Place `train2017/`, `val2017/`, `annotations/instances_train2017.json` and `annotations/instances_val2017.json` under `coco/`. This example uses eight GPUs and stops on invalid data.

```bash
bear train model=bear2s.pt data=coco recipe=coco device=0,1,2,3,4,5,6,7 batch=128 ignore_invalid=false output=runs/coco-s
```

By default the backbone comes from the selected BEAR checkpoint, which has already seen COCO. To study training from an independent initialization, supply `backbone_init=/path/to/backbone.pth` with a matching BEAR backbone state dictionary. Record the source in any benchmark report. The detector layers outside the backbone are initialized afresh either way.

| COCO defaults at batch 128 | T | S | L |
|---|---:|---:|---:|
| End of flat phase in epochs | 64 | 48 | 29 |
| Final epochs without strong augmentation | 12 | 10 | 8 |
| Mosaic / MixUp probability | 0.50 / 0.15 | 0.60 / 0.25 | 0.75 / 0.40 |
| Copy-Paste probability with polygon masks | 0.10 | 0.15 | 0.20 |

COCO uses up to 2,000 warmup updates, a 50% learning-rate floor and two exponential moving averages (EMAs). Strong augmentation starts after four epochs on the default schedules.

## Batch size and optimization

`batch` is the number of images per optimizer update. It must be divisible by the GPU count times `accumulate` and cannot exceed the retained training count. A partial batch is dropped after each reshuffle. Automatic batch selection rounds down to fit the training split and GPU count, with at least one image per GPU.

### Physical batch

For `auto`, `transfer` and `coco`, leave `accumulate` unset. Each worker probes its own free GPU memory before initializing DDP. It runs the loaded network, loss and backward pass with synthetic images, a labeled example at the 95th percentile by box count, and the training precision. The probe uses 640 pixels, or 800 when multiscale is enabled. It restores model buffers and random generator states and makes no optimizer updates. The preparation-only `check=true` command skips the probe.

The search tests divisors of the global batch divided by GPU count, assuming larger batches need more memory. It checks peak reserved memory against free memory after loading the model and EMA. It allows for AdamW moments, gradient accumulation, DDP buckets and an extra 10% of free memory or 1 GiB, whichever is greater. A CUDA out-of-memory error rejects that candidate. If even one image fails on any GPU, training stops with the global batch unchanged.

All GPUs use the smallest reported capacity. At global batch 64, two GPUs reporting 32 and 16 use 16 images each and two accumulation steps. The global batch, learning-rate schedule and optimizer steps per epoch stay fixed. The final `recipe.json` records `batch_mode`, `micro_batch`, `world_size`, `accumulate` and, for automatic runs, `gpu_batch_limits`. Automatic runs probe again on resume. Older saved plans retain their accumulation settings.

Memory pressure can change after startup, especially with concurrent jobs or unusually dense labels. To set a smaller physical batch manually, specify an exact accumulation count. This skips the probe.

```bash
bear train model=bear2s.pt data=data.yaml device=0,1,2,3 batch=48 accumulate=2
```

This uses six images per GPU per forward pass. Changing the number of GPUs or accumulation steps while holding the effective batch fixed leaves the peak unchanged.

Both v2.7 recipes use AdamW, gradient clipping at 0.1 and EMA. When strong augmentation ends, BEAR restores the best checkpoint, resets optimizer moments and restarts EMA from those weights. The schedule and patience counters continue.

## Outputs

The console reports weighted losses across all workers every 10 steps and at the end of every epoch. Set `log_every` to adjust the interval. The `training/` directory contains per-epoch `results.csv`, loss and AP curves in `results.png`, final validation metrics in `summary.json`, and predictions in `best_preview.jpg`. After training, BEAR reloads the selected checkpoint and validates it again.

### Precision and recall at maximum mean F1

Starting with v2.6.1, each validation pass matches boxes in descending score order within the same image and class at IoU ≥ 0.50. Each non-crowd target can match once. BEAR evaluates every distinct retained score as a shared confidence threshold, including all detections tied at that score. It selects the highest threshold that maximizes the mean of per-class F1 scores. When no prediction matches, F1 is zero and the fallback threshold is 0.25.

The console, `results.csv`, `metrics.jsonl` and `summary.json` report `precision`, `recall`, `f1` and `confidence`. Each metric averages classes with validation targets equally, assigning zero to a class with no detections. The exact sweep can differ from a smoothed, interpolated F1 curve. TP, FP and FN are pooled at the chosen cutoff, so the counts need not reproduce a multiclass average. The pooled diagnostics at 0.25 remain in `precision_micro_025` and `recall_micro_025`. Historical rows from older runs retain their original P/R and leave F1 blank on resume.

COCO AP, early stopping, checkpoint selection by mAP50–95 and prediction defaults are unchanged. Use the saved validation `confidence` as `conf` for inference if appropriate. Keep that cutoff fixed when evaluating a held-out test split.

Keep config.yml and classes.json with the training directory. recipe.json records the resolved plan. training/metrics.jsonl records AP on a 0–100 scale. training/best.pth holds inference weights. training/last.pth also preserves the optimizer for resuming a prepared run. Keep the same data and output mount locations when resuming.

```bash
docker run --rm --network none --gpus all --shm-size=8g -v "$PWD:/workspace" "$IMAGE" \
  python /opt/bear/tools/train_custom.py --run runs/parts --resume runs/parts/training/last.pth
```
