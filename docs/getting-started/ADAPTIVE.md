# Custom detection training

BEAR v2.5 uses the training split to choose initial learning rates and augmentation. It selects the first checkpoint with the highest validation box AP50–95. Use a separate test split for the final comparison. The heuristics come from single-seed transfer experiments and cannot guarantee the optimal learning rate on a new dataset.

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
IMAGE=ghcr.io/xjn0412/bear-detector-v2:v2.5.0
docker pull "$IMAGE"
docker run --rm --network none --gpus all --shm-size=8g -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0 batch=16 recipe=auto output=runs/parts
docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=runs/parts/training/best.pth source=images/val device=0
```

```python
from bear import BEAR

best = BEAR("bear2s.pt").train(data="data.yaml", batch=16, recipe="auto",
                              domain="defect", patience=20, device=0)
detector = BEAR(best)
```

Use domain=defect to limit color and scale changes. Set flipud=true only when upside-down examples are valid. For YOLO datasets, training checks image decoding, class IDs, finite normalized coordinates, positive sizes and box boundaries before creating the loaders. An invalid row excludes its whole image. Duplicate rows are removed, and boundary rounding up to 1e-6 is clipped. Original files stay unchanged.

Missing label files are skipped. Empty label files are valid backgrounds. Set `missing=background` when an absent file means background, or `strict_labels=true` to fail on missing or invalid samples. Review `yolo/scan.json` and `yolo/audit.csv` for both splits. Compare models on the same retained validation images.

## Check and compare

```bash
bear train model=bear2s.pt data=data.yaml batch=48 device=0,1,2,3 recipe=tuned check=true
bear train model=bear2s.pt data=data.yaml batch=48 device=0,1,2,3 recipe=tuned limit=2
bear train model=bear2s.pt data=data.yaml batch=48 device=0,1,2,3 recipes=baseline,cap,tuned,balanced
```

The check prepares the data and initial weights, tests the selected GPUs and returns the run directory. A short trial with `limit` preserves the planned schedule. Each comparison reuses the first run’s normalized splits and initial weights, trains each recipe in its own folder, and writes `comparison.csv`. The first folder contains the YOLO audit. All options work in Python through `BEAR(...).train(...)`.

## Choosing a recipe

| Option | Behavior |
|---|---|
| recipe=auto | Chooses tuned for T/S when the median equivalent box side at 640 is below 32 px or there are at least five objects per image, unless over half the images are negative. Otherwise chooses balanced. |
| recipe=baseline or augment | Uses the v2.4 augmentation schedule without EMA or a clean-stage ceiling. |
| recipe=cap | Keeps the baseline and limits all learning rates to 25% of peak once strong augmentation stops. |
| recipe=tuned | Uses the same peak rates with EMA, a 25% clean-stage ceiling and a 5% cosine floor. The EMA window is twice the number of steps per epoch, bounded to 15–250 updates. |
| recipe=balanced | Separates the new classification layers, pretrained detector, local backbone and ViT. Applies EMA to trainable parameters and normalization statistics. |
| recipe=legacy | Uses the original trainer and returns last.pth. Defaults to 30 epochs and 0.0001. |
| lr0=0.0002 | Overrides the head rate and scales all other rates proportionally for adaptive recipes. |
| epochs=60 patience=20 | Sets a hard cap of 60 epochs and stops after 20 epochs without a strict validation improvement. Omit epochs for automatic scheduling. |

Tiny boxes use crops from original pixels. Mosaic is disabled for tiny boxes, heavily negative splits and fewer than four images. Otherwise Mosaic runs only during the first half of the schedule. Strong augmentation stops at 80% of the schedule or after nine stale epochs once 12 epochs have elapsed. Use a training batch no larger than your dataset and divisible by your GPU count. For multi-GPU training set device=0,1 and pass the global batch size.

| Balanced reference rates | T | S | L |
|---|---:|---:|---:|
| Global batch | 16 | 16 | 8 |
| New classifier | 0.0004 | 0.0003 | 0.0002 |
| Pretrained detector | 0.00016 | 0.000105 | 0.00006 |
| Local backbone | 0.000056 | 0.00002625 | 0.000012 |
| ViT | 0.000012 | 0.000006 | 0.0000025 |

Below 400 images, balanced reduces the first three rates by 20%. The ViT rate multiplier is 0.65 below 400 images, 0.85 up to 1,499 and 1 above that. Balanced uses 36–90 epochs for cosine decay based on updates per epoch. Augment uses 60, 80 or 100 epochs and 50%, 75% or 100% of the reference classifier rate by the same image-count tiers. Its detector uses the classifier rate. All adaptive recipes scale down by the square root of the batch ratio below the reference batch. The automatic epoch cap adds the patience window to the schedule. Training uses BF16 where supported with an FP32 decoder and falls back to FP32. Reduce batch if GPU memory runs out.

## Training on multiple GPUs

The `batch` argument counts images across all GPUs in a single optimizer update. For example, `device=0,1,2,3 batch=32` gives each GPU eight images. Changing the GPU count alone keeps the learning-rate plan and number of optimizer steps unchanged. The actual scores may vary with normalization and distributed computation.

```bash
docker run --rm --network none --gpus all --shm-size=16g -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0,1,2,3 batch=32 recipe=auto output=runs/b32
```

### Automatic learning rates in v2.5

Leave `lr0` and `lr` unset to use automatic scaling. The CLI, Python API and Docker image use the same rule for every adaptive recipe. The reference global batch is 16 for T and S, and 8 for L. After choosing rates for the dataset and model, BEAR multiplies every optimizer group by the same factor, including the pretrained ViT.

| Global batch relative to the reference | Factor applied to each peak rate |
|---|---|
| Smaller | `sqrt(batch / reference_batch)` |
| Equal | 1 |
| Larger | `batch / reference_batch` |

For example, a global batch of 64 gives T/S a 4× multiplier even when the batch is split across four GPUs. For L, a global batch of 16 doubles the rates. The scheduler still applies warmup and decay. Check `reference_batch`, `lr_policy`, `lr_scale` and `rates` in the saved `recipe.json`.

Pass an absolute peak head rate such as `lr0=0.0003` to override the automatic multiplier. BEAR preserves the ratios between groups without applying another batch adjustment. To reuse the peak rates from a v2.3 run, use its saved `rates.head` as the override. Resuming a prepared run keeps its saved plan. The legacy trainer is unchanged.

We tested larger batches up to 128 for T/S on Pills and 16 for L on CR7. Scaling continues above those sizes. Check validation AP on your own split, especially if training becomes unstable or only a few updates fit in each epoch. Reduce the global batch or set a lower explicit peak rate if necessary.

For example, with 1,223 training images and the balanced S recipe, the default settings are as follows. The schedule horizon controls decay. Patience can stop training earlier.

| GPUs | Global batch | Per GPU | Updates per epoch | Warmup updates | Decay horizon | Peak head LR |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 16 | 76 | 304 | 45 | 0.0003 |
| 4 | 16 | 4 | 76 | 304 | 45 | 0.0003 |
| 4 | 32 | 8 | 38 | 152 | 57 | 0.0006 |
| 4 | 64 | 16 | 19 | 76 | 71 | 0.0012 |

The augment recipe uses a fixed horizon for each image-count tier. With 452 training images, global batch 16 gives 28 updates per epoch and batch 64 gives seven. The larger batch has only one quarter as many optimizer updates before decay ends. Use a smaller global batch if validation performance suffers. Every epoch drops the incomplete global batch after reshuffling.

## Outputs

The console reports weighted losses across all workers every 10 steps and at the end of every epoch. Set `log_every` to adjust the interval. The `training/` directory contains per-epoch `results.csv`, loss and AP curves in `results.png`, final validation metrics in `summary.json`, and predictions in `best_preview.jpg`. Precision and recall use class-aware matching at confidence 0.25 and IoU 0.50. These diagnostics omit crowd targets and do not change COCO AP. After training, BEAR reloads the selected checkpoint and validates it again.

Keep config.yml and classes.json with the training directory. recipe.json records the resolved plan. training/metrics.jsonl records AP on a 0–100 scale. training/best.pth holds inference weights. training/last.pth also preserves the optimizer for resuming a prepared run. Keep the same data and output mount locations when resuming.

```bash
docker run --rm --network none --gpus all --shm-size=8g -v "$PWD:/workspace" "$IMAGE" \
  python /opt/bear/tools/train_custom.py --run runs/parts --resume runs/parts/training/last.pth
```
