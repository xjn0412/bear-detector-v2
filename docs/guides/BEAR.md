# BEAR command line and Python API

[Models and installation](../../README.md) · [中文首页](../../README.zh-CN.md) · [T](../models/BEAR_V2_T.md) · [S](../models/BEAR_V2_S_CN33.md) · [L](../models/BEAR_V2_L_CONCAT.md)

Use `bear --help` or `bear track --help` to list options. The CLI accepts both `key=value` and `--key value`. You can also run `python -m bear`. The three models use 640 × 640 for validation, inference and export. New v2.7 COCO and transfer runs also train at 640 × 640 by default. Set `multiscale=true` to vary the training resolution during strong augmentation. Training, prediction, tracking and export accept `imgsz=640` in either interface and reject other sizes.

## Select a checkpoint

```bash
bear download model=bear2t.pt
bear download model=bear2s.pt
bear download model=bear2l.pt
bear predict model=bear2s.pt source=assets/bear-input.jpg device=cpu
```

The first call downloads the selected file from [GitHub Releases](https://github.com/xjn0412/bear-detector-v2/releases) and checks its SHA-256 before caching it. The 687.8 MB L checkpoint is available as a single release file. T and S also support a fallback Git weight branch when Releases is unreachable. Setting `BEAR_REMOTE` selects that Git path for T or S. A checksum mismatch stops the download. In an editable checkout the default cache is `weights/`. A wheel installation uses `~/.cache/bear/`. Set `BEAR_WEIGHTS` to change it. Once cached, inference works offline. If an earlier verified FP32 release already occupies the cache filename, the downloader preserves that file and saves the current release in the fp16/ subdirectory. An explicitly supplied local file still takes precedence.

Use a local checkpoint path for a fine-tuned detector. Keep the run's `config.yml` and `classes.json` one level above `training/`. When moving files separately, supply both paths explicitly. Only load trusted PyTorch checkpoints.

```python
from bear import BEAR

model = BEAR("custom.pth", config="config.yml", classes="classes.json")
print(model.predict("photo.jpg", conf=0.4)[0]["detections"])
```

## Inference and tracking

```bash
bear predict model=bear2t.pt source=images/ conf=0.3 output=runs/photos
bear track model=bear2s.pt source=clip.mp4 conf=0.35 iou=0.25 max_age=15 output=runs/clip
```

Pass a local image, a directory of images in filename order or a video file. Python also accepts a PIL image. The CLI saves by default. Python saves with `save=True` or an explicit output directory. Automatic output names increment between runs. Explicit output directories must be new.

Each saved run includes annotated JPEGs or a silent MP4 and a `results.jsonl` file with one record per frame. Frame numbers start at 1. Each detection contains a zero-based `class_index`, original `category_id`, `name`, `score` and `xyxy` pixel coordinates. Tracking adds `track_id`.

```python
from bear import BEAR

detector = BEAR("bear2t.pt")
for frame in detector.track("clip.mp4", stream=True, device=0):
    for obj in frame["detections"]:
        print(frame["frame"], obj["track_id"], obj["name"], obj["xyxy"])
```

Use `stream=True` for bounded memory. Each call starts an independent sequence. A frame can contain zero confirmed IDs while new tracks accumulate evidence.

### Choosing a tracker

| CLI or Python name | When to use it | Default settings |
|---|---|---|
| `ultralytics-tracker` | Keep identities through crossings and occlusions using appearance and motion | BEAR P3 features, optical flow, 0.10 reporting threshold, 10 seconds of retention |
| `bytetrack` | Minimize work on a fixed camera | Two-stage matching, 0.25 high threshold, 30 frames |
| `botsort` | Compensate for camera movement | Sparse optical flow, no separate ReID model, 0.25 high threshold, 30 frames |
| `bear` | Built-in default with no tracking extra | Class-aware Hungarian matching, 0.35 confidence, 0.25 IoU, 15 frames |

```bash
python -m pip install -e ".[tracking]"
bear track model=bear2s.pt source=video.mp4 tracker=ultralytics-tracker
bear track model=bear2s.pt source=video.mp4 tracker=bytetrack
bear track model=bear2s.pt source=video.mp4 tracker=botsort
```

```python
from bear import BEAR
for frame in BEAR("bear2s.pt").track("video.mp4", tracker="ultralytics-tracker", stream=True):
    print(frame["frame"], frame["detections"])
```

The three optional backends use the [Ultralytics tracker implementations](https://docs.ultralytics.com/modes/track/). BEAR supplies detection boxes, scores and labels, without loading a YOLO detector. For Ultralytics Tracker, BEAR pools features from four regions of each detection on its stride-8 feature map. There is no extra appearance network. IDs can change after a long gap. Confirmed tracks can start after the first frame.

The preset names also accept a `.yaml` suffix. `max_age` overrides retention in frames, using video FPS or 30 FPS for image sequences. `iou` applies only to `tracker=bear`. The optional package has separate [licensing terms](../../THIRD_PARTY.md).

## Fine-tune a detector

Training requires CUDA. Use a YOLO detection YAML with normalized `class cx cy width height` rows. Example `data.yaml` for a dataset with parallel `images/` and `labels/` folders follows. The path is relative to the YAML file.

```yaml
path: ./dataset
train: images/train
val: images/val
names: [person, helmet]
```

```bash
bear train model=bear2s.pt data=data.yaml recipe=auto imgsz=640 device=0 output=runs/helmets
bear predict model=runs/helmets/training/best.pth source=test.jpg
bear export model=runs/helmets/training/best.pth format=onnx
```

For COCO-format data, set `data=/data/coco` with `train2017/`, `val2017/` and both `annotations/instances_{train,val}2017.json` files. The default `recipe=auto` fine-tunes the detector on either format. Choose `recipe=coco` explicitly to initialize only the backbone from the checkpoint and start the rest of the detector from fresh weights.

`ignore_invalid=true` skips invalid samples in training and validation. Review `yolo/audit.csv` for YOLO or `train_audit.csv` and `val_audit.csv` for COCO. Use `missing=background` for intentionally absent YOLO background labels. Use `ignore_invalid=false` or `strict_labels=true` to stop on the first invalid sample.

```python
from bear import BEAR

best = BEAR("bear2t.pt").train(data="data.yaml", recipe="auto", device="0,1")
model = BEAR(best)
model.predict("test.jpg", save=True)
print(model.export(format="onnx"))
```

Use `check=true` to prepare the dataset and test the selected GPUs. Use `limit=2` to run two epochs with the full learning-rate schedule. To compare recipes, omit `recipe` and use `recipes=transfer,auto25`. Python accepts the same comma-separated string or a list. The call returns the best revalidated checkpoint and writes `comparison.csv`.

The [training guide](../getting-started/ADAPTIVE.md) lists the v2.7 defaults. For custom fine-tuning, `recipe=auto` selects `transfer` and stops after 20 epochs without a higher validation AP. The launcher resets the classification and denoising class parameters and starts fresh optimizer and EMA state. Previously published AP numbers come from earlier runs.

`batch` counts all images across GPUs and accumulation steps per optimizer update. It must be divisible by the number of GPUs times `accumulate`. Adaptive recipes [probe free GPU memory](../getting-started/ADAPTIVE.md#physical-batch) by default. Specify `accumulate` only to override this choice. The head, detector and local CNN share a peak of 0.001 (T), 0.0005 (S) or 0.0004 (L) at batch 64. Multiply by √(batch / 64) up to and including 64, or by batch / 64 above 64. ViT uses 1/20 of that peak. Transfer defaults to batches 16, 32 or 64 for fewer than 400, 400–1,499 or at least 1,500 training images respectively. COCO defaults to 128. Use `lr0` or `lr` to set the shared peak rate, `device=0,1` for two GPUs and `amp=false` for FP32. Adaptive training returns `training/best.pth` by validation AP. Resume from `training/last.pth`. Use `recipe=legacy` for the original trainer.

## FP16 weights and inference

The release files already store floating tensors in FP16. No separate FP32 download is needed to fine-tune, run a tracker or export. The original T and S FP32 files remain in the archive for exact comparisons. Resuming training with the original optimizer requires a full training checkpoint. Converting rounded values back to FP32 cannot recover discarded precision.

To compact a custom training checkpoint and run mixed-precision inference, use the following commands.

```bash
bear export model=runs/helmets/training/best.pth format=pt half=true output=exports/s16
bear predict model=exports/s16/last-fp16.pt source=test.jpg half=true
```

```python
from bear import BEAR

path = BEAR("runs/helmets/training/best.pth").export(format="pt", half=True)
model = BEAR(path)
results = model.predict("photo.jpg", device=0, half=True)
```

Keep the exported `config.yml` and `classes.json` beside the checkpoint. PT export saves the model weights without the optimizer. It rounds floating tensors to FP16 when requested and checks for overflow. The loader restores these values into FP32 parameters. Smaller files reduce storage and transfer costs. They do not by themselves reduce inference memory or execution time.

For prediction and tracking, `half=True` enables CUDA autocast for the backbone and neck. The decoder stays in FP32. A feature check compares the first batch with an FP32 reference. The wrapper falls back to FP32 on a failed check or nonfinite outputs. The CPU path uses `half=False`.

### COCO val2017 verification

Box AP at 640 × 640 on 5,000 images, batch 16, 300 predictions per image, RTX 4090. The FP32 reference is the evaluation of the archived full-precision weights. Scores use the 0–100 scale.

| Model | FP32 file | FP16 file | FP32 weights, FP32 compute | FP16 weights, FP32 compute | FP16 weights, mixed compute |
|---|---:|---:|---:|---:|---:|
| bear2t.pt | 74.61 MB | 37.42 MB | 53.36855 | 53.36594 | 53.36129 |
| bear2s.pt | 206.22 MB | 103.30 MB | 58.53909 | 58.53359 | 58.52714 |
| bear2l.pt | — | 687.84 MB | — | 62.36715 | 62.35904 |

All three mixed-precision runs completed with zero fallbacks.

### Batch-one latency on RTX 4090

The following medians cover the PyTorch model, numerical checks and postprocessing. Measurements use the repository sample image at 640 × 640, 15 warmup forwards, 80 timed forwards and CUDA events. Input preprocessing, transfers and drawing are excluded.

| Model | FP32 weights and compute | FP16 weights, FP32 compute | FP16 weights, mixed compute |
|---|---:|---:|---:|
| bear2t.pt | 17.88 ms | 17.95 ms | 19.85 ms |
| bear2s.pt | 27.43 ms | 27.30 ms | 27.43 ms |

The main benefit of FP16 storage in this test was smaller files. Mixed precision did not improve batch-one latency.

### Batched model throughput on RTX 4090

Throughput below uses 16 copies of the same input tensor per forward, 10 warmups and 50 measured forwards. Values are 16 divided by the median forward time in seconds. These are direct PyTorch backend measurements. The prediction and tracking CLI processes one image or frame at a time.

| Model | FP32 weights and compute | FP16 weights, FP32 compute | FP16 weights, mixed compute |
|---|---:|---:|---:|
| bear2t.pt | 192.3 img/s | 192.5 img/s | 377.1 img/s |
| bear2s.pt | 85.6 img/s | 85.5 img/s | 161.5 img/s |

On this GPU, mixed precision improved batched throughput by 1.96× for T and 1.89× for S. Benchmark your own batch size and hardware before changing compute precision.

To evaluate the released S model under both compute policies, run the following from the repository root.

```bash
python tools/eval_v2_coco.py --model bear2s.pt --coco /data/coco
python tools/eval_v2_coco.py --model bear2s.pt --coco /data/coco --half
```

## Deployment

```bash
bear export model=bear2t.pt format=onnx
bear export model=bear2s.pt format=engine
```

Install the export extra for ONNX. Engine builds additionally require a matching TensorRT 10 installation and NVIDIA GPU on the deployment host. Exports go under `exports/` and include `classes.json` and `export.json`. Validate each engine on held-out data before deployment.

| Tensor | Type | Contract |
|---|---|---|
| `images` | float32 | 1 × 3 × 640 × 640 RGB, resized directly with bilinear interpolation |
| `orig_target_sizes` | int64 | 1 × 2 in original width, height order |
| `labels` | integer | Contiguous class indices |
| `boxes` | float | Original-image xyxy coordinates |
| `scores` | float | Confidence values |

Divide RGB values by 255, subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225). Apply your confidence threshold after inference. The export contains the detector and box postprocessing. Track association runs in Python.
