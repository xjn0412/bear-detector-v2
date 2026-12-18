# BEAR command line and Python API

[Models and installation](../../README.md) · [中文首页](../../README.zh-CN.md) · [T](../models/BEAR_V2_T.md) · [S](../models/BEAR_V2_S_CN33.md)

Use `bear --help` or `bear track --help` to list options. The CLI accepts both `key=value` and `--key value`. You can also run `python -m bear`. Both release models use a fixed 640 × 640 input.

## Select a checkpoint

```bash
bear download model=t
bear download model=s
bear predict model=s source=assets/bear-input.jpg device=cpu
```

The first call to an alias fetches the corresponding Git branch, assembles the parts in order and checks SHA-256. It leaves the working branch unchanged. In an editable checkout the default cache is `weights/`. A wheel installation uses `~/.cache/bear/`. Set `BEAR_WEIGHTS` for a different cache and `BEAR_REMOTE` for a different Git remote or URL. Git must already have read access to this repository. Once cached, inference works offline.

Use a local checkpoint path for a fine-tuned detector. Keep the run's `config.yml` and `classes.json` one level above `training/`. When moving files separately, supply both paths explicitly. Only load trusted PyTorch checkpoints.

```python
from bear import BEAR

model = BEAR("custom.pth", config="config.yml", classes="classes.json")
print(model.predict("photo.jpg", conf=0.4)[0]["detections"])
```

## Inference and tracking

```bash
bear predict model=t source=images/ conf=0.3 output=runs/photos
bear track model=s source=clip.mp4 conf=0.35 iou=0.25 max_age=15 output=runs/clip
```

Pass a local image, a directory of images in filename order or a video file. Python also accepts a PIL image. The CLI saves by default. Python saves with `save=True` or an explicit output directory. Automatic output names increment between runs. Explicit output directories must be new.

Each saved run includes annotated JPEGs or a silent MP4 and a `results.jsonl` file with one record per frame. Frame numbers start at 1. Each detection contains a zero-based `class_index`, original `category_id`, `name`, `score` and `xyxy` pixel coordinates. Tracking adds `track_id`.

```python
from bear import BEAR

detector = BEAR("t")
for frame in detector.track("clip.mp4", stream=True, device=0):
    for obj in frame["detections"]:
        print(frame["frame"], obj["track_id"], obj["name"], obj["xyxy"])
```

Use `stream=True` to process long videos with bounded memory. With the default `stream=False`, Python returns a list. Each call starts a new tracker. Association uses class labels, predicted motion, IoU and Hungarian matching. A score above the confidence threshold can start a track. A weaker match down to 0.1 can extend an existing track. `max_age` controls how many missing frames a track survives. Long occlusions may produce a new ID.

## Fine-tune a detector

Training requires CUDA. Use a YOLO detection YAML with normalized `class cx cy width height` rows. Example `data.yaml` for a dataset with parallel `images/` and `labels/` folders follows. The path is relative to the YAML file.

```yaml
path: ./dataset
train: images/train
val: images/val
names: [person, helmet]
```

```bash
bear train model=s data=data.yaml epochs=30 batch=8 lr=0.0001 device=0 output=runs/helmets
bear predict model=runs/helmets/training/last.pth source=test.jpg
bear export model=runs/helmets/training/last.pth format=onnx
```

For COCO, set `data=/data/coco` with `train2017/`, `val2017/` and both `annotations/instances_{train,val}2017.json` files. Missing YOLO label files count as background unless you set `strict_labels=true`. Keep validation images separate from training images.

```python
from bear import BEAR

last = BEAR("t").train(data="data.yaml", epochs=30, batch=16, device="0,1")
model = BEAR(last)
model.predict("test.jpg", save=True)
print(model.export(format="onnx"))
```

Batch size is global and must divide evenly across selected GPUs. Use `device=0,1` for two GPUs or `device=0` for one. Use `amp=false` for FP32. The launcher prepares normalized annotations and a new class map, transfers compatible features, resets classifier and denoising class parameters, and starts fresh optimizer and EMA state. This is a fine-tuning recipe. The published AP comes from the original COCO training runs. The return value is the path to `training/last.pth`. Look for `training/best_stg1.pth` to use the best validation checkpoint when available.

## Deployment

```bash
bear export model=t format=onnx
bear export model=s format=engine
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
