# BEAR Detector v2 · White

[简体中文](README.zh-CN.md) · [Models](#models) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Docker](#docker) · [Install](#install) · [CLI & Python](docs/guides/BEAR.md) · [Model history](HISTORY.md) · [Free non-commercial use](LICENSE.md) · [Commercial licensing](COMMERCIAL.md)

[![BEAR v2 S detects 24 polar bear cubs in the snow. Each box shows the class bear and its confidence score, and the total appears in the upper right.](assets/white-detected.jpg)](assets/white.jpg)

The polar bear inspired BEAR v2’s codename, **White**. BEAR v2 S detected **all 24 cubs** in this AI-generated scene using the COCO `bear` class at a confidence threshold of 0.50.

[Original image](assets/white.jpg) · [Boxes, classes and scores](assets/white-detections.json) · [Reproduce the count](#python)

BEAR v2 supports object detection, video tracking, fine-tuning and export at 640 × 640. Choose **T** for the highest BEAR throughput, **S** for a balance of speed and accuracy, or **L** for the highest COCO AP.

## Models

| Model | Parameters | GFLOPs | COCO mAP | Throughput (img/s) | FP16 weights |
|---|---:|---:|---:|---:|---|
| [BEAR v2 T](docs/models/BEAR_V2_T.md) | 18.53M | 84.07 | **53.37** | 421.9 | [bear2t.pt · 37.4 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2t.pt) |
| [BEAR v2 S](docs/models/BEAR_V2_S_CN33.md) | 51.37M | 225.89 | **58.53** | 171.2 | [bear2s.pt · 103.3 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/bear2s.pt) |
| [BEAR v2 L](docs/models/BEAR_V2_L_CONCAT.md) | 342.96M | 1,415.84 | **62.37** | 48.8 | [bear2l.pt · 687.8 MB](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/bear2l.pt) |

Detection training used COCO train2017 labels with pretrained or distilled backbones. COCO mAP is box mAP50–95 on all 5,000 COCO val2017 images using the downloadable FP16 weights with FP32 inference. S uses the epoch 90 EMA checkpoint, which scored 58.59 during training and 58.53 after conversion.

Throughput uses PyTorch FP16 autocast on an RTX 4090 at batch 16. GFLOPs are per 640 × 640 image, counting two operations per multiply-accumulate. [Profiling script](tools/profile_v2.py) · [Operation counts](validation/benchmarks/v2-compute.json)

[T & S · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.1.0/SHA256SUMS) · [L · SHA-256](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/SHA256SUMS) · [Licenses and notices](https://github.com/xjn0412/bear-detector-v2/releases/download/v2.2.0/BEAR-notices.zip)

**Existing T, S and L downloads** retain their [release terms](licenses/PROVENANCE.md). Commercial deployment requires separate clearance for the exact weights.

## Benchmarks

<!-- transfer-results:start -->
### Optimized training recipe · 14 datasets

| Model | Mean mAP50–95 ↑ | Mean mAP50 ↑ |
| --- | ---: | ---: |
| BEAR v2 L | **64.06** | **88.52** |
| BEAR v2 S | 63.13 | 88.13 |
| BEAR v2 T | 61.66 | 86.38 |

On December 19, 2026, we fine-tuned each model from its COCO weights on all 14 datasets. All 42 runs used the optimized recipe with augmentation and adaptive optimization. Each dataset contributes equally to the mean held-out box AP. We used seed 42, stopped after 20 epochs without improvement and evaluated the first checkpoint with the highest validation mAP50–95.

[Method and 15-model comparison](validation/benchmarks/transfer-20261219-full/README.md) · [All 42 held-out scores](validation/benchmarks/transfer-20261219-full/scores.csv) · [Benchmark history](HISTORY.md)

<details>
<summary>mAP50–95 by dataset</summary>

| Dataset | BEAR v2 L | BEAR v2 S | BEAR v2 T |
| --- | ---: | ---: | ---: |
| NEU-DET | 41.06 | 40.80 | **43.20** |
| PCB | 39.76 | **42.61** | 34.72 |
| GC10-DET | **38.77** | 37.47 | 38.48 |
| CR7-DET | **60.68** | 60.37 | 60.32 |
| KSDD2 | **54.36** | 53.77 | 52.92 |
| Aquarium | **62.01** | 57.60 | 55.06 |
| Wildlife | **91.37** | 90.38 | 89.25 |
| BCCD | **65.33** | 64.57 | 64.94 |
| Pills | 93.23 | **93.69** | 92.34 |
| Penn–Fudan | **93.36** | 93.29 | 91.79 |
| Pothole | **62.75** | 62.41 | 57.52 |
| Maritime | 43.94 | 43.40 | **44.25** |
| Raccoon | **89.18** | 82.06 | 80.72 |
| Smoke | 61.08 | **61.42** | 57.68 |

</details>

<details>
<summary>mAP50 by dataset</summary>

| Dataset | BEAR v2 L | BEAR v2 S | BEAR v2 T |
| --- | ---: | ---: | ---: |
| NEU-DET | 73.24 | 73.01 | **75.65** |
| PCB | 84.65 | **87.77** | 73.65 |
| GC10-DET | **74.68** | 66.06 | 72.36 |
| CR7-DET | **89.82** | 89.34 | 89.43 |
| KSDD2 | 85.28 | **88.13** | 85.60 |
| Aquarium | **91.26** | 87.67 | 85.70 |
| Wildlife | **99.14** | 98.84 | 97.97 |
| BCCD | **92.91** | 91.30 | 92.59 |
| Pills | **99.97** | 99.77 | 99.73 |
| Penn–Fudan | 96.29 | **97.66** | 96.88 |
| Pothole | 86.90 | **87.31** | 82.37 |
| Maritime | 67.37 | **67.70** | 66.79 |
| Raccoon | **100.00** | **100.00** | 94.47 |
| Smoke | 97.82 | **99.32** | 96.11 |

</details>

<!-- transfer-results:end -->

## Architecture

[![BEAR v2 parallel backbones, three-scale fusion and detection decoder](assets/bear-v2-architecture.svg)](assets/bear-v2-architecture.svg)

The local CNN preserves fine detail. BEAR upsamples early vision transformer (ViT) features and concatenates them with the CNN features to form P3. Middle and late ViT features supply P4 and P5. After top-down and bottom-up fusion, a DEIM decoder uses 300 object queries to predict classes and boxes.

## Docker

The CUDA 13 image bundles all three FP16 models in `/opt/bear/weights`, plus the built-in tracker and ONNX export. No separate weight download or mount is needed. Run this offline example on an NVIDIA GPU to save predictions under `runs/predict/`.

```bash
docker pull ghcr.io/xjn0412/bear-detector-v2:v2.3.0
docker run --rm --network none --gpus all -v "$PWD:/workspace" ghcr.io/xjn0412/bear-detector-v2:v2.3.0 \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

[Fine-tune a custom dataset](docs/getting-started/ADAPTIVE.md) · [CPU example, dataset mounts, optional TensorRT and Ultralytics trackers](docs/getting-started/DOCKER_V2.md)

## Install

Use Python 3.10+ with a matching PyTorch and torchvision installation. BEAR downloads the selected weights on first use and verifies their SHA-256.

```bash
git clone --single-branch https://github.com/xjn0412/bear-detector-v2.git
cd bear-detector-v2
python -m pip install -e ".[export]"
bear predict model=bear2s.pt source=assets/white.jpg conf=0.50 device=cpu
```

Open `runs/predict/` for the annotated image and `results.jsonl`. For detection, training and the built-in tracker, install with `python -m pip install -e .`.

## Command line

```bash
bear predict model=bear2l.pt source=images/ conf=0.35
bear track model=bear2t.pt source=video.mp4 tracker=bear
bear train model=bear2s.pt data=data.yaml recipe=auto batch=16 device=0
bear export model=bear2s.pt format=onnx
```

Install `python -m pip install -e ".[tracking]"` to enable the additional trackers. Use `tracker=ultralytics-tracker` for appearance matching with BEAR’s P3 features. You can also select `bytetrack`, `botsort` or the built-in default `bear`. [Choosing a tracker](docs/guides/BEAR.md#choosing-a-tracker) · [FP16 accuracy and speed](docs/guides/BEAR.md#fp16-weights-and-inference)

## Python

This example counts the detected bears. Each box shows the class name and confidence, such as `bear 79.2%`. The upper right shows the total count.

```python
from bear import BEAR

model = BEAR("bear2s.pt")
result = model.predict("assets/white.jpg", conf=0.50, device="cpu")[0]
bears = [d for d in result["detections"] if d["name"] == "bear"]
for detection in bears:
    print(f"{detection['name']} {detection['score']:.1%}")
count = len(bears)
print(f"Polar bears: {count}")

for frame in model.track("video.mp4", tracker="bear", stream=True, save=True):
    print(frame["frame"], [d["track_id"] for d in frame["detections"]])
```

```python
from bear import BEAR

best = BEAR("bear2s.pt").train(data="data.yaml", recipe="auto", batch=16, device=0)
detector = BEAR(best)
detector.predict("test.jpg", save=True)
detector.export(format="onnx")
```

[Adaptive fine-tuning](docs/getting-started/ADAPTIVE.md) selects rates and augmentation from the training split and returns the best validation checkpoint. Training supports YOLO detection YAML and COCO 2017 directories on CUDA. Prediction and tracking also run on CPU. [Dataset layout, output formats and deployment](docs/guides/BEAR.md) · [Documentation](docs/README.md)

## License and acknowledgments

BEAR’s original code and explicitly designated BEAR-owned model materials are [free for non-commercial use](LICENSE.md). Internal production, commercial products and services require a [separate signed commercial license](COMMERCIAL.md). Third-party components and previous releases retain their own terms.

We thank the teams behind DEIMv2, DEIM, D-FINE, RT-DETR, DINOv3, TinyFormer, ViT and ConvNeXt. BEAR incorporates upstream implementations. [Third-party notices](THIRD_PARTY.md) · [Source and weight provenance](licenses/PROVENANCE.md)
