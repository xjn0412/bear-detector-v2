# BEAR v2, YOLO26 and RT-DETRv4 at 640 × 640

[Front page](../../../README.md) · [Throughput CSV](throughput.csv) · [Measurements](measurements.json)

## Transfer results

[Summary CSV](summary.csv) · [All 132 scores](scores.csv) · [Epoch logs](epochs.csv)

We trained 11 models on 12 datasets for **132 independent runs** and **3,623 epochs**. Each run lasted 11–68 epochs. We stopped after 10 consecutive epochs without a higher validation AP and scored the best checkpoint on held-out images.

The 44 new runs took 1,204 epochs. The [original eight-dataset benchmark](https://github.com/xjn0412/bear-detector-v2/tree/c7392e0c0916b9360076d5d27a944496bf9c34bd/validation/benchmarks/transfer-20261218) contributed 88 unchanged results and the same COCO throughput measurements. The accuracy tables are ordered by 12-dataset AP. The inference table groups models by family.

**12-set AP** is the unweighted mean of box mAP50–95 across all datasets. **4-set AP** averages the four additions below. **Industrial AP** averages NEU-DET, PCB and GC10-DET. AP50 averages all 12 datasets. Every score is on a 0–100 scale. Bold marks the best value in each column.

| Model | 12-set AP ↑ | 4-set AP ↑ | Industrial AP ↑ | AP50 ↑ | FP16 ms ↓ | FP16 img/s ↑ |
|---|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | **64.29** | **62.72** | **39.76** | **88.32** | 27.71 | 48.8 |
| BEAR v2 S | 63.06 | 61.18 | 39.66 | 87.31 | 28.02 | 171.2 |
| BEAR v2 T | 60.73 | 59.57 | 35.79 | 83.95 | 19.13 | 421.9 |
| RT-DETRv4-X | 59.80 | 58.21 | 39.10 | 82.42 | 25.72 | 228.8 |
| RT-DETRv4-L | 59.14 | 55.22 | 36.68 | 83.05 | 21.85 | 370.8 |
| RT-DETRv4-M | 57.78 | 54.70 | 35.15 | 82.52 | 18.02 | 382.8 |
| RT-DETRv4-S | 56.95 | 53.26 | 32.63 | 80.29 | 14.68 | 628.9 |
| YOLO26l | 54.53 | 48.85 | 36.44 | 82.22 | 13.60 | 496.4 |
| YOLO26x | 54.42 | 48.38 | 35.15 | 83.45 | 13.66 | 267.0 |
| YOLO26m | 54.37 | 49.11 | 33.85 | 82.54 | 9.82 | 598.8 |
| YOLO26s | 54.00 | 49.24 | 32.69 | 81.65 | **9.52** | **1328.0** |

![Mean AP and FP16 throughput](tradeoff.svg)

### Four additional ODinW datasets

| Model | Pothole | Aerial Maritime Drone | Raccoon | Wildfire Smoke | 4-set AP ↑ |
|---|---:|---:|---:|---:|---:|
| BEAR v2 L | **63.50** | **46.01** | 82.24 | 59.15 | **62.72** |
| BEAR v2 S | 59.96 | 43.44 | **82.60** | 58.72 | 61.18 |
| BEAR v2 T | 53.47 | 42.85 | 81.12 | **60.86** | 59.57 |
| RT-DETRv4-X | 55.75 | 40.55 | 80.07 | 56.49 | 58.21 |
| RT-DETRv4-L | 54.18 | 43.50 | 70.83 | 52.38 | 55.22 |
| RT-DETRv4-M | 56.76 | 38.77 | 67.95 | 55.32 | 54.70 |
| RT-DETRv4-S | 54.76 | 35.72 | 66.42 | 56.12 | 53.26 |
| YOLO26l | 50.26 | 34.14 | 58.75 | 52.27 | 48.85 |
| YOLO26x | 47.61 | 40.90 | 52.34 | 52.67 | 48.38 |
| YOLO26m | 46.58 | 39.16 | 59.24 | 51.48 | 49.11 |
| YOLO26s | 45.61 | 40.34 | 55.91 | 55.12 | 49.24 |

### Original eight datasets

| Model | NEU-DET | PCB | GC10-DET | Aquarium | Wildlife | BCCD | Pills | Penn–Fudan | 8-set AP ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BEAR v2 L | 40.70 | 40.77 | 37.81 | **61.82** | **90.08** | **64.30** | **93.91** | 91.24 | **65.08** |
| BEAR v2 S | 40.26 | 39.32 | 39.39 | 55.24 | 89.16 | 63.92 | 93.77 | 90.96 | 64.00 |
| BEAR v2 T | **41.30** | 29.64 | 36.44 | 49.83 | 87.40 | 63.09 | 93.01 | 89.80 | 61.31 |
| RT-DETRv4-X | 40.00 | 37.23 | **40.07** | 51.29 | 88.03 | 45.48 | 92.48 | 90.13 | 60.59 |
| RT-DETRv4-L | 39.04 | 35.62 | 35.37 | 49.80 | 87.87 | 56.97 | 92.40 | **91.74** | 61.10 |
| RT-DETRv4-M | 41.22 | 29.48 | 34.75 | 49.65 | 86.10 | 56.93 | 90.63 | 85.81 | 59.32 |
| RT-DETRv4-S | 37.71 | 21.69 | 38.48 | 48.41 | 85.57 | 58.67 | 90.32 | 89.48 | 58.79 |
| YOLO26l | 34.44 | **41.10** | 33.78 | 47.44 | 76.49 | 60.53 | 87.59 | 77.53 | 57.36 |
| YOLO26x | 32.57 | 40.48 | 32.39 | 49.35 | 81.00 | 58.66 | 86.33 | 78.74 | 57.44 |
| YOLO26m | 33.59 | 38.80 | 29.15 | 47.51 | 78.76 | 60.35 | 86.96 | 80.83 | 56.99 |
| YOLO26s | 33.16 | 31.13 | 33.77 | 45.98 | 79.62 | 57.98 | 87.06 | 82.35 | 56.38 |

## RTX 4090 inference

| Model | FP16 ms ↓ | FP16 img/s ↑ | FP32 ms ↓ | FP32 img/s ↑ |
|---|---:|---:|---:|---:|
| BEAR v2 T | 19.13 | 421.9 | 16.32 | 220.6 |
| BEAR v2 S | 28.02 | 171.2 | 24.42 | 100.3 |
| BEAR v2 L | 27.71 | 48.8 | 44.88 | 24.8 |
| YOLO26s | **9.52** | **1328.0** | **7.89** | **815.5** |
| YOLO26m | 9.82 | 598.8 | 8.71 | 327.7 |
| YOLO26l | 13.60 | 496.4 | 12.46 | 270.1 |
| YOLO26x | 13.66 | 267.0 | 12.22 | 139.9 |
| RT-DETRv4-S | 14.68 | 628.9 | 11.76 | 504.9 |
| RT-DETRv4-M | 18.02 | 382.8 | 14.98 | 286.4 |
| RT-DETRv4-L | 21.85 | 370.8 | 17.49 | 219.0 |
| RT-DETRv4-X | 25.72 | 228.8 | 20.28 | 128.5 |

[speed.py](speed.py) times the original COCO models one at a time on the same RTX 4090. CUDA events surround native PyTorch evaluation forwards on preallocated GPU tensors. Each batch size has 25 warmups and five blocks of 40 forwards. **Latency** is the median block time at batch 1 divided by 40. **Throughput** is 16,000 divided by the median batch-16 latency in milliseconds.

The FP16 column uses network-wide PyTorch CUDA autocast. The score tensors are FP16 and box outputs from the transformer detectors are FP32. Outputs were checked for finite values. PyTorch chooses precision per operation. This timing mode differs from the checked BEAR CLI path, which keeps the full decoder in FP32. The FP32 column uses FP32 inputs and parameters with TF32 enabled. Both load the same weights, including BEAR's FP16 releases.

Timings include native model heads and exclude file I/O, preprocessing, host transfers, external decoding, NMS, tracking and rendering. There is no model fusion, TensorRT, compilation or CUDA graph capture. Other GPUs on the host ran training jobs during part of the measurements. A speed result alone does not establish numerical parity or accuracy in that precision.

## What the evaluation covers

| Dataset | Task | Classes | Train | Val | Held out | Evaluation boxes | Split |
|---|---|---:|---:|---:|---:|---:|---|
| [NEU-DET](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) | Steel surface defects | 6 | 1,223 | 216 | 360 | 854 | Class-stratified inner split, original validation held out |
| [PCB](https://www.kaggle.com/datasets/akhatova/pcb-defects) | Circuit board defects | 6 | 452 | 60 | 181 | 915 | Validate on design 08, hold out 06, 09 and 11 |
| [BCCD](https://github.com/Shenggan/BCCD_Dataset/tree/d272fb14cdff6e473fafeeeba32aba5f560e9e43) | Blood cells | 3 | 205 | 87 | 72 | 945 | Original train, validation and test |
| [Medical Pills](https://docs.ultralytics.com/datasets/detect/medical-pills/) | Pill detection | 1 | 336 | 59 | 112 | 890 | Split training by hash, original validation held out |
| [Penn–Fudan](https://www.cis.upenn.edu/~jshi/ped_html/) | Pedestrians | 1 | 82 | 14 | 74 | 160 | Train and validate on Penn, evaluate on Fudan |
| [GC10-DET](https://www.kaggle.com/datasets/alex000kim/gc10det) | Metal surface defects | 10 | 1,845 | 224 | 224 | 353 | Stratified by the set of defect classes |
| [Aquarium](https://huggingface.co/GLIPModel/GLIP/tree/main/odinw_35) | Aquatic animals | 7 | 448 | 127 | 63 | 582 | ODinW train, validation and test |
| [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife/) | Wildlife | 4 | 1,027 | 220 | 216 | 369 | Source train, validation and test |
| [Pothole](https://huggingface.co/GLIPModel/GLIP/blob/main/odinw_35/pothole.zip) | Road damage | 1 | 465 | 133 | 67 | 153 | ODinW raw images |
| [Aerial Maritime Drone](https://huggingface.co/GLIPModel/GLIP/blob/main/odinw_35/AerialMaritimeDrone.zip) | Maritime objects | 5 | 371 | 105 | 32 | 98 | ODinW tiles, disjoint parent photos |
| [Raccoon](https://huggingface.co/GLIPModel/GLIP/blob/main/odinw_35/Raccoon.zip) | Wildlife | 1 | 150 | 29 | 17 | 20 | ODinW v2 raw images |
| [Wildfire Smoke](https://huggingface.co/GLIPModel/GLIP/blob/main/odinw_35/WildfireSmoke.zip) | Smoke plumes | 1 | 516 | 147 | 74 | 74 | ODinW raw images |

The four additions use the published train, valid and test partitions in [Object Detection in the Wild](https://github.com/microsoft/GLIP/tree/main/odinw). The loader reads the COCO annotations without the background category. It retained all 2,106 images, removed one invalid Pothole box and found no duplicate decoded images within any of the four datasets. The 508 maritime tiles come from 52 training, 15 validation and 7 test photos. No source photo appears in more than one split. The small numbers of independent test scenes in Maritime and Raccoon limit how well their results generalize.

The archives credit Atikur Rahman Chitholian for Pothole (ODbL 1.0), Jacob Solawetz for Aerial Maritime Drone (tiled edition, MIT), Dat Tran for Raccoon (MIT) and AI for Mankind for Wildfire Smoke (CC BY-NC-SA 4.0). The download script verifies the archive hashes. Consult the terms in each archive before use.

The PCB and Penn–Fudan splits measure generalization across board designs and capture sites. They are specific to this experiment. PCB uses the original image folder and excludes rotated copies. Penn–Fudan includes the 78 additional objects in the archive's annotation update, for 423 total boxes. Medical Pills includes related video frames. Exact image checks cannot rule out visually similar frames across its published split.

[prepare.py](prepare.py) checks decoded pixel hashes within each dataset, gives held-out images priority, clips boxes to the image, and removes nonpositive and repeated boxes. This removed one duplicate training image and three duplicate boxes from NEU-DET, and two invalid boxes from BCCD. One NEU-DET XML file was in the other split's directory. Matching its unique stem preserved the original image assignment. No evaluation image was discarded. Dataset archives and normalized manifests have SHA-256 entries in [measurements.json](measurements.json). Images and upstream checkpoints stay with their respective providers.

[split.py](split.py) reserves 15% of the training pool for validation on Medical Pills and Penn–Fudan. NEU-DET reserves 15% per defect folder. Rows are ordered by a seeded hash for these inner splits. Each validation set has all classes and no image overlap with the training or final evaluation set.

[additional.py](additional.py) prepares three tasks from [BEAR v1](https://github.com/xjn0412/bear-detector). Aquarium excludes two zero-area annotations. African Wildlife keeps its four original classes. GC10-DET uses one image per annotated stem, merges `10_yaozhed` into `10_yaozhe` and excludes `img_02_425616500_00770.jpg` because one label is only `d`. Each group of images with the same class set is sorted by a seeded hash. Approximately 10% goes to evaluation, 10% to validation and the remainder to training. This is an internal split. Different splits, preprocessing and stopping rules limit comparisons with earlier reports.

[verify_splits.py](verify_splits.py) checks all 12 manifest hashes, image dimensions, decoded pixel hashes, box bounds, class coverage and split disjointness before training. Exact duplicate checks apply within each dataset.

## Training and evaluation

- **Initialization.** BEAR starts from the FP16 releases of T (epoch 131), S (epoch 90) and L (epoch 51, EMA 0.9996). The other checkpoints come from [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) and [RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292). [models.py](models.py) uses matching pretrained YOLO parameters and resets DETR class heads and denoising class embeddings. RT-DETRv4 uses its COCO student without a teacher during transfer. Each family keeps its native detection loss.
- **Sampling.** Seed 42, identical image order and horizontal flips with probability 0.5, OpenCV bilinear resize to 640 × 640, RGB scaled to [0, 1] and BEAR's input normalization. No mosaic, test-time augmentation or multi-scale inference. All models receive the same number of updates per epoch on each dataset. Total updates depend on validation progress. Batch 8 with the final incomplete training batch dropped. All evaluation images are retained.
- **Optimization.** [fit.py](fit.py) uses FP32 parameters, TF32 enabled, AdamW, a peak learning rate of 0.00005 for the backbone and 0.00025 elsewhere, weight decay 0.0001 and gradient norm clipping at 1. Linear warmup lasts two epochs or 250 updates, whichever is shorter. Cosine decay reaches 10% of the peak at epoch 100 and stays there if training continues. Each run uses one GPU. There is no EMA. Training uses BF16 autocast for YOLO and for the BEAR and RT-DETRv4 feature extractors, with FP32 transformer decoders.
- **Early stopping.** After every epoch, faster-coco-eval 1.8.1 measures validation box AP50–95. A strictly higher unrounded score saves a new best checkpoint and resets patience. Ties count as misses. Training stops after ten consecutive misses with no fixed epoch limit. [epochs.csv](epochs.csv) records training loss, validation AP, the running best epoch and elapsed seconds. BEAR S on NEU-DET paused during epoch 4 for the isolated FP16 sweep, so its duration includes the pause. The best checkpoint alone supplies the final held-out score.
- **Scoring.** [score.py](score.py) runs pycocotools COCOeval with original image sizes, 10 IoU thresholds from 0.50 through 0.95 and standard maxDets of 100. It keeps up to 300 candidates per image before COCO evaluation. BEAR and RT-DETRv4 use top-scoring query and class pairs. YOLO26 uses the default dense predictions in the pinned package and class-aware NMS at IoU 0.70. Every row uses the same evaluator. All held-out AP measurements use FP32 with TF32 enabled. The scoring script records AP50 and AP75 separately.
- **Scope.** This is one run per model and dataset. Different pretrained backbones, class heads and convergence rates can affect a short comparison. Different patience or a model-specific recipe may change the ranking. Small differences have no uncertainty estimate. COCO release AP and older transfer benchmarks are separate experiments.

## Reproduction

The runs used an RTX 4090 with driver 580.65.06, Python 3.12.16, PyTorch 2.12.0+cu130, torchvision 0.27.0+cu130, Ultralytics headless 8.4.245, NumPy 2.5.5, SciPy 1.18.1, OpenCV headless 4.14.0.94 and pycocotools 2.0.11. GPU kernels and dependency revisions may cause differences on reruns.

Build the full local [BEAR image](../../../docs/getting-started/DOCKER_V2.md) with `WITH_TRACKING=1` at [the tested revision](https://github.com/xjn0412/bear-detector-v2/commit/db8a31dc11cbfdc0abdebdc6e190b273690502d6) and tag it `bear-detector-v2:db8a31d`. Run the following from the benchmark directory in the current repository. For L, [run.sh](run.sh) mounts the current source over the original container code and uses the verified release file from [v2.2.0](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.2.0). The original image supplies the same dependencies for all 11 models. L uses ViT activation checkpointing during training and keeps the convolution memory layout from its COCO run. The host download step uses Python 3.11+, Git and curl. Review the upstream terms before downloading. The container itself runs offline.

```bash
set -e
python3 fetch.py
mkdir -p results results-p10 logs-p10 models-p10
bash run.sh 0 prepare.py
bash run.sh 0 split.py
bash run.sh 0 additional.py
bash run.sh 0 verify_splits.py
for model in bear2t bear2s bear2l yolo26s yolo26m yolo26l yolo26x rtdetrv4s rtdetrv4m rtdetrv4l rtdetrv4x; do
  bash run.sh 0 speed.py "$model" fp32
  bash run.sh 0 speed.py "$model" fp16
  for task in neu pcb bccd pills penn aquarium gc10 wildlife smoke pothole maritime raccoon; do
    bash run.sh 0 fit.py "$model" "$task"
    bash run.sh 0 score.py "$model" "$task"
  done
done
bash run.sh 0 report.py --results results-p10
bash run.sh 0 chart.py
```

Each run writes per-epoch validation AP to `logs-p10` and replaces the local best checkpoint only on improvement. To run the fine-tunes in parallel, complete data preparation and the speed tests, then run [suite.sh](suite.sh) in place of the nested training loop. Start one worker per GPU, for example `bash suite.sh 0`. Workers claim jobs through directories in `claimed-p10`. An interrupted job can be retried from its COCO checkpoint by removing only that job's empty claim directory after the worker has exited.

Run `python3 report.py --speed-only` for the recorded speed table. Use `python3 report.py` to verify the stopping rule and rebuild the complete results.
