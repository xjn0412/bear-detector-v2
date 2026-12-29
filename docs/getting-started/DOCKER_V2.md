# Run BEAR v2 in Docker

[Quick start](../../README.md) · [CLI and Python](../guides/BEAR.md) · [Model files](https://github.com/xjn0412/bear-detector-v2/releases)

The Linux x86-64 image includes the T, S and L FP16 checkpoints in `/opt/bear/weights`, PyTorch with CUDA 12.8 or 13, the built-in BEAR tracker and ONNX export. The publisher verifies all three SHA-256 hashes and runs detection on a sample image with networking disabled before pushing the image. The model licenses and notices are in `/opt/bear`. The published v2.2.0 image retains its [original terms](../../licenses/PROVENANCE.md). New source builds include the [BEAR license](../../LICENSE.md), [commercial licensing information](../../COMMERCIAL.md) and [third-party notices](../../THIRD_PARTY.md).

## Custom fine-tuning

See [adaptive training](ADAPTIVE.md) for the v2.7.2 transfer and COCO recipes, dataset mounts, learning rates and checkpoint selection. Both recipes skip invalid samples in training and validation by default. Set `ignore_invalid=false` to stop on the first error.

## Pull and predict

Version 2.7.2 uses square-root scaling up to and including global batch 64 and linear scaling above 64 for transfer and COCO. Validation still reports precision and recall at maximum mean F1. Resumed runs keep their saved training settings. See the [metric definitions](ADAPTIVE.md#precision-and-recall-at-maximum-mean-f1).

Use `v2.7.2` for CUDA 13 or `v2.7.2-cu128` for CUDA 12.8. Both support adaptive training with T, S or L. Omit `lr0` and `lr` for automatic scaling by parameter group and effective batch size. The earlier `cu130` and `latest` images bundle T and S only. No weight download or mount is required after pulling the image.

```bash
IMAGE=ghcr.io/xjn0412/bear-detector-v2:v2.7.2
docker pull "$IMAGE"
docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=bear2l.pt source=/opt/bear/assets/bear-input.jpg half=true
```

Mount your working directory at `/workspace` to keep predictions, training checkpoints and exports on the host. The first command below runs on the CPU. GPU use requires NVIDIA Container Toolkit and a driver compatible with the selected CUDA variant.

```bash
docker run --rm --network none -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=bear2t.pt source=/opt/bear/assets/bear-input.jpg device=cpu

docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear track model=bear2t.pt source=video.mp4 tracker=bear

docker run --rm --gpus all --shm-size=8g -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0 recipe=auto

docker run --rm --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear export model=bear2s.pt format=onnx
```

Keep the dataset YAML and its referenced paths accessible inside the mount. The image resolves the bundled models from `/opt/bear/weights`. A file in the working directory named `bear2t.pt`, `bear2s.pt` or `bear2l.pt` takes precedence and must pass the official checksum check.

To reproduce the earlier [v2.7.0 build](https://github.com/xjn0412/bear-detector-v2/actions/runs/51970050374), use the matching manifest digest below. Both tags were built from [the same source commit](https://github.com/xjn0412/bear-detector-v2/commit/6e056f2fd5ce792280611709ff2fa57b62cefbd0).

| CUDA | Image by digest |
|---|---|
| 12.8 | `ghcr.io/xjn0412/bear-detector-v2@sha256:9536851651b002bd58beb1bd2121e316d3a510c14eca91f38c64cb9201c20ac8` |
| 13.0 | `ghcr.io/xjn0412/bear-detector-v2@sha256:c4acad499b09d59c0f1db6a21b7aad6cedcaf926b551d44bd5012fd5c15ad7a8` |

To reproduce the earlier [v2.6.1 build](https://github.com/xjn0412/bear-detector-v2/actions/runs/51527096796), use its digest as the image name.

| CUDA | Image by digest |
|---|---|
| 12.8 | `ghcr.io/xjn0412/bear-detector-v2@sha256:7e8d15ff4d1ecb230abbacb14679435b61527301de6a7a6d63cc57a6507b5d4a` |
| 13.0 | `ghcr.io/xjn0412/bear-detector-v2@sha256:11ab222ca420f7ba10be168236c203f65dd97fee91fb1f82242dcfa29b1e2b00` |

To reproduce the previous [v2.6.0 build](https://github.com/xjn0412/bear-detector-v2/actions/runs/51350333560), use one of the earlier digests below.

| CUDA | Image by digest |
|---|---|
| 12.8 | `ghcr.io/xjn0412/bear-detector-v2@sha256:f61d49dd1fa15eedb5e456215dccc2772e12da41ff83085782628d97573a5548` |
| 13.0 | `ghcr.io/xjn0412/bear-detector-v2@sha256:1da3b819c75cd6068008282c923eec228a83f86b293a74b767d5c0537e201641` |

## Offline multi-GPU training

Run from a directory that contains `data.yaml`, the images and the labels. This example uses four local GPUs. It keeps logs and weights under the host user’s ownership.

```bash
IMAGE=ghcr.io/xjn0412/bear-detector-v2:v2.7.2-cu128
docker pull "$IMAGE"
docker run --rm --network none --gpus all --shm-size=16g \
  --user "$(id -u):$(id -g)" -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0,1,2,3 batch=48 recipe=transfer ignore_invalid=true check=true
```

Remove `check=true` to start training. The check prepares a fresh run and tests an NCCL reduction across the selected GPUs. The launcher uses IPv4 loopback within the container. No host networking or Docker socket mount is required. Leave `accumulate` unset for a [startup GPU memory probe](ADAPTIVE.md#physical-batch). A manual value skips the probe and fixes the split while keeping the effective batch unchanged. For example, `batch=48 accumulate=2` on four GPUs gives each GPU six images per forward pass.

## Build from source

From the project root, use Python 3.10+ and Docker BuildKit. The build below uses the same features as the published v2.7.2 image.

```bash
python3 -m bear download model=bear2t.pt output=weights/release
python3 -m bear download model=bear2s.pt output=weights/release
python3 -m bear download model=bear2l.pt output=weights/release
docker build -f Dockerfile.v2 --build-arg WITH_TRACKING=0 --build-arg WITH_TENSORRT=0 \
  -t bear-detector-v2:cu130 .
```

Local builds default to the built-in tracker. The opt-in build below includes Ultralytics Tracker, ByteTrack, BoT-SORT and TensorRT. Review their respective terms before using or redistributing them. The [benchmark](../../validation/benchmarks/transfer-20261218/README.md) uses a local build with the tracking extra to run YOLO26.

```bash
docker build -f Dockerfile.v2 --build-arg WITH_TRACKING=1 -t bear-detector-v2:full .
docker run --rm --gpus all -v "$PWD:/workspace" bear-detector-v2:full \
  bear export model=bear2s.pt format=engine
```
