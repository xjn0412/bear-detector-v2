# Run BEAR v2 in Docker

[Quick start](../../README.md) · [CLI and Python](../guides/BEAR.md) · [Model files](https://github.com/xjn0412/bear-detector-v2/releases)

The Linux x86-64 image includes the T, S and L FP16 checkpoints in `/opt/bear/weights`, PyTorch with CUDA 12.8 or 13, the built-in BEAR tracker and ONNX export. The publisher verifies all three SHA-256 hashes and runs detection on a sample image with networking disabled before pushing the image. The model licenses and notices are in `/opt/bear`. The published v2.2.0 image retains its [original terms](../../licenses/PROVENANCE.md). New source builds include the [BEAR license](../../LICENSE.md), [commercial licensing information](../../COMMERCIAL.md) and [third-party notices](../../THIRD_PARTY.md).

## Custom fine-tuning

See [adaptive training](ADAPTIVE.md) for the v2.5.0 recipe, dataset mounts, overrides and checkpoint selection.

## Pull and predict

Use `v2.5.0` for CUDA 13 or `v2.5.0-cu128` for CUDA 12.8. Both support adaptive training with T, S or L. Omit `lr0` and `lr` for automatic linear scaling above the reference global batch of 16 for T/S or 8 for L. The earlier `cu130` and `latest` images bundle T and S only. No weight download or mount is required after pulling the image.

```bash
IMAGE=ghcr.io/xjn0412/bear-detector-v2:v2.5.0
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
  bear train model=bear2s.pt data=data.yaml device=0 recipe=auto batch=16

docker run --rm --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear export model=bear2s.pt format=onnx
```

Keep the dataset YAML and its referenced paths accessible inside the mount. The image resolves the bundled models from `/opt/bear/weights`. A file in the working directory named `bear2t.pt`, `bear2s.pt` or `bear2l.pt` takes precedence and must pass the official checksum check.

To pin a [v2.5.0 build](https://github.com/xjn0412/bear-detector-v2/actions/runs/50854004985), use its digest as the image name.

| CUDA | Image by digest |
|---|---|
| 12.8 | `ghcr.io/xjn0412/bear-detector-v2@sha256:c3d222c5d220c94089e96faf1433bab7a47f80fe8ec83d741956775cb6e6263d` |
| 13.0 | `ghcr.io/xjn0412/bear-detector-v2@sha256:fc69ce3f1821db82012dd82e9538b86cf1557441ca22d1a2308246c4e18bdf12` |

## Offline multi-GPU training

Run from a directory that contains `data.yaml`, the images and the labels. This example uses four local GPUs. It keeps logs and weights under the host user’s ownership.

```bash
IMAGE=ghcr.io/xjn0412/bear-detector-v2:v2.5.0-cu128
docker pull "$IMAGE"
docker run --rm --network none --gpus all --shm-size=16g \
  --user "$(id -u):$(id -g)" -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0,1,2,3 batch=48 recipe=tuned check=true
```

Remove `check=true` to start training. The check prepares a fresh run and tests an NCCL reduction across the selected GPUs. The launcher uses IPv4 loopback within the container. No host networking or Docker socket mount is required. Set a smaller global batch if memory is limited.

## Build from source

From the project root, use Python 3.10+ and Docker BuildKit. The build below uses the same features as the published v2.5.0 image.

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
