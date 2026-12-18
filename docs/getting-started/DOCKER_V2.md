# Run BEAR v2 in Docker

[Quick start](../../README.md) · [CLI and Python](../guides/BEAR.md) · [Model files](https://github.com/xjn0412/bear-detector-v2/releases/tag/v2.1.0)

The Linux x86-64 image includes both FP16 checkpoints, PyTorch with CUDA 13, the built-in BEAR tracker and ONNX export. The publisher verifies both SHA-256 hashes and runs detection on a sample image with networking disabled before pushing the image. The model licenses and notices are in `/opt/bear`. See [non-commercial terms](../../LICENSE.md) and [third-party licenses](../../THIRD_PARTY.md).

## Pull and predict

```bash
IMAGE=ghcr.io/xjn0412/bear-detector-v2:cu130
docker pull "$IMAGE"
docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=bear2s.pt source=/opt/bear/assets/bear-input.jpg half=true
```

Mount your working directory at `/workspace` to keep predictions, training checkpoints and exports on the host. The first command below runs on the CPU. GPU use requires NVIDIA Container Toolkit and a CUDA 13 compatible driver.

```bash
docker run --rm --network none -v "$PWD:/workspace" "$IMAGE" \
  bear predict model=bear2t.pt source=/opt/bear/assets/bear-input.jpg device=cpu

docker run --rm --network none --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear track model=bear2t.pt source=video.mp4 tracker=bear

docker run --rm --gpus all --shm-size=8g -v "$PWD:/workspace" "$IMAGE" \
  bear train model=bear2s.pt data=data.yaml device=0 epochs=30 batch=8

docker run --rm --gpus all -v "$PWD:/workspace" "$IMAGE" \
  bear export model=bear2s.pt format=onnx
```

Keep the dataset YAML and its referenced paths accessible inside the mount. The image resolves the bundled models from `/opt/bear/weights`. A file in the working directory named `bear2t.pt` or `bear2s.pt` takes precedence and must pass the official checksum check.

## Build from source

From the project root, use Python 3.10+ and Docker BuildKit. The build below adds L to the original T and S image.

```bash
python3 -m bear download model=bear2t.pt output=weights/release
python3 -m bear download model=bear2s.pt output=weights/release
python3 -m bear download model=bear2l.pt output=weights/release
docker build -f Dockerfile.v2 --build-arg WITH_TRACKING=0 --build-arg WITH_TENSORRT=0 \
  -t bear-detector-v2:cu130 .
```

The default local build below includes Ultralytics Tracker, ByteTrack, BoT-SORT and TensorRT. Review their respective terms before using or redistributing them. The [benchmark](../../validation/benchmarks/transfer-20261218/README.md) uses a local build with the tracking extra to run YOLO26.

```bash
docker build -f Dockerfile.v2 -t bear-detector-v2:full .
docker run --rm --gpus all -v "$PWD:/workspace" bear-detector-v2:full \
  bear export model=bear2s.pt format=engine
```
