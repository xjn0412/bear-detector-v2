# BEAR v2 Docker image

The CUDA image includes the two FP16 checkpoints, all four tracking backends, PyTorch, torchvision, OpenCV, ONNX Runtime and TensorRT 10.13.3.9.post1. The weights are verified at build time. Runtime requires no network access or GitHub credentials. Keep the image private and observe the [license](../../LICENSE.md) and [third-party terms](../../THIRD_PARTY.md).

## Build from the repository root

Use Linux x86-64 with Docker BuildKit. The download step needs Python 3.10+, Git and read access to the weight branches. It uses only the Python standard library. The repository's existing Dockerfile and publishing workflow are separate from this local build.

```bash
python3 -m bear download model=bear2t.pt output=weights/release
python3 -m bear download model=bear2s.pt output=weights/release
docker build -f Dockerfile.v2 -t bear-detector-v2:cu130 .
```

Use `--build-arg WITH_TRACKING=0` to build with only the built-in BEAR tracker. Use `--build-arg WITH_TENSORRT=0` to omit the optional engine builder. CUDA inference and training require an NVIDIA driver compatible with CUDA 13 and NVIDIA Container Toolkit. To test on CPU, omit `--gpus all` and use `device=cpu`.

## Run

The image starts in `/workspace`. Mount a working directory there so predictions, training checkpoints and exports persist on the host.

```bash
docker run --rm --network none --gpus all -v "$PWD:/workspace" bear-detector-v2:cu130 \
  bear predict model=bear2s.pt source=/opt/bear/assets/bear-input.jpg half=true

docker run --rm --network none --gpus all -v "$PWD:/workspace" bear-detector-v2:cu130 \
  bear track model=bear2t.pt source=video.mp4 tracker=ultralytics-tracker

docker run --rm --gpus all --shm-size=8g -v "$PWD:/workspace" bear-detector-v2:cu130 \
  bear train model=bear2s.pt data=data.yaml device=0 epochs=30 batch=8

docker run --rm --gpus all -v "$PWD:/workspace" bear-detector-v2:cu130 \
  bear export model=bear2s.pt format=engine
```

Use a dataset YAML with paths visible inside the container. When moving the image to another Linux x86-64 host, save and load it with Docker.

```bash
docker save bear-detector-v2:cu130 | gzip -1 > bear-v2-cu130.tar.gz
docker load -i bear-v2-cu130.tar.gz
```
