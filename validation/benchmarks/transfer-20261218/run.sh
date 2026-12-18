#!/usr/bin/env bash
set -eu
gpu=$1
shift
docker run --rm --network none --shm-size 8g --gpus device="$gpu" \
  -e PYTHONPATH=/opt/bear:/opt/bear/tools -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD":/workspace bear-detector-v2:db8a31d python -u "$@"
