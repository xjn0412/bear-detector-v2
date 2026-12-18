#!/usr/bin/env bash
set -eu
gpu=$1
shift
# The original comparison image predates the L architecture.
mounts=()
if [[ "${2-}" == bear2l ]]; then
  root=$(cd "$(dirname "$0")/../../.." && pwd)
  test -f "$root/large_backbone.py" && test -f bear2l.pt || {
    echo 'Run fetch.py inside the current BEAR v2 benchmark directory first.' >&2
    exit 1
  }
  mounts=(-v "$root:/opt/bear:ro")
fi
docker run --rm --network none --shm-size 8g --gpus device="$gpu" \
  -e PYTHONPATH=/opt/bear:/opt/bear/tools -e OMP_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1 \
  "${mounts[@]}" -v "$PWD":/workspace bear-detector-v2:db8a31d python -u "$@"
