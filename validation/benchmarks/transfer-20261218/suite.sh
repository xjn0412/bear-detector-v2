#!/usr/bin/env bash
# One worker per GPU. Directory creation assigns each job to a single worker.
set -eu
gpu=$1
mkdir -p claimed-p10 models-p10 logs-p10 results-p10
for task in cr7 ksdd2 neu pcb pills bccd penn aquarium gc10 wildlife smoke pothole maritime raccoon; do
    for model in bear2l bear2s h2detrx rtdetrv4x yolo26x h2detrl rtdetrv4l bear2t h2detrm rtdetrv4m yolo26l h2detrs rtdetrv4s yolo26m yolo26s; do
        key=$model-$task
        if [ -f "results-p10/$key.json" ] || ! mkdir "claimed-p10/$key" 2>/dev/null; then continue; fi
        echo "$(date -u) starting $key on $gpu"
        bash run.sh "$gpu" fit.py "$model" "$task" >"logs-p10/$key.log" 2>&1 || { echo "fit failed $key"; exit 1; }
        bash run.sh "$gpu" score.py "$model" "$task" >"logs-p10/$key.score" 2>&1 || { echo "score failed $key"; exit 1; }
        echo "$(date -u) scored $key"
    done
done
