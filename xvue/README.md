# XVue object detection with BEAR v2

The Linux amd64 image includes CUDA 12.4, PyTorch 2.6.0, torchvision 0.21.0, BEAR v2.5.0 and the T, S and L weights. It reads one job from the CONFIGJSON environment variable and exits when the job finishes. Use only trusted checkpoints. The [model license](../LICENSE.md) and [third-party notices](../THIRD_PARTY.md) apply.

## Previous offline Docker image

The v2.5.0 archive below uses fixed-threshold reporting. Build this branch for the new maximum mean F1 reports.

Sign in to GitHub to download [bear-xvue-v2.5.0-cu124.tar.gz](https://github.com/xjn0412/bear-detector-v2/actions/runs/50854471432/artifacts/17460959739) (4.12 GB). The [build artifact](https://github.com/xjn0412/bear-detector-v2/actions/runs/50854471432) expires on 20 January 2027 at 17:17 UTC. Verify the file before loading it.

```bash
echo '3514380b2464b3d40286107c935fe56afe7c690f87739ffdeb699f1143acbb2f  bear-xvue-v2.5.0-cu124.tar.gz' | sha256sum -c -
docker load -i bear-xvue-v2.5.0-cu124.tar.gz
```

## Train

Put your COCO files under datasets/374 with train/, val/ and optionally test/ beside train.json, val.json and test.json. Class IDs must start at zero, be contiguous and have identical names across splits. Crowd annotations are skipped. File names are relative to each split. Use a fresh writable output directory for each job.

```bash
IMAGE=bear-xvue:v2.5.0-cu124
mkdir -p pretrained run1
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/datasets:/data/datasets:ro" \
  -v "$PWD/pretrained:/data/pretrained:ro" \
  -v "$PWD/run1:/data/models/download" \
  -e CONFIGJSON='{"flag":"OBJ","mode":"train","model":"bear2s.pt","dataset":"374","epochs":80,"batch_size":16,"device":1,"test":false}' \
  "$IMAGE"
```

Choose bear2t.pt, bear2s.pt or bear2l.pt. A mounted official FP16 checkpoint with the same name takes precedence and must pass its checksum. An empty mount uses bundled weights. Training needs CUDA. Set device to the number of visible GPUs to use, starting at logical GPU 0. The global batch must divide evenly across GPUs and fit the training split. The adaptive recipe uses a patience of 20 epochs unless overridden.

The output includes inference.pt, config.yml, classes.json, modelconfig.json, recipe.json, warmup.jpg, results.csv, metrics.jsonl, loss and validation curves, and logs/run.log. Keep them together. The default ONNX export uses BEAR inputs images (1×3×640×640) and orig_target_sizes (1×2, width then height), with labels, boxes and scores as outputs. Set export_onnx to false to skip it.

## Inference and fine-tuning

Mount the entire previous training output as /data/pretrained. Inference reads test/ and test.json, runs on logical GPU 0 by default and accepts device set to "cpu" for offline checks.

```bash
mkdir -p predictions
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/datasets:/data/datasets:ro" \
  -v "$PWD/run1:/data/pretrained:ro" \
  -v "$PWD/predictions:/data/models/download" \
  -e CONFIGJSON='{"flag":"OBJ","mode":"inference","dataset":"374","device":1,"conf":0.25}' \
  "$IMAGE"
```

For fine-tuning, select a new output directory and use the following JSON. BEAR transfers detector weights, reinitializes class-specific layers and starts a fresh optimizer and epoch count.

```json
{"flag":"OBJ","mode":"finetune","dataset":"375","epochs":40,"batch_size":16,"device":1,"test":true}
```

Inference and training with test enabled produce results.json with per-image detections, test/metrics/test_metrics_summary.json, PR and F1 charts, and test/bad_cases_summary.json with previews in test/vis_bad_cases. Boxes use pixel coordinates with xyxy corners and COCO bbox values. Red marks false positives and yellow marks missed objects at IoU 0.50. COCO AP includes detections down to 0.001 or the requested confidence if lower. Validation uses [maximum mean F1](../docs/getting-started/ADAPTIVE.md#precision-and-recall-at-maximum-mean-f1) at IoU 0.50. Training CSV includes `metrics/f1(B)` and `metrics/confidence(B)`. The exported model runs validation again and records its own cutoff in `val_metrics_summary.json`.

With training-time testing enabled, the test summary applies the exported model’s validation cutoff. Standalone inference uses the requested `conf`. In both cases `configured` reports metrics for the actual detections in `results.json` and bad-case previews. These files always use the requested `conf` (default 0.25). Set the optional CONFIGJSON field `recipe` to `tuned`, `baseline`, `cap` or `balanced` to override `auto`. The native training history is in `bear_results.csv`. CSV metrics are fractions, native AP in metrics.jsonl is on a 0–100 scale, and unused YOLO-specific loss columns contain zeros.

Set the url and trainId environment variables for platform callbacks. Status 4 starts a job, 6 marks completion and -1 reports failure in ErrorMassage. Without a callback URL the container runs offline.
