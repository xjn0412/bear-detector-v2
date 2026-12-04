# RTX 5090 detection latency and throughput at 640 × 640

| Model | B1 eager ms | B1 graph ms | B1 graph p95 ms | B1 graph img/s | B8 eager img/s | B8 graph img/s |
|---|---:|---:|---:|---:|---:|---:|
| Bear v2 Spatial S · neck 128 | 22.61 | 8.70 | 8.71 | 114.9 | 145.4 | 147.8 |
| Bear v2 Spatial L · E44 | 28.20 | 24.53 | 24.54 | 40.8 | 41.7 | 42.0 |
| YOLO26s | 5.81 | 1.19 | 1.19 | 838.1 | 1348.2 | 2207.6 |
| YOLO26m | 6.27 | 1.84 | 1.85 | 542.3 | 1017.9 | 1026.6 |
| YOLO26l | 9.05 | 2.56 | 2.56 | 391.3 | 800.6 | 811.5 |
| YOLO26x | 9.22 | 3.61 | 3.62 | 277.0 | 432.4 | 435.3 |
| RT-DETRv4-S | 11.22 | 2.28 | 2.28 | 438.7 | 700.2 | 1127.1 |
| RT-DETRv4-M | 14.21 | 3.15 | 3.15 | 317.7 | 567.4 | 673.2 |
| RT-DETRv4-L | 16.97 | 3.86 | 3.86 | 259.2 | 467.4 | 591.8 |
| RT-DETRv4-X | 19.72 | 5.03 | 5.03 | 198.8 | 371.3 | 378.6 |

Latency is mean batch-one device time in milliseconds unless labeled p95. B8 throughput is eight divided by measured batch-eight time in seconds. Each batch ran in a separate process on the same RTX 5090 with the other cards idle. Results describe this PyTorch deployment and batch size.

## Measurement conditions

- NVIDIA GeForce RTX 5090, driver 610.43.02, PyTorch 2.12.0+cu130, CUDA 13.0. FP16 autocast with model-native precision overrides, TF32 and cuDNN autotuning disabled.
- COCO val2017 image `000000000139.jpg` was resized to 640 × 640, scaled per model and loaded onto the GPU before timing. B8 repeats the same input eight times.
- CUDA events bracket the deployed forward through GPU detection selection. Each backend used 15 warm-ups and three rounds of 30 timed forwards. File decoding, resizing, host transfers, drawing and CUDA Graph capture are outside the timed region.
- Bear uses the repository's Spatial CUDA Graph runner, including the input copy, cloned model outputs and detection postprocessing. RT-DETRv4 captures its deployed detector and postprocessor together. YOLO26 uses fused export-mode end-to-end detection. The RT-DETRv4 and YOLO26 replay wrappers copy inputs and clone outputs.
- For each model and batch, the harness checked finite predictions and compared graph outputs with eager outputs on the image and on its horizontal flip before timing. The results file includes each checkpoint's SHA-256, the image hash, all round means, median and p95.
- The 128-channel S used its initialization for the new COCO fine-tune, with 36,483,192 of 40,598,008 parameters transferred from the width-192 Spatial S epoch-112 checkpoint. The E105 accuracy table elsewhere in the repository describes an earlier S. L used its COCO epoch-44 checkpoint.
- YOLO26 used Ultralytics 8.4.215 and COCO weights for s/m/l/x. RT-DETRv4 used the HGNetv2 COCO configurations, EMA weights and upstream source revision `55fefaaed7efe2a5f72d0a18fd4e05965e35c292`. [RT-DETRv4 source](https://github.com/AIMIA-PKU/RT-DETRv4/tree/55fefaaed7efe2a5f72d0a18fd4e05965e35c292) · [RT-DETRv4 checkpoint mirror](https://huggingface.co/eebyp/RT-DETR/tree/main/v4) · [YOLO26 weights](https://huggingface.co/Ultralytics/YOLO26)

## Reproduce a row

Run one process per model and batch on an idle card, using the source package and matching checkpoint. Supply the path containing `ultralytics/` for YOLO or the upstream checkout root for RT-DETRv4.

```sh
python validation/benchmarks/rtx5090-640-20261204/benchmark.py \
  --family bear --source . --config configs/inference/spatial-s-neck128.yml \
  --checkpoint /path/to/spatial-s-neck128.pt --image /path/to/000000000139.jpg \
  --batch 1 --output result.json
```

[Full measurements](results.json) · [Benchmark harness](benchmark.py)
