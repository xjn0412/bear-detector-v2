# V2-L batch4/GPU capacity and throughput

**Official training update:** after this test, the user instructed deployment. The formal L→B→S→T queue now uses eight GPUs × four images/GPU, global batch32, accumulation1. L resumes its epoch1 full checkpoint; subsequent AP is monitored each epoch. The original batch8 recovery below describes the earlier test handoff.

2026-11-16, eight RTX5090 GPUs, input640, full P2 neck. The user requested **four images per GPU**, giving global batch32. This is a disposable training-capacity test, not an accuracy result or a change to the formal batch.

| Profile | Global batch | Seconds/update | Images/s | Estimated train min/epoch | Max allocated GiB/rank |
|---|---:|---:|---:|---:|---:|
| Micro-batch1/GPU | 8 | 0.33534 | 23.86 | 82.64 | 30.15 |
| Micro-batch4/GPU | 32 | 0.38852 | **82.36** | **23.94** | 29.61 |

Both runs completed20 warmup plus40 timed optimizer updates, with **60 successful updates and zero skips** each. Throughput improved **3.45×** and extrapolated training time fell71.0% for an equal image budget. Each batch32 update took only15.9% longer while processing four times as many images. This is evidence that micro-batch1 overhead/utilization limits this workload; it is not a measured breakdown of individual bottlenecks.

The memory figure includes startup precision checks and cuDNN workspace/algorithm selection. It is not steady activation memory and need not increase monotonically with batch. A live batch4 snapshot used approximately14.1–14.2GiB/rank, but that snapshot does not establish worst-case headroom.

## Protocol and limits

- Same intact L epoch1 full checkpoint, including trained model, optimizer, scaler, precision policy and EMA; checkpoint hash in both reports.
- Both load full COCO train2017 with the existing training augmentation at epoch index5. Unlike the earlier runtime comparison, these trials do not use the1,024-image subset.
- Same checked FP16 AMP, FP32 decoder/loss/projections/context, ConvNeXt checkpointing, channels-last, foreach EMA/scaler profile and duplicate-check removal. LR capped at1e-5 for disposable timing only; formal LR is unchanged.
- Eight GPUs, accumulation1; only the train micro-batch differs. Seed42 with rank offsets. Runs execute sequentially with stochastic augmentation and normal GPU timing variability.
- Reported epoch times extrapolate measured images/second to118,287 images. Validation/checkpoint I/O are excluded. Validation is explicitly skipped in the timing tool.
- These runs do not measure final AP, convergence speed or unchanged accuracy. Global batch and local BatchNorm statistics differ, and batch32 makes roughly one quarter as many optimizer updates per epoch.

The partial formal epoch2 was stopped for the requested test. Timing updates were discarded; the queue resumed from its preserved epoch1 full checkpoint with **formal global batch8 unchanged**, followed by B/S/T in order. No benchmark result replaced `best.pt` or `last.pth`.

[Raw reports and exact configs](../../validation/training/v2-batch4-20261116/README.md) · [Runtime optimization](V2_TRAINING_OPTIMIZATION.md)
