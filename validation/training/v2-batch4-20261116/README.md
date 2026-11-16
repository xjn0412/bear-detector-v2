# Eight-GPU micro-batch4 capacity test

- `b4.json`: global batch32, micro-batch4/GPU;82.36images/s,0.38852s/update,29.61GiB max allocated/rank.
- `b1.json`: matched global batch8 reference;23.86images/s,0.33534s/update.
- `L-b4.yml`, `L-b1.yml`: exact full-COCO timing configs. Training batch/output directory differ; formal recipe and validation batch are retained.
- `status.json`: trial/relaunch snapshot, not a live feed.

Both passed20 warmup+40 timed optimizer updates with zero skipped updates. The trial uses the same epoch1 checkpoint and selected runtime settings. Measured throughput ratio3.45×; no AP or time-to-convergence claim. Formal batch remains8 after recovery; benchmark updates are discarded.

[Method and limitations](../../../docs/benchmarks/V2_BATCH_CAPACITY.md)
