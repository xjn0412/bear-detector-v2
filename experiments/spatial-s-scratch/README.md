# Spatial S trained from scratch

This experiment uses the [benchmarked exchange-on Spatial S](../../validation/training/s-exchange-20261130/README.md) with fresh random initialization for the CNN, ViT and detector. Train on COCO train2017 at 640 × 640 with a shared AdamW peak learning rate of 0.0004 for all trainable parameters. Keep the same learning rate in weight-decay and zero-decay parameter groups throughout warmup and decay.
