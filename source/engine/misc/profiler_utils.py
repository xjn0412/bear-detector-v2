"""BEAR replacement for the upstream training profiler. Counts PyTorch-supported operations."""

from copy import deepcopy

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode


def stats(cfg, input_shape=None, verbose=True):
    """Preserve the trainer's metric names and leave its live model untouched."""
    shape = input_shape if input_shape is not None else (1, 3, *cfg.yaml_cfg["eval_spatial_size"])
    detector = deepcopy(cfg.model).eval().deploy().eval()
    count = sum(weight.numel() for weight in detector.parameters())
    sample = next(detector.parameters()).new_zeros(shape)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as meter:
        detector(sample)
    metrics = {
        "Model Params (M)": format(count / 1_000_000, ".4f"),
        "Model FLOPs (G)": format(meter.get_total_flops() / 1_000_000_000, ".4f"),
    }
    if verbose:
        print(" | ".join(f"{name} = {value}" for name, value in metrics.items()))
    return count, metrics
