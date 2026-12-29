"""Size a physical training batch before initializing any distributed collectives."""
from contextlib import contextmanager
import copy
import gc
import math
import random

import numpy as np
import torch

GiB = 1 << 30


def largest_fitting(per_rank, fits):
    """Search exact divisors, assuming peak memory grows with batch size."""
    if per_rank < 1:
        raise ValueError("Need at least one image per GPU")
    small = [i for i in range(1, math.isqrt(per_rank) + 1) if per_rank % i == 0]
    sizes = sorted(set(small + [per_rank // i for i in small]))
    # Start small even on hosts where another job already occupies most VRAM.
    lo, hi = -1, len(sizes)
    while hi - lo > 1:
        mid = 0 if lo == -1 else (lo + hi) // 2
        if fits(sizes[mid]):
            lo = mid
        else:
            hi = mid
    return sizes[lo] if lo >= 0 else 0


def apply_limits(plan, limits):
    """All ranks use the same divisor. Never round or resize the global batch."""
    world = len(limits)
    if not world or plan["batch"] % world:
        raise ValueError("Global batch must be divisible by the GPU count")
    per_rank = plan["batch"] // world
    if min(limits) < 1:
        raise RuntimeError(f"No safe batch even at 1 image/GPU. Per-GPU limits {limits}. "
                           "Free GPU memory or select other GPUs. Global batch was not changed.")
    if any(per_rank % size for size in limits):
        raise ValueError("Invalid per-GPU batch divisor")
    micro = min(limits)
    plan.update(micro_batch=micro, accumulate=per_rank // micro, world_size=world,
                gpu_batch_limits=limits)


@contextmanager
def preserve_training_state(net, device):
    # A trial may update BatchNorm buffers, consume random numbers or fail midway.
    py, np_state = random.getstate(), np.random.get_state()
    buffers = [(b, b.detach().to("cpu", copy=True)) for b in net.buffers()]
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            net.zero_grad(set_to_none=True)
            with torch.no_grad():
                for b, value in buffers:
                    b.copy_(value)
            random.setstate(py)
            np.random.set_state(np_state)


def trial(net, criterion, device, size, side, labels, epoch):
    # Match the channels-last input layout of normalize(collate(...)).
    x = torch.randn(size, side, side, 3, device=device).permute(0, 3, 1, 2)
    targets = [dict(labels=labels[:, 0].long(), boxes=labels[:, 1:].contiguous())
               for _ in range(size)]
    outputs = net(x, targets)
    loss = sum(criterion(outputs, targets, epoch=epoch).values())
    loss.backward()


def probe(net, criterion, opt, dataset, plan, device, world, epoch):
    """Run independent training passes on the actual network without stepping AdamW."""
    if torch.distributed.is_initialized():
        raise RuntimeError("Batch probing must precede DDP and loss collectives")
    if plan["batch"] % world:
        raise ValueError("Global batch must be divisible by the GPU count")
    per_rank = plan["batch"] // world
    side = 800 if plan.get("multiscale") else 640
    labeled = sorted((b for b in dataset.augment.boxes if len(b)), key=len)
    if not labeled:
        raise ValueError("Training needs at least one labeled example")
    labels = torch.as_tensor(labeled[math.ceil(.95 * len(labeled)) - 1], device=device)
    params = [p for group in opt.param_groups for p in group["params"]]
    nbytes = sum(p.numel() * p.element_size() for p in params)
    # AdamW allocates two moment tensors lazily. EMA is already resident.
    moments = 2 * sum(p.numel() * p.element_size() for p in params if not opt.state.get(p))
    ddp = nbytes if world > 1 else 0

    def fits(size):
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
        base = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        # Allow for existing gradients on accumulated backwards, NCCL, workspaces
        # and variation in denoising queries when mosaic/mixup increases box counts.
        margin = max(GiB, free // 10) + moments + ddp + (nbytes if size < per_rank else 0)
        passed = False
        detail = "insufficient headroom"
        if size * side * side * 12 + margin < free:
            try:
                trial(net, copy.deepcopy(criterion), device, size, side, labels, epoch)
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_reserved(device) - base
                passed = peak + margin <= free
                detail = f"extra peak {peak/GiB:.2f} GiB"
            except torch.cuda.OutOfMemoryError:
                detail = "CUDA OOM"
            finally:
                net.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"GPU {device.index} batch probe {size} @ {side} | free {free/GiB:.2f} GiB | "
              f"reserve {margin/GiB:.2f} GiB | {detail} | {'ok' if passed else 'reject'}", flush=True)
        return passed

    with preserve_training_state(net, device):
        return largest_fitting(per_rank, fits)
