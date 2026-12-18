"""Native PyTorch model forwards. Use one GPU and one process at a time."""
import json
import statistics
import sys
from pathlib import Path

import torch

from models import build


@torch.inference_mode()
def run(name, precision='fp32'):
    if precision not in ('fp32','fp16'):
        raise ValueError(precision)
    torch.manual_seed(42)
    model, _, checksum = build(name)
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    result = dict(model=name, sha256=checksum, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  params=sum(x.numel() for x in model.parameters()))
    result["precision"] = precision
    with torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16"):
        measure(model, result)
    suffix = "amp" if precision == "fp16" else "speed"
    Path(f"results-p10/{name}-{suffix}.json").write_text(json.dumps(result, indent=2))


def measure(model, result):
    name = result["model"]
    for batch in (1, 16):
        x = torch.rand(batch, 3, 640, 640, device="cuda")
        for _ in range(25):
            out = model(x)
        outputs = (out[0],) if isinstance(out, tuple) else (out["pred_logits"], out["pred_boxes"])
        assert all(v.isfinite().all() for v in outputs)
        if result["precision"] == "fp16":
            assert outputs[0].dtype == torch.float16
        result[f"dtypes_{batch}"] = [str(v.dtype) for v in outputs]
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(40):
                model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 40)
        ms = statistics.median(times)
        result[str(batch)] = dict(ms=ms, ips=batch*1000/ms, repeats_ms=times)
        print(name, batch, result[str(batch)])



if __name__ == "__main__":
    run(*sys.argv[1:])
