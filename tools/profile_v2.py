"""Count the native forward pass of the three released BEAR v2 detectors on CPU."""
import argparse
import gc
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from common import digest, load_model
from profile_model import bilinear_flops
from bear.weights import resolve


def measure(filename):
    checkpoint, config, _, _ = resolve(filename)
    _, model = load_model(config, checkpoint, deploy=False)
    model.eval().cpu()
    shapes = {}

    def capture(name):
        def hook(module, args, result):
            shapes[name] = [list(t.shape) for t in result]
        return hook

    parts = {name: getattr(model, name) for name in ("backbone", "encoder", "decoder")}
    hooks = [parts[name].register_forward_hook(capture(name)) for name in ("backbone", "encoder")]
    mapping = {torch.ops.aten.grid_sampler_2d: bilinear_flops}
    image = torch.zeros(1, 3, 640, 640)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False, custom_mapping=mapping) as counter:
            result = model(image)
    for hook in hooks:
        hook.remove()
    for key, expected in (("pred_logits", [1, 300, 80]), ("pred_boxes", [1, 300, 4])):
        shapes[key] = list(result[key].shape)
        if shapes[key] != expected or not torch.isfinite(result[key]).all():
            raise ValueError(f"Unexpected {key} from {filename}")
    ops = {str(k): int(v) for k, v in counter.get_flop_counts()["Global"].items()}
    if not all(any(name in k for k in ops) for name in ("bmm", "convolution", "grid_sampler")):
        raise ValueError(f"Missing operations for {filename}: {ops}")
    total = counter.get_total_flops()
    return dict(weights=filename, sha256=digest(checkpoint), config=config.name,
                config_sha256=digest(config), parameters=sum(p.numel() for p in model.parameters()),
                parameters_by_module={k:sum(p.numel() for p in part.parameters()) for k, part in parts.items()},
                shapes=shapes, gflops=total / 1e9, flops_by_operation=ops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("validation/benchmarks/v2-compute.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.mha.set_fastpath_enabled(False)
    records = []
    for size in "tsl":
        row = measure(f"bear2{size}.pt")
        records.append(row)
        print(row["weights"], row["parameters"], row["gflops"], flush=True)
        gc.collect()
    out = dict(torch=torch.__version__, input=[1, 3, 640, 640], graph="native FP32 eval, CPU",
               convention="2 FLOPs per multiply-accumulate, 7 per bilinear grid sample per channel",
               excluded=["normalization", "activations", "softmax", "bias adds", "pooling",
                         "resizing", "elementwise operations", "top-k", "preprocessing", "postprocessing"],
               models=records)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
