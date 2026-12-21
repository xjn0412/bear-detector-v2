"""Exercise single-machine worker initialization before starting a long run."""

import os
import sys
import datetime


def probe(n, cpu=False):
    import torch
    import torch.distributed as dist

    n = int(n)
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if not cpu:
        torch.cuda.set_device(rank)
    if n > 1:
        if (
            os.environ.get("MASTER_ADDR") != "127.0.0.1"
            or int(os.environ["WORLD_SIZE"]) != n
        ):
            raise RuntimeError("Unexpected local distributed configuration")
        dist.init_process_group(
            backend="gloo" if cpu else "nccl", timeout=datetime.timedelta(seconds=60)
        )
    try:
        value = torch.tensor(
            [rank + 1], device="cpu" if cpu else f"cuda:{rank}", dtype=torch.int64
        )
        if n > 1:
            dist.all_reduce(value)
        result = int(value.item())
        if result != n * (n + 1) // 2:
            raise RuntimeError(f"Unexpected GPU sum: {result}")
        if rank == 0:
            if n > 1:
                print(
                    f"{dist.get_backend()} check passed on {n} workers (sum={result}, master=127.0.0.1).",
                    flush=True,
                )
            else:
                print("Single GPU check passed.", flush=True)
    finally:
        if n > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    probe(int(sys.argv[1]), cpu="--cpu" in sys.argv[2:])
