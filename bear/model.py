"""User-facing operations. Training and export isolate process-wide engine settings."""
import csv
import json
import math
import socket
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .weights import ROOT, resolve


def _run(script, *args, devices=None):
    env = os.environ.copy()
    # Numeric Docker users can have no passwd entry. Keep caches writable
    # without requiring root or changing the host's user database.
    if hasattr(os, "getuid"):
        uid = os.getuid()
        env.setdefault("USER", f"bear{uid}")
        env.setdefault("LOGNAME", env["USER"])
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/torchinductor_{uid}")
        env.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_{uid}")
    command = [sys.executable]
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        if len(devices) > 1:
            # This API starts one local process per GPU on a single machine.
            # Avoid DNS lookups for random hostnames in offline containers.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            if sys.platform.startswith("linux"):
                env.setdefault("NCCL_SOCKET_IFNAME", "lo")
                env.setdefault("NCCL_SOCKET_FAMILY", "AF_INET")
                env.setdefault("GLOO_SOCKET_IFNAME", "lo")
            command += ["-m", "torch.distributed.run", "--rdzv-backend=static",
                        "--nnodes=1", "--node-rank=0", "--master-addr=127.0.0.1", f"--master-port={port}",
                        f"--nproc-per-node={len(devices)}", "--"]
    subprocess.run([*command, str(ROOT / "tools" / script), *map(str, args)],
                   env=env, check=True)


def _fresh(path):
    path = Path(path).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new output directory to protect {path}")
    return path


def _next(base):
    base = Path(base)
    path = base
    i = 2
    while path.exists():
        path = base.with_name(f"{base.name}{i}")
        i += 1
    return path


def _check_size(imgsz):
    if imgsz != 640:
        raise ValueError("BEAR v2 T, S and L require imgsz=640")


class BEAR:
    """Load a release by size or a checkpoint from a prepared fine-tuning run."""

    def __init__(self, model="bear2t.pt", *, config=None, classes=None):
        self.checkpoint, self.config, self.classes, self.names = resolve(model, config, classes)
        self._backend = None
        self._device = None
        self._half = False

    def _load(self, device, half=False):
        import torch
        if str(device).isdigit():
            device = f"cuda:{device}"
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if half and device.type != "cuda":
            raise ValueError("Mixed FP16 inference requires a CUDA device")
        if device != self._device or self._half != half:
            sys.path.insert(0, str(ROOT))
            from tools.common import Inference, load_model
            cfg, core = load_model(self.config, self.checkpoint)
            if len(self.names) != cfg.yaml_cfg["num_classes"]:
                raise ValueError("Class map and model disagree")
            self._backend = Inference.create(core, cfg.postprocessor, amp=half).to(device)
            self._half = half
            self._device = device
        return self._backend, device

    def predict(self, source, *, conf=.3, device=None, half=False, save=False, output=None, stream=False, imgsz=640):
        """Return a list of frame records, or a lazy iterator with stream=True."""
        _check_size(imgsz)
        return self._infer(source, conf, device, half, save, output, stream, None)

    __call__ = predict

    def track(self, source, *, tracker="bear", conf=None, device=None, half=False, save=False, output=None,
              stream=False, iou=None, max_age=None, imgsz=640):
        """Start an independent class-aware tracker for this source."""
        _check_size(imgsz)
        sys.path.insert(0, str(ROOT))
        from .trackers import canonical_name, make_tracker
        name = canonical_name(tracker)
        if conf is None:
            conf = {"bear": .35, "ultralytics-tracker": .1}.get(name, .25)
        tracker = make_tracker(name, conf, iou, max_age)
        return self._infer(source, conf, device, half, save, output, stream, tracker)

    def _infer(self, source, conf, device, half, save, output, stream, tracker):
        from .media import frames
        if not 0 <= conf <= 1:
            raise ValueError("conf must be between 0 and 1")
        folder = None
        if output is not None or save:
            folder = _fresh(output or _next("runs/track" if tracker else "runs/predict"))
        records = frames(self, source, conf, device, folder, tracker, half)
        return records if stream else list(records)

    def train(self, data, *, epochs=None, batch=None, lr=None, lr0=None, device=None, output=None,
              amp=True, strict_labels=False, imgsz=640, recipe="auto", patience=20,
              domain="general", flipud=False, missing="skip", check=False, log_every=10,
              limit=None, recipes=None, ignore_invalid=True, accumulate=None, multiscale=None,
              backbone_init=None):
        """Fine-tune from this detector. Batch is global across visible GPUs."""
        _check_size(imgsz)
        if lr is not None and lr0 is not None:
            raise ValueError("Set only one of lr and lr0")
        lr = lr if lr is not None else lr0
        if lr is not None and (not math.isfinite(lr) or lr <= 0):
            raise ValueError("Learning rate must be finite and positive")
        if log_every < 1 or (limit is not None and limit < 1):
            raise ValueError("log_every and limit must be positive")
        choices = recipes.split(",") if isinstance(recipes, str) else recipes
        if choices is not None:
            choices = [name.strip() for name in choices]
            allowed = {"auto", "transfer", "auto25", "baseline", "cap", "tuned", "balanced", "augment"}
            if recipe != "auto" or not choices or len(set(choices)) != len(choices) or set(choices) - allowed:
                raise ValueError("Use recipes with distinct adaptive names and omit recipe")
        elif recipe == "legacy" and limit is not None:
            raise ValueError("Use epochs with recipe=legacy")
        import torch
        gpu = str(device if device is not None else "cuda").removeprefix("cuda:")
        devices = None if gpu == "cuda" else gpu.split(",")
        if devices and (not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices)):
            raise ValueError("Training requires CUDA. Use device=0 or device=0,1")
        if not torch.cuda.is_available():
            raise RuntimeError("Training requires CUDA")
        if not isinstance(ignore_invalid, bool):
            raise ValueError("ignore_invalid must be boolean")
        if backbone_init is not None and recipe != "coco":
            raise ValueError("backbone_init requires recipe=coco")
        if any(r not in ("auto", "transfer", "coco") for r in (choices or [recipe])) and (accumulate is not None or multiscale is not None):
            raise ValueError("accumulate and multiscale require auto, transfer or coco")
        if batch is not None and devices and batch % len(devices):
            raise ValueError("Global batch must be divisible by the GPU count")
        out = _fresh(output or _next("runs/train"))
        data = Path(data).expanduser().resolve(strict=True)
        if data.is_dir():
            args = []
            for split in ("train", "val"):
                args += [f"--{split}-images", data / f"{split}2017",
                         f"--{split}-json", data / f"annotations/instances_{split}2017.json"]
        else:
            args = ["--data", data, "--missing", missing]
        args += ["--patience", patience, "--domain", domain]
        if strict_labels or not ignore_invalid:
            args += ["--strict-labels"]
        if accumulate is not None:
            args += ["--accumulate", accumulate]
        if multiscale is not None:
            args += ["--multiscale" if multiscale else "--no-multiscale"]
        if backbone_init is not None:
            args += ["--backbone-init", Path(backbone_init).expanduser().resolve(strict=True)]
        if batch is not None:
            args += ["--batch", batch]
        args += ["--world", len(devices or [0])]
        if flipud:
            args += ["--flipud"]
        if epochs is not None:
            args += ["--epochs", epochs]
        if lr is not None:
            args += ["--lr", lr]
        if choices:
            out.mkdir(parents=True)
        results = {}
        first = None
        for name in choices or [recipe]:
            folder = out / name if choices else out
            _run("prepare_finetune.py", "--config", self.config, "--checkpoint", self.checkpoint,
                 "--output", folder, "--recipe", name, *args)
            if choices and first is None:
                first = folder
                # Freeze both normalized splits for every subsequent plan.
                import yaml
                cfg = yaml.safe_load((folder / "config.yml").read_text())
                args = args[args.index("--patience"):] + ["--normalized-splits"]
                for split in ("train", "val"):
                    images = cfg[split + "_dataloader"]["dataset"]["img_folder"]
                    args += [f"--{split}-images", images, f"--{split}-json", folder / f"{split}.json"]
            elif choices:
                shutil.copyfile(first / "initial.pth", folder / "initial.pth")
            if check:
                continue
            options = ["--limit", limit] if limit is not None else []
            _run("train_custom.py", "--run", folder, "--amp", "auto" if amp else "fp32",
                 "--log-every", log_every, *options, devices=devices)
            path = folder / "training" / ("last.pth" if name == "legacy" else "best.pth")
            if not choices:
                return path
            row = json.loads((path.parent / "summary.json").read_text())
            results[name] = dict(recipe=name, **row, checkpoint=str(path))
            with (out / "comparison.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(results[name]))
                writer.writeheader()
                writer.writerows(results.values())
        if check:
            _run("check_devices.py", len(devices or [0]), devices=devices)
            return out
        winner = max(results.values(), key=lambda row: row["revalidated_ap"])
        print(f"Highest validation AP {winner['revalidated_ap']:.3f} ({winner['recipe']})")
        return Path(winner["checkpoint"])

    def export(self, format="onnx", *, output=None, half=False, imgsz=640):
        """Export a graph or a portable weight bundle with its class map."""
        _check_size(imgsz)
        if format == "pt":
            return self._export_weights(output, half)
        if half:
            raise ValueError("half=True controls PT storage. ONNX is FP32 and engine uses mixed precision.")
        if format not in ("onnx", "engine"):
            raise ValueError("format must be pt, onnx or engine")
        out = _fresh(output or _next(Path("exports") / self.checkpoint.stem))
        args = ["--build"] if format == "engine" else []
        _run("export_engine.py", "--config", self.config, "--checkpoint", self.checkpoint,
             "--output", out, *args)
        shutil.copyfile(self.classes, out / "classes.json")
        return out / f"model.{format}"

    def _export_weights(self, output, half):
        import torch
        sys.path.insert(0, str(ROOT))
        from tools.common import weights

        source, package = weights(self.checkpoint)
        converted = {}
        for name, tensor in source.items():
            value = tensor.detach().cpu()
            if value.is_floating_point():
                target = value.half() if half else value.float()
                if not torch.equal(torch.isfinite(value), torch.isfinite(target)):
                    raise FloatingPointError(f"Storage conversion overflow in {name}")
                value = target
            converted[name] = value
        suffix = "fp16" if half else "fp32"
        stem = self.checkpoint.stem + "-" + suffix
        out = _fresh(output or _next(Path("exports") / stem))
        out.mkdir(parents=True)
        path = out / f"{stem}.pt"
        metadata = {k: package[k] for k in ("epoch", "last_epoch", "variant") if k in package}
        torch.save(dict(model=converted, storage=suffix, **metadata), path)
        shutil.copyfile(self.config, out / "config.yml")
        shutil.copyfile(self.classes, out / "classes.json")
        return path
