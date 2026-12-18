"""User-facing operations. Training and export isolate process-wide engine settings."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .weights import ROOT, resolve


def _run(script, *args, devices=None):
    env = os.environ.copy()
    command = [sys.executable]
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        if len(devices) > 1:
            command += ["-m", "torch.distributed.run", "--standalone",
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


class BEAR:
    """Load a release by size or a checkpoint from a prepared fine-tuning run."""

    def __init__(self, model="t", *, config=None, classes=None):
        self.checkpoint, self.config, self.classes, self.names = resolve(model, config, classes)
        self._backend = None
        self._device = None

    def _load(self, device):
        import torch
        if str(device).isdigit():
            device = f"cuda:{device}"
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if device != self._device:
            sys.path.insert(0, str(ROOT))
            from tools.common import Inference, load_model
            cfg, core = load_model(self.config, self.checkpoint)
            if len(self.names) != cfg.yaml_cfg["num_classes"]:
                raise ValueError("Class map and model disagree")
            self._backend = Inference.create(core, cfg.postprocessor).to(device)
            self._device = device
        return self._backend, device

    def predict(self, source, *, conf=.3, device=None, save=False, output=None, stream=False):
        """Return a list of frame records, or a lazy iterator with stream=True."""
        return self._infer(source, conf, device, save, output, stream, None)

    __call__ = predict

    def track(self, source, *, conf=.35, device=None, save=False, output=None,
              stream=False, iou=.25, max_age=15):
        """Start an independent class-aware tracker for this source."""
        sys.path.insert(0, str(ROOT))
        from tools.tracking import Tracker
        tracker = Tracker(threshold=conf, low=min(.1, conf), min_iou=iou, max_age=max_age)
        return self._infer(source, conf, device, save, output, stream, tracker)

    def _infer(self, source, conf, device, save, output, stream, tracker):
        from .media import frames
        if not 0 <= conf <= 1:
            raise ValueError("conf must be between 0 and 1")
        folder = None
        if output is not None or save:
            folder = _fresh(output or _next("runs/track" if tracker else "runs/predict"))
        records = frames(self, source, conf, device, folder, tracker)
        return records if stream else list(records)

    def train(self, data, *, epochs=30, batch=8, lr=1e-4, device=None, output=None,
              amp=True, strict_labels=False):
        """Fine-tune from this detector. Batch is global across visible GPUs."""
        import torch
        gpu = str(device if device is not None else "cuda").removeprefix("cuda:")
        devices = None if gpu == "cuda" else gpu.split(",")
        if devices and (not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices)):
            raise ValueError("Training requires CUDA. Use device=0 or device=0,1")
        if not torch.cuda.is_available():
            raise RuntimeError("Training requires CUDA")
        if devices and batch % len(devices):
            raise ValueError("Global batch must be divisible by the GPU count")
        out = _fresh(output or _next("runs/train"))
        data = Path(data).expanduser().resolve(strict=True)
        if data.is_dir():
            args = []
            for split in ("train", "val"):
                args += [f"--{split}-images", data / f"{split}2017",
                         f"--{split}-json", data / f"annotations/instances_{split}2017.json"]
        else:
            args = ["--data", data] + (["--strict-labels"] if strict_labels else [])
        _run("prepare_finetune.py", "--config", self.config, "--checkpoint", self.checkpoint,
             "--output", out, "--epochs", epochs, "--batch", batch, "--lr", lr, *args)
        _run("train_custom.py", "--run", out, "--amp", "auto" if amp else "fp32",
             devices=devices)
        return out / "training/last.pth"

    def export(self, format="onnx", *, output=None):
        """Export a static batch-one 640x640 graph and its class map."""
        if format not in ("onnx", "engine"):
            raise ValueError("format must be onnx or engine")
        out = _fresh(output or _next(Path("exports") / self.checkpoint.stem))
        args = ["--build"] if format == "engine" else []
        _run("export_engine.py", "--config", self.config, "--checkpoint", self.checkpoint,
             "--output", out, *args)
        shutil.copyfile(self.classes, out / "classes.json")
        return out / f"model.{format}"
