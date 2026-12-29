"""Command line interface for the BEAR Python API."""
import argparse
import json
import subprocess
import sys

from .model import BEAR
from .weights import download


def boolean(value):
    if value.lower() in ("1", "true", "yes", "on"):
        return True
    if value.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Use true or false")


def parse(argv):
    parser = argparse.ArgumentParser(prog="bear", description="BEAR v2 • 640 x 640 detection",
                                     epilog="Example: bear track model=bear2s.pt source=clip.mp4")
    tasks = parser.add_subparsers(dest="task", required=True)
    for name, description in [
        ("predict", "Detect objects in an image, directory or video"),
        ("track", "Assign IDs across consecutive frames"),
        ("train", "Fine-tune on YOLO data.yaml or a COCO 2017 directory"),
        ("export", "Export PT, ONNX or TensorRT"),
        ("download", "Fetch and verify a release checkpoint"),
    ]:
        p = tasks.add_parser(name, help=description, description=description +
                             ". Use key=value or --key value.")
        if name == "download":
            p.add_argument("--model", default="bear2t.pt", help="bear2t.pt, bear2s.pt or bear2l.pt")
            p.add_argument("--output")
            continue
        p.add_argument("--model", default="bear2t.pt", help="bear2t.pt, bear2s.pt, bear2l.pt or a trusted checkpoint path")
        p.add_argument("--imgsz", type=int, choices=[640], default=640,
                       help="Fixed input size for released T, S and L models")
        p.add_argument("--config")
        p.add_argument("--classes")
        p.add_argument("--output", help="New output directory")
        if name != "train":
            p.add_argument("--half", type=boolean, default=False,
                           help="FP16 storage for PT export or mixed precision for CUDA inference")
        if name == "export":
            p.add_argument("--format", choices=("pt", "onnx", "engine"), default="onnx")
            continue
        p.add_argument("--device", help="cpu (inference), cuda, GPU index or training GPU list")
        if name == "train":
            p.add_argument("--data", required=True)
            p.add_argument("--epochs", type=int, help="Epoch cap (200 for transfer, model-specific for COCO)")
            p.add_argument("--recipe", choices=("auto", "transfer", "coco", "auto25", "balanced", "augment", "legacy", "baseline", "cap", "tuned"), default="auto")
            p.add_argument("--patience", type=int, default=20, help="Stale validation epochs for adaptive recipes")
            p.add_argument("--domain", choices=("general", "defect"), default="general")
            p.add_argument("--flipud", type=boolean, default=False, help="Allow vertical flips for orientation-invariant data")
            p.add_argument("--batch", type=int, help="Effective global batch. Defaults to 16/32/64 by training count or 128 for COCO")
            p.add_argument("--lr", "--lr0", type=float, help="Set the peak LR directly. Auto, transfer and COCO use sqrt scaling through global batch 64 and linear scaling above 64. ViT uses 1/20.")
            p.add_argument("--amp", type=boolean, default=True)
            p.add_argument("--ignore-invalid", type=boolean, default=True, help="Audit and skip invalid YOLO or COCO samples")
            p.add_argument("--accumulate", type=int, help="Override automatic GPU memory probing with a fixed number of microbatches per optimizer update")
            p.add_argument("--multiscale", type=boolean, help="Default off (640 x 640). Enable 480-800 training during strong augmentation. Validation stays at 640.")
            p.add_argument("--backbone-init", help="Optional BEAR backbone state dict for recipe=coco")
            p.add_argument("--strict-labels", type=boolean, default=False, help="Fail on invalid or missing YOLO labels")
            p.add_argument("--missing", choices=("skip", "background"), default="skip")
            p.add_argument("--check", type=boolean, default=False, help="Prepare data and test GPU communication only")
            p.add_argument("--log-every", type=int, default=10, help="Progress interval in training steps")
            p.add_argument("--limit", type=int, help="Short run without changing the planned LR schedule")
            p.add_argument("--recipes", help="Compare comma-separated recipes in sequence, e.g. baseline,tuned")
            continue
        p.add_argument("--source", required=True)
        p.add_argument("--conf", type=float, default=None if name == "track" else .3)
        p.add_argument("--save", type=boolean, default=True)
        if name == "track":
            p.add_argument("--tracker", default="bear",
                           help="bear, ultralytics-tracker, botsort or bytetrack (optional .yaml suffix)")
            p.add_argument("--iou", type=float, help="Minimum overlap for the built-in bear tracker")
            p.add_argument("--max-age", type=int, help="Maximum missing frames")
    normalized = []
    for arg in argv:
        key, sep, value = arg.partition("=")
        if sep and key.replace("-", "_").isidentifier() and not key.startswith("-"):
            arg = "--" + key.replace("_", "-") + "=" + value
        normalized.append(arg)
    return parser, vars(parser.parse_args(normalized))


def main(argv=None):
    parser, args = parse(sys.argv[1:] if argv is None else argv)
    task = args.pop("task")
    size = args.pop("model")
    try:
        if task == "download":
            print(download(size, args["output"]))
            return
        model = BEAR(size, config=args.pop("config"), classes=args.pop("classes"))
        if task in ("train", "export"):
            print(getattr(model, task)(**args))
            return
        for row in getattr(model, task)(stream=True, **args):
            if "output" in row:
                print(f"{row['frame']}: {len(row['detections'])} detections -> {row['output']}")
            else:
                print(json.dumps(row, ensure_ascii=False))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
