"""XVue OBJ entry point for BEAR v2."""

import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from urllib.request import Request, urlopen

from metrics import assess, curve
from PIL import Image

DATA = Path("/data/datasets")
WEIGHTS = Path("/data/pretrained")
OUT = Path("/data/models/download")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")


def report(cfg, status, error=""):
    url = os.getenv("url") or os.getenv("XVUE_CALLBACK_URL")
    if not url:
        return
    info = dict(
        trainId=str(os.getenv("trainId") or os.getenv("TRAIN_ID") or cfg.get("trainId", "")),
        trainStatus=str(status),
        ErrorMassage=error[:1000],
    )
    data = json.dumps(dict(serviceId="S_BE_IT_01", trainInfo=info, __version__="2.0")).encode()
    if not url.startswith(("http://", "https://")):
        raise ValueError("Callback requires HTTP(S)")
    for i in range(3):
        try:
            with urlopen(
                Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=8
            ):
                return
        except Exception as e:
            print("Callback failed", status, type(e).__name__, flush=True)
            if i < 2:
                time.sleep(i + 1)
    raise RuntimeError(f"Callback {status} could not be delivered")


def positive(n):
    if isinstance(n, bool) or not str(n).isdigit() or int(n) < 1:
        raise ValueError(f"Expected positive integer, got {n!r}")
    return int(n)


def child(parent, name):
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("Expected a single directory or file name")
    path = parent / name
    if not path.resolve().is_relative_to(parent.resolve()):
        raise ValueError("Path outside mount")
    return path


def split(root, key, expected=None):
    folder = root / key
    meta = root / (key + ".json")
    if not all(p.resolve().is_relative_to(root.resolve()) for p in (folder, meta)):
        raise ValueError("Split outside dataset")
    obj = json.loads(meta.read_text(encoding="utf-8-sig"))
    for field in ("categories", "images", "annotations"):
        if not isinstance(obj[field], list):
            raise ValueError(f"Invalid {key}.{field}")
    cats = sorted(obj["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    if (
        not names
        or any(type(c["id"]) is not int or c["id"] != i for i, c in enumerate(cats))
        or any(not isinstance(n, str) or not n.strip() for n in names)
        or len(set(names)) != len(names)
        or (expected is not None and names != expected)
    ):
        raise ValueError(f"{key} categories must agree and start at 0")
    images = {}
    for im in obj["images"]:
        idx = im["id"]
        if type(idx) is not int or idx in images:
            raise ValueError("Image IDs must be unique integers")
        name = Path(im["file_name"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Invalid image path")
        if name.parts[:1] == (key,) and not (folder / name).is_file():
            name = name.relative_to(key)
        if not (folder / name).is_file() and (folder / "images" / name).is_file():
            name = Path("images") / name
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as img:
            if img.size != (positive(im["width"]), positive(im["height"])):
                raise ValueError(f"Incorrect dimensions for {name}")
            im.update(file_name=str(name), width=img.width, height=img.height)
        images[idx] = im
    if not images:
        raise ValueError(f"Empty split {key}")
    anns = []
    for a in obj["annotations"]:
        if a.get("iscrowd", 0) == 1:
            continue
        if (
            a["image_id"] not in images
            or type(a["category_id"]) is not int
            or not 0 <= a["category_id"] < len(names)
        ):
            raise ValueError("Unknown image or class")
        x, y, w, h = a["bbox"]
        if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            raise ValueError("Invalid COCO box")
        anns.append(
            dict(
                id=len(anns) + 1,
                image_id=a["image_id"],
                category_id=a["category_id"],
                bbox=[x, y, w, h],
                area=w * h,
                iscrowd=0,
            )
        )
    return dict(images=list(images.values()), annotations=anns, categories=cats, info={}), names


def detector(mode, cfg):
    from bear import BEAR

    if mode == "train":
        name = cfg["model"]
        if name in ("bear2t", "bear2s", "bear2l"):
            name += ".pt"
        if name not in ("bear2t.pt", "bear2s.pt", "bear2l.pt"):
            raise ValueError("Use bear2t.pt, bear2s.pt or bear2l.pt")
        path = child(WEIGHTS, name)
        if not path.is_file():
            path = Path("/opt/bear/weights") / name
        if not path.is_file():
            raise FileNotFoundError(path)
        from bear.weights import MODELS, verify

        verify(path, MODELS[name[5]][3])
        return BEAR(path), name
    for file in ("inference.pt", "classes.json", "config.yml", "modelconfig.json"):
        if not child(WEIGHTS, file).is_file():
            raise FileNotFoundError(
                f"Mount the previous complete download directory. Missing {file}"
            )
    meta = json.loads((WEIGHTS / "modelconfig.json").read_text())
    return BEAR(
        WEIGHTS / "inference.pt", config=WEIGHTS / "config.yml", classes=WEIGHTS / "classes.json"
    ), meta["model"]


def history(run, out):
    training = run / "training"
    with (training / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("BEAR did not complete any training epochs")
    shutil.copy(training / "results.csv", out / "bear_results.csv")
    for name in ("summary.json", "results.png", "best_preview.jpg"):
        if (training / name).is_file():
            shutil.copy(training / name, out / name)
    fields = "epoch time train/total_loss train/cls_loss train/dfl_loss metrics/precision(B) metrics/recall(B) metrics/mAP50(B) metrics/mAP50-95(B) val/box_loss val/cls_loss val/dfl_loss lr/pg0 lr/pg1 lr/pg2 metrics/f1(B) metrics/confidence(B)".split()
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow(
                [
                    r["epoch"],
                    r["elapsed_s"],
                    r["loss"],
                    r["cls"],
                    0,
                    r["precision"],
                    r["recall"],
                    float(r["val_ap50"]) / 100,
                    float(r["val_ap"]) / 100,
                    0,
                    0,
                    0,
                    r["head_lr"],
                    r["detector_lr"],
                    r["vit_lr"],
                    r.get("f1", ""),
                    r.get("confidence", "0.25"),
                ]
            )
    shutil.copy(run / "training/metrics.jsonl", out / "metrics.jsonl")
    curve(
        out / "loss_curve.png",
        "Total training loss",
        "Epoch",
        "Loss",
        [int(r["epoch"]) for r in rows],
        [float(r["loss"]) for r in rows],
    )


def run(cfg, tmp):
    if cfg["flag"] != "OBJ":
        raise ValueError("BEAR v2 supports flag OBJ only")
    mode = cfg.get("mode", "train")
    if mode not in ("train", "finetune", "inference"):
        raise ValueError("Invalid mode")
    if any(p.name != "logs" for p in OUT.iterdir()):
        raise FileExistsError("Use a fresh output directory for each job")
    for field in ["test", "export_onnx"]:
        if field in cfg and type(cfg[field]) is not bool:
            raise ValueError(f"{field} must be boolean")
    root = child(DATA, str(cfg["dataset"]))
    dev = cfg.get("device", 1) if mode == "inference" else cfg["device"]
    cpu = dev == "cpu" and mode == "inference"
    n = 0 if cpu else positive(dev)
    if n:
        import torch

        if n > torch.cuda.device_count():
            raise ValueError(f"Requested {n} GPUs, found {torch.cuda.device_count()}")
    conf = float(cfg.get("conf", 0.25))
    if not 0 <= conf <= 1:
        raise ValueError("Invalid confidence")
    model, name = detector(mode, cfg)
    if mode == "inference":
        test, _ = split(root, "test", [c["name"] for c in model.names])
        assess(model, root / "test", test, OUT / "test/metrics", "cpu" if cpu else "0", conf, OUT)
        return
    epochs, batch = positive(cfg["epochs"]), positive(cfg["batch_size"])
    tr, names = split(root, "train")
    val, _ = split(root, "val", names)
    test = split(root, "test", names)[0] if cfg.get("test", False) else None
    if batch % n or batch > len(tr["images"]):
        raise ValueError("Global batch must fit the dataset and be divisible by device count")
    for key, data in [("train", tr), ("val", val)]:
        if not data["annotations"]:
            raise ValueError(f"{key} needs labeled objects")
        (tmp / (key + "2017")).symlink_to((root / key).resolve(), target_is_directory=True)
        save(tmp / "annotations" / ("instances_" + key + "2017.json"), data)
    run_dir = tmp / "run"
    recipe = cfg.get("recipe", "auto")
    if recipe not in ("auto", "baseline", "augment", "cap", "tuned", "balanced"):
        raise ValueError("Choose an adaptive BEAR recipe")
    best = model.train(
        data=tmp,
        device=",".join(map(str, range(n))),
        batch=batch,
        epochs=epochs,
        recipe=recipe,
        output=run_dir,
        patience=positive(cfg.get("patience", 20)),
    )
    from bear import BEAR

    trained = BEAR(best)
    shutil.copy(best, OUT / "inference.pt")
    for file in ["classes.json", "config.yml", "recipe.json"]:
        shutil.copy(run_dir / file, OUT / file)
    save(
        OUT / "modelconfig.json",
        dict(
            flag="OBJ",
            mode=mode,
            model=name,
            device=n,
            epochs=epochs,
            batch_size=batch,
            dataset=str(cfg["dataset"]),
            test=bool(test),
            pretrained=str(model.checkpoint),
            clas_idx2name=dict(enumerate(names)),
            imgsz=640,
            conf=conf,
        ),
    )
    with Image.open(root / "val" / val["images"][0]["file_name"]) as im:
        im.convert("RGB").resize((640, 640)).save(OUT / "warmup.jpg")
    history(run_dir, OUT)
    if cfg.get("export_onnx", True):
        shutil.copy(trained.export(format="onnx", output=tmp / "export"), OUT / "inference.onnx")
    validation = assess(trained, root / "val", val, OUT, "0", conf)
    if test:
        assess(trained, root / "test", test, OUT / "test/metrics", "0", conf, OUT,
               validation_conf=validation["confidence"])


def main():
    cfg = {}
    try:
        cfg = json.loads(os.environ["CONFIGJSON"])
        if not isinstance(cfg, dict):
            cfg = {}
            raise ValueError("Expected JSON object")
        report(cfg, "4")
        with tempfile.TemporaryDirectory(prefix="xvue-") as d:
            run(cfg, Path(d))
        report(cfg, "6")
        print("xvue job completed", flush=True)
    except Exception as e:
        traceback.print_exc()
        try:
            report(cfg, "-1", str(e))
        except Exception:
            traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
