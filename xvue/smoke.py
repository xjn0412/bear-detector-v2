"""Exercise the xvue entrypoint with bundled weights and a zero-based class map."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchvision
from PIL import Image

sys.path.insert(0, "/opt/xvue")
from adapter import detector, save
from bear.weights import ROOT

print("Verified runtime", torch.__version__, torchvision.__version__, torch.version.cuda, flush=True)
assert torch.version.cuda == os.environ["EXPECTED_CUDA"]
if torch.version.cuda == "12.4":
    assert torch.__version__ == "2.6.0+cu124"
    assert torchvision.__version__ == "0.21.0+cu124"
from importlib.metadata import version
assert version("bear-detector-v2") == "2.6.1"
assert (ROOT / "tools/transfer_monitor.py").is_file()
for size in "tsl":
    model, name = detector("train", dict(model="bear2" + size + ".pt"))
    print("Testing", name, flush=True)
    if size != "t":
        assert model.predict("/opt/bear/assets/bear-input.jpg", device="cpu")[0]["detections"]
        continue
    prior = Path("/data/pretrained")
    prior.mkdir(parents=True)
    shutil.copy(model.checkpoint, prior / "inference.pt")
    # Fixture is local to the ephemeral test container.
    shutil.copy(model.config, prior / "config.yml")
    save(prior / "modelconfig.json", dict(model=name))
    classes = [dict(c, category_id=i) for i, c in enumerate(model.names)]
    save(prior / "classes.json", dict(classes=classes, num_classes=len(classes)))
    root = Path("/data/datasets/fixture")
    (root / "test").mkdir(parents=True)
    src = Path("/opt/bear/assets/bear-input.jpg")
    shutil.copy(src, root / "test" / src.name)
    w, h = Image.open(src).size
    save(
        root / "test.json",
        dict(
            images=[dict(id=1, file_name=src.name, width=w, height=h)],
            annotations=[dict(image_id=1, category_id=0, bbox=[10, 10, 25, 30])],
            categories=[dict(id=i, name=c["name"]) for i, c in enumerate(classes)],
        ),
    )
    os.environ["CONFIGJSON"] = json.dumps(
        dict(flag="OBJ", mode="inference", dataset="fixture", device="cpu")
    )
    subprocess.run(["bash", "/opt/xvue/train.sh"], check=True)
    out = Path("/data/models/download")
    assert json.loads((out / "results.json").read_text())[0]["detections"]
    assert (out / "test/metrics/BoxPR_curve.png").is_file()
    assert (out / "logs/run.log").stat().st_size > 0
    assert (
        "map50-95"
        in json.loads((out / "test/metrics/test_metrics_summary.json").read_text())["box"]
    )
    print("XVue inference passed", flush=True)

    # Exercise the same custom class initialization and export used by training.
    from adapter import split
    from bear import BEAR

    run = Path("/tmp/one-class")
    args = [sys.executable, ROOT / "tools/prepare_finetune.py", "--config", model.config,
            "--checkpoint", model.checkpoint, "--output", run, "--batch", "1",
            "--epochs", "1", "--recipe", "auto"]
    for key in ("train", "val"):
        (root / key).mkdir()
        shutil.copy(src, root / key / src.name)
        data = json.loads((root / "test.json").read_text())
        data["categories"] = [{"id": 0, "name": "object"}]
        meta = root / (key + ".json")
        save(meta, data)
        normalized, _ = split(root, key)
        save(meta, normalized)
        args.extend([f"--{key}-images", root / key, f"--{key}-json", meta])
    subprocess.run(args, check=True)
    initialized = BEAR(run / "initial.pth")
    assert len(initialized.names) == 1
    graph = initialized.export(format="onnx", output="/tmp/onnx")
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {
        "images": np.zeros((1, 3, 640, 640), dtype=np.float32),
        "orig_target_sizes": np.array([[640, 640]], dtype=np.int64),
    })
    assert [x.shape for x in outputs] == [(1, 300), (1, 300, 4), (1, 300)]
    assert all(np.isfinite(x).all() for x in outputs)
    print("Custom class setup and ONNX Runtime inference passed", flush=True)
