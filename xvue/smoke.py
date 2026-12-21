"""Exercise the xvue entrypoint with bundled weights and a zero-based class map."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "/opt/xvue")
from adapter import detector, save
from bear.weights import ROOT

assert torch.version.cuda == "12.8"
assert "loss_total" in (ROOT / "tools/train_transfer.py").read_text()
for size in "tsl":
    model, name = detector("train", dict(model="bear2" + size + ".pt"))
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
