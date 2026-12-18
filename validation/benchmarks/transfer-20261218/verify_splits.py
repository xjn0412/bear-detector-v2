"""Check local images, class coverage and split manifests before training."""
import hashlib
import json
from pathlib import Path

import cv2

from report import DATASETS, require


def check(name, split):
    root = Path("data") / name
    raw = (root / "p10.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == split["manifest"], name)
    data = json.loads(raw)
    require(data["names"] == split["names"], name)
    observed = set()
    for part, key in (("train", "train"), ("val", "val"), ("eval", "held_out")):
        require(len(data[part]) == split[key], (name, key))
        classes = set()
        for row in data[part]:
            ident = row["sha256"]
            require(ident not in observed, (name, part, ident))
            observed.add(ident)
            path = root / (ident + Path(row["source"]).suffix)
            img = cv2.imread(str(path))
            require(img is not None and img.shape[:2] == (row["h"], row["w"]), path)
            require(hashlib.sha256(img).hexdigest() == ident, path)
            for label, x, y, w, h in row["boxes"]:
                classes.add(label)
                require(0 < w <= 1 and 0 < h <= 1 and w/2-1e-7 <= x <= 1-w/2+1e-7
                        and h/2-1e-7 <= y <= 1-h/2+1e-7, path)
        require(classes == set(range(len(data["names"]))), (name, part))
    print(name, len(observed), "distinct images verified")


if __name__ == "__main__":
    recorded = json.loads(Path("measurements.json").read_text())["splits"]
    generated = json.loads(Path("results-p10/splits.json").read_text())
    for name in DATASETS:
        require(generated[name] == recorded[name], name)
        check(name, generated[name])
