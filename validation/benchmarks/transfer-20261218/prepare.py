"""Convert public annotations to a single normalized box format and audit splits."""
import collections
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np


def labels(z, f, dataset, w, h):
    key = Path(f).stem
    if dataset == "penn":
        txt = z.read("PennFudanPed/Annotation/" + key + ".txt").decode("latin1")
        boxes = re.findall(r"Bounding box[^\n]+: *\((\d+), *(\d+)\) - \((\d+), *(\d+)\)", txt)
        assert len(boxes) == int(re.search(r"ground truth : (\d+)", txt)[1])
        for box in boxes:
            x, y, r, b = map(int, box)
            yield "person", (x-1)/w, (y-1)/h, r/w, b/h
    elif dataset == "pills":
        txt = f.replace("images/", "labels/").replace(".jpg", ".txt")
        for line in z.read(txt).splitlines():
            c, x, y, a, b = map(float, line.split())
            assert c == 0
            yield "pill", x-a/2, y-b/2, x+a/2, y+b/2
    else:
        xml = (f"BCCD_Dataset-master/BCCD/Annotations/{key}.xml" if dataset == "bccd" else
               f"NEU-DET/{f.split('/')[1]}/annotations/{key}.xml")
        if dataset == "pcb":
            xml = f.replace("/images/", "/Annotations/").replace(".jpg", ".xml")
        if xml not in z.NameToInfo:
            xml, = [n for n in z.namelist() if n.endswith("/"+key+".xml")]
        for obj in ET.fromstring(z.read(xml)).findall("object"):
            bb = obj.find("bndbox")
            x, y, r, b = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            yield obj.findtext("name"), x/w, y/h, r/w, b/h


def prepare(dataset, archive):
    z = zipfile.ZipFile(archive)
    if dataset == "bccd":
        folder = "BCCD_Dataset-master/BCCD/"
        rows = [(split, folder+"JPEGImages/"+key+".jpg")
                for split in ("trainval", "test")
                for key in z.read(folder+"ImageSets/Main/"+split+".txt").decode().split()]
    elif dataset == "penn":
        rows = [("train" if Path(f).name.startswith("PennPed") else "test", f)
                for f in sorted(z.namelist()) if "/PNGImages/" in f and f.endswith(".png")]
    elif dataset == "pcb":
        rows = [("test" if Path(f).name[:2] in {"06", "09", "11"} else "train", f)
                for f in sorted(z.namelist()) if "/images/" in f and f.endswith(".jpg")]
    else:
        rows = [("train" if "/train/" in f else "val", f)
                for f in sorted(z.namelist()) if f.endswith(".jpg")]
    out = Path("data") / dataset
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    records = {"train": [], "eval": []}
    counts = collections.Counter()
    # Prefer held-out images if the exact decoded pixels occur in both splits.
    for split, f in sorted(rows, key=lambda row: row[0].startswith("train")):
        key = "train" if split.startswith("train") else "eval"
        buf = z.read(f)
        frame = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        digest = hashlib.sha256(frame).hexdigest()
        if digest in seen:
            counts[key+"_duplicate_image"] += 1
            continue
        seen.add(digest)
        boxes = []
        for name, *xyxy in labels(z, f, dataset, w, h):
            x, y, r, b = np.clip(xyxy, 0, 1).tolist()
            if r <= x or b <= y:
                counts["invalid"] += 1
                continue
            box = [name, (x+r)/2, (y+b)/2, r-x, b-y]
            if box not in boxes:
                boxes.append(box)
            else:
                counts["duplicate_box"] += 1
        (out/(digest+Path(f).suffix)).write_bytes(buf)
        records[key].append(dict(source=f, sha256=digest, w=w, h=h, boxes=boxes))
    names = sorted({b[0] for r in records["train"] for b in r["boxes"]})
    assert set(names) == {b[0] for r in records["eval"] for b in r["boxes"]}
    for group in records.values():
        for row in group:
            for box in row["boxes"]:
                box[0] = names.index(box[0])
    payload = json.dumps(dict(names=names, **records), sort_keys=True)
    (out/"data.json").write_text(payload)
    return dict(train=len(records["train"]), held_out=len(records["eval"]), names=names,
                removed=dict(counts), archive=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                manifest=hashlib.sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    summary = {d:prepare(d, z) for d, z in
               [("bccd","BCCD.zip"), ("pills","pills.zip"), ("neu","neu.zip"),
                ("pcb","pcb.zip"), ("penn","penn.zip")]}
    print(summary)
    Path("results/splits.json").write_text(json.dumps(summary, indent=2))
