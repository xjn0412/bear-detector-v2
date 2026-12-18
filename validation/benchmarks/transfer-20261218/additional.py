"""Prepare additional detection datasets, with disjoint splits."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np


ODINW = {
    "pothole": ("pothole", "pothole/", 1),
    "maritime": ("AerialMaritimeDrone", "AerialMaritimeDrone/tiled/", 5),
    "raccoon": ("Raccoon", "Raccoon/Raccoon.v2-raw.coco/", 1),
    "smoke": ("WildfireSmoke", "WildfireSmoke/", 1),
}


def odinw(z, ds):
    _, base, count = ODINW[ds]
    parents = {}
    for split, dest in [("test","eval"),("valid","val"),("train","train")]:
        path = base + split + "/"
        data = json.loads(z.read(path+"annotations_without_background.json"))
        classes = {c["id"]:c["name"] for c in data["categories"]}
        images = {im["id"] for im in data["images"]}
        assert len(classes) == count and len(images) == len(data["images"])
        boxes = defaultdict(list)
        for ann in data["annotations"]:
            assert ann["image_id"] in images and not ann.get("iscrowd")
            x,y,w,h = ann["bbox"]
            boxes[ann["image_id"]].append([classes[ann["category_id"]],x,y,x+w,y+h])
        for im in sorted(data["images"],key=lambda r:r["file_name"]):
            if ds == "maritime":
                parent = im["file_name"].split(".rf.")[0]
                assert parents.setdefault(parent, dest) == dest, parent
            yield dest,path+im["file_name"],boxes[im["id"]],False,(im["width"],im["height"])


def aquarium(z):
    base = "Aquarium/Aquarium Combined.v2-raw-1024.coco/"
    for split, dest in [("test","eval"),("valid","val"),("train","train")]:
        path = base + split + "/"
        data = json.loads(z.read(path+"annotations_without_background.json"))
        classes = {c["id"]:c["name"] for c in data["categories"]}
        assert len(classes) == 7
        boxes = defaultdict(list)
        for ann in data["annotations"]:
            x,y,w,h = ann["bbox"]
            boxes[ann["image_id"]].append([classes[ann["category_id"]],x,y,x+w,y+h])
        for im in sorted(data["images"],key=lambda r:r["file_name"]):
            yield dest,path+im["file_name"],boxes[im["id"]],False


def wildlife(z):
    names = ["buffalo","elephant","rhino","zebra"]
    for split, dest in [("test","eval"),("val","val"),("train","train")]:
        for f in sorted(z.namelist()):
            if not f.startswith(f"images/{split}/") or not f.endswith(".jpg"):
                continue
            boxes = []
            for line in z.read(f.replace("images/", "labels/")[:-4]+".txt").splitlines():
                c,x,y,w,h = map(float,line.split())
                boxes.append([names[int(c)],x-w/2,y-h/2,x+w/2,y+h/2])
            yield dest,f,boxes,True


def gc10(z):
    images = {}
    groups = defaultdict(list)
    for f in sorted(z.namelist()):
        if f.endswith(".jpg"):
            images.setdefault(Path(f).stem, f)
    for xml in sorted(z.namelist()):
        if not xml.endswith(".xml"):
            continue
        f = images[Path(xml).stem]
        boxes = []
        for obj in ET.fromstring(z.read(xml)).findall("object"):
            label = obj.findtext("name")
            if label == "d":
                assert Path(f).name == "img_02_425616500_00770.jpg"
                break
            if label == "10_yaozhed":
                label = "10_yaozhe"
            bb = obj.find("bndbox")
            boxes.append([label]+[float(bb.findtext(k)) for k in ("xmin","ymin","xmax","ymax")])
        else:
            signature = tuple(sorted(set(b[0] for b in boxes)))
            groups[signature].append((f,boxes))
    for key in sorted(groups):
        rows = sorted(groups[key],key=lambda r:hashlib.sha256(("42"+r[0]).encode()).digest())
        count = round(len(rows)*.1)
        for i,(f,boxes) in enumerate(rows):
            yield ("eval" if i<count else "val" if i<2*count else "train"),f,boxes,False


def prepare(ds):
    archive = Path(ODINW[ds][0]+".zip" if ds in ODINW else ds+".zip")
    out = Path("data")/ds
    out.mkdir(exist_ok=True,parents=True)
    partitions = dict(train=[],val=[],eval=[])
    seen = set()
    removed = Counter()
    with ZipFile(archive) as z:
        source = odinw(z, ds) if ds in ODINW else globals()[ds](z)
        for dest,f,boxes,normalized,*dims in source:
            buf = z.read(f)
            img = cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            h,w = img.shape[:2]
            if dims:
                assert (w,h) == dims[0], f
            digest = hashlib.sha256(img).hexdigest()
            if digest in seen:
                removed[dest+"_duplicate_image"] += 1
                continue
            seen.add(digest)
            rows = []
            for name,*xy in boxes:
                if not normalized:
                    xy = np.array(xy)/[w,h,w,h]
                x,y,r,b = np.clip(xy,0,1).tolist()
                if r<=x or b<=y:
                    removed["invalid"] += 1
                    continue
                row = [name,(x+r)/2,(y+b)/2,r-x,b-y]
                if row in rows:
                    removed["duplicate_box"] += 1
                else:
                    rows.append(row)
            (out/(digest+Path(f).suffix)).write_bytes(buf)
            partitions[dest].append(dict(source=f,sha256=digest,w=w,h=h,boxes=rows))
    names = sorted({b[0] for r in partitions["train"] for b in r["boxes"]})
    expected = ODINW[ds][2] if ds in ODINW else dict(wildlife=4,aquarium=7,gc10=10)[ds]
    assert len(names) == expected
    for records in partitions.values():
        assert {b[0] for r in records for b in r["boxes"]} == set(names)
        for r in records:
            for b in r["boxes"]:
                b[0] = names.index(b[0])
    text = json.dumps(dict(names=names,**partitions),sort_keys=True)
    (out/"p10.json").write_text(text)
    return dict(train=len(partitions["train"]),val=len(partitions["val"]),
                held_out=len(partitions["eval"]),names=names,removed=dict(removed),
                archive=hashlib.file_digest(archive.open("rb"),"sha256").hexdigest(),
                manifest=hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    p = Path("results-p10/splits.json")
    info = json.loads(p.read_text())
    for ds in sys.argv[1:] or ["wildlife","aquarium","gc10",*ODINW]:
        if ds not in ("wildlife","aquarium","gc10",*ODINW):
            raise ValueError(ds)
        info[ds] = prepare(ds)
        print(ds,info[ds])
        p.write_text(json.dumps(info,indent=2))
