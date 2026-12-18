"""Build two defect detection splits from the upstream CR7-DET and KSDD2 archives."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np

from verify_splits import check

FILES = {"cr7":"CR7-DET.zip","ksdd2":"KSDD2.zip"}
LABELS = {"cr7":["inclusion","dents","oil spots","pits","punching","linear","macular"],
          "ksdd2":["defect"]}


def decode(z, path, mode):
    img = cv2.imdecode(np.frombuffer(z.read(path), np.uint8), mode)
    if img is None:
        raise ValueError(path)
    return img


def boxes(z, ds, path, w, h):
    if ds == "cr7":
        ann = path.replace("/image/", "/label/")[:-4] + ".txt"
        for line in z.read(ann).decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            c, x, y, a, b = map(float,line.split())
            assert c == int(c) and 0 <= c < 7
            yield [int(c),x-a/2,y-b/2,x+a/2,y+b/2]
    else:
        mask = decode(z, path[:-4]+"_GT.png", cv2.IMREAD_GRAYSCALE)
        assert mask.shape == (h,w)
        _, _, stats, _ = cv2.connectedComponentsWithStats((mask>0).astype(np.uint8), connectivity=8)
        for x,y,a,b,_ in stats[1:]:
            yield [0, x/w, y/h, (x+a)/w, (y+b)/h]


def prepare(ds):
    archive = Path(FILES[ds])
    root = Path("data")/ds
    root.mkdir(exist_ok=True,parents=True)
    seen, removed = {}, Counter()
    with ZipFile(archive) as z:
        paths = sorted(f for f in z.namelist() if
                       (ds=="cr7" and "/image/" in f and f.endswith(".jpg")) or
                       (ds=="ksdd2" and f.endswith(".png") and Path(f).stem.isdecimal()
                        and Path(f).parent.name in ("train","test")))
        assert len(paths)==(4140 if ds=="cr7" else 3335), (ds,len(paths))
        for f in paths:
            img = decode(z, f, cv2.IMREAD_COLOR)
            h,w = img.shape[:2]
            digest = hashlib.sha256(img).hexdigest()
            if digest in seen:
                removed["duplicate_image"] += 1
                if ds == "ksdd2":
                    assert Path(f).parent == Path(seen[digest]["source"]).parent
            else:
                seen[digest]=dict(source=f,sha256=digest,w=w,h=h,boxes=[])
                (root/(digest+Path(f).suffix)).write_bytes(z.read(f))
            row = seen[digest]
            assert (w,h)==(row["w"],row["h"])
            for c,*xy in boxes(z,ds,f,w,h):
                assert np.isfinite(xy).all()
                x,y,r,b = np.clip(xy,0,1).tolist()
                if r<=x or b<=y:
                    removed["invalid"] += 1
                    continue
                box = [c,(x+r)/2,(y+b)/2,r-x,b-y]
                if box in row["boxes"]:
                    removed["duplicate_box"] += 1
                else:
                    row["boxes"].append(box)
    split = dict(train=[],val=[],eval=[])
    groups = defaultdict(list)
    for row in seen.values():
        if ds=="ksdd2" and Path(row["source"]).parent.name=="test":
            split["eval"].append(row)
        else:
            groups[tuple(sorted({b[0] for b in row["boxes"]}))].append(row)
    for key in sorted(groups):
        group = sorted(groups[key],key=lambda r:hashlib.sha256(("42"+r["sha256"]).encode()).digest())
        n = round(len(group)*.1)
        m = n if ds=="cr7" else 0
        split["eval"].extend(group[:m])
        split["val"].extend(group[m:m+n])
        split["train"].extend(group[m+n:])
    manifest=json.dumps(dict(names=LABELS[ds],**split),sort_keys=True).encode()
    (root/"p10.json").write_bytes(manifest)
    with archive.open("rb") as stream:
        archive_hash=hashlib.file_digest(stream,"sha256").hexdigest()
    result=dict(train=len(split["train"]),val=len(split["val"]),held_out=len(split["eval"]),
                names=LABELS[ds],removed=dict(removed),archive=archive_hash,
                manifest=hashlib.sha256(manifest).hexdigest())
    check(ds,result)
    print(ds,result)
    for part,rows in split.items():
        print(part, len(rows), "images", sum(len(r["boxes"]) for r in rows), "boxes",
              sum(not r["boxes"] for r in rows), "negative images")
    return result


if __name__ == "__main__":
    p=Path("results-p10/splits.json")
    info=json.loads(p.read_text())
    for ds in sys.argv[1:] or FILES:
        info[ds]=prepare(ds)
        p.write_text(json.dumps(info,indent=2))
