"""Validate a COCO split without modifying the supplied annotations or images."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from yolo_to_coco import decode_size


def valid_id(v):
    return type(v) is int and v >= 0


def audit(data, root, schema, split, out, ignore, occupied):
    root = Path(root).resolve(strict=True)
    ids = {c["id"] for c in schema}
    counts = Counter(im.get("id") for im in data["images"]
                     if isinstance(im, dict) and valid_id(im.get("id")))
    groups = defaultdict(list)
    images, annotations = [], []
    reasons = Counter()
    seen = set()
    ann_ids = Counter(a.get('id') for a in data['annotations']
                      if isinstance(a, dict) and valid_id(a.get('id')))
    orphan = 0
    with (out / (split + "_audit.csv")).open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["split", "file", "id", "action", "reason"])

        def reject(name, idx, reason, action="skipped image"):
            log.writerow([split, name, idx, action, reason])
            reasons[reason] += 1
            if not ignore:
                raise ValueError(f"{split}: {name} id={idx}: {reason}")

        for a in data["annotations"]:
            if not isinstance(a, dict) or not valid_id(a.get("image_id")) or a["image_id"] not in counts:
                orphan += 1
                reject("", a.get("id") if isinstance(a, dict) else None,
                       "annotation without image", "skipped annotation")
                continue
            groups[a["image_id"]].append(a)

        for pos, im in enumerate(data["images"], 1):
            if pos % 1000 == 0:
                print(f"Scanning {split} {pos}/{len(data['images'])}", flush=True)
            im = im if isinstance(im, dict) else {}
            name, idx = im.get("file_name"), im.get("id")
            try:
                if not valid_id(idx) or counts[idx] != 1:
                    raise ValueError("invalid or duplicate image id")
                if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("invalid image path")
                path = root / name
                stat = path.stat()
                identity = stat.st_dev, stat.st_ino
                if identity in occupied or identity in seen:
                    raise ValueError("duplicate image or split overlap")
                w, h = decode_size(path)
                if (w, h) != (im.get("width"), im.get("height")):
                    raise ValueError("incorrect image dimensions")
                accepted = []
                for a in groups[idx]:
                    if not valid_id(a.get("id")) or ann_ids[a["id"]] != 1:
                        raise ValueError("invalid or duplicate annotation id")
                    if not valid_id(a.get("category_id")) or a["category_id"] not in ids:
                        raise ValueError("unknown class")
                    b = a.get("bbox")
                    if not isinstance(b, list) or len(b) != 4 or not all(
                        type(x) in (float, int) and math.isfinite(x) for x in b
                    ):
                        raise ValueError("malformed bbox")
                    x,y,bw,bh = b
                    # COCO publishes coordinates rounded to fractional pixels.
                    if min(bw,bh) <= 0 or min(x,y) < -.011 or x+bw > w+.011 or y+bh > h+.011:
                        raise ValueError("nonpositive or out-of-bounds bbox")
                    xx, yy = max(0., x), max(0., y)
                    box = [xx, yy, min(w,x+bw)-xx, min(h,y+bh)-yy]
                    area = a.get("area", box[2]*box[3])
                    if (min(box[2:]) <= 0 or type(area) not in (float,int) or
                            not math.isfinite(area) or area <= 0 or a.get('iscrowd',0) not in (0,1)):
                        raise ValueError("invalid area, crowd flag or clipped box")
                    accepted.append(dict(a, bbox=box))
            except (ValueError, OSError, OverflowError) as exc:
                reject(name, idx, str(exc))
                continue
            seen.add(identity)
            images.append(im)
            annotations.extend(accepted)
    occupied.update(seen)
    report = dict(input=len(data["images"]), kept=len(images), skipped=len(data["images"])-len(images),
                  objects=len(annotations), orphan_annotations=orphan, reasons=reasons)
    (out / (split + "_scan.json")).write_text(json.dumps(report, indent=2))
    print(f"{split}: kept {len(images)}, skipped {report['skipped']}, orphan annotations {orphan}")
    if not any(not a.get("iscrowd") for a in annotations):
        raise ValueError(f"No usable labeled objects in {split}. See {out}/{split}_audit.csv")
    return dict(data, images=images, annotations=annotations)
