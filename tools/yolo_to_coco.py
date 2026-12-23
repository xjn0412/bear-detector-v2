"""Convert local YOLO detection YAML + normalized xywh text labels to COCO JSON."""

import argparse
import json
import math
import os
from pathlib import Path
import yaml
from collections import Counter
import csv
import re

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def schema(names):
    if isinstance(names, dict):
        if any(isinstance(k, bool) or not isinstance(k, (int, str)) or not str(k).isdigit() for k in names):
            raise ValueError("YOLO class IDs must be contiguous integers from zero")
        try:
            mapped = {int(k): v for k, v in names.items()}
        except (ValueError, TypeError) as e:
            raise ValueError("Invalid YOLO class IDs") from e
        if len(mapped) != len(names) or sorted(mapped) != list(range(len(mapped))):
            raise ValueError("YOLO class IDs must be contiguous integers from zero")
        names = [mapped[i] for i in range(len(mapped))]
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(n, str) or not n.strip() for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("names must be a nonempty list/dict of unique class names")
    return [{"id": i, "name": n} for i, n in enumerate(names)]


def label_path(image):
    parts = list(image.parts)
    positions = [i for i, part in enumerate(parts) if part == "images"]
    if not positions:
        raise ValueError("YOLO layout requires an images/ component with matching labels/: " + str(image))
    parts[positions[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def image_list(spec, root):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    result = []
    for raw in spec if isinstance(spec, list) else [spec]:
        if not isinstance(raw, str):
            raise ValueError("Expected a path or a list of paths for each split")
        item = (root / Path(raw).expanduser()).resolve()
        # Some Roboflow YAMLs say ../train/images even when train sits next to the YAML.
        if not item.exists() and raw.startswith("../") and (root / raw[3:]).exists():
            item = (root / raw[3:]).resolve()
            print(f"Using local dataset path {item} for {raw}")
        if item.is_dir():
            result.extend(f.absolute() for f in item.rglob("*") if f.suffix.lower() in exts and f.is_file())
        elif item.is_file() and item.suffix.lower() == ".txt":
            for entry in item.read_text(encoding="utf-8-sig").splitlines():
                entry = entry.strip()
                if entry:
                    base = item.parent if entry.startswith("./") else root
                    result.append(Path(os.path.abspath(base / entry)))
        elif item.suffix.lower() in exts:
            result.append(item)
        else:
            raise FileNotFoundError(f"Cannot locate split {item}. Check the dataset mount and YAML paths.")
    if not result:
        raise ValueError(f"No supported images in split {spec}")
    return sorted(result)


def parse_label(path, nc, missing):
    if not path.exists():
        if missing == "background":
            return [], [("missing label treated as background", 0)]
        raise FileNotFoundError(f"Missing label file {path}")
    rows = []
    notes = []
    seen = set()
    for idx, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"line {idx}: expected class cx cy width height")
        try:
            cls, x, y, w, h = map(float, fields)
        except ValueError:
            raise ValueError(f"line {idx}: nonnumeric label") from None
        if not all(math.isfinite(v) for v in (cls, x, y, w, h)):
            raise ValueError(f"line {idx}: nonfinite value")
        if not cls.is_integer() or not 0 <= cls < nc:
            raise ValueError(f"line {idx}: invalid class {cls:g}, expected 0..{nc - 1}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"line {idx}: invalid normalized coordinates or size")
        left, top, right, bottom = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        if min(left, top) < -1e-6 or max(right, bottom) > 1 + 1e-6:
            raise ValueError(f"line {idx}: box exceeds image boundary")
        box = (int(cls), max(0.0, left), max(0.0, top), min(1.0, right), min(1.0, bottom))
        if box[3] <= box[1] or box[4] <= box[2]:
            raise ValueError(f"line {idx}: degenerate box")
        if box in seen:
            notes.append(("duplicate row removed", idx))
            continue
        if min(left, top) < 0 or max(right, bottom) > 1:
            notes.append(("rounding clipped within 1e-6", idx))
        seen.add(box)
        rows.append(box)
    return rows, notes


def decode_size(path):
    import cv2
    from PIL import Image

    if not path.is_file():
        raise ValueError("missing image")
    try:
        with Image.open(path) as im:
            size = im.size
            im.verify()
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 65536))
                if b"\xff\xd9" not in f.read():
                    raise ValueError("truncated JPEG")
        decoded = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if decoded is None or decoded.shape[:2] != size[::-1] or min(size) < 2:
            raise ValueError("undecodable image or inconsistent dimensions")
        return size
    except (cv2.error, Image.DecompressionBombError, SyntaxError, EOFError) as err:
        raise ValueError(f"image decode failed: {err}") from err


def convert(data_yaml, output, strict_labels=False, *, skip_invalid=False, missing="background"):
    """Create audited COCO manifests. Direct converter calls stay strict by default."""
    if missing not in ("skip", "background"):
        raise ValueError("missing must be skip or background")
    if strict_labels:
        missing, skip_invalid = "skip", False
    source = Path(data_yaml).resolve()
    doc = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    cats = schema(doc.get("names"))
    if doc.get("nc", len(cats)) != len(cats):
        raise ValueError("nc differs from names count")
    root = (source.parent / Path(doc.get("path") or ".").expanduser()).resolve()
    names = {s: image_list(doc[s], root) for s in ("train", "val")}
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "source_format": "yolo-detection",
        "num_classes": len(cats),
        "missing_labels_as_background": {},
    }
    report = {}
    occupied = set()
    with (out / "audit.csv").open("w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["split", "image", "label", "action", "reason"])
        for split, items in names.items():
            images, ann = [], []
            counts = Counter()
            common = Path(os.path.commonpath([str(p.parent) for p in items]))
            seen = set()
            backgrounds = missing_count = 0
            for j, img in enumerate(items, 1):
                if j % 500 == 0 or j == len(items):
                    print(f"Scanning {split} {j}/{len(items)}", flush=True)
                label = None
                try:
                    label = label_path(img)
                    if not img.is_file():
                        raise ValueError("missing image")
                    stat = img.stat()
                    identity = (stat.st_dev, stat.st_ino)
                    if identity in occupied:
                        raise ValueError("same file already in training split")
                    if identity in seen:
                        raise ValueError("duplicate image path or hard link")
                    rows, notes = parse_label(label, len(cats), missing)
                    width, height = decode_size(img)
                except (ValueError, OSError) as e:
                    if not skip_invalid:
                        if isinstance(e, FileNotFoundError):
                            raise
                        raise ValueError(f"{img} ({label}): {e}") from e
                    reason = str(e)
                    counts[re.sub(r"^line [0-9]+: ", "", reason)] += 1
                    log.writerow([split, img, label, "skipped image", reason])
                    continue
                seen.add(identity)
                for note, line in notes:
                    missing_count += int(note == "missing label treated as background")
                    log.writerow(
                        [split, img, label, "kept image", f"line {line}: {note}" if line else note]
                    )
                im_id = len(images) + 1
                images.append(
                    dict(id=im_id, file_name=img.relative_to(common).as_posix(), width=width, height=height)
                )
                backgrounds += int(not rows)
                for cls, x1, y1, x2, y2 in rows:
                    box = [x1 * width, y1 * height, x2 * width - x1 * width, y2 * height - y1 * height]
                    ann.append(
                        dict(
                            id=len(ann) + 1,
                            image_id=im_id,
                            category_id=cls,
                            bbox=box,
                            area=box[2] * box[3],
                            iscrowd=0,
                        )
                    )
            occupied.update(seen)
            data = dict(images=images, annotations=ann, categories=cats, info=dict(source=str(source)))
            result[split + "_json"] = str(out / (split + ".json"))
            result[split + "_images"] = str(common)
            result["missing_labels_as_background"][split] = missing_count
            (out / (split + ".json")).write_text(json.dumps(data))
            report[split] = dict(
                input=len(items),
                kept=len(images),
                skipped=len(items) - len(images),
                objects=len(ann),
                backgrounds=backgrounds,
                image_root=str(common),
                reasons=dict(counts),
            )
            print(
                f"{split}: {len(images)}/{len(items)} kept, {sum(counts.values())} skipped, {len(ann)} objects, {backgrounds} backgrounds"
            )
            for reason, count in counts.most_common(6):
                print(f"  {count} x {reason}")
    (out / "scan.json").write_text(json.dumps(report, indent=2))
    (out / "dataset.json").write_text(json.dumps(result, indent=2))
    for split, stats in report.items():
        if not stats["kept"] or (skip_invalid and not stats["objects"]):
            raise ValueError(f"No usable labeled objects in {split}. See {out / 'audit.csv'}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--strict-labels", action="store_true")
    a = p.parse_args()
    print(json.dumps(convert(a.data, a.output, a.strict_labels), indent=2))


if __name__ == "__main__":
    main()
