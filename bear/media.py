"""Bounded-memory image, directory and video inference."""
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .trackers import Association, capture_p3

IMAGES = {".bmp", ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def _read(source, stack):
    if isinstance(source, Image.Image):
        yield "image", source.convert("RGB"), None
        return
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir() or path.suffix.lower() in IMAGES:
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGES) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No images found in {path}")
        for p in files:
            with Image.open(p) as im:
                yield str(p), ImageOps.exif_transpose(im).convert("RGB"), None
        return
    import cv2
    video = cv2.VideoCapture(str(path))
    stack.callback(video.release)
    if not video.isOpened():
        raise ValueError(f"Cannot open video {path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        yield str(path), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), fps


def _draw(image, rows):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for row in rows:
        label = f"{row['name']} {row['score']:.2f}"
        if "track_id" in row:
            label = f"#{row['track_id']} {label}"
        x, y, x2, y2 = row["xyxy"]
        draw.rectangle((x, y, x2, y2), outline="#32e7ac", width=3)
        draw.text((x, max(0, y - 16)), label, fill="white", stroke_width=2, stroke_fill="black")
    return canvas


def frames(model, source, conf, device, folder, tracker, half):
    import torch
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    transform = Compose([Resize((640, 640)), ToTensor(),
                         Normalize([.485, .456, .406], [.229, .224, .225])])
    backend, device = model._load(device, half)
    with ExitStack() as stack:
        writer = None
        count = 0
        if folder:
            folder.mkdir(parents=True)
            log = stack.enter_context((folder / "results.jsonl").open("w", encoding="utf-8"))
        for count, (path, image, fps) in enumerate(_read(source, stack), 1):
            w, h = image.size
            with torch.inference_mode(), capture_p3(backend, getattr(tracker, "needs_p3", False)) as p3:
                labels, boxes, scores = backend(transform(image)[None].to(device),
                                                torch.tensor([[w, h]], device=device))
            labels, boxes, scores = (v[0].cpu().numpy() for v in (labels, boxes, scores))
            boxes = boxes.clip(0, [w, h, w, h])
            if isinstance(tracker, Association):
                with torch.inference_mode():
                    boxes, scores, labels, selected = tracker.associate(
                        boxes, scores, labels, image, fps, p3[0] if p3 else None)
                p3.clear()
            elif tracker:
                selected = tracker.update(boxes, scores, labels)
            else:
                valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
                selected = [(i, None) for i in np.flatnonzero(valid & (scores >= conf))]
            rows = []
            for i, tid in selected:
                index = int(labels[i])
                info = model.names[index]
                row = dict(class_index=index, name=info["name"], category_id=info["category_id"],
                           score=float(scores[i]), xyxy=boxes[i].tolist())
                if tid is not None:
                    row["track_id"] = tid
                rows.append(row)
            record = dict(source=path, frame=count, width=w, height=h, detections=rows)
            if folder:
                canvas = _draw(image, rows)
                if fps is None:
                    target = folder / f"{count:06d}-{Path(path).stem}.jpg"
                    canvas.save(target, quality=94)
                else:
                    import cv2
                    target = folder / "video.mp4"
                    if writer is None:
                        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (w, h))
                        stack.callback(writer.release)
                        if not writer.isOpened():
                            raise RuntimeError("OpenCV could not create the MP4 writer")
                    writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
                record["output"] = str(target)
                print(json.dumps(record, ensure_ascii=False), file=log)
            yield record
        if not count:
            raise ValueError("Source contained no readable frames")
