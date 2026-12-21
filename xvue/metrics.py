import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def curve(path, title, xname, yname, x, y):
    img = Image.new("RGB", (900, 560), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    draw.text((76, 22), title, fill="#123950", font=ImageFont.load_default(size=24))
    xmax = max(1.0, float(max(x)))
    ymax = max(1.0, float(max(y)))
    for k in range(6):
        px, py = 86 + k * 150, 480 - k * 80
        draw.line((86, py, 836, py), fill="#cedce2")
        draw.line((px, 80, px, 480), fill="#e5edef")
        draw.text((px, 500), f"{xmax * k / 5:.3g}", anchor="mm", fill="#263c4a", font=font)
        draw.text((73, py), f"{ymax * k / 5:.3g}", anchor="rm", fill="#263c4a", font=font)
    draw.text((455, 536), xname, anchor="mm", fill="#263c4a", font=font)
    draw.text((86, 54), yname, fill="#263c4a", font=font)
    pts = [(86 + 750 * float(a) / xmax, 480 - 400 * float(b) / ymax) for a, b in zip(x, y)]
    if len(pts) > 1:
        draw.line(pts, fill="#057f87", width=4)
    else:
        a, b = pts[0]
        draw.ellipse((a - 5, b - 5, a + 5, b + 5), fill="#057f87")
    img.save(path)


def iou(a, b):
    x, y, w, h = b
    inter = max(0, min(x + w, a[2]) - max(x, a[0])) * max(0, min(y + h, a[3]) - max(y, a[1]))
    return inter / max(w * h + (a[2] - a[0]) * (a[3] - a[1]) - inter, 1e-10)


def match(dets, targets):
    unmatched = set(range(len(targets)))
    for d in sorted(dets, key=lambda obj: -obj["score"]):
        candidates = [
            (iou(d["xyxy"], targets[j]["bbox"]), j)
            for j in unmatched
            if targets[j]["category_id"] == d["category_id"]
        ]
        overlap, index = max(candidates, default=(0, None))
        d["tp"] = overlap >= 0.5
        if d["tp"]:
            unmatched.remove(index)
    return sorted(unmatched)


def measure(data, preds, folder, scores, nt, conf):
    points = np.linspace(0, 1, 101)
    ap = ap50 = 0.0
    pr = np.zeros(101)
    if preds and nt:
        gt = COCO()
        gt.dataset = data
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(preds), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        ap, ap50 = ev.stats[:2]
        pm = ev.eval["precision"][0, :, :, 0, -1]
        pr = np.maximum(pm, 0).sum(1) / np.maximum((pm >= 0).sum(1), 1)
    scores.sort(reverse=True, key=lambda t: t[0])
    vals = np.array([s for s, _ in scores], dtype=float)
    counts = np.r_[0, np.cumsum([ok for _, ok in scores])]

    def stats(t):
        n = np.searchsorted(-vals, -t, side="right")
        tp = int(counts[n])
        return tp / max(1, n), tp / max(1, nt), 2 * tp / max(1, n + nt)

    p, r, _ = stats(conf)
    curve(
        folder / "BoxPR_curve.png",
        "Box precision and recall at IoU 0.50",
        "Recall",
        "Precision",
        points,
        pr,
    )
    curve(
        folder / "BoxF1_curve.png",
        "Box F1 at IoU 0.50",
        "Confidence",
        "F1",
        points,
        [stats(t)[2] for t in points],
    )
    return {
        "box": {
            "precision": float(p),
            "recall": float(r),
            "map50": float(ap50),
            "map50-95": float(ap),
        },
        "confidence": conf,
        "ground_truth_count": nt,
        "has_labels": bool(nt),
    }


def assess(model, folder, data, metrics, device, conf, out=None):
    metrics.mkdir(parents=True, exist_ok=True)
    if out:
        vis = out / "test/vis_bad_cases"
        vis.mkdir(parents=True, exist_ok=True)
    by_id = defaultdict(list)
    for a in data["annotations"]:
        by_id[a["image_id"]].append(a)
    preds, scores, cases, results = [], [], [], []
    for im in data["images"]:
        idx = im["id"]
        path = folder / im["file_name"]
        with Image.open(path) as f:
            img = f.convert("RGB")
        dets = model.predict(img, device=device, conf=min(0.001, conf))[0]["detections"]
        gt = by_id[idx]
        match(dets, gt)
        kept = []
        for d in dets:
            x, y, x2, y2 = d["xyxy"]
            scores.append((d["score"], d.pop("tp")))
            pred = dict(
                image_id=idx,
                category_id=d["category_id"],
                bbox=[x, y, x2 - x, y2 - y],
                score=d["score"],
            )
            preds.append(pred)
            if d["score"] >= conf:
                kept.append(dict(d, bbox=pred["bbox"]))
        if not out:
            continue
        missed = match(kept, gt)
        false = [d for d in kept if not d.pop("tp")]
        results.append(dict(im, image_id=idx, detections=kept))
        if missed or false:
            draw = ImageDraw.Draw(img)
            for j in missed:
                x, y, w, h = gt[j]["bbox"]
                draw.rectangle((x, y, x + w, y + h), outline="#ffb800", width=3)
                draw.text(
                    (x, y),
                    "FN " + str(gt[j]["category_id"]),
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
            for d in false:
                draw.rectangle(d["xyxy"], outline="#f83254", width=3)
                draw.text(
                    tuple(d["xyxy"][:2]),
                    f"FP {d['category_id']} {d['score']:.2f}",
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
            img.save(vis / f"{idx}.jpg", quality=92)
            cases.append(
                dict(
                    image_id=idx,
                    file_name=im["file_name"],
                    false_positives=false,
                    false_negatives=[gt[j] for j in missed],
                    preview=f"vis_bad_cases/{idx}.jpg",
                )
            )
    report = measure(data, preds, metrics, scores, len(data["annotations"]), conf)
    if out:
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False))
        (out / "test/bad_cases_summary.json").write_text(json.dumps(cases, ensure_ascii=False))
        (metrics / "test_metrics_summary.json").write_text(json.dumps(report))
    else:
        (metrics / "val_metrics_summary.json").write_text(json.dumps(report))
    print(report, flush=True)
