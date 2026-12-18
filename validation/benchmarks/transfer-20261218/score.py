"""Evaluate one final checkpoint with pycocotools on the held-out split."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_convert, batched_nms

from fit import BATCH, normalize, pixels
from models import build


def gt_coco(data, engine=COCO):
    gt = engine()
    images, annotations = [], []
    for i, row in enumerate(data["eval"], 1):
        w, h = row["w"], row["h"]
        images.append(dict(id=i, width=w, height=h, file_name=row["source"]))
        for c, x, y, a, b in row["boxes"]:
            annotations.append(dict(id=len(annotations)+1, image_id=i, category_id=c+1,
                                    bbox=[(x-a/2)*w, (y-b/2)*h, a*w, b*h],
                                    area=a*b*w*h, iscrowd=0))
    gt.dataset = dict(images=images, annotations=annotations, info={},
                      categories=[dict(id=i, name=n) for i,n in enumerate(data["names"],1)])
    gt.createIndex()
    return gt


def decode(model, x, nc, yolo):
    out = model(x)
    if yolo:
        p = out[0]
        # Ultralytics 8.4.245 returns the dense head by default for these weights.
        assert p.shape[1] == 4 + nc
        b = box_convert(p[:, :4].transpose(1,2)/640, "cxcywh", "xyxy")
        score, cls = p[:, 4:].max(1)
        assert torch.isfinite(b).all() and torch.isfinite(score).all()
        result = p.new_zeros((len(x), 300, 6))
        for i in range(len(x)):
            keep = batched_nms(b[i], score[i], cls[i], .7)[:300]
            result[i, :len(keep), :4] = b[i, keep]
            result[i, :len(keep), 4] = score[i, keep]
            result[i, :len(keep), 5] = cls[i, keep]
        return result[:, :, :4], result[:, :, 4], result[:, :, 5].long()
    score, ix = out["pred_logits"].sigmoid().flatten(1).topk(300)
    b = out["pred_boxes"].gather(1, (ix//nc).unsqueeze(-1).expand(-1,-1,4))
    return box_convert(b, "cxcywh", "xyxy"), score, ix % nc


@torch.no_grad()
def validation(model, name, gt, inputs, val):
    import numpy as np
    from faster_coco_eval import COCOeval_faster
    model.eval()
    parts = []
    nc = len(val["names"])
    for pos in range(0,len(inputs),BATCH):
        rows = val["eval"][pos:pos+BATCH]
        x = inputs[pos:pos+BATCH].cuda(non_blocking=True)
        b, s, c = decode(model,normalize(x,name),nc,name.startswith("yolo"))
        boxes = box_convert(b.clamp(0,1),"xyxy","xywh")
        boxes *= boxes.new_tensor([[r["w"],r["h"]]*2 for r in rows])[:,None,:]
        ids = torch.arange(pos+1,pos+1+len(rows),device=x.device)[:,None].expand_as(s)
        parts.append(torch.cat([ids[:,:,None],boxes,s[:,:,None],c[:,:,None]+1],dim=2).reshape(-1,7))
    array = torch.cat(parts).cpu().numpy().astype(np.float64)
    assert np.isfinite(array).all()
    array = array[(array[:,3]>0)&(array[:,4]>0)]
    if not len(array):
        return 0.
    ev = COCOeval_faster(gt,gt.loadRes(array),"bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return float(100*ev.stats[0])


@torch.no_grad()
def score(name, dataset):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)
    folder = Path("data") / dataset
    data = json.loads((folder / "p10.json").read_text())
    nc = len(data["names"])
    model, _, digest = build(name, nc)
    stem = f"{name}-{dataset}"
    path = Path("models-p10")/(stem+".pth")
    state = torch.load(path, map_location="cpu", weights_only=True)
    curve = [json.loads(r) for r in (Path("logs-p10")/(stem+".jsonl")).read_text().splitlines()]
    assert state["source"] == digest and len(curve)-state["best_epoch"] == 10
    assert state["val_ap"] == max(r["ap"] for r in curve)
    state.update(curve=curve, epochs=len(curve), steps=len(curve)*(len(data["train"])//BATCH))
    model.load_state_dict(state.pop("model"), strict=True)
    model.eval()
    gt = gt_coco(data)
    predictions = []
    for pos in range(0, len(data["eval"]), BATCH):
        rows = data["eval"][pos:pos+BATCH]
        x = torch.stack([pixels(folder, r) for r in rows]).cuda()
        boxes, scores, labels = decode(model, normalize(x, name), nc, name.startswith("yolo"))
        assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
        assert labels.min() >= 0 and labels.max() < nc
        for i, (r, b, s, c) in enumerate(zip(rows, boxes.cpu(), scores.cpu(), labels.cpu()), pos+1):
            xywh = box_convert(b.clamp(0, 1), "xyxy", "xywh")
            xywh *= torch.tensor([r["w"], r["h"]]*2)
            for coords, conf, label in zip(xywh.tolist(), s.tolist(), c.tolist()):
                if coords[2] > 0 and coords[3] > 0:
                    predictions.append(dict(image_id=i, category_id=label+1, bbox=coords, score=conf))
    metric = COCOeval(gt, gt.loadRes(predictions), "bbox")
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
    for i, cls in enumerate(data["names"]):
        precision = metric.eval["precision"][:, :, i, 0, -1]
        print("Per-class AP", cls, precision[precision > -1].mean()*100)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(model=name, dataset=dataset, held_out=len(gt.imgs), boxes=len(gt.anns),
                  sha256=sha, ap=100*metric.stats[0], ap50=100*metric.stats[1],
                  ap75=100*metric.stats[2], **state)
    print(stem, result)
    Path(f"results-p10/{stem}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    score(*sys.argv[1:])
