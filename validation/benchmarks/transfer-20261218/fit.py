"""Shared optimizer, augmentation and sample order. One dataset per process."""
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from models import build

PATIENCE = 10
SCHEDULE = 100
BATCH = 8


def pixels(folder, row):
    bgr = cv2.imread(str(folder / (row["sha256"] + Path(row["source"]).suffix)))
    return torch.from_numpy(cv2.resize(bgr, (640, 640))[:, :, ::-1].copy()).permute(2, 0, 1)


def normalize(x, name):
    x = x.float().div_(255)
    if name.startswith(("bear", "h2detr")):
        x = (x - x.new_tensor([.485, .456, .406]).view(1,3,1,1)) / x.new_tensor(
            [.229, .224, .225]).view(1,3,1,1)
    return x


def fit(name, dataset):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    rng = random.Random(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)
    folder = Path("data") / dataset
    data = json.loads((folder / "p10.json").read_text())
    records = data["train"]
    model, criterion, digest = build(name, len(data["names"]))
    model.train()
    yolo = name.startswith("yolo")
    if yolo:
        boundary = len(model.yaml["backbone"])
    groups = [[], []]
    for k, p in model.named_parameters():
        backbone = int(k.split(".")[1]) < boundary if yolo else k.startswith("backbone.")
        if p.requires_grad:
            groups[int(backbone)].append(p)
    rates = [2.5e-4, 5e-5]
    optimizer = torch.optim.AdamW([dict(params=g, lr=lr) for g,lr in zip(groups,rates)],
                                  weight_decay=1e-4, fused=True)
    images = torch.empty(len(records), 3, 640, 640, dtype=torch.uint8, device="cuda")
    for i, row in enumerate(records):
        images[i].copy_(pixels(folder, row))
    labels = [torch.tensor(row["boxes"], device="cuda", dtype=torch.float32).reshape(-1,5)
              for row in records]
    order = list(range(len(records)))
    steps = len(records) // BATCH
    n = steps * SCHEDULE
    warm = min(steps * 2, 250)
    from score import validation, gt_coco
    from faster_coco_eval import COCO
    val = dict(names=data["names"], eval=data["val"])
    gt = gt_coco(val, COCO)
    inputs = torch.stack([pixels(folder,r) for r in data["val"]]).pin_memory()
    stem = name+"-"+dataset
    log = Path("logs-p10")/(stem+".jsonl")
    save = Path("models-p10")/(stem+".pth")
    best, best_epoch, epoch = -1., 0, 0
    log.write_text("")
    while epoch-best_epoch < PATIENCE:
        model.train()
        start = time.monotonic()
        rng.shuffle(order)
        total = 0.
        for j in range(steps):
            step = epoch*steps + j
            factor = (step+1)/warm if step < warm else .55+.45*math.cos(math.pi*min(1., (step-warm)/(n-warm)))
            for group, lr in zip(optimizer.param_groups, rates):
                group["lr"] = lr * factor
            idx = order[j*BATCH:j*BATCH+BATCH]
            x = images[idx]
            ys = []
            for k, i in enumerate(idx):
                y = labels[i].clone()
                if rng.random() < .5:
                    x[k] = x[k].flip(-1)
                    y[:, 1] = 1 - y[:, 1]
                ys.append(y)
            x = normalize(x, name)
            optimizer.zero_grad(set_to_none=True)
            if yolo:
                rows = torch.cat(ys)
                batch = dict(img=x, cls=rows[:, :1], bboxes=rows[:, 1:].contiguous(),
                             batch_idx=torch.cat([t.new_full((len(t),), k) for k,t in enumerate(ys)]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.loss(batch)[0].sum()/BATCH
            else:
                targets = [dict(boxes=t[:,1:].contiguous(), labels=t[:,0].long()) for t in ys]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feats = model.encoder(model.backbone(x))
                    if isinstance(feats, tuple):
                        feats = feats[0]
                out = model.decoder([t.float() for t in feats], targets)
                loss = sum(criterion(out, targets, epoch=epoch).values())
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            if step == 0 or (j+1)%60 == 0:
                print("step", step+1, "loss", loss.item(), "elapsed", time.monotonic()-start)
        if yolo and hasattr(model.criterion, "update"):
            model.criterion.update()
        epoch += 1
        ap = validation(model, name, gt, inputs, val)
        if not 0 <= ap <= 100:
            raise ValueError(ap)
        if ap > best:
            best, best_epoch = ap, epoch
            torch.save(dict(model=model.state_dict(), source=digest, best_epoch=epoch,
                            val_ap=ap), save.with_suffix(".tmp"))
            save.with_suffix(".tmp").replace(save)
        row = dict(epoch=epoch, loss=round(total/steps,6), ap=ap, best=best_epoch,
                   seconds=round(time.monotonic()-start,2))
        with log.open("a") as f:
            print(json.dumps(row),file=f)
        print(stem,row)
    print("Early stop",epoch,"best",best_epoch,best)


if __name__ == "__main__":
    fit(*sys.argv[1:])
