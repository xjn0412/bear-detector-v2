"""Streaming custom fine-tuning for BEAR v2. Checkpoints share the inference contract."""
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import json
import os
import random

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from faster_coco_eval import COCO, COCOeval_faster

from common import config, is_class_parameter
from transfer_augment import Augment, AdaptiveAugment
from transfer_recipe import multiplier, stage, uses_adaptive_schedule
from transfer_monitor import Monitor


class Images:
    def __init__(self, folder, records, original):
        self.folder, self.records, self.original = Path(folder), records, original

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path = self.folder / self.records[index]["file_name"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        if not self.original:
            image = cv2.resize(image, (640, 640))
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class Split:
    def __init__(self, root, folder, plan, train):
        self.train = train
        self.seed = plan.get("seed", 42)
        self.data = json.loads((root / ("train.json" if train else "val.json")).read_text())
        self.images = Images(folder, self.data["images"], train and (plan["tiny"] or plan.get("recipe")=="coco"))
        if not train:
            return
        groups = defaultdict(list)
        for a in self.data["annotations"]:
            if not a["iscrowd"]:
                groups[a["image_id"]].append(a)
        labels = []
        for im in self.images.records:
            w, h = im["width"], im["height"]
            boxes = []
            for a in groups[im["id"]]:
                x, y, width, height = a["bbox"]
                x1, y1 = max(x, 0), max(y, 0)
                x2, y2 = min(w, x+width), min(h, y+height)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Box outside image {im['file_name']}")
                boxes.append([a["category_id"], (x1+x2)/(2*w), (y1+y2)/(2*h),
                              (x2-x1)/w, (y2-y1)/h])
            labels.append(np.asarray(boxes, np.float32).reshape(-1, 5))
        if uses_adaptive_schedule(plan):
            objects = [groups[im["id"]] for im in self.data["images"]]
            self.augment = AdaptiveAugment(self.images, labels, plan, objects)
            return
        self.augment = Augment(self.images, labels, plan["tiny"], plan["flipud"],
                               plan["domain"] == "defect", plan["sparse"])
        self.augment.mosaic = plan["mosaic"]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        if self.train:
            return self.augment.run((i, self.seed+self.epoch*len(self)+i, self.strong, self.mix))
        return self.images[i], self.images.records[i]


def collate(rows):
    images, metadata = zip(*rows)
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2), metadata


def normalize(x, device):
    x = x.to(device, dtype=torch.float32, non_blocking=True).div_(255)
    return x.sub_(x.new_tensor([.485, .456, .406])[None, :, None, None]).div_(
        x.new_tensor([.229, .224, .225])[None, :, None, None])


class Forward(torch.nn.Module):
    def __init__(self, core, amp):
        super().__init__()
        self.core, self.amp = core, amp

    def forward(self, x, targets):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            feats = self.core.encoder(self.core.backbone(x))
            if isinstance(feats, tuple):
                feats = feats[0]
        return self.core.decoder([v.float() for v in feats], targets)


def optimizer(model, plan):
    groups = defaultdict(list)
    for k, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group = "detector"
        if k.startswith("backbone."):
            group = "vit" if k.startswith(("backbone.vit.", "backbone.dinov3.")) else "local"
        elif is_class_parameter(k):
            group = "head"
        groups[group, 0. if p.ndim < 2 else plan.get("weight_decay", 1e-4)].append(p)
    return torch.optim.AdamW([
        dict(params=ps, lr=plan["rates"][k], group=k, weight_decay=wd)
        for (k, wd), ps in groups.items()], fused=True)


@torch.no_grad()
def validate(model, loader, device, monitor):
    model.eval()
    gt = COCO()
    gt.dataset = loader.dataset.data
    gt.dataset.setdefault("info", {})
    gt.createIndex()
    parts = []
    for x, records in loader:
        normalized = normalize(x, device)
        monitor.before_forward()
        out = model(normalized)
        monitor.after_forward()
        logits = out["pred_logits"]
        scores, indices = logits.sigmoid().flatten(1).topk(300)
        c = logits.shape[-1]
        boxes = out["pred_boxes"].gather(1, (indices//c).unsqueeze(-1).expand(-1, -1, 4))
        center, half = boxes[..., :2], boxes[..., 2:]/2
        lo, hi = (center-half).clamp(0, 1), (center+half).clamp(0, 1)
        xywh = torch.cat([lo, hi-lo], -1)
        xywh *= boxes.new_tensor([[r["width"], r["height"]]*2 for r in records])[:, None]
        ids = torch.tensor([r["id"] for r in records], device=device, dtype=torch.float64)
        parts.append(torch.cat([ids[:, None, None].expand(-1, 300, 1), xywh,
                                scores[..., None], (indices % c)[..., None]], -1).reshape(-1, 7).cpu())
    array = torch.cat(parts).numpy()
    monitor.array = array
    if not np.isfinite(array).all():
        raise FloatingPointError("Non-finite validation predictions")
    array = array[(array[:, 3] > 0) & (array[:, 4] > 0)]
    if not len(array):
        return 0., 0.
    ev = COCOeval_faster(gt, gt.loadRes(array), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    ap, ap50 = [float(v)*100 for v in ev.stats[:2]]
    if not (0 <= ap <= 100 and 0 <= ap50 <= 100):
        raise ValueError("Validation needs labeled objects in the configured classes")
    return ap, ap50


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def restore_best(out, model, optimizer, live, streams):
    """Restore the best validation state on all ranks, leaving the schedule and patience clock intact."""
    best = torch.load(out/"best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"], strict=True)
    optimizer.state.clear()
    for stream in streams:
        for key, value in stream.items():
            value.copy_(live[key])


def train(root, precision, resume, limit=None, every=10):
    plan = json.loads((root/"recipe.json").read_text())
    out = root/"training"
    out.mkdir(exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    cv2.setNumThreads(1)
    seed = plan.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg = config(root/"config.yml")
    model, criterion = cfg.model, cfg.criterion.to(device)
    path = Path(resume).resolve() if resume else root/"initial.pth"
    if resume and (path.parent != out or path.name != "last.pth"):
        raise ValueError("Resume from training/last.pth in this run")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    if plan.get("multiscale") and hasattr(model.backbone, "enable_multiscale"):
        model.backbone.enable_multiscale()
    model.to(device)
    opt = optimizer(model, plan)
    amp = precision != "fp32" and torch.cuda.is_bf16_supported()
    net = Forward(model, amp)
    live = {}
    if plan["ema_window"]:
        live.update({k: p for k, p in model.named_parameters() if p.requires_grad})
        live.update({k: b for k, b in model.named_buffers()
                     if k.endswith((".running_mean", ".running_var"))})
    shadow = {k: p.detach().clone() for k, p in live.items()}
    slow = {k: v.clone() for k,v in shadow.items()} if plan.get("second_ema_window") else {}
    best, best_epoch, start, clean = -1., 0, 0, False
    if resume:
        opt.load_state_dict(ck["optimizer"])
        for k, v in shadow.items():
            v.copy_(ck["ema"]["module"][k])
        for k, v in slow.items():
            v.copy_(ck["slow_ema"][k])
        best, best_epoch, start, clean = ck["best"], ck["best_epoch"], ck["last_epoch"]+1, ck["clean"]
    del ck
    batch = plan["batch"]
    auto = plan.get("batch_mode") == "auto"
    if batch < world or batch % world:
        raise ValueError("Global batch must be divisible by the GPU count")
    folder = cfg.yaml_cfg["train_dataloader"]["dataset"]["img_folder"]
    train_set = Split(root, folder, plan, True)
    if auto:
        # DEIM loss contains collectives. A rank-local probe OOM must never
        # strand a peer inside an all_reduce or a DDP backward.
        from physical_batch import probe, apply_limits
        capacity = probe(net, criterion, opt, train_set, plan, device, world, start)
    if world > 1:
        dist.init_process_group(backend="nccl")
    if auto:
        limits = [capacity]
        if world > 1:
            local = torch.tensor([capacity], device=device, dtype=torch.int64)
            gathered = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(gathered, local)
            limits = [t.item() for t in gathered]
        apply_limits(plan, limits)
        if rank == 0:
            print(f"Safe images per GPU {limits} | using {plan['micro_batch']} on all ranks",
                  flush=True)
    acc = plan.get("accumulate", 1)
    if not acc or acc < 1 or batch % (world*acc):
        raise ValueError("Global batch must be divisible by GPUs times accumulate")
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank],
                                                        find_unused_parameters=True)
    if rank == 0 and "batch_mode" in plan:
        plan.update(micro_batch=batch//(world*acc), world_size=world)
        tmp = root / "recipe.json.tmp"
        tmp.write_text(json.dumps(plan, indent=2))
        tmp.replace(root / "recipe.json")

    def loader(split, size):
        folder = cfg.yaml_cfg[split+"_dataloader"]["dataset"]["img_folder"]
        dataset = train_set if split == "train" else Split(root, folder, plan, False)
        return DataLoader(dataset, batch_size=size, num_workers=2, collate_fn=collate,
                          pin_memory=True, drop_last=split == "train", sampler=order if split == "train" else None)
    order = []
    tr = loader("train", batch//(world*acc))
    if rank == 0:
        val = loader("val", min(batch//(world*acc), 8))
        print("BEAR precision", "BF16 + FP32 decoder" if amp else "FP32", flush=True)
    monitor = Monitor(limit, every)
    monitor.setup(plan, rank, world, device, out, tr, val if rank == 0 else None, start)
    if rank == 0:
        print(f"Recipe {plan['recipe']} | EMA window {plan['ema_window']} | global batch {batch} "
              f"| {batch//(world*acc)} images/GPU x {world} GPU(s) x {acc} accumulation | {plan['steps']} steps", flush=True)
    for epoch in range(start, monitor.limit):
        if plan["patience"] and epoch-best_epoch >= plan["patience"]:
            break
        shuffled = list(range(len(tr.dataset)))
        random.Random(seed+epoch).shuffle(shuffled)
        order[:] = shuffled[:plan["steps"]*batch][rank::world]
        previous = clean
        clean, tr.dataset.strong, tr.dataset.mix = stage(plan, epoch, best_epoch, clean)
        if clean and not previous and uses_adaptive_schedule(plan) and best_epoch:
            restore_best(out, model, opt, live, (shadow, slow))
            if rank == 0:
                print(f"Restored best epoch {best_epoch} for clean training. Reset optimizer moments.", flush=True)
        tr.dataset.epoch = epoch
        monitor.begin(epoch+1, clean)
        net.train()
        criterion.train()
        opt.zero_grad(set_to_none=True)
        for j, (images, labels) in enumerate(tr):
            step = epoch*plan["steps"] + j//acc
            factor = multiplier(plan, step, clean)
            for group in opt.param_groups:
                group["lr"] = plan["rates"][group["group"]] * factor
            packed = torch.from_numpy(np.concatenate(labels)).to(device)
            targets = [dict(labels=t[:, 0].long(), boxes=t[:, 1:].contiguous())
                       for t in packed.split([len(b) for b in labels])]
            x = normalize(images, device)
            if tr.dataset.strong and plan.get("multiscale"):
                side = random.Random(seed+step).choice(range(480,801,32))
                if side != 640:
                    x = torch.nn.functional.interpolate(x, size=(side,side), mode="bilinear", align_corners=False)
            update = (j+1) % acc == 0
            context = net.no_sync() if world > 1 and not update else nullcontext()
            with context:
                outputs = net(x, targets)
                components = criterion(outputs, targets, epoch=epoch)
                loss = sum(components.values())
                monitor.add(components, loss, len(packed))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                (loss/acc).backward()
                del outputs, components, loss, x
            if update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), plan.get("clip_norm", 1.), error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if shadow:
                    with torch.no_grad():
                        for stream, window in ((shadow, plan["ema_window"]), (slow, plan.get("second_ema_window"))):
                            if stream:
                                torch._foreach_lerp_(list(stream.values()), list(live.values()),
                                                     max(1/window, 5/(step+5)))
                monitor.progress(j//acc+1, plan["steps"], factor)
        if rank == 0:
            # Swap parameters and running statistics only. Preserve fixed anchor sentinels.
            original = {k: v.data for k, v in live.items()}
            scores = {}
            try:
                for name, stream in ([("ema", shadow), ("slow", slow)] if slow else [("ema" if shadow else "raw", shadow)]):
                    for k, v in live.items():
                        v.data = stream[k]
                    monitor.start_val()
                    ap, ap50 = validate(model, val, device, monitor)
                    monitor.finish_val(val)
                    scores[name] = (ap, ap50, monitor.metrics.copy())
                    if ap > best:
                        best, best_epoch = ap, epoch+1
                        save(out/"best.pth", dict(model=model.state_dict(), last_epoch=epoch, val_ap=ap, source=name))
            finally:
                for k, v in live.items():
                    v.data = original[k]
            selected = max(scores, key=lambda k: scores[k][0])
            ap, ap50, monitor.metrics = scores[selected]
            state = dict(model=model.state_dict(), last_epoch=epoch, optimizer=opt.state_dict(),
                         best=best, best_epoch=best_epoch, clean=clean)
            if shadow:
                state["ema"] = {"module": {**state["model"], **shadow}}
            if slow:
                state["slow_ema"] = slow
            save(out/"last.pth", state)
            row = dict(epoch=epoch+1, val_ap=ap, val_ap50=ap50, best_epoch=best_epoch,
                       best_ap=best, head_lr=plan["rates"]["head"]*factor, clean=clean)
            if slow:
                row.update(val_ema_ap=scores["ema"][0], val_slow_ap=scores["slow"][0], selected=selected)
            with (out/"metrics.jsonl").open("a") as f:
                print(json.dumps({**row, **monitor.metrics}), file=f)
            monitor.report(row)
        if world > 1:
            winner = torch.tensor([best_epoch], device=device)
            dist.broadcast(winner, src=0)
            best_epoch = int(winner.item())
    if world > 1:
        dist.destroy_process_group()
    if rank == 0 and monitor.epoch > start:
        monitor.summary(best_epoch, best)
        saved = torch.load(out/"best.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        del saved
        monitor.start_val()
        ap, ap50 = validate(model, val, device, monitor)
        monitor.finish_val(val, final=True)
        monitor.final(best_epoch, best, ap, ap50)
