"""Select a reproducible starting point using only the training split."""
import math
from statistics import median

SIZES = {"BearTinyBackbone": 0, "BearSmallBackbone": 1, "BearLargeBackbone": 2}


def choose(data, backbone, batch, epochs=None, lr=None, patience=20, recipe="auto",
           domain="general", flipud=False):
    if backbone not in SIZES:
        raise ValueError("Use recipe=legacy for backbones outside BEAR v2 T/S/L")
    size = SIZES[backbone]
    images = {im["id"]: im["width"] * im["height"] for im in data["images"]}
    n = len(images)
    if not 1 <= batch <= n or patience < 1 or (epochs is not None and epochs < 1):
        raise ValueError("Check batch, training image count, epochs and patience")
    if lr is not None and (not math.isfinite(lr) or lr <= 0):
        raise ValueError("lr0 must be finite and positive")
    ann = [a for a in data["annotations"] if not a.get("iscrowd")]
    if not ann or any(v <= 0 for v in images.values()):
        raise ValueError("Need trainable boxes and positive image dimensions")
    side = median(640 * math.sqrt(a["bbox"][2]*a["bbox"][3] / images[a["image_id"]])
                  for a in ann)
    negative = 1 - len({a["image_id"] for a in ann}) / n
    sparse, tiny = negative > .5, side < 32
    steps = n // batch
    tier = int(n >= 400) + int(n >= 1500)
    if domain not in ("general", "defect"):
        raise ValueError("Unknown domain")
    if recipe in ("auto", "transfer", "coco"):
        return plan26(size, n, batch, epochs, lr, patience, recipe == "coco",
                      domain, flipud, side, negative)
    # T/S showed the largest augmentation-only gains on tiny or dense objects.
    if recipe == "auto25":
        recipe = "tuned" if size < 2 and not sparse and (tiny or len(ann)/n >= 5) else "balanced"
    if recipe not in ("baseline", "cap", "tuned", "augment", "balanced") or domain not in ("general", "defect"):
        raise ValueError("Unknown training recipe or domain")
    # Compute reference rates first. The caller has already supplied the global
    # batch, so the number of distributed workers must not enter this ratio.
    reference_batch = (16, 16, 8)[size]
    base = (4e-4, 3e-4, 2e-4)[size]
    if recipe != "balanced":
        head = detector = base * (.5, .75, 1.)[tier]
        vit = local = head * (.2, .12, .06)[size] * (.4, .7, 1.)[tier]
        warm = min(250, steps * (2, 3, 4)[tier])
        horizon = (60, 80, 100)[tier]
        ema = max(15, min(250, steps * 2)) if recipe == "tuned" else 0
    else:
        head = base * (.8 if n < 400 else 1.)
        detector = head * (.4, .35, .30)[size]
        local = detector * (.35, .25, .2)[size]
        vit = (1.2e-5, 6e-6, 2.5e-6)[size] * (.65, .85, 1.)[tier]
        warm = min(400, max(40, steps * 4))
        horizon = max(36, min(90, round(60 * (32 / steps)**.32)))
        ema = max(15, min(250, steps * 2))
    if lr is not None:
        policy, scale = "manual", lr / head
    elif batch < reference_batch:
        policy, scale = "sqrt", math.sqrt(batch / reference_batch)
    else:
        policy, scale = "linear", batch / reference_batch
    rates = {k: v*scale for k, v in dict(head=head, detector=detector, local=local, vit=vit).items()}
    if lr is not None:
        rates["head"] = lr
    horizon = min(horizon, epochs) if epochs else horizon
    warm = min(warm, max(1, horizon * steps // 4))
    mosaic = 0. if sparse or tiny or n < 4 else (.12 if domain == "defect" else .25)
    return dict(recipe=recipe, size="TSL"[size], train_images=n, batch=batch, steps=steps,
                reference_batch=reference_batch, lr_policy=policy, lr_scale=scale,
                epochs=epochs or horizon+patience, horizon=horizon, warmup_steps=warm,
                rates=rates, ema_window=ema, patience=patience, median_side_px=side,
                clean_lr_cap=.25 if ema or recipe == "cap" else None,
                negative_fraction=negative, tiny=tiny, sparse=sparse, mosaic=mosaic,
                domain=domain, flipud=flipud, seed=42)


def plan26(size, n, batch, epochs, lr, patience, coco, domain, flipud, side, negative):
    steps = n // batch
    tiny, sparse = side < 32, negative > .5
    ref = 128 if coco else (16, 16, 8)[size]
    ratio = batch / ref
    scale = math.sqrt(ratio) if ratio < 1 else ratio
    backbone_scale = min(2., math.sqrt(ratio))
    if coco:
        head = detector = (1e-3, 5e-4, 4e-4)[size]
        local = (2e-4, 5e-5, 2e-5)[size]
        vit = (5e-5, 1e-5, 5e-6)[size]
        base = (132, 100, 60)[size]
        horizon = epochs or base
        flat = round(horizon * (64, 48, 29)[size] / base)
        clean = horizon - round(horizon * (12, 10, 8)[size] / base)
        start = round(horizon * 4 / base)
        warm, floor = 2000, .50
        mosaic, mixup = (.50, .60, .75)[size], (.15, .25, .40)[size]
        zoom, photo, crop = (.5, 1.5), .5, .8
        profile = 'coco'
    else:
        tier = sum(n >= threshold for threshold in (400, 1500, 5000, 20000))
        head = (4e-4, 3e-4, 2e-4)[size] * (.8, 1., 1., 1.1, 1.2)[tier]
        detector = (2.4e-4, 1.8e-4, 1.2e-4)[size] * (.7, .85, 1., 1.1, 1.2)[tier]
        factor = (.5, .75, 1., 1., 1.)[tier]
        local = (5.6e-5, 2.625e-5, 1.2e-5)[size] * factor
        vit = (1.2e-5, 6e-6, 2.5e-6)[size] * factor
        horizon = min(epochs or 200, (90, 70, 50, 45, 40)[tier])
        flat, clean, start = round(.45*horizon), round(.85*horizon), 0
        warm, floor = min(2000, 3*steps), (.2, .25, .35, .4, .5)[tier]
        if tiny:
            profile, mosaic, mixup, zoom, photo, crop = 'tiny', 0., 0., (1., 3.), .3, 0.
        elif n < 400:
            profile, mosaic, mixup, zoom, photo, crop = 'small', .2, 0., (.8, 1.4), .4, .3
        elif domain == 'defect':
            profile, mosaic, mixup, zoom, photo, crop = 'defect', .2, .05, (.8, 1.6), .3, .4
        else:
            profile, mosaic, mixup, zoom, photo, crop = 'general', .5, .15, (.6, 1.8), .5, .6
        if sparse:
            mosaic = mixup = 0.
    if lr is not None:
        scale = backbone_scale = lr / head
    rates = dict(head=lr or head*scale, detector=detector*scale,
                 local=local*backbone_scale, vit=vit*backbone_scale)
    if not all(math.isfinite(x) and x > 0 for x in rates.values()):
        raise ValueError("Invalid scaled learning rate")
    return dict(recipe="coco" if coco else "transfer", version="2.6", size="TSL"[size],
                train_images=n, batch=batch, steps=steps, reference_batch=ref,
                lr_policy="manual" if lr else "split", lr_scale=scale, backbone_scale=backbone_scale,
                epochs=horizon if coco else (epochs or 200), horizon=horizon,
                flat_epochs=flat, clean_epoch=max(1, clean), strong_start=start,
                warmup_steps=min(warm, horizon*steps//4), rates=rates, lr_floor=floor,
                clip_norm=.1, weight_decay=.000125 if coco and size==2 else .0001,
                ema_window=2500 if coco else max(15, min(250, steps*2)),
                second_ema_window=10000 if coco else 0, patience=None if coco else patience,
                median_side_px=side, negative_fraction=negative, tiny=tiny, sparse=sparse,
                profile=profile, mosaic=mosaic if n>=4 else 0., mixup=mixup if n>=2 else 0.,
                copy_paste=(.1,.15,.2)[size] if coco and n>=2 else 0.,
                zoom=zoom, photometric=photo, iou_crop=crop, multiscale=False,
                domain=domain, flipud=flipud, seed=42, clean_lr_cap=floor)


def stage(plan, epoch, best_epoch, was_clean):
    """Zero-based epoch, one-based best_epoch. Never move back out of the clean stage."""
    if plan.get('version') == '2.6':
        clean = was_clean or epoch >= plan['clean_epoch']
        if plan['patience']:
            stale = epoch - best_epoch
            # Reserve the last quarter of patience for a clean-stage attempt.
            clean |= (epoch >= max(12, plan['flat_epochs']) and stale >= max(1,plan['patience']//2))
            clean |= stale >= max(1,math.ceil(.75*plan['patience']))
        strong = not clean and epoch >= plan['strong_start']
        return clean, strong, strong and epoch < plan['flat_epochs']
    clean = was_clean or epoch >= round(.8*plan["horizon"]) or (epoch >= 12 and epoch-best_epoch >= 9)
    return clean, not clean, epoch < round(.5*plan["horizon"])


def multiplier(plan, step, clean):
    warm = plan["warmup_steps"]
    if plan.get("version") == "2.6":
        if step < warm:
            return ((step+1)/warm)**2
        if clean:
            return plan["lr_floor"]
        start = max(warm, plan["flat_epochs"]*plan["steps"])
        end = plan["clean_epoch"]*plan["steps"]
        fraction = min(1., max(0., (step-start)/max(1, end-start)))
        return plan["lr_floor"] + (1-plan["lr_floor"])*(1+math.cos(math.pi*fraction))/2
    if step < warm:
        return (step+1) / warm
    progress = min(1., (step-warm) / max(1, plan["horizon"]*plan["steps"]-warm))
    floor = .05 if plan["ema_window"] else .10
    value = floor + (1-floor) * (1+math.cos(math.pi*progress)) / 2
    # Older prepared runs store the clean ceiling implicitly via EMA.
    cap = plan.get("clean_lr_cap", .25 if plan["ema_window"] else None)
    return min(value, cap) if clean and cap is not None else value
