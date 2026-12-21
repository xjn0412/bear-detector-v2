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
    # T/S showed the largest augmentation-only gains on tiny or dense objects.
    if recipe == "auto":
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


def multiplier(plan, step, clean):
    warm = plan["warmup_steps"]
    if step < warm:
        return (step+1) / warm
    progress = min(1., (step-warm) / max(1, plan["horizon"]*plan["steps"]-warm))
    floor = .05 if plan["ema_window"] else .10
    value = floor + (1-floor) * (1+math.cos(math.pi*progress)) / 2
    # Older prepared runs store the clean ceiling implicitly via EMA.
    cap = plan.get("clean_lr_cap", .25 if plan["ema_window"] else None)
    return min(value, cap) if clean and cap is not None else value
