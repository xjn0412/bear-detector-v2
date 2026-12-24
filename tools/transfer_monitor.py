"""Distributed training means and rank-zero validation diagnostics for BEAR."""

import csv
import datetime
import json
import time


def diagnostics(array, data):
    """Report macro precision and recall at the global maximum of mean F1."""
    from bear.validation import matched_scores, operating_point

    annotations = data["annotations"]
    targets = (a["category_id"] for a in annotations if not a.get("iscrowd"))
    metrics, _ = operating_point(*matched_scores(array, annotations), targets)
    return metrics


def append_epoch(path, info):
    """Keep existing columns aligned when resuming pre-max-F1 runs."""
    fields = list(info)
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            old = reader.fieldnames
            fields = old + [key for key in fields if key not in old]
            if old != fields:
                rows = list(reader)
                if "confidence" not in old:
                    for row in rows:
                        row.update(confidence=0.25, precision_micro_025=row["precision"],
                                   recall_micro_025=row["recall"])
        if old != fields:
            tmp = path.with_suffix(".csv.tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(path)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(info)


def duration(seconds):
    return str(datetime.timedelta(seconds=round(seconds)))


class Monitor:
    names = ("loss", "cls", "bbox", "giou", "fgl", "ddf", "other", "instances")

    def __init__(self, limit, every):
        self.limit, self.every = limit, every

    def setup(self, plan, rank, world, device, out, tr, val, start=0):
        self.start = self.epoch = start
        import torch

        self.t = torch
        self.plan, self.rank, self.world, self.device, self.out = plan, rank, world, device, out
        self.limit = min(self.limit or plan["epochs"], plan["epochs"])
        self.started = time.perf_counter()
        if rank == 0:
            data = val.dataset.data
            self.counts = dict(
                train_images=len(tr.dataset),
                val_images=len(data["images"]),
                val_instances=len(data["annotations"]),
            )
            print(
                f"Training up to {self.limit} epochs, unchanged {plan['horizon']}-epoch LR horizon. "
                "Macro P/R at maximum mean F1, IoU >= 0.50. AP uses the original BEAR evaluator.",
                flush=True,
            )
            print(
                "Loss columns include weighted auxiliary terms. GPU memory is peak allocated per busiest rank.",
                flush=True,
            )

    def begin(self, epoch, clean):
        if clean and not getattr(self, "clean", False) and self.rank == 0:
            print(
                f"Clean stage starts at epoch {epoch}. LR ceiling as fraction of peak: {self.plan.get('clean_lr_cap', 0.25 if self.plan['ema_window'] else None) or 'off'}"
            )
        self.epoch, self.clean = epoch, clean
        self.t.cuda.reset_peak_memory_stats(self.device)
        self.sums = self.t.zeros(len(self.names), device=self.device)
        self.clock = time.perf_counter()
        if self.rank == 0:
            print(f"\nEpoch {epoch}/{self.limit} | clean={clean}", flush=True)
            print(
                "Progress      Steps     GPU GiB    loss      cls     bbox     giou      fgl      ddf    other   inst/step    it/s   epoch ETA",
                flush=True,
            )

    def add(self, items, total, instances):
        groups = [[] for _ in range(7)]
        acc = getattr(self, "plan", {}).get("accumulate", 1)
        self.sums[0].add_(total.detach().reshape(()) / acc)
        for name, v in items.items():
            k = name.lower().removeprefix("loss_").split("_")[0]
            i = {
                "mal": 1,
                "cls": 1,
                "vfl": 1,
                "focal": 1,
                "ce": 1,
                "bbox": 2,
                "giou": 3,
                "fgl": 4,
                "ddf": 5,
            }.get(k, 6)
            groups[i].append(v.detach().reshape(()))
        for i, group in enumerate(groups):
            if group:
                self.sums[i].add_((group[0] if len(group) == 1 else self.t.stack(group).sum()) / acc)
        self.sums[-1].add_(instances)

    def progress(self, j, n, factor):
        if j != 1 and j != n and j % self.every:
            return
        t = self.t
        totals = self.sums.clone()
        peak = t.tensor(t.cuda.max_memory_allocated(self.device) / 2**30, device=self.device)
        if self.world > 1:
            t.distributed.all_reduce(totals)
            t.distributed.all_reduce(peak, op=t.distributed.ReduceOp.MAX)
        if self.rank:
            return
        vals = totals.tolist()
        vals = [x / (self.world * j) for x in vals[:-1]] + [vals[-1] / j]
        mem = peak.item()
        elapsed = max(time.perf_counter() - self.clock, 1e-6)
        bar = "#" * (10 * j // n) + "-" * (10 - 10 * j // n)
        print(
            f"[{bar}] {j:4d}/{n:<4d} {mem:8.2f} "
            + "".join(f"{v:9.3f}" for v in vals[:-1])
            + f"{vals[-1]:11.1f} {j / elapsed:7.2f}   {duration(elapsed * (n - j) / j)}",
            flush=True,
        )
        if j == n:
            self.stats = dict(zip(self.names, vals))
            self.stats.update(gpu_gib=mem, train_s=elapsed, images_s=j * self.plan["batch"] / elapsed)
            self.stats.update({k + "_lr": v * factor for k, v in self.plan["rates"].items()})

    def start_val(self):
        self.events = []
        self.array = None
        self.val_clock = time.perf_counter()

    def before_forward(self):
        start = self.t.cuda.Event(enable_timing=True)
        end = self.t.cuda.Event(enable_timing=True)
        self.events.append((start, end))
        start.record()

    def after_forward(self):
        self.events[-1][1].record()

    def finish_val(self, val, final=False):
        data = val.dataset.data
        self.t.cuda.synchronize(self.device)
        speed = sum(a.elapsed_time(b) for a, b in self.events) / len(data["images"])
        self.metrics = diagnostics(self.array, data)
        self.metrics.update(forward_ms_img=speed, val_s=time.perf_counter() - self.val_clock)
        if final:
            try:
                preview(self.out, val.dataset, self.array, data, self.metrics["confidence"])
            except Exception as e:
                print("Optional validation preview unavailable:", e)
        self.array = None

    def report(self, row):
        elapsed = time.perf_counter() - self.started
        stale = self.epoch - row["best_epoch"]
        m = self.metrics
        info = {**row, **self.counts, **self.stats, **m, "stale": stale, "elapsed_s": elapsed}
        append_epoch(self.out / "results.csv", info)
        print(
            f"Val {self.counts['val_images']} images / {self.counts['val_instances']} objects | "
            f"P {m['precision']:.4f} R {m['recall']:.4f} | "
            f"F1 {m['f1']:.4f} conf {m['confidence']:.6g} | mAP50 {row['val_ap50']:.2f}%  mAP50-95 {row['val_ap']:.2f}%"
        )
        print(
            f"Head LR {row['head_lr']:.6g} | best {row['best_ap']:.2f}% @ {row['best_epoch']} | "
            f"patience {stale}/{self.plan['patience'] or 'off'} | {self.stats['images_s']:.1f} train img/s | "
            f"{m['forward_ms_img']:.2f} ms/img forward | elapsed {duration(elapsed)} | "
            f"ETA to cap {duration(elapsed * (self.limit - self.epoch) / (self.epoch - self.start))}",
            flush=True,
        )

    def summary(self, best_epoch, best):
        self.reason = (
            "early stopping"
            if self.plan["patience"] and self.epoch - best_epoch >= self.plan["patience"]
            else "test limit"
            if self.limit < self.plan["epochs"]
            else "epoch limit"
        )
        print(
            f"\nStopped ({self.reason}) after {self.epoch} epochs. Revalidating best.pth from epoch {best_epoch}.",
            flush=True,
        )

    def final(self, epoch, best, ap, ap50):
        elapsed = time.perf_counter() - self.started
        report = dict(
            best_epoch=epoch,
            best_ap=best,
            revalidated_ap=ap,
            revalidated_ap50=ap50,
            elapsed_s=elapsed,
            epochs=self.epoch,
            reason=self.reason,
            selection="max_mean_f1",
            iou=0.50,
            **self.counts,
            **self.metrics,
        )
        (self.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"Best recheck | mAP50 {ap50:.3f}% | mAP50-95 {ap:.3f}% | "
            f"P {self.metrics['precision']:.4f} R {self.metrics['recall']:.4f} | "
            f"F1 {self.metrics['f1']:.4f} conf {self.metrics['confidence']:.6g} | "
            f"{self.metrics['forward_ms_img']:.2f} ms/img forward | total {duration(elapsed)}"
        )
        if abs(ap - best) > 0.01:
            print("WARNING: revalidated AP differs from saved AP by more than 0.01 point.")
        try:
            plot(self.out, self.metrics)
        except Exception as e:
            print("Optional results plot unavailable:", e)
        print("Results:", self.out, flush=True)


def plot(out, metrics):
    """Create a compact training history and macro validation summary with pooled counts."""
    from PIL import Image, ImageDraw, ImageFont

    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    im = Image.new("RGB", (1200, 820), "#f2f5f9")
    pen = ImageDraw.Draw(im)
    navy = "#142a45"

    def label(x, y, text, size=18, color=navy):
        pen.text((x, y), text, font=ImageFont.load_default(size=size), fill=color)

    label(32, 22, "BEAR v2   /   Training history", 30)
    label(890, 32, f"{len(rows)} epochs   |   validation", 18)
    for i, (key, title, color) in enumerate(
        [
            ("loss", "Mean training loss", "#006d77"),
            ("head_lr", "Head learning rate", "#006d77"),
            ("val_ap", "Validation mAP50-95 (%)", "#2155b0"),
            ("val_ap50", "Validation mAP50 (%)", "#2155b0"),
        ]
    ):
        x, y = 30 + (i % 2) * 580, 80 + (i // 2) * 240
        pen.rounded_rectangle((x, y, x + 560, y + 220), 12, fill="white")
        seq = [float(r[key]) for r in rows]
        low, high = min(seq), max(seq)
        label(x + 20, y + 12, title, 21)
        label(x + 390, y + 15, f"last {seq[-1]:.5g}", 17, color)
        for k in range(3):
            yy = y + 60 + k * 54
            pen.line((x + 116, yy, x + 532, yy), fill="#dde4ed")
            label(x + 14, yy - 10, f"{high - (high - low) * k / 2:.4g}", 15)
        pts = [
            (
                x + 116 + j * 416 / max(1, len(seq) - 1),
                y + 60 + 108 * (high - v) / (high - low) if high > low else y + 114,
            )
            for j, v in enumerate(seq)
        ]
        if len(pts) > 1:
            pen.line(pts, fill=color, width=3)
        for xx, yy in pts:
            pen.ellipse((xx - 2, yy - 2, xx + 2, yy + 2), fill=color)
        label(x + 113, y + 184, "Epoch 1", 15)
        if len(seq) > 1:
            label(x + 455, y + 184, f"Epoch {len(seq)}", 15)
    pen.rounded_rectangle((30, 560, 1170, 795), 12, fill="white")
    label(50, 580, "Best checkpoint   /   Detection counts", 22)
    label(50, 625, f"Max mean F1  {metrics['f1']:.4f}    Conf  {metrics['confidence']:.6g}    IoU  0.50", 18)
    label(50, 673, f"Macro precision  {metrics['precision']:.3f}     Recall  {metrics['recall']:.3f}", 20)
    label(50, 738, "Background-to-background counts are undefined for detection.", 15)
    for i, txt in enumerate(["Actual object", "Actual background"]):
        label(746 + 195 * i, 580, txt, 17)
    for j, txt in enumerate(["Detected", "No detection"]):
        label(610, 637 + j * 74, txt, 17)
        for i in range(2):
            x, y = 735 + i * 200, 617 + j * 75
            pen.rounded_rectangle(
                (x, y, x + 190, y + 65), 6, fill=["#c5eddf", "#ffe4ce", "#ffe4ce", "#f2f5f9"][j * 2 + i]
            )
            label(
                x + 24,
                y + 17,
                [f"TP  {metrics['tp']}", f"FP  {metrics['fp']}", f"FN  {metrics['fn']}", "N/A"][j * 2 + i],
                22,
            )
    im.save(out / "results.png")


def preview(out, dataset, array, data, confidence):
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (1280, 1280), "white")
    for i, record in enumerate(data["images"][:4]):
        image = Image.fromarray(dataset[i][0])
        d = ImageDraw.Draw(image)
        sx, sy = image.width / record["width"], image.height / record["height"]
        for row in array[(array[:, 0] == record["id"]) & (array[:, 5] >= confidence)]:
            x, y, w, h = row[1:5]
            d.rectangle((x * sx, y * sy, (x + w) * sx, (y + h) * sy), outline="#00ffb0", width=2)
            d.text(
                (x * sx, max(0, y * sy - 14)),
                f"{data['categories'][int(row[6])]['name']} {row[5]:.2f}",
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
        sheet.paste(image, ((i % 2) * 640, (i // 2) * 640))
    sheet.save(out / "best_preview.jpg", quality=92)
