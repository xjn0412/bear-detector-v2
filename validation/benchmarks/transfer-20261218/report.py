"""Validate the complete grid, then write CSVs and print the Markdown tables."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

MODELS = {"bear2t":"BEAR v2 T", "bear2s":"BEAR v2 S", "bear2l":"BEAR v2 L",
          **{"yolo26"+s:"YOLO26"+s for s in "smlx"},
          **{"rtdetrv4"+s:"RT-DETRv4-"+s.upper() for s in "smlx"}}
ORIGINAL = dict(neu="NEU-DET", pcb="PCB", gc10="GC10-DET",
                aquarium="Aquarium", wildlife="Wildlife", bccd="BCCD", pills="Pills", penn="Penn–Fudan")
ADDED = dict(pothole="Pothole", maritime="Aerial Maritime Drone", raccoon="Raccoon", smoke="Wildfire Smoke")
DATASETS = {**ORIGINAL, **ADDED}


def require(test, key):
    if not test:
        raise ValueError(f"Invalid or incomplete result for {key}")


def timing_rows(data):
    rows = []
    for key, display in MODELS.items():
        a, b = data[key+"-speed"], data[key+"-amp"]
        require(a["sha256"] == b["sha256"] and a["params"] == b["params"], key)
        for t in (a,b):
            require(t["model"] == key and "4090" in t["gpu"] and t["torch"] == a["torch"], key)
            for batch in (1,16):
                m = t[str(batch)]
                require(len(m["repeats_ms"]) == 5 and m["ms"] == median(m["repeats_ms"])
                        and math.isclose(m["ips"]*m["ms"],batch*1000),key)
                require(b["dtypes_"+str(batch)][0] == "torch.float16",key)
        rows.append(dict(model=display, params=a["params"], fp32_ms=a["1"]["ms"],
                         fp32_ips=a["16"]["ips"], fp16_ms=b["1"]["ms"], fp16_ips=b["16"]["ips"]))
    return rows


def summarize(data):
    rows, measurements = [], []
    for key, t in zip(MODELS,timing_rows(data)):
        display = t["model"]
        timing = data[key+"-speed"]
        cells = {}
        for d in DATASETS:
            r = data[key+"-"+d]
            split = data["splits"][d]
            require(r["model"] == key and r["dataset"] == d and r["held_out"] == split["held_out"]
                    and r["source"] == timing["sha256"] and r["epochs"] == len(r["curve"])
                    and r["steps"] == split["train"]//8*r["epochs"] and all(math.isfinite(v["loss"]) for v in r["curve"])
                    and all(0 <= r[k] <= 100 for k in ["ap","ap50","ap75"]), (key,d))
            best, epoch = -1, 0
            for i, v in enumerate(r["curve"],1):
                require(0 <= v["ap"] <= 100 and v["epoch"] == i, (key,d,i))
                if v["ap"] > best:
                    best, epoch = v["ap"], i
                require(v["best"] == epoch and (i-epoch < 10 or i == r["epochs"]), (key,d,i))
            require(r["best_epoch"] == epoch == r["epochs"]-10 and best == r["val_ap"], (key,d))
            cells[d] = r
            measurements.append(dict(model=display, dataset=DATASETS[d], train=split["train"], validation=split["val"],
                                     **{k:r[k] for k in ("held_out","boxes","epochs","best_epoch","val_ap","steps","ap","ap50",
                                                         "ap75","source","sha256")}))
        rows.append(dict(**t,
                         mean_ap=fmean(r["ap"] for r in cells.values()),
                         original_mean_ap=fmean(cells[d]["ap"] for d in ORIGINAL),
                         added_mean_ap=fmean(cells[d]["ap"] for d in ADDED),
                         industrial_ap=fmean(cells[d]["ap"] for d in ("neu","pcb","gc10")),
                         mean_ap50=fmean(r["ap50"] for r in cells.values()),
                         mean_ap75=fmean(r["ap75"] for r in cells.values()),
                         **{d:r["ap"] for d,r in cells.items()}))
    for d in DATASETS.values():
        require(len({r["boxes"] for r in measurements if r["dataset"] == d}) == 1, d)
    return sorted(rows, key=lambda r:-r["mean_ap"]), measurements


def table(rows, columns):
    print("| Model | " + " | ".join(columns.values()) + " |")
    print("|---|" + "---:|"*len(columns))
    best = {k:(min if k.endswith("_ms") else max)(r[k] for r in rows) for k in columns}
    for r in rows:
        values = []
        for k in columns:
            v = f"{r[k]:.1f}" if k.endswith("_ips") else f"{r[k]:.2f}"
            values.append(f"**{v}**" if r[k] == best[k] else v)
        print("| " + r["model"] + " | " + " | ".join(values) + " |")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, help="Directory containing split, score and speed JSON files")
    cli.add_argument("--speed-only",action="store_true")
    args = cli.parse_args()
    data = ({p.stem:json.loads(p.read_text()) for p in sorted(args.results.glob("*.json"))}
            if args.results else json.loads(Path("measurements.json").read_text()))
    speeds = timing_rows(data)
    with open("throughput.csv","w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(speeds[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(speeds)
    if args.speed_only:
        table(speeds, dict(fp16_ms="FP16 ms ↓", fp16_ips="FP16 img/s ↑",
                           fp32_ms="FP32 ms ↓", fp32_ips="FP32 img/s ↑"))
        raise SystemExit
    if not args.results and Path("epochs.csv").is_file():
        with open("epochs.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row.pop("run")
                data[key].setdefault("curve", []).append({
                    k:(int(v) if k in ("epoch","best") else float(v)) for k,v in row.items()
                })
    rows, records = summarize(data)
    if args.results:
        with open("epochs.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=["run","epoch","loss","ap","best","seconds"],
                                    lineterminator="\n")
            writer.writeheader()
            for k, v in data.items():
                for row in v.pop("curve",[]):
                    writer.writerow({"run":k,**row})
        Path("measurements.json").write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")
    for path, items in [("summary.csv", rows), ("scores.csv", records)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    table(rows, dict(mean_ap="12-set AP ↑", added_mean_ap="4-set AP ↑", industrial_ap="Industrial AP ↑", mean_ap50="AP50 ↑",
                     fp16_ms="FP16 ms ↓", fp16_ips="FP16 img/s ↑"))
    print()
    table(rows, dict(**ADDED, added_mean_ap="4-set AP ↑"))
    print()
    table(rows, dict(**ORIGINAL, original_mean_ap="8-set AP ↑"))
