"""Rebuild unrounded means and both front-page transfer tables from saved scores."""
import argparse
import csv
import math
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / "transfer-20261219"
FULL = HERE.parent / "transfer-20261219-full"
DATASETS = "neu pcb gc10 cr7 ksdd2 aquarium wildlife bccd pills penn pothole maritime raccoon smoke".split()
METRICS = ("ap", "ap50", "ap75")


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def collect(yolo):
    names = {r["model"]: r["name"] for r in read(FULL / "summary.csv")}
    rows = {(r["model"], r["dataset"]): r for r in read(OLD / "scores.csv")}
    assert len(names) == 15 and len(rows) == 210
    sources = dict.fromkeys(names, OLD.name)
    for path, prefix, count in [(HERE / "scores.csv", "bear2", 42), (yolo, "yolo26", 56)]:
        if path is None:
            continue
        changes = read(path)
        assert len(changes) == count
        seen = set()
        for r in changes:
            ds = r["dataset"]
            if prefix == "bear2":
                model = prefix + r["model"].lower()
                n, b = int(r["train_images"]), int(r["batch"])
                assert b == (16 if n < 400 else 32 if n < 1500 else 64)
                assert b == int(r["physical"]) * int(r["accumulate"])
                lr = {"T": .001, "S": .0005, "L": .0004}[r["model"]] * math.sqrt(b / 64)
                assert math.isclose(float(r["peak_lr"]), lr, rel_tol=1e-12)
                assert math.isclose(float(r["vit_lr"]), lr / 20, rel_tol=1e-12)
                assert r["init_seed"] == "42"
                patience = 20
                hashes = [r[k] for k in ("checkpoint", "predictions")]
                values = {k: r["test_" + k] for k in METRICS}
                manifest = r["manifest"]
            else:
                model, n = r["model"], int(r["train"])
                assert r["optimizer"] == "MuSGD" and r["nbs"] == "128"
                assert float(r["lr0"]) == .00038 and int(r["cap"]) == 200
                assert r["patience"] == "100"
                patience = 100
                hashes = [r[k + "_sha256"] for k in ("checkpoint", "predictions")]
                values = {k: r[k] for k in METRICS}
                manifest = r["manifest_sha256"]
            key = model, ds
            assert model.startswith(prefix) and key not in seen and r["seed"] == "46"
            seen.add(key)
            old = rows[key]
            assert int(old["train"]) == n and r["held_out"] == old["held_out"]
            assert manifest == old["manifest"], key
            assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            assert 1 <= int(r["best_epoch"]) <= int(r["epochs"])
            assert int(r["epochs"]) == min(200, int(r["best_epoch"]) + patience)
            rows[key] = values
            sources[model] = path.parent.name
    scores = {(m, d, k): float(rows[m, d][k]) for m in names for d in DATASETS for k in METRICS}
    assert all(0 <= x <= 100 for x in scores.values())
    means = {(m, k): mean(scores[m, d, k] for d in DATASETS) for m in names for k in METRICS}
    order = sorted(names, key=lambda m: -means[m, "ap"])
    summary = []
    for m in order:
        row = dict(model=m, name=names[m], datasets=len(DATASETS))
        for k in METRICS:
            row["mean_" + k] = means[m, k]
            row["rank_" + k] = 1 + sum(means[x, k] > means[m, k] for x in names)
        row["source"] = sources[m]
        summary.append(row)
    return summary, scores


def fmt(value, bold):
    return f"**{value:.2f}**" if bold else f"{value:.2f}"


def render(path, summary, scores):
    text = path.read_text(encoding="utf-8")
    before, block = text.split("<!-- transfer-results:start -->")
    block, after = block.split("<!-- transfer-results:end -->")
    tables = [[(k, group) for group in (DATASETS[:7], DATASETS[7:])] for k in METRICS[:2]]
    sections = [None, *tables[0], *tables[1]]
    lines = block.splitlines()
    starts = [i + 2 for i, line in enumerate(lines) if line.startswith(("| Model |", "| 模型 |"))]
    assert len(starts) == len(sections)
    for i, spec in zip(starts, sections):
        assert all(line.startswith("| ") for line in lines[i:i + len(summary)])
        for j, r in enumerate(summary):
            cells = [r["name"]]
            if spec is None:
                for k in METRICS[:2]:
                    rank = r["rank_" + k]
                    cells.extend([fmt(r["mean_" + k], rank == 1), str(rank)])
            else:
                k, datasets = spec
                for d in datasets:
                    best = max(scores[x["model"], d, k] for x in summary)
                    value = scores[r["model"], d, k]
                    cells.append(fmt(value, value == best))
            lines[i + j] = "| " + " | ".join(cells) + " |"
    return before + "<!-- transfer-results:start -->" + "\n".join(lines) + "\n<!-- transfer-results:end -->" + after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo", type=Path, help="Optional complete, verified COCO stage-2 transfer CSV")
    args = parser.parse_args()
    summary, scores = collect(args.yolo)
    output = args.yolo.parent if args.yolo else HERE
    changes = {path: render(path, summary, scores) for path in (ROOT / "README.md", ROOT / "README.zh-CN.md")}
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for path, text in changes.items():
        path.write_text(text, encoding="utf-8")
