"""Carve validation only out of the original training pool."""
import hashlib
import json
import zipfile
from pathlib import Path


def partition(dataset, rows):
    if dataset == "bccd":
        with zipfile.ZipFile("BCCD.zip") as z:
            ids = z.read("BCCD_Dataset-master/BCCD/ImageSets/Main/val.txt").decode().split()
        valid = {r["sha256"] for r in rows if Path(r["source"]).stem in ids}
        assert len(valid) == 87
    elif dataset == "pcb":
        valid = {r["sha256"] for r in rows if Path(r["source"]).name.startswith("08_")}
    else:
        groups = {}
        for r in rows:
            group = Path(r["source"]).parent.name if dataset == "neu" else "all"
            groups.setdefault(group, []).append(r["sha256"])
        valid = set()
        for entries in groups.values():
            entries.sort(key=lambda s: hashlib.sha256(("42"+s).encode()).digest())
            valid.update(entries[:round(len(entries)*.15)])
    return ([r for r in rows if r["sha256"] not in valid],
            [r for r in rows if r["sha256"] in valid])


if __name__ == "__main__":
    summary = json.loads(Path("results/splits.json").read_text())
    for ds, row in summary.items():
        folder = Path("data")/ds
        data = json.loads((folder/"data.json").read_text())
        data["train"], data["val"] = partition(ds, data["train"])
        all_ids = set()
        for part in ("train", "val", "eval"):
            records = data[part]
            assert {b[0] for r in records for b in r["boxes"]} == set(range(len(data["names"])))
            for r in records:
                assert r["sha256"] not in all_ids
                all_ids.add(r["sha256"])
        text = json.dumps(data, sort_keys=True)
        (folder/"p10.json").write_text(text)
        row.update(train=len(data["train"]), val=len(data["val"]),
                   manifest=hashlib.sha256(text.encode()).hexdigest())
        print(ds, row["train"], row["val"], row["held_out"])
    Path("results-p10/splits.json").write_text(json.dumps(summary,indent=2))
