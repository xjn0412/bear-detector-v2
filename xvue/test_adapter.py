import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import adapter as a
from metrics import assess
from PIL import Image

calls = []


class Callback(BaseHTTPRequestHandler):
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert p["serviceId"] == "S_BE_IT_01" and p["__version__"] == "2.0"
        calls.append(p["trainInfo"])
        self.send_response(200)
        self.end_headers()


srv = HTTPServer(("127.0.0.1", 0), Callback)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ.update(url=f"http://127.0.0.1:{srv.server_port}", trainId="trial")


class Model:
    names = [dict(name="test")]

    def predict(self, im, **kwargs):
        return [
            dict(
                detections=[
                    dict(
                        category_id=0,
                        class_index=0,
                        xyxy=[5.0, 10.0, 30.0, 40.0],
                        name="test",
                        score=0.99,
                    )
                ]
            )
        ]


with tempfile.TemporaryDirectory() as d:
    base = Path(d)
    a.OUT = base / "outputs"
    a.OUT.mkdir()
    a.DATA = base / "data"
    root = a.DATA / "374"
    (root / "test").mkdir(parents=True)
    Image.new("RGB", (64, 64), "white").save(root / "test/demo.png")
    data = dict(
        categories=[dict(id=0, name="test")],
        images=[dict(width=64, height=64, file_name="demo.png", id=0)],
        annotations=[dict(image_id=0, category_id=0, bbox=[5, 10, 25, 30]), dict(iscrowd=1)],
    )
    a.save(root / "test.json", data)
    cfg = dict(flag="OBJ", dataset="374", device="cpu", mode="inference")
    os.environ["CONFIGJSON"] = json.dumps(cfg)
    a.detector = lambda *x: (Model(), "demo")
    assert a.main() == 0
    assert [x["trainStatus"] for x in calls] == ["4", "6"]
    assert all(x["trainId"] == "trial" for x in calls)
    report = json.loads((a.OUT / "test/metrics/test_metrics_summary.json").read_text())
    assert report["box"]["map50"] > 0.999 and report["box"]["recall"] == 1
    assert json.loads((a.OUT / "test/bad_cases_summary.json").read_text()) == []
    obj, _ = a.split(root, "test")
    class Duplicate(Model):
        def predict(self, im, **kwargs):
            result = super().predict(im, **kwargs)
            dets = result[0]["detections"]
            dets.append(dict(dets[0], score=0.6))
            return result

    val = assess(Duplicate(), root / "test", obj, a.OUT, "cpu", 0.25)
    assert val["selection"] == "max_mean_f1" and val["confidence"] == .99
    assert val["box"]["f1"] == 1 and val["configured"]["precision"] == .5
    test = assess(Duplicate(), root / "test", obj, a.OUT / "test/metrics", "cpu", 0.25,
                  a.OUT, validation_conf=.55)
    assert test["confidence"] == .55 and test["box"]["precision"] == .5
    assert len(json.loads((a.OUT / "results.json").read_text())[0]["detections"]) == 2
    obj["annotations"][0]["bbox"] = [38, 38, 25, 25]
    assess(Model(), root / "test", obj, a.OUT / "test/metrics", "cpu", 0.25, a.OUT)
    assert (a.OUT / "test/vis_bad_cases/0.jpg").is_file()
    assert (
        json.loads((a.OUT / "test/metrics/test_metrics_summary.json").read_text())["box"]["recall"]
        == 0.0
    )
    cfg["flag"] = "SEG"
    os.environ["CONFIGJSON"] = json.dumps(cfg)
    assert a.main() == 1 and calls[-1]["trainStatus"] == "-1"
    for name in ["../escape", "/etc/passwd", "..", "a/b"]:
        try:
            a.child(root, name)
        except ValueError:
            pass
        else:
            raise AssertionError
    run = base / "run"
    training = run / "training"
    training.mkdir(parents=True)
    (training / "results.csv").write_text(
        "epoch,elapsed_s,loss,cls,precision,recall,val_ap50,val_ap,head_lr,detector_lr,vit_lr\n"
        "1,2.0,6,2,0.8,0.75,90,72,0.0009,0.0003,0.00002\n"
    )
    (training / "metrics.jsonl").write_text('{"epoch":1}\n')
    a.history(run, a.OUT)
    with (a.OUT / "results.csv").open() as f:
        row = next(a.csv.DictReader(f))
    assert float(row["metrics/mAP50-95(B)"]) == 0.72
    assert float(row["train/total_loss"]) == 6
    assert float(row["train/cls_loss"]) == 2
    assert float(row["lr/pg2"]) == 0.00002
    assert (a.OUT / "loss_curve.png").exists()
    assert (a.OUT / "bear_results.csv").exists()
    print("PASS")
