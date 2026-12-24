"""Regression checks for the offline adaptive training paths."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

from bear.cli import parse
from bear.model import _run
from tools.transfer_recipe import choose, multiplier
from tools.transfer_monitor import Monitor, diagnostics
from tools.yolo_to_coco import convert


class TrainingRelease(unittest.TestCase):
    def test_clean_ema_and_legacy_plans(self):
        data = dict(
            images=[dict(width=640, height=640, id=i) for i in range(3486)],
            annotations=[dict(bbox=[5, 5, 84, 84], image_id=i % 3477) for i in range(18184)],
        )
        for size, batch, head, ema in [
            ("Tiny", 48, 0.0012, 144),
            ("Small", 48, 0.0009, 144),
            ("Large", 24, 0.0006, 250),
        ]:
            plans = {
                r: choose(data, "Bear" + size + "Backbone", batch, recipe=r)
                for r in ("auto25", "baseline", "cap", "tuned", "balanced")
            }
            self.assertEqual(plans["auto25"]["recipe"], "balanced" if size == "Large" else "tuned")
            tuned = plans["tuned"]
            self.assertEqual(tuned["ema_window"], ema)
            self.assertEqual(tuned["patience"], 20)
            self.assertAlmostEqual(tuned["rates"]["head"], head)
            for name in ("cap", "tuned", "balanced"):
                self.assertEqual(multiplier(plans[name], plans[name]["warmup_steps"], True), 0.25)
            self.assertEqual(plans["cap"]["ema_window"], 0)
            self.assertAlmostEqual(
                multiplier(plans["baseline"], plans["baseline"]["warmup_steps"], True), 1.0
            )
            del tuned["clean_lr_cap"]
            self.assertAlmostEqual(multiplier(tuned, tuned["warmup_steps"], True), 0.25)

    def test_options_and_offline_worker(self):
        _, opts = parse(["train", "data=a.yaml", "recipe=tuned", "check=true", "limit=2", "log_every=3"])
        self.assertTrue(opts["check"])
        self.assertEqual((opts["limit"], opts["log_every"]), (2, 3))
        with patch.dict(os.environ, {}, clear=True), patch("subprocess.run") as spawn:
            _run("check_devices.py", 2, devices=["0", "1"])
            args = spawn.call_args.args[0]
            env = spawn.call_args.kwargs["env"]
            self.assertIn("--master-addr=127.0.0.1", args)
            self.assertIn("--rdzv-backend=static", args)
            self.assertNotIn("--standalone", args)
            self.assertTrue(env["LOGNAME"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_quarantine_and_immutable_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = "0 0.5 0.5 0.2 0.2\n"
            cases = [
                valid + valid,
                valid + "1 .2 .3 .1 .1",
                "0 0 0 nan .1",
                "",
                None,
                "0 .5 .5 0 .3",
                valid,
            ]
            for split in ["train", "valid"]:
                ims = root / split / "images"
                labels = root / split / "labels"
                ims.mkdir(parents=True)
                labels.mkdir()
                for i, txt in enumerate(cases):
                    f = ims / f"{i}.jpg"
                    Image.new("RGB", (80, 60)).save(f)
                    if i == 6:
                        f.write_bytes(b"broken")
                    if txt is not None:
                        (labels / f"{i}.txt").write_text(txt)
            cfg = root / "data.yaml"
            cfg.write_text(yaml.safe_dump(dict(train="train/images", val="valid/images", names=["object"])))
            before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
            convert(cfg, root / "audit", skip_invalid=True, missing="skip")
            scan = json.loads((root / "audit/scan.json").read_text())
            for key in ("train", "val"):
                self.assertEqual(
                    [scan[key][k] for k in ("kept", "skipped", "objects", "backgrounds")], [2, 5, 1, 1]
                )
            with (root / "audit/audit.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 12)
            self.assertEqual(before, {f: f.read_bytes() for f in before})
            with self.assertRaises(ValueError):
                convert(cfg, root / "strict", True)

    def test_precision_and_loss_sums(self):
        import torch

        data = dict(annotations=[dict(image_id=1, category_id=0, bbox=[1, 2, 3, 4])])
        pred = np.array([[1, 1, 2, 3, 4, 0.9, 0], [1, 1, 2, 3, 4, 0.8, 0], [1, 1, 2, 3, 4, 0.2, 1]])
        metrics = diagnostics(pred, data)
        self.assertEqual((metrics["precision"], metrics["recall"], metrics["f1"]), (1., 1., 1.))
        self.assertEqual(metrics["confidence"], 0.9)
        self.assertEqual(metrics["precision_micro_025"], 0.5)
        monitor = Monitor(None, 10)
        monitor.t = torch
        monitor.sums = torch.zeros(8)
        for value in (1.0, 3.0):
            monitor.add(
                {
                    "loss_mal": torch.tensor(value),
                    "loss_mal_aux_0": torch.tensor(1.0),
                    "loss_bbox": torch.tensor([2.0]),
                },
                torch.tensor(value + 3),
                5,
            )
        self.assertEqual(monitor.sums.tolist(), [10, 6, 4, 0, 0, 0, 0, 10])
