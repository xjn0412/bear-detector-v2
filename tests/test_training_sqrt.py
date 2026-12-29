"""Check the released optimizer and effective batch on CPU and in both images."""
import math
import sys
import unittest

import torch
from bear.weights import ROOT

sys.path.insert(0, str(ROOT / "tools"))
from train_transfer import optimizer
from transfer_recipe import accumulation, choose, default_batch, multiplier, stage


class BatchScalingRecipe(unittest.TestCase):
    data = dict(images=[dict(id=i, width=640, height=640) for i in range(1600)],
                annotations=[dict(image_id=0, bbox=[4, 4, 30, 50])])

    def test_batch_boundaries_and_ddp(self):
        for n, batch in [(7, 7), (399, 16), (400, 32), (1499, 32), (1500, 64)]:
            for name in ("auto", "transfer"):
                self.assertEqual(default_batch(n, 1, name), batch)
        self.assertEqual(default_batch(1500, 4, "coco"), 128)
        self.assertEqual(default_batch(399, 3, "auto"), 15)
        self.assertEqual(accumulation(32, 1, "transfer", False), 4)
        self.assertEqual(accumulation(64, 1, "transfer", True), 16)
        self.assertEqual(accumulation(128, 4, "coco", False), 2)
        self.assertEqual(accumulation(128, 4, "coco", True), 4)
        self.assertEqual(accumulation(64, 4, "transfer", True, 8), 8)
        for world, override in [(3, None), (4, 0), (4, 3)]:
            with self.assertRaises(ValueError):
                accumulation(64, world, "transfer", True, override)

    def test_scaling(self):
        for size, anchor in zip(("Tiny", "Small", "Large"), (.001, .0005, .0004)):
            backbone = "Bear" + size + "Backbone"
            for recipe in ("transfer", "auto", "coco"):
                for batch in (16, 32, 48, 63, 64, 65, 96, 128, 256, 512):
                    plan = choose(self.data, backbone, batch, recipe=recipe)
                    self.assertEqual(plan["seed"], 42 if recipe == "coco" else 46)
                    self.assertEqual(plan["lr_policy"], "linear" if batch > 64 else "sqrt")
                    self.assertEqual(plan["reference_batch"], 64)
                    factor = batch / 64 if batch > 64 else math.sqrt(batch / 64)
                    self.assertEqual(plan["lr_scale"], factor)
                    self.assertEqual(plan["backbone_scale"], factor)
                    peak = anchor * factor
                    for group in ("local", "head", "detector", "vit"):
                        self.assertEqual(plan["rates"][group], peak / 20 if group == "vit" else peak)
                manual = choose(self.data, backbone, 128, recipe=recipe, lr=.0002)
                self.assertEqual(manual["lr_policy"], "manual")
                self.assertEqual(manual["rates"], dict(head=.0002, detector=.0002, local=.0002, vit=.00001))

    def test_actual_optimizer_groups(self):
        nn = torch.nn
        model = nn.Module()
        model.backbone = nn.Module()
        model.decoder = nn.Module()
        model.decoder.enc_score_head = nn.Linear(2, 1)
        model.backbone.vit = nn.Linear(2, 2)
        model.backbone.dinov3 = nn.Linear(2, 2)
        model.backbone.cnn = nn.Conv2d(3, 2, 1)
        model.encoder = nn.Linear(2, 2)
        plan = choose(self.data, "BearSmallBackbone", 128, recipe="coco")
        opt = optimizer(model, plan)
        groups = {id(p): g for g in opt.param_groups for p in g["params"]}
        for key, p in model.named_parameters():
            group = groups[id(p)]
            vit = key.startswith(("backbone.vit.", "backbone.dinov3."))
            self.assertEqual(group["group"] == "vit", vit)
            self.assertAlmostEqual(group["lr"], .001 / (20 if vit else 1), places=14)
            self.assertEqual(group["weight_decay"], plan["weight_decay"] if p.ndim >= 2 else 0.)

    def test_saved_schedule(self):
        plan = choose(self.data, "BearSmallBackbone", 64)
        plan.update(version="2.6", seed=42, rates=dict(head=.0012, detector=.00072, local=.0000525, vit=.000012))
        self.assertEqual(stage(plan, plan["clean_epoch"], 1, False), (True, False, False))
        self.assertEqual(multiplier(plan, 100000, True), plan["lr_floor"])
        self.assertEqual(plan["rates"]["head"], .0012)
