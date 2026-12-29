import math
import unittest

from bear.cli import parse
from tools.transfer_recipe import choose, multiplier, stage


def sample(n, width, labeled=None):
    return dict(images=[dict(id=i, width=640, height=640) for i in range(n)],
                annotations=[dict(image_id=i, bbox=[5, 5, width, width])
                             for i in range(n if labeled is None else labeled)])


class TransferTests(unittest.TestCase):
    def test_defaults(self):
        _, args = parse(["train", "data=data.yaml"])
        self.assertIsNone(args["lr"])
        self.assertIsNone(args["epochs"])
        self.assertEqual(args["recipe"], "auto")
        self.assertEqual(args["patience"], 20)
        self.assertFalse(args["flipud"])

    def test_tiny_and_sparse(self):
        plan = choose(sample(452, 17), "BearSmallBackbone", 16)
        self.assertEqual(plan["recipe"], "transfer")
        self.assertAlmostEqual(plan["rates"]["head"], 2.5e-4)
        self.assertEqual(plan["mosaic"], 0)
        sparse = choose(sample(2000, 90, 200), "BearLargeBackbone", 8)
        self.assertEqual(sparse["recipe"], "transfer")
        self.assertEqual(sparse["mosaic"], 0)
        self.assertAlmostEqual(sparse["rates"]["vit"], 4e-4 * math.sqrt(8/64) / 20)

    def test_schedule_and_override(self):
        a = choose(sample(200, 70), "BearTinyBackbone", 16)
        b = choose(sample(3200, 70), "BearTinyBackbone", 16)
        self.assertGreater(a["horizon"], b["horizon"])
        self.assertLess(multiplier(b, 0, False), 1)
        self.assertAlmostEqual(multiplier(b, b["warmup_steps"], False), 1)
        self.assertAlmostEqual(multiplier(b, b["steps"]*b["epochs"], False), .35)
        c = choose(sample(3200, 70), "BearTinyBackbone", 16, epochs=10, lr=2e-4)
        self.assertEqual(c["epochs"], 10)
        for k, rate in b["rates"].items():
            self.assertAlmostEqual(c["rates"][k], rate*.4)

    def test_global_batch_scales_all_groups(self):
        data = sample(1500, 70)
        for backbone, ref in [("BearTinyBackbone", 16), ("BearSmallBackbone", 16),
                              ("BearLargeBackbone", 8)]:
            for recipe in ("auto25", "augment", "balanced"):
                base = choose(data, backbone, ref, recipe=recipe)
                for batch in (ref // 2, ref, 2 * ref, 48, 64, 128):
                    with self.subTest(backbone=backbone, recipe=recipe, batch=batch):
                        plan = choose(data, backbone, batch, recipe=recipe)
                        factor = math.sqrt(.5) if batch < ref else batch / ref
                        self.assertEqual(plan["reference_batch"], ref)
                        self.assertEqual(plan["lr_policy"], "sqrt" if batch < ref else "linear")
                        self.assertAlmostEqual(plan["lr_scale"], factor)
                        for group, rate in base["rates"].items():
                            self.assertAlmostEqual(plan["rates"][group], rate * factor, places=12)

    def test_large_batch_matches_manual_trials(self):
        for backbone, batch, expected, data in [
            ("BearTinyBackbone", 48, 6e-4, sample(336, 17)),
            ("BearTinyBackbone", 128, 1.6e-3, sample(336, 17)),
            ("BearSmallBackbone", 128, 1.2e-3, sample(336, 17)),
            ("BearLargeBackbone", 16, 4e-4, sample(3267, 62)),
        ]:
            automatic = choose(data, backbone, batch, recipe="auto25")
            manual = choose(data, backbone, batch, lr=expected, recipe="auto25")
            self.assertAlmostEqual(automatic["rates"]["head"], expected, places=12)
            self.assertEqual(manual["rates"]["head"], expected)
            self.assertEqual(manual["lr_policy"], "manual")
            for group, rate in automatic["rates"].items():
                self.assertAlmostEqual(rate, manual["rates"][group], places=12)

    def test_cli_global_batch_and_manual_override(self):
        data = sample(1223, 70)
        for devices in ("0", "0,1,2,3"):
            args = ["train", "data=data.yaml", "device=" + devices, "batch=64"]
            for extra, expected in [([], .0005), (["lr0=0.0002"], .0002)]:
                _, kw = parse(args + extra)
                p = choose(data, "BearSmallBackbone", kw["batch"], lr=kw["lr"])
                self.assertAlmostEqual(p["rates"]["head"], expected, places=12)
                self.assertAlmostEqual(p["rates"]["vit"], expected / 20, places=12)
                self.assertEqual(p["steps"], 19)

    def test_large_effective_batch_cli(self):
        data = sample(1024, 70)
        for devices, accumulate in (("0", 32), ("0,1,2,3", 8)):
            args = ["train", "data=data.yaml", "device=" + devices, "batch=256",
                    f"accumulate={accumulate}"]
            for option, expected in [([], .002), (["lr0=.0003"], .0003), (["lr=.0003"], .0003)]:
                _, kw = parse(args + option)
                plan = choose(data, "BearSmallBackbone", kw["batch"], lr=kw["lr"])
                self.assertEqual(plan["rates"]["head"], expected)
                self.assertEqual(plan["rates"]["vit"], expected / 20)
                self.assertEqual(plan["steps"], 4)

    def test_invalid_or_tiny_split(self):
        self.assertEqual(choose(sample(2, 60), "BearTinyBackbone", 2)["mosaic"], 0)
        for kwargs in [dict(lr=math.nan), dict(patience=0), dict(epochs=0)]:
            with self.assertRaises(ValueError):
                choose(sample(30, 60), "BearTinyBackbone", 8, **kwargs)
        with self.assertRaises(ValueError):
            choose(sample(8, 60, 0), "BearTinyBackbone", 8)

    def test_v26_plans(self):
        _, kw = parse(["train","data=foo","ignore_invalid=false","accumulate=2","multiscale=false"])
        self.assertFalse(kw["ignore_invalid"])
        self.assertFalse(kw["multiscale"])
        self.assertEqual(kw["accumulate"], 2)
        for kind, n, flat, tail in [('Tiny',132,64,12),('Small',100,48,10),('Large',60,29,8)]:
            p = choose(sample(6400, 90), "Bear"+kind+"Backbone", 128, recipe="coco")
            self.assertEqual((p["epochs"],p["flat_epochs"],p["clean_epoch"]),(n,flat,n-tail))
            self.assertIsNone(p["patience"])
            self.assertEqual(stage(p, 0, 0, False), (False,False,False))
            self.assertEqual(stage(p, 4, 0, False), (False,True,True))
            self.assertEqual(stage(p, flat, 0, False), (False,True,False))
            self.assertEqual(stage(p, n-tail, 0, False), (True,False,False))
            self.assertAlmostEqual(multiplier(p,p["warmup_steps"]//2-1,False),.25)
            self.assertEqual(multiplier(p,p["steps"]*flat,False),1.)
            self.assertEqual(multiplier(p,p["steps"]*(n-tail),True),.5)
        for n,h,scale in [(205,90,.2),(452,70,.25),(2500,50,.35),(6000,45,.4),(20500,40,.5)]:
            p = choose(sample(n, 90), "BearSmallBackbone", 16)
            self.assertEqual((p["epochs"],p["horizon"],p["lr_floor"]),(200,h,scale))
            self.assertEqual(p["warmup_steps"],min(2000,3*(n//16)))
            self.assertEqual(p["clip_norm"],.1)
            self.assertEqual(stage(p, h, 1, False), (True,False,False))
        for x in [sample(452, 17),sample(1000,90,200)]:
            p=choose(x, "BearTinyBackbone", 16)
            self.assertEqual((p['mosaic'],p['mixup']), (0,0))
