import math
import unittest

from bear.cli import parse
from tools.transfer_recipe import choose, multiplier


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
        self.assertEqual(plan["recipe"], "augment")
        self.assertAlmostEqual(plan["rates"]["head"], 2.25e-4)
        self.assertEqual(plan["mosaic"], 0)
        sparse = choose(sample(2000, 90, 200), "BearLargeBackbone", 8)
        self.assertEqual(sparse["recipe"], "balanced")
        self.assertEqual(sparse["mosaic"], 0)
        self.assertAlmostEqual(sparse["rates"]["vit"], 2.5e-6)

    def test_schedule_and_override(self):
        a = choose(sample(200, 70), "BearTinyBackbone", 16)
        b = choose(sample(3200, 70), "BearTinyBackbone", 16)
        self.assertGreater(a["horizon"], b["horizon"])
        self.assertLess(multiplier(b, 0, False), 1)
        self.assertAlmostEqual(multiplier(b, b["warmup_steps"], False), 1)
        self.assertAlmostEqual(multiplier(b, b["steps"]*b["epochs"], False), .05)
        c = choose(sample(3200, 70), "BearTinyBackbone", 16, epochs=10, lr=2e-4)
        self.assertEqual(c["epochs"], 10)
        for k, rate in b["rates"].items():
            self.assertAlmostEqual(c["rates"][k], rate/2)

    def test_invalid_or_tiny_split(self):
        self.assertEqual(choose(sample(2, 60), "BearTinyBackbone", 2)["mosaic"], 0)
        for kwargs in [dict(lr=math.nan), dict(patience=0), dict(epochs=0)]:
            with self.assertRaises(ValueError):
                choose(sample(30, 60), "BearTinyBackbone", 8, **kwargs)
        with self.assertRaises(ValueError):
            choose(sample(8, 60, 0), "BearTinyBackbone", 8)
