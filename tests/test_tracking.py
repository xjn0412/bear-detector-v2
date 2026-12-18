"""Tracking options and real optional-backend regression tests."""
import importlib.util
import unittest

import numpy as np
from PIL import Image

from bear.cli import parse
from bear.trackers import canonical_name, capture_p3, make_tracker


class TrackerOptions(unittest.TestCase):
    def test_tracker_options(self):
        for key in ("ultralytics-tracker", "botsort", "bytetrack"):
            args = parse(["track", "model=bear2s.pt", "source=clip.mp4", f"tracker={key}.yaml"])[1]
            self.assertEqual(canonical_name(args["tracker"]), key)
        self.assertEqual(canonical_name("ultralytics"), "ultralytics-tracker")
        with self.assertRaises(ValueError):
            canonical_name("unknown")
        with self.assertRaises(ValueError):
            make_tracker("botsort", .25, .4, None)

    def test_feature_hook_cleanup(self):
        import torch
        from types import SimpleNamespace
        decoder = torch.nn.Identity()
        backend = SimpleNamespace(core=SimpleNamespace(decoder=decoder))
        with self.assertRaises(RuntimeError):
            with capture_p3(backend, True) as fmap:
                decoder([torch.zeros(1, 256, 4, 4)])
                decoder([torch.ones(1, 256, 4, 4)])
                self.assertEqual(len(fmap), 1)
                self.assertEqual(fmap[0].mean().item(), 1)
                raise RuntimeError("frame error")
        self.assertFalse(decoder._forward_pre_hooks)


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "install .[tracking]")
class OptionalTracking(unittest.TestCase):
    def test_real_backends(self):
        import torch
        image = Image.new("RGB", (320, 180))
        p3 = torch.rand(1, 256, 80, 80)
        for name in ("ultralytics-tracker", "botsort", "bytetrack"):
            with self.subTest(name=name):
                engine = make_tracker(name, .25, None, 30)
                ids = []
                for i in range(6):
                    boxes = np.array([[1, 1, 2, 2], [51+i, 40, 90+i, 130]], dtype=np.float32)
                    scores = np.array([.01, .99])
                    cls = np.array([3, 7])
                    _, _, out_cls, pairs = engine.associate(boxes, scores, cls, image, 25, p3)
                    if pairs:
                        self.assertEqual(len(pairs), 1)
                        self.assertEqual(out_cls[pairs[0][0]], 7)
                        ids.append(pairs[0][1])
                self.assertGreaterEqual(len(ids), 4)
                self.assertEqual(len(set(ids)), 1)
                out = engine.associate(np.empty((0, 4)), np.empty(0), np.empty(0), image, 25, p3)
                self.assertEqual(out[-1], [])


if __name__ == "__main__":
    unittest.main()
