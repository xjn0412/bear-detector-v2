"""CPU regression tests for BEAR's optional tracking and mask tools."""
import sys
import unittest
from pathlib import Path

import torch
from pycocotools.mask import decode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from instance_masks import MaskHead, paste_mask
from predict_instances import encode_mask
from tracking import Tracker


class AssociationTests(unittest.TestCase):
    def test_motion_and_reordered_boxes(self):
        tracker = Tracker()
        a, b = [0, 0, 20, 20], [40, 0, 60, 20]
        self.assertEqual(tracker.update([a, b], [.9, .9], [1, 1]), [(0, 1), (1, 2)])
        self.assertEqual(tracker.update([b, a], [.8, .9], [1, 1]), [(0, 2), (1, 1)])
        self.assertEqual(tracker.update([a], [.9], [2]), [(0, 3)])
        tracker.reset()
        self.assertEqual(tracker.update([b], [.7], [2]), [(0, 1)])

    def test_low_score_recovery_and_expiry(self):
        tracker = Tracker(max_age=1)
        box = [[0, 0, 20, 20]]
        self.assertEqual(tracker.update(box, [.22], [1]), [])
        self.assertEqual(tracker.update(box, [.9], [1]), [(0, 1)])
        self.assertEqual(tracker.update([], [], []), [])
        self.assertEqual(tracker.update(box, [.22], [1]), [(0, 1)])
        tracker.update([], [], [])
        tracker.update([], [], [])
        self.assertEqual(tracker.update(box, [.9], [1]), [(0, 2)])

    def test_one_to_one_and_bad_input(self):
        tracker = Tracker()
        box = [[0, 0, 30, 30]]
        tracker.update(box, [.9], [0])
        self.assertEqual(tracker.update(box * 2, [.9, .2], [0, 0]), [(0, 1)])
        with self.assertRaises(ValueError):
            tracker.update(box, [float("nan")], [0])


class MaskTests(unittest.TestCase):
    def test_crop_and_rle(self):
        pixels = paste_mask(torch.full((28, 28), 10.), [2, 1, 12, 7], 8, 16)
        decoded = decode(encode_mask(pixels))
        self.assertEqual(decoded.shape, (8, 16))
        self.assertEqual(decoded.sum(), 60)
        self.assertEqual(decoded[1:7, 2:12].sum(), 60)
        self.assertFalse(paste_mask(torch.ones(28, 28), [0, 0, 0, 1], 8, 8).any())

    def test_gradient_and_empty(self):
        head = MaskHead(16)
        feature = torch.rand(2, 16, 20, 30)
        self.assertEqual(head(feature, torch.zeros(0, 5)).shape, (0, 28, 28))
        out = head(feature, torch.tensor([[1., .2, .1, .6, .7], [0., 0, 0, 1, 1]]))
        self.assertEqual(out.shape, (2, 28, 28))
        out.mean().backward()
        self.assertTrue(torch.isfinite(head.reduce.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
