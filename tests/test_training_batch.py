"""Batch partition regressions. These run in the release images without a GPU."""
import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from bear.weights import ROOT

sys.path.insert(0, str(ROOT / "tools"))
import physical_batch as pb
from transfer_recipe import accumulation


class PhysicalBatch(unittest.TestCase):
    def test_exact_divisors(self):
        for n in range(1, 131):
            for limit in range(n + 1):
                expected = max((i for i in range(1, limit+1) if n % i == 0), default=0)
                self.assertEqual(pb.largest_fitting(n, lambda i: i <= limit), expected)

    def test_keep_global_batch_and_schedule(self):
        for batch, limits, micro, acc in (
            (64, [64], 64, 1), (64, [32], 32, 2), (64, [16], 16, 4),
            (64, [32, 8], 8, 4), (48, [16, 8, 4], 4, 4), (128, [16]*8, 16, 1),
            (256, [64, 32], 32, 4), (31, [1], 1, 31)
        ):
            plan = dict(batch=batch, steps=734, rates={"head": .0005}, accumulate=None)
            pb.apply_limits(plan, limits)
            self.assertEqual((plan["micro_batch"], plan["accumulate"]), (micro, acc))
            self.assertEqual(plan["batch"], micro * len(limits) * acc)
            self.assertEqual((plan["rates"]["head"], plan["steps"]), (.0005, 734))

    def test_invalid_and_manual(self):
        self.assertEqual(accumulation(64, 2, "transfer", False, 2), 2)
        for limits, err in (([0, 16], RuntimeError), ([3, 8], ValueError), ([1]*3, ValueError)):
            plan = dict(batch=64)
            with self.assertRaises(err):
                pb.apply_limits(plan, limits)
            self.assertEqual(plan, dict(batch=64))

    def test_failed_trial_restores_state(self):
        net = torch.nn.BatchNorm2d(3)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        rng = torch.get_rng_state()
        py, np_state = random.getstate(), np.random.get_state()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            with pb.preserve_training_state(net, torch.device("cpu")):
                net(torch.randn(2, 3, 8, 8)).sum().backward()
                random.random()
                np.random.rand()
                raise torch.cuda.OutOfMemoryError()
        self.assertEqual(py, random.getstate())
        np.testing.assert_equal(np_state, np.random.get_state())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        for name, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_probe_memory_and_oom(self):
        dev = torch.device("cpu")
        net = torch.nn.Linear(2, 2)
        opt = SimpleNamespace(param_groups=[{"params": list(net.parameters())}], state={})
        data = SimpleNamespace(augment=SimpleNamespace(boxes=[np.ones((1, 5), np.float32)]))
        plan = dict(batch=64, multiscale=True)
        def fake_trial(net, criterion, device, size, side, labels, epoch):
            self.assertEqual(side, 800)
            if size > 16:
                raise torch.cuda.OutOfMemoryError()
            cuda.max_memory_reserved.return_value = size * pb.GiB
        oom = torch.cuda.OutOfMemoryError
        with patch.object(pb, "trial", side_effect=fake_trial) as run, \
                patch.object(pb.torch, "cuda") as cuda:
            cuda.OutOfMemoryError = oom
            cuda.memory_reserved.return_value = 0
            for free, expected in [(24, 16), (16, 8), (1, 0)]:
                cuda.mem_get_info.return_value = (free * pb.GiB, 80 * pb.GiB)
                self.assertEqual(pb.probe(net, None, opt, data, plan, dev, 1, 0), expected)
            run.side_effect = ValueError("model error")
            cuda.mem_get_info.return_value = (24 * pb.GiB, 80 * pb.GiB)
            with self.assertRaisesRegex(ValueError, "model error"):
                pb.probe(net, None, opt, data, plan, dev, 1, 0)
