"""Compatibility checks for the BEAR training profiler and optional lite encoder."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from engine.deim.lite_encoder import LiteEncoder
from engine.misc.profiler_utils import stats


class Probe(nn.Linear):
    def deploy(self):
        self.deployed = True
        return self

    def forward(self, x):
        assert self.deployed and not self.training
        return super().forward(x.flatten(1))


class Migration(unittest.TestCase):
    def test_training_profiler(self):
        cfg = SimpleNamespace(model=Probe(300, 1024), yaml_cfg={"eval_spatial_size": [10, 10]})
        rng = torch.get_rng_state()
        params, metrics = stats(cfg, verbose=False)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(cfg.model.training)
        self.assertFalse(hasattr(cfg.model, "deployed"))
        self.assertEqual(params, 301 * 1024)
        self.assertEqual(metrics["Model Params (M)"], "0.3082")
        self.assertEqual(metrics["Model FLOPs (G)"], "0.0006")
        self.assertEqual(stats(cfg, (2, 300), False)[1]["Model FLOPs (G)"], "0.0012")

    def test_lite_encoder_preserves_checkpoint_keys_and_pooling(self):
        module = LiteEncoder(in_channels=[32], hidden_dim=32).eval()
        self.assertIn("bi_fusion.cv.conv.weight", module.state_dict())
        data = torch.randn(1, 32, 8, 8)
        with torch.inference_mode():
            low = module.down_sample1(module.input_proj[0](data))
            expected = module.bi_fusion.cv(low + nn.AdaptiveAvgPool2d(1)(low))
            seen = []
            hook = module.bi_fusion.register_forward_hook(lambda m, x, y: seen.append(y))
            try:
                module([data])
            finally:
                hook.remove()
            torch.testing.assert_close(seen[0], expected)

    def test_engine_snapshot(self):
        from tools.verify_source import verify
        self.assertEqual(verify(), 89)
