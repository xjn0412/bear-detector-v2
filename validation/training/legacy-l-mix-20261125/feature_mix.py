"""Preserve the lower neck channels and interpolate the upper half at each scale."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class BackboneMix(nn.Module):
    warmup_updates = 100

    def __init__(self):
        super().__init__()
        self.p2 = nn.Conv2d(192, 384, 1, bias=False)
        self.p3 = nn.Conv2d(192, 384, 1, bias=False)
        self.semantic = nn.Conv2d(1024, 384, 1, bias=False)
        self.logits = nn.Parameter(torch.full((4,), math.log(0.05 / 0.95)))
        self.register_buffer("warmup_steps", torch.zeros((), dtype=torch.long))

    def coefficients(self):
        return self.logits.sigmoid() * (self.warmup_steps.float() / self.warmup_updates)

    @torch.no_grad()
    def advance(self):
        self.warmup_steps.add_(1).clamp_(max=self.warmup_updates)

    def forward(self, projections, n2, n3, n4, n5, d2, d3, vit):
        alpha = self.coefficients()
        semantic = self.semantic(vit)
        sources = (self.p2(d2), self.p3(d3), semantic, F.avg_pool2d(semantic, 2))
        tokens = []
        for i, (neck, source) in enumerate(zip((n2, n3, n4, n5), sources)):
            lower, upper = projections[i](neck).chunk(2, dim=1)
            mixed = torch.lerp(upper, source, alpha[i].to(upper.dtype))
            level = torch.cat((lower, mixed), dim=1)
            tokens.append(level.flatten(2).transpose(1, 2))
        return torch.cat(tokens, dim=1)

