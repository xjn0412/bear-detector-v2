import torch
from torch import nn
from torch.nn import functional as F

from engine.backbone.dinov3 import DinoVisionTransformer
from engine.core import register


class ChannelGate(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, a, b):
        pooled = torch.cat((a.mean((2, 3)), b.mean((2, 3))), dim=1)
        return (2 * self.mlp(pooled).sigmoid())[:, :, None, None]


class DownsampleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.add_module('conv', nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False))
        self.add_module('norm', nn.SyncBatchNorm(out_channels))
        self.add_module('activation', nn.GELU())


@register()
class SimpleCNNGatedC3Backbone(nn.Module):
    variant = "vit_small_plus_patch16_dinov3"

    def __init__(self):
        super().__init__()
        self.dinov3 = DinoVisionTransformer(name='dinov3_vits16plus')
        # The native ViT leaves QKV bias masks uninitialized until checkpoint loading.
        for block in self.dinov3.blocks:
            mask = block.attn.qkv.bias_mask
            mask.fill_(1)
            mask.chunk(3)[1].zero_()
        self.stem = DownsampleConv(3, 48)
        self.stage2 = DownsampleConv(48, 96)
        self.stage3 = DownsampleConv(96, 192)
        self.shortcut = nn.Sequential(nn.Conv2d(96, 96, 3, stride=2, padding=1, groups=96, bias=False),
                                      nn.Conv2d(96, 192, 1))
        nn.init.zeros_(self.shortcut[-1].weight)
        nn.init.zeros_(self.shortcut[-1].bias)
        self.gate1 = ChannelGate(192, 24)
        self.cnn_proj = nn.Conv2d(192, 256, 1)
        self.gate2 = ChannelGate(256, 32)
        self.vproj = nn.ModuleList(nn.Conv2d(384, 256, 1, bias=False) for _ in range(3))
        self.norms = nn.ModuleList(nn.SyncBatchNorm(256) for _ in range(3))

    def forward(self, x):
        c2 = self.stage2(self.stem(x))
        c3 = self.stage3(c2)
        detail = self.shortcut(c2)
        cnn = self.cnn_proj(c3 + self.gate1(detail, c3) * detail)
        v6, v9, v12 = self.dinov3.get_intermediate_layers(x, n=[5, 8, 11], reshape=True)
        v = self.vproj[0](v6)
        up = F.interpolate(v, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        p3 = self.norms[0](up + self.gate2(v, cnn) * cnn)
        p4 = self.norms[1](self.vproj[1](v9))
        down = F.interpolate(v12, scale_factor=0.5, mode='bilinear', align_corners=False)
        p5 = self.norms[2](self.vproj[2](down))
        return p3, p4, p5
