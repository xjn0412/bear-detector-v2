"""BEAR v2 T. Adapted from TinyFormer (2026 TinyFormer Authors).
The ViT, decoder and shared pyramid layers come from the vendored DEIMv2 engine.
"""
import torch
from torch import nn
from torch.nn import functional as F

from engine.backbone.vit_tiny import VisionTransformer
from engine.core import register
from engine.deim.hybrid_encoder import HybridEncoder, CSPLayer2, ConvNormLayer_fuse


class LocalDetails(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.SyncBatchNorm(16), nn.GELU(),
            nn.Conv2d(16, 16, 3, 2, 1, bias=False), nn.SyncBatchNorm(16), nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 2, 1, bias=False), nn.SyncBatchNorm(32), nn.GELU(),
        )

    def forward(self, x):
        return self.conv2(self.stem(x))


@register()
class BearTinyBackbone(nn.Module):
    def __init__(self, embed_dim=256, num_heads=4, interaction_indexes=(3, 7, 11)):
        super().__init__()
        self.dinov3 = VisionTransformer(embed_dim=embed_dim, num_heads=num_heads,
                                        return_layers=interaction_indexes)
        self.sda = LocalDetails()
        self.proj_c2 = nn.Sequential(nn.Conv2d(embed_dim + 32, 256, 1, bias=False),
                                     nn.SyncBatchNorm(256), nn.GELU())
        self.proj_c3 = nn.Sequential(nn.Conv2d(embed_dim, 256, 1, bias=False),
                                     nn.SyncBatchNorm(256))
        self.proj_c4 = nn.Sequential(nn.Conv2d(embed_dim, 256, 3, 2, 1, bias=False),
                                     nn.SyncBatchNorm(256))

    def forward(self, x):
        b, _, h, w = x.shape
        low, mid, high = [
            tokens.transpose(1, 2).reshape(b, -1, h // 16, w // 16).contiguous()
            for tokens, _ in self.dinov3(x)
        ]
        local = self.sda(x)
        low = F.interpolate(low, size=local.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj_c2(torch.cat((local, low), 1)), self.proj_c3(mid), self.proj_c4(high)


class TinyFusion(nn.Module):
    """Two chained CSP outputs followed by the bypass, in checkpoint channel order."""
    def __init__(self, width, inner, depth):
        super().__init__()
        self.cv1 = ConvNormLayer_fuse(width, 2 * width, 1, 1, act="silu")
        self.cv2 = nn.Sequential(CSPLayer2(width, inner, depth))
        self.cv3 = nn.Sequential(CSPLayer2(inner, inner, depth))
        self.cv4 = ConvNormLayer_fuse(width + 2 * inner, width, 1, 1, act="silu")

    def forward(self, x):
        chain, bypass = self.cv1(x).chunk(2, 1)
        first = self.cv2(chain)
        return self.cv4(torch.cat((first, self.cv3(first), bypass), 1))


@register()
class BearTinyEncoder(HybridEncoder):
    def __init__(self, eval_spatial_size=None, dim_feedforward=512, depth=3, inner=85):
        super().__init__(in_channels=[256] * 3, feat_strides=[8, 16, 32], hidden_dim=256,
                         dim_feedforward=dim_feedforward, eval_spatial_size=eval_spatial_size,
                         use_encoder_idx=[2], num_encoder_layers=1, version="deim",
                         fuse_op="sum", expansion=0.67, act="silu", enc_act="gelu")
        self.fpn_blocks = nn.ModuleList(TinyFusion(256, inner, depth) for _ in range(2))
        self.pan_blocks = nn.ModuleList(TinyFusion(256, inner, depth) for _ in range(2))
