"""BEAR v2 L. ConvNeXt local features, ViT-L taps and a 384-channel CSP pyramid."""
import timm
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.convnext import ConvNeXt

from engine.core import register
from engine.deim.hybrid_encoder import ConvNormLayer_fuse, HybridEncoder, TransformerEncoderLayer


def skip_weights(module, args, kwargs):
    return args, dict(kwargs, need_weights=False)


def attention():
    layer = TransformerEncoderLayer(384, 6, 768, 0, "gelu")
    layer.self_attn.register_forward_pre_hook(skip_weights, with_kwargs=True)
    return layer


@register()
class BearLargeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=False,
                                     num_classes=0, img_size=640, dynamic_img_size=False)
        # Recompute ViT activations during backpropagation on 24 GB devices.
        self.vit.set_grad_checkpointing(True)
        cnn = ConvNeXt(depths=(3, 3, 0, 0), dims=(192, 384, 768, 1536), num_classes=0)
        self.cnn = nn.Sequential(cnn.stem, cnn.stages[0], cnn.stages[1])
        self.taps = nn.ModuleList(nn.Conv2d(1024, 384, 1, bias=False) for _ in range(3))
        self.merge = nn.Conv2d(768, 384, 1, bias=False)
        self.norms = nn.ModuleList(nn.SyncBatchNorm(384) for _ in range(3))
        # Preserve the convolution layout used by the original detector.
        for part in (self.cnn, self.taps, self.merge):
            part.to(memory_format=torch.channels_last)
        self.s4 = attention()
        self.register_buffer("pos4", HybridEncoder.build_2d_sincos_position_embedding(40, 40, 384))

    def enable_multiscale(self):
        # Switch only the training instance to timm's dynamic rotary grid.
        from timm.layers import Format
        self.vit.dynamic_img_size = True
        self.vit.patch_embed.strict_img_size = False
        self.vit.patch_embed.flatten = False
        self.vit.patch_embed.output_fmt = Format.NHWC

    def train(self, mode=True):
        super().train(mode)
        self.vit.set_grad_checkpointing(mode)
        return self

    def forward(self, x):
        grid = x.shape[-1] // 16 if self.training else 40
        tokens = self.vit.forward_intermediates(x, indices=[11, 17, 23], norm=True,
                                                output_fmt="NLC", intermediates_only=True)
        early, mid, late = [t.transpose(1, 2).reshape(x.shape[0], 1024, grid, grid) for t in tokens]
        up = F.interpolate(self.taps[0](early), scale_factor=2, mode="bilinear", align_corners=False)
        fine = self.norms[0](self.merge(torch.cat((up, self.cnn(x)), dim=1)))
        mid = self.norms[1](self.taps[1](mid))
        late = self.norms[2](self.taps[2](F.avg_pool2d(late, 2)))
        pos = self.pos4 if grid == 40 else HybridEncoder.build_2d_sincos_position_embedding(
            grid, grid, 384).to(mid.device)
        mid = self.s4(mid.flatten(2).transpose(1, 2), pos_embed=pos)
        return fine, mid.transpose(1, 2).reshape(x.shape[0], 384, grid, grid), late


def conv(a, b, k, stride=1):
    return ConvNormLayer_fuse(a, b, k, stride, act="silu")


class Bottleneck(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(192, 192, 3), conv(192, 192, 3))

    def forward(self, x):
        return x + self.net(x)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = conv(768, 384, 1)
        self.path = nn.Sequential(*(Bottleneck() for _ in range(4)))
        self.out = conv(384, 384, 1)

    def forward(self, a, b):
        skip, y = self.mix(torch.cat((a, b), 1)).chunk(2, 1)
        return self.out(torch.cat((skip, self.path(y)), 1))


@register()
class BearLargeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.p5 = attention()
        self.register_buffer("pos", HybridEncoder.build_2d_sincos_position_embedding(20, 20, 384))
        self.stages = nn.ModuleList(Fusion() for _ in range(4))
        self.down = nn.ModuleList(conv(384, 384, 3, 2) for _ in range(2))
        self.to(memory_format=torch.channels_last)

    def forward(self, feats):
        a, b, c = feats
        pos = self.pos
        if self.training and c.shape[-1] != 20:
            pos = HybridEncoder.build_2d_sincos_position_embedding(c.shape[-1], c.shape[-2], 384).to(c.device)
        z = self.p5(c.flatten(2).transpose(1, 2), pos_embed=pos).transpose(1, 2).reshape_as(c)
        t4 = self.stages[0](F.interpolate(z, scale_factor=2, mode="nearest"), b)
        t3 = self.stages[1](F.interpolate(t4, scale_factor=2, mode="nearest"), a)
        n4 = self.stages[2](self.down[0](t3), t4)
        n5 = self.stages[3](self.down[1](n4), z)
        return [t3, n4, n5]
