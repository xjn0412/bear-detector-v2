"""ConvNeXt-S local features and DINOv3 ViT-S+ for the epoch-90 detector."""
import timm
import torch
from torch import nn
import torch.nn.functional as F

from engine.backbone.dinov3 import DinoVisionTransformer
from engine.core import register


def projection(channels):
    return nn.Sequential(nn.Conv2d(channels, 256, 1, bias=False), nn.SyncBatchNorm(256))


@register()
class BearSmallBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = DinoVisionTransformer(name="dinov3_vits16plus")
        net = timm.create_model("convnext_small.dinov3_lvd1689m", pretrained=False, num_classes=0)
        self.cnn = nn.Sequential(net.stem, net.stages[0], net.stages[1])
        self.p3 = projection(576)
        self.p4 = projection(384)
        self.p5 = projection(384)

    def forward(self, x):
        taps = self.vit.get_intermediate_layers(x, n=[5, 8, 11])
        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        a, b, c = [t.transpose(1, 2).reshape(x.shape[0], 384, h, w) for t in taps]
        early = F.interpolate(a, scale_factor=2., mode="bilinear", align_corners=False)
        late = F.interpolate(c, scale_factor=.5, mode="bilinear", align_corners=False)
        return self.p3(torch.cat([early, self.cnn(x)], 1)), self.p4(b), self.p5(late)
