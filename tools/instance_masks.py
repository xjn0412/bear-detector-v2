"""Class-agnostic ROI masks on the highest-resolution BEAR neck feature."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align


class MaskHead(nn.Module):
    """ROIs are [batch index, x1, y1, x2, y2] in normalized image coordinates."""
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.reduce = nn.Conv2d(channels, 64, 1)
        blocks = []
        for _ in range(4):
            blocks.extend([nn.Conv2d(64, 64, 3, padding=1, bias=False),
                           nn.GroupNorm(8, 64), nn.SiLU()])
        self.mask = nn.Sequential(*blocks, nn.ConvTranspose2d(64, 32, 2, 2),
                                  nn.SiLU(), nn.Conv2d(32, 1, 1))

    def forward(self, feature, rois):
        if not len(rois):
            return feature.new_empty((0, 28, 28))
        h, w = feature.shape[-2:]
        boxes = rois * rois.new_tensor([1, w, h, w, h])
        crops = roi_align(self.reduce(feature.float()), boxes, 14, sampling_ratio=2, aligned=True)
        return self.mask(crops).squeeze(1)

    @classmethod
    def load(cls, path, detector_digest, device):
        pkg = torch.load(path, map_location="cpu", weights_only=True)
        if pkg["detector_sha256"] != detector_digest:
            raise ValueError("Mask head was fitted to a different detector checkpoint")
        head = cls(pkg["channels"])
        head.load_state_dict(pkg["head"], strict=True)
        return head.to(device).eval()


def paste_mask(logit, xyxy, height, width):
    """Place one mask in the original image, clipping only after sampling."""
    x1, y1, x2, y2 = xyxy
    out = torch.zeros((height, width), device=logit.device, dtype=torch.uint8)
    if x2 <= x1 or y2 <= y1:
        return out
    x = (torch.arange(width, device=logit.device) + .5 - x1) * (2 / (x2 - x1)) - 1
    y = (torch.arange(height, device=logit.device) + .5 - y1) * (2 / (y2 - y1)) - 1
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((gx, gy), -1)[None]
    values = F.grid_sample(logit[None, None].sigmoid(), grid, align_corners=False)
    return (values[0, 0] >= .5).to(torch.uint8)
