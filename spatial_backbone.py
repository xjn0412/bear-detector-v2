"""Spatial S/L backbones with four exchanges with stride-4 and stride-8 CNN features."""
import torch
import timm
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from engine.core import register
from backbone_v2 import SafeProjection


def scaled_linear(x, projection, scale):
    """Apply the learned output scale to both weight and bias before projection."""
    return F.linear(x, projection.weight * scale[:, None], projection.bias * scale)


class SpatialExchange(nn.Module):
    """One ViT patch attends to the 16 P2 and four P3 cells covering it."""
    _keep_fp32 = True

    def __init__(self, width, final_ffn, token_width, scaled):
        super().__init__()
        self.scaled = scaled
        self._keep_fp32 = scaled
        self.num_heads = 4
        assert width % self.num_heads == 0
        self.detail_ffn = None
        if final_ffn:
            self.detail_ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                            nn.GELU(), nn.Linear(2 * width, width))
            self.ffn_scale = nn.Parameter(torch.zeros(width))
        self.norm = nn.LayerNorm(token_width)
        self.query = nn.Linear(token_width, width)
        self.keys = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(2))
        self.values = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(2))
        self.inject = nn.Linear(width, token_width)
        self.extract = nn.ModuleList(nn.Linear(token_width, width) for _ in range(2))
        self.local_gate = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(2))
        self.inject_scale = nn.Parameter(torch.full((token_width,), .01))
        self.extract_scale = nn.Parameter(torch.full((2, width), .1))

    @staticmethod
    def windows(x, patch):
        batch, channels, height, width = x.shape
        cells = x.reshape(batch, channels, height // patch, patch, width // patch, patch)
        return cells.permute(0, 2, 4, 3, 5, 1).reshape(batch, -1, patch * patch, channels)

    def forward(self, tokens, p2, p3, head_blend):
        if not self.scaled:
            return self._exchange(tokens, p2, p3, head_blend)
        # Dot products and residual updates may exceed the FP16 output range.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            return self._exchange(tokens.float(), p2.float(), p3.float(), head_blend)

    def _window_attention(self, q, spatial, head_blend):
        keys = torch.cat([self.windows(proj(x), size) for proj, x, size in zip(self.keys, spatial, (4, 2))], dim=2)
        values = torch.cat([self.windows(proj(x), size) for proj, x, size in zip(self.values, spatial, (4, 2))], dim=2)
        heads = self.num_heads
        head_dim = q.shape[-1] // heads
        products = q * keys
        if head_blend < 1:
            weights = (products.sum(-1) * q.shape[-1] ** -.5).softmax(dim=2)
            detail = (weights.unsqueeze(-1) * values).sum(2)
        if head_blend > 0:
            logits = products.unflatten(-1, (heads, head_dim)).sum(-1) * head_dim ** -.5
            weights = logits.softmax(dim=2)
            independent = (values.unflatten(-1, (heads, head_dim)) * weights.unsqueeze(-1)).sum(2).flatten(-2)
            detail = independent if head_blend == 1 else torch.lerp(detail, independent, head_blend)
        return detail

    def _exchange(self, tokens, p2, p3, head_blend):
        spatial = (p2, p3)
        q = self.query(self.norm(tokens)).unsqueeze(2)
        if (getattr(self, 'fused_attention', False) and not self.training
                and tokens.is_cuda and not torch.is_grad_enabled()):
            from spatial_window_attention import window_attention
            keys = [proj(x) for proj, x in zip(self.keys, spatial)]
            values = [proj(x) for proj, x in zip(self.values, spatial)]
            detail = window_attention(q, keys, values, head_blend)
        else:
            detail = self._window_attention(q, spatial, head_blend)
        if self.detail_ffn is not None:
            if self.scaled:
                norm, expand, activation, reduce = self.detail_ffn
                hidden = activation(expand(norm(detail)))
                detail = detail + scaled_linear(hidden, reduce, self.ffn_scale)
            else:
                detail = detail + self.ffn_scale * self.detail_ffn(detail)
        update = (scaled_linear(detail, self.inject, self.inject_scale) if self.scaled
                  else self.inject(detail) * self.inject_scale.to(tokens.dtype))
        tokens = tokens + update
        normalized = self.norm(tokens)
        outputs = []
        for i, x in enumerate(spatial):
            context = (scaled_linear(normalized, self.extract[i], self.extract_scale[i])
                       if self.scaled else self.extract[i](normalized))
            context = context.transpose(1, 2).reshape(x.shape[0], -1, 40, 40)
            context = F.interpolate(context, size=x.shape[-2:], mode='bilinear', align_corners=False)
            update = context * self.local_gate[i](x).sigmoid()
            if not self.scaled:
                update = update * self.extract_scale[i, :, None, None].to(x.dtype)
            outputs.append(x + update)
        return tokens, *outputs


@register()
class VitLargeSpatial(nn.Module):
    def __init__(self, exchange_width=96, variant="L", hidden_dim=384, exchange_enabled=True, fused_attention=False):
        super().__init__()
        from timm.models.convnext import ConvNeXt
        channels, vit_name = {
            "L": ((192, 384, 768, 1536), "vit_large_patch16_dinov3.lvd1689m"),
            "S": ((96, 192, 384, 768), "vit_small_plus_patch16_dinov3.lvd1689m"),
        }[variant]
        self.body = ConvNeXt(depths=(3, 3, 0, 0), dims=channels, num_classes=0)
        self.body.stages = self.body.stages[:2]
        self.body.head = nn.Identity()
        self.vit = timm.create_model(vit_name, pretrained=False, num_classes=0, img_size=640)
        token_width = self.vit.embed_dim
        self.exchange_interval = len(self.vit.blocks) // 4
        assert len(self.vit.blocks) == 4 * self.exchange_interval
        self.to_detail = nn.ModuleList(SafeProjection(c, exchange_width) for c in channels[:2])
        if variant == "L" and exchange_width == 192:
            for projection in self.to_detail:
                projection[1] = nn.GroupNorm(64, exchange_width)
        self.exchanges = nn.ModuleList(SpatialExchange(exchange_width, final_ffn=(i == 3),
                                                       token_width=token_width, scaled=variant == "S") for i in range(4))
        if fused_attention and (variant != 'S' or exchange_width != 96):
            raise ValueError('Fused window attention requires the 96-channel Spatial S exchange')
        for exchange in self.exchanges:
            exchange.fused_attention = fused_attention
        self.exchange_enabled = exchange_enabled
        if not exchange_enabled:
            self.exchanges.requires_grad_(False)
        self.register_buffer("head_blend", torch.tensor(1.0))
        self.detail_out = nn.ModuleList(SafeProjection(exchange_width, hidden_dim) for _ in range(2))
        self.laterals = nn.ModuleList(SafeProjection(c, hidden_dim) for c in channels[:2])
        self.semantic = SafeProjection(token_width, hidden_dim)
        self.down = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, 3, 2, 1, bias=False),
                                  nn.GroupNorm(32, hidden_dim), nn.SiLU())

    def forward(self, image):
        if image.shape[-2:] != (640,640):
            raise ValueError('Expected 640 x 640 input')
        c2 = self.body.stages[0](self.body.stem(image))
        c3 = self.body.stages[1](c2)
        p2, p3 = [proj(x) for proj, x in zip(self.to_detail,(c2,c3))]
        vit = self.vit
        tokens, rope = vit._pos_embed(vit.patch_embed(image))
        tokens = vit.norm_pre(tokens)
        prefix = vit.num_prefix_tokens
        head_blend = self.head_blend.item()
        for i, block in enumerate(vit.blocks):
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, rope=rope, use_reentrant=False)
            else:
                tokens = block(tokens, rope=rope)
            if self.exchange_enabled and (i+1) % self.exchange_interval == 0:
                exchange = self.exchanges[i // self.exchange_interval]
                patch = tokens[:,prefix:]
                if self.training and torch.is_grad_enabled():
                    patch, p2, p3 = checkpoint(exchange, patch, p2, p3, head_blend, use_reentrant=False)
                else:
                    patch, p2, p3 = exchange(patch, p2, p3, head_blend)
                tokens = torch.cat((tokens[:,:prefix],patch),dim=1)
        final = vit.norm(tokens[:,prefix:]).transpose(1,2).reshape(image.shape[0], vit.embed_dim, 40, 40)
        p4 = self.semantic(final)
        return (self.laterals[0](c2) + self.detail_out[0](p2),
                self.laterals[1](c3) + self.detail_out[1](p3), p4, self.down(p4))


@register()
class SpatialPyramid(nn.Module):
    __inject__ = ['pyramid']
    def __init__(self, pyramid):
        super().__init__()
        self.pyramid = pyramid

    def forward(self, features):
        return self.pyramid(features)
