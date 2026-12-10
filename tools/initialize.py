"""Build a detector checkpoint from a DINOv3 backbone or random smoke-test weights."""
import argparse
import json
from pathlib import Path
from common import config


def load_s_backbone(backbone, local_path):
    """Translate timm's ViT-S+ tensor names to the detector's native DINOv3 layout."""
    import torch
    import timm
    source = timm.create_model(backbone.variant + '.lvd1689m', num_classes=0,
                               pretrained=local_path is None, checkpoint_path=local_path or '')
    tensors = source.state_dict()
    target = backbone.dinov3.state_dict()
    for name, value in target.items():
        if name in ('mask_token', 'rope_embed.periods') or name.endswith('.bias_mask'):
            continue
        if name.endswith('.attn.qkv.bias'):
            # timm's released S+ uses bias-free QKV.
            target[name] = torch.zeros_like(value)
            continue
        key = name.replace('storage_tokens', 'reg_token').replace('ls1.gamma', 'gamma_1').replace('ls2.gamma', 'gamma_2')
        key = key.replace('mlp.w1.', 'mlp.fc1_g.').replace('mlp.w2.', 'mlp.fc1_x.').replace('mlp.w3.', 'mlp.fc2.')
        target[name] = tensors.pop(key)
    if tensors:
        raise ValueError(f'Unexpected ViT-S+ tensors: {sorted(tensors)}')
    backbone.dinov3.load_state_dict(target, strict=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--pretrained', action='store_true', help='Download the matching timm DINOv3 backbone')
    group.add_argument('--backbone-weights', help='Local timm-compatible backbone safetensors/pth')
    group.add_argument('--random-init', action='store_true', help='Smoke tests only; no useful detection accuracy')
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(out)
    import torch
    import timm
    torch.set_num_threads(4)
    torch.manual_seed(42)
    cfg = config(a.config)
    backbone_key = cfg.yaml_cfg['DEIM']['backbone']
    simple_s = backbone_key == 'SimpleCNNGatedC3Backbone'
    if not simple_s:
        cfg.yaml_cfg[backbone_key]['weights_path'] = a.backbone_weights or ''
    model = cfg.model
    if simple_s and not a.random_init:
        load_s_backbone(model.backbone, a.backbone_weights)
    elif a.pretrained:
        source = timm.create_model(model.backbone.variant + '.dinov3_lvd1689m', pretrained=True, num_classes=0)
        source.head = torch.nn.Identity()
        model.backbone.body.load_state_dict(source.state_dict(), strict=True)
        del source
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'seed': 42, 'variant': model.backbone.variant, 'num_classes': cfg.yaml_cfg['num_classes'],
                'initialization': 'DINOv3 pretrained backbone; fresh detector' if not a.random_init else 'random smoke-test initialization',
                'detector_trained': False}
    torch.save({'model': model.state_dict(), 'last_epoch': -1, 'metadata': metadata}, out)
    print(json.dumps(dict(metadata, checkpoint=str(out))))


if __name__ == '__main__':
    main()
