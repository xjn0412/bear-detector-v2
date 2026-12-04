"""Initialize the 48-channel P2 bottleneck from a Spatial S-128 COCO checkpoint."""
import argparse
from pathlib import Path

import torch

from common import ROOT, config, digest, weights


def prune_p2(state, target):
    prefix = 'encoder.pyramid.fpn_blocks.2.'
    output = state[prefix + 'cv4.conv.weight']
    keep = 48
    old = 80
    skip = 256
    if output.shape[1] != skip + 2 * old:
        raise ValueError('Expected the original 80-channel, stride-4 S-128 fusion')
    # Rank each branch channel by its downstream projection norm, after BN folding.
    gamma = state[prefix + 'cv4.norm.weight']
    var = state[prefix + 'cv4.norm.running_var']
    folded = output * (gamma / (var + 1e-5).sqrt())[:, None, None, None]
    scores = folded.square().sum(dim=(0, 2, 3))
    second, third = [s.topk(keep).indices.sort().values for s in scores[skip:].split(old)]
    final = torch.cat((torch.arange(skip), skip + second, skip + old + third))
    output_state = {}
    for name, want in target.items():
        src = state[name]
        key = name.removeprefix(prefix)
        if name.startswith(prefix) and src.shape != want.shape:
            if key == 'cv4.conv.weight':
                src = src.index_select(1, final)
            elif key.startswith(('cv2.0.', 'cv3.0.')):
                idx = second if key.startswith('cv2.') else third
                if '.bottlenecks.' in key:
                    src = src.index_select(0, idx)
                    if src.ndim == 4:
                        src = src.index_select(1, idx)
                elif key.startswith(('cv2.0.conv1.', 'cv3.0.conv1.')):
                    # Keep the same indices on both sides of the CSPLayer2 split.
                    src = src.index_select(0, torch.cat((idx, old + idx)))
                    if src.ndim == 4 and key.startswith('cv3.'):
                        src = src.index_select(1, second)
                else:
                    raise ValueError('Unexpected P2 key: ' + name)
            else:
                raise ValueError('Unexpected P2 key: ' + name)
        if src.shape != want.shape:
            raise ValueError('Unexpected shape: ' + name)
        output_state[name] = src
    if set(state) != set(target):
        raise ValueError('Source and target state keys differ')
    return output_state, [second.tolist(), third.tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source, _ = weights(args.checkpoint)
    model = config(ROOT / 'configs/inference/spatial-s-neck128-p2lite.yml').model
    state, channels = prune_p2(source, model.state_dict())
    model.load_state_dict(state, strict=True)
    metadata = dict(source_sha256=digest(args.checkpoint), retained_p2_channels=channels)
    with args.output.open('xb') as stream:
        torch.save(dict(model=state, last_epoch=-1, metadata=metadata), stream)


if __name__ == '__main__':
    main()
