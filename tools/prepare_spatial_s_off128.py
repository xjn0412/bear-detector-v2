"""Build a speed-test initialization for a 128-channel neck from S E112 exchange-off."""
import argparse
from pathlib import Path

import torch

from common import ROOT, config, digest, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sha = digest(args.checkpoint)
    if sha != '7a020503203253473a264b96d2e318b86b971b9753172c4b2afe3bf0d685288d':
        raise ValueError('Expected the published checksum for the exchange-off E112 donor')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = config(ROOT / 'configs/inference/spatial-s-neck128-off.yml').model
    source, checkpoint = weights(args.checkpoint)
    if model.backbone.exchange_enabled or checkpoint['last_epoch'] != 111:
        raise ValueError('Exchange flag or donor epoch mismatch')
    target = model.state_dict()
    reused = {k for k, v in target.items() if k in source and source[k].shape == v.shape}
    for key in reused:
        target[key] = source[key]
    model.load_state_dict(target, strict=True)
    metadata = dict(source_sha256=sha, seed=42, reused_parameters=sum(
        p.numel() for k, p in model.named_parameters() if k in reused))
    with args.output.open('xb') as stream:
        torch.save(dict(model=target, last_epoch=-1, metadata=metadata), stream)


if __name__ == '__main__':
    main()
