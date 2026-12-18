"""Load the three families in separate Python processes (both DETRs use engine)."""
import hashlib
import sys
from pathlib import Path

import torch


def build(name, nc=80):
    """Return detector, loss module and checkpoint checksum."""
    transfer = nc != 80
    if name.startswith("yolo26"):
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.cfg import get_cfg
        path = Path(name + ".pt")
        base = YOLO(path).model.float()
        if transfer:
            model = DetectionModel(base.yaml.copy(), nc=nc, verbose=False)
            model.load(base)
            model.args = get_cfg()
        else:
            model = base
        criterion = None
    else:
        if name.startswith("bear"):
            from bear.weights import resolve
            from tools.common import config
            path, yaml, _, _ = resolve(name + ".pt")
            cfg = config(yaml)
        else:
            root = Path("RT-DETRv4-main").resolve()
            sys.path.insert(0, str(root))
            from engine.core import YAMLConfig
            cfg = YAMLConfig(str(root / f"configs/rtv4/rtv4_hgnetv2_{name[-1]}_coco.yml"))
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
            cfg.yaml_cfg["RTv4Criterion"]["losses"] = ["mal", "boxes", "local"]
            path = Path("rt" + name[-1] + ".pth")
        cfg.yaml_cfg.update(num_classes=nc, remap_mscoco_category=False)
        model = cfg.model
        ck = torch.load(path, map_location="cpu", weights_only=True)
        state = ck["ema"]["module"] if "ema" in ck else ck["model"]
        if transfer:
            state = {k:v for k,v in state.items() if not k.startswith((
                "decoder.dec_score_head.", "decoder.enc_score_head.", "decoder.denoising_class_embed."))}
        missing, extra = model.load_state_dict(state, strict=not transfer)
        if extra or any(not k.startswith(("decoder.dec_score_head.", "decoder.enc_score_head.",
                                           "decoder.denoising_class_embed.")) for k in missing):
            raise ValueError((missing, extra))
        criterion = cfg.criterion.cuda() if transfer else None
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    # RT-DETRv4 keeps the fixed 640 position encodings outside registered buffers.
    if name.startswith("rtdetrv4"):
        for k, v in vars(model.encoder).items():
            if k.startswith("pos_embed") and torch.is_tensor(v):
                setattr(model.encoder, k, v.cuda())
    return model.float().cuda(), criterion, digest
