"""Train only the ROI head using COCO-format instance annotations and a frozen detector."""
import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

from common import digest, load_model
from instance_masks import MaskHead


class Instances(Dataset):
    def __init__(self, images, annotations, train):
        self.root = Path(images)
        self.coco = COCO(str(annotations))
        self.train = train
        self.samples = []
        self.transform = Compose([Resize((640, 640)), ToTensor(),
                                  Normalize([.485, .456, .406], [.229, .224, .225])])
        for key, anns in self.coco.imgToAnns.items():
            valid = [a for a in anns if not a.get("iscrowd", 0) and a.get("segmentation")
                     and min(a["bbox"][2:]) > 0 and a.get("area", 1) > 0]
            if valid:
                self.samples.append((key, valid))
        if not self.samples:
            raise ValueError("No non-crowd instances with segmentation and valid boxes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        key, annotations = self.samples[index]
        info = self.coco.imgs[key]
        with Image.open(self.root / info["file_name"]) as img:
            w, h = img.size
            image = self.transform(img.convert("RGB"))
        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"Annotation size mismatch for image {key}")
        if self.train and len(annotations) > 16:
            annotations = random.sample(annotations, 16)
        boxes, masks = [], []
        for ann in annotations:
            x, y, bw, bh = ann["bbox"]
            box = np.array([x, y, x + bw, y + bh], dtype=np.float32)
            if self.train:
                box += np.random.uniform(-.06, .06, 4) * [bw, bh, bw, bh]
            box = np.clip(box, 0, [w, h, w, h])
            if np.any(box[2:] <= box[:2]):
                raise ValueError(f"Empty box for annotation {ann['id']}")
            mask = Image.fromarray(self.coco.annToMask(ann) * 255)
            crop = mask.resize((28, 28), Image.Resampling.BILINEAR, box=tuple(box))
            masks.append(torch.from_numpy(np.array(crop)).float() / 255)
            boxes.append(box / [w, h, w, h])
        boxes = torch.tensor(np.array(boxes), dtype=torch.float32)
        masks = torch.stack(masks)
        if self.train and random.random() < .5:
            image, masks = image.flip(-1), masks.flip(-1)
            boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        return image, boxes, masks


def collate(rows):
    images, boxes, masks = zip(*rows)
    rois = [F.pad(b, (1, 0), value=float(i)) for i, b in enumerate(boxes)]
    return torch.stack(images), torch.cat(rois), torch.cat(masks)


def features(model, images):
    with torch.no_grad():
        return model.encoder(model.backbone(images))[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/V2-T-ViT.yml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.steps, args.batch) < 1 or args.output.exists():
        p.error("Use positive steps and batch and a new output path")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = Instances(args.images, args.annotations, True)
    loader = DataLoader(data, args.batch, shuffle=True, collate_fn=collate,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    _, detector = load_model(args.config, args.checkpoint)
    detector.requires_grad_(False).to(args.device).eval()
    identity = digest(args.checkpoint)
    step = 0
    while step < args.steps:
        for images, boxes, masks in loader:
            fmap = features(detector, images.to(args.device))
            if step == 0:
                head = MaskHead(fmap.shape[1]).to(args.device)
                opt = torch.optim.AdamW(head.parameters(), lr=.001)
                schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00005)
            target = masks.to(args.device)
            logits = head(fmap, boxes.to(args.device))
            probs = logits.sigmoid()
            dice = (2 * (probs * target).sum((1, 2)) + 1) / ((probs + target).sum((1, 2)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"step {step} loss {loss.item():.4f}", flush=True)
            if step == args.steps:
                break
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(detector_sha256=identity, channels=head.channels,
                    head=head.state_dict(), steps=step), args.output)


if __name__ == "__main__":
    main()
