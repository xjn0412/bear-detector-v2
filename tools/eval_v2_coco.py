"""Evaluate BEAR v2 T, S and L box predictions on COCO val2017 at 640 pixels."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from common import Inference, load_model
from bear.weights import resolve


class Images(Dataset):
    def __init__(self, root, images):
        self.root, self.images = root, images
        self.transform = Compose([Resize((640, 640)), ToTensor(),
                                  Normalize([.485, .456, .406], [.229, .224, .225])])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        row = self.images[index]
        with Image.open(self.root / row["file_name"]) as im:
            return row["id"], torch.tensor(im.size), self.transform(im.convert("RGB"))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--model", default="bear2t.pt", help="bear2t.pt, bear2s.pt, bear2l.pt or an exported COCO .pt bundle")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--half", action="store_true", help="Use CUDA mixed precision")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    checkpoint, config, _, _ = resolve(args.model)
    cfg, core = load_model(config, checkpoint)
    model = Inference.create(core, cfg.postprocessor, amp=args.half).to(args.device)
    if cfg.yaml_cfg["num_classes"] != 80 or not cfg.yaml_cfg.get("remap_mscoco_category"):
        raise ValueError("Use an original COCO detector for this evaluation")
    gt = COCO(str(args.coco / "annotations/instances_val2017.json"))
    categories = np.array(sorted(gt.getCatIds()))
    if len(categories) != 80:
        raise ValueError("Expected COCO's 80 classes")
    data = Images(args.coco / "val2017", list(gt.imgs.values()))
    output = []
    for i, (ids, sizes, images) in enumerate(DataLoader(data, args.batch, num_workers=4)):
        labels, boxes, scores = model(images.to(args.device), sizes.to(args.device))
        boxes[:, :, 2:] -= boxes[:, :, :2]
        output.append(np.column_stack([
            np.repeat(ids.numpy(), scores.shape[1]), boxes.cpu().numpy().reshape(-1, 4),
            scores.cpu().numpy().ravel(), categories[labels.cpu().numpy().ravel()]]))
        if i % 50 == 0:
            print(i, flush=True)
    # COCO ignores predictions after the top 100 per image and category.
    evaluator = COCOeval(gt, gt.loadRes(np.concatenate(output)), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    print(model.precision_report)
    print("COCO AP x100", (100 * evaluator.stats[:6]).round(5))


if __name__ == "__main__":
    main()
