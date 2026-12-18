"""Evaluate predicted instance masks, including detector errors, on COCO val2017."""
import argparse
import os
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import distributed as dist

from predict_instances import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/V2-T-ViT.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mask-head", required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.05)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        if args.device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo")
    rank = dist.get_rank() if world > 1 else 0
    gt = COCO(str(args.coco / "annotations/instances_val2017.json"))
    model = Predictor(args.config, args.checkpoint, args.device,
                      "configs/coco-classes.json", args.mask_head)
    results = []
    for i, image_id in enumerate(sorted(gt.imgs)[rank::world]):
        with Image.open(args.coco / "val2017" / gt.imgs[image_id]["file_name"]) as im:
            row = model.predict(im, args.threshold, limit=100)
        for d in row["detections"]:
            results.append(dict(image_id=image_id, category_id=d["category_id"],
                                segmentation=d["segmentation"], score=d["score"]))
        if not rank and i % 200 == 0:
            print("Images per worker", i, flush=True)
    if world > 1:
        parts = [None] * world if rank == 0 else None
        dist.gather_object(results, parts, dst=0)
        dist.destroy_process_group()
        if rank:
            return
        results = [r for part in parts for r in part]
    if not results:
        raise ValueError("No predictions passed the confidence threshold")
    ev = COCOeval(gt, gt.loadRes(results), "segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    print("COCO mask AP x100", (ev.stats[:6] * 100).round(5))


if __name__ == "__main__":
    main()
