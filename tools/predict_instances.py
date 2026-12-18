"""Run BEAR on one image or stream video to JSON Lines with optional instance masks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from common import digest, load_model
from instance_masks import MaskHead, paste_mask
from tracking import Tracker


def encode_mask(mask):
    from pycocotools import mask as mask_utils
    rle = mask_utils.encode(np.asfortranarray(mask.cpu().numpy()))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


class Predictor:
    def __init__(self, config, checkpoint, device, classes=None, mask_head=None):
        cfg, detector = load_model(config, checkpoint)
        self.model = detector.to(device).eval()
        self.post = cfg.postprocessor.deploy().to(device)
        self.device = device
        self.names = None
        if classes:
            schema = json.loads(Path(classes).read_text())
            if len(schema["classes"]) != cfg.yaml_cfg["num_classes"]:
                raise ValueError("Class count mismatch")
            self.names = schema["classes"]
        self.head = MaskHead.load(mask_head, digest(checkpoint), device) if mask_head else None
        self.transform = Compose([Resize((640, 640)), ToTensor(),
                                  Normalize([.485, .456, .406], [.229, .224, .225])])

    @torch.inference_mode()
    def predict(self, image, threshold=.35, tracker=None, limit=300):
        w, h = image.size
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        feats = self.model.encoder(self.model.backbone(x))
        outputs = self.model.decoder(feats)
        labels, boxes, scores = self.post(outputs, torch.tensor([[w, h]], device=self.device))
        labels, boxes, scores = labels[0], boxes[0], scores[0]
        if not (torch.isfinite(boxes).all() and torch.isfinite(scores).all()):
            raise FloatingPointError("Nonfinite detector output")
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        keep = torch.where(valid & (scores >= (tracker.low if tracker else threshold)))[0][:limit]
        boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
        if tracker is None:
            pairs = [(i, None) for i in range(len(scores))]
        else:
            pairs = tracker.update(boxes.cpu().numpy(), scores.cpu().numpy(), labels.cpu().numpy())
        if self.head is not None and pairs:
            selected = boxes[[i for i, _ in pairs]]
            normalized = selected / boxes.new_tensor([w, h, w, h])
            rois = torch.nn.functional.pad(normalized, (1, 0))
            logits = self.head(feats[0], rois)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite mask output")
        detections = []
        for k, (i, identity) in enumerate(pairs):
            label, xyxy = int(labels[i]), boxes[i].tolist()
            item = dict(class_index=label, xyxy=xyxy, score=float(scores[i]))
            if self.names:
                item.update(name=self.names[label]["name"], category_id=self.names[label]["category_id"])
            if identity is not None:
                item["track_id"] = identity
            if self.head is not None:
                item["segmentation"] = encode_mask(paste_mask(logits[k], xyxy, h, w))
            detections.append(item)
        return dict(width=w, height=h, detections=detections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path)
    src.add_argument("--video", type=Path, help="Track objects in frame order")
    parser.add_argument("--config", default="configs/V2-T-ViT.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--classes", help="Optional BEAR class mapping JSON")
    parser.add_argument("--mask-head", help="Detector-specific mask weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=.35)
    parser.add_argument("--low", type=float, default=.1, help="Recovery threshold for existing tracks")
    parser.add_argument("--iou", type=float, default=.25)
    parser.add_argument("--max-age", type=int, default=15, help="Allowed missing frames")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    if args.output.exists():
        parser.error("Choose a new output filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = Predictor(args.config, args.checkpoint, args.device, args.classes, args.mask_head)
    if args.image:
        with Image.open(args.image) as im:
            result = model.predict(im, args.threshold)
        result["image"] = str(args.image)
        args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
        return

    import cv2
    tracker = Tracker(args.threshold, args.low, args.iou, args.max_age)
    capture = cv2.VideoCapture(str(args.video))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode video {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        size = frame.shape[:2]
        with args.output.open("x") as out:
            index = 0
            while ok:
                if frame.shape[:2] != size:
                    raise ValueError("Resolution changed within the stream")
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                row = model.predict(rgb, tracker=tracker)
                row["frame"] = index
                if math.isfinite(fps) and fps > 0:
                    row["time_s"] = index / fps
                print(json.dumps(row, allow_nan=False), file=out)
                index += 1
                ok, frame = capture.read()
    finally:
        capture.release()


if __name__ == "__main__":
    main()
