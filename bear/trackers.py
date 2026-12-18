"""Optional tracking backends. BEAR supplies detections and appearance features."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np


BACKENDS = ("bear", "ultralytics-tracker", "botsort", "bytetrack")


def canonical_name(name):
    name = str(name).lower().removesuffix(".yaml")
    name = {"ultralytics": "ultralytics-tracker", "builtin": "bear"}.get(name, name)
    if name not in BACKENDS:
        raise ValueError(f"Unknown tracker {name!r}. Choose from {', '.join(BACKENDS)}")
    return name


def make_tracker(name, conf, iou, max_age):
    name = canonical_name(name)
    if max_age is not None and (not isinstance(max_age, int) or max_age < 0):
        raise ValueError("max_age must be a nonnegative frame count")
    if name == "bear":
        from tools.tracking import Tracker
        return Tracker(threshold=conf, low=min(.1, conf),
                       min_iou=.25 if iou is None else iou,
                       max_age=15 if max_age is None else max_age)
    if iou is not None:
        raise ValueError("iou controls the bear tracker. Omit it for other trackers.")
    return Association(name, conf, max_age)


@contextmanager
def capture_p3(backend, enabled):
    """Capture the actual decoder input, including an AMP retry, for one frame only."""
    holder = []
    if not enabled:
        yield holder
        return

    def record(module, inputs):
        holder[:] = [inputs[0][0].detach()]

    handle = backend.core.decoder.register_forward_pre_hook(record)
    try:
        yield holder
    finally:
        handle.remove()


def appearance(p3, boxes, shape):
    """Pool four quadrant descriptors using BEAR's independent x/y resize factors."""
    import torch
    from torchvision.ops import roi_align

    if not len(boxes):
        return None
    h, w = shape
    fh, fw = p3.shape[-2:]
    coords = torch.as_tensor(boxes, dtype=torch.float32, device=p3.device)
    coords = coords * coords.new_tensor([fw / w, fh / h, fw / w, fh / h])
    pooled = roi_align(p3.float(), [coords], output_size=2, sampling_ratio=1, aligned=True)
    pooled = torch.nn.functional.normalize(pooled, dim=1).flatten(2).transpose(1, 2)
    # Keep the four locations distinct and compress each 256-channel point to 64.
    return pooled.reshape(len(boxes), 4, 64, -1).mean(-1).flatten(1).cpu().numpy()


class Association:
    """One independent upstream tracker per source. No YOLO model is loaded."""

    def __init__(self, name, conf, max_age):
        try:
            import lap  # ensure the assignment solver is available before tracker import
            import yaml
            from ultralytics.engine.results import Boxes
            from ultralytics.trackers.track import TRACKER_MAP
            from ultralytics.utils import ROOT
        except ImportError as exc:
            raise RuntimeError("Install the tracking extra with pip install -e '.[tracking]'") from exc
        if name not in TRACKER_MAP:
            raise RuntimeError("This tracker requires the Ultralytics version in the tracking extra")
        self.boxes_type = Boxes
        self.conf = conf
        self.needs_p3 = name == "ultralytics-tracker"
        self.max_age = max_age
        path = ROOT / "cfg" / "trackers" / (name + ".yaml")
        args = SimpleNamespace(**yaml.safe_load(path.read_text(encoding="utf-8")))
        if not self.needs_p3:
            args.track_high_thresh = args.new_track_thresh = conf
            args.track_low_thresh = min(conf, args.track_low_thresh)
            if max_age is not None:
                args.track_buffer = max_age
        self.tracker = TRACKER_MAP[name](args=args)

    def associate(self, boxes, scores, labels, image, fps, p3):
        """Return filtered boxes, IDs, scores and labels in upstream track order."""
        w, h = image.size
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        floor = min(self.conf, .065 if self.needs_p3 else .1)
        indices = valid & (scores >= floor)
        inputs = np.column_stack((boxes[indices], scores[indices], labels[indices])).astype(np.float32)
        detections = self.boxes_type(inputs, (h, w))
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        kwargs = {}
        if self.needs_p3:
            dt = 1 / (fps or 30)
            if self.max_age is not None:
                self.tracker.args.max_age = (self.max_age + 1) * dt
            kwargs.update(feats=appearance(p3, inputs[:, :4], (h, w)), dt=dt, conf_thresh=self.conf)
        tracks = self.tracker.update(detections, bgr, **kwargs)
        tracks = np.asarray(tracks, dtype=np.float32).reshape(-1, 8)
        if not np.isfinite(tracks).all():
            raise FloatingPointError("Tracker produced a nonfinite result")
        xyxy = tracks[:, :4].clip(0, [w, h, w, h])
        pairs = [(i, int(tid)) for i, tid in enumerate(tracks[:, 4])
                 if (xyxy[i, 2:] > xyxy[i, :2]).all()]
        return xyxy, tracks[:, 5], tracks[:, 6], pairs
