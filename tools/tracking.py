"""Online class-aware association. One tracker per ordered video stream."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    top = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = (end - top).clip(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return overlap / np.maximum(area_a[:, None] + area_b - overlap, 1e-9)


@dataclass
class Track:
    label: int
    box: np.ndarray
    velocity: np.ndarray
    seen: int

    def predict(self, frame):
        return self.box + self.velocity * (frame - self.seen)


class Tracker:
    """Two passes allow weak observations to extend but never initiate tracks."""
    def __init__(self, threshold=.35, low=.1, min_iou=.25, max_age=15):
        if not 0 <= low <= threshold <= 1 or not 0 < min_iou <= 1 or max_age < 0:
            raise ValueError("Check score thresholds, IoU and max_age")
        self.threshold, self.low = threshold, low
        self.min_iou, self.max_age = min_iou, max_age
        self.reset()

    def reset(self):
        self.tracks = {}
        self.frame = 0
        self.next_id = 1

    def update(self, boxes, scores, labels):
        """Return (detection index, track ID) pairs. Call even for empty frames."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores, labels = np.asarray(scores), np.asarray(labels)
        if scores.shape != (len(boxes),) or labels.shape != scores.shape:
            raise ValueError("Misaligned detections")
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Nonfinite detections")
        self.frame += 1
        self.tracks = {i: t for i, t in self.tracks.items()
                       if self.frame - t.seen <= self.max_age + 1}
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        high = np.flatnonzero(valid & (scores >= self.threshold))
        weak = np.flatnonzero(valid & (scores >= self.low) & (scores < self.threshold))
        assigned = {}
        remaining = list(self.tracks)
        for indices in (high, weak):
            if not remaining or not len(indices):
                continue
            tracks = [self.tracks[i] for i in remaining]
            pred = np.stack([t.predict(self.frame) for t in tracks])
            overlap = iou(pred, boxes[indices])
            same = np.array([t.label for t in tracks])[:, None] == labels[indices]
            allowed = same & (overlap >= self.min_iou)
            cost = np.where(allowed, 1 - overlap, 1e6)
            for row, col in zip(*linear_sum_assignment(cost)):
                if not allowed[row, col]:
                    continue
                j, t = int(indices[col]), tracks[row]
                delta = (boxes[j] - t.box) / (self.frame - t.seen)
                translation = (delta[:2] + delta[2:]) / 2
                t.velocity = .3 * t.velocity + .7 * np.tile(translation, 2)
                t.seen, t.box = self.frame, boxes[j].copy()
                assigned[j] = remaining[row]
            used = set(assigned.values())
            remaining = [i for i in remaining if i not in used]
        for j in high.tolist():
            if j not in assigned:
                self.tracks[self.next_id] = Track(int(labels[j]), boxes[j].copy(),
                                                  np.zeros(4), self.frame)
                assigned[j] = self.next_id
                self.next_id += 1
        return sorted(assigned.items())
