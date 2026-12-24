"""Box diagnostics for validation. AP and model selection use the COCO evaluator."""

from collections import Counter, defaultdict

import numpy as np


def matched_scores(array, annotations):
    """Class-aware greedy matches in descending score order, independently per image.

    Input columns: image ID, x, y, width, height, score, class ID.
    Each prediction keeps its TP flag at all cutoffs that include its score.
    """
    truth = defaultdict(lambda: defaultdict(list))
    for a in annotations:
        if not a.get("iscrowd"):
            truth[a["image_id"]][a["category_id"]].append(a["bbox"])
    rows = np.asarray(array, dtype=float).reshape(-1, 7)
    rows = rows[(rows[:, 3] > 0) & (rows[:, 4] > 0)]
    if np.any(np.diff(rows[:, 0]) < 0):
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
    edges = np.r_[0, np.flatnonzero(np.diff(rows[:, 0])) + 1, len(rows)]
    hit = np.zeros(len(rows), dtype=bool)
    for start, end in zip(edges[:-1], edges[1:]):
        if start == end:
            continue
        image = rows[start:end]
        for category, boxes in truth.get(image[0, 0], {}).items():
            indices = np.flatnonzero(image[:, 6] == category)
            if not len(indices):
                continue
            indices = indices[np.argsort(-image[indices, 5], kind="stable")]
            pred = image[indices, 1:5]
            gt = np.asarray(boxes, dtype=float)
            lo = np.maximum(pred[:, None, :2], gt[:, :2])
            hi = np.minimum((pred[:, :2] + pred[:, 2:])[:, None], gt[:, :2] + gt[:, 2:])
            inter = np.maximum(hi - lo, 0).prod(2)
            union = pred[:, 2:].prod(1)[:, None] + gt[:, 2:].prod(1) - inter
            iou = inter / np.maximum(union, 1e-12)
            for i in np.flatnonzero((iou >= 0.5).any(axis=1)):
                j = iou[i].argmax()
                if iou[i, j] >= 0.5:
                    hit[start + indices[i]] = True
                    iou[:, j] = 0
    return rows[:, 5], rows[:, 6], hit


def operating_point(scores, classes, hit, targets, *, threshold=None, grid=None):
    """Maximize macro F1 over distinct scores or evaluate a supplied fixed cutoff.

    Group ties before scoring. On equal maxima prefer the higher confidence.
    Only classes with non-crowd targets enter macro means. Counts are pooled.
    """
    scores = np.asarray(scores, dtype=float)
    classes = np.asarray(classes, dtype=np.int64)
    hit = np.asarray(hit, dtype=bool)
    totals = Counter(targets)
    if not (scores.shape == classes.shape == hit.shape and scores.ndim == 1):
        raise ValueError("Expected one score, class and match per detection")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Confidence must be finite and in [0, 1]")
    n = max(1, len(totals))
    curve = np.zeros(len(grid)) if grid is not None else None
    # Each class contributes changes in F1 at its own prediction scores.
    # Merging those changes avoids a detections-by-classes matrix.
    order = np.argsort(classes, kind="stable")
    groups = []
    for c, size in totals.items():
        left, right = np.searchsorted(classes, [c, c + 1], sorter=order)
        if left == right:
            continue
        idx = order[left:right]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        s = scores[idx]
        tp = hit[idx].cumsum()
        f1 = 2 * tp / (size + np.arange(1, len(s) + 1))
        if grid is not None:
            curve += np.r_[0., f1][np.searchsorted(-s, -np.asarray(grid), side="right")] / n
        groups.append((s, tp, size, np.diff(f1, prepend=0.)))

    if threshold is None:
        threshold = 0.25  # Deterministic fallback if no detection matched.
        if hit.any() and groups:
            values = np.concatenate([g[0] for g in groups])
            changes = np.concatenate([g[3] for g in groups])
            ranking = np.argsort(-values, kind="stable")
            ordered = values[ranking]
            ends = np.r_[ordered[1:] != ordered[:-1], True]
            means = np.cumsum(changes[ranking])[ends] / n
            best = np.flatnonzero(means >= means.max() - 1e-12)[0]
            threshold = float(ordered[ends][best])

    precision = recall = f1 = 0.
    for s, tp, size, _ in groups:
        k = int(np.searchsorted(-s, -threshold, side="right"))
        if k:
            correct = int(tp[k - 1])
            precision += correct / k
            recall += correct / size
            f1 += 2 * correct / (k + size)
    total = sum(totals.values())

    def counts(t):
        keep = scores >= t
        correct = int(np.count_nonzero(hit & keep))
        return correct, int(keep.sum()) - correct, total - correct

    tp, fp, fn = counts(threshold)
    a, b, c = counts(0.25)
    metrics = dict(tp=tp, fp=fp, fn=fn, precision=precision/n, recall=recall/n,
                   f1=f1/n, confidence=float(threshold),
                   precision_micro_025=a/max(1, a+b), recall_micro_025=a/max(1, a+c))
    return metrics, curve
