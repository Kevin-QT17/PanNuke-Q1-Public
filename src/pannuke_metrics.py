"""Shared PanNuke metrics for five foreground instance channels in H x W x 5 order."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.optimize import linear_sum_assignment

CLASSES = ("neoplastic", "inflammatory", "connective", "dead", "epithelial")
MATCH_IOU = 0.50
METRIC_PROTOCOL = "pannuke_reference_pq_and_pooled_instance_f1_v1"


def _safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _average(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def _check_channels(mask):
    value = np.asarray(mask)
    if value.ndim != 3 or not all(value.shape[:2]) or value.shape[2] != len(CLASSES):
        raise ValueError("Expected a nonempty H x W x 5 instance array.")
    if value.dtype.kind not in "iu" or np.any(value < 0):
        raise ValueError("Instance arrays require nonnegative integer IDs.")
    return value


def _encode_ids(image):
    """Zero is background. Positive IDs need neither be contiguous nor start at 1."""
    ids = np.unique(image)
    positive = ids[ids > 0]
    out = np.zeros(image.shape, dtype=np.int32)
    selected = image > 0
    out[selected] = np.searchsorted(positive, image[selected]) + 1
    return out, len(positive)


def paper_projection(channels):
    """Project with the published bPQ rule: later class wins on shared pixels."""
    value = _check_channels(channels)
    projected = np.zeros(value.shape[:2], dtype=np.int32)
    semantic = np.zeros(value.shape[:2], dtype=np.uint8)
    offset = 0
    for index in range(len(CLASSES)):
        channel, size = _encode_ids(value[..., index])
        occupied = channel > 0
        projected[occupied] = channel[occupied] + offset
        semantic[occupied] = index + 1
        offset += size
    return projected, semantic


def _intersections(a, b, na, nb):
    selected = (a > 0) & (b > 0)
    code = (a[selected].astype(np.int64) - 1) * nb + b[selected] - 1
    return np.bincount(code, minlength=na * nb).reshape(na, nb)


def _pair_data(a, b, na, nb):
    first_areas = np.bincount(a.ravel(), minlength=na + 1)[1:]
    second_areas = np.bincount(b.ravel(), minlength=nb + 1)[1:]
    intersections = _intersections(a, b, na, nb)
    unions = first_areas[:, None] + second_areas[None, :] - intersections
    iou = np.divide(intersections, unions, out=np.zeros(intersections.shape), where=unions > 0)
    return intersections, unions, iou, first_areas, second_areas


def _matches(iou, threshold=MATCH_IOU):
    if not iou.size:
        empty = np.empty(0, dtype=int)
        return empty, empty
    valid = iou > threshold
    if not valid.any():
        empty = np.empty(0, dtype=int)
        return empty, empty
    # First maximize the number of accepted matches, then their total IoU.
    score = np.where(valid, 1 + iou / (min(iou.shape) + 1), 0)
    rows, columns = linear_sum_assignment(score, maximize=True)
    keep = valid[rows, columns]
    return rows[keep], columns[keep]


def _instance_result(iou, include_pq):
    first, second = _matches(iou)
    tp = len(first)
    fp, fn = iou.shape[1] - tp, iou.shape[0] - tp
    sum_iou = float(iou[first, second].sum())
    pq = _safe_ratio(sum_iou, tp + 0.5 * (fp + fn)) if include_pq else None
    dice = _average(list(2 * iou[first, second] / (1 + iou[first, second])))
    return pq, (tp, fp, fn, sum_iou), dice


def _aji(pair_data, plus):
    intersection, union, iou, gt, pred = pair_data
    if iou.size == 0:
        return 0.0 if len(gt) or len(pred) else None
    if plus:
        a, b = linear_sum_assignment(iou, maximize=True)
    else:
        a = np.arange(len(gt), dtype=int)
        b = iou.argmax(axis=1)
    keep = iou[a, b] > 0
    a, b = a[keep], b[keep]
    missed = np.ones(len(gt), dtype=bool)
    spurious = np.ones(len(pred), dtype=bool)
    missed[a] = False
    spurious[b] = False
    return _safe_ratio(intersection[a, b].sum(), union[a, b].sum() + gt[missed].sum() + pred[spurious].sum())


def _classification_confusion(truth, pred):
    source_sizes = [size for _, size in truth]
    pred_sizes = [size for _, size in pred]
    offsets_a = np.concatenate(([0], np.cumsum(source_sizes)))
    offsets_b = np.concatenate(([0], np.cumsum(pred_sizes)))
    overlap = np.zeros((offsets_a[-1], offsets_b[-1]), dtype=np.float64)
    for i, (a, na) in enumerate(truth):
        if na:
            for j, (b, nb) in enumerate(pred):
                if nb:
                    overlap[offsets_a[i]:offsets_a[i + 1], offsets_b[j]:offsets_b[j + 1]] = _pair_data(a,b,na,nb)[2]
    a, b = _matches(overlap)
    true_labels = np.repeat(np.arange(1, 6), source_sizes)
    pred_labels = np.repeat(np.arange(1, 6), pred_sizes)
    missing = np.ones(len(true_labels), dtype=bool)
    excess = np.ones(len(pred_labels), dtype=bool)
    missing[a] = False
    excess[b] = False
    matrix = np.bincount(true_labels[a] * 6 + pred_labels[b], minlength=36).reshape(6, 6)
    matrix[:, 0] += np.bincount(true_labels[missing], minlength=6)
    matrix[0, :] += np.bincount(pred_labels[excess], minlength=6)
    return matrix


def _boundary_metrics(true_foreground, pred_foreground, tolerance):
    a = true_foreground & ~binary_erosion(true_foreground)
    b = pred_foreground & ~binary_erosion(pred_foreground)
    if not a.any() and not b.any():
        return {"boundary_f1": None, "hd95_px": None, "assd_px": None}
    if not a.any() or not b.any():
        return {"boundary_f1": 0.0, "hd95_px": None, "assd_px": None}
    forward = distance_transform_edt(~b)[a]
    reverse = distance_transform_edt(~a)[b]
    recall = float(np.mean(forward <= tolerance))
    precision = float(np.mean(reverse <= tolerance))
    return {
        "boundary_f1": _safe_ratio(2 * precision * recall, precision + recall) or 0.0,
        "hd95_px": float(max(np.percentile(forward, 95), np.percentile(reverse, 95))),
        "assd_px": float((forward.mean() + reverse.mean()) / 2),
    }


def _classification_scores(matrix):
    per_class = {}
    for index, name in enumerate(CLASSES, start=1):
        tp = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted = int(matrix[:, index].sum())
        per_class[name] = {
            "tp": tp, "fn": support - tp, "fp": predicted - tp, "support": support,
            "f1": _safe_ratio(2 * tp, support + predicted),
            "precision": _safe_ratio(tp, predicted) if predicted else (0.0 if support else None),
            "recall": _safe_ratio(tp, support),
        }
    tp, fp, fn = (sum(row[key] for row in per_class.values()) for key in ("tp", "fp", "fn"))
    total_support = tp + fn
    return {
        "instance_macro_f1": _average([row["f1"] for row in per_class.values()]),
        "instance_micro_f1": _safe_ratio(2 * tp, 2 * tp + fp + fn),
        "instance_weighted_f1": _safe_ratio(sum((row["f1"] or 0) * row["support"] for row in per_class.values()),
                                            total_support),
        "instance_macro_precision": _average([row["precision"] for row in per_class.values()]),
        "instance_macro_recall": _average([row["recall"] for row in per_class.values()]),
        "instance_balanced_accuracy": _average([row["recall"] for row in per_class.values()]),
        "instance_classification_by_class": per_class,
        "instance_confusion_matrix": matrix.tolist(),
    }


def _semantic_scores(matrix):
    tp = int(matrix[1:, 1:].sum())
    tn = int(matrix[0, 0])
    fp = int(matrix[0, 1:].sum())
    fn = int(matrix[1:, 0].sum())
    sensitivity = _safe_ratio(tp, tp + fn)
    specificity = _safe_ratio(tn, tn + fp)
    mcc_denominator = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return {
        "dice": _safe_ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _safe_ratio(tp, tp + fp + fn),
        "mean_foreground_class_iou": _average([
            _safe_ratio(matrix[i, i], matrix[i, :].sum() + matrix[:, i].sum() - matrix[i, i])
            for i in range(1, 6)
        ]),
        "semantic_accuracy": _safe_ratio(int(np.trace(matrix)), int(matrix.sum())),
        "foreground_balanced_accuracy": _average([sensitivity, specificity]),
        "foreground_precision": _safe_ratio(tp, tp + fp),
        "foreground_recall": sensitivity, "foreground_specificity": specificity,
        "foreground_mcc": _safe_ratio(tp * tn - fp * fn, mcc_denominator),
    }


class Metrics:
    """Per-image official PQ, plus pooled detection, classification, and pixel metrics."""

    def __init__(self, boundary_tolerance_px=None):
        self.by_tissue = defaultdict(list)
        self.class_results = [[] for _ in CLASSES]
        self.pixel_confusion = np.zeros((6, 6), dtype=np.int64)
        self.instance_confusion = np.zeros((6, 6), dtype=np.int64)
        self.detect = np.zeros(4, dtype=np.float64)
        self.extra = defaultdict(list)
        self.boundary_tolerance_px = boundary_tolerance_px
        self.pictures = 0

    def add(self, reference, prediction, tissue):
        reference, prediction = _check_channels(reference), _check_channels(prediction)
        if reference.shape != prediction.shape:
            raise ValueError("Validation must use matching original-resolution masks.")
        a, sa = paper_projection(reference)
        b, sb = paper_projection(prediction)
        ai, n = _encode_ids(a)
        bi, m = _encode_ids(b)
        pair = _pair_data(ai, bi, n, m)
        bpq, counts, dice = _instance_result(pair[2], a.min() != a.max())
        self.detect += counts
        self.extra["aji"].append(_aji(pair, plus=False))
        self.extra["aji_plus"].append(_aji(pair, plus=True))
        self.extra["matched_instance_dice"].append(dice)
        strata = [], []
        pq_values = []
        for i, (gt, found) in enumerate(zip(np.moveaxis(reference, -1, 0), np.moveaxis(prediction, -1, 0))):
            g, n_gt = _encode_ids(gt)
            p, n_pred = _encode_ids(found)
            pq, _, _ = _instance_result(_pair_data(g, p, n_gt, n_pred)[2], gt.min() != gt.max())
            pq_values.append(pq)
            self.class_results[i].append(pq)
            strata[0].append((g, n_gt))
            strata[1].append((p, n_pred))
        self.by_tissue[str(tissue)].append((_average(pq_values), bpq))
        self.pixel_confusion += np.bincount((sa * 6 + sb).ravel(), minlength=36).reshape(6, 6)
        self.instance_confusion += _classification_confusion(*strata)
        if self.boundary_tolerance_px is not None:
            for name, value in _boundary_metrics(a > 0, b > 0, self.boundary_tolerance_px).items():
                self.extra[name].append(value)
        self.pictures += 1

    def summary(self):
        tissue = {name: {
            "mPQ": _average([item[0] for item in pairs]),
            "bPQ": _average([item[1] for item in pairs]),
            "images": len(pairs),
        } for name, pairs in sorted(self.by_tissue.items())}
        tp, fp, fn, overlap = self.detect
        return {
            "metric_protocol": METRIC_PROTOCOL, "images": self.pictures,
            "mPQ": _average([row["mPQ"] for row in tissue.values()]),
            "bPQ": _average([row["bPQ"] for row in tissue.values()]),
            "PQ_by_tissue": tissue, "PQ_by_class": dict(zip(CLASSES, map(_average, self.class_results))),
            "instance_detection_f1": _safe_ratio(2 * tp, 2 * tp + fp + fn),
            "instance_detection_precision": _safe_ratio(tp, tp + fp),
            "instance_detection_recall": _safe_ratio(tp, tp + fn),
            "DQ": _safe_ratio(tp, tp + 0.5 * (fp + fn)),
            "SQ": _safe_ratio(overlap, tp) if tp else (0.0 if fp + fn else None),
            **_semantic_scores(self.pixel_confusion),
            **_classification_scores(self.instance_confusion),
            **{name: _average(values) for name, values in self.extra.items()},
        }


def calibration_scores(probability_of_match, matched, bins=15):
    """Detection confidence calibration for adapters exposing per-instance probabilities."""
    scores = np.asarray(probability_of_match, dtype=float)
    labels = np.asarray(matched, dtype=int)
    if (scores.shape != labels.shape or scores.ndim != 1 or not len(scores) or bins < 1
            or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1))
            or not np.all(np.isin(labels, (0, 1)))):
        raise ValueError("Expected aligned nonempty probabilities and binary detection events.")
    assignment = np.minimum((scores * bins).astype(int), bins - 1)
    table = []
    for index in range(bins):
        mask = assignment == index
        if mask.any():
            table.append({"bin": index, "count": int(mask.sum()), "mean_confidence": float(scores[mask].mean()),
                          "mean_accuracy": float(labels[mask].mean())})
    ece = sum(item["count"] * abs(item["mean_confidence"] - item["mean_accuracy"]) for item in table) / len(scores)
    return {"ece": float(ece), "brier": float(np.mean((scores - labels) ** 2)), "reliability": table}
