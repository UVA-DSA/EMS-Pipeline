"""
Duplicate removal for DETR detections.

DETR is trained to predict each object once, but our fine-tuned model often
returns two or three boxes for the same object (typically hands). This runs
once per DETR result, before the boxes go to the GUI preview and to the
smart glasses, so both show the same cleaned-up set:

1. Drop detections below the confidence threshold or without a label.
2. Per class, keep the highest-scoring box and drop others that overlap it
   (IoU above a threshold, or mostly contained in it: DETR duplicates are
   often a tighter box inside a looser one).
3. Cap the number of boxes per class (e.g. at most 2 hands, 1 manikin).

Pure Python, no dependencies, so it is cheap at 10 Hz and easy to test.
"""

# Overlap above which two boxes of the same class are the same object.
DUPLICATE_IOU = 0.5
# Share of the smaller box inside the larger one above which it's a duplicate.
DUPLICATE_CONTAINMENT = 0.8

# Most boxes we expect per class in an EMS scene; others are duplicates/noise.
MAX_PER_LABEL = {
    "hands": 2,
    "dummy": 1,
    "bp monitor": 1,
    "bvm": 1,
    "iv needle": 1,
    "defib pads": 2,
}
DEFAULT_MAX_PER_LABEL = 2


def _label_key(det):
    return " ".join(str(det.get("label") or "").strip().lower().replace("_", " ").split())


def _score(det):
    try:
        return float(det.get("score", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _box(det):
    box = det.get("box_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _overlap(a, b):
    """(IoU, intersection / smaller area) of two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union, inter / min(area_a, area_b)


def is_duplicate(a, b, iou_threshold=DUPLICATE_IOU, containment_threshold=DUPLICATE_CONTAINMENT):
    iou, containment = _overlap(a, b)
    return iou >= iou_threshold or containment >= containment_threshold


def dedupe_detections(
    detections,
    min_score=0.0,
    max_per_label=None,
    default_max=DEFAULT_MAX_PER_LABEL,
    iou_threshold=DUPLICATE_IOU,
    containment_threshold=DUPLICATE_CONTAINMENT,
):
    """
    Return the detections worth showing, highest score first. Input items are
    DETR dicts ({"label", "score", "box_xyxy", ...}); kept items are returned
    unchanged (same dict objects).
    """
    caps = MAX_PER_LABEL if max_per_label is None else max_per_label
    candidates = []
    for det in detections or []:
        if not isinstance(det, dict):
            continue
        label = _label_key(det)
        box = _box(det)
        score = _score(det)
        if not label or box is None or score < min_score:
            continue
        candidates.append((score, label, box, det))
    candidates.sort(key=lambda c: c[0], reverse=True)

    kept = []
    kept_by_label = {}
    for score, label, box, det in candidates:
        same_class = kept_by_label.setdefault(label, [])
        if len(same_class) >= caps.get(label, default_max):
            continue
        if any(is_duplicate(box, other, iou_threshold, containment_threshold) for other in same_class):
            continue
        same_class.append(box)
        kept.append(det)
    return kept
