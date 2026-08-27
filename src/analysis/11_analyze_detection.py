from pathlib import Path
import numpy as np

GT_DIR = Path(r"data\yolo\labels\val")
PRED_DIR = Path(r"runs\detect\runs\pred_960_conf25\labels")

IOU_THRESHOLD = 0.50


def load_boxes(path):
    boxes = []

    if not path.exists():
        return boxes

    for line in path.read_text().splitlines():
        parts = line.split()

        if len(parts) < 4:
            continue

        # GT:
        # class x_center y_center width height
        #
        # Prediction:
        # class x_center y_center width height confidence

        cls = int(parts[0])
        xc = float(parts[1])
        yc = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])

        conf = float(parts[5]) if len(parts) >= 6 else 1.0

        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2

        boxes.append({
            "cls": cls,
            "box": np.array([x1, y1, x2, y2]),
            "conf": conf,
        })

    return boxes


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)

    intersection = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


total_tp = 0
total_fp = 0
total_fn = 0

image_results = []

for gt_file in GT_DIR.glob("*.txt"):

    pred_file = PRED_DIR / gt_file.name

    gt_boxes = load_boxes(gt_file)
    pred_boxes = load_boxes(pred_file)

    matched_gt = set()
    matched_pred = set()

    matches = []

    # Find all candidate matches
    candidates = []

    for pi, pred in enumerate(pred_boxes):
        for gi, gt in enumerate(gt_boxes):

            if pred["cls"] != gt["cls"]:
                continue

            score = iou(pred["box"], gt["box"])

            if score >= IOU_THRESHOLD:
                candidates.append((score, pi, gi))

    # Highest IoU matches first
    candidates.sort(reverse=True)

    for score, pi, gi in candidates:

        if pi in matched_pred or gi in matched_gt:
            continue

        matched_pred.add(pi)
        matched_gt.add(gi)

        matches.append(score)

    tp = len(matches)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp

    total_tp += tp
    total_fp += fp
    total_fn += fn

    image_results.append({
        "name": gt_file.stem,
        "gt": len(gt_boxes),
        "pred": len(pred_boxes),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if (2 * tp + fp + fn) > 0
            else 0
        ),
    })


precision = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp > 0
    else 0
)

recall = (
    total_tp / (total_tp + total_fn)
    if total_tp + total_fn > 0
    else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0
    else 0
)


print()
print("=" * 70)
print("YOLO OBJECT-LEVEL ERROR ANALYSIS")
print("=" * 70)

print(f"GT objects : {total_tp + total_fn}")
print(f"Predictions: {total_tp + total_fp}")
print()
print(f"TP: {total_tp}")
print(f"FP: {total_fp}")
print(f"FN: {total_fn}")
print()
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1       : {f1:.4f}")

print()
print("=" * 70)
print("TOP 30 IMAGES BY MISSED OBJECTS (FN)")
print("=" * 70)

image_results.sort(key=lambda x: x["fn"], reverse=True)

print(
    f"{'Image':55} {'GT':>4} {'Pred':>5} "
    f"{'TP':>4} {'FP':>4} {'FN':>4}"
)

for r in image_results[:30]:
    print(
        f"{r['name'][:55]:55} "
        f"{r['gt']:4} "
        f"{r['pred']:5} "
        f"{r['tp']:4} "
        f"{r['fp']:4} "
        f"{r['fn']:4}"
    )