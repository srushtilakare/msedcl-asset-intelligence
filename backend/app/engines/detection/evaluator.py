"""Lightweight offline detection evaluation utility against manual frame annotations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.app.engines.detection.pole_detector import compute_iou


def load_detections_jsonl(detections_path: str | Path) -> dict[int, list[dict[str, Any]]]:
    """Load saved frame-level detections JSONL grouped by 0-based global frame_index."""
    path = Path(detections_path).resolve()
    by_frame: dict[int, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            rec = json.loads(text)
            fidx = int(rec["frame_index"])
            by_frame.setdefault(fidx, []).append(rec)
    return by_frame


def parse_yolo_txt_annotations(
    txt_path: str | Path,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """
    Parse a YOLO TXT annotation file (`class_id cx cy w h` normalized [0, 1])
    into pixel `[x1, y1, x2, y2]` ground-truth boxes.
    """
    path = Path(txt_path)
    boxes: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        px_w = bw * image_width
        px_h = bh * image_height
        x1 = max(0.0, (cx * image_width) - (px_w / 2.0))
        y1 = max(0.0, (cy * image_height) - (px_h / 2.0))
        x2 = min(float(image_width), (cx * image_width) + (px_w / 2.0))
        y2 = min(float(image_height), (cy * image_height) + (px_h / 2.0))
        if x2 > x1 and y2 > y1:
            boxes.append({"class_id": cls_id, "bounding_box": [x1, y1, x2, y2]})
    return boxes


def load_yolo_annotations_dir(
    annotations_dir: str | Path,
    frame_dimensions: dict[int, tuple[int, int]] | tuple[int, int],
) -> dict[int, list[dict[str, Any]]]:
    """
    Load explicitly annotated frames from a directory of YOLO TXT files.

    Filenames may be `<frame_index>.txt` or `frame_<frame_index>.txt`.
    Only frames with an existing `.txt` file are returned; unannotated frames are excluded.
    """
    ann_dir = Path(annotations_dir).resolve()
    gt_by_frame: dict[int, list[dict[str, Any]]] = {}
    for txt_file in sorted(ann_dir.glob("*.txt")):
        match = re.search(r"(\d+)$", txt_file.stem)
        if not match:
            continue
        fidx = int(match.group(1))
        if isinstance(frame_dimensions, tuple):
            w, h = frame_dimensions
        else:
            if fidx not in frame_dimensions:
                continue
            w, h = frame_dimensions[fidx]
        gt_by_frame[fidx] = parse_yolo_txt_annotations(txt_file, w, h)
    return gt_by_frame


def evaluate_frame_detections(
    predictions_by_frame: dict[int, list[dict[str, Any]]],
    ground_truth_by_frame: dict[int, list[dict[str, Any] | list[float]]],
    iou_threshold: float = 0.50,
    min_confidence: float = 0.0,
    dataset_label: str = "unspecified",
    real_accuracy_measured: bool = False,
) -> dict[str, Any]:
    """
    Evaluate saved frame-level detections against explicitly annotated frames using 1-to-1 matching.

    - Only evaluates frames present in `ground_truth_by_frame`.
    - Never treats unannotated prediction frames as negative ground truth.
    - Guarantees one-to-one matching so duplicate predictions count as 1 TP + (k - 1) FPs.
    """
    annotated_frames = sorted(ground_truth_by_frame.keys())
    excluded_unannotated = sorted(set(predictions_by_frame.keys()) - set(ground_truth_by_frame.keys()))

    total_tp = 0
    total_fp = 0
    total_fn = 0
    per_frame_results: list[dict[str, Any]] = []

    for fidx in annotated_frames:
        raw_gts = ground_truth_by_frame[fidx]
        gt_boxes: list[list[float]] = []
        for g in raw_gts:
            box = g["bounding_box"] if isinstance(g, dict) else list(g)
            if len(box) == 4:
                gt_boxes.append([float(v) for v in box])

        raw_preds = predictions_by_frame.get(fidx, [])
        preds = [
            p
            for p in raw_preds
            if float(p.get("detection_confidence", p.get("confidence", 1.0))) >= min_confidence
            and len(p.get("bounding_box") or []) == 4
        ]
        preds.sort(
            key=lambda p: float(p.get("detection_confidence", p.get("confidence", 1.0))),
            reverse=True,
        )

        # Build candidate pairs (iou, pred_conf, pred_i, gt_i) and match greedily 1-to-1
        candidate_pairs: list[tuple[float, float, int, int]] = []
        for pi, pred in enumerate(preds):
            pbox = [float(v) for v in pred["bounding_box"]]
            pconf = float(pred.get("detection_confidence", pred.get("confidence", 1.0)))
            for gi, gbox in enumerate(gt_boxes):
                iou = compute_iou(pbox, gbox)
                if iou >= iou_threshold:
                    candidate_pairs.append((iou, pconf, pi, gi))

        candidate_pairs.sort(key=lambda item: (item[0], item[1]), reverse=True)
        matched_preds: set[int] = set()
        matched_gts: set[int] = set()
        matches: list[dict[str, Any]] = []

        for iou, pconf, pi, gi in candidate_pairs:
            if pi in matched_preds or gi in matched_gts:
                continue
            matched_preds.add(pi)
            matched_gts.add(gi)
            matches.append(
                {
                    "pred_index": pi,
                    "gt_index": gi,
                    "iou": round(iou, 4),
                    "confidence": round(pconf, 5),
                }
            )

        tp = len(matches)
        fp = len(preds) - tp
        fn = len(gt_boxes) - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn

        per_frame_results.append(
            {
                "frame_index": fidx,
                "ground_truth_count": len(gt_boxes),
                "prediction_count": len(preds),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "matches": matches,
            }
        )

    precision = round(total_tp / (total_tp + total_fp), 4) if (total_tp + total_fp) > 0 else 0.0
    recall = round(total_tp / (total_tp + total_fn), 4) if (total_tp + total_fn) > 0 else 0.0
    f1_score = (
        round((2.0 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "evaluation_scope": "frame_level_detections_only",
        "dataset_label": dataset_label,
        "real_accuracy_measured": real_accuracy_measured,
        "annotation_format": "yolo_txt_or_xyxy",
        "iou_threshold": iou_threshold,
        "min_confidence": min_confidence,
        "annotated_frames_evaluated": len(annotated_frames),
        "excluded_unannotated_frames": len(excluded_unannotated),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "per_frame_results": per_frame_results,
        "note": (
            "Evaluated exclusively on explicitly annotated frames with 1-to-1 IoU matching; "
            "physical pole-level recall and duplicate asset rate are evaluated separately in Phase 4."
        ),
    }
