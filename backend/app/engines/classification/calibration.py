"""Phase 7: Optional external probability calibration, NLL/Brier/ECE diagnostics, and safe temperature fitting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


CLASSES = ("11kv_pole", "33kv_pole", "dtc", "lt_pole")


def load_external_calibration(
    calibration_path: str | Path | None,
    *,
    expected_model_name: str | None = None,
    expected_classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any] | None:
    """
    Load optional external temperature calibration JSON without modifying model weights.

    Validates compatibility against model identifier and class ordering before returning.
    """
    if not calibration_path:
        return None
    p = Path(calibration_path)
    if not p.is_file():
        return None

    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    temp = payload.get("temperature")
    if temp is None or not isinstance(temp, (int, float)) or not math.isfinite(float(temp)) or float(temp) <= 0.0:
        return None

    cal_classes = payload.get("class_mapping") or payload.get("classes")
    if cal_classes is not None and list(cal_classes) != list(expected_classes):
        return None

    cal_model = payload.get("model_name")
    if expected_model_name and cal_model and str(cal_model) != str(expected_model_name):
        return None

    return {
        "temperature": float(temp),
        "model_name": cal_model,
        "class_mapping": list(cal_classes or expected_classes),
        "dataset_provenance": payload.get("dataset_provenance"),
        "calibration_path": str(p),
    }


def apply_temperature_to_probabilities(
    probabilities: dict[str, float],
    temperature: float,
) -> dict[str, float]:
    """Scale probabilities safely in log-space (`p_i^(1/T) / Z`) without altering checkpoint files."""
    t = max(1e-3, float(temperature))
    if abs(t - 1.0) < 1e-6:
        return {k: float(v) for k, v in probabilities.items()}
    scaled: dict[str, float] = {}
    for k, v in probabilities.items():
        p = max(1e-9, float(v))
        scaled[k] = p ** (1.0 / t)
    z = sum(scaled.values())
    if z <= 0.0 or not math.isfinite(z):
        return {k: float(v) for k, v in probabilities.items()}
    return {k: float(v / z) for k, v in scaled.items()}


def compute_calibration_metrics(
    probabilities_list: list[dict[str, float]],
    ground_truth_labels: list[str],
    *,
    num_bins: int = 10,
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    """
    Compute Negative Log-Likelihood (NLL), Multi-class Brier score, Expected Calibration Error (ECE),
    and per-bin reliability summaries for labeled samples.
    """
    valid_pairs = [
        (probs, gt)
        for probs, gt in zip(probabilities_list, ground_truth_labels)
        if probs and gt in classes
    ]
    n = len(valid_pairs)
    if n == 0:
        return {"available": False, "sample_count": 0}

    nll_sum = 0.0
    brier_sum = 0.0
    confs: list[float] = []
    accs: list[float] = []

    for probs, gt in valid_pairs:
        gt_prob = max(1e-9, min(1.0, float(probs.get(gt, 0.0))))
        nll_sum += -math.log(gt_prob)
        brier_sum += sum(
            ((float(probs.get(c, 0.0)) - (1.0 if c == gt else 0.0)) ** 2) for c in classes
        )
        pred = max(classes, key=lambda c: float(probs.get(c, 0.0)))
        confs.append(float(probs.get(pred, 0.0)))
        accs.append(1.0 if pred == gt else 0.0)

    bins: list[dict[str, Any]] = []
    ece = 0.0
    nb = max(2, int(num_bins))
    for bi in range(nb):
        lo = bi / nb
        hi = (bi + 1) / nb
        member_idx = [
            i
            for i, c in enumerate(confs)
            if (lo <= c <= hi if bi == nb - 1 else lo <= c < hi)
        ]
        if member_idx:
            avg_conf = sum(confs[i] for i in member_idx) / len(member_idx)
            avg_acc = sum(accs[i] for i in member_idx) / len(member_idx)
            ece += (len(member_idx) / n) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin_index": bi,
                    "range": [round(lo, 3), round(hi, 3)],
                    "count": len(member_idx),
                    "mean_confidence": round(avg_conf, 4),
                    "empirical_accuracy": round(avg_acc, 4),
                }
            )
        else:
            bins.append(
                {
                    "bin_index": bi,
                    "range": [round(lo, 3), round(hi, 3)],
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                }
            )

    return {
        "available": True,
        "sample_count": n,
        "nll": round(nll_sum / n, 5),
        "brier_score": round(brier_sum / n, 5),
        "ece": round(ece, 5),
        "reliability_bins": bins,
    }


def fit_temperature_calibration(
    calibration_probabilities: list[dict[str, float]],
    calibration_labels: list[str],
    *,
    model_name: str = "pole_classifier",
    dataset_provenance: str = "unspecified_calibration_split",
    min_samples: int = 10,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """
    Fit a single scalar temperature `T` by minimizing NLL over a dedicated calibration split.

    Never uses final held-out test labels and never modifies model checkpoints.
    """
    valid = [
        (p, y)
        for p, y in zip(calibration_probabilities, calibration_labels)
        if p and y in CLASSES
    ]
    if len(valid) < min_samples:
        return {
            "fitted": False,
            "reason": f"Insufficient labeled samples ({len(valid)} < {min_samples}) for reliable temperature fitting.",
            "sample_count": len(valid),
        }

    probs_only = [p for p, _ in valid]
    labels_only = [y for _, y in valid]
    before = compute_calibration_metrics(probs_only, labels_only)

    # Coarse + refined grid search on scalar temperature T in [0.4, 4.0]
    best_t = 1.0
    best_nll = float("inf")
    for k in range(40, 401, 5):
        t = k / 100.0
        scaled = [apply_temperature_to_probabilities(p, t) for p in probs_only]
        m = compute_calibration_metrics(scaled, labels_only)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_t = t

    center = best_t
    for offset in range(-5, 6):
        t = max(0.35, center + offset * 0.01)
        scaled = [apply_temperature_to_probabilities(p, t) for p in probs_only]
        m = compute_calibration_metrics(scaled, labels_only)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_t = t

    after_probs = [apply_temperature_to_probabilities(p, best_t) for p in probs_only]
    after = compute_calibration_metrics(after_probs, labels_only)

    payload = {
        "fitted": True,
        "temperature": round(best_t, 4),
        "model_name": model_name,
        "class_mapping": list(CLASSES),
        "dataset_provenance": dataset_provenance,
        "sample_count": len(valid),
        "metrics_before": before,
        "metrics_after": after,
        "calibration_policy_note": "Offline temperature fit only; enable explicitly after held-out evaluation.",
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["saved_path"] = str(output_path)
    return payload
