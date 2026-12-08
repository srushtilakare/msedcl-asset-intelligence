"""Detection coverage and baseline diagnostic report generator."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    return round(sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f]), 4)


def _numeric_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "mean": None, "median": None, "p95": None, "max": None}
    s = sorted(values)
    return {
        "min": round(s[0], 4),
        "mean": round(sum(s) / len(s), 4),
        "median": _percentile(s, 50.0),
        "p95": _percentile(s, 95.0),
        "max": round(s[-1], 4),
    }


def build_detection_coverage_report(
    sampled_frames: list[dict[str, Any]],
    detections: list[dict[str, Any]],
    total_source_frames: int,
    effective_config: dict[str, Any],
    unsupported_options: list[dict[str, Any]] | None = None,
    rejected_candidates: list[dict[str, Any]] | None = None,
    total_wall_seconds: float = 0.0,
    total_inference_seconds: float = 0.0,
    empty_run_threshold_frames: int = 10,
    adaptive_recovery_summary: dict[str, Any] | None = None,
    secondary_inference_summary: dict[str, Any] | None = None,
    filtering_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build structured frame-level detection coverage and throughput diagnostics.

    Distinguishes raw frame-level detections from unique physical poles and separates
    observed measurements from metrics requiring manually annotated ground truth.
    """
    total_sampled = len(sampled_frames)
    processed_frames = [f for f in sampled_frames if f.get("status", "processed") == "processed"]
    failed_frames = [f for f in sampled_frames if f.get("status") in {"failed", "skipped"}]

    frames_with_dets = sum(1 for f in processed_frames if int(f.get("detections_count") or 0) > 0)
    frames_without_dets = len(processed_frames) - frames_with_dets
    multi_det_frames = [
        int(f["global_frame_index"])
        for f in processed_frames
        if int(f.get("detections_count") or 0) >= 2
    ]

    # Identify long consecutive intervals without detections
    long_empty_intervals: list[dict[str, Any]] = []
    run_start_idx: int | None = None
    run_frames: list[dict[str, Any]] = []
    for f in processed_frames:
        cnt = int(f.get("detections_count") or 0)
        if cnt == 0:
            if run_start_idx is None:
                run_start_idx = int(f["global_frame_index"])
            run_frames.append(f)
        else:
            if len(run_frames) >= empty_run_threshold_frames and run_start_idx is not None:
                long_empty_intervals.append(
                    {
                        "start_global_frame": run_start_idx,
                        "end_global_frame": int(run_frames[-1]["global_frame_index"]),
                        "consecutive_sampled_frames": len(run_frames),
                        "start_playback_timestamp": run_frames[0].get("playback_timestamp"),
                        "end_playback_timestamp": run_frames[-1].get("playback_timestamp"),
                        "duration_ms": round(
                            float(run_frames[-1].get("timestamp_ms") or 0.0)
                            - float(run_frames[0].get("timestamp_ms") or 0.0),
                            3,
                        ),
                    }
                )
            run_start_idx = None
            run_frames = []
    if len(run_frames) >= empty_run_threshold_frames and run_start_idx is not None:
        long_empty_intervals.append(
            {
                "start_global_frame": run_start_idx,
                "end_global_frame": int(run_frames[-1]["global_frame_index"]),
                "consecutive_sampled_frames": len(run_frames),
                "start_playback_timestamp": run_frames[0].get("playback_timestamp"),
                "end_playback_timestamp": run_frames[-1].get("playback_timestamp"),
                "duration_ms": round(
                    float(run_frames[-1].get("timestamp_ms") or 0.0)
                    - float(run_frames[0].get("timestamp_ms") or 0.0),
                    3,
                ),
            }
        )

    confidences = [float(d["detection_confidence"]) for d in detections if d.get("detection_confidence") is not None]
    eff_acc = float(effective_config.get("acceptance_confidence_threshold") or effective_config.get("confidence_threshold") or 0.50)
    eff_strong = float(effective_config.get("strong_candidate_threshold") or 0.70)
    eff_collect = float(effective_config.get("candidate_collection_threshold") or 0.25)
    conf_hist = {
        "<0.25": sum(1 for c in confidences if c < 0.25),
        "0.25_to_0.40": sum(1 for c in confidences if 0.25 <= c < 0.40),
        "0.40_to_0.60": sum(1 for c in confidences if 0.40 <= c < 0.60),
        "0.60_to_0.80": sum(1 for c in confidences if 0.60 <= c < 0.80),
        ">=0.80": sum(1 for c in confidences if c >= 0.80),
    }
    tier_hist = {
        "<0.25_ignored": sum(1 for c in confidences if c < eff_collect),
        "0.25_to_0.50_weak": sum(1 for c in confidences if eff_collect <= c < eff_acc),
        "0.50_to_0.70_moderate": sum(1 for c in confidences if eff_acc <= c < eff_strong),
        ">=0.70_strong": sum(1 for c in confidences if c >= eff_strong),
    }

    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    size_buckets = {"small_<32x64": 0, "medium": 0, "large_>=128x256": 0}
    for d in detections:
        box = d.get("bounding_box") or []
        if len(box) == 4:
            bw = max(0.0, float(box[2]) - float(box[0]))
            bh = max(0.0, float(box[3]) - float(box[1]))
            widths.append(bw)
            heights.append(bh)
            areas.append(bw * bh)
            if bw < 32 or bh < 64:
                size_buckets["small_<32x64"] += 1
            elif bw >= 128 and bh >= 256:
                size_buckets["large_>=128x256"] += 1
            else:
                size_buckets["medium"] += 1

    low_conf_count = sum(1 for d in detections if d.get("candidate_quality") in {"low_confidence_candidate", "low_confidence_support_candidate", "moderate_confidence_candidate"})
    strong_cand_count = sum(1 for c in confidences if c >= eff_strong)
    moderate_cand_count = sum(1 for c in confidences if eff_acc <= c < eff_strong)
    weak_cand_retained_count = sum(1 for c in confidences if eff_collect <= c < eff_acc)
    rej_list = rejected_candidates or []
    rej_breakdown = dict(Counter(str(r.get("reason") or "unknown") for r in rej_list))
    accepted_det_count = sum(1 for d in detections if d.get("acceptance_status", "accepted") == "accepted")
    support_cand_count = sum(1 for d in detections if d.get("acceptance_status") == "support_candidate")
    invalid_bbox_reasons = {
        "invalid_bbox_length",
        "non_finite_coords",
        "zero_or_negative_area",
        "out_of_bounds",
        "below_min_size",
        "invalid_tile_bbox",
        "empty_crop",
    }
    invalid_bbox_count = sum(rej_breakdown.get(r, 0) for r in invalid_bbox_reasons)
    unsupported_class_count = rej_breakdown.get("unsupported_detection_class", 0)
    filtered_low_conf_count = (
        rej_breakdown.get("below_confidence_threshold", 0)
        + rej_breakdown.get("unsupported_low_conf_no_existing_track", 0)
    )
    computed_filtering = {
        "raw_detector_predictions": len(detections) + len(rej_list),
        "accepted_detections": accepted_det_count,
        "strong_candidates": strong_cand_count,
        "moderate_candidates": moderate_cand_count,
        "weak_candidates_retained": weak_cand_retained_count,
        "support_candidates_retained": support_cand_count,
        "filtered_low_confidence_detections": filtered_low_conf_count,
        "invalid_bounding_boxes": invalid_bbox_count,
        "unsupported_detector_classes": unsupported_class_count,
        "low_confidence_observations_used_for_track_support": 0,
        "suspicious_high_confidence_candidates": 0,
        "final_physical_asset_candidates": 0,
    }
    if filtering_summary:
        computed_filtering.update(filtering_summary)

    n_proc = len(processed_frames)
    throughput_fps = round(n_proc / total_wall_seconds, 3) if total_wall_seconds > 0 and n_proc > 0 else None
    mean_inf_ms = round((total_inference_seconds * 1000.0) / n_proc, 3) if n_proc > 0 and total_inference_seconds > 0 else None

    risks: list[str] = []
    if failed_frames:
        risks.append(f"{len(failed_frames)} sampled frame(s) failed or were skipped during detection.")
    if long_empty_intervals:
        risks.append(
            f"{len(long_empty_intervals)} interval(s) of >= {empty_run_threshold_frames} consecutive sampled frames had 0 detections "
            "(note: empty frames do not automatically imply missed poles, e.g. gaps between poles or turns)."
        )
    if detections and low_conf_count / len(detections) > 0.4:
        risks.append(f"{low_conf_count}/{len(detections)} raw detections are low-confidence candidates.")
    if total_source_frames > 0 and total_sampled < total_source_frames:
        sampling_ratio = total_sampled / total_source_frames
        if sampling_ratio < 0.05:
            risks.append(
                f"Low frame sampling density ({total_sampled}/{total_source_frames} frames = {sampling_ratio:.2%}) may miss fast-passing poles."
            )

    if adaptive_recovery_summary is None:
        primary_sampled_cnt = total_sampled
        adaptive_block: dict[str, Any] = {
            "enabled": False,
            "profile": None,
            "primary_sampled_frames": primary_sampled_cnt,
            "recovery_candidate_frames": 0,
            "additional_processed_frames": 0,
            "recovery_trigger_distribution": {},
            "recovery_budget_limit": 0,
            "recovery_budget_utilization": 0.0,
            "additional_detections_discovered": 0,
            "recovery_frames_with_detections": 0,
            "recovery_frames_without_detections": 0,
            "previously_processed_frames_skipped": 0,
            "failed_and_retried_frames": 0,
            "primary_inference_duration_s": round(total_inference_seconds, 4),
            "recovery_inference_duration_s": 0.0,
            "total_processing_overhead_s": 0.0,
            "note": "Adaptive recovery was disabled; single-pass sampling executed.",
        }
    else:
        adaptive_block = dict(adaptive_recovery_summary)

    if secondary_inference_summary is None:
        secondary_block: dict[str, Any] = {
            "enabled": False,
            "high_res_recovery_enabled": False,
            "tiled_inference_enabled": False,
            "standard_inference_calls": n_proc,
            "high_res_inference_calls": 0,
            "tiled_inference_calls": 0,
            "total_model_calls": n_proc,
            "selected_secondary_frames": 0,
            "tiles_generated": 0,
            "tiles_processed": 0,
            "additional_raw_detections": 0,
            "reconciled_detection_count": len(detections),
            "suppressed_duplicate_predictions": 0,
            "ambiguous_candidate_count": 0,
            "tile_boundary_truncation_count": 0,
            "secondary_inference_duration_s": 0.0,
            "frame_budget_limit": 0,
            "frame_budget_utilization": 0.0,
            "model_call_budget_limit": 0,
            "model_call_budget_utilization": 0.0,
            "total_processing_overhead_s": 0.0,
            "exploration_frames_selected": 0,
            "trigger_distribution": {},
            "note": (
                "Selective secondary high-resolution and tiled inference were disabled. "
                "Additional frame-level detections remain distinct from unique physical poles."
            ),
        }
    else:
        secondary_block = dict(secondary_inference_summary)
        if secondary_block.get("ambiguous_candidate_count", 0) > 0:
            risks.append(
                f"{secondary_block['ambiguous_candidate_count']} ambiguous same-frame candidate(s) retained during reconciliation for downstream review."
            )
        if secondary_block.get("tile_boundary_truncation_count", 0) > 0 and secondary_block.get("suppressed_duplicate_predictions", 0) == 0:
            risks.append(
                f"{secondary_block['tile_boundary_truncation_count']} detection(s) touched internal tile boundaries."
            )
        if (
            secondary_block.get("model_call_budget_limit", 0) > 0
            and secondary_block.get("model_call_budget_utilization", 0.0) >= 1.0
        ):
            risks.append(
                "Secondary inference reached 100% of secondary_max_model_calls budget; lower-priority regions may remain uninspected at tile/high-res detail."
            )

    return {
        "report_type": "detection_coverage_baseline",
        "terminology_note": (
            "Raw frame-level detections (including additional recovery and tiled detections) are NOT unique physical poles. "
            "Physical pole counts, recall improvement, and duplicate asset rates require tracking, physical association, "
            "and ground-truth evaluation."
        ),
        "effective_model_configuration": {
            **effective_config,
            "unsupported_options": unsupported_options or [],
        },
        "adaptive_recovery": adaptive_block,
        "secondary_inference": secondary_block,
        "observed_measurements": {
            "total_source_frames": int(total_source_frames),
            "total_sampled_frames": total_sampled,
            "successfully_processed_frames": n_proc,
            "failed_or_skipped_frames": len(failed_frames),
            "failed_frames_details": failed_frames[:50],
            "frames_with_detections": frames_with_dets,
            "frames_without_detections": frames_without_dets,
            "total_raw_detections": len(detections),
            "low_confidence_candidates_count": low_conf_count,
            "rejected_candidates_count": len(rej_list),
            "rejected_reasons_breakdown": rej_breakdown,
            "filtering_summary": computed_filtering,
            "confidence_distribution": {
                **_numeric_summary(confidences),
                "histogram": conf_hist,
                "tier_histogram": tier_hist,
            },
            "bbox_size_distribution": {
                "width_px": _numeric_summary(widths),
                "height_px": _numeric_summary(heights),
                "area_px": _numeric_summary(areas),
                "size_buckets": size_buckets,
            },
            "multiple_detection_frames_count": len(multi_det_frames),
            "multiple_detection_frame_indices": multi_det_frames[:100],
            "long_empty_intervals": long_empty_intervals,
            "actual_inference_throughput": {
                "sampled_frames_per_second": throughput_fps,
                "mean_inference_ms_per_frame": mean_inf_ms,
                "total_inference_seconds": round(total_inference_seconds, 4),
                "total_wall_seconds": round(total_wall_seconds, 4),
            },
        },
        "potential_coverage_risks": risks,
        "ground_truth_metrics": {
            "status": "not_evaluated",
            "real_accuracy_measured": False,
            "note": "No manually annotated validation dataset was evaluated during pipeline execution.",
        },
        "unavailable_metrics": [
            "frame_level_precision",
            "frame_level_recall",
            "frame_level_f1",
            "physical_pole_recall",
            "duplicate_asset_rate",
        ],
    }


def save_detection_coverage_report(report: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
