"""Structured Phase 3.5 pole height measurement schema and robust aggregation logic.

Provides the reusable `PoleHeightMeasurementResult` container separating:
- `experimental_automatic_estimate`: derived from automatic endpoints (unverified)
- `manually_reviewed_estimate`: derived from human-marked pixel endpoints (calibration still approx unless verified)
- `field_validated_measurement`: cross-checked against independent physical ground truth
- `rejected_measurement` / `requires_manual_review`: explicit failure/review codes

Never averages conflicting methods silently, never forces heights toward category
nominal values, and never populates `clearance_from_ground_m` with `pole_height`.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from backend.app.engines.geometry.pole_height_prototype import HeightEstimationResult


@dataclass(frozen=True)
class PoleHeightMeasurementResult:
    """Reusable physical-asset height measurement output with provenance & quality gates."""

    physical_asset_id: str
    estimated_height_m: float | None
    estimated_vertical_height_m: float | None
    estimated_shaft_length_m: float | None
    measurement_method: str
    measurement_status: str
    endpoint_source: str
    calibration_status: str
    uncertainty_m: float | None
    observation_count: int
    accepted_observation_count: int
    method_b_height_m: float | None
    method_d_height_m: float | None
    method_agreement_m: float | None
    method_agreement_status: str
    geometric_quality_metrics: dict[str, Any] = field(default_factory=dict)
    review_required: bool = True
    rejection_reasons: list[str] = field(default_factory=list)
    source_frame_references: list[dict[str, Any]] = field(default_factory=list)
    ground_truth_height_m: float | None = None
    nominal_category_height_m: float | None = None
    clearance_from_ground_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mad_filter_values(values: list[float]) -> tuple[list[int], list[int]]:
    """Return `(accepted_indices, rejected_indices)` using MAD without nominal shrinkage."""
    if len(values) < 3:
        return list(range(len(values))), []
    med = statistics.median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = statistics.median(abs_devs)
    thresh = max(2.2, 3.0 * 1.4826 * mad)
    accepted = [i for i, v in enumerate(values) if abs(v - med) <= thresh]
    rejected = [i for i, v in enumerate(values) if abs(v - med) > thresh]
    return accepted, rejected


def aggregate_pole_height_measurement(
    *,
    physical_asset_id: str,
    observation_results: Sequence[HeightEstimationResult],
    observation_weights: Sequence[float] | None = None,
    method_d_result: HeightEstimationResult | None = None,
    endpoint_source: str,
    calibration_status: str,
    source_frame_references: Sequence[dict[str, Any]] = (),
    diversity_metrics: dict[str, Any] | None = None,
    occlusion_flags: Sequence[str] = (),
    ground_truth_height_m: float | None = None,
    has_local_dem: bool = False,
) -> PoleHeightMeasurementResult:
    """
    Combine per-observation Method B results with Method D cross-checks into a single
    provenance-backed `PoleHeightMeasurementResult`.
    """
    n_total = len(observation_results)
    rej_reasons: list[str] = []
    valid_pairs: list[tuple[int, HeightEstimationResult, float]] = []

    weights = list(observation_weights) if observation_weights is not None else [1.0] * n_total
    for idx, res in enumerate(observation_results):
        w = max(0.05, float(weights[idx])) if idx < len(weights) else 1.0
        if res.valid and res.estimated_height_m is not None:
            valid_pairs.append((idx, res, w))
        else:
            for r in res.rejection_reasons:
                if r not in rej_reasons:
                    rej_reasons.append(r)

    method_d_h: float | None = None
    method_d_vert: float | None = None
    if method_d_result is not None and method_d_result.valid and method_d_result.estimated_height_m is not None:
        method_d_vert = float(method_d_result.diagnostics.get("vertical_dz_m") or method_d_result.estimated_height_m)
        method_d_h = round(method_d_vert, 3)

    if not valid_pairs:
        if not rej_reasons:
            rej_reasons.append("no_valid_single_view_observations")
        if method_d_result is not None and not method_d_result.valid:
            for r in method_d_result.rejection_reasons:
                if r not in rej_reasons:
                    rej_reasons.append(f"method_d:{r}")
        return PoleHeightMeasurementResult(
            physical_asset_id=physical_asset_id,
            estimated_height_m=None,
            estimated_vertical_height_m=None,
            estimated_shaft_length_m=None,
            measurement_method="pose_aware_single_view_ground_plane",
            measurement_status="rejected_measurement",
            endpoint_source=endpoint_source,
            calibration_status=calibration_status,
            uncertainty_m=None,
            observation_count=n_total,
            accepted_observation_count=0,
            method_b_height_m=None,
            method_d_height_m=method_d_h,
            method_agreement_m=None,
            method_agreement_status="unavailable",
            geometric_quality_metrics={
                "diversity": diversity_metrics or {},
                "occlusion_flags": list(occlusion_flags),
                "has_local_ground_elevation_dem": has_local_dem,
            },
            review_required=True,
            rejection_reasons=rej_reasons,
            source_frame_references=list(source_frame_references),
            ground_truth_height_m=ground_truth_height_m,
        )

    raw_heights = [float(res.estimated_height_m) for _, res, _ in valid_pairs]
    acc_pos, out_pos = _mad_filter_values(raw_heights)
    if out_pos:
        rej_reasons.append(f"mad_outlier_rejected_count:{len(out_pos)}")

    kept = [valid_pairs[i] for i in acc_pos] if acc_pos else valid_pairs
    kept_heights = [float(res.estimated_height_m) for _, res, _ in kept]
    kept_shafts = [
        float(res.diagnostics.get("estimated_shaft_length_m") or res.estimated_height_m)
        for _, res, _ in kept
    ]
    kept_skews = [float(res.ray_skew_residual_m or 0.0) for _, res, _ in kept]
    kept_tilts = [float(res.pole_tilt_deg or 0.0) for _, res, _ in kept]
    kept_uncs = [float(res.uncertainty_m) for _, res, _ in kept if res.uncertainty_m is not None]

    # Weighted median via sorting weighted samples (robust against residual skew)
    total_w = sum(w for _, _, w in kept)
    sorted_k = sorted(kept, key=lambda x: float(x[1].estimated_height_m))
    cum = 0.0
    w_med_h = float(sorted_k[len(sorted_k) // 2][1].estimated_height_m)
    for _, res, w in sorted_k:
        cum += w
        if cum >= 0.5 * total_w:
            w_med_h = float(res.estimated_height_m)
            break

    method_b_h = round(w_med_h, 3)
    shaft_len_med = round(statistics.median(kept_shafts), 3)
    std_b = round(statistics.pstdev(kept_heights), 3) if len(kept_heights) > 1 else 0.0
    spread_b = (max(kept_heights) - min(kept_heights)) if len(kept_heights) > 1 else 0.0
    med_skew = round(statistics.median(kept_skews), 4)
    max_skew = round(max(kept_skews), 4)
    med_tilt = round(statistics.median(kept_tilts), 2)

    base_unc = statistics.median(kept_uncs) if kept_uncs else 0.5
    agg_unc = round(math.hypot(base_unc, std_b), 3)

    # Method B vs Method D agreement check (never silently averaged)
    if method_d_h is not None:
        diff_bd = round(method_b_h - method_d_h, 3)
        tol = max(1.0, 0.12 * method_b_h)
        if abs(diff_bd) <= tol:
            agree_status = "methods_agree"
        elif abs(diff_bd) <= tol * 1.75:
            agree_status = "moderate_discrepancy"
            rej_reasons.append("method_b_d_moderate_discrepancy")
        else:
            agree_status = "conflicting_methods"
            rej_reasons.append("conflicting_method_b_and_d_heights")
    else:
        diff_bd = None
        agree_status = "method_d_unavailable_or_rejected"
        if method_d_result is not None and not method_d_result.valid:
            for r in method_d_result.rejection_reasons:
                if f"method_d:{r}" not in rej_reasons:
                    rej_reasons.append(f"method_d:{r}")

    # Determine explicit review flags & status
    large_skew = max_skew > 0.65 or med_tilt > 5.0
    if large_skew:
        rej_reasons.append("large_ray_skew_or_tilted_pole_review")
    inconsistent_spread = spread_b > max(2.2, 0.25 * method_b_h)
    if inconsistent_spread:
        rej_reasons.append("inconsistent_multi_observation_heights")
    occ_list = list(dict.fromkeys(occlusion_flags))
    for of in occ_list:
        rej_reasons.append(f"occlusion:{of}")

    is_verified_cal = (calibration_status == "verified_calibration")
    is_manual_ep = ("manual" in endpoint_source.lower())
    review_req = (
        not is_verified_cal
        or not is_manual_ep
        or large_skew
        or inconsistent_spread
        or agree_status == "conflicting_methods"
        or len(occ_list) > 0
    )

    if ground_truth_height_m is not None:
        m_status = "field_validated_measurement"
    elif inconsistent_spread or agree_status == "conflicting_methods":
        m_status = "requires_manual_review"
    elif is_manual_ep:
        m_status = "manually_reviewed_estimate"
    else:
        m_status = "experimental_automatic_estimate"

    quality_metrics = {
        "method_b_std_m": std_b,
        "method_b_range_m": round(spread_b, 3),
        "median_skew_residual_m": med_skew,
        "max_skew_residual_m": max_skew,
        "implied_tilt_deg": med_tilt,
        "method_d_baseline_m": method_d_result.diagnostics.get("max_baseline_m") if method_d_result else None,
        "method_d_conv_angle_deg": method_d_result.diagnostics.get("base_convergence_angle_deg") if method_d_result else None,
        "has_local_ground_elevation_dem": has_local_dem,
        "diversity": diversity_metrics or {},
        "occlusion_flags": occ_list,
    }

    return PoleHeightMeasurementResult(
        physical_asset_id=physical_asset_id,
        estimated_height_m=method_b_h,
        estimated_vertical_height_m=method_b_h,
        estimated_shaft_length_m=shaft_len_med,
        measurement_method="pose_aware_single_view_ground_plane",
        measurement_status=m_status,
        endpoint_source=endpoint_source,
        calibration_status=calibration_status,
        uncertainty_m=agg_unc,
        observation_count=n_total,
        accepted_observation_count=len(kept),
        method_b_height_m=method_b_h,
        method_d_height_m=method_d_h,
        method_agreement_m=diff_bd,
        method_agreement_status=agree_status,
        geometric_quality_metrics=quality_metrics,
        review_required=review_req,
        rejection_reasons=rej_reasons,
        source_frame_references=list(source_frame_references),
        ground_truth_height_m=ground_truth_height_m,
    )
