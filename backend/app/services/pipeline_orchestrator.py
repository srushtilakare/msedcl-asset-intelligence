"""Central pipeline orchestrator connecting data preparation, CV inference, geolocation, and export."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.profiling import PipelineProfiler
from backend.app.database.models import (
    PhysicalAsset,
    ProcessingJob,
    ProcessingStageResult,
    RecordingSessionRecord,
    SurveyRun,
)
from backend.app.engines.classification.attribute_inference import infer_optional_attributes
from backend.app.engines.classification.classification_config import resolve_classification_config
from backend.app.engines.classification.classification_evaluator import (
    build_classification_quality_report,
    save_classification_artifacts,
)
from backend.app.engines.classification.pole_classifier import (
    AssetClassificationResult,
    classify_physical_pole,
)
from backend.app.engines.classification.track_cache import TrackPredictionCache
from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config
from backend.app.engines.enhancement.enhancement_evaluator import (
    build_image_enhancement_report,
    save_image_enhancement_artifacts,
)
from backend.app.engines.enhancement.enhancement_validator import process_asset_image_enhancement
from backend.app.engines.detection.adaptive_recovery import (
    detect_recovery_windows,
    resolve_adaptive_recovery_config,
    select_recovery_frames,
)
from backend.app.engines.detection.coverage import (
    build_detection_coverage_report,
    save_detection_coverage_report,
)
from backend.app.engines.detection.pole_detector import (
    PoleDetectionRecord,
    PoleDetectorEngine,
    resolve_supported_pole_classes,
    validate_detection_configuration,
)
from backend.app.engines.detection.selective_inference import (
    generate_tile_grid,
    plan_secondary_inference_targets,
    reconcile_same_frame_detections,
    resolve_secondary_inference_config,
)
from backend.app.engines.export.excel_exporter import (
    export_excel_workbook,
    export_technical_excel_workbook,
)
from backend.app.engines.export.gis_exporter import (
    export_csv,
    export_geojson,
    export_json,
    export_kml,
    export_processing_report,
)
from backend.app.engines.geolocation.geolocation_reports import (
    apply_coordinate_conflicts_to_results,
    build_geolocation_selection_report,
    detect_coordinate_conflicts,
    save_geolocation_artifacts,
)
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.input.folder_scanner import save_input_manifest, scan_input_folder
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import SrtEntry, SrtParseReport, parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.tracking.asset_associator import (
    associate_physical_assets,
    build_physical_asset_grouping_report,
    group_physical_pole_assets,
    resolve_asset_grouping_config,
    save_physical_asset_grouping_artifacts,
)
from backend.app.engines.tracking.candidate_verifier import (
    resolve_candidate_verification_config,
    verify_physical_pole_candidate,
)
from backend.app.engines.tracking.tracker import (
    ByteTrackStyleTracker,
    build_tracking_quality_report,
    save_tracking_quality_report,
)
from backend.app.engines.tracking.tracklet_associator import (
    associate_tracklets,
    build_tracklet_association_report,
    resolve_tracklet_association_config,
    save_tracklet_association_artifacts,
)
from backend.app.engines.tracking.full_view_selector import (
    BoundedFrameCache,
    build_full_view_selection_report,
    resolve_full_view_selection_config,
    save_full_view_selection_artifacts,
)
from backend.app.engines.tracking.top_view_selector import (
    build_top_view_selection_report,
    resolve_top_view_selection_config,
    save_top_view_selection_artifacts,
)
from backend.app.engines.tracking.view_selector import (
    materialize_asset_views,
    select_best_classification_view,
    select_best_classification_view_with_report,
    select_best_material_view,
    select_best_top_view,
    select_best_top_view_with_report,
)
from backend.app.engines.video.annotated_video import (
    ProgressiveAnnotatedVideoWriter,
    reconstruct_annotated_video_from_artifacts,
    resolve_output_dimensions,
    resolve_playback_timing,
)
from backend.app.engines.video.frame_processor import (
    AdaptiveSamplingController,
    estimate_sampled_frames,
    iter_selected_session_frames,
    iter_session_frames,
    load_frame_mapping_records,
    resolve_session_source_fps,
)
from backend.app.engines.video.merger import merge_session_videos
from backend.app.engines.video.metadata import VideoMetadata, VideoMetadataError, extract_video_metadata
from backend.app.engines.video.session_validator import validate_and_group_sessions
from backend.app.repositories import pipeline_repository as repo
from backend.app.workers.live_preview import live_inference_store

logger = logging.getLogger(__name__)


PIPELINE_STAGES = [
    "input_scan",
    "metadata_and_srt",
    "session_validation",
    "video_merge",
    "master_srt_and_sync",
    "model_availability_check",
    "detection_and_tracking",
    "asset_association_and_views",
    "geolocation_and_classification",
    "export_inventory",
]

PREPARATION_STAGES = set(PIPELINE_STAGES[:5])


class PipelineCancelledError(RuntimeError):
    """Raised when a running pipeline job is cancelled."""


class StageBlockedError(RuntimeError):
    """Raised when a required dependency/model blocks pipeline execution."""


def _resolve_effective_config(
    sample_interval: int,
    logical_merge_only: bool,
    job_config: dict[str, Any] | None,
) -> dict[str, Any]:
    cfg = job_config or {}
    raw_target_fps = cfg.get("target_sampling_fps")
    raw_sampling_mode = cfg.get("sampling_mode")

    if raw_sampling_mode is not None:
        sampling_mode = str(raw_sampling_mode)
    elif raw_target_fps is not None:
        sampling_mode = "all_frames" if float(raw_target_fps) <= 0 else "fixed_fps"
    else:
        sampling_mode = "legacy_interval"

    target_sampling_fps: float | None
    if sampling_mode == "all_frames":
        target_sampling_fps = 0.0
    elif raw_target_fps is not None:
        target_sampling_fps = float(raw_target_fps)
    elif sampling_mode in {"fixed_fps", "adaptive_fps"}:
        target_sampling_fps = float(settings.default_target_sampling_fps)
    else:
        target_sampling_fps = None

    return {
        "sample_interval": sample_interval,
        "target_sampling_fps": target_sampling_fps,
        "sampling_mode": sampling_mode,
        "adaptive_boost_fps": (
            float(cfg["adaptive_boost_fps"])
            if cfg.get("adaptive_boost_fps") is not None
            else 5.0
        ),
        "adaptive_recovery_enabled": cfg.get("adaptive_recovery_enabled"),
        "adaptive_sampling_profile": cfg.get("adaptive_sampling_profile"),
        "adaptive_primary_fps": cfg.get("adaptive_primary_fps"),
        "adaptive_recovery_fps": (
            float(cfg["adaptive_recovery_fps"])
            if cfg.get("adaptive_recovery_fps") is not None
            else (
                float(cfg["adaptive_boost_fps"])
                if cfg.get("adaptive_boost_fps") is not None
                else None
            )
        ),
        "adaptive_max_additional_budget_ratio": cfg.get("adaptive_max_additional_budget_ratio"),
        "adaptive_max_recovery_window_seconds": cfg.get("adaptive_max_recovery_window_seconds"),
        "adaptive_low_conf_threshold": cfg.get("adaptive_low_conf_threshold"),
        "adaptive_empty_interval_seconds": cfg.get("adaptive_empty_interval_seconds"),
        "adaptive_boundary_recovery_enabled": cfg.get("adaptive_boundary_recovery_enabled"),
        "adaptive_max_inference_retries": cfg.get("adaptive_max_inference_retries"),
        "detection_runtime": str(
            cfg.get("detection_runtime") or settings.default_detection_runtime or "auto"
        ),
        "annotated_video_resolution": str(
            cfg.get("annotated_video_resolution") or settings.annotated_video_resolution or "720p"
        ),
        "annotated_video_mode": str(
            cfg.get("annotated_video_mode") or settings.annotated_video_mode or "sampled_inference"
        ),
        "annotated_video_timing_mode": str(
            cfg.get("annotated_video_timing_mode") or settings.annotated_video_timing_mode or "source_duration"
        ),
        "annotated_video_segment_frames": (
            int(cfg["annotated_video_segment_frames"])
            if cfg.get("annotated_video_segment_frames") is not None
            else 10
        ),
        "logical_merge_only": logical_merge_only,
        "detection_confidence_threshold": float(
            cfg.get("detection_confidence_threshold")
            if cfg.get("detection_confidence_threshold") is not None
            else settings.detection_confidence_threshold
        ),
        "detection_strong_confidence_threshold": float(
            cfg.get("detection_strong_confidence_threshold")
            if cfg.get("detection_strong_confidence_threshold") is not None
            else getattr(settings, "detection_strong_confidence_threshold", 0.70)
        ),
        "detection_candidate_collection_threshold": float(
            cfg.get("detection_candidate_collection_threshold")
            if cfg.get("detection_candidate_collection_threshold") is not None
            else settings.detection_candidate_collection_threshold
        ),
        "detection_filtering_mode": str(
            cfg.get("detection_filtering_mode") or settings.detection_filtering_mode or "two_stage_collect"
        ),
        "classification_confidence_threshold": float(
            cfg.get("classification_confidence_threshold")
            if cfg.get("classification_confidence_threshold") is not None
            else settings.classification_min_confidence
        ),
        "detection_image_size": (
            int(cfg["detection_image_size"])
            if cfg.get("detection_image_size") is not None
            else settings.inference_resize_width
        ),
        "detection_max_detections": (
            int(cfg["detection_max_detections"])
            if cfg.get("detection_max_detections") is not None
            else settings.detection_max_detections
        ),
        "detection_batch_size": (
            int(cfg["detection_batch_size"])
            if cfg.get("detection_batch_size") is not None
            else None
        ),
        "high_res_recovery_enabled": cfg.get("high_res_recovery_enabled"),
        "secondary_high_res_imgsz": cfg.get("secondary_high_res_imgsz"),
        "tiled_inference_enabled": cfg.get("tiled_inference_enabled"),
        "tile_width": cfg.get("tile_width"),
        "tile_height": cfg.get("tile_height"),
        "tile_overlap_x": cfg.get("tile_overlap_x"),
        "tile_overlap_y": cfg.get("tile_overlap_y"),
        "secondary_max_frames": cfg.get("secondary_max_frames"),
        "secondary_max_model_calls": cfg.get("secondary_max_model_calls"),
        "secondary_max_tiles_per_frame": cfg.get("secondary_max_tiles_per_frame"),
        "tile_confidence_threshold": cfg.get("tile_confidence_threshold"),
        "secondary_exploration_budget_ratio": cfg.get("secondary_exploration_budget_ratio"),
        "secondary_low_conf_threshold": cfg.get("secondary_low_conf_threshold"),
        "secondary_small_bbox_area_ratio": cfg.get("secondary_small_bbox_area_ratio"),
        "secondary_empty_interval_seconds": cfg.get("secondary_empty_interval_seconds"),
        "session_max_temporal_gap_seconds": float(
            cfg.get("session_max_temporal_gap_seconds")
            if cfg.get("session_max_temporal_gap_seconds") is not None
            else settings.session_max_temporal_gap_seconds
        ),
        "session_max_spatial_gap_meters": float(
            cfg.get("session_max_spatial_gap_meters")
            if cfg.get("session_max_spatial_gap_meters") is not None
            else settings.session_max_spatial_gap_meters
        ),
        "video_merge_fallback_strategy": str(
            cfg.get("video_merge_fallback_strategy") or settings.video_merge_fallback_strategy
        ),
        "sync_tolerance_ms": float(
            cfg.get("sync_tolerance_ms")
            if cfg.get("sync_tolerance_ms") is not None
            else settings.sync_tolerance_ms
        ),
        "gps_neighbourhood_frames": int(
            cfg.get("gps_neighbourhood_frames")
            if cfg.get("gps_neighbourhood_frames") is not None
            else settings.gps_neighbourhood_frames
        ),
        "gps_cluster_radius_meters": float(
            cfg.get("gps_cluster_radius_meters")
            if cfg.get("gps_cluster_radius_meters") is not None
            else settings.gps_cluster_radius_meters
        ),
        "gps_jump_threshold_meters": float(
            cfg.get("gps_jump_threshold_meters")
            if cfg.get("gps_jump_threshold_meters") is not None
            else settings.gps_jump_threshold_meters
        ),
        "gps_conflict_distance_meters": float(
            cfg.get("gps_conflict_distance_meters")
            if cfg.get("gps_conflict_distance_meters") is not None
            else settings.gps_conflict_distance_meters
        ),
        "top_view_min_suitability_score": float(
            cfg.get("top_view_min_suitability_score")
            if cfg.get("top_view_min_suitability_score") is not None
            else settings.top_view_min_suitability_score
        ),
        "top_view_nadir_pitch_tolerance_deg": float(
            cfg.get("top_view_nadir_pitch_tolerance_deg")
            if cfg.get("top_view_nadir_pitch_tolerance_deg") is not None
            else settings.top_view_nadir_pitch_tolerance_deg
        ),
        "top_view_max_alternatives": int(
            cfg.get("top_view_max_alternatives")
            if cfg.get("top_view_max_alternatives") is not None
            else settings.top_view_max_alternatives
        ),
        "full_view_min_quality_score": float(
            cfg.get("full_view_min_quality_score")
            if cfg.get("full_view_min_quality_score") is not None
            else settings.full_view_min_quality_score
        ),
        "full_view_max_alternatives": int(
            cfg.get("full_view_max_alternatives")
            if cfg.get("full_view_max_alternatives") is not None
            else settings.full_view_max_alternatives
        ),
        "full_view_crop_padding": float(
            cfg.get("full_view_crop_padding")
            if cfg.get("full_view_crop_padding") is not None
            else settings.full_view_crop_padding
        ),
        "image_enhancement_enabled": cfg.get("image_enhancement_enabled"),
        "image_enhancement_profile": cfg.get("image_enhancement_profile"),
        "classification_input_policy": cfg.get("classification_input_policy"),
        "image_enhancement_max_operations": cfg.get("image_enhancement_max_operations"),
        "image_enhancement_retain_artifacts": cfg.get("image_enhancement_retain_artifacts"),
        "classification_profile": cfg.get("classification_profile"),
        "multi_observation_classification_enabled": cfg.get("multi_observation_classification_enabled"),
        "classification_max_observations": cfg.get("classification_max_observations"),
        "classification_fusion_method": cfg.get("classification_fusion_method"),
        "tracker_max_age_frames": int(
            cfg.get("tracker_max_age_frames")
            if cfg.get("tracker_max_age_frames") is not None
            else settings.tracker_max_age_frames
        ),
        "tracker_max_age_seconds": float(
            cfg.get("tracker_max_age_seconds")
            if cfg.get("tracker_max_age_seconds") is not None
            else settings.tracker_max_age_seconds
        ),
        "tracker_iou_threshold": float(
            cfg.get("tracker_iou_threshold")
            if cfg.get("tracker_iou_threshold") is not None
            else settings.tracker_iou_threshold
        ),
        "tracker_high_conf_threshold": float(
            cfg["tracker_high_conf_threshold"]
            if cfg.get("tracker_high_conf_threshold") is not None
            else (
                cfg["detection_confidence_threshold"]
                if cfg.get("detection_confidence_threshold") is not None
                else settings.detection_confidence_threshold
            )
        ),
        "tracker_low_conf_threshold": float(
            cfg["tracker_low_conf_threshold"]
            if cfg.get("tracker_low_conf_threshold") is not None
            else settings.tracker_low_conf_threshold
        ),
        "tracker_candidate_min_confidence": (
            float(cfg["tracker_candidate_min_confidence"])
            if cfg.get("tracker_candidate_min_confidence") is not None
            else settings.tracker_candidate_min_confidence
        ),
        "tracker_allow_low_confidence_new_tracks": (
            bool(cfg["tracker_allow_low_confidence_new_tracks"])
            if cfg.get("tracker_allow_low_confidence_new_tracks") is not None
            else bool(settings.tracker_allow_low_confidence_new_tracks)
        ),
        "accuracy_profile": str(cfg.get("accuracy_profile") or settings.accuracy_profile),
        "tracker_suppress_same_frame_duplicates": (
            bool(cfg.get("tracker_suppress_same_frame_duplicates"))
            if cfg.get("tracker_suppress_same_frame_duplicates") is not None
            else (False if str(cfg.get("accuracy_profile") or settings.accuracy_profile) == "baseline" else True)
        ),
        "tracker_enable_camera_motion_compensation": (
            bool(cfg.get("tracker_enable_camera_motion_compensation"))
            if cfg.get("tracker_enable_camera_motion_compensation") is not None
            else (False if str(cfg.get("accuracy_profile") or settings.accuracy_profile) == "baseline" else True)
        ),
        "candidate_verification_enabled": (
            cfg.get("candidate_verification_enabled")
            if cfg.get("candidate_verification_enabled") is not None
            else settings.candidate_verification_enabled
        ),
        "verification_min_det_confidence": float(
            cfg.get("verification_min_det_confidence")
            if cfg.get("verification_min_det_confidence") is not None
            else cfg.get("detection_confidence_threshold")
            if cfg.get("detection_confidence_threshold") is not None
            else settings.verification_min_det_confidence
        ),
        "verification_strong_det_confidence": float(
            cfg.get("verification_strong_det_confidence")
            if cfg.get("verification_strong_det_confidence") is not None
            else cfg.get("detection_strong_confidence_threshold")
            if cfg.get("detection_strong_confidence_threshold") is not None
            else getattr(settings, "detection_strong_confidence_threshold", 0.70)
        ),
        "verification_low_conf_threshold": float(
            cfg.get("verification_low_conf_threshold")
            if cfg.get("verification_low_conf_threshold") is not None
            else settings.verification_low_conf_threshold
        ),
        "tracklet_association_enabled": (
            cfg.get("tracklet_association_enabled")
            if cfg.get("tracklet_association_enabled") is not None
            else (True if str(cfg.get("accuracy_profile") or "") in {"balanced", "experimental_accuracy_improvement"} else None)
        ),
        "tracklet_cross_clip_enabled": cfg.get("tracklet_cross_clip_enabled"),
        "tracklet_within_clip_max_gap_seconds": cfg.get("tracklet_within_clip_max_gap_seconds"),
        "tracklet_cross_clip_max_gap_seconds": cfg.get("tracklet_cross_clip_max_gap_seconds"),
        "tracklet_min_evidence_factors": cfg.get("tracklet_min_evidence_factors"),
        "tracklet_auto_accept_threshold": cfg.get("tracklet_auto_accept_threshold"),
        "tracklet_ambiguity_margin": cfg.get("tracklet_ambiguity_margin"),
        "tracklet_use_appearance_descriptor": cfg.get("tracklet_use_appearance_descriptor"),
        "conflict_safe_asset_grouping_enabled": cfg.get("conflict_safe_asset_grouping_enabled"),
        "asset_grouping_auto_merge_enabled": (
            bool(cfg.get("asset_grouping_auto_merge_enabled"))
            if cfg.get("asset_grouping_auto_merge_enabled") is not None
            else (
                True
                if str(cfg.get("accuracy_profile") or settings.accuracy_profile) in {"balanced", "experimental_accuracy_improvement"}
                else settings.asset_grouping_auto_merge_enabled
            )
        ),
        "asset_grouping_min_meaningful_evidence": cfg.get("asset_grouping_min_meaningful_evidence"),
        "asset_grouping_auto_merge_threshold": cfg.get("asset_grouping_auto_merge_threshold"),
        "asset_grouping_ambiguity_margin": cfg.get("asset_grouping_ambiguity_margin"),
        "asset_grouping_retain_unconfirmed": cfg.get("asset_grouping_retain_unconfirmed"),
        "enable_optional_attributes": bool(
            cfg.get("enable_optional_attributes")
            if cfg.get("enable_optional_attributes") is not None
            else settings.enable_optional_attributes
        ),
        "live_track_classification_enabled": bool(
            cfg.get("live_track_classification_enabled")
            if cfg.get("live_track_classification_enabled") is not None
            else settings.live_track_classification_enabled
        ),
        "live_max_classifications_per_frame": int(
            cfg.get("live_max_classifications_per_frame")
            if cfg.get("live_max_classifications_per_frame") is not None
            else settings.live_max_classifications_per_frame
        ),
        "live_max_classifications_per_track": int(
            cfg.get("live_max_classifications_per_track")
            if cfg.get("live_max_classifications_per_track") is not None
            else settings.live_max_classifications_per_track
        ),
        "live_reclassify_quality_delta": float(settings.live_reclassify_quality_delta),
        "live_reclassify_min_frame_gap": int(settings.live_reclassify_min_frame_gap),
        "live_min_crop_quality": float(settings.live_min_crop_quality),
        "crop_padding": float(cfg["crop_padding"]) if cfg.get("crop_padding") is not None else 0.05,
        "max_duration_seconds": (
            float(cfg["max_duration_seconds"]) if cfg.get("max_duration_seconds") is not None else None
        ),
        "max_frames": int(cfg["max_frames"]) if cfg.get("max_frames") is not None else None,
        "live_preview_interval_ms": (
            int(cfg["live_preview_interval_ms"])
            if cfg.get("live_preview_interval_ms") is not None
            else 500
        ),
    }


def _build_model_statuses(
    avail: dict[str, Any] | None,
    *,
    run_mode: str = "full",
    enable_optional_attributes: bool = True,
) -> dict[str, Any]:
    """Summarize actual readiness and verification state of all three vision models."""
    models = (avail or {}).get("models") or {}
    det = models.get("pole_detector") or {}
    cls = models.get("pole_classifier") or {}
    mat = models.get("pole_material") or {}
    cls_enabled = run_mode != "detect_only"
    mat_enabled = cls_enabled and bool(enable_optional_attributes)
    return {
        "pole_detector": {
            "status": det.get("status", "missing"),
            "readiness_state": det.get("readiness_state", "Missing"),
            "architecture": det.get("architecture"),
            "model_version": det.get("model_version"),
            "device": det.get("device"),
        },
        "pole_classifier": {
            "status": cls.get("status", "missing") if cls_enabled else "disabled",
            "readiness_state": cls.get("readiness_state", "Missing") if cls_enabled else "Disabled (detect_only)",
            "architecture": cls.get("architecture"),
            "model_version": cls.get("model_version"),
            "classes": cls.get("classes") or [],
            "mapping_verified": bool(cls.get("mapping_verified", True)),
        },
        "pole_material": {
            "status": mat.get("status", "missing") if mat_enabled else "disabled",
            "readiness_state": mat.get("readiness_state", "Missing") if mat_enabled else "Disabled",
            "architecture": mat.get("architecture"),
            "model_version": mat.get("model_version"),
            "classes": mat.get("classes") or [],
            "mapping_verified": bool(mat.get("mapping_verified", False)),
        },
    }


def _compute_config_fingerprint(
    source_folder: str,
    eff_config: dict[str, Any],
) -> str:
    """Fingerprint preparation-stage config so switching prepare_only -> detect_only/full on resume reuses valid prep artifacts."""
    payload = {
        "source_folder": str(Path(source_folder).resolve()),
        "logical_merge_only": eff_config.get("logical_merge_only"),
        "session_max_temporal_gap_seconds": eff_config.get("session_max_temporal_gap_seconds"),
        "session_max_spatial_gap_meters": eff_config.get("session_max_spatial_gap_meters"),
        "video_merge_fallback_strategy": eff_config.get("video_merge_fallback_strategy"),
        "sync_tolerance_ms": eff_config.get("sync_tolerance_ms"),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class PipelineOrchestrator:
    """Executes and manages survey processing stages with persistent job tracking."""

    def __init__(
        self,
        db: Session,
        model_registry: ModelRegistry | None = None,
        processed_root: Path | None = None,
        outputs_root: Path | None = None,
    ) -> None:
        self.db = db
        self.model_registry = model_registry
        self.processed_root = processed_root or settings.processed_data_dir
        self.outputs_root = outputs_root or settings.output_dir

    def run(
        self,
        survey_run_id: str,
        prepare_only: bool = False,
        mode: str | None = None,
        device: str | None = None,
        sample_interval: int | None = None,
        logical_merge_only: bool | None = None,
        resume: bool = False,
        retry_failed: bool = False,
        target_stage: str | None = None,
        probe_packets: bool = True,
        existing_job_id: str | None = None,
        job_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctx = repo.get_survey_context(self.db, survey_run_id)
        if ctx is None:
            raise ValueError(f"SurveyRun not found: {survey_run_id}")

        run: SurveyRun = ctx["survey_run"]
        if not run.source_folder:
            raise ValueError(f"SurveyRun {survey_run_id} has no registered source_folder.")

        eff_input_type = str((job_config or {}).get("input_type") or getattr(run, "input_type", "video_srt") or "video_srt")
        if eff_input_type == "geotagged_images":
            from backend.app.services.image_pipeline_orchestrator import ImagePipelineOrchestrator

            img_orch = ImagePipelineOrchestrator(
                db=self.db,
                model_registry=self.model_registry,
                processed_root=self.processed_root,
                outputs_root=self.outputs_root,
            )
            return img_orch.run(
                survey_run_id,
                prepare_only=prepare_only,
                mode=mode,
                device=device or settings.inference_device,
                existing_job_id=existing_job_id,
                job_config=job_config,
            )

        eff_device = device or settings.inference_device
        eff_interval = max(1, sample_interval or settings.frame_sample_interval)
        eff_logical = (
            logical_merge_only
            if logical_merge_only is not None
            else settings.logical_merge_only
        )
        eff_config = _resolve_effective_config(eff_interval, eff_logical, job_config)
        resolved_mode = (
            "prepare_only"
            if prepare_only or mode == "prepare_only"
            else ("stage" if target_stage else (mode or "full"))
        )
        is_prepare_only = resolved_mode == "prepare_only"
        eff_config["mode"] = resolved_mode

        if target_stage and target_stage not in PIPELINE_STAGES:
            raise ValueError(f"Unknown pipeline stage: {target_stage}")

        run_processed_dir = self.processed_root / survey_run_id
        run_output_dir = self.outputs_root / survey_run_id
        manifests_dir = run_processed_dir / "manifests"
        sessions_dir = run_processed_dir / "sessions"
        detections_dir = run_processed_dir / "detections"
        tracks_dir = run_processed_dir / "tracks"
        assets_dir = run_processed_dir / "assets"
        reports_dir = run_processed_dir / "reports"
        for d in (
            manifests_dir,
            sessions_dir,
            detections_dir,
            tracks_dir,
            assets_dir,
            reports_dir,
            run_output_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        fingerprint = _compute_config_fingerprint(run.source_folder, eff_config)
        fp_path = manifests_dir / "fingerprint.json"
        prior_fp = None
        if fp_path.exists():
            try:
                prior_fp = json.loads(fp_path.read_text(encoding="utf-8")).get("fingerprint")
            except Exception:
                prior_fp = None

        can_reuse = (resume or retry_failed or target_stage is not None) and (prior_fp == fingerprint)
        if not can_reuse:
            fp_path.write_text(
                json.dumps({"fingerprint": fingerprint, "updated_at": datetime.now(timezone.utc).isoformat()}),
                encoding="utf-8",
            )

        eff_config["device"] = eff_device
        if existing_job_id:
            job = self.db.get(ProcessingJob, existing_job_id)
            if job is None:
                raise ValueError(f"ProcessingJob not found: {existing_job_id}")
            job.config_json = json.dumps(eff_config, ensure_ascii=False)
            self.db.commit()
        else:
            job = repo.create_processing_job(
                self.db,
                survey_run_id=survey_run_id,
                mode=resolved_mode,
                device=eff_device,
                sample_interval=eff_interval,
                stage_names=PIPELINE_STAGES,
                config_dict=eff_config,
            )

        completed_stages_prev = self._load_completed_stage_outputs(survey_run_id) if can_reuse else {}

        registry = self.model_registry or ModelRegistry(
            device=eff_device,
            detector_runtime=eff_config.get("detection_runtime"),
            detector_imgsz=eff_config.get("detection_image_size"),
        )
        profiler = PipelineProfiler()
        quality_issues: list[dict[str, Any]] = []
        state: dict[str, Any] = {
            "survey_context": ctx,
            "mode": resolved_mode,
            "effective_config": eff_config,
            "profiler": profiler,
            "reports_dir": reports_dir,
            "input_manifest": None,
            "video_metadata_map": {},
            "srt_entries_map": {},
            "srt_reports_map": {},
            "session_manifest": None,
            "session_db_records": {},
            "merge_reports": {},
            "master_srt_reports": {},
            "sync_reports": {},
            "model_availability": None,
            "session_tracks": {},
            "session_assets": {},
            "asset_bundles": [],
            "asset_rows": [],
            "source_rows": [],
            "artifact_status": {},
            "export_completeness": None,
            "material_classification_status": None,
            "annotated_video_meta": None,
            "detection_coverage_report": None,
            "exports": {},
        }

        total_stages = len(PIPELINE_STAGES) if not is_prepare_only else len(PREPARATION_STAGES)
        t_start = time.monotonic()

        try:
            for idx, stage_name in enumerate(PIPELINE_STAGES, start=1):
                if repo.is_job_cancel_requested(self.db, job.id):
                    raise PipelineCancelledError("Processing cancelled by user request.")

                if is_prepare_only and stage_name not in PREPARATION_STAGES:
                    repo.update_stage_result(
                        self.db,
                        job.id,
                        stage_name,
                        status="skipped",
                        progress_percent=100.0,
                        warnings=["Skipped because prepare_only=True."],
                        mark_started=True,
                        mark_completed=True,
                    )
                    continue

                if target_stage and stage_name != target_stage:
                    if stage_name in completed_stages_prev and self._hydrate_stage_from_disk(
                        stage_name, state, run_processed_dir
                    ):
                        repo.update_stage_result(
                            self.db,
                            job.id,
                            stage_name,
                            status="skipped",
                            progress_percent=100.0,
                            warnings=["Reused validated prior artifact for target stage run."],
                            mark_started=True,
                            mark_completed=True,
                        )
                        continue

                if (resume or retry_failed) and can_reuse and stage_name in completed_stages_prev:
                    if self._stage_artifacts_valid(stage_name, state, run_processed_dir):
                        self._hydrate_stage_from_disk(stage_name, state, run_processed_dir)
                        repo.update_stage_result(
                            self.db,
                            job.id,
                            stage_name,
                            status="completed",
                            progress_percent=100.0,
                            output_refs=completed_stages_prev[stage_name],
                            warnings=["Reused validated stage artifact on resume."],
                            mark_started=True,
                            mark_completed=True,
                        )
                        continue

                repo.update_job_status(
                    self.db,
                    job.id,
                    status="running",
                    current_stage=stage_name,
                    progress_percent=round(((idx - 1) / max(1, total_stages)) * 100.0, 2),
                )
                repo.update_stage_result(
                    self.db,
                    job.id,
                    stage_name,
                    status="running",
                    progress_percent=0.0,
                    mark_started=True,
                )

                try:
                    in_refs, out_refs, stats, warns = self._execute_stage(
                        stage_name=stage_name,
                        job=job,
                        run=run,
                        state=state,
                        registry=registry,
                        manifests_dir=manifests_dir,
                        sessions_dir=sessions_dir,
                        detections_dir=detections_dir,
                        tracks_dir=tracks_dir,
                        assets_dir=assets_dir,
                        run_output_dir=run_output_dir,
                        eff_interval=eff_interval,
                        eff_logical=eff_logical,
                        probe_packets=probe_packets,
                        quality_issues=quality_issues,
                    )
                    repo.update_stage_result(
                        self.db,
                        job.id,
                        stage_name,
                        status="completed",
                        progress_percent=100.0,
                        input_refs=in_refs,
                        output_refs=out_refs,
                        stats=stats,
                        warnings=warns,
                        mark_completed=True,
                    )
                except StageBlockedError as exc:
                    repo.update_stage_result(
                        self.db,
                        job.id,
                        stage_name,
                        status="blocked",
                        progress_percent=0.0,
                        error_details=str(exc),
                        mark_completed=True,
                    )
                    for rem_stage in PIPELINE_STAGES[idx:]:
                        repo.update_stage_result(
                            self.db,
                            job.id,
                            rem_stage,
                            status="blocked",
                            progress_percent=0.0,
                            error_details=f"Blocked by upstream stage '{stage_name}': {exc}",
                            mark_started=True,
                            mark_completed=True,
                        )
                    self._write_processing_report(
                        job,
                        run,
                        state,
                        quality_issues,
                        run_output_dir,
                        reports_dir,
                        duration_sec=time.monotonic() - t_start,
                        final_status="blocked",
                        error_message=str(exc),
                    )
                    repo.update_job_status(
                        self.db,
                        job.id,
                        status="blocked",
                        current_stage=stage_name,
                        error_message=str(exc),
                        mark_completed=True,
                    )
                    return self._build_job_summary(job.id, run_output_dir)
                except PipelineCancelledError:
                    raise
                except Exception as exc:
                    logger.exception("Stage '%s' failed for survey %s", stage_name, survey_run_id)
                    repo.update_stage_result(
                        self.db,
                        job.id,
                        stage_name,
                        status="failed",
                        error_details=str(exc),
                        mark_completed=True,
                    )
                    self._write_processing_report(
                        job,
                        run,
                        state,
                        quality_issues,
                        run_output_dir,
                        reports_dir,
                        duration_sec=time.monotonic() - t_start,
                        final_status="failed",
                        error_message=str(exc),
                    )
                    repo.update_job_status(
                        self.db,
                        job.id,
                        status="failed",
                        current_stage=stage_name,
                        error_message=str(exc),
                        mark_completed=True,
                    )
                    raise

                if target_stage == stage_name:
                    break

            final_status = "completed"
            if not prepare_only and any(b["asset"].review_required or b["geo"].review_required or b["cls"].review_required for b in state["asset_bundles"]):
                final_status = "completed"

            self._write_processing_report(
                job,
                run,
                state,
                quality_issues,
                run_output_dir,
                reports_dir,
                duration_sec=time.monotonic() - t_start,
                final_status=final_status,
            )
            repo.update_job_status(
                self.db,
                job.id,
                status=final_status,
                current_stage=None,
                progress_percent=100.0,
                mark_completed=True,
            )
            return self._build_job_summary(job.id, run_output_dir)

        except PipelineCancelledError as exc:
            running_stages = self.db.scalars(
                select(ProcessingStageResult).where(
                    ProcessingStageResult.job_id == job.id,
                    ProcessingStageResult.status == "running",
                )
            ).all()
            for st in running_stages:
                repo.update_stage_result(
                    self.db,
                    job.id,
                    st.stage_name,
                    status="cancelled",
                    error_details=str(exc),
                    mark_completed=True,
                )
            repo.update_job_status(
                self.db,
                job.id,
                status="cancelled",
                error_message=str(exc),
                mark_completed=True,
            )
            return self._build_job_summary(job.id, run_output_dir)

    def _execute_stage(
        self,
        stage_name: str,
        job: ProcessingJob,
        run: SurveyRun,
        state: dict[str, Any],
        registry: ModelRegistry,
        manifests_dir: Path,
        sessions_dir: Path,
        detections_dir: Path,
        tracks_dir: Path,
        assets_dir: Path,
        run_output_dir: Path,
        eff_interval: int,
        eff_logical: bool,
        probe_packets: bool,
        quality_issues: list[dict[str, Any]],
    ) -> tuple[dict, dict, dict, list[str]]:
        run_mode = state.get("mode", "full")
        if stage_name == "input_scan":
            manifest = scan_input_folder(run.source_folder)  # type: ignore[arg-type]
            manifest_path = save_input_manifest(manifest, manifests_dir / "input_manifest.json")
            state["input_manifest"] = manifest

            issues = manifest.get("issues") or {}
            for issue_key in (
                "missing_srt",
                "missing_video",
                "duplicates",
                "ambiguous_matches",
                "empty_files",
                "unreadable_files",
                "duplicate_recording_stems",
                "timestamp_conflicts",
            ):
                items = issues.get(issue_key) or []
                if items:
                    is_blocking = issue_key in {
                        "missing_srt",
                        "missing_video",
                        "duplicates",
                        "ambiguous_matches",
                        "empty_files",
                        "unreadable_files",
                    }
                    quality_issues.append(
                        {
                            "category": "input_scan",
                            "severity": "error" if is_blocking else "warning",
                            "source": run.source_folder,
                            "message": f"{issue_key}: {len(items)} issue(s) found.",
                            "details": items,
                        }
                    )

            if manifest["status"] == "invalid" or not manifest.get("pairs"):
                reasons = "; ".join(manifest.get("decision_reasons") or [])
                raise RuntimeError(
                    f"Input validation failed (status={manifest['status']}, matched_pairs={len(manifest.get('pairs') or [])}). {reasons}".strip()
                )

            repo.save_source_files_and_pairs(self.db, run.id, manifest)
            scan_warnings = [
                w.get("message", str(w)) if isinstance(w, dict) else str(w)
                for w in (manifest.get("warnings") or [])
            ]
            return (
                {"source_folder": run.source_folder},
                {"input_manifest": str(manifest_path)},
                manifest["summary"],
                scan_warnings,
            )

        if stage_name == "metadata_and_srt":
            manifest = state["input_manifest"]
            v_map: dict[str, VideoMetadata] = {}
            s_entries_map: dict[str, list[SrtEntry]] = {}
            s_reports_map: dict[str, SrtParseReport] = {}
            warns: list[str] = []
            blocking_read_errors: list[str] = []

            for pair in manifest["pairs"]:
                v_path = str(Path(pair["video_path"]).resolve())
                s_path = str(Path(pair["srt_path"]).resolve())
                try:
                    meta = extract_video_metadata(v_path)
                except (VideoMetadataError, OSError) as exc:
                    err_msg = f"{Path(v_path).name}: {exc}"
                    blocking_read_errors.append(err_msg)
                    meta = VideoMetadata(
                        filename=Path(v_path).name,
                        source_path=v_path,
                        file_size_bytes=Path(v_path).stat().st_size if Path(v_path).exists() else 0,
                        is_readable=False,
                        warnings=[str(exc)],
                    )
                    quality_issues.append(
                        {
                            "category": "video_metadata",
                            "severity": "error",
                            "source": v_path,
                            "message": err_msg,
                        }
                    )

                try:
                    entries, rep = parse_srt_file(s_path)
                except OSError as exc:
                    err_msg = f"{Path(s_path).name}: {exc}"
                    blocking_read_errors.append(err_msg)
                    entries = []
                    rep = SrtParseReport(
                        srt_path=s_path,
                        status="invalid",
                        total_blocks=0,
                        valid_entries=0,
                        malformed_entries=0,
                        warnings=[str(exc)],
                    )
                    quality_issues.append(
                        {
                            "category": "srt_validation",
                            "severity": "error",
                            "source": s_path,
                            "message": err_msg,
                        }
                    )

                v_map[v_path] = meta
                s_entries_map[s_path] = entries
                s_reports_map[s_path] = rep
                for w in meta.warnings:
                    warns.append(f"{meta.filename}: {w}")
                if rep.status != "valid":
                    warns.append(f"{Path(s_path).name}: status={rep.status}, malformed={rep.malformed_entries}, invalid_coords={rep.invalid_coordinate_count}")
                    quality_issues.append(
                        {
                            "category": "srt_validation",
                            "severity": "error" if rep.status == "invalid" else "warning",
                            "source": s_path,
                            "message": f"SRT status {rep.status}",
                            "details": rep.to_dict(),
                        }
                    )

            state["video_metadata_map"] = v_map
            state["srt_entries_map"] = s_entries_map
            state["srt_reports_map"] = s_reports_map
            repo.save_source_files_and_pairs(self.db, run.id, manifest, v_map, s_reports_map)
            meta_out = manifests_dir / "metadata_summary.json"
            meta_out.write_text(
                json.dumps(
                    {
                        "videos": {k: v.to_dict() for k, v in v_map.items()},
                        "srt_reports": {k: v.to_dict() for k, v in s_reports_map.items()},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if blocking_read_errors:
                raise RuntimeError(
                    "Metadata/SRT inspection failed for one or more pairs: "
                    + "; ".join(blocking_read_errors)
                )
            return (
                {"pairs_count": len(manifest["pairs"])},
                {"metadata_summary": str(meta_out)},
                {"videos_probed": len(v_map), "srts_parsed": len(s_reports_map)},
                warns,
            )

        if stage_name == "session_validation":
            manifest = state["input_manifest"]
            eff_cfg = state["effective_config"]
            session_manifest = validate_and_group_sessions(
                manifest["pairs"],
                state["video_metadata_map"],
                state["srt_reports_map"],
                max_temporal_gap_seconds=eff_cfg["session_max_temporal_gap_seconds"],
                max_spatial_gap_meters=eff_cfg["session_max_spatial_gap_meters"],
                fallback_strategy=eff_cfg["video_merge_fallback_strategy"],
            )
            sm_path = manifests_dir / "session_manifest.json"
            sm_path.write_text(json.dumps(session_manifest, indent=2), encoding="utf-8")
            state["session_manifest"] = session_manifest

            for b_err in session_manifest.get("blocking_errors") or []:
                quality_issues.append(
                    {
                        "category": "session_validation",
                        "severity": "error",
                        "source": b_err.get("clip") or run.source_folder,
                        "message": b_err.get("message", "Blocking validation error."),
                        "details": b_err,
                    }
                )
            for nb_warn in session_manifest.get("non_blocking_warnings") or []:
                quality_issues.append(
                    {
                        "category": "session_validation",
                        "severity": "warning",
                        "source": nb_warn.get("clip") or run.source_folder,
                        "message": nb_warn.get("message", "Validation warning."),
                        "details": nb_warn,
                    }
                )

            pair_recs = {
                p.pair_index: p
                for p in self.db.scalars(
                    select(repo.VideoSrtPairRecord).where(repo.VideoSrtPairRecord.survey_run_id == run.id)
                ).all()
            }
            state["session_db_records"] = repo.save_recording_sessions(
                self.db, run.id, session_manifest, pair_recs
            )
            if session_manifest.get("status") == "invalid" or session_manifest.get("blocking_errors"):
                err_msgs = "; ".join(
                    e.get("message", "Blocking validation error.")
                    for e in (session_manifest.get("blocking_errors") or [])
                )
                raise RuntimeError(f"Pair/session validation failed: {err_msgs or 'invalid session manifest'}")

            return (
                {"pairs_count": len(manifest["pairs"])},
                {"session_manifest": str(sm_path)},
                session_manifest.get("summary") or {"session_count": session_manifest["session_count"]},
                session_manifest.get("warnings") or [],
            )

        if stage_name == "video_merge":
            session_manifest = state["session_manifest"]
            eff_cfg = state["effective_config"]
            merge_reports: dict[str, dict] = {}
            warns: list[str] = []
            for sess in session_manifest["sessions"]:
                sid = sess["session_id"]
                s_dir = sessions_dir / sid
                m_rep = merge_session_videos(
                    sess,
                    state["video_metadata_map"],
                    output_dir=s_dir,
                    fallback_strategy=eff_cfg["video_merge_fallback_strategy"],
                    logical_merge_only=eff_logical,
                    verify_packets=probe_packets,
                )
                merge_reports[sid] = m_rep
                warns.extend(m_rep.get("warnings") or [])
                if m_rep.get("discrepancies"):
                    quality_issues.append(
                        {
                            "category": "video_merge",
                            "severity": "warning",
                            "source": sid,
                            "message": f"Merge verification reported {len(m_rep['discrepancies'])} discrepancy(ies).",
                            "details": m_rep.get("discrepancies"),
                        }
                    )
                db_sess = state["session_db_records"].get(sid)
                if db_sess is not None:
                    repo.update_session_artifacts(
                        self.db,
                        db_sess.id,
                        merged_video_path=m_rep.get("merged_video_path"),
                        status="video_merged",
                    )
            state["merge_reports"] = merge_reports
            return (
                {"sessions": [s["session_id"] for s in session_manifest["sessions"]]},
                {sid: r.get("merged_video_path") or "logical_only" for sid, r in merge_reports.items()},
                {
                    "sessions_merged": len(merge_reports),
                    "verification_statuses": {
                        sid: r.get("verification_status", "unknown") for sid, r in merge_reports.items()
                    },
                },
                warns,
            )

        if stage_name == "master_srt_and_sync":
            session_manifest = state["session_manifest"]
            master_reports: dict[str, dict] = {}
            sync_reports: dict[str, dict] = {}
            warns: list[str] = []

            for sess in session_manifest["sessions"]:
                sid = sess["session_id"]
                s_dir = sessions_dir / sid
                m_rep = state["merge_reports"][sid]
                srt_rep = generate_master_srt(
                    sess,
                    state["srt_entries_map"],
                    m_rep,
                    output_dir=s_dir,
                    srt_reports_map=state.get("srt_reports_map"),
                )
                sync_rep = synchronize_session(
                    sess,
                    state["video_metadata_map"],
                    m_rep,
                    master_telemetry_path=srt_rep["master_telemetry_path"],
                    output_dir=s_dir,
                    sync_tolerance_ms=state["effective_config"]["sync_tolerance_ms"],
                    probe_packets=probe_packets,
                )
                master_reports[sid] = srt_rep
                sync_reports[sid] = sync_rep
                warns.extend(srt_rep.get("warnings") or [])
                warns.extend(sync_rep.get("warnings") or [])
                warns.extend(sync_rep.get("limitations") or [])
                if (
                    srt_rep.get("missing_gps_entries", 0) > 0
                    or srt_rep.get("invalid_coordinate_entries", 0) > 0
                    or srt_rep.get("malformed_entries_in_sources", 0) > 0
                ):
                    quality_issues.append(
                        {
                            "category": "master_srt",
                            "severity": "warning",
                            "source": sid,
                            "message": (
                                f"Master SRT telemetry notes: missing_gps={srt_rep.get('missing_gps_entries', 0)}, "
                                f"invalid_coords={srt_rep.get('invalid_coordinate_entries', 0)}, "
                                f"malformed_source_blocks={srt_rep.get('malformed_entries_in_sources', 0)}"
                            ),
                            "details": {
                                "missing_gps_entries": srt_rep.get("missing_gps_entries", 0),
                                "invalid_coordinate_entries": srt_rep.get("invalid_coordinate_entries", 0),
                                "malformed_entries_in_sources": srt_rep.get("malformed_entries_in_sources", 0),
                            },
                        }
                    )
                if (
                    sync_rep.get("unmatched_frames", 0) > 0
                    or sync_rep.get("missing_coordinate_frames", 0) > 0
                    or sync_rep.get("ambiguous_matches", 0) > 0
                    or sync_rep.get("verification_status") in {"estimated", "requires_review", "failed"}
                ):
                    quality_issues.append(
                        {
                            "category": "synchronization",
                            "severity": "error" if sync_rep.get("verification_status") == "failed" else "warning",
                            "source": sid,
                            "message": (
                                f"Sync status={sync_rep.get('verification_status')}: "
                                f"unmatched={sync_rep['unmatched_frames']}, "
                                f"missing_coords={sync_rep['missing_coordinate_frames']}, "
                                f"ambiguous={sync_rep.get('ambiguous_matches', 0)}"
                            ),
                            "details": {
                                "verification_status": sync_rep.get("verification_status"),
                                "unmatched_frames": sync_rep.get("unmatched_frames"),
                                "missing_coordinate_frames": sync_rep.get("missing_coordinate_frames"),
                                "ambiguous_matches": sync_rep.get("ambiguous_matches", 0),
                                "limitations": sync_rep.get("limitations"),
                            },
                        }
                    )
                db_sess = state["session_db_records"].get(sid)
                if db_sess is not None:
                    repo.update_session_artifacts(
                        self.db,
                        db_sess.id,
                        master_srt_path=srt_rep["master_srt_path"],
                        master_telemetry_path=srt_rep["master_telemetry_path"],
                        frame_mapping_path=sync_rep["frame_mapping_path"],
                        status="synchronized",
                    )

            state["master_srt_reports"] = master_reports
            state["sync_reports"] = sync_reports
            return (
                {"sessions": list(master_reports.keys())},
                {sid: sync_reports[sid]["frame_mapping_path"] for sid in sync_reports},
                {
                    "total_video_frames": sum(r["total_video_frames"] for r in sync_reports.values()),
                    "matched_frames": sum(r["matched_frames"] for r in sync_reports.values()),
                    "ambiguous_matches": sum(r.get("ambiguous_matches", 0) for r in sync_reports.values()),
                    "verification_statuses": {
                        sid: r.get("verification_status") for sid, r in sync_reports.items()
                    },
                },
                list(dict.fromkeys(warns)),
            )

        if stage_name == "model_availability_check":
            avail = registry.check_availability()
            state["model_availability"] = avail
            run_mode = state.get("mode", "full")
            if run_mode == "detect_only":
                if not avail.get("detect_only_ready"):
                    det_info = avail.get("models", {}).get("pole_detector")
                    quality_issues.append(
                        {
                            "category": "model_availability",
                            "severity": "error",
                            "source": str(registry.config_path),
                            "message": "Detection model 'pole_detector' unavailable for Detection Only mode.",
                            "details": {"pole_detector": det_info},
                        }
                    )
                    raise StageBlockedError(
                        "Detection model 'pole_detector' unavailable. Verify checkpoint and runtime before Detection Only."
                    )
            elif not avail["inference_ready"]:
                missing = avail.get("required_missing") or []
                details = {
                    name: avail["models"].get(name)
                    for name in missing
                    if name in avail.get("models", {})
                }
                quality_issues.append(
                    {
                        "category": "model_availability",
                        "severity": "error",
                        "source": str(registry.config_path),
                        "message": f"Required models unavailable: {missing}",
                        "details": details,
                    }
                )
                raise StageBlockedError(
                    f"Required models unavailable ({', '.join(missing)}). "
                    "Place compatible model weights and configuration before running inference, or run Detection Only if the detector is ready."
                )
            return (
                {"models_config": str(registry.config_path), "mode": run_mode},
                {
                    "inference_ready": avail["inference_ready"],
                    "detect_only_ready": avail.get("detect_only_ready"),
                    "resolved_device": avail["resolved_device"],
                },
                {"models_checked": len(avail.get("models") or {})},
                [],
            )

        if stage_name == "detection_and_tracking":
            profiler: PipelineProfiler = state["profiler"]
            run_mode = state.get("mode", "full")
            with profiler.measure("database_operations_s"):
                repo.clear_run_inference_results(self.db, run.id)
            eff_cfg = state["effective_config"]
            session_manifest = state["session_manifest"]
            reports_dir = state.get("reports_dir")
            sessions_list = session_manifest["sessions"]

            sampling_mode = str(eff_cfg.get("sampling_mode") or "legacy_interval")
            target_sampling_fps = eff_cfg.get("target_sampling_fps")
            est_info_pre = estimate_sampled_frames(
                sessions_list,
                sync_reports=state.get("sync_reports"),
                target_sampling_fps=target_sampling_fps,
                sampling_mode=sampling_mode,
                sample_interval=eff_interval,
                max_duration_seconds=eff_cfg.get("max_duration_seconds"),
                max_frames=eff_cfg.get("max_frames"),
            )
            source_video_fps = float(est_info_pre["source_video_fps"])
            adaptive_cfg = resolve_adaptive_recovery_config(
                enabled=eff_cfg.get("adaptive_recovery_enabled"),
                sampling_mode=sampling_mode,
                profile=eff_cfg.get("adaptive_sampling_profile"),
                primary_fps=(
                    float(eff_cfg["adaptive_primary_fps"])
                    if eff_cfg.get("adaptive_primary_fps") is not None
                    else (float(target_sampling_fps) if target_sampling_fps else None)
                ),
                recovery_fps=eff_cfg.get("adaptive_recovery_fps"),
                max_additional_budget_ratio=eff_cfg.get("adaptive_max_additional_budget_ratio"),
                max_recovery_window_seconds=eff_cfg.get("adaptive_max_recovery_window_seconds"),
                low_conf_threshold=eff_cfg.get("adaptive_low_conf_threshold"),
                empty_interval_seconds=eff_cfg.get("adaptive_empty_interval_seconds"),
                boundary_recovery=eff_cfg.get("adaptive_boundary_recovery_enabled"),
                max_retries=eff_cfg.get("adaptive_max_inference_retries"),
                source_fps=source_video_fps,
            )
            recovery_enabled = bool(adaptive_cfg["enabled"])
            primary_sampling_mode = "fixed_fps" if (recovery_enabled and sampling_mode == "adaptive_fps") else sampling_mode
            primary_target_fps = (
                float(adaptive_cfg["primary_fps"])
                if recovery_enabled and primary_sampling_mode in {"fixed_fps", "adaptive_fps"}
                else target_sampling_fps
            )
            eff_cfg["adaptive_recovery_config"] = adaptive_cfg
            adaptive_cfg["strong_conf_threshold"] = eff_cfg.get("detection_strong_confidence_threshold", 0.70)

            est_info = estimate_sampled_frames(
                sessions_list,
                sync_reports=state.get("sync_reports"),
                target_sampling_fps=primary_target_fps,
                sampling_mode=primary_sampling_mode,
                sample_interval=eff_interval,
                max_duration_seconds=eff_cfg.get("max_duration_seconds"),
                max_frames=eff_cfg.get("max_frames"),
            )
            total_expected_all = max(1, int(est_info["estimated_sampled_frames"]))
            eff_cfg["source_video_fps"] = source_video_fps
            eff_cfg["estimated_sampled_frames"] = total_expected_all
            with profiler.measure("database_operations_s"):
                job.config_json = json.dumps(eff_cfg, ensure_ascii=False)
                self.db.commit()

            live_inference_store.start_session(
                run.id,
                job.id,
                device=job.device,
                status_message="Loading pole detection model...",
                total_sampled_frames=total_expected_all,
                source_video_fps=source_video_fps,
                target_sampling_fps=target_sampling_fps,
                sampling_mode=sampling_mode,
                detection_runtime=eff_cfg.get("detection_runtime"),
                detection_image_size=eff_cfg.get("detection_image_size"),
            )
            detector_adapter = registry.get_detector()
            avail_snapshot = state.get("model_availability") or registry.check_availability()
            state["model_availability"] = avail_snapshot
            model_statuses = _build_model_statuses(
                avail_snapshot,
                run_mode=run_mode,
                enable_optional_attributes=bool(eff_cfg.get("enable_optional_attributes", True)),
            )
            state["model_statuses"] = model_statuses

            live_classifier = None
            live_material_adapter = None
            if run_mode != "detect_only" and eff_cfg.get("live_track_classification_enabled", True):
                try:
                    live_classifier = registry.get_classifier()
                except Exception as cls_init_exc:
                    logger.warning("Live electrical classifier unavailable: %s", cls_init_exc)
                    quality_issues.append({
                        "category": "live_classification",
                        "severity": "warning",
                        "source": "pole_classifier",
                        "message": f"Live electrical classification disabled due to init error: {cls_init_exc}",
                    })
                if eff_cfg.get("enable_optional_attributes", True):
                    try:
                        attr_adapters = registry.get_optional_attribute_adapters()
                        for _adp in attr_adapters:
                            if getattr(getattr(_adp, "spec", None), "name", "") == "pole_material":
                                live_material_adapter = _adp
                                break
                    except Exception as mat_init_exc:
                        logger.warning("Live material classifier unavailable: %s", mat_init_exc)
                        quality_issues.append({
                            "category": "live_classification",
                            "severity": "warning",
                            "source": "pole_material",
                            "message": f"Live material classification disabled due to init error: {mat_init_exc}",
                        })

            track_cache = TrackPredictionCache(
                survey_run_id=run.id,
                job_id=job.id,
                max_classifications_per_frame=int(eff_cfg.get("live_max_classifications_per_frame") or 4),
                max_classifications_per_track=int(eff_cfg.get("live_max_classifications_per_track") or 2),
                reclassify_quality_delta=float(eff_cfg.get("live_reclassify_quality_delta") or 0.15),
                reclassify_min_frame_gap=int(eff_cfg.get("live_reclassify_min_frame_gap") or 3),
                min_live_quality=float(eff_cfg.get("live_min_crop_quality") or 0.25),
                acceptance_threshold=float(eff_cfg["detection_confidence_threshold"]),
                strong_threshold=float(eff_cfg.get("detection_strong_confidence_threshold") or 0.70),
                min_electrical_confidence=float(eff_cfg.get("classification_confidence_threshold") or 0.60),
                crop_padding=float(eff_cfg.get("crop_padding") or 0.05),
                enable_live_classification=(
                    run_mode != "detect_only" and bool(eff_cfg.get("live_track_classification_enabled", True))
                ),
            )
            live_inference_store.update_summary(
                run.id,
                is_finalized=False,
                model_statuses=model_statuses,
                classification_metrics=track_cache.get_stats(),
                reports_dir=reports_dir,
            )
            active_rt = getattr(detector_adapter, "active_runtime", None) or eff_cfg.get("detection_runtime") or "pytorch"
            eff_cfg["resolved_detection_runtime"] = active_rt
            det_arch = (detector_adapter.spec.architecture or "").lower()
            eff_imgsz = eff_cfg["detection_image_size"] or max(
                detector_adapter.spec.input_width, detector_adapter.spec.input_height
            )
            eff_cfg["resolved_detection_image_size"] = eff_imgsz
            det_cfg_val = validate_detection_configuration(
                detector_adapter,
                conf_threshold=eff_cfg["detection_confidence_threshold"],
                imgsz=eff_imgsz,
                max_det=eff_cfg.get("detection_max_detections"),
                batch_size=eff_cfg.get("detection_batch_size"),
                sampling_mode=sampling_mode,
                target_sampling_fps=target_sampling_fps,
                collection_threshold=eff_cfg.get("detection_candidate_collection_threshold"),
                strong_threshold=eff_cfg.get("detection_strong_confidence_threshold"),
                support_threshold=eff_cfg.get("tracker_low_conf_threshold"),
                filtering_mode=eff_cfg.get("detection_filtering_mode"),
                allow_low_confidence_new_tracks=eff_cfg.get("tracker_allow_low_confidence_new_tracks"),
            )
            eff_cfg["effective_detection_config"] = det_cfg_val["effective_config"]
            eff_cfg["unsupported_detection_options"] = det_cfg_val["unsupported_options"]

            first_clip_meta = ((sessions_list[0].get("clips") or [{}])[0]) if sessions_list else {}
            first_res_str = str(first_clip_meta.get("resolution") or "1920x1080")
            try:
                src_w_meta, src_h_meta = [int(v) for v in first_res_str.lower().split("x", 1)]
            except Exception:
                src_w_meta, src_h_meta = 1920, 1080

            secondary_cfg = resolve_secondary_inference_config(
                detector_capabilities=det_cfg_val["capabilities"],
                source_width=src_w_meta,
                source_height=src_h_meta,
                primary_imgsz=int(eff_imgsz),
                high_res_recovery_enabled=eff_cfg.get("high_res_recovery_enabled"),
                secondary_high_res_imgsz=eff_cfg.get("secondary_high_res_imgsz"),
                tiled_inference_enabled=eff_cfg.get("tiled_inference_enabled"),
                tile_width=eff_cfg.get("tile_width"),
                tile_height=eff_cfg.get("tile_height"),
                tile_overlap_x=eff_cfg.get("tile_overlap_x"),
                tile_overlap_y=eff_cfg.get("tile_overlap_y"),
                secondary_max_frames=eff_cfg.get("secondary_max_frames"),
                secondary_max_model_calls=eff_cfg.get("secondary_max_model_calls"),
                secondary_max_tiles_per_frame=eff_cfg.get("secondary_max_tiles_per_frame"),
                tile_confidence_threshold=eff_cfg.get("tile_confidence_threshold"),
                acceptance_confidence_threshold=eff_cfg.get("detection_confidence_threshold"),
                exploration_budget_ratio=eff_cfg.get("secondary_exploration_budget_ratio"),
                low_conf_threshold=eff_cfg.get("secondary_low_conf_threshold"),
                small_bbox_area_ratio=eff_cfg.get("secondary_small_bbox_area_ratio"),
                empty_interval_seconds=eff_cfg.get("secondary_empty_interval_seconds"),
            )
            secondary_cfg["strong_conf_threshold"] = eff_cfg.get("detection_strong_confidence_threshold", 0.70)
            secondary_enabled = bool(secondary_cfg["enabled"])
            multi_pass_enabled = recovery_enabled or secondary_enabled
            eff_cfg["secondary_inference_config"] = secondary_cfg
            eff_cfg["unsupported_detection_options"] = list(det_cfg_val["unsupported_options"]) + list(
                secondary_cfg.get("unsupported_options") or []
            )
            with profiler.measure("database_operations_s"):
                job.config_json = json.dumps(eff_cfg, ensure_ascii=False)
                self.db.commit()

            det_stage_warnings: list[str] = (
                list(det_cfg_val["warnings"])
                + list(adaptive_cfg.get("warnings") or [])
                + list(secondary_cfg.get("warnings") or [])
            )
            for cw in det_stage_warnings:
                quality_issues.append(
                    {
                        "category": "detection_config",
                        "severity": "warning",
                        "source": detector_adapter.spec.name,
                        "message": cw,
                    }
                )

            eff_accept_thresh = float(eff_cfg["detection_confidence_threshold"])
            eff_strong_thresh = float(eff_cfg.get("detection_strong_confidence_threshold", 0.70))
            eff_collect_thresh = float(
                min(eff_cfg["detection_candidate_collection_threshold"], eff_accept_thresh)
            )
            eff_support_thresh = float(eff_cfg["tracker_low_conf_threshold"])
            if eff_cfg.get("tracker_candidate_min_confidence") is not None:
                eff_support_thresh = min(eff_support_thresh, float(eff_cfg["tracker_candidate_min_confidence"]))
                eff_collect_thresh = min(eff_collect_thresh, eff_support_thresh)
            detector_engine = PoleDetectorEngine(
                detector_adapter,
                conf_threshold=eff_accept_thresh,
                acceptance_threshold=eff_accept_thresh,
                strong_threshold=eff_strong_thresh,
                candidate_collection_threshold=eff_collect_thresh,
                support_threshold=eff_support_thresh,
                filtering_mode=eff_cfg.get("detection_filtering_mode") or "two_stage_collect",
                imgsz=eff_imgsz,
                crop_padding=eff_cfg["crop_padding"],
                max_det=eff_cfg.get("detection_max_detections"),
                batch_size=eff_cfg.get("detection_batch_size"),
            )
            live_inference_store.start_session(
                run.id,
                job.id,
                device=detector_adapter.resolved_device,
                status_message=(
                    "Detection model loaded; starting multi-pass detection (adaptive/secondary recovery enabled)..."
                    if multi_pass_enabled
                    else "Detection model loaded; starting video frame sampling..."
                ),
                total_sampled_frames=total_expected_all,
                source_video_fps=source_video_fps,
                target_sampling_fps=primary_target_fps,
                sampling_mode=sampling_mode,
                detection_runtime=active_rt,
                detection_image_size=eff_imgsz,
            )

            # Prepare progressive annotated inference video writer only for single-pass mode
            # (When adaptive or secondary recovery is enabled, finalized video is reconstructed after reconciliation + chronological tracking.)
            video_writer: ProgressiveAnnotatedVideoWriter | None = None
            if not multi_pass_enabled and shutil.which(settings.ffmpeg_path) is not None and sessions_list:
                first_clip = (sessions_list[0].get("clips") or [{}])[0]
                res_str = str(first_clip.get("resolution") or "1920x1080")
                try:
                    src_w, src_h = [int(v) for v in res_str.lower().split("x", 1)]
                except Exception:
                    src_w, src_h = 1920, 1080
                res_preset = str(eff_cfg.get("annotated_video_resolution") or "720p")
                out_w, out_h = resolve_output_dimensions(src_w, src_h, res_preset)
                timing_cfg = resolve_playback_timing(
                    sampling_mode=sampling_mode,
                    target_sampling_fps=target_sampling_fps,
                    sample_interval=eff_interval,
                    source_fps=source_video_fps,
                    timing_mode=str(eff_cfg.get("annotated_video_timing_mode") or "source_duration"),
                )
                sampling_lbl = (
                    "All frames"
                    if sampling_mode == "all_frames"
                    else (
                        f"{target_sampling_fps} FPS ({sampling_mode})"
                        if target_sampling_fps
                        else f"1/{eff_interval} frames"
                    )
                )
                video_writer = ProgressiveAnnotatedVideoWriter(
                    survey_run_id=run.id,
                    segments_dir=run_output_dir.parent.parent / "processed" / run.id / "annotated_segments"
                    if False
                    else detections_dir.parent / "annotated_segments",
                    output_path=run_output_dir / "annotated_inference.mp4",
                    out_w=out_w,
                    out_h=out_h,
                    encoder_fps=timing_cfg["encoder_fps"],
                    frame_repeat=timing_cfg["frame_repeat"],
                    effective_sampling_fps=timing_cfg["effective_sampling_fps"],
                    preserves_source_duration=timing_cfg["preserves_source_duration"],
                    sampling_mode=sampling_mode,
                    sampling_label=sampling_lbl,
                    model_label=(
                        f"RT-DETR ({active_rt} @ {eff_imgsz}px)"
                        + (" + ConvNeXt-Tiny" if live_classifier is not None else "")
                        + (" + ConvNeXtV2-L" if live_material_adapter is not None else "")
                    ),
                    resolution_preset=res_preset,
                    segment_size_frames=int(eff_cfg.get("annotated_video_segment_frames") or 10),
                    is_finalized=False,
                    model_statuses=model_statuses,
                )

            all_tracks: dict[str, list[Any]] = {}
            all_session_track_diags: list[dict[str, Any]] = []
            all_detection_dicts: list[dict[str, Any]] = []
            all_sampled_frames: list[dict[str, Any]] = []
            all_rejected_candidates: list[dict[str, Any]] = []
            total_detections = 0
            total_frames_processed = 0
            total_frames_failed = 0
            selected_crops = 0
            total_inference_s = 0.0
            primary_inference_s = 0.0
            recovery_inference_s = 0.0
            recovery_wall_s = 0.0
            secondary_inference_s = 0.0
            secondary_wall_s = 0.0
            standard_inference_calls = 0
            rec_agg = {
                "primary_sampled_frames": 0,
                "recovery_candidate_frames": 0,
                "additional_processed_frames": 0,
                "recovery_trigger_distribution": {},
                "recovery_budget_limit": 0,
                "additional_detections_discovered": 0,
                "recovery_frames_with_detections": 0,
                "recovery_frames_without_detections": 0,
                "previously_processed_frames_skipped": 0,
                "failed_and_retried_frames": 0,
            }
            sec_agg: dict[str, Any] = {
                "high_res_inference_calls": 0,
                "tiled_inference_calls": 0,
                "selected_secondary_frames": 0,
                "tiles_generated": 0,
                "tiles_processed": 0,
                "additional_raw_detections": 0,
                "suppressed_duplicate_predictions": 0,
                "ambiguous_candidate_count": 0,
                "tile_boundary_truncation_count": 0,
                "frame_budget_limit": int(secondary_cfg.get("secondary_max_frames") or 0),
                "model_call_budget_limit": int(secondary_cfg.get("secondary_max_model_calls") or 0),
                "exploration_frames_selected": 0,
                "trigger_distribution": {},
            }
            t_det_start = time.monotonic()

            # For Ultralytics adapters pass untouched decoded frame so Ultralytics handles imgsz
            # while preserving 1:1 original-resolution crops; resize_width only for custom backends.
            frame_resize = None if det_arch in {"rtdetr", "yolo"} else eff_cfg["detection_image_size"]
            adaptive_ctrl = None

            try:
                for sess in sessions_list:
                    sid = sess["session_id"]
                    m_rep = state["merge_reports"][sid]
                    sync_rep = state["sync_reports"][sid]
                    _acc_prof = str(eff_cfg.get("accuracy_profile") or settings.accuracy_profile)
                    is_exp_acc = _acc_prof == "experimental_accuracy_improvement"
                    is_enhanced_track = _acc_prof in {"balanced", "experimental_accuracy_improvement"}
                    eff_tracker_high = max(
                        eff_accept_thresh,
                        float(eff_cfg.get("tracker_high_conf_threshold") or eff_accept_thresh),
                    )
                    tracker = ByteTrackStyleTracker(
                        session_id=sid,
                        iou_threshold=eff_cfg["tracker_iou_threshold"],
                        max_age_frames=eff_cfg["tracker_max_age_frames"],
                        max_age_seconds=eff_cfg.get("tracker_max_age_seconds"),
                        high_conf_threshold=eff_tracker_high,
                        low_conf_threshold=eff_support_thresh,
                        candidate_min_confidence=eff_cfg.get("tracker_candidate_min_confidence"),
                        sample_interval=eff_interval,
                        max_center_distance_ratio=0.28 if is_enhanced_track else None,
                        local_dist_ratio_limit=3.5 if is_exp_acc else (2.8 if is_enhanced_track else 2.4),
                        spatial_min_score=0.34 if is_exp_acc else (0.38 if is_enhanced_track else 0.45),
                        min_scale_similarity=0.32 if is_exp_acc else (0.36 if is_enhanced_track else 0.45),
                        enable_camera_motion_compensation=bool(eff_cfg.get("tracker_enable_camera_motion_compensation")),
                        suppress_same_frame_duplicates=bool(eff_cfg.get("tracker_suppress_same_frame_duplicates")),
                        allow_low_confidence_new_tracks=bool(eff_cfg.get("tracker_allow_low_confidence_new_tracks")),
                    )
                    det_path = detections_dir / f"{sid}_detections.jsonl"
                    sampled_path = detections_dir / f"{sid}_sampled_frames.jsonl"
                    crops_dir = detections_dir / f"{sid}_crops"
                    ev_dir = detections_dir / f"{sid}_evidence"

                    if not multi_pass_enabled:
                        with (
                            det_path.open("w", encoding="utf-8") as det_out,
                            sampled_path.open("w", encoding="utf-8") as sampled_out,
                        ):
                            for frame in iter_session_frames(
                                sess,
                                m_rep,
                                sync_rep["frame_mapping_path"],
                                sample_interval=eff_interval,
                                resize_width=frame_resize,
                                cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                                max_duration_seconds=eff_cfg.get("max_duration_seconds"),
                                max_frames=eff_cfg.get("max_frames"),
                                target_sampling_fps=primary_target_fps,
                                sampling_mode=primary_sampling_mode,
                                adaptive_controller=adaptive_ctrl,
                                profiler=profiler,
                            ):
                                total_frames_processed += 1
                                standard_inference_calls += 1
                                orig_bgr = frame.original_bgr if frame.original_bgr is not None else frame.image_bgr
                                frame_status = "processed"
                                frame_error: str | None = None
                                try:
                                    dets = detector_engine.detect_frame(
                                        image_bgr=frame.image_bgr,
                                        global_frame_index=frame.global_frame_index,
                                        source_frame_index=frame.source_frame_index,
                                        timestamp_ms=frame.global_pts_ms,
                                        playback_timestamp=frame.global_playback_timestamp,
                                        source_video=frame.source_video,
                                        source_clip_index=frame.source_clip_index,
                                        original_width=frame.original_width,
                                        original_height=frame.original_height,
                                        scale_x=frame.scale_x,
                                        scale_y=frame.scale_y,
                                        crops_dir=crops_dir,
                                        evidence_dir=ev_dir if settings.save_evidence_frames else None,
                                        original_image_bgr=orig_bgr,
                                        source_playback_timestamp=frame.telemetry.get("source_playback_timestamp"),
                                        master_playback_timestamp=frame.global_playback_timestamp,
                                        synchronization_status=frame.telemetry.get("telemetry_match_status"),
                                    )
                                except Exception as frame_exc:
                                    logger.warning(
                                        "Detection failed on global_frame_index=%d: %s",
                                        frame.global_frame_index,
                                        frame_exc,
                                    )
                                    dets = []
                                    frame_status = "failed"
                                    frame_error = str(frame_exc)
                                    total_frames_failed += 1
                                    quality_issues.append(
                                        {
                                            "category": "detection_frame_error",
                                            "severity": "warning",
                                            "source": f"frame_{frame.global_frame_index}",
                                            "message": f"Detection failed on frame {frame.global_frame_index}: {frame_exc}",
                                        }
                                    )

                                ft = detector_engine.last_frame_timings
                                f_inf_s = float(ft.get("preprocess_s", 0.0)) + float(ft.get("inference_s", 0.0)) + float(ft.get("postprocess_s", 0.0))
                                total_inference_s += f_inf_s
                                primary_inference_s += f_inf_s
                                all_rejected_candidates.extend(detector_engine.last_rejected_candidates)
                                profiler.record("model_preprocessing_s", ft["preprocess_s"])
                                profiler.record("model_forward_inference_s", ft["inference_s"])
                                profiler.record("detection_postprocessing_s", ft["postprocess_s"])
                                profiler.record("crop_generation_s", ft["crop_gen_s"])
                                profiler.record("crop_saving_s", ft["crop_save_s"])

                                total_detections += len(dets)
                                selected_crops += sum(1 for d in dets if d.crop_path)

                                with profiler.measure("tracking_s"):
                                    assigned = tracker.update(
                                        frame.global_frame_index,
                                        dets,
                                        telemetry=frame.telemetry,
                                        frame_timestamp_ms=frame.global_pts_ms,
                                    )

                                raw_frame_recs: list[dict[str, Any]] = []
                                for tid, d in assigned:
                                    rec = d.to_dict()
                                    rec["track_id"] = tid
                                    raw_frame_recs.append(rec)

                                track_states = {
                                    tr.track_id: {
                                        "hits": tr.hits,
                                        "is_confirmed": (tr.lifecycle_state == "confirmed"),
                                    }
                                    for tr in tracker._active_tracks
                                }
                                with profiler.measure("live_track_classification_s"):
                                    frame_recs = track_cache.process_frame_tracks(
                                        session_id=sid,
                                        frame_bgr=orig_bgr,
                                        global_frame_index=frame.global_frame_index,
                                        source_frame_index=frame.source_frame_index,
                                        frame_detections=raw_frame_recs,
                                        track_states=track_states,
                                        classifier_adapter=live_classifier,
                                        material_adapter=live_material_adapter,
                                    )
                                for rec in frame_recs:
                                    det_out.write(json.dumps(rec) + "\n")
                                    all_detection_dicts.append(rec)

                                sampled_entry = {
                                    "global_frame_index": frame.global_frame_index,
                                    "source_frame_index": frame.source_frame_index,
                                    "source_clip_index": frame.source_clip_index,
                                    "timestamp_ms": frame.global_pts_ms,
                                    "playback_timestamp": frame.global_playback_timestamp,
                                    "detections_count": len(frame_recs),
                                    "status": frame_status,
                                    "error": frame_error,
                                    "inference_pass": "primary",
                                }
                                all_sampled_frames.append(sampled_entry)
                                sampled_out.write(json.dumps(sampled_entry) + "\n")

                                if video_writer is not None:
                                    try:
                                        with profiler.measure("annotated_video_generation_s"):
                                            video_writer.write_frame(
                                                frame_bgr=orig_bgr,
                                                detections=frame_recs,
                                                global_frame_index=frame.global_frame_index,
                                                source_frame_index=frame.source_frame_index,
                                                source_clip_index=frame.source_clip_index,
                                                playback_timestamp=frame.global_playback_timestamp,
                                                pts_ms=frame.global_pts_ms,
                                                active_tracks_count=tracker.active_track_count,
                                            )
                                    except Exception as vid_exc:
                                        logger.warning("Annotated video frame write error: %s", vid_exc)

                                elapsed_det = max(1e-3, time.monotonic() - t_det_start)
                                det_fps = total_frames_processed / elapsed_det
                                eta_s = (
                                    (total_expected_all - total_frames_processed) / det_fps
                                    if total_frames_processed >= 2 and total_expected_all > total_frames_processed and det_fps > 0
                                    else None
                                )
                                stage_pct = min(
                                    99.0, round((total_frames_processed / max(1, total_expected_all)) * 100.0, 1)
                                )
                                seg_cnt = len(video_writer.finalized_segments) if video_writer is not None else 0

                                with profiler.measure("live_preview_encoding_s"):
                                    live_inference_store.publish_frame(
                                        survey_run_id=run.id,
                                        job_id=job.id,
                                        frame_bgr_orig=orig_bgr,
                                        source_video=frame.source_video,
                                        frame_index=frame.global_frame_index,
                                        playback_timestamp=frame.global_playback_timestamp,
                                        frames_processed=total_frames_processed,
                                        processing_fps=det_fps,
                                        total_detections=total_detections,
                                        active_tracks=tracker.active_track_count,
                                        estimated_assets=tracker.active_track_count,
                                        selected_crops=selected_crops,
                                        progress_percent=stage_pct,
                                        detections=frame_recs,
                                        reports_dir=reports_dir,
                                        min_interval_ms=eff_cfg["live_preview_interval_ms"],
                                        force_encode=(total_frames_processed == 1),
                                        source_frame_index=frame.source_frame_index,
                                        total_sampled_frames=total_expected_all,
                                        elapsed_seconds=elapsed_det,
                                        eta_seconds=eta_s,
                                        annotated_segments_count=seg_cnt,
                                        partial_video_available=(seg_cnt > 0),
                                        is_finalized=False,
                                        model_statuses=model_statuses,
                                        classification_metrics=track_cache.get_stats(),
                                    )
                                profiler.sample_memory()

                                if total_frames_processed % 5 == 0:
                                    with profiler.measure("database_operations_s"):
                                        repo.update_stage_result(
                                            self.db,
                                            job.id,
                                            stage_name,
                                            status="running",
                                            progress_percent=stage_pct,
                                            stats={
                                                "frames_processed": total_frames_processed,
                                                "total_detections": total_detections,
                                                "processing_fps": round(det_fps, 3),
                                                "elapsed_seconds": round(elapsed_det, 1),
                                                "eta_seconds": round(eta_s, 1) if eta_s is not None else None,
                                                "annotated_segments": seg_cnt,
                                            },
                                        )
                    else:
                        # Multi-pass detection flow (adaptive recovery and/or selective high-res/tiled inference):
                        # Pass 1: Primary sampling across session (without finalizing tracking or annotated video yet)
                        sess_primary_sampled: list[dict[str, Any]] = []
                        sess_primary_dets: list[dict[str, Any]] = []
                        sess_dets_by_frame: dict[int, list[PoleDetectionRecord]] = {}
                        sess_raw_candidates_by_frame: dict[int, list[dict[str, Any]]] = {}
                        sess_sampled_by_frame: dict[int, dict[str, Any]] = {}
                        sess_telemetry_by_frame: dict[int, dict[str, Any]] = {}

                        def _record_to_raw_cand(rec_obj: PoleDetectionRecord, frame_gidx: int, pass_tag: str) -> dict[str, Any]:
                            return {
                                "raw_id": f"{pass_tag}_{rec_obj.detection_id}",
                                "bounding_box": list(rec_obj.bounding_box),
                                "confidence": float(rec_obj.detection_confidence),
                                "class_name": rec_obj.detected_class,
                                "image_width": rec_obj.image_width,
                                "image_height": rec_obj.image_height,
                                "source_pass_type": "standard_full_frame",
                                "detection_method": rec_obj.detection_method,
                                "effective_inference_resolution": rec_obj.effective_inference_resolution,
                                "inference_pass": rec_obj.inference_pass,
                                "inference_call_id": f"std_{pass_tag}_{frame_gidx}",
                                "tile_id": None,
                                "tile_bounds": None,
                                "truncated_at_tile_edge": False,
                                "truncated_edges": [],
                                "inference_duration_ms": rec_obj.inference_duration_ms,
                                "recovery_trigger_reason": rec_obj.recovery_trigger_reason,
                                "recovery_window_id": rec_obj.recovery_window_id,
                            }

                        for frame in iter_session_frames(
                            sess,
                            m_rep,
                            sync_rep["frame_mapping_path"],
                            sample_interval=eff_interval,
                            resize_width=frame_resize,
                            cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                            max_duration_seconds=eff_cfg.get("max_duration_seconds"),
                            max_frames=eff_cfg.get("max_frames"),
                            target_sampling_fps=primary_target_fps,
                            sampling_mode=primary_sampling_mode,
                            profiler=profiler,
                        ):
                            total_frames_processed += 1
                            standard_inference_calls += 1
                            orig_bgr = frame.original_bgr if frame.original_bgr is not None else frame.image_bgr
                            frame_status = "processed"
                            frame_error = None
                            try:
                                dets = detector_engine.detect_frame(
                                    image_bgr=frame.image_bgr,
                                    global_frame_index=frame.global_frame_index,
                                    source_frame_index=frame.source_frame_index,
                                    timestamp_ms=frame.global_pts_ms,
                                    playback_timestamp=frame.global_playback_timestamp,
                                    source_video=frame.source_video,
                                    source_clip_index=frame.source_clip_index,
                                    original_width=frame.original_width,
                                    original_height=frame.original_height,
                                    scale_x=frame.scale_x,
                                    scale_y=frame.scale_y,
                                    crops_dir=crops_dir,
                                    evidence_dir=ev_dir if settings.save_evidence_frames else None,
                                    original_image_bgr=orig_bgr,
                                    source_playback_timestamp=frame.telemetry.get("source_playback_timestamp"),
                                    master_playback_timestamp=frame.global_playback_timestamp,
                                    synchronization_status=frame.telemetry.get("telemetry_match_status"),
                                    inference_pass="primary",
                                )
                            except Exception as frame_exc:
                                logger.warning("Primary detection failed on frame %d: %s", frame.global_frame_index, frame_exc)
                                dets = []
                                frame_status = "failed"
                                frame_error = str(frame_exc)
                                total_frames_failed += 1

                            ft = detector_engine.last_frame_timings
                            f_inf_s = float(ft.get("preprocess_s", 0.0)) + float(ft.get("inference_s", 0.0)) + float(ft.get("postprocess_s", 0.0))
                            total_inference_s += f_inf_s
                            primary_inference_s += f_inf_s
                            all_rejected_candidates.extend(detector_engine.last_rejected_candidates)
                            profiler.record("model_preprocessing_s", ft["preprocess_s"])
                            profiler.record("model_forward_inference_s", ft["inference_s"])
                            profiler.record("detection_postprocessing_s", ft["postprocess_s"])
                            profiler.record("crop_generation_s", ft["crop_gen_s"])
                            profiler.record("crop_saving_s", ft["crop_save_s"])

                            total_detections += len(dets)
                            selected_crops += sum(1 for d in dets if d.crop_path)
                            gidx = frame.global_frame_index
                            sess_dets_by_frame[gidx] = dets
                            sess_raw_candidates_by_frame[gidx] = [
                                _record_to_raw_cand(d, gidx, "primary") for d in dets
                            ]
                            sess_telemetry_by_frame[gidx] = frame.telemetry
                            det_dicts_f = [d.to_dict() for d in dets]
                            sess_primary_dets.extend(det_dicts_f)

                            s_entry = {
                                "global_frame_index": gidx,
                                "source_frame_index": frame.source_frame_index,
                                "source_clip_index": frame.source_clip_index,
                                "timestamp_ms": frame.global_pts_ms,
                                "playback_timestamp": frame.global_playback_timestamp,
                                "detections_count": len(dets),
                                "status": frame_status,
                                "error": frame_error,
                                "inference_pass": "primary",
                            }
                            sess_primary_sampled.append(s_entry)
                            sess_sampled_by_frame[gidx] = s_entry

                            elapsed_det = max(1e-3, time.monotonic() - t_det_start)
                            det_fps = total_frames_processed / elapsed_det
                            stage_pct = min(80.0, round((total_frames_processed / max(1, total_expected_all)) * 80.0, 1))
                            with profiler.measure("live_preview_encoding_s"):
                                live_inference_store.publish_frame(
                                    survey_run_id=run.id,
                                    job_id=job.id,
                                    frame_bgr_orig=orig_bgr,
                                    source_video=frame.source_video,
                                    frame_index=gidx,
                                    playback_timestamp=frame.global_playback_timestamp,
                                    frames_processed=total_frames_processed,
                                    processing_fps=det_fps,
                                    total_detections=total_detections,
                                    active_tracks=0,
                                    estimated_assets=0,
                                    selected_crops=selected_crops,
                                    progress_percent=stage_pct,
                                    detections=det_dicts_f,
                                    reports_dir=reports_dir,
                                    min_interval_ms=eff_cfg["live_preview_interval_ms"],
                                    force_encode=(total_frames_processed == 1),
                                    source_frame_index=frame.source_frame_index,
                                    total_sampled_frames=total_expected_all,
                                    elapsed_seconds=elapsed_det,
                                    eta_seconds=None,
                                    annotated_segments_count=0,
                                    partial_video_available=False,
                                )
                            profiler.sample_memory()

                        if repo.is_job_cancel_requested(self.db, job.id):
                            raise PipelineCancelledError("Cancelled after primary detection pass.")

                        # Pass 2: Deterministic adaptive recovery window selection and targeted inference (if enabled)
                        fmap_records: list[dict[str, Any]] = []
                        rec_targets: dict[int, dict[str, Any]] = {}
                        if recovery_enabled:
                            t_rec_start = time.monotonic()
                            fmap_records = load_frame_mapping_records(sync_rep["frame_mapping_path"])
                            rec_windows = detect_recovery_windows(
                                session_id=sid,
                                frame_mapping_records=fmap_records,
                                primary_sampled_frames=sess_primary_sampled,
                                primary_detections=sess_primary_dets,
                                clip_offsets=m_rep.get("clip_offsets") or [],
                                config=adaptive_cfg,
                            )
                            rec_plan = select_recovery_frames(
                                session_id=sid,
                                frame_mapping_records=fmap_records,
                                primary_sampled_frames=sess_primary_sampled,
                                recovery_windows=rec_windows,
                                config=adaptive_cfg,
                            )
                            rec_targets = {item["global_frame_index"]: item for item in rec_plan["selected_frames"]}
                            rec_diag = rec_plan["diagnostics"]

                            rec_agg["primary_sampled_frames"] += rec_diag["primary_sampled_count"]
                            rec_agg["recovery_candidate_frames"] += rec_diag["candidate_frames_considered"]
                            rec_agg["recovery_budget_limit"] += rec_diag["budget_limit"]
                            rec_agg["previously_processed_frames_skipped"] += rec_diag["previously_processed_skipped"]
                            for tk, tv in rec_diag["trigger_distribution"].items():
                                rec_agg["recovery_trigger_distribution"][tk] = rec_agg["recovery_trigger_distribution"].get(tk, 0) + tv

                            max_retries = int(adaptive_cfg.get("max_retries", 1))
                            if rec_targets:
                                for frame in iter_selected_session_frames(
                                    sess,
                                    m_rep,
                                    sync_rep["frame_mapping_path"],
                                    target_global_indices=sorted(rec_targets.keys()),
                                    resize_width=frame_resize,
                                    cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                                    profiler=profiler,
                                ):
                                    gidx = frame.global_frame_index
                                    meta_item = rec_targets[gidx]
                                    is_retry = bool(meta_item.get("is_retry"))
                                    pass_label = "retry" if is_retry else "recovery"
                                    orig_bgr = frame.original_bgr if frame.original_bgr is not None else frame.image_bgr

                                    attempts = 1 + (max_retries if is_retry else 0)
                                    dets = []
                                    frame_status = "processed"
                                    frame_error = None
                                    for _attempt in range(attempts):
                                        standard_inference_calls += 1
                                        try:
                                            dets = detector_engine.detect_frame(
                                                image_bgr=frame.image_bgr,
                                                global_frame_index=gidx,
                                                source_frame_index=frame.source_frame_index,
                                                timestamp_ms=frame.global_pts_ms,
                                                playback_timestamp=frame.global_playback_timestamp,
                                                source_video=frame.source_video,
                                                source_clip_index=frame.source_clip_index,
                                                original_width=frame.original_width,
                                                original_height=frame.original_height,
                                                scale_x=frame.scale_x,
                                                scale_y=frame.scale_y,
                                                crops_dir=crops_dir,
                                                evidence_dir=ev_dir if settings.save_evidence_frames else None,
                                                original_image_bgr=orig_bgr,
                                                source_playback_timestamp=frame.telemetry.get("source_playback_timestamp"),
                                                master_playback_timestamp=frame.global_playback_timestamp,
                                                synchronization_status=frame.telemetry.get("telemetry_match_status"),
                                                inference_pass=pass_label,
                                                recovery_trigger_reason=meta_item.get("primary_trigger_reason"),
                                                recovery_window_id=meta_item.get("recovery_window_id"),
                                            )
                                            frame_status = "processed"
                                            frame_error = None
                                            break
                                        except Exception as rec_exc:
                                            frame_status = "failed"
                                            frame_error = str(rec_exc)
                                            dets = []

                                    if is_retry:
                                        rec_agg["failed_and_retried_frames"] += 1
                                        if frame_status == "processed":
                                            total_frames_failed = max(0, total_frames_failed - 1)
                                    else:
                                        total_frames_processed += 1
                                        rec_agg["additional_processed_frames"] += 1
                                        if frame_status == "failed":
                                            total_frames_failed += 1

                                    ft = detector_engine.last_frame_timings
                                    f_inf_s = float(ft.get("preprocess_s", 0.0)) + float(ft.get("inference_s", 0.0)) + float(ft.get("postprocess_s", 0.0))
                                    total_inference_s += f_inf_s
                                    recovery_inference_s += f_inf_s
                                    all_rejected_candidates.extend(detector_engine.last_rejected_candidates)
                                    profiler.record("model_preprocessing_s", ft["preprocess_s"])
                                    profiler.record("model_forward_inference_s", ft["inference_s"])
                                    profiler.record("detection_postprocessing_s", ft["postprocess_s"])
                                    profiler.record("crop_generation_s", ft["crop_gen_s"])
                                    profiler.record("crop_saving_s", ft["crop_save_s"])

                                    total_detections += len(dets)
                                    selected_crops += sum(1 for d in dets if d.crop_path)
                                    rec_agg["additional_detections_discovered"] += len(dets)
                                    if len(dets) > 0:
                                        rec_agg["recovery_frames_with_detections"] += 1
                                    else:
                                        rec_agg["recovery_frames_without_detections"] += 1

                                    sess_dets_by_frame[gidx] = dets
                                    sess_raw_candidates_by_frame[gidx] = [
                                        _record_to_raw_cand(d, gidx, pass_label) for d in dets
                                    ]
                                    sess_telemetry_by_frame[gidx] = frame.telemetry
                                    sess_sampled_by_frame[gidx] = {
                                        "global_frame_index": gidx,
                                        "source_frame_index": frame.source_frame_index,
                                        "source_clip_index": frame.source_clip_index,
                                        "timestamp_ms": frame.global_pts_ms,
                                        "playback_timestamp": frame.global_playback_timestamp,
                                        "detections_count": len(dets),
                                        "status": frame_status,
                                        "error": frame_error,
                                        "inference_pass": pass_label,
                                        "recovery_trigger_reason": meta_item.get("primary_trigger_reason"),
                                        "recovery_window_id": meta_item.get("recovery_window_id"),
                                    }

                                    elapsed_det = max(1e-3, time.monotonic() - t_det_start)
                                    det_fps = total_frames_processed / elapsed_det
                                    with profiler.measure("live_preview_encoding_s"):
                                        live_inference_store.publish_frame(
                                            survey_run_id=run.id,
                                            job_id=job.id,
                                            frame_bgr_orig=orig_bgr,
                                            source_video=frame.source_video,
                                            frame_index=gidx,
                                            playback_timestamp=frame.global_playback_timestamp,
                                            frames_processed=total_frames_processed,
                                            processing_fps=det_fps,
                                            total_detections=total_detections,
                                            active_tracks=0,
                                            estimated_assets=0,
                                            selected_crops=selected_crops,
                                            progress_percent=85.0 if secondary_enabled else 90.0,
                                            detections=[d.to_dict() for d in dets],
                                            reports_dir=reports_dir,
                                            min_interval_ms=eff_cfg["live_preview_interval_ms"],
                                            source_frame_index=frame.source_frame_index,
                                            total_sampled_frames=total_expected_all + len(rec_targets),
                                            elapsed_seconds=elapsed_det,
                                            eta_seconds=None,
                                            annotated_segments_count=0,
                                            partial_video_available=False,
                                        )
                                    profiler.sample_memory()

                            recovery_wall_s += max(0.0, time.monotonic() - t_rec_start)

                        # Pass 3 (Phase 3C): Selective high-resolution full-frame & tiled inference + same-frame reconciliation
                        if secondary_enabled:
                            t_sec_start = time.monotonic()
                            if repo.is_job_cancel_requested(self.db, job.id):
                                raise PipelineCancelledError("Cancelled before secondary high-res/tiled pass.")

                            # Persist baseline pre-secondary detections for direct Phase 3A evaluator A/B comparison
                            baseline_det_path = detections_dir / f"{sid}_baseline_detections.jsonl"
                            with baseline_det_path.open("w", encoding="utf-8") as b_out:
                                for b_gidx in sorted(sess_dets_by_frame.keys()):
                                    for b_det in sess_dets_by_frame[b_gidx]:
                                        b_out.write(json.dumps(b_det.to_dict()) + "\n")

                            est_tile_grid = generate_tile_grid(
                                frame_width=src_w_meta,
                                frame_height=src_h_meta,
                                tile_width=secondary_cfg["tile_width"],
                                tile_height=secondary_cfg["tile_height"],
                                overlap_x=secondary_cfg["tile_overlap_x"],
                                overlap_y=secondary_cfg["tile_overlap_y"],
                            )
                            sess_sec_cfg = dict(secondary_cfg)
                            sess_sec_cfg["secondary_max_frames"] = max(
                                0, sec_agg["frame_budget_limit"] - sec_agg["selected_secondary_frames"]
                            )
                            sess_sec_cfg["secondary_max_model_calls"] = max(
                                0,
                                sec_agg["model_call_budget_limit"]
                                - (sec_agg["high_res_inference_calls"] + sec_agg["tiled_inference_calls"]),
                            )
                            sec_plan = plan_secondary_inference_targets(
                                sampled_frames=list(sess_sampled_by_frame.values()),
                                raw_detections_by_frame=sess_raw_candidates_by_frame,
                                config=sess_sec_cfg,
                                tile_grid_size=len(est_tile_grid),
                            )
                            sec_targets = {item["global_frame_index"]: item for item in sec_plan["selected_targets"]}
                            sec_diag = sec_plan["diagnostics"]
                            sec_agg["exploration_frames_selected"] += int(sec_diag.get("exploration_selected_frames") or 0)
                            for tk, tv in (sec_diag.get("trigger_distribution") or {}).items():
                                sec_agg["trigger_distribution"][tk] = sec_agg["trigger_distribution"].get(tk, 0) + tv

                            reconciliation_debug_rows: list[dict[str, Any]] = []
                            sec_calls_used_sess = 0
                            sec_calls_limit_sess = int(sec_diag.get("max_calls_budget") or 0)

                            if sec_targets:
                                for frame in iter_selected_session_frames(
                                    sess,
                                    m_rep,
                                    sync_rep["frame_mapping_path"],
                                    target_global_indices=sorted(sec_targets.keys()),
                                    resize_width=None,  # Preserve untouched high-res original frame
                                    cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                                    profiler=profiler,
                                ):
                                    if sec_calls_used_sess >= sec_calls_limit_sess:
                                        break
                                    gidx = frame.global_frame_index
                                    orig_bgr = frame.original_bgr if frame.original_bgr is not None else frame.image_bgr
                                    t_meta = sec_targets[gidx]
                                    sec_agg["selected_secondary_frames"] += 1
                                    frame_raw_cands = list(sess_raw_candidates_by_frame.get(gidx, []))
                                    frame_model_calls = 0

                                    # High-resolution full-frame call
                                    if t_meta.get("run_high_res") and sec_calls_used_sess < sec_calls_limit_sess:
                                        if repo.is_job_cancel_requested(self.db, job.id):
                                            raise PipelineCancelledError("Cancelled before high-resolution frame call.")
                                        hr_cands, hr_rej, hr_timings = detector_engine.detect_high_res_raw(
                                            original_image_bgr=orig_bgr,
                                            imgsz=secondary_cfg["secondary_high_res_imgsz"],
                                            conf_threshold=eff_cfg["detection_confidence_threshold"],
                                            call_id=f"hr_{gidx}",
                                        )
                                        sec_calls_used_sess += 1
                                        frame_model_calls += 1
                                        sec_agg["high_res_inference_calls"] += 1
                                        sec_agg["additional_raw_detections"] += len(hr_cands)
                                        all_rejected_candidates.extend(hr_rej)
                                        frame_raw_cands.extend(hr_cands)

                                        hr_inf_s = sum(hr_timings.values())
                                        total_inference_s += hr_inf_s
                                        secondary_inference_s += hr_inf_s
                                        profiler.record("model_preprocessing_s", hr_timings["preprocess_s"])
                                        profiler.record("model_forward_inference_s", hr_timings["inference_s"])
                                        profiler.record("detection_postprocessing_s", hr_timings["postprocess_s"])

                                    # SAHI-style overlapping tiled inference calls
                                    max_tiles_allowed = int(t_meta.get("max_tiles_allowed") or 0)
                                    if (
                                        secondary_cfg.get("tiled_inference_enabled")
                                        and max_tiles_allowed > 0
                                        and sec_calls_used_sess < sec_calls_limit_sess
                                    ):
                                        tile_res = detector_engine.detect_tiled_raw(
                                            original_image_bgr=orig_bgr,
                                            tile_width=secondary_cfg["tile_width"],
                                            tile_height=secondary_cfg["tile_height"],
                                            overlap_x=secondary_cfg["tile_overlap_x"],
                                            overlap_y=secondary_cfg["tile_overlap_y"],
                                            tile_conf_threshold=secondary_cfg["tile_confidence_threshold"],
                                            tile_imgsz=eff_imgsz,
                                            max_tiles=max_tiles_allowed,
                                            max_calls_remaining=sec_calls_limit_sess - sec_calls_used_sess,
                                            priority_boxes=t_meta.get("priority_boxes"),
                                            cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                                            call_prefix=f"tile_{gidx}",
                                        )
                                        if tile_res["cancelled"]:
                                            raise PipelineCancelledError("Cancelled between tiled inference calls.")

                                        t_proc = int(tile_res["tiles_processed"])
                                        sec_calls_used_sess += t_proc
                                        frame_model_calls += t_proc
                                        sec_agg["tiled_inference_calls"] += t_proc
                                        sec_agg["tiles_generated"] += int(tile_res["tiles_generated"])
                                        sec_agg["tiles_processed"] += t_proc
                                        sec_agg["additional_raw_detections"] += len(tile_res["candidates"])
                                        all_rejected_candidates.extend(tile_res["rejected"])
                                        frame_raw_cands.extend(tile_res["candidates"])

                                        tt = tile_res["timings"]
                                        t_inf_s = sum(tt.values())
                                        total_inference_s += t_inf_s
                                        secondary_inference_s += t_inf_s
                                        profiler.record("model_preprocessing_s", tt["preprocess_s"])
                                        profiler.record("model_forward_inference_s", tt["inference_s"])
                                        profiler.record("detection_postprocessing_s", tt["postprocess_s"])

                                    sess_raw_candidates_by_frame[gidx] = frame_raw_cands
                                    recon_min_conf = (
                                        eff_support_thresh
                                        if eff_cfg.get("detection_filtering_mode") == "two_stage_collect"
                                        else eff_accept_thresh
                                    )
                                    rec_out = reconcile_same_frame_detections(
                                        frame_raw_cands,
                                        min_confidence=recon_min_conf,
                                        allowed_classes=resolve_supported_pole_classes(detector_adapter.spec),
                                    )
                                    r_diag = rec_out["diagnostics"]
                                    sec_agg["suppressed_duplicate_predictions"] += r_diag["suppressed_duplicate_count"]
                                    sec_agg["ambiguous_candidate_count"] += r_diag["ambiguous_candidate_count"]
                                    sec_agg["tile_boundary_truncation_count"] += r_diag["tile_boundary_truncation_count"]

                                    existing_s_entry = sess_sampled_by_frame[gidx]
                                    old_crops = sum(1 for d in sess_dets_by_frame.get(gidx, []) if d.crop_path)
                                    old_dets = len(sess_dets_by_frame.get(gidx, []))

                                    consolidated_recs = detector_engine.materialize_reconciled_records(
                                        original_image_bgr=orig_bgr,
                                        consolidated_candidates=rec_out["consolidated_candidates"],
                                        global_frame_index=gidx,
                                        source_frame_index=frame.source_frame_index,
                                        timestamp_ms=frame.global_pts_ms,
                                        playback_timestamp=frame.global_playback_timestamp,
                                        source_video=frame.source_video,
                                        source_clip_index=frame.source_clip_index,
                                        crops_dir=crops_dir,
                                        evidence_dir=ev_dir if settings.save_evidence_frames else None,
                                        source_playback_timestamp=frame.telemetry.get("source_playback_timestamp"),
                                        master_playback_timestamp=frame.global_playback_timestamp,
                                        synchronization_status=frame.telemetry.get("telemetry_match_status"),
                                        recovery_trigger_reason=t_meta.get("primary_reason"),
                                        recovery_window_id=existing_s_entry.get("recovery_window_id"),
                                    )
                                    sess_dets_by_frame[gidx] = consolidated_recs
                                    new_crops = sum(1 for d in consolidated_recs if d.crop_path)
                                    selected_crops = max(0, selected_crops - old_crops + new_crops)
                                    total_detections = max(0, total_detections - old_dets + len(consolidated_recs))

                                    existing_s_entry["detections_count"] = len(consolidated_recs)
                                    existing_s_entry["secondary_inference_applied"] = True
                                    existing_s_entry["secondary_trigger_reasons"] = list(t_meta.get("trigger_reasons") or [])
                                    existing_s_entry["secondary_model_calls"] = frame_model_calls

                                    reconciliation_debug_rows.append(
                                        {
                                            "global_frame_index": gidx,
                                            "source_frame_index": frame.source_frame_index,
                                            "raw_count": r_diag["raw_count"],
                                            "reconciled_count": r_diag["reconciled_count"],
                                            "suppressed_duplicate_count": r_diag["suppressed_duplicate_count"],
                                            "ambiguous_candidate_count": r_diag["ambiguous_candidate_count"],
                                            "tile_boundary_truncation_count": r_diag["tile_boundary_truncation_count"],
                                            "decisions": rec_out["raw_decisions"],
                                        }
                                    )

                                    elapsed_det = max(1e-3, time.monotonic() - t_det_start)
                                    det_fps = total_frames_processed / elapsed_det
                                    with profiler.measure("live_preview_encoding_s"):
                                        live_inference_store.publish_frame(
                                            survey_run_id=run.id,
                                            job_id=job.id,
                                            frame_bgr_orig=orig_bgr,
                                            source_video=frame.source_video,
                                            frame_index=gidx,
                                            playback_timestamp=frame.global_playback_timestamp,
                                            frames_processed=total_frames_processed,
                                            processing_fps=det_fps,
                                            total_detections=total_detections,
                                            active_tracks=0,
                                            estimated_assets=0,
                                            selected_crops=selected_crops,
                                            progress_percent=95.0,
                                            detections=[d.to_dict() for d in consolidated_recs],
                                            reports_dir=reports_dir,
                                            min_interval_ms=eff_cfg["live_preview_interval_ms"],
                                            source_frame_index=frame.source_frame_index,
                                            total_sampled_frames=total_expected_all + len(rec_targets),
                                            elapsed_seconds=elapsed_det,
                                            eta_seconds=None,
                                            annotated_segments_count=0,
                                            partial_video_available=False,
                                        )
                                    profiler.sample_memory()

                            recon_debug_path = detections_dir / f"{sid}_reconciliation_debug.jsonl"
                            with recon_debug_path.open("w", encoding="utf-8") as rdbg_out:
                                for rrow in reconciliation_debug_rows:
                                    rdbg_out.write(json.dumps(rrow) + "\n")

                            secondary_wall_s += max(0.0, time.monotonic() - t_sec_start)

                        # Pass 4: Merge consolidated detections chronologically and run tracker strictly in order
                        with (
                            det_path.open("w", encoding="utf-8") as det_out,
                            sampled_path.open("w", encoding="utf-8") as sampled_out,
                        ):
                            for gidx in sorted(sess_sampled_by_frame.keys()):
                                s_entry = sess_sampled_by_frame[gidx]
                                dets = sess_dets_by_frame.get(gidx, [])
                                tele = sess_telemetry_by_frame.get(gidx, {})
                                with profiler.measure("tracking_s"):
                                    assigned = tracker.update(
                                        gidx,
                                        dets,
                                        telemetry=tele,
                                        frame_timestamp_ms=s_entry.get("timestamp_ms"),
                                    )
                                raw_frame_recs: list[dict[str, Any]] = []
                                for tid, d in assigned:
                                    rec = d.to_dict()
                                    rec["track_id"] = tid
                                    raw_frame_recs.append(rec)
                                track_states = {
                                    tr.track_id: {
                                        "hits": tr.hits,
                                        "is_confirmed": (tr.lifecycle_state == "confirmed"),
                                    }
                                    for tr in tracker._active_tracks
                                }
                                ev_img_path = ev_dir / f"frame_{gidx:07d}.jpg"
                                ev_bgr = None
                                if raw_frame_recs and (live_classifier is not None or live_material_adapter is not None) and ev_img_path.is_file():
                                    import cv2 as _cv2

                                    ev_bgr = _cv2.imread(str(ev_img_path))
                                with profiler.measure("live_track_classification_s"):
                                    if ev_bgr is not None and ev_bgr.size > 0:
                                        frame_recs = track_cache.process_frame_tracks(
                                            session_id=sid,
                                            frame_bgr=ev_bgr,
                                            global_frame_index=gidx,
                                            source_frame_index=int(s_entry.get("source_frame_index", gidx)),
                                            frame_detections=raw_frame_recs,
                                            track_states=track_states,
                                            classifier_adapter=live_classifier,
                                            material_adapter=live_material_adapter,
                                        )
                                    else:
                                        frame_recs = track_cache.enrich_detection_dicts(
                                            sid,
                                            raw_frame_recs,
                                            elec_available=(live_classifier is not None),
                                            mat_available=(live_material_adapter is not None),
                                        )
                                for rec in frame_recs:
                                    det_out.write(json.dumps(rec) + "\n")
                                    all_detection_dicts.append(rec)
                                s_entry["detections_count"] = len(frame_recs)
                                all_sampled_frames.append(s_entry)
                                sampled_out.write(json.dumps(s_entry) + "\n")

                    if repo.is_job_cancel_requested(self.db, job.id):
                        raise PipelineCancelledError("Cancelled during detection and tracking.")

                    with profiler.measure("tracking_s"):
                        tracks = tracker.finalize_all()
                    all_tracks[sid] = tracks
                    t_diag = tracker.get_tracking_diagnostics()
                    all_session_track_diags.append(t_diag)
                    if getattr(tracker, "_filtered_low_conf_candidates", None):
                        all_rejected_candidates.extend(tracker._filtered_low_conf_candidates)
                    tr_path = tracks_dir / f"{sid}_tracks.json"
                    tr_path.write_text(
                        json.dumps([t.to_dict() for t in tracks], indent=2),
                        encoding="utf-8",
                    )
                    db_sess = state["session_db_records"].get(sid)
                    with profiler.measure("database_operations_s"):
                        repo.save_tracks(self.db, run.id, db_sess.id if db_sess else None, tracks)

            except PipelineCancelledError:
                if video_writer is not None:
                    pres = video_writer.cancel_and_preserve()
                    live_inference_store.update_summary(
                        run.id,
                        status="cancelled",
                        annotated_segments_count=pres.get("finalized_segments_count"),
                        partial_video_available=bool(pres.get("partial_video_path")),
                        reports_dir=reports_dir,
                    )
                else:
                    live_inference_store.update_summary(run.id, status="cancelled", reports_dir=reports_dir)
                raise
            except Exception:
                if video_writer is not None:
                    video_writer.cancel_and_preserve()
                raise

            tc_stats = track_cache.get_stats()
            state["track_classification_metrics"] = tc_stats
            det_invocations = standard_inference_calls + sec_agg["high_res_inference_calls"] + sec_agg["tiled_inference_calls"]
            state["detection_invocations"] = det_invocations
            live_perf_metrics = {
                "detection_invocations": det_invocations,
                **tc_stats,
            }

            # Immediately finalize preliminary live annotated inference video right after detection_and_tracking!
            ann_meta: dict[str, Any] | None = None
            if video_writer is not None and video_writer.total_frames_written > 0:
                try:
                    with profiler.measure("annotated_video_generation_s"):
                        ann_meta = video_writer.finalize(
                            performance_metrics=live_perf_metrics,
                            model_statuses=model_statuses,
                        )
                    with profiler.measure("database_operations_s"):
                        repo.save_export_artifact(
                            self.db,
                            run.id,
                            "annotated_video",
                            Path(ann_meta["file_path"]),
                            int(ann_meta.get("sampled_frame_count") or total_frames_processed),
                            metadata=ann_meta,
                        )
                    state["annotated_video_meta"] = ann_meta
                    state["exports"]["annotated_video"] = ann_meta["file_path"]
                    live_inference_store.update_summary(
                        run.id,
                        annotated_video_available=True,
                        annotated_segments_count=ann_meta.get("segments_count"),
                        partial_video_available=True,
                        is_finalized=False,
                        model_statuses=model_statuses,
                        classification_metrics=tc_stats,
                        reports_dir=reports_dir,
                    )
                except Exception as vid_exc:
                    logger.warning("Annotated inference video finalization failed: %s", vid_exc)
            elif multi_pass_enabled and shutil.which(settings.ffmpeg_path) is not None and total_frames_processed > 0:
                try:
                    with profiler.measure("annotated_video_generation_s"):
                        ann_meta = reconstruct_annotated_video_from_artifacts(
                            survey_run_id=run.id,
                            resolution_preset=str(eff_cfg.get("annotated_video_resolution") or "720p"),
                            timing_mode=str(eff_cfg.get("annotated_video_timing_mode") or "source_duration"),
                            processed_root=self.processed_root,
                            outputs_root=self.outputs_root,
                            sample_interval_fallback=eff_interval,
                            segment_size_frames=int(eff_cfg.get("annotated_video_segment_frames") or 10),
                            sampling_mode=str(eff_cfg.get("sampling_mode") or sampling_mode),
                            target_sampling_fps=eff_cfg.get("target_sampling_fps"),
                            sample_interval=int(eff_cfg.get("sample_interval") or eff_interval),
                            is_finalized=False,
                            model_statuses=model_statuses,
                            performance_metrics=live_perf_metrics,
                        )
                    with profiler.measure("database_operations_s"):
                        repo.save_export_artifact(
                            self.db,
                            run.id,
                            "annotated_video",
                            Path(ann_meta["file_path"]),
                            int(ann_meta.get("sampled_frame_count") or total_frames_processed),
                            metadata=ann_meta,
                        )
                    state["annotated_video_meta"] = ann_meta
                    state["exports"]["annotated_video"] = ann_meta["file_path"]
                    live_inference_store.update_summary(
                        run.id,
                        annotated_video_available=True,
                        annotated_segments_count=ann_meta.get("segments_count"),
                        partial_video_available=True,
                        is_finalized=False,
                        model_statuses=model_statuses,
                        classification_metrics=tc_stats,
                        reports_dir=reports_dir,
                    )
                except Exception as vid_exc:
                    logger.warning("Post-recovery annotated video reconstruction failed: %s", vid_exc)

            registry.mark_inference_verified("pole_detector")
            if live_classifier is not None and tc_stats.get("electrical_invocations", 0) > 0:
                registry.mark_inference_verified("pole_classifier")
            if live_material_adapter is not None and tc_stats.get("material_invocations", 0) > 0:
                registry.mark_inference_verified("pole_material")
            det_elapsed = max(1e-3, time.monotonic() - t_det_start)
            measured_fps = round(total_frames_processed / det_elapsed, 3)

            if total_frames_processed > 0 and total_frames_failed >= total_frames_processed:
                raise RuntimeError(f"Detection failed on all {total_frames_processed} sampled frames.")

            adaptive_summary: dict[str, Any] | None = None
            if recovery_enabled:
                b_limit = rec_agg["recovery_budget_limit"]
                b_used = rec_agg["additional_processed_frames"]
                adaptive_summary = {
                    "enabled": True,
                    "profile": adaptive_cfg.get("profile"),
                    "primary_fps": adaptive_cfg.get("primary_fps"),
                    "recovery_fps": adaptive_cfg.get("recovery_fps"),
                    "primary_sampled_frames": rec_agg["primary_sampled_frames"],
                    "recovery_candidate_frames": rec_agg["recovery_candidate_frames"],
                    "additional_processed_frames": b_used,
                    "recovery_trigger_distribution": rec_agg["recovery_trigger_distribution"],
                    "recovery_budget_limit": b_limit,
                    "recovery_budget_utilization": round(b_used / float(b_limit), 4) if b_limit > 0 else 0.0,
                    "additional_detections_discovered": rec_agg["additional_detections_discovered"],
                    "recovery_frames_with_detections": rec_agg["recovery_frames_with_detections"],
                    "recovery_frames_without_detections": rec_agg["recovery_frames_without_detections"],
                    "previously_processed_frames_skipped": rec_agg["previously_processed_frames_skipped"],
                    "failed_and_retried_frames": rec_agg["failed_and_retried_frames"],
                    "primary_inference_duration_s": round(primary_inference_s, 4),
                    "recovery_inference_duration_s": round(recovery_inference_s, 4),
                    "total_processing_overhead_s": round(recovery_wall_s, 4),
                    "note": (
                        "Additional detections discovered during recovery are raw frame-level detections, "
                        "not unique physical poles; recall improvement requires manually verified ground truth."
                    ),
                }

            secondary_summary: dict[str, Any] | None = None
            if secondary_enabled:
                sec_calls_used_total = sec_agg["high_res_inference_calls"] + sec_agg["tiled_inference_calls"]
                f_lim = sec_agg["frame_budget_limit"]
                c_lim = sec_agg["model_call_budget_limit"]
                secondary_summary = {
                    "enabled": True,
                    "high_res_recovery_enabled": bool(secondary_cfg.get("high_res_recovery_enabled")),
                    "tiled_inference_enabled": bool(secondary_cfg.get("tiled_inference_enabled")),
                    "secondary_high_res_imgsz": secondary_cfg.get("secondary_high_res_imgsz"),
                    "tile_geometry": {
                        "tile_width": secondary_cfg.get("tile_width"),
                        "tile_height": secondary_cfg.get("tile_height"),
                        "tile_overlap_x": secondary_cfg.get("tile_overlap_x"),
                        "tile_overlap_y": secondary_cfg.get("tile_overlap_y"),
                    },
                    "standard_inference_calls": standard_inference_calls,
                    "high_res_inference_calls": sec_agg["high_res_inference_calls"],
                    "tiled_inference_calls": sec_agg["tiled_inference_calls"],
                    "total_model_calls": standard_inference_calls + sec_calls_used_total,
                    "selected_secondary_frames": sec_agg["selected_secondary_frames"],
                    "tiles_generated": sec_agg["tiles_generated"],
                    "tiles_processed": sec_agg["tiles_processed"],
                    "additional_raw_detections": sec_agg["additional_raw_detections"],
                    "reconciled_detection_count": len(all_detection_dicts),
                    "suppressed_duplicate_predictions": sec_agg["suppressed_duplicate_predictions"],
                    "ambiguous_candidate_count": sec_agg["ambiguous_candidate_count"],
                    "tile_boundary_truncation_count": sec_agg["tile_boundary_truncation_count"],
                    "secondary_inference_duration_s": round(secondary_inference_s, 4),
                    "frame_budget_limit": f_lim,
                    "frame_budget_utilization": round(sec_agg["selected_secondary_frames"] / float(f_lim), 4) if f_lim > 0 else 0.0,
                    "model_call_budget_limit": c_lim,
                    "model_call_budget_utilization": round(sec_calls_used_total / float(c_lim), 4) if c_lim > 0 else 0.0,
                    "total_processing_overhead_s": round(secondary_wall_s, 4),
                    "exploration_frames_selected": sec_agg["exploration_frames_selected"],
                    "trigger_distribution": sec_agg["trigger_distribution"],
                    "note": (
                        "Additional raw detections and reconciled frame-level detections are NOT unique physical poles; "
                        "physical recall improvement requires manually verified ground truth."
                    ),
                }

            total_source_frames_all = sum(int(s.get("total_frames") or 0) for s in sessions_list)
            low_conf_support_total = sum(int(d.get("low_conf_support_used_count") or 0) for d in all_session_track_diags)
            filtering_override = {
                "low_confidence_observations_used_for_track_support": low_conf_support_total,
                "effective_inference_threshold": detector_engine.inference_conf_threshold,
                "effective_acceptance_threshold": eff_accept_thresh,
                "effective_strong_candidate_threshold": eff_strong_thresh,
                "effective_collection_threshold": eff_collect_thresh,
                "effective_filtering_mode": eff_cfg.get("detection_filtering_mode") or "two_stage_collect",
                "inference_strategy": (
                    "Strategy B: Two-Stage Collection"
                    if (eff_cfg.get("detection_filtering_mode") or "two_stage_collect") == "two_stage_collect"
                    else "Strategy A: Strict Inference"
                ),
                "sub_acceptance_candidates_available_from_primary": (eff_cfg.get("detection_filtering_mode") or "two_stage_collect") == "two_stage_collect",
                "effective_track_support_threshold": eff_support_thresh,
                "allow_low_confidence_new_tracks": bool(eff_cfg.get("tracker_allow_low_confidence_new_tracks")),
            }
            cov_report = build_detection_coverage_report(
                sampled_frames=all_sampled_frames,
                detections=all_detection_dicts,
                total_source_frames=total_source_frames_all,
                effective_config=det_cfg_val["effective_config"],
                unsupported_options=eff_cfg["unsupported_detection_options"],
                rejected_candidates=all_rejected_candidates,
                total_wall_seconds=det_elapsed,
                total_inference_seconds=total_inference_s,
                adaptive_recovery_summary=adaptive_summary,
                secondary_inference_summary=secondary_summary,
                filtering_summary=filtering_override,
            )
            cov_path = save_detection_coverage_report(
                cov_report, detections_dir / "detection_coverage_report.json"
            )
            state["detection_coverage_report"] = cov_report
            filt_sum = cov_report["observed_measurements"]["filtering_summary"]
            det_stage_warnings.extend(cov_report.get("potential_coverage_risks") or [])

            flat_tracks = [tr for tr_list in all_tracks.values() for tr in tr_list]
            track_quality_rep = build_tracking_quality_report(
                flat_tracks,
                session_diagnostics=all_session_track_diags,
                processing_duration_s=profiler.get_total_seconds("tracking_s"),
            )
            track_quality_path = save_tracking_quality_report(
                track_quality_rep, tracks_dir / "tracking_quality_report.json"
            )
            state["tracking_quality_report"] = track_quality_rep
            det_stage_warnings.extend(
                track_quality_rep.get("diagnostics", {}).get("potential_fragmentation_risks") or []
            )

            state["session_tracks"] = all_tracks
            out_refs = {
                "tracks_dir": str(tracks_dir),
                "tracking_quality_report": str(track_quality_path),
                "detections_dir": str(detections_dir),
                "detection_coverage_report": str(cov_path),
            }
            if ann_meta:
                out_refs["annotated_video"] = ann_meta["file_path"]
            return (
                {
                    "sample_interval": eff_interval,
                    "sampling_mode": sampling_mode,
                    "target_sampling_fps": target_sampling_fps,
                    "detection_runtime": active_rt,
                    "detection_image_size": eff_imgsz,
                    "crop_padding": eff_cfg["crop_padding"],
                    "effective_detection_config": det_cfg_val["effective_config"],
                },
                out_refs,
                {
                    "frames_processed": total_frames_processed,
                    "frames_failed": total_frames_failed,
                    "estimated_sampled_frames": total_expected_all,
                    "raw_detector_predictions": filt_sum["raw_detector_predictions"],
                    "accepted_detections": filt_sum["accepted_detections"],
                    "filtered_low_confidence_detections": filt_sum["filtered_low_confidence_detections"],
                    "invalid_bounding_boxes": filt_sum["invalid_bounding_boxes"],
                    "unsupported_detector_classes": filt_sum["unsupported_detector_classes"],
                    "low_confidence_track_support_count": filt_sum["low_confidence_observations_used_for_track_support"],
                    "total_detections": total_detections,
                    "selected_crops": selected_crops,
                    "total_tracks": sum(len(v) for v in all_tracks.values()),
                    "measured_fps": measured_fps,
                    "source_video_fps": source_video_fps,
                    "duration_seconds": round(det_elapsed, 3),
                    "annotated_video_available": bool(ann_meta),
                    "annotated_video_encoding_s": round(
                        profiler.get_total_seconds("annotated_video_generation_s"), 3
                    ),
                    "live_track_classification_metrics": tc_stats,
                    "detection_invocations": det_invocations,
                },
                list(dict.fromkeys(det_stage_warnings)),
            )

        if stage_name == "asset_association_and_views":
            eff_cfg = state["effective_config"]
            session_assets: dict[str, list[dict]] = {}
            warns: list[str] = []
            asset_offset = 0
            crop_pad = eff_cfg["crop_padding"]

            tracklet_cfg = resolve_tracklet_association_config(
                enabled=eff_cfg.get("tracklet_association_enabled"),
                cross_clip_enabled=eff_cfg.get("tracklet_cross_clip_enabled"),
                within_clip_max_gap_seconds=eff_cfg.get("tracklet_within_clip_max_gap_seconds"),
                cross_clip_max_gap_seconds=eff_cfg.get("tracklet_cross_clip_max_gap_seconds"),
                min_evidence_factors=eff_cfg.get("tracklet_min_evidence_factors"),
                auto_accept_threshold=eff_cfg.get("tracklet_auto_accept_threshold"),
                ambiguity_margin=eff_cfg.get("tracklet_ambiguity_margin"),
                use_appearance_descriptor=eff_cfg.get("tracklet_use_appearance_descriptor"),
                spatial_limit_meters=eff_cfg.get("cross_clip_spatial_threshold_meters"),
            )
            eff_cfg["tracklet_association_config"] = tracklet_cfg
            eff_accept_thresh_assoc = float(
                eff_cfg.get("detection_confidence_threshold") or settings.detection_confidence_threshold
            )
            grouping_cfg = resolve_asset_grouping_config(
                conflict_safe_enabled=eff_cfg.get("conflict_safe_asset_grouping_enabled"),
                auto_merge_enabled=eff_cfg.get("asset_grouping_auto_merge_enabled"),
                min_meaningful_evidence=eff_cfg.get("asset_grouping_min_meaningful_evidence"),
                auto_merge_threshold=eff_cfg.get("asset_grouping_auto_merge_threshold"),
                ambiguity_margin=eff_cfg.get("asset_grouping_ambiguity_margin"),
                retain_unconfirmed=eff_cfg.get("asset_grouping_retain_unconfirmed"),
                cross_clip_max_gap_seconds=eff_cfg.get("cross_clip_max_gap_seconds"),
                acceptance_threshold=eff_accept_thresh_assoc,
                strong_threshold=float(eff_cfg.get("detection_strong_confidence_threshold") or 0.70),
            )
            eff_cfg["asset_grouping_config"] = grouping_cfg
            full_view_cfg = resolve_full_view_selection_config(eff_cfg)
            eff_cfg["full_view_selection_config"] = full_view_cfg
            top_view_cfg = resolve_top_view_selection_config(eff_cfg)
            eff_cfg["top_view_selection_config"] = top_view_cfg
            fv_frame_cache = BoundedFrameCache(max_entries=16)
            full_view_outcomes: list[dict[str, Any]] = []
            top_view_outcomes: list[dict[str, Any]] = []
            t_full_view_s = 0.0
            t_top_view_s = 0.0

            merge_reports_map = state.get("merge_reports") or {}
            all_tracklets_agg: list[Any] = []
            all_candidates_agg: list[Any] = []
            all_grouped_assets_flat: list[Any] = []
            all_grouping_decisions: list[dict[str, Any]] = []
            track_to_asset_agg: dict[str, str] = {}
            obs_to_asset_agg: dict[str, str] = {}
            grp_sums: dict[str, int] = {
                "total_tracks": 0,
                "retained_tracks": 0,
                "accepted_group_merges": 0,
                "rejected_group_merges": 0,
                "hard_identity_conflicts": 0,
                "transitive_conflicts_prevented": 0,
                "cross_clip_used": 0,
                "unassigned_observations": 0,
                "duplicate_observation_assignments": 0,
            }
            grp_dur_s = 0.0
            t_assoc_total_s = 0.0

            for sid, tracks in state["session_tracks"].items():
                clip_gaps_ms: dict[tuple[int, int], float] = {}
                m_rep_s = merge_reports_map.get(sid) or {}
                clip_offs = m_rep_s.get("clip_offsets") or []
                for c_prev, c_next in zip(clip_offs, clip_offs[1:]):
                    prev_ci = int(c_prev["clip_index"])
                    next_ci = int(c_next["clip_index"])
                    gap_val = c_next.get("recording_gap_from_previous_clip_ms")
                    if gap_val is not None:
                        clip_gaps_ms[(prev_ci, next_ci)] = float(gap_val)

                sess_continuity = {sid: {"clip_gaps_ms": clip_gaps_ms}} if clip_gaps_ms else None
                sess_tracklet_res = associate_tracklets(
                    tracks,
                    config=tracklet_cfg,
                    session_continuity=sess_continuity,
                )
                all_tracklets_agg.extend(sess_tracklet_res.get("tracklets") or [])
                all_candidates_agg.extend(sess_tracklet_res.get("candidates") or [])
                t_assoc_total_s += float(
                    sess_tracklet_res["report"]["summary"].get("processing_duration_s") or 0.0
                )

                sess_grp_res = group_physical_pole_assets(
                    tracks,
                    config=grouping_cfg,
                    tracklet_association_result=sess_tracklet_res,
                )
                assets_raw = sess_grp_res["assets"]
                assets: list[Any] = []
                for cand_a in assets_raw:
                    if (
                        int(getattr(cand_a, "accepted_observation_count", 0)) >= 1
                        and float(getattr(cand_a, "max_detection_confidence", 0.0)) >= eff_accept_thresh_assoc
                    ):
                        assets.append(cand_a)
                    else:
                        warns.append(
                            f"Filtered sub-threshold track group {getattr(cand_a, 'supporting_track_ids', [])}: "
                            f"max_det_conf={getattr(cand_a, 'max_detection_confidence', 0.0):.3f} < {eff_accept_thresh_assoc:.2f}"
                        )
                grp_rep_s = sess_grp_res["report"]["summary"]
                grp_sums["total_tracks"] += int(grp_rep_s["total_finalized_tracks"])
                grp_sums["retained_tracks"] += int(grp_rep_s["total_tracklets"])
                grp_sums["accepted_group_merges"] += int(grp_rep_s["accepted_group_merges"])
                grp_sums["rejected_group_merges"] += int(grp_rep_s["rejected_group_merges"])
                grp_sums["hard_identity_conflicts"] += int(grp_rep_s["hard_identity_conflicts"])
                grp_sums["transitive_conflicts_prevented"] += int(grp_rep_s["transitive_conflicts_prevented"])
                grp_sums["cross_clip_used"] += int(grp_rep_s["cross_clip_associations_used"])
                grp_sums["unassigned_observations"] += int(grp_rep_s["unassigned_observations"])
                grp_sums["duplicate_observation_assignments"] += int(grp_rep_s["duplicate_observation_assignments"])
                grp_dur_s += float(grp_rep_s.get("processing_duration_s") or 0.0)
                all_grouping_decisions.extend(sess_grp_res.get("grouping_decisions") or [])
                for tk, aid in (sess_grp_res.get("track_to_asset") or {}).items():
                    track_to_asset_agg[f"{sid}:{tk}"] = aid
                obs_to_asset_agg.update(sess_grp_res.get("observation_to_asset") or {})

                # Ensure globally unique survey-local asset codes across sessions in the same survey run
                for a in assets:
                    asset_offset += 1
                    a.asset_id = f"POLE-{asset_offset:04d}"
                all_grouped_assets_flat.extend(assets)

                bundles: list[dict] = []
                for asset in assets:
                    t_tv0 = time.perf_counter()
                    top_view, top_obs, tv_outcome = select_best_top_view_with_report(
                        asset,
                        config=top_view_cfg,
                        min_suitability_score=state["effective_config"]["top_view_min_suitability_score"],
                        frame_cache=fv_frame_cache,
                        require_synchronized_telemetry=True,
                        require_source_image=True,
                    )
                    t_top_view_s += max(0.0, time.perf_counter() - t_tv0)
                    top_view_outcomes.append(tv_outcome)
                    t_fv0 = time.perf_counter()
                    cls_view, cls_obs, fv_outcome = select_best_classification_view_with_report(
                        asset,
                        config=full_view_cfg,
                        frame_cache=fv_frame_cache,
                    )
                    t_full_view_s += max(0.0, time.perf_counter() - t_fv0)
                    full_view_outcomes.append(fv_outcome)
                    mat_view, mat_obs = select_best_material_view(asset)
                    materialize_asset_views(
                        asset,
                        top_view,
                        top_obs,
                        cls_view,
                        cls_obs,
                        assets_dir,
                        material_view=mat_view,
                        material_obs=mat_obs,
                        crop_padding=float(full_view_cfg["crop_padding"]),
                        frame_cache=fv_frame_cache,
                    )
                    sel_obs_conf = float(cls_obs.detection_confidence) if cls_obs is not None else None
                    asset.selected_image_detection_confidence = sel_obs_conf
                    acc_metrics_blk = {
                        "acceptance_threshold": round(eff_accept_thresh_assoc, 4),
                        "strong_candidate_threshold": round(float(eff_cfg.get("detection_strong_confidence_threshold") or 0.70), 4),
                        "confidence_tier": asset.confidence_tier,
                        "track_init_confidence": round(float(asset.track_init_confidence), 4),
                        "max_detection_confidence": round(float(asset.max_detection_confidence), 4),
                        "median_detection_confidence": round(float(asset.median_detection_confidence), 4),
                        "mean_detection_confidence": round(float(asset.mean_detection_confidence), 4),
                        "selected_image_detection_confidence": (
                            round(sel_obs_conf, 4) if sel_obs_conf is not None else None
                        ),
                        "supporting_observation_count": int(asset.supporting_observation_count),
                        "accepted_observation_count": int(asset.accepted_observation_count),
                        "strong_observation_count": int(asset.strong_observation_count),
                        "moderate_observation_count": int(asset.moderate_observation_count),
                        "weak_observation_count": int(asset.weak_observation_count),
                        "acceptance_reason": asset.acceptance_reason,
                        "association_outcome": asset.association_outcome,
                    }
                    if isinstance(cls_view.evidence, dict):
                        cls_view.evidence["acceptance_metrics"] = acc_metrics_blk
                    ev_json_path = assets_dir / asset.asset_id / "evidence.json"
                    if ev_json_path.is_file():
                        try:
                            ev_data = json.loads(ev_json_path.read_text(encoding="utf-8"))
                            ev_data["acceptance_metrics"] = acc_metrics_blk
                            ev_json_path.write_text(json.dumps(ev_data, indent=2), encoding="utf-8")
                        except Exception:
                            pass
                    if asset.review_required:
                        warns.extend(asset.review_reasons)
                    if top_view.requires_review and top_view.review_reason:
                        warns.append(f"{asset.asset_id}: {top_view.review_reason}")
                    if cls_view.requires_review and cls_view.review_reason:
                        warns.append(f"{asset.asset_id}: {cls_view.review_reason}")
                    bundles.append(
                        {
                            "asset": asset,
                            "top_view": top_view,
                            "cls_view": cls_view,
                            "mat_view": mat_view,
                        }
                    )
                session_assets[sid] = bundles

            agg_tracklet_report = build_tracklet_association_report(
                tracklets=all_tracklets_agg,
                candidates=all_candidates_agg,
                enabled=bool(tracklet_cfg["enabled"]),
                processing_duration_s=t_assoc_total_s,
                cross_clip_enabled=bool(tracklet_cfg["cross_clip_enabled"]),
            )
            tracklet_artifacts = save_tracklet_association_artifacts(
                {"candidates": all_candidates_agg, "report": agg_tracklet_report},
                tracks_dir,
            )
            state["tracklet_association_report"] = agg_tracklet_report

            raw_det_cnt = (
                (state.get("detection_coverage_report") or {})
                .get("observed_measurements", {})
                .get("total_raw_detections")
            )
            agg_grouping_report = build_physical_asset_grouping_report(
                assets=all_grouped_assets_flat,
                total_tracks=grp_sums["total_tracks"],
                retained_tracks=grp_sums["retained_tracks"],
                raw_detections_count=(
                    int(raw_det_cnt)
                    if raw_det_cnt is not None
                    else sum(len(a.observations) for a in all_grouped_assets_flat)
                ),
                accepted_group_merges=grp_sums["accepted_group_merges"],
                rejected_group_merges=grp_sums["rejected_group_merges"],
                hard_identity_conflicts=grp_sums["hard_identity_conflicts"],
                transitive_conflicts_prevented=grp_sums["transitive_conflicts_prevented"],
                cross_clip_used=grp_sums["cross_clip_used"],
                unassigned_observations=grp_sums["unassigned_observations"],
                duplicate_observation_assignments=grp_sums["duplicate_observation_assignments"],
                processing_duration_s=grp_dur_s,
            )
            grouping_artifacts = save_physical_asset_grouping_artifacts(
                {
                    "report": agg_grouping_report,
                    "grouping_decisions": all_grouping_decisions,
                    "track_to_asset": track_to_asset_agg,
                    "observation_to_asset": obs_to_asset_agg,
                },
                assets_dir,
            )
            state["physical_asset_grouping_report"] = agg_grouping_report

            full_view_report = build_full_view_selection_report(
                full_view_outcomes,
                config=full_view_cfg,
                processing_duration_s=t_full_view_s,
            )
            full_view_artifacts = save_full_view_selection_artifacts(
                full_view_outcomes,
                full_view_report,
                assets_dir,
            )
            state["full_view_selection_report"] = full_view_report

            top_view_report = build_top_view_selection_report(
                top_view_outcomes,
                config=top_view_cfg,
                processing_duration_s=t_top_view_s,
            )
            top_view_artifacts = save_top_view_selection_artifacts(
                top_view_outcomes,
                top_view_report,
                assets_dir,
            )
            state["top_view_selection_report"] = top_view_report

            live_inference_store.update_summary(
                run.id,
                stage="asset_association_and_views",
                estimated_assets=asset_offset,
                reports_dir=state.get("reports_dir"),
            )
            state["session_assets"] = session_assets
            return (
                {
                    "sessions": list(session_assets.keys()),
                    "tracklet_association_enabled": bool(tracklet_cfg["enabled"]),
                    "conflict_safe_asset_grouping_enabled": True,
                    "full_view_min_quality_score": full_view_cfg["min_quality_score"],
                    "top_view_min_suitability_score": top_view_cfg["min_suitability_score"],
                },
                {
                    "assets_dir": str(assets_dir),
                    "tracklet_association_report": str(tracklet_artifacts["report_path"]),
                    "tracklet_candidates": str(tracklet_artifacts["candidates_path"]),
                    "physical_asset_grouping_report": str(grouping_artifacts["report_path"]),
                    "asset_grouping_decisions": str(grouping_artifacts["decisions_path"]),
                    "track_and_observation_asset_map": str(grouping_artifacts["mapping_path"]),
                    "full_view_selection_report": str(full_view_artifacts["full_view_selection_report_json"]),
                    "full_view_candidates": str(full_view_artifacts["full_view_candidates_jsonl"]),
                    "top_view_selection_report": str(top_view_artifacts["top_view_selection_report_json"]),
                    "top_view_candidates": str(top_view_artifacts["top_view_candidates_jsonl"]),
                },
                {
                    "physical_assets": asset_offset,
                    "resolved_assets": agg_grouping_report["summary"]["resolved_asset_count"],
                    "unresolved_candidates": agg_grouping_report["summary"]["unresolved_candidate_count"],
                    "tracklet_candidates": len(all_candidates_agg),
                    "tracklets_accepted_links": agg_tracklet_report["summary"]["accepted_associations"],
                    "full_view_review_required": full_view_report["summary"]["requires_full_view_review_count"],
                    "full_view_fallback_count": full_view_report["summary"]["fallback_selected_count"],
                    "top_view_selected_count": top_view_report["summary"]["assets_with_selected_top_view"],
                    "top_view_review_required": top_view_report["summary"]["assets_requiring_top_view_review"],
                    "top_view_fallback_count": top_view_report["summary"]["assets_with_fallback_evidence_only"],
                },
                warns,
            )

        if stage_name == "geolocation_and_classification":
            profiler = state["profiler"]
            eff_cfg = state["effective_config"]
            run_mode = state.get("mode", "full")
            detector = registry.get_detector()
            classifier = registry.get_classifier() if run_mode != "detect_only" else None
            opt_adapters = (
                registry.get_optional_attribute_adapters()
                if (run_mode != "detect_only" and eff_cfg["enable_optional_attributes"])
                else []
            )
            opt_specs = [
                s for s in (registry.config.models.values() if registry.config else [])
                if s.task == "attribute"
            ]
            network_type = state["survey_context"]["workspace"].network_type

            persisted_bundles: list[dict] = []
            pending_saves: list[dict[str, Any]] = []
            warns: list[str] = []
            t_geo_total_s = 0.0
            merge_reports_map = state.get("merge_reports") or {}
            assets_dir = Path(state.get("assets_dir") or (self.processed_root / run.id / "assets"))
            enh_cfg = resolve_enhancement_config(eff_cfg)
            eff_cfg["image_enhancement_config"] = enh_cfg
            cls_cfg = resolve_classification_config(eff_cfg)
            eff_cfg["pole_classification_config"] = cls_cfg
            enh_frame_cache = BoundedFrameCache(max_entries=16)
            enhancement_outcomes: list[dict[str, Any]] = []

            for sid, bundles in state["session_assets"].items():
                telemetry_path = Path(state["master_srt_reports"][sid]["master_telemetry_path"])
                telemetry_records = [
                    json.loads(line)
                    for line in telemetry_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]

                clip_gaps_ms: dict[tuple[int, int], float] = {}
                m_rep_s = merge_reports_map.get(sid) or {}
                clip_offs = m_rep_s.get("clip_offsets") or []
                for c_prev, c_next in zip(clip_offs, clip_offs[1:]):
                    prev_ci = int(c_prev["clip_index"])
                    next_ci = int(c_next["clip_index"])
                    gap_val = c_next.get("recording_gap_from_previous_clip_ms")
                    if gap_val is not None:
                        clip_gaps_ms[(min(prev_ci, next_ci), max(prev_ci, next_ci))] = float(gap_val)

                frame_pole_counts: dict[int, int] = {}
                for b in bundles:
                    for obs in b["asset"].observations:
                        frame_pole_counts[obs.frame_index] = frame_pole_counts.get(obs.frame_index, 0) + 1

                db_sess = state["session_db_records"].get(sid)
                for b in bundles:
                    if repo.is_job_cancel_requested(self.db, job.id):
                        raise PipelineCancelledError("Cancelled during geolocation and enhancement.")
                    asset = b["asset"]
                    top_view = b["top_view"]
                    cls_view = b["cls_view"]
                    mat_view = b.get("mat_view")

                    t_g0 = time.perf_counter()
                    with profiler.measure("geolocation_s"):
                        geo_res = estimate_pole_geolocation(
                            asset=asset,
                            top_view=top_view,
                            telemetry_records=telemetry_records,
                            frame_pole_counts=frame_pole_counts,
                            neighbourhood_size=eff_cfg["gps_neighbourhood_frames"],
                            cluster_radius_meters=eff_cfg["gps_cluster_radius_meters"],
                            jump_threshold_meters=eff_cfg.get("gps_jump_threshold_meters"),
                            validated_clip_gaps_ms=clip_gaps_ms or None,
                        )
                    t_geo_total_s += max(0.0, time.perf_counter() - t_g0)

                    # Preserve unenhanced full_view path for optional material classification (Phase 6 Section 12)
                    orig_full_path = str(assets_dir / asset.asset_id / "full_view.jpg")
                    orig_cls_path_snapshot = cls_view.image_path
                    enh_outcome = process_asset_image_enhancement(
                        asset=asset,
                        classification_view=cls_view,
                        assets_root=assets_dir,
                        config=enh_cfg,
                        frame_cache=enh_frame_cache,
                    )
                    enhancement_outcomes.append(enh_outcome)

                    if enh_outcome.get("enabled"):
                        if isinstance(cls_view.evidence, dict):
                            cls_view.evidence["image_enhancement"] = {
                                "outcome": enh_outcome.get("outcome"),
                                "profile": enh_outcome.get("profile"),
                                "applied_for_classification": enh_outcome.get("applied_for_classification"),
                                "classification_input_path": enh_outcome.get("classification_input_path"),
                                "enhanced_image_path": enh_outcome.get("enhanced_image_path"),
                                "degradation_categories": (enh_outcome.get("original_assessment") or {}).get("categories"),
                                "applied_operations": [op["name"] for op in (enh_outcome.get("applied_operations") or [])],
                                "requires_image_quality_review": enh_outcome.get("requires_image_quality_review"),
                            }
                        if enh_outcome.get("requires_image_quality_review") and not cls_view.requires_review:
                            cls_view.requires_review = True
                            cls_view.review_reason = enh_outcome.get("review_reason")
                        ev_file = assets_dir / asset.asset_id / "evidence.json"
                        if ev_file.is_file():
                            try:
                                ev_payload = json.loads(ev_file.read_text(encoding="utf-8"))
                                ev_payload["image_enhancement"] = {
                                    "outcome": enh_outcome.get("outcome"),
                                    "profile": enh_outcome.get("profile"),
                                    "classification_input_policy": enh_outcome.get("classification_input_policy"),
                                    "applied_for_classification": enh_outcome.get("applied_for_classification"),
                                    "original_image_path": enh_outcome.get("original_image_path"),
                                    "classification_input_path": enh_outcome.get("classification_input_path"),
                                    "enhanced_image_path": enh_outcome.get("enhanced_image_path"),
                                    "recommended_alternative": enh_outcome.get("recommended_alternative"),
                                }
                                ev_file.write_text(json.dumps(ev_payload, indent=2), encoding="utf-8")
                            except Exception:
                                pass

                    if classifier is not None:
                        with profiler.measure("electrical_classification_s"):
                            cls_res = classify_physical_pole(
                                asset=asset,
                                classification_view=cls_view,
                                classifier_adapter=classifier,
                                top_view=top_view,
                                network_type=network_type,
                                min_confidence=eff_cfg["classification_confidence_threshold"],
                                classification_config=cls_cfg,
                                enhancement_config=enh_cfg,
                                frame_cache=enh_frame_cache,
                                cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                            )
                            # In benchmark_original_and_enhanced policy, also evaluate accepted enhanced crop without overriding primary
                            if (
                                enh_cfg["enabled"]
                                and enh_cfg["classification_input_policy"] == "benchmark_original_and_enhanced"
                                and enh_outcome.get("outcome") == "enhancement_accepted"
                                and enh_outcome.get("enhanced_image_path")
                            ):
                                from copy import copy as _shallow_copy

                                enh_view_probe = _shallow_copy(cls_view)
                                enh_view_probe.image_path = enh_outcome["enhanced_image_path"]
                                enh_probe_res = classify_physical_pole(
                                    asset=asset,
                                    classification_view=enh_view_probe,
                                    classifier_adapter=classifier,
                                    top_view=top_view,
                                    network_type=network_type,
                                    min_confidence=eff_cfg["classification_confidence_threshold"],
                                )
                                enh_outcome["paired_classification_probe"] = {
                                    "original_class": cls_res.predicted_class,
                                    "original_confidence": cls_res.classification_confidence,
                                    "enhanced_class": enh_probe_res.predicted_class,
                                    "enhanced_confidence": enh_probe_res.classification_confidence,
                                }
                        with profiler.measure("material_classification_s"):
                            # Material classifier MUST receive unenhanced original crop unless validated
                            mat_input_view = mat_view
                            if mat_input_view is None:
                                from copy import copy as _shallow_copy

                                mat_input_view = _shallow_copy(cls_view)
                                mat_input_view.image_path = (
                                    orig_full_path if Path(orig_full_path).is_file() else orig_cls_path_snapshot
                                )
                            attr_results = infer_optional_attributes(
                                classification_view=mat_input_view,
                                available_adapters=opt_adapters,
                                configured_attribute_specs=opt_specs,
                            )
                    else:
                        cls_res = AssetClassificationResult(
                            asset_id=asset.asset_id,
                            predicted_class=None,
                            classification_confidence=None,
                            probabilities={},
                            model_name="pole_classifier",
                            model_version="skipped_detect_only",
                            used_top_region=False,
                            observations_used=0,
                            network_type_context=network_type,
                            contextual_mismatch=False,
                            review_required=True,
                            review_reason="Detection-only mode; electrical classification skipped.",
                        )
                        attr_results = []

                    pending_saves.append(
                        {
                            "db_sess": db_sess,
                            "asset": asset,
                            "top_view": top_view,
                            "cls_view": cls_view,
                            "geo_res": geo_res,
                            "cls_res": cls_res,
                            "attr_results": attr_results,
                        }
                    )

            verif_cfg = resolve_candidate_verification_config(eff_cfg)
            susp_high_conf_cnt = 0
            eff_accept_thresh_cls = float(eff_cfg.get("detection_confidence_threshold") or settings.detection_confidence_threshold)
            if eff_cfg.get("candidate_verification_enabled", True):
                for item in pending_saves:
                    asset = item["asset"]
                    cls_view = item["cls_view"]
                    cls_res = item["cls_res"]
                    cls_info = {
                        "predicted_class": cls_res.predicted_class,
                        "classification_confidence": cls_res.classification_confidence,
                        "probabilities": cls_res.probabilities,
                    }
                    verif = verify_physical_pole_candidate(
                        asset,
                        crop_image_path=cls_view.image_path,
                        classification_info=cls_info,
                        config=verif_cfg,
                    )
                    if isinstance(cls_view.evidence, dict):
                        cls_view.evidence["candidate_verification"] = verif.to_dict()
                    if verif.review_required:
                        asset.review_required = True
                        for r_msg in verif.review_reasons or []:
                            if r_msg not in asset.review_reasons:
                                asset.review_reasons.append(r_msg)
                    max_det_c = max((float(o.detection_confidence) for o in asset.observations), default=0.0)
                    if verif.verification_status == "suspected_false_positive" and max_det_c >= eff_accept_thresh_cls:
                        susp_high_conf_cnt += 1
            if state.get("detection_coverage_report"):
                fs_blk = state["detection_coverage_report"].get("observed_measurements", {}).get("filtering_summary")
                if isinstance(fs_blk, dict):
                    fs_blk["suspicious_high_confidence_candidates"] = susp_high_conf_cnt
                    fs_blk["final_physical_asset_candidates"] = len(pending_saves)
                cov_rep_path = Path(self.processed_root) / run.id / "detections" / "detection_coverage_report.json"
                if cov_rep_path.parent.is_dir():
                    save_detection_coverage_report(state["detection_coverage_report"], cov_rep_path)

            all_geo_results = [item["geo_res"] for item in pending_saves]
            conflict_report = detect_coordinate_conflicts(
                all_geo_results,
                conflict_distance_meters=eff_cfg.get("gps_conflict_distance_meters"),
            )
            apply_coordinate_conflicts_to_results(all_geo_results, conflict_report)

            geo_report = build_geolocation_selection_report(
                all_geo_results,
                conflict_report,
                effective_config=eff_cfg,
                processing_duration_s=t_geo_total_s,
            )
            geo_artifacts = save_geolocation_artifacts(
                all_geo_results,
                conflict_report,
                geo_report,
                assets_dir,
            )
            state["geolocation_selection_report"] = geo_report
            state["coordinate_conflicts_report"] = conflict_report

            enh_report = build_image_enhancement_report(enhancement_outcomes, config=enh_cfg)
            enh_artifacts = save_image_enhancement_artifacts(enhancement_outcomes, enh_report, assets_dir)
            state["image_enhancement_report"] = enh_report

            cls_report = build_classification_quality_report(
                pending_saves,
                classification_config=cls_cfg,
                material_model_available=any(a.spec.name == "pole_material" for a in opt_adapters),
            )
            cls_artifacts = save_classification_artifacts(pending_saves, cls_report, assets_dir)
            state["classification_quality_report"] = cls_report

            for item in pending_saves:
                asset = item["asset"]
                top_view = item["top_view"]
                cls_view = item["cls_view"]
                geo_res = item["geo_res"]
                cls_res = item["cls_res"]
                attr_results = item["attr_results"]
                db_sess = item["db_sess"]

                with profiler.measure("database_operations_s"):
                    pa = repo.save_physical_asset_bundle(
                        db=self.db,
                        survey_run_id=run.id,
                        session_db_id=db_sess.id if db_sess else None,
                        asset=asset,
                        top_view=top_view,
                        cls_view=cls_view,
                        geo_res=geo_res,
                        cls_res=cls_res,
                        attr_results=attr_results,
                        det_model_version=detector.spec.model_version,
                        commit=False,
                    )
                if pa.review_required and pa.review_reason:
                    warns.append(f"{pa.asset_code}: {pa.review_reason}")
                persisted_bundles.append(
                    {
                        "db_asset": pa,
                        "asset": asset,
                        "top_view": top_view,
                        "cls_view": cls_view,
                        "geo": geo_res,
                        "cls": cls_res,
                        "attrs": attr_results,
                    }
                )

            with profiler.measure("database_operations_s"):
                self.db.commit()

            if classifier is not None and persisted_bundles:
                registry.mark_inference_verified("pole_classifier")
            if opt_adapters and persisted_bundles:
                registry.mark_inference_verified("pole_material")
            live_inference_store.update_summary(
                run.id,
                stage="geolocation_and_classification",
                estimated_assets=len(persisted_bundles),
                reports_dir=state.get("reports_dir"),
            )
            state["asset_bundles"] = persisted_bundles
            return (
                {
                    "network_type": network_type,
                    "mode": run_mode,
                    "image_enhancement_profile": enh_cfg["profile"],
                    "classification_input_policy": enh_cfg["classification_input_policy"],
                    "classification_profile": cls_cfg["profile"],
                    "classification_fusion_method": cls_cfg["fusion_method"],
                },
                {
                    "physical_assets_persisted": len(persisted_bundles),
                    "geolocation_selection_report": geo_artifacts["geolocation_selection_report_json"],
                    "geolocation_candidates": geo_artifacts["geolocation_candidates_jsonl"],
                    "coordinate_conflicts": geo_artifacts["coordinate_conflicts_json"],
                    "image_enhancement_report": enh_artifacts["image_enhancement_report_json"],
                    "image_enhancement_decisions": enh_artifacts["image_enhancement_decisions_jsonl"],
                    "image_quality_summary": enh_artifacts["image_quality_summary_csv"],
                    "classification_quality_report": cls_artifacts["classification_quality_report_json"],
                    "classification_observation_predictions": cls_artifacts["classification_observation_predictions_jsonl"],
                    "classification_fusion_decisions": cls_artifacts["classification_fusion_decisions_jsonl"],
                    "classification_review_summary": cls_artifacts["classification_review_summary_csv"],
                },
                {
                    "assets_processed": len(persisted_bundles),
                    "final_physical_asset_candidates": len(persisted_bundles),
                    "suspicious_high_confidence_candidates": susp_high_conf_cnt,
                    "review_required_count": sum(1 for b in persisted_bundles if b["db_asset"].review_required),
                    "classified_count": sum(1 for b in persisted_bundles if b["db_asset"].predicted_class is not None),
                    "coordinate_conflicts_total": int(conflict_report["total_conflicts"]),
                    "supported_coordinate_estimates": geo_report["summary"]["assets_with_supported_coordinate_estimates"],
                    "enhancement_accepted_count": enh_report["summary"]["enhancement_accepted_count"],
                    "enhancement_rejected_count": enh_report["summary"]["enhancement_rejected_count"],
                    "multi_observation_classified_count": cls_report["summary"]["multi_observation_classification_count"],
                    "unsupported_class_review_count": cls_report["summary"]["unsupported_class_review_count"],
                },
                warns,
            )

        if stage_name == "export_inventory":
            profiler = state["profiler"]
            ctx = state["survey_context"]
            sub = ctx["substation"]
            feeder = ctx["feeder"]
            ws = ctx["workspace"]

            with profiler.measure("database_operations_s"):
                asset_rows = repo.build_asset_export_rows(self.db, run.id)
            state["asset_rows"] = asset_rows

            source_rows: list[dict[str, Any]] = []
            session_manifest = state.get("session_manifest") or {}
            for sess in session_manifest.get("sessions") or []:
                for clip in sess.get("clips") or []:
                    source_rows.append(
                        {
                            "session_id": sess["session_id"],
                            "pair_id": clip.get("pair_id"),
                            "filename": clip.get("filename"),
                            "video_path": clip.get("video_path"),
                            "srt_path": clip.get("srt_path"),
                            "recording_timestamp": clip.get("start_timestamp"),
                            "duration_seconds": clip.get("duration_seconds"),
                            "frame_count": clip.get("frame_count"),
                            "r_frame_rate": clip.get("r_frame_rate"),
                            "resolution": clip.get("resolution"),
                            "status": "processed",
                        }
                    )
            state["source_rows"] = source_rows

            model_avail = state.get("model_availability") or {}
            mat_info = (model_avail.get("models") or {}).get("pole_material") or {}
            mat_status = (
                "available"
                if mat_info.get("status") == "available" or mat_info.get("available")
                else ("missing_weights" if mat_info else "unavailable")
            )
            state["material_classification_status"] = mat_status
            if run_mode == "detect_only":
                state["export_completeness"] = "complete_detect_only"
            elif mat_status != "available":
                state["export_completeness"] = "incomplete_missing_material_model"
            else:
                state["export_completeness"] = "complete"

            processing_summary = {
                "survey_run_id": run.id,
                "survey_name": run.name,
                "substation": sub.name,
                "feeder": feeder.name,
                "network_type": ws.network_type,
                "mode": run_mode,
                "export_completeness": state["export_completeness"],
                "material_classification_status": mat_status,
                "total_assets": len(asset_rows),
                "review_required_assets": sum(1 for r in asset_rows if r["review_required"]),
                "stages": [],
            }

            with profiler.measure("export_generation_s"):
                from backend.app.engines.export.final_export_packager import generate_final_export_package

                xlsx_path = export_excel_workbook(
                    run_output_dir / "asset_inventory.xlsx",
                    asset_rows=asset_rows,
                    processing_summary=processing_summary,
                    source_files_rows=source_rows,
                    quality_issues=quality_issues,
                )
                csv_path = export_csv(asset_rows, run_output_dir / "asset_inventory.csv")
                kml_path = export_kml(asset_rows, run_output_dir / "assets.kml")
                geojson_path = export_geojson(asset_rows, run_output_dir / "assets.geojson")
                json_path = export_json(asset_rows, run_output_dir / "assets.json")

                final_pkg = generate_final_export_package(
                    survey_run_id=run.id,
                    survey_name=run.name,
                    out_dir=run_output_dir,
                    asset_rows=asset_rows,
                    processing_summary=processing_summary,
                    source_rows=source_rows,
                    quality_issues=quality_issues,
                )
                vr = final_pkg["validation_report"]

            exports = {
                "xlsx": xlsx_path,
                "csv": csv_path,
                "kml": kml_path,
                "geojson": geojson_path,
                "json": json_path,
                "ht_excel": Path(final_pkg["excel_paths"]["HT"]),
                "lt_excel": Path(final_pkg["excel_paths"]["LT"]),
                "dtc_excel": Path(final_pkg["excel_paths"]["DTC"]),
                "ht_lt_composite_excel": Path(final_pkg["excel_paths"]["HTLT"]),
                "export_validation_report": Path(final_pkg["reports_paths"]["export_validation_report"]),
                **{zkey: Path(zp) for zkey, zp in final_pkg["zip_paths"].items()},
            }
            artifact_status: dict[str, dict[str, Any]] = {}
            missing_exports: list[str] = []
            with profiler.measure("database_operations_s"):
                for fmt, p in exports.items():
                    path_obj = Path(p)
                    exists_nonempty = path_obj.is_file() and path_obj.stat().st_size > 0
                    artifact_status[fmt] = {
                        "path": str(path_obj),
                        "verified": exists_nonempty,
                        "size_bytes": path_obj.stat().st_size if path_obj.is_file() else 0,
                    }
                    if not exists_nonempty:
                        missing_exports.append(fmt)
                    else:
                        cnt_for_fmt = len(asset_rows)
                        if fmt == "ht_excel":
                            cnt_for_fmt = vr["excel_row_counts_by_category"].get("HT", 0)
                        elif fmt == "lt_excel":
                            cnt_for_fmt = vr["excel_row_counts_by_category"].get("LT", 0)
                        elif fmt == "dtc_excel":
                            cnt_for_fmt = vr["excel_row_counts_by_category"].get("DTC", 0)
                        elif fmt == "ht_lt_composite_excel":
                            cnt_for_fmt = vr["excel_row_counts_by_category"].get("HTLT", 0)
                        repo.save_export_artifact(self.db, run.id, fmt, path_obj, cnt_for_fmt)

            state["final_exports_validation"] = vr

            if missing_exports:
                raise RuntimeError(
                    f"Export verification failed; missing or empty artifacts: {', '.join(missing_exports)}"
                )

            # Enrich finalized annotated video with persisted asset IDs & classifications if available in full mode
            ann_path = run_output_dir / "annotated_inference.mp4"
            model_statuses = state.get("model_statuses") or _build_model_statuses(
                state.get("model_availability"),
                run_mode=run_mode,
                enable_optional_attributes=bool(state.get("effective_config", {}).get("enable_optional_attributes", True)),
            )
            state["model_statuses"] = model_statuses
            final_perf_metrics = {
                "detection_invocations": int(state.get("detection_invocations") or 0),
                **(state.get("track_classification_metrics") or {}),
                "final_classified_assets": len(state.get("asset_bundles") or []),
            }
            if (
                run_mode == "full"
                and state.get("asset_bundles")
                and shutil.which(settings.ffmpeg_path) is not None
                and (
                    ann_path.is_file()
                    or inspect_survey_reconstruction_readiness(
                        run.id,
                        processed_root=self.processed_root,
                        outputs_root=self.outputs_root,
                    ).get("can_reconstruct")
                )
            ):
                track_to_asset: dict[int, dict[str, Any]] = {}
                for b in state["asset_bundles"]:
                    pa = b["db_asset"]
                    cls_res = b.get("cls")
                    attrs = b.get("attrs") or []
                    mat_attr = next(
                        (a for a in attrs if getattr(a, "attribute_name", None) == "pole_material" or getattr(a, "model_name", None) == "pole_material"),
                        None,
                    )
                    mat_val = mat_attr.predicted_value if mat_attr is not None else pa.pole_material
                    mat_conf = mat_attr.confidence if mat_attr is not None else pa.material_confidence
                    mat_verified = (
                        bool(getattr(mat_attr, "mapping_verified", False))
                        if mat_attr is not None
                        else bool(model_statuses.get("pole_material", {}).get("mapping_verified", False))
                    )
                    if mat_attr is not None:
                        raw_mat_av = str(getattr(mat_attr, "availability_status", "") or "")
                        if mat_val and not mat_verified:
                            mat_item_status = "unverified"
                        elif raw_mat_av in {"available", "finalized"} and mat_val:
                            mat_item_status = "finalized"
                        elif raw_mat_av:
                            mat_item_status = raw_mat_av
                        else:
                            mat_item_status = "unavailable"
                    elif mat_val and not mat_verified:
                        mat_item_status = "unverified"
                    elif mat_val:
                        mat_item_status = "finalized"
                    elif mat_status != "available":
                        mat_item_status = "unavailable"
                    else:
                        mat_item_status = "needs_review"
                    cls_conf = (
                        cls_res.classification_confidence
                        if cls_res is not None
                        else pa.classification_confidence
                    )
                    cls_item_status = (
                        "needs_review"
                        if pa.review_required
                        else ("finalized" if pa.predicted_class else "unavailable")
                    )
                    try:
                        tids = json.loads(pa.supporting_track_ids_json) if pa.supporting_track_ids_json else []
                    except Exception:
                        tids = []
                    for tid in tids:
                        track_to_asset[int(tid)] = {
                            "asset_code": pa.asset_code,
                            "predicted_class": pa.predicted_class,
                            "classification_confidence": cls_conf,
                            "classification_status": cls_item_status,
                            "pole_material": mat_val,
                            "material_confidence": mat_conf,
                            "material_status": mat_item_status,
                            "material_mapping_verified": mat_verified,
                            "review_required": bool(pa.review_required),
                        }
                if track_to_asset:
                    try:
                        eff_cfg = state["effective_config"]
                        with profiler.measure("annotated_video_generation_s"):
                            updated_meta = reconstruct_annotated_video_from_artifacts(
                                survey_run_id=run.id,
                                track_to_asset=track_to_asset,
                                resolution_preset=str(eff_cfg.get("annotated_video_resolution") or "720p"),
                                timing_mode=str(eff_cfg.get("annotated_video_timing_mode") or "source_duration"),
                                processed_root=self.processed_root,
                                outputs_root=self.outputs_root,
                                sample_interval_fallback=eff_interval,
                                segment_size_frames=int(eff_cfg.get("annotated_video_segment_frames") or 10),
                                sampling_mode=str(eff_cfg.get("sampling_mode") or "fixed_fps"),
                                target_sampling_fps=eff_cfg.get("target_sampling_fps"),
                                sample_interval=int(eff_cfg.get("sample_interval") or eff_interval),
                                is_finalized=True,
                                model_statuses=model_statuses,
                                performance_metrics=final_perf_metrics,
                                cancel_check=lambda: repo.is_job_cancel_requested(self.db, job.id),
                            )
                        state["annotated_video_meta"] = updated_meta
                        repo.save_export_artifact(
                            self.db,
                            run.id,
                            "annotated_video",
                            Path(updated_meta["file_path"]),
                            int(updated_meta.get("sampled_frame_count") or 0),
                            metadata=updated_meta,
                        )
                    except Exception as ann_exc:
                        logger.warning("Post-classification annotated video enrichment skipped: %s", ann_exc)

            if ann_path.is_file() and ann_path.stat().st_size > 0:
                exports["annotated_video"] = ann_path
                artifact_status["annotated_video"] = {
                    "path": str(ann_path),
                    "verified": True,
                    "size_bytes": ann_path.stat().st_size,
                }

            state["artifact_status"] = artifact_status
            export_warns: list[str] = []
            if mat_status != "available" and run_mode != "detect_only":
                export_warns.append(
                    "Pole material classification weights (models/attributes/pole_material/best.pth) are missing; "
                    "Pole Material and Material Confidence remain blank."
                )

            live_inference_store.update_summary(
                run.id,
                status="completed",
                stage="export_inventory",
                progress_percent=100.0,
                annotated_video_available=ann_path.is_file(),
                is_finalized=(
                    bool((state.get("annotated_video_meta") or {}).get("is_finalized"))
                    if state.get("annotated_video_meta")
                    else (run_mode == "full" and ann_path.is_file())
                ),
                model_statuses=model_statuses,
                classification_metrics=state.get("track_classification_metrics"),
                reports_dir=state.get("reports_dir"),
            )
            state["exports"] = {k: str(v) for k, v in exports.items()}
            return (
                {"asset_count": len(asset_rows)},
                state["exports"],
                {
                    "exported_assets": len(asset_rows),
                    "artifact_status": artifact_status,
                    "export_completeness": state["export_completeness"],
                    "material_classification_status": mat_status,
                },
                export_warns,
            )

        raise ValueError(f"Unhandled stage: {stage_name}")

    def _load_completed_stage_outputs(self, survey_run_id: str) -> dict[str, dict]:
        last_job = self.db.scalars(
            select(ProcessingJob)
            .where(ProcessingJob.survey_run_id == survey_run_id)
            .order_by(ProcessingJob.created_at.desc())
        ).first()
        if last_job is None:
            return {}
        out: dict[str, dict] = {}
        for st in last_job.stages:
            if st.status == "completed" and st.output_refs_json:
                try:
                    out[st.stage_name] = json.loads(st.output_refs_json)
                except Exception:
                    out[st.stage_name] = {}
        return out

    def _stage_artifacts_valid(self, stage_name: str, state: dict, run_processed_dir: Path) -> bool:
        manifests_dir = run_processed_dir / "manifests"
        sessions_dir = run_processed_dir / "sessions"
        if stage_name == "input_scan":
            return (manifests_dir / "input_manifest.json").is_file()
        if stage_name == "metadata_and_srt":
            return (manifests_dir / "metadata_summary.json").is_file()
        if stage_name == "session_validation":
            return (manifests_dir / "session_manifest.json").is_file()
        if stage_name == "video_merge":
            sm_path = manifests_dir / "session_manifest.json"
            if not sm_path.is_file():
                return False
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            return all(
                (sessions_dir / s["session_id"] / "video" / "video_merge_report.json").is_file()
                for s in sm.get("sessions") or []
            )
        if stage_name == "master_srt_and_sync":
            sm_path = manifests_dir / "session_manifest.json"
            if not sm_path.is_file():
                return False
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            return all(
                (sessions_dir / s["session_id"] / "synchronization" / "frame_mapping.jsonl").is_file()
                and (sessions_dir / s["session_id"] / "telemetry" / "master_telemetry.jsonl").is_file()
                for s in sm.get("sessions") or []
            )
        return False

    def _hydrate_stage_from_disk(self, stage_name: str, state: dict, run_processed_dir: Path) -> bool:
        manifests_dir = run_processed_dir / "manifests"
        sessions_dir = run_processed_dir / "sessions"
        if stage_name == "input_scan" and (manifests_dir / "input_manifest.json").is_file():
            state["input_manifest"] = json.loads(
                (manifests_dir / "input_manifest.json").read_text(encoding="utf-8")
            )
            return True
        if stage_name == "metadata_and_srt" and (manifests_dir / "metadata_summary.json").is_file():
            raw = json.loads((manifests_dir / "metadata_summary.json").read_text(encoding="utf-8"))
            state["video_metadata_map"] = {
                k: VideoMetadata(**v) for k, v in (raw.get("videos") or {}).items()
            }
            state["srt_reports_map"] = {
                k: SrtParseReport(**v) for k, v in (raw.get("srt_reports") or {}).items()
            }
            # Re-parse SRT entries only if needed by master_srt_and_sync
            if state["input_manifest"]:
                for pair in state["input_manifest"]["pairs"]:
                    s_path = str(Path(pair["srt_path"]).resolve())
                    if s_path not in state["srt_entries_map"] and Path(s_path).exists():
                        entries, _ = parse_srt_file(s_path)
                        state["srt_entries_map"][s_path] = entries
            return True
        if stage_name == "session_validation" and (manifests_dir / "session_manifest.json").is_file():
            state["session_manifest"] = json.loads(
                (manifests_dir / "session_manifest.json").read_text(encoding="utf-8")
            )
            db_sessions = self.db.scalars(
                select(RecordingSessionRecord).where(
                    RecordingSessionRecord.survey_run_id == state["survey_context"]["survey_run"].id
                )
            ).all()
            state["session_db_records"] = {s.session_code: s for s in db_sessions}
            return True
        if stage_name == "video_merge" and state.get("session_manifest"):
            for s in state["session_manifest"]["sessions"]:
                sid = s["session_id"]
                rep_file = sessions_dir / sid / "video" / "video_merge_report.json"
                if rep_file.is_file():
                    state["merge_reports"][sid] = json.loads(rep_file.read_text(encoding="utf-8"))
            return len(state["merge_reports"]) == len(state["session_manifest"]["sessions"])
        if stage_name == "master_srt_and_sync" and state.get("session_manifest"):
            for s in state["session_manifest"]["sessions"]:
                sid = s["session_id"]
                srt_rep = sessions_dir / sid / "telemetry" / "srt_merge_report.json"
                sync_rep = sessions_dir / sid / "synchronization" / "sync_report.json"
                if srt_rep.is_file() and sync_rep.is_file():
                    state["master_srt_reports"][sid] = json.loads(srt_rep.read_text(encoding="utf-8"))
                    state["sync_reports"][sid] = json.loads(sync_rep.read_text(encoding="utf-8"))
            return len(state["sync_reports"]) == len(state["session_manifest"]["sessions"])
        return False

    def _write_processing_report(
        self,
        job: ProcessingJob,
        run: SurveyRun,
        state: dict[str, Any],
        quality_issues: list[dict[str, Any]],
        run_output_dir: Path,
        reports_dir: Path,
        duration_sec: float,
        final_status: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self.db.expire_all()
        refreshed_job = self.db.get(ProcessingJob, job.id)
        if refreshed_job is None:
            return
        stages_data = [
            {
                "stage_name": s.stage_name,
                "status": s.status,
                "progress_percent": s.progress_percent,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "completed_at": s.completed_at.isoformat() if s.completed_at else None,
                "stats": json.loads(s.stats_json) if s.stats_json else None,
                "warnings": json.loads(s.warnings_json) if s.warnings_json else [],
                "error_details": s.error_details,
            }
            for s in sorted(refreshed_job.stages, key=lambda x: x.stage_order)
        ]

        if state.get("exports"):
            ctx = state.get("survey_context") or {}
            sub = ctx.get("substation")
            feeder = ctx.get("feeder")
            ws = ctx.get("workspace")
            asset_rows = state.get("asset_rows") or repo.build_asset_export_rows(self.db, run.id)
            tech_summary = {
                "survey_run_id": run.id,
                "survey_name": run.name,
                "substation": sub.name if sub else None,
                "feeder": feeder.name if feeder else None,
                "network_type": ws.network_type if ws else None,
                "mode": refreshed_job.mode,
                "export_completeness": state.get("export_completeness"),
                "material_classification_status": state.get("material_classification_status"),
                "total_assets": len(asset_rows),
                "review_required_assets": sum(1 for r in asset_rows if r.get("review_required")),
                "stages": stages_data,
            }
            tech_xlsx = export_technical_excel_workbook(
                run_output_dir / "technical_report.xlsx",
                asset_rows=asset_rows,
                processing_summary=tech_summary,
                source_files_rows=state.get("source_rows") or [],
                quality_issues=quality_issues,
            )
            state["exports"]["technical_xlsx"] = str(tech_xlsx)
            repo.save_export_artifact(self.db, run.id, "technical_xlsx", tech_xlsx, len(asset_rows))

        profiler = state.get("profiler")
        timing_breakdown = profiler.build_report(duration_sec) if profiler else None
        report = {
            "survey_run_id": run.id,
            "survey_name": run.name,
            "job_id": refreshed_job.id,
            "mode": refreshed_job.mode,
            "status": final_status or refreshed_job.status,
            "device": refreshed_job.device,
            "sample_interval": refreshed_job.sample_interval,
            "effective_config": state.get("effective_config"),
            "duration_seconds": round(duration_sec, 3),
            "timing_breakdown": timing_breakdown,
            "annotated_video": state.get("annotated_video_meta"),
            "detection_coverage_report": state.get("detection_coverage_report"),
            "error_message": error_message if error_message is not None else refreshed_job.error_message,
            "model_availability": state.get("model_availability"),
            "model_statuses": state.get("model_statuses"),
            "track_classification_metrics": state.get("track_classification_metrics"),
            "material_classification_status": state.get("material_classification_status"),
            "export_completeness": state.get("export_completeness"),
            "artifact_status": state.get("artifact_status") or {},
            "sessions_count": len((state.get("session_manifest") or {}).get("sessions") or []),
            "assets_count": len(state.get("asset_bundles") or []),
            "exports": state.get("exports") or {},
            "quality_issues": quality_issues,
            "stages": stages_data,
        }
        out_file = export_processing_report(report, run_output_dir / "processing_report.json")
        (reports_dir / "processing_report.json").write_text(
            out_file.read_text(encoding="utf-8"), encoding="utf-8"
        )
        repo.save_export_artifact(self.db, run.id, "report", out_file, len(state.get("asset_bundles") or []))

    def _build_job_summary(self, job_id: str, run_output_dir: Path) -> dict[str, Any]:
        self.db.expire_all()
        job = self.db.get(ProcessingJob, job_id)
        if job is None:
            return {"job_id": job_id, "status": "unknown"}
        return {
            "job_id": job.id,
            "survey_run_id": job.survey_run_id,
            "mode": job.mode,
            "status": job.status,
            "device": job.device,
            "progress_percent": job.progress_percent,
            "error_message": job.error_message,
            "output_dir": str(run_output_dir),
            "stages": [
                {
                    "stage_name": s.stage_name,
                    "status": s.status,
                    "stats": json.loads(s.stats_json) if s.stats_json else None,
                    "error_details": s.error_details,
                }
                for s in job.stages
            ],
        }
