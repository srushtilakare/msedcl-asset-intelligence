"""Pydantic schemas for pipeline processing, asset review, and export endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class InputFolderRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    folder_path: str = Field(min_length=1, max_length=1000)
    input_type: Literal["video_srt", "geotagged_images"] | None = None
    image_processing_mode: Literal["individual_pole_images", "original_scene_images", "multi_view_dji_images"] | None = None
    recursive_scan: bool | None = None


class ProcessSurveyRequest(BaseModel):
    mode: Literal["prepare_only", "detect_only", "full"] | None = None
    prepare_only: bool = False
    device: str = "cpu"
    sample_interval: int | None = Field(default=None, ge=1)
    target_sampling_fps: float | None = Field(default=None, ge=0.0, le=120.0)
    sampling_mode: Literal["fixed_fps", "all_frames", "adaptive_fps", "legacy_interval"] | None = None
    adaptive_boost_fps: float | None = Field(default=None, ge=0.5, le=30.0)
    adaptive_recovery_enabled: bool | None = None
    adaptive_sampling_profile: Literal["fast_testing", "balanced", "high_coverage"] | None = None
    adaptive_primary_fps: float | None = Field(default=None, gt=0.0, le=120.0)
    adaptive_recovery_fps: float | None = Field(default=None, gt=0.0, le=120.0)
    adaptive_max_additional_budget_ratio: float | None = Field(default=None, ge=0.0, le=5.0)
    adaptive_max_recovery_window_seconds: float | None = Field(default=None, gt=0.1, le=60.0)
    adaptive_low_conf_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    adaptive_empty_interval_seconds: float | None = Field(default=None, ge=0.2, le=120.0)
    adaptive_boundary_recovery_enabled: bool | None = None
    adaptive_max_inference_retries: int | None = Field(default=None, ge=0, le=5)
    detection_runtime: Literal["auto", "pytorch", "onnxruntime", "openvino"] | None = None
    annotated_video_resolution: Literal["720p", "1080p", "source"] | None = None
    annotated_video_mode: Literal["sampled_inference", "tracked_overlay"] | None = None
    annotated_video_timing_mode: Literal["source_duration", "accelerated"] | None = None
    annotated_video_segment_frames: int | None = Field(default=None, ge=5, le=120)
    logical_merge_only: bool = False
    target_stage: str | None = None
    probe_packets: bool = True
    detection_confidence_threshold: float | None = Field(default=None, ge=0.25, le=0.95)
    detection_strong_confidence_threshold: float | None = Field(default=None, ge=0.50, le=0.99)
    detection_candidate_collection_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_filtering_mode: Literal["two_stage_collect", "strict_inference"] | None = None
    classification_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_image_size: int | None = Field(default=None, ge=128)
    detection_max_detections: int | None = Field(default=None, ge=1, le=1000)
    detection_batch_size: int | None = Field(default=None, ge=1, le=64)
    high_res_recovery_enabled: bool | None = None
    secondary_high_res_imgsz: int | None = Field(default=None, ge=128, le=4096)
    tiled_inference_enabled: bool | None = None
    tile_width: int | None = Field(default=None, ge=64, le=4096)
    tile_height: int | None = Field(default=None, ge=64, le=4096)
    tile_overlap_x: float | None = Field(default=None, ge=0.0, lt=1.0)
    tile_overlap_y: float | None = Field(default=None, ge=0.0, lt=1.0)
    secondary_max_frames: int | None = Field(default=None, ge=0, le=10000)
    secondary_max_model_calls: int | None = Field(default=None, ge=0, le=100000)
    secondary_max_tiles_per_frame: int | None = Field(default=None, ge=1, le=256)
    tile_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    secondary_exploration_budget_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    secondary_low_conf_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    secondary_small_bbox_area_ratio: float | None = Field(default=None, gt=0.0, le=0.5)
    secondary_empty_interval_seconds: float | None = Field(default=None, ge=0.2, le=120.0)
    crop_padding: float | None = Field(default=None, ge=0.0, le=0.5)
    max_duration_seconds: float | None = Field(default=None, ge=1.0)
    max_frames: int | None = Field(default=None, ge=1)
    live_preview_interval_ms: int | None = Field(default=None, ge=100, le=10000)
    session_max_temporal_gap_seconds: float | None = Field(default=None, ge=1.0)
    session_max_spatial_gap_meters: float | None = Field(default=None, ge=1.0)
    video_merge_fallback_strategy: Literal["fail", "reencode"] | None = None
    sync_tolerance_ms: float | None = Field(default=None, ge=1.0)
    gps_neighbourhood_frames: int | None = Field(default=None, ge=1, le=120)
    gps_cluster_radius_meters: float | None = Field(default=None, ge=0.5)
    gps_jump_threshold_meters: float | None = Field(default=None, gt=0.5, le=200.0)
    gps_conflict_distance_meters: float | None = Field(default=None, gt=0.0, le=100.0)
    top_view_min_suitability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    top_view_nadir_pitch_tolerance_deg: float | None = Field(default=None, gt=0.0, le=45.0)
    top_view_max_alternatives: int | None = Field(default=None, ge=0, le=10)
    full_view_min_quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    full_view_max_alternatives: int | None = Field(default=None, ge=0, le=10)
    full_view_crop_padding: float | None = Field(default=None, ge=0.0, le=0.5)
    tracker_max_age_frames: int | None = Field(default=None, ge=1)
    tracker_max_age_seconds: float | None = Field(default=None, gt=0.0, le=60.0)
    tracker_iou_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    tracker_high_conf_threshold: float | None = Field(default=None, ge=0.05, le=1.0)
    tracker_low_conf_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    tracker_candidate_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    tracker_allow_low_confidence_new_tracks: bool | None = None
    tracklet_association_enabled: bool | None = None
    tracklet_cross_clip_enabled: bool | None = None
    tracklet_within_clip_max_gap_seconds: float | None = Field(default=None, gt=0.0, le=120.0)
    tracklet_cross_clip_max_gap_seconds: float | None = Field(default=None, gt=0.0, le=120.0)
    tracklet_min_evidence_factors: int | None = Field(default=None, ge=1, le=6)
    tracklet_auto_accept_threshold: float | None = Field(default=None, ge=0.1, le=1.0)
    tracklet_ambiguity_margin: float | None = Field(default=None, ge=0.0, le=0.5)
    tracklet_use_appearance_descriptor: bool | None = None
    conflict_safe_asset_grouping_enabled: bool | None = None
    asset_grouping_auto_merge_enabled: bool | None = None
    asset_grouping_min_meaningful_evidence: int | None = Field(default=None, ge=1, le=5)
    asset_grouping_auto_merge_threshold: float | None = Field(default=None, ge=0.1, le=1.0)
    asset_grouping_ambiguity_margin: float | None = Field(default=None, ge=0.0, le=0.5)
    asset_grouping_retain_unconfirmed: bool | None = None
    candidate_verification_enabled: bool | None = None
    verification_min_det_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    verification_low_conf_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    accuracy_profile: Literal["baseline", "balanced", "experimental_accuracy_improvement"] | None = None
    enable_optional_attributes: bool | None = None
    live_track_classification_enabled: bool | None = None
    live_max_classifications_per_frame: int | None = Field(default=None, ge=1, le=32)
    live_max_classifications_per_track: int | None = Field(default=None, ge=1, le=10)
    image_enhancement_enabled: bool | None = None
    image_enhancement_profile: Literal["disabled", "fast", "balanced", "quality_priority"] | None = None
    classification_input_policy: Literal["original_only", "enhanced_if_accepted", "benchmark_original_and_enhanced"] | None = None
    image_enhancement_max_operations: int | None = Field(default=None, ge=1, le=5)
    image_enhancement_retain_artifacts: bool | None = None
    classification_profile: Literal["baseline", "fast", "balanced", "accuracy_priority"] | None = None
    multi_observation_classification_enabled: bool | None = None
    classification_max_observations: int | None = Field(default=None, ge=1, le=10)
    classification_fusion_method: Literal["primary_only", "uniform_average", "quality_weighted", "robust_consensus"] | None = None
    input_type: Literal["video_srt", "geotagged_images"] | None = None
    image_processing_mode: Literal["individual_pole_images", "original_scene_images", "multi_view_dji_images"] | None = None
    recursive_scan: bool | None = None
    image_gps_extraction_enabled: bool | None = None
    image_duplicate_check_enabled: bool | None = None
    image_verification_enabled: bool | None = None
    image_detection_enabled: bool | None = None
    image_batch_size: int | None = Field(default=None, ge=1, le=64)
    image_gps_conflict_threshold_meters: float | None = Field(default=None, gt=0.0, le=500.0)
    image_duplicate_similarity_threshold: float | None = Field(default=None, ge=0.4, le=1.0)
    image_duplicate_gps_radius_meters: float | None = Field(default=None, ge=0.5, le=200.0)
    dji_top_view_pitch_min: float | None = Field(default=None, ge=-95.0, le=-45.0)
    dji_top_view_pitch_max: float | None = Field(default=None, ge=-90.0, le=-30.0)
    dji_association_max_time_gap_seconds: float | None = Field(default=None, gt=1.0, le=600.0)
    dji_association_max_spatial_gap_meters: float | None = Field(default=None, gt=1.0, le=500.0)
    dji_session_gap_seconds: float | None = Field(default=None, gt=5.0, le=7200.0)
    dji_min_group_association_score: float | None = Field(default=None, ge=0.1, le=0.95)
    dji_grouping_preview_only: bool | None = None


class ManualReviewRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    reviewer: str = Field(min_length=1, max_length=150)
    decision: Literal[
        "approved",
        "corrected",
        "rejected",
        "flagged_duplicate",
        "unresolved",
        "confirm_pole",
        "reject_non_pole",
        "confirm_duplicate",
        "mark_distinct_poles",
    ]
    reviewed_class: Literal["11kv_pole", "33kv_pole", "dtc", "lt_pole", "ht_lt_composite"] | None = None
    reviewed_latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    reviewed_longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    reviewed_material: str | None = Field(default=None, max_length=100)
    reviewed_top_view_frame: int | None = Field(default=None, ge=0)
    reviewed_classification_view_frame: int | None = Field(default=None, ge=0)
    reviewed_classification_image_path: str | None = Field(default=None, max_length=500)
    reviewed_top_view_image_path: str | None = Field(default=None, max_length=500)
    reviewed_full_view_image_path: str | None = Field(default=None, max_length=500)
    reviewed_front_view_image_path: str | None = Field(default=None, max_length=500)
    duplicate_of_asset_code: str | None = Field(default=None, max_length=64)
    false_positive_category: str | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=1000)


class RegenerateExportsRequest(BaseModel):
    export_policy: Literal["draft_include_proposed", "approved_only"] = "draft_include_proposed"
    include_suspected_false_positives: bool = False


class RuntimeSettingsUpdate(BaseModel):
    inference_device: str | None = None
    frame_sample_interval: int | None = Field(default=None, ge=1)
    default_target_sampling_fps: float | None = Field(default=None, ge=0.0, le=120.0)
    default_sampling_mode: Literal["fixed_fps", "all_frames", "adaptive_fps", "legacy_interval"] | None = None
    default_detection_runtime: Literal["auto", "pytorch", "onnxruntime", "openvino"] | None = None
    cpu_inference_threads: int | None = Field(default=None, ge=1, le=64)
    annotated_video_resolution: Literal["720p", "1080p", "source"] | None = None
    annotated_video_timing_mode: Literal["source_duration", "accelerated"] | None = None
    logical_merge_only: bool | None = None
    video_merge_fallback_strategy: Literal["fail", "reencode"] | None = None
    session_max_temporal_gap_seconds: float | None = Field(default=None, ge=1.0)
    session_max_spatial_gap_meters: float | None = Field(default=None, ge=1.0)
    sync_tolerance_ms: float | None = Field(default=None, ge=1.0)
    detection_confidence_threshold: float | None = Field(default=None, ge=0.25, le=0.95)
    detection_strong_confidence_threshold: float | None = Field(default=None, ge=0.50, le=0.99)
    detection_candidate_collection_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_filtering_mode: Literal["two_stage_collect", "strict_inference"] | None = None
    classification_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    gps_neighbourhood_frames: int | None = Field(default=None, ge=1, le=120)
    gps_cluster_radius_meters: float | None = Field(default=None, ge=0.5)
    gps_jump_threshold_meters: float | None = Field(default=None, gt=0.5, le=200.0)
    gps_conflict_distance_meters: float | None = Field(default=None, gt=0.0, le=100.0)
    top_view_min_suitability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    top_view_nadir_pitch_tolerance_deg: float | None = Field(default=None, gt=0.0, le=45.0)
    top_view_max_alternatives: int | None = Field(default=None, ge=0, le=10)
    full_view_min_quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    full_view_max_alternatives: int | None = Field(default=None, ge=0, le=10)
    full_view_crop_padding: float | None = Field(default=None, ge=0.0, le=0.5)
    excel_thumbnail_width: int | None = Field(default=None, ge=40, le=600)
    excel_thumbnail_height: int | None = Field(default=None, ge=40, le=600)
    excel_embed_thumbnails: bool | None = None
    enable_optional_attributes: bool | None = None
    image_enhancement_enabled: bool | None = None
    image_enhancement_profile: Literal["disabled", "fast", "balanced", "quality_priority"] | None = None
    classification_input_policy: Literal["original_only", "enhanced_if_accepted", "benchmark_original_and_enhanced"] | None = None
    classification_profile: Literal["baseline", "fast", "balanced", "accuracy_priority"] | None = None
    multi_observation_classification_enabled: bool | None = None
    classification_max_observations: int | None = Field(default=None, ge=1, le=10)
    classification_fusion_method: Literal["primary_only", "uniform_average", "quality_weighted", "robust_consensus"] | None = None
    input_type: Literal["video_srt", "geotagged_images"] | None = None
    image_processing_mode: Literal["individual_pole_images", "original_scene_images", "multi_view_dji_images"] | None = None
    recursive_scan: bool | None = None
    image_gps_extraction_enabled: bool | None = None
    image_duplicate_check_enabled: bool | None = None
    image_verification_enabled: bool | None = None
    image_detection_enabled: bool | None = None
    image_batch_size: int | None = Field(default=None, ge=1, le=64)
    image_gps_conflict_threshold_meters: float | None = Field(default=None, gt=0.0, le=500.0)
    image_duplicate_similarity_threshold: float | None = Field(default=None, ge=0.4, le=1.0)
    image_duplicate_gps_radius_meters: float | None = Field(default=None, ge=0.5, le=200.0)
    dji_top_view_pitch_min: float | None = Field(default=None, ge=-95.0, le=-45.0)
    dji_top_view_pitch_max: float | None = Field(default=None, ge=-90.0, le=-30.0)
    dji_association_max_time_gap_seconds: float | None = Field(default=None, gt=1.0, le=600.0)
    dji_association_max_spatial_gap_meters: float | None = Field(default=None, gt=1.0, le=500.0)
    dji_session_gap_seconds: float | None = Field(default=None, gt=5.0, le=7200.0)
    dji_min_group_association_score: float | None = Field(default=None, ge=0.1, le=0.95)
    dji_grouping_preview_only: bool | None = None


class StageResultResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    stage_name: str
    stage_order: int
    status: str
    progress_percent: float
    started_at: datetime | None
    completed_at: datetime | None
    input_refs_json: str | None
    output_refs_json: str | None
    stats_json: str | None
    warnings_json: str | None
    error_details: str | None


class ProcessingJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    survey_run_id: str
    mode: str
    status: str
    device: str
    sample_interval: int
    config_json: str | None = None
    current_stage: str | None
    progress_percent: float
    cancel_requested: bool
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    stages: list[StageResultResponse] = Field(default_factory=list)


class PhysicalAssetSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    survey_run_id: str
    asset_code: str
    association_status: str
    predicted_class: str | None
    detection_confidence: float | None
    classification_confidence: float | None
    latitude: float | None
    longitude: float | None
    coordinate_method: str | None
    coordinate_status: str
    coordinate_quality_score: float | None
    gps_dispersion_meters: float | None
    pole_material: str | None
    material_confidence: float | None = None
    source_type: str = "video_srt"
    source_image_path: str | None = None
    source_image_filename: str | None = None
    capture_timestamp: str | None = None
    coordinate_source: str | None = None
    source_video: str | None = None
    source_srt: str | None = None
    top_view_image_path: str | None = None
    classification_image_path: str | None = None
    source_frame_index: int | None
    global_frame_index: int | None
    recording_timestamp: str | None
    review_required: bool
    review_reason: str | None
    detection_model_version: str | None
    classification_model_version: str | None
    created_at: datetime


class ExportArtifactResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    survey_run_id: str
    format: str
    file_path: str
    file_size_bytes: int
    record_count: int
    metadata_json: str | None = None
    created_at: datetime
