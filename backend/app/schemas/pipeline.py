"""Pydantic schemas for pipeline processing, asset review, and export endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class InputFolderRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    folder_path: str = Field(min_length=1, max_length=1000)


class ProcessSurveyRequest(BaseModel):
    mode: Literal["prepare_only", "detect_only", "full"] | None = None
    prepare_only: bool = False
    device: str = "cpu"
    sample_interval: int | None = Field(default=None, ge=1)
    target_sampling_fps: float | None = Field(default=None, ge=0.0, le=120.0)
    sampling_mode: Literal["fixed_fps", "all_frames", "adaptive_fps", "legacy_interval"] | None = None
    adaptive_boost_fps: float | None = Field(default=None, ge=0.5, le=30.0)
    detection_runtime: Literal["auto", "pytorch", "onnxruntime", "openvino"] | None = None
    annotated_video_resolution: Literal["720p", "1080p", "source"] | None = None
    annotated_video_mode: Literal["sampled_inference", "tracked_overlay"] | None = None
    annotated_video_timing_mode: Literal["source_duration", "accelerated"] | None = None
    annotated_video_segment_frames: int | None = Field(default=None, ge=5, le=120)
    logical_merge_only: bool = False
    target_stage: str | None = None
    probe_packets: bool = True
    detection_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    classification_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_image_size: int | None = Field(default=None, ge=128)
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
    top_view_min_suitability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    tracker_max_age_frames: int | None = Field(default=None, ge=1)
    tracker_iou_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    enable_optional_attributes: bool | None = None


class ManualReviewRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    reviewer: str = Field(min_length=1, max_length=150)
    decision: Literal["approved", "corrected", "rejected", "flagged_duplicate", "unresolved"]
    reviewed_class: Literal["11kv_pole", "33kv_pole", "dtc", "lt_pole"] | None = None
    reviewed_latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    reviewed_longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    reviewed_material: str | None = Field(default=None, max_length=100)
    reviewed_top_view_frame: int | None = Field(default=None, ge=0)
    reviewed_classification_view_frame: int | None = Field(default=None, ge=0)
    notes: str | None = Field(default=None, max_length=1000)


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
    detection_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    classification_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    gps_neighbourhood_frames: int | None = Field(default=None, ge=1, le=120)
    gps_cluster_radius_meters: float | None = Field(default=None, ge=0.5)
    top_view_min_suitability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    excel_thumbnail_width: int | None = Field(default=None, ge=40, le=600)
    excel_thumbnail_height: int | None = Field(default=None, ge=40, le=600)
    excel_embed_thumbnails: bool | None = None
    enable_optional_attributes: bool | None = None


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
