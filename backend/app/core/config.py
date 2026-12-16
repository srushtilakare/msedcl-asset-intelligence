
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized application configuration."""

    # Application
    app_name: str = "MSEDCL Asset Intelligence"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True
    # Database configuration
    database_path: Path = PROJECT_ROOT / "data" / "msedcl.db"

    # API & CORS
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    # Project directories
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    output_dir: Path = PROJECT_ROOT / "data" / "outputs"
    models_dir: Path = PROJECT_ROOT / "models"
    configs_dir: Path = PROJECT_ROOT / "configs"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Configuration files
    models_config_path: Path = PROJECT_ROOT / "configs" / "models.yaml"
    excel_column_mapping_path: Path = PROJECT_ROOT / "configs" / "excel_mapping.yaml"
    allowed_input_roots: list[str] = []
    enable_optional_attributes: bool = True

    # Video processing & merging
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    max_processing_workers: int = 1
    video_merge_fallback_strategy: str = "fail"
    logical_merge_only: bool = False

    # Recording session validation
    session_max_temporal_gap_seconds: float = 120.0
    session_max_spatial_gap_meters: float = 500.0
    session_require_same_date: bool = True

    # Telemetry & synchronization
    srt_unexpected_gap_ms: float = 1000.0
    sync_tolerance_ms: float = 50.0
    sync_allow_interpolation: bool = False

    # Frame processing
    frame_sample_interval: int = 1
    default_target_sampling_fps: float = 2.0
    default_sampling_mode: str = "fixed_fps"
    adaptive_recovery_enabled: bool = False
    adaptive_sampling_profile: str | None = None
    adaptive_recovery_fps: float = 6.0
    adaptive_max_additional_budget_ratio: float = 0.50
    adaptive_max_recovery_window_seconds: float = 3.0
    adaptive_low_conf_threshold: float = 0.50
    adaptive_empty_interval_seconds: float = 4.0
    adaptive_boundary_recovery_enabled: bool = True
    adaptive_max_inference_retries: int = 1
    inference_resize_width: int | None = None
    save_evidence_frames: bool = True

    # AI inference & detection
    inference_device: str = "cpu"
    default_detection_runtime: str = "auto"
    cpu_inference_threads: int | None = None
    detection_confidence_threshold: float = 0.50  # Experimental starting normal inference/acceptance threshold
    detection_strong_confidence_threshold: float = 0.70  # Experimental strong candidate threshold
    detection_candidate_collection_threshold: float = 0.25
    detection_filtering_mode: str = "two_stage_collect"  # "two_stage_collect" | "strict_inference"
    detection_iou_threshold: float = 0.45
    detection_max_detections: int | None = None
    detection_tile_size: int | None = None
    detection_tile_overlap: float = 0.2
    high_res_recovery_enabled: bool = False
    secondary_high_res_imgsz: int | None = 1280
    tiled_inference_enabled: bool = False
    tile_width: int = 1280
    tile_height: int = 1280
    tile_overlap_x: float = 0.20
    tile_overlap_y: float = 0.20
    secondary_max_frames: int = 30
    secondary_max_model_calls: int = 120
    secondary_max_tiles_per_frame: int = 12
    tile_confidence_threshold: float | None = None
    secondary_exploration_budget_ratio: float = 0.25
    secondary_low_conf_threshold: float = 0.50
    secondary_small_bbox_area_ratio: float = 0.004
    secondary_empty_interval_seconds: float = 4.0

    # Annotated inference video output
    annotated_video_resolution: str = "720p"
    annotated_video_mode: str = "sampled_inference"
    annotated_video_timing_mode: str = "source_duration"

    # Bounded track-level live multi-model classification
    live_track_classification_enabled: bool = True
    live_max_classifications_per_frame: int = 4
    live_max_classifications_per_track: int = 2
    live_reclassify_quality_delta: float = 0.15
    live_reclassify_min_frame_gap: int = 3
    live_min_crop_quality: float = 0.25

    # Multi-object tracking & physical asset association
    tracker_type: str = "bytetrack"
    tracker_max_age_frames: int = 30
    tracker_max_age_seconds: float = 2.0
    tracker_min_hits: int = 2
    tracker_iou_threshold: float = 0.3
    tracker_high_conf_threshold: float = 0.50
    tracker_low_conf_threshold: float = 0.35
    tracker_candidate_min_confidence: float | None = None
    tracker_allow_low_confidence_new_tracks: bool = False
    tracker_max_center_distance_ratio: float = 0.22
    tracker_ambiguity_margin: float = 0.12
    tracker_suppress_same_frame_duplicates: bool = True
    tracker_enable_camera_motion_compensation: bool = True
    accuracy_profile: str = "balanced"  # baseline | balanced | experimental_accuracy_improvement
    candidate_verification_enabled: bool = True
    verification_min_det_confidence: float = 0.50
    verification_low_conf_threshold: float = 0.35
    tracklet_association_enabled: bool = True
    tracklet_cross_clip_enabled: bool = True
    tracklet_within_clip_max_gap_seconds: float = 5.0
    tracklet_cross_clip_max_gap_seconds: float = 8.0
    tracklet_min_evidence_factors: int = 2
    tracklet_auto_accept_threshold: float = 0.65
    tracklet_ambiguity_margin: float = 0.10
    tracklet_use_appearance_descriptor: bool = True
    conflict_safe_asset_grouping_enabled: bool = True
    asset_grouping_auto_merge_enabled: bool = True
    asset_grouping_min_meaningful_evidence: int = 2
    asset_grouping_auto_merge_threshold: float = 0.72
    asset_grouping_ambiguity_margin: float = 0.10
    asset_grouping_retain_unconfirmed: bool = True
    cross_clip_max_gap_seconds: float = 5.0
    cross_clip_spatial_threshold_meters: float = 30.0

    # Observation selection
    top_view_min_suitability_score: float = 0.45
    top_view_center_weight: float = 0.25
    top_view_nadir_pitch_tolerance_deg: float = 20.0
    top_view_max_sync_diff_ms: float = 250.0
    top_view_max_alternatives: int = 3
    top_view_min_crop_width: int = 16
    top_view_min_crop_height: int = 16
    top_view_min_sharpness: float = 12.0
    top_view_crop_padding: float = 0.05
    # Experimental top-view quality weighting defaults (subject to calibration on labeled data)
    top_view_weight_viewpoint: float = 0.35
    top_view_weight_alignment: float = 0.25
    top_view_weight_telemetry: float = 0.15
    top_view_weight_structure: float = 0.10
    top_view_weight_sharpness: float = 0.10
    top_view_weight_confidence: float = 0.05
    full_view_min_quality_score: float = 0.45
    full_view_min_crop_width: int = 24
    full_view_min_crop_height: int = 32
    full_view_min_sharpness: float = 15.0
    full_view_crop_padding: float = 0.06
    full_view_max_alternatives: int = 3
    # Experimental full-view quality weighting defaults (subject to calibration on labeled data)
    full_view_weight_sharpness: float = 0.24
    full_view_weight_resolution: float = 0.20
    full_view_weight_completeness: float = 0.22
    full_view_weight_exposure: float = 0.10
    full_view_weight_structure: float = 0.12
    full_view_weight_confidence: float = 0.12

    # Classification & image enhancement (Phase 6 & Phase 7 opt-in conservative defaults)
    classification_min_confidence: float = 0.60
    classification_low_margin_threshold: float = 0.15
    classification_profile: str = "baseline"  # baseline | fast | balanced | accuracy_priority
    multi_observation_classification_enabled: bool = False
    classification_max_observations: int = 3
    classification_max_calls_per_asset: int = 5
    classification_fusion_method: str = "quality_weighted"  # primary_only | uniform_average | quality_weighted | robust_consensus
    classification_min_observation_quality: float = 0.30
    classification_min_temporal_separation_ms: float = 150.0
    classification_min_frame_separation: int = 2
    classification_similarity_max_corr: float = 0.96
    classification_min_weighted_agreement: float = 0.67
    classification_max_entropy_threshold: float = 0.82
    classification_experimental_min_confidence: float = 0.75
    classification_calibration_path: Path | None = None
    image_enhancement_enabled: bool = False
    image_enhancement_profile: str = "disabled"  # disabled | fast | balanced | quality_priority
    classification_input_policy: str = "original_only"  # original_only | enhanced_if_accepted | benchmark_original_and_enhanced
    image_enhancement_retain_artifacts: bool = True
    image_enhancement_max_operations: int = 3
    image_enhancement_mild_blur_laplacian: float = 95.0
    image_enhancement_severe_blur_laplacian: float = 25.0
    image_enhancement_min_source_width: int = 32
    image_enhancement_min_source_height: int = 64
    image_enhancement_low_contrast_span: float = 48.0
    image_enhancement_underexposed_luma: float = 65.0
    image_enhancement_overexposed_luma: float = 210.0
    image_enhancement_noise_sigma_threshold: float = 12.0
    image_enhancement_blockiness_threshold: float = 1.65
    image_enhancement_clahe_clip_limit: float = 2.0
    image_enhancement_clahe_tile_grid_size: int = 8
    image_enhancement_clahe_blend_strength: float = 0.70
    image_enhancement_gamma_min: float = 0.65
    image_enhancement_gamma_max: float = 1.55
    image_enhancement_denoise_strength: float = 0.60
    image_enhancement_sharpen_strength: float = 0.45
    image_enhancement_min_ssim: float = 0.72
    image_enhancement_max_mean_abs_diff: float = 38.0
    image_enhancement_max_luma_shift: float = 45.0
    image_enhancement_max_color_shift: float = 16.0
    image_enhancement_max_noise_increase: float = 6.0
    image_enhancement_max_clipping_increase: float = 0.08
    image_enhancement_max_alternatives: int = 3

    # Geolocation
    gps_neighbourhood_frames: int = 6
    gps_diagnostic_windows: list[int] = [5, 6, 15, 30, 60]
    gps_cluster_radius_meters: float = 5.0
    gps_max_dispersion_meters: float = 15.0
    gps_min_dominant_support_ratio: float = 0.45
    gps_competing_ambiguity_margin: float = 0.15
    gps_jump_threshold_meters: float = 12.0
    gps_conflict_distance_meters: float = 3.0
    gps_allow_cross_clip_window: bool = True
    gps_cross_clip_max_gap_seconds: float = 5.0

    # Export settings
    excel_thumbnail_width: int = 160
    excel_thumbnail_height: int = 120
    excel_embed_thumbnails: bool = True

    # Logging
    log_level: str = "INFO"

    @field_validator(
        "database_path",
        "project_root",
        "raw_data_dir",
        "processed_data_dir",
        "output_dir",
        "models_dir",
        "configs_dir",
        "logs_dir",
        "models_config_path",
        "excel_column_mapping_path",
        mode="after",
    )
    @classmethod
    def _resolve_project_relative_path(cls, value: Path) -> Path:
        expanded = value.expanduser()
        if expanded.is_absolute():
            return expanded.resolve()
        return (PROJECT_ROOT / expanded).resolve()

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
