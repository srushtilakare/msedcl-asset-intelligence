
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
    inference_resize_width: int | None = None
    save_evidence_frames: bool = True

    # AI inference & detection
    inference_device: str = "cpu"
    default_detection_runtime: str = "auto"
    cpu_inference_threads: int | None = None
    detection_confidence_threshold: float = 0.25
    detection_iou_threshold: float = 0.45
    detection_tile_size: int | None = None
    detection_tile_overlap: float = 0.2

    # Annotated inference video output
    annotated_video_resolution: str = "720p"
    annotated_video_mode: str = "sampled_inference"
    annotated_video_timing_mode: str = "source_duration"

    # Multi-object tracking & physical asset association
    tracker_type: str = "bytetrack"
    tracker_max_age_frames: int = 30
    tracker_min_hits: int = 2
    tracker_iou_threshold: float = 0.3
    cross_clip_max_gap_seconds: float = 5.0
    cross_clip_spatial_threshold_meters: float = 30.0

    # Observation selection
    top_view_min_suitability_score: float = 0.45
    top_view_center_weight: float = 0.35

    # Classification
    classification_min_confidence: float = 0.60
    classification_low_margin_threshold: float = 0.15

    # Geolocation
    gps_neighbourhood_frames: int = 6
    gps_diagnostic_windows: list[int] = [15, 30, 60]
    gps_cluster_radius_meters: float = 5.0
    gps_max_dispersion_meters: float = 15.0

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
