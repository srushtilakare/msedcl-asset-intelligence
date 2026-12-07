
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship,
)

from backend.app.database.session import Base


def generate_id() -> str:
    return str(uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ==========================================
# SUBSTATION TABLE
# ==========================================

class Substation(Base):

    __tablename__ = "substations"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=generate_id,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        unique=True,
    )

    code: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
    )

    feeders: Mapped[list["Feeder"]] = relationship(
        back_populates="substation",
    )


# ==========================================
# FEEDER TABLE
# ==========================================

class Feeder(Base):

    __tablename__ = "feeders"

    __table_args__ = (
        UniqueConstraint(
            "substation_id",
            "name",
            name="uq_feeder_substation_name",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=generate_id,
    )

    substation_id: Mapped[str] = mapped_column(
        ForeignKey("substations.id"),
        nullable=False,
        index=True,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    code: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
    )

    substation: Mapped["Substation"] = relationship(
        back_populates="feeders",
    )

    workspaces: Mapped[list["SurveyWorkspace"]] = relationship(
        back_populates="feeder",
    )


# ==========================================
# HT / LT WORKSPACE TABLE
# ==========================================

class SurveyWorkspace(Base):

    __tablename__ = "survey_workspaces"

    __table_args__ = (
        UniqueConstraint(
            "feeder_id",
            "network_type",
            name="uq_feeder_network_type",
        ),
        CheckConstraint(
            "network_type IN ('HT', 'LT')",
            name="ck_network_type",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=generate_id,
    )

    feeder_id: Mapped[str] = mapped_column(
        ForeignKey("feeders.id"),
        nullable=False,
        index=True,
    )

    network_type: Mapped[str] = mapped_column(
        String(2),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
    )

    feeder: Mapped["Feeder"] = relationship(
        back_populates="workspaces",
    )

    survey_runs: Mapped[list["SurveyRun"]] = relationship(
        back_populates="workspace",
    )


# ==========================================
# SURVEY RUN TABLE
# ==========================================

class SurveyRun(Base):

    __tablename__ = "survey_runs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=generate_id,
    )

    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("survey_workspaces.id"),
        nullable=False,
        index=True,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    source_folder: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    input_type: Mapped[str] = mapped_column(
        String(32),
        default="video_srt",
        nullable=False,
    )

    image_processing_mode: Mapped[str | None] = mapped_column(
        String(40),
        nullable=True,
    )

    recursive_scan: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(50),
        default="created",
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
    )

    workspace: Mapped["SurveyWorkspace"] = relationship(
        back_populates="survey_runs",
    )

    source_files: Mapped[list["SourceFile"]] = relationship(
        back_populates="survey_run",
        cascade="all, delete-orphan",
    )

    recording_sessions: Mapped[list["RecordingSessionRecord"]] = relationship(
        back_populates="survey_run",
        cascade="all, delete-orphan",
    )

    processing_jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="survey_run",
        cascade="all, delete-orphan",
    )

    physical_assets: Mapped[list["PhysicalAsset"]] = relationship(
        back_populates="survey_run",
        cascade="all, delete-orphan",
    )

    export_artifacts: Mapped[list["ExportArtifact"]] = relationship(
        back_populates="survey_run",
        cascade="all, delete-orphan",
    )


# ==========================================
# SOURCE FILES & PAIRS
# ==========================================

class SourceFile(Base):

    __tablename__ = "source_files"

    __table_args__ = (
        UniqueConstraint(
            "survey_run_id",
            "file_path",
            name="uq_source_file_run_path",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)  # video | srt
    filename: Mapped[str] = mapped_column(String(300), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    recording_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    validation_status: Mapped[str] = mapped_column(String(50), default="valid", nullable=False)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    survey_run: Mapped["SurveyRun"] = relationship(back_populates="source_files")


class RecordingSessionRecord(Base):

    __tablename__ = "recording_sessions"

    __table_args__ = (
        UniqueConstraint(
            "survey_run_id",
            "session_code",
            name="uq_session_run_code",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_code: Mapped[str] = mapped_column(String(64), nullable=False)
    session_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[str | None] = mapped_column(String(64), nullable=True)
    end_time: Mapped[str | None] = mapped_column(String(64), nullable=True)
    total_duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stream_copy_compatible: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    merged_video_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    master_srt_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    master_telemetry_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    frame_mapping_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="created", nullable=False)
    manifest_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    survey_run: Mapped["SurveyRun"] = relationship(back_populates="recording_sessions")
    pairs: Mapped[list["VideoSrtPairRecord"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
    )


class VideoSrtPairRecord(Base):

    __tablename__ = "video_srt_pairs"

    __table_args__ = (
        UniqueConstraint(
            "survey_run_id",
            "pair_index",
            name="uq_pair_run_index",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[str | None] = mapped_column(
        ForeignKey("recording_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    pair_index: Mapped[int] = mapped_column(Integer, nullable=False)
    filename: Mapped[str] = mapped_column(String(300), nullable=False)
    video_file_id: Mapped[str | None] = mapped_column(
        ForeignKey("source_files.id", ondelete="SET NULL"),
        nullable=True,
    )
    srt_file_id: Mapped[str | None] = mapped_column(
        ForeignKey("source_files.id", ondelete="SET NULL"),
        nullable=True,
    )
    video_path: Mapped[str] = mapped_column(Text, nullable=False)
    srt_path: Mapped[str] = mapped_column(Text, nullable=False)
    recording_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="valid", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    session: Mapped["RecordingSessionRecord | None"] = relationship(back_populates="pairs")


# ==========================================
# PROCESSING JOBS & STAGES
# ==========================================

class ProcessingJob(Base):

    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    mode: Mapped[str] = mapped_column(String(50), default="full", nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="pending", nullable=False, index=True)
    device: Mapped[str] = mapped_column(String(32), default="cpu", nullable=False)
    sample_interval: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_stage: Mapped[str | None] = mapped_column(String(100), nullable=True)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    survey_run: Mapped["SurveyRun"] = relationship(back_populates="processing_jobs")
    stages: Mapped[list["ProcessingStageResult"]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="ProcessingStageResult.stage_order",
    )


class ProcessingStageResult(Base):

    __tablename__ = "processing_stage_results"

    __table_args__ = (
        UniqueConstraint(
            "job_id",
            "stage_name",
            name="uq_job_stage_name",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    job_id: Mapped[str] = mapped_column(
        ForeignKey("processing_jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    stage_name: Mapped[str] = mapped_column(String(100), nullable=False)
    stage_order: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="pending", nullable=False)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    input_refs_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_refs_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    stats_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    job: Mapped["ProcessingJob"] = relationship(back_populates="stages")


# ==========================================
# TRACKS, PHYSICAL ASSETS, GEOLOCATION, CLASSIFICATION
# ==========================================

class DetectedAssetTrack(Base):

    __tablename__ = "detected_asset_tracks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[str | None] = mapped_column(
        ForeignKey("recording_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    track_number: Mapped[int] = mapped_column(Integer, nullable=False)
    start_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    end_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    start_timestamp_ms: Mapped[float] = mapped_column(Float, nullable=False)
    end_timestamp_ms: Mapped[float] = mapped_column(Float, nullable=False)
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    max_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    is_confirmed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    observations_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class PhysicalAsset(Base):

    __tablename__ = "physical_assets"

    __table_args__ = (
        UniqueConstraint(
            "survey_run_id",
            "asset_code",
            name="uq_asset_run_code",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[str | None] = mapped_column(
        ForeignKey("recording_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    asset_code: Mapped[str] = mapped_column(String(64), nullable=False)
    supporting_track_ids_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    association_status: Mapped[str] = mapped_column(String(50), default="confident", nullable=False)
    predicted_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    detection_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    classification_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    coordinate_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    coordinate_status: Mapped[str] = mapped_column(String(50), default="unavailable", nullable=False)
    coordinate_quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_dispersion_meters: Mapped[float | None] = mapped_column(Float, nullable=True)
    pole_material: Mapped[str | None] = mapped_column(String(100), nullable=True)
    top_view_image_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    classification_image_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_video: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_srt: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    global_frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    recording_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="video_srt", nullable=False)
    source_image_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_image_filename: Mapped[str | None] = mapped_column(String(300), nullable=True)
    capture_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    coordinate_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    coordinate_provenance_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    review_required: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    detection_model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    classification_model_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, onupdate=utc_now)

    survey_run: Mapped["SurveyRun"] = relationship(back_populates="physical_assets")
    selected_observations: Mapped[list["SelectedObservation"]] = relationship(
        back_populates="physical_asset",
        cascade="all, delete-orphan",
    )
    geolocation_estimates: Mapped[list["GeolocationEstimate"]] = relationship(
        back_populates="physical_asset",
        cascade="all, delete-orphan",
    )
    classification_results: Mapped[list["ClassificationResultRecord"]] = relationship(
        back_populates="physical_asset",
        cascade="all, delete-orphan",
    )
    attribute_predictions: Mapped[list["AttributePredictionRecord"]] = relationship(
        back_populates="physical_asset",
        cascade="all, delete-orphan",
    )
    review_records: Mapped[list["ReviewRecord"]] = relationship(
        back_populates="physical_asset",
        cascade="all, delete-orphan",
    )

    @property
    def material_confidence(self) -> float | None:
        for ap in self.attribute_predictions or []:
            if ap.attribute_name == "pole_material":
                return ap.confidence
        return None


class SelectedObservation(Base):

    __tablename__ = "selected_observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    physical_asset_id: Mapped[str] = mapped_column(
        ForeignKey("physical_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    view_type: Mapped[str] = mapped_column(String(50), nullable=False)  # top_view | classification_view | full_view
    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    playback_timestamp: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_video: Mapped[str | None] = mapped_column(Text, nullable=True)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False)
    detection_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    suitability_score: Mapped[float] = mapped_column(Float, nullable=False)
    selection_method: Mapped[str] = mapped_column(String(100), nullable=False)
    image_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    requires_review: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    physical_asset: Mapped["PhysicalAsset"] = relationship(back_populates="selected_observations")


class GeolocationEstimate(Base):

    __tablename__ = "geolocation_estimates"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    physical_asset_id: Mapped[str] = mapped_column(
        ForeignKey("physical_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    coordinate_method: Mapped[str] = mapped_column(String(64), nullable=False)
    coordinate_status: Mapped[str] = mapped_column(String(50), nullable=False)
    selected_frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    selected_telemetry_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_video: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_srt: Mapped[str | None] = mapped_column(Text, nullable=True)
    gps_neighbourhood_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gps_repeat_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gps_cluster_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gps_dispersion_meters: Mapped[float | None] = mapped_column(Float, nullable=True)
    top_view_suitability: Mapped[float | None] = mapped_column(Float, nullable=True)
    coordinate_quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    review_required: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    diagnostics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    physical_asset: Mapped["PhysicalAsset"] = relationship(back_populates="geolocation_estimates")


class ClassificationResultRecord(Base):

    __tablename__ = "classification_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    physical_asset_id: Mapped[str] = mapped_column(
        ForeignKey("physical_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    predicted_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    probabilities_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    used_top_region: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    observations_used: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    contextual_mismatch: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    review_required: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    physical_asset: Mapped["PhysicalAsset"] = relationship(back_populates="classification_results")


class AttributePredictionRecord(Base):

    __tablename__ = "attribute_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    physical_asset_id: Mapped[str] = mapped_column(
        ForeignKey("physical_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    attribute_name: Mapped[str] = mapped_column(String(100), nullable=False)
    predicted_value: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    availability_status: Mapped[str] = mapped_column(String(50), nullable=False)
    supporting_observation: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    physical_asset: Mapped["PhysicalAsset"] = relationship(back_populates="attribute_predictions")


class ReviewRecord(Base):

    __tablename__ = "review_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    physical_asset_id: Mapped[str] = mapped_column(
        ForeignKey("physical_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reviewer: Mapped[str] = mapped_column(String(150), nullable=False)
    decision: Mapped[str] = mapped_column(String(50), nullable=False)  # approved | corrected | rejected
    reviewed_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    reviewed_latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    reviewed_longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    reviewed_material: Mapped[str | None] = mapped_column(String(100), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    physical_asset: Mapped["PhysicalAsset"] = relationship(back_populates="review_records")


class ExportArtifact(Base):

    __tablename__ = "export_artifacts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_id)
    survey_run_id: Mapped[str] = mapped_column(
        ForeignKey("survey_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    format: Mapped[str] = mapped_column(String(32), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    record_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    survey_run: Mapped["SurveyRun"] = relationship(back_populates="export_artifacts")
