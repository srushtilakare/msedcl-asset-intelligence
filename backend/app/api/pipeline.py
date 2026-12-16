"""FastAPI endpoints for survey processing, streaming video/telemetry, assets, review, exports, and diagnostics."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Annotated, Any, Literal

import cv2
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, selectinload

from backend.app.core.config import settings
from backend.app.database.models import (
    ExportArtifact,
    Feeder,
    PhysicalAsset,
    ProcessingJob,
    RecordingSessionRecord,
    SelectedObservation,
    Substation,
    SurveyRun,
    SurveyWorkspace,
)
from backend.app.database.session import get_db
from backend.app.engines.export.excel_exporter import load_excel_column_mapping
from backend.app.engines.geolocation.geo_utils import haversine_meters, is_valid_coordinate
from backend.app.engines.input.folder_scanner import (
    SRT_EXTENSIONS,
    VIDEO_EXTENSIONS,
    save_input_manifest,
    scan_input_folder,
)
from backend.app.engines.input.image_scanner import (
    save_image_input_validation_report,
    scan_image_folder,
)
from backend.app.engines.models.config_loader import ModelConfigError, load_models_config
from backend.app.engines.models.registry import ModelRegistry, resolve_inference_device
from backend.app.engines.models.runtime_utils import detect_cpu_topology, get_runtime_capabilities
from backend.app.engines.video.annotated_video import (
    CATEGORY_COLOR_LEGEND,
    _concat_mp4_segments_lossless,
    inspect_survey_reconstruction_readiness,
    reconstruct_annotated_video_from_artifacts,
)
from backend.app.engines.video.frame_processor import estimate_sampled_frames
from backend.app.engines.video.metadata import extract_video_metadata
from backend.app.engines.video.merger import _escape_concat_path
from backend.app.repositories import pipeline_repository as repo
from backend.app.workers.live_preview import live_inference_store
from backend.app.schemas.pipeline import (
    ExportArtifactResponse,
    InputFolderRequest,
    ManualReviewRequest,
    PhysicalAssetSummaryResponse,
    ProcessingJobResponse,
    ProcessSurveyRequest,
    RegenerateExportsRequest,
    RuntimeSettingsUpdate,
)
from backend.app.schemas.survey import SurveyRunResponse
from backend.app.workers.pipeline_worker import DuplicateJobError, pipeline_worker

router = APIRouter(tags=["Pipeline & Assets"])

DBSession = Annotated[Session, Depends(get_db)]

_BLOCKED_SYSTEM_PREFIXES = (
    "c:\\windows",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\programdata",
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/usr",
    "/bin",
    "/sbin",
)


def _get_survey_or_404(db: Session, survey_id: str) -> SurveyRun:
    run = db.get(SurveyRun, survey_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Survey run not found.")
    return run


def _is_path_permitted(resolved: Path) -> bool:
    norm = str(resolved).lower()
    if any(norm == p or norm.startswith(p + os.sep) for p in _BLOCKED_SYSTEM_PREFIXES):
        return False
    roots = settings.allowed_input_roots
    if roots:
        for root_str in roots:
            root = Path(root_str).expanduser().resolve()
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False
    return True


def _resolve_safe_directory(folder_path: str) -> Path:
    try:
        resolved = Path(folder_path).expanduser().resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid folder path: {exc}") from exc
    if not _is_path_permitted(resolved):
        raise HTTPException(
            status_code=403,
            detail="Access denied: folder lies in a restricted system path or outside allowed_input_roots.",
        )
    if not resolved.exists():
        raise HTTPException(status_code=400, detail=f"Folder does not exist: {resolved}")
    if not resolved.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {resolved}")
    return resolved


def _ensure_within_base(target: Path, base: Path) -> Path:
    resolved_target = target.resolve()
    resolved_base = base.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Access denied: requested file lies outside authorized directory.",
        ) from exc
    if not resolved_target.is_file():
        raise HTTPException(status_code=404, detail="Requested artifact file not found.")
    return resolved_target


def _get_session_factory_from_db(db: Session):
    from sqlalchemy.orm import sessionmaker

    return sessionmaker(bind=db.get_bind(), autoflush=False, expire_on_commit=False)


def _extract_job_config(payload: ProcessSurveyRequest) -> dict[str, Any]:
    return {
        "mode": payload.mode,
        "sample_interval": payload.sample_interval,
        "target_sampling_fps": payload.target_sampling_fps,
        "sampling_mode": payload.sampling_mode,
        "adaptive_boost_fps": payload.adaptive_boost_fps,
        "adaptive_recovery_enabled": payload.adaptive_recovery_enabled,
        "adaptive_sampling_profile": payload.adaptive_sampling_profile,
        "adaptive_primary_fps": payload.adaptive_primary_fps,
        "adaptive_recovery_fps": payload.adaptive_recovery_fps,
        "adaptive_max_additional_budget_ratio": payload.adaptive_max_additional_budget_ratio,
        "adaptive_max_recovery_window_seconds": payload.adaptive_max_recovery_window_seconds,
        "adaptive_low_conf_threshold": payload.adaptive_low_conf_threshold,
        "adaptive_empty_interval_seconds": payload.adaptive_empty_interval_seconds,
        "adaptive_boundary_recovery_enabled": payload.adaptive_boundary_recovery_enabled,
        "adaptive_max_inference_retries": payload.adaptive_max_inference_retries,
        "detection_runtime": payload.detection_runtime,
        "annotated_video_resolution": payload.annotated_video_resolution,
        "annotated_video_mode": payload.annotated_video_mode,
        "annotated_video_timing_mode": payload.annotated_video_timing_mode,
        "annotated_video_segment_frames": payload.annotated_video_segment_frames,
        "detection_confidence_threshold": payload.detection_confidence_threshold,
        "detection_strong_confidence_threshold": getattr(payload, "detection_strong_confidence_threshold", None),
        "detection_candidate_collection_threshold": payload.detection_candidate_collection_threshold,
        "detection_filtering_mode": payload.detection_filtering_mode,
        "classification_confidence_threshold": payload.classification_confidence_threshold,
        "detection_image_size": payload.detection_image_size,
        "detection_max_detections": payload.detection_max_detections,
        "detection_batch_size": payload.detection_batch_size,
        "high_res_recovery_enabled": payload.high_res_recovery_enabled,
        "secondary_high_res_imgsz": payload.secondary_high_res_imgsz,
        "tiled_inference_enabled": payload.tiled_inference_enabled,
        "tile_width": payload.tile_width,
        "tile_height": payload.tile_height,
        "tile_overlap_x": payload.tile_overlap_x,
        "tile_overlap_y": payload.tile_overlap_y,
        "secondary_max_frames": payload.secondary_max_frames,
        "secondary_max_model_calls": payload.secondary_max_model_calls,
        "secondary_max_tiles_per_frame": payload.secondary_max_tiles_per_frame,
        "tile_confidence_threshold": payload.tile_confidence_threshold,
        "secondary_exploration_budget_ratio": payload.secondary_exploration_budget_ratio,
        "secondary_low_conf_threshold": payload.secondary_low_conf_threshold,
        "secondary_small_bbox_area_ratio": payload.secondary_small_bbox_area_ratio,
        "secondary_empty_interval_seconds": payload.secondary_empty_interval_seconds,
        "crop_padding": payload.crop_padding,
        "max_duration_seconds": payload.max_duration_seconds,
        "max_frames": payload.max_frames,
        "live_preview_interval_ms": payload.live_preview_interval_ms,
        "session_max_temporal_gap_seconds": payload.session_max_temporal_gap_seconds,
        "session_max_spatial_gap_meters": payload.session_max_spatial_gap_meters,
        "video_merge_fallback_strategy": payload.video_merge_fallback_strategy,
        "sync_tolerance_ms": payload.sync_tolerance_ms,
        "gps_neighbourhood_frames": payload.gps_neighbourhood_frames,
        "gps_cluster_radius_meters": payload.gps_cluster_radius_meters,
        "gps_jump_threshold_meters": payload.gps_jump_threshold_meters,
        "gps_conflict_distance_meters": payload.gps_conflict_distance_meters,
        "top_view_min_suitability_score": payload.top_view_min_suitability_score,
        "top_view_nadir_pitch_tolerance_deg": payload.top_view_nadir_pitch_tolerance_deg,
        "top_view_max_alternatives": payload.top_view_max_alternatives,
        "full_view_min_quality_score": payload.full_view_min_quality_score,
        "full_view_max_alternatives": payload.full_view_max_alternatives,
        "full_view_crop_padding": payload.full_view_crop_padding,
        "tracker_max_age_frames": payload.tracker_max_age_frames,
        "tracker_max_age_seconds": payload.tracker_max_age_seconds,
        "tracker_iou_threshold": payload.tracker_iou_threshold,
        "tracker_high_conf_threshold": payload.tracker_high_conf_threshold,
        "tracker_low_conf_threshold": payload.tracker_low_conf_threshold,
        "tracker_candidate_min_confidence": payload.tracker_candidate_min_confidence,
        "tracker_allow_low_confidence_new_tracks": payload.tracker_allow_low_confidence_new_tracks,
        "tracklet_association_enabled": payload.tracklet_association_enabled,
        "tracklet_cross_clip_enabled": payload.tracklet_cross_clip_enabled,
        "tracklet_within_clip_max_gap_seconds": payload.tracklet_within_clip_max_gap_seconds,
        "tracklet_cross_clip_max_gap_seconds": payload.tracklet_cross_clip_max_gap_seconds,
        "tracklet_min_evidence_factors": payload.tracklet_min_evidence_factors,
        "tracklet_auto_accept_threshold": payload.tracklet_auto_accept_threshold,
        "tracklet_ambiguity_margin": payload.tracklet_ambiguity_margin,
        "tracklet_use_appearance_descriptor": payload.tracklet_use_appearance_descriptor,
        "conflict_safe_asset_grouping_enabled": payload.conflict_safe_asset_grouping_enabled,
        "asset_grouping_auto_merge_enabled": payload.asset_grouping_auto_merge_enabled,
        "asset_grouping_min_meaningful_evidence": payload.asset_grouping_min_meaningful_evidence,
        "asset_grouping_auto_merge_threshold": payload.asset_grouping_auto_merge_threshold,
        "asset_grouping_ambiguity_margin": payload.asset_grouping_ambiguity_margin,
        "asset_grouping_retain_unconfirmed": payload.asset_grouping_retain_unconfirmed,
        "enable_optional_attributes": payload.enable_optional_attributes,
        "image_enhancement_enabled": payload.image_enhancement_enabled,
        "image_enhancement_profile": payload.image_enhancement_profile,
        "classification_input_policy": payload.classification_input_policy,
        "image_enhancement_max_operations": payload.image_enhancement_max_operations,
        "image_enhancement_retain_artifacts": payload.image_enhancement_retain_artifacts,
        "classification_profile": payload.classification_profile,
        "multi_observation_classification_enabled": payload.multi_observation_classification_enabled,
        "classification_max_observations": payload.classification_max_observations,
        "classification_fusion_method": payload.classification_fusion_method,
        "input_type": payload.input_type,
        "image_processing_mode": payload.image_processing_mode,
        "recursive_scan": payload.recursive_scan,
        "image_gps_extraction_enabled": payload.image_gps_extraction_enabled,
        "image_duplicate_check_enabled": payload.image_duplicate_check_enabled,
        "image_verification_enabled": payload.image_verification_enabled,
        "image_detection_enabled": payload.image_detection_enabled,
        "image_batch_size": payload.image_batch_size,
        "image_gps_conflict_threshold_meters": payload.image_gps_conflict_threshold_meters,
        "image_duplicate_similarity_threshold": payload.image_duplicate_similarity_threshold,
        "image_duplicate_gps_radius_meters": payload.image_duplicate_gps_radius_meters,
        "dji_top_view_pitch_min": payload.dji_top_view_pitch_min,
        "dji_top_view_pitch_max": payload.dji_top_view_pitch_max,
        "dji_association_max_time_gap_seconds": payload.dji_association_max_time_gap_seconds,
        "dji_association_max_spatial_gap_meters": payload.dji_association_max_spatial_gap_meters,
        "dji_session_gap_seconds": payload.dji_session_gap_seconds,
        "dji_min_group_association_score": payload.dji_min_group_association_score,
        "dji_grouping_preview_only": payload.dji_grouping_preview_only,
    }


def _stream_file_with_range(file_path: Path, request: Request, media_type: str = "video/mp4"):
    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    chunk_size = 1024 * 1024  # 1 MB chunks for low RAM usage

    def iter_bytes(start: int, end: int):
        with file_path.open("rb") as fh:
            fh.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = fh.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    if range_header and range_header.startswith("bytes="):
        spec = range_header.replace("bytes=", "").strip()
        parts = spec.split("-", 1)
        try:
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if parts[1] else file_size - 1
        except ValueError as exc:
            raise HTTPException(status_code=416, detail="Invalid Range header.") from exc
        if start >= file_size or end < start:
            raise HTTPException(status_code=416, detail="Requested range not satisfiable.")
        end = min(end, file_size - 1)
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(end - start + 1),
        }
        return StreamingResponse(
            iter_bytes(start, end),
            status_code=206,
            media_type=media_type,
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
    }
    return StreamingResponse(
        iter_bytes(0, max(0, file_size - 1)),
        status_code=200,
        media_type=media_type,
        headers=headers,
    )


# ==========================================
# DASHBOARD & SURVEY DIRECTORY ENDPOINTS
# ==========================================

@router.get("/dashboard")
def get_dashboard_summary(db: DBSession):
    substations_count = db.scalar(select(func.count(Substation.id))) or 0
    feeders_count = db.scalar(select(func.count(Feeder.id))) or 0
    workspaces_count = db.scalar(select(func.count(SurveyWorkspace.id))) or 0
    ht_workspaces = (
        db.scalar(select(func.count(SurveyWorkspace.id)).where(SurveyWorkspace.network_type == "HT"))
        or 0
    )
    lt_workspaces = (
        db.scalar(select(func.count(SurveyWorkspace.id)).where(SurveyWorkspace.network_type == "LT"))
        or 0
    )
    surveys_count = db.scalar(select(func.count(SurveyRun.id))) or 0
    active_jobs = (
        db.scalar(
            select(func.count(ProcessingJob.id)).where(
                ProcessingJob.status.in_(["pending", "running"])
            )
        )
        or 0
    )
    completed_jobs = (
        db.scalar(select(func.count(ProcessingJob.id)).where(ProcessingJob.status == "completed"))
        or 0
    )
    failed_or_blocked_jobs = (
        db.scalar(
            select(func.count(ProcessingJob.id)).where(
                ProcessingJob.status.in_(["failed", "blocked"])
            )
        )
        or 0
    )
    total_assets = db.scalar(select(func.count(PhysicalAsset.id))) or 0
    review_assets = (
        db.scalar(
            select(func.count(PhysicalAsset.id)).where(PhysicalAsset.review_required.is_(True))
        )
        or 0
    )

    recent_runs = db.scalars(
        select(SurveyRun)
        .options(
            selectinload(SurveyRun.workspace)
            .selectinload(SurveyWorkspace.feeder)
            .selectinload(Feeder.substation),
            selectinload(SurveyRun.processing_jobs),
        )
        .order_by(SurveyRun.created_at.desc())
        .limit(8)
    ).all()

    recent_activity = []
    for run in recent_runs:
        ws = run.workspace
        fdr = ws.feeder
        sub = fdr.substation
        latest_job = sorted(run.processing_jobs, key=lambda j: j.created_at, reverse=True)
        lj = latest_job[0] if latest_job else None
        recent_activity.append(
            {
                "survey_id": run.id,
                "survey_name": run.name,
                "status": run.status,
                "source_folder": run.source_folder,
                "created_at": run.created_at.isoformat(),
                "substation_id": sub.id,
                "substation_name": sub.name,
                "feeder_id": fdr.id,
                "feeder_name": fdr.name,
                "workspace_id": ws.id,
                "network_type": ws.network_type,
                "latest_job_id": lj.id if lj else None,
                "latest_job_status": lj.status if lj else None,
                "latest_job_mode": lj.mode if lj else None,
                "latest_job_progress": lj.progress_percent if lj else None,
            }
        )

    ffmpeg_ok = shutil.which(settings.ffmpeg_path) is not None
    ffprobe_ok = shutil.which(settings.ffprobe_path) is not None
    model_avail = ModelRegistry(device=settings.inference_device).check_availability()

    return {
        "counts": {
            "substations": substations_count,
            "feeders": feeders_count,
            "workspaces": workspaces_count,
            "ht_workspaces": ht_workspaces,
            "lt_workspaces": lt_workspaces,
            "survey_runs": surveys_count,
            "active_jobs": active_jobs,
            "completed_jobs": completed_jobs,
            "failed_or_blocked_jobs": failed_or_blocked_jobs,
            "identified_assets": total_assets,
            "review_required_assets": review_assets,
        },
        "system": {
            "backend_status": "healthy" if (ffmpeg_ok and ffprobe_ok) else "degraded",
            "ffmpeg_available": ffmpeg_ok,
            "ffprobe_available": ffprobe_ok,
            "inference_device": settings.inference_device,
            "resolved_device": resolve_inference_device(settings.inference_device),
            "model_inference_ready": model_avail["inference_ready"],
            "required_models_missing": model_avail["required_missing"],
        },
        "recent_surveys": recent_activity,
    }


@router.get("/surveys")
def list_all_surveys(db: DBSession):
    runs = db.scalars(
        select(SurveyRun)
        .options(
            selectinload(SurveyRun.workspace)
            .selectinload(SurveyWorkspace.feeder)
            .selectinload(Feeder.substation),
            selectinload(SurveyRun.processing_jobs),
            selectinload(SurveyRun.physical_assets),
            selectinload(SurveyRun.export_artifacts),
        )
        .order_by(SurveyRun.created_at.desc())
    ).all()

    items = []
    for run in runs:
        ws = run.workspace
        fdr = ws.feeder
        sub = fdr.substation
        jobs = sorted(run.processing_jobs, key=lambda j: j.created_at, reverse=True)
        lj = jobs[0] if jobs else None
        items.append(
            {
                "id": run.id,
                "name": run.name,
                "status": run.status,
                "source_folder": run.source_folder,
                "input_type": getattr(run, "input_type", "video_srt"),
                "image_processing_mode": getattr(run, "image_processing_mode", None),
                "recursive_scan": bool(getattr(run, "recursive_scan", True)),
                "created_at": run.created_at.isoformat(),
                "workspace_id": ws.id,
                "network_type": ws.network_type,
                "feeder_id": fdr.id,
                "feeder_name": fdr.name,
                "feeder_code": fdr.code,
                "substation_id": sub.id,
                "substation_name": sub.name,
                "substation_code": sub.code,
                "asset_count": len(run.physical_assets),
                "export_count": len(run.export_artifacts),
                "latest_job": (
                    {
                        "id": lj.id,
                        "mode": lj.mode,
                        "status": lj.status,
                        "progress_percent": lj.progress_percent,
                        "current_stage": lj.current_stage,
                        "error_message": lj.error_message,
                        "created_at": lj.created_at.isoformat(),
                    }
                    if lj
                    else None
                ),
            }
        )
    return items


@router.get("/surveys/{survey_id}")
def get_survey_details(survey_id: str, db: DBSession):
    ctx = repo.get_survey_context(db, survey_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail="Survey run not found.")
    run: SurveyRun = ctx["survey_run"]
    ws: SurveyWorkspace = ctx["workspace"]
    fdr: Feeder = ctx["feeder"]
    sub: Substation = ctx["substation"]

    jobs = db.scalars(
        select(ProcessingJob)
        .where(ProcessingJob.survey_run_id == survey_id)
        .options(selectinload(ProcessingJob.stages))
        .order_by(ProcessingJob.created_at.desc())
    ).all()
    sessions_count = (
        db.scalar(
            select(func.count(RecordingSessionRecord.id)).where(
                RecordingSessionRecord.survey_run_id == survey_id
            )
        )
        or 0
    )
    asset_count = (
        db.scalar(
            select(func.count(PhysicalAsset.id)).where(PhysicalAsset.survey_run_id == survey_id)
        )
        or 0
    )
    review_count = (
        db.scalar(
            select(func.count(PhysicalAsset.id)).where(
                PhysicalAsset.survey_run_id == survey_id,
                PhysicalAsset.review_required.is_(True),
            )
        )
        or 0
    )
    exports = db.scalars(
        select(ExportArtifact).where(ExportArtifact.survey_run_id == survey_id)
    ).all()

    return {
        "id": run.id,
        "name": run.name,
        "status": run.status,
        "source_folder": run.source_folder,
        "input_type": getattr(run, "input_type", "video_srt"),
        "image_processing_mode": getattr(run, "image_processing_mode", None),
        "recursive_scan": bool(getattr(run, "recursive_scan", True)),
        "created_at": run.created_at.isoformat(),
        "workspace": {
            "id": ws.id,
            "network_type": ws.network_type,
        },
        "feeder": {
            "id": fdr.id,
            "name": fdr.name,
            "code": fdr.code,
        },
        "substation": {
            "id": sub.id,
            "name": sub.name,
            "code": sub.code,
        },
        "sessions_count": sessions_count,
        "asset_count": asset_count,
        "review_required_count": review_count,
        "exports": [
            {
                "id": e.id,
                "format": e.format,
                "file_path": e.file_path,
                "file_size_bytes": e.file_size_bytes,
                "record_count": e.record_count,
                "created_at": e.created_at.isoformat(),
            }
            for e in exports
        ],
        "latest_job": (
            ProcessingJobResponse.model_validate(jobs[0]).model_dump()
            if jobs
            else None
        ),
    }


@router.get("/filesystem/browse")
def browse_local_directories(path: str | None = None):
    """Secure backend directory browser for selecting local drone survey folders."""
    default_root = settings.raw_data_dir.resolve()
    if not path:
        target = default_root if default_root.exists() else settings.project_root.resolve()
    else:
        target = _resolve_safe_directory(path)

    subdirs = []
    video_count = 0
    srt_count = 0
    try:
        for entry in sorted(target.iterdir(), key=lambda p: p.name.casefold()):
            if entry.is_dir():
                if not _is_path_permitted(entry.resolve()):
                    continue
                subdirs.append({"name": entry.name, "path": str(entry.resolve())})
            elif entry.is_file():
                ext = entry.suffix.lower()
                if ext in VIDEO_EXTENSIONS:
                    video_count += 1
                elif ext in SRT_EXTENSIONS:
                    srt_count += 1
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Permission denied reading {target}: {exc}") from exc

    parent = target.parent.resolve()
    parent_path = str(parent) if parent != target and _is_path_permitted(parent) else None

    quick_roots: list[dict[str, str]] = []
    if settings.raw_data_dir.exists():
        quick_roots.append({"label": "Project Raw Data", "path": str(settings.raw_data_dir.resolve())})
    for r in settings.allowed_input_roots:
        rp = Path(r).expanduser().resolve()
        if rp.exists():
            quick_roots.append({"label": rp.name or str(rp), "path": str(rp)})
    if not settings.allowed_input_roots and os.name == "nt":
        for drive_letter in "CDEFGH":
            dp = Path(f"{drive_letter}:\\")
            if dp.exists():
                quick_roots.append({"label": f"{drive_letter}:\\", "path": str(dp)})

    return {
        "current_path": str(target),
        "parent_path": parent_path,
        "video_files_in_dir": video_count,
        "srt_files_in_dir": srt_count,
        "directories": subdirs,
        "quick_roots": quick_roots,
        "restricted_roots": settings.allowed_input_roots,
    }


# ==========================================
# INPUT REGISTRATION & VALIDATION
# ==========================================

@router.post("/surveys/{survey_id}/input-folder", response_model=SurveyRunResponse)
def register_survey_input_folder(
    survey_id: str,
    payload: InputFolderRequest,
    db: DBSession,
):
    _get_survey_or_404(db, survey_id)
    resolved = _resolve_safe_directory(payload.folder_path)
    return repo.register_source_folder(
        db,
        survey_id,
        str(resolved),
        input_type=payload.input_type,
        image_processing_mode=payload.image_processing_mode,
        recursive_scan=payload.recursive_scan,
    )


@router.post("/surveys/{survey_id}/scan")
def scan_survey_input(
    survey_id: str,
    db: DBSession,
    recursive: bool | None = Query(default=None),
    image_processing_mode: str | None = Query(default=None),
):
    run = _get_survey_or_404(db, survey_id)
    if not run.source_folder:
        raise HTTPException(status_code=400, detail="Survey run has no registered input folder.")
    _resolve_safe_directory(run.source_folder)

    if getattr(run, "input_type", "video_srt") == "geotagged_images":
        eff_rec = bool(recursive) if recursive is not None else bool(getattr(run, "recursive_scan", True))
        eff_mode = image_processing_mode or getattr(run, "image_processing_mode", None) or "individual_pole_images"
        report = scan_image_folder(
            run.source_folder,
            recursive=eff_rec,
            image_processing_mode=eff_mode,
        )
        manifest_path = settings.processed_data_dir / survey_id / "manifests" / "input_manifest.json"
        val_rep_path = settings.processed_data_dir / survey_id / "reports" / "image_input_validation_report.json"
        save_image_input_validation_report(report, manifest_path)
        save_image_input_validation_report(report, val_rep_path)
        repo.save_source_files_from_image_scan(db, survey_id, report)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    report = scan_input_folder(run.source_folder)
    manifest_path = settings.processed_data_dir / survey_id / "manifests" / "input_manifest.json"
    save_input_manifest(report, manifest_path)
    repo.save_source_files_and_pairs(db, survey_id, report)
    return _enrich_input_report_with_metadata(survey_id, report, include_sessions=False)


@router.post("/surveys/{survey_id}/multi-view-preview")
def preview_multi_view_grouping(
    survey_id: str,
    db: DBSession,
    recursive: bool | None = Query(default=None),
    dji_top_view_pitch_min: float = Query(default=-90.5, ge=-95.0, le=-45.0),
    dji_top_view_pitch_max: float = Query(default=-85.0, ge=-90.0, le=-30.0),
    dji_session_gap_seconds: float = Query(default=300.0, gt=5.0, le=7200.0),
):
    """Metadata-only / grouping-preview mode before full AI inference."""
    from backend.app.engines.input.dji_multi_view import (
        associate_multi_view_dji_poles,
        write_multi_view_reports,
    )

    run = _get_survey_or_404(db, survey_id)
    if not run.source_folder:
        raise HTTPException(status_code=400, detail="Survey run has no registered input folder.")
    _resolve_safe_directory(run.source_folder)

    eff_rec = bool(recursive) if recursive is not None else bool(getattr(run, "recursive_scan", True))
    scan_rep = scan_image_folder(
        run.source_folder,
        recursive=eff_rec,
        image_processing_mode="multi_view_dji_images",
    )
    valid_imgs = list(scan_rep.get("images") or [])
    mv_res = associate_multi_view_dji_poles(
        valid_imgs,
        det_adapter=None,
        top_view_pitch_min=dji_top_view_pitch_min,
        top_view_pitch_max=dji_top_view_pitch_max,
        session_gap_seconds=dji_session_gap_seconds,
    )
    rep_dir = settings.processed_data_dir / survey_id / "reports"
    out_rep_dir = settings.output_dir / survey_id / "reports"
    written = write_multi_view_reports(
        [rep_dir, out_rep_dir],
        mv_result=mv_res,
        summary_payload={"report_type": "image_processing_summary", "mode": "grouping_preview_only", **mv_res["summary"]},
    )
    return {
        "survey_run_id": survey_id,
        "mode": "grouping_preview_only",
        "summary": mv_res["summary"],
        "windows": mv_res["windows"],
        "groups": [
            {
                "group_id": g["group_id"],
                "session_id": g["session_id"],
                "association_status": g["association_status"],
                "is_complete_triplet": g["is_complete_triplet"],
                "missing_views": g["missing_views"],
                "full_view_filename": g["full_view"]["filename"] if g["full_view"] else None,
                "top_view_filename": g["top_view"]["filename"] if g["top_view"] else None,
                "front_view_filename": g["front_view"]["filename"] if g["front_view"] else None,
                "latitude": g["latitude"],
                "longitude": g["longitude"],
                "mean_association_score": g["mean_association_score"],
                "review_required": g["review_required"],
                "review_reasons": g["review_reasons"],
            }
            for g in mv_res["groups"]
        ],
        "unmatched_images": mv_res["unmatched_images"],
        "reports": written,
    }


@router.get("/surveys/{survey_id}/input-validation")
def get_survey_input_validation(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    manifest_path = settings.processed_data_dir / survey_id / "manifests" / "input_manifest.json"
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail="Input validation manifest not found. Run scan first.")
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    if report.get("input_type") == "geotagged_images":
        return report
    return _enrich_input_report_with_metadata(survey_id, report, include_sessions=False)


def _enrich_input_report_with_metadata(
    survey_id: str,
    report: dict[str, Any],
    include_sessions: bool = True,
) -> dict[str, Any]:
    meta_path = settings.processed_data_dir / survey_id / "manifests" / "metadata_summary.json"
    if meta_path.is_file():
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
        videos_meta = meta_raw.get("videos") or {}
        srt_reps = meta_raw.get("srt_reports") or {}
        for pair in report.get("pairs") or []:
            vp = str(Path(pair["video_path"]).resolve())
            sp = str(Path(pair["srt_path"]).resolve())
            vm = videos_meta.get(vp)
            sr = srt_reps.get(sp)
            if vm:
                pair["duration_seconds"] = vm.get("duration_seconds")
                pair["resolution"] = vm.get("resolution")
                pair["fps"] = vm.get("r_frame_rate")
                pair["frame_count"] = vm.get("frame_count")
                pair["codec_name"] = vm.get("codec_name")
            if sr:
                pair["srt_entry_count"] = sr.get("valid_entries")
                pair["srt_status"] = sr.get("status")

    if include_sessions:
        sm_path = settings.processed_data_dir / survey_id / "manifests" / "session_manifest.json"
        if sm_path.is_file():
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            report["detected_sessions"] = sm.get("sessions") or []
            report["session_validation_summary"] = sm.get("summary")
            if sm.get("chronology_issues"):
                report["chronology_issues"] = sm.get("chronology_issues")
            pv_by_video = {
                str(Path(pv["video_path"]).resolve()): pv
                for pv in (sm.get("pair_validations") or [])
                if pv.get("video_path")
            }
            for pair in report.get("pairs") or []:
                vp = str(Path(pair["video_path"]).resolve())
                if vp in pv_by_video:
                    pair["pair_validation"] = pv_by_video[vp]
    return report


# ==========================================
# MODEL AVAILABILITY & VALIDATION
# ==========================================

@router.get("/models/availability")
def check_model_availability(device: str = "cpu"):
    registry = ModelRegistry(device=device)
    avail = registry.check_availability()
    if registry.config is not None:
        for name, spec in registry.config.models.items():
            if name in avail.get("models", {}):
                avail["models"][name]["input_width"] = spec.input_width
                avail["models"][name]["input_height"] = spec.input_height
                avail["models"][name]["class_mapping"] = spec.class_mapping
                avail["models"][name]["confidence_threshold"] = spec.confidence_threshold
                avail["models"][name]["iou_threshold"] = spec.iou_threshold
                avail["models"][name]["architecture_module"] = spec.architecture_module
                avail["models"][name]["supports_top_region"] = spec.supports_top_region
                avail["models"][name]["requires_top_region"] = spec.requires_top_region
                avail["models"][name]["preprocessing"] = spec.preprocessing.model_dump()
    return avail


@router.post("/models/validate-config")
def validate_models_yaml():
    try:
        cfg = load_models_config()
        return {
            "valid": True,
            "version": cfg.version,
            "model_count": len(cfg.models),
            "models": list(cfg.models.keys()),
        }
    except ModelConfigError as exc:
        return {"valid": False, "error": str(exc)}


class SingleImageInferRequest(BaseModel):
    image_path: str
    device: str = "cpu"
    confidence_threshold: float | None = None


@router.post("/models/{model_name}/test-load")
def test_load_model(model_name: str, device: str = "cpu"):
    registry = ModelRegistry(device=device)
    try:
        adapter = registry.get_model(model_name, auto_load=True)
        return {
            "model_name": model_name,
            "loaded": adapter.is_loaded,
            "device": adapter.resolved_device,
            "model_version": adapter.spec.model_version,
            "architecture": adapter.spec.architecture,
            "input_size": f"{adapter.spec.input_width}x{adapter.spec.input_height}",
            "classes": adapter.spec.class_mapping,
        }
    except Exception as exc:
        return {
            "model_name": model_name,
            "loaded": False,
            "error": str(exc),
        }


@router.post("/models/{model_name}/test-infer")
def test_infer_single_image(model_name: str, payload: SingleImageInferRequest):
    """Run real single-image inference using an authorized local image file."""
    img_path = Path(payload.image_path).expanduser().resolve()
    if not _is_path_permitted(img_path):
        raise HTTPException(
            status_code=403,
            detail="Access denied: image path lies in a restricted directory.",
        )
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image file not found: {img_path}")

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Failed to decode input image file.")

    registry = ModelRegistry(device=payload.device)
    try:
        adapter = registry.get_model(model_name, auto_load=True)
    except Exception as exc:
        return {"model_name": model_name, "success": False, "error": str(exc)}

    h, w = img_bgr.shape[:2]
    try:
        if adapter.spec.task == "detection":
            dets = adapter.detect(img_bgr, conf_threshold=payload.confidence_threshold)  # type: ignore[attr-defined]
            return {
                "model_name": model_name,
                "task": "detection",
                "success": True,
                "device": adapter.resolved_device,
                "image_size": f"{w}x{h}",
                "detections_count": len(dets),
                "detections": [
                    {
                        "bounding_box": d.bounding_box,
                        "confidence": round(d.confidence, 4),
                        "class_id": d.class_id,
                        "class_name": d.class_name,
                    }
                    for d in dets
                ],
            }
        if adapter.spec.task == "classification":
            pred = adapter.classify(img_bgr)  # type: ignore[attr-defined]
            return {
                "model_name": model_name,
                "task": "classification",
                "success": True,
                "device": adapter.resolved_device,
                "image_size": f"{w}x{h}",
                "predicted_class": pred.predicted_class,
                "confidence": round(pred.confidence, 5),
                "probabilities": {k: round(v, 5) for k, v in pred.probabilities.items()},
                "raw_head_outputs": pred.raw_head_outputs,
            }
        attr = adapter.predict_attribute(img_bgr)  # type: ignore[attr-defined]
        return {
            "model_name": model_name,
            "task": "attribute",
            "success": True,
            "device": adapter.resolved_device,
            "image_size": f"{w}x{h}",
            "attribute_name": attr.attribute_name,
            "predicted_value": attr.predicted_value,
            "confidence": attr.confidence,
            "availability_status": attr.availability_status,
        }
    except Exception as exc:
        return {"model_name": model_name, "success": False, "error": str(exc)}


# ==========================================
# PROCESSING JOBS & STAGE CONTROLS
# ==========================================

@router.post("/surveys/{survey_id}/process", response_model=ProcessingJobResponse, status_code=202)
def start_survey_processing(
    survey_id: str,
    payload: ProcessSurveyRequest,
    db: DBSession,
):
    run = _get_survey_or_404(db, survey_id)
    if not run.source_folder:
        raise HTTPException(status_code=400, detail="Register an input folder before processing.")
    _resolve_safe_directory(run.source_folder)

    try:
        job = pipeline_worker.submit_job(
            db=db,
            survey_run_id=survey_id,
            prepare_only=payload.prepare_only,
            mode=payload.mode,
            device=payload.device,
            sample_interval=payload.sample_interval,
            logical_merge_only=payload.logical_merge_only,
            target_stage=payload.target_stage,
            probe_packets=payload.probe_packets,
            job_config=_extract_job_config(payload),
            session_factory=_get_session_factory_from_db(db),
        )
    except DuplicateJobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return db.get(ProcessingJob, job.id)


@router.post("/surveys/{survey_id}/resume", response_model=ProcessingJobResponse, status_code=202)
def resume_survey_processing(
    survey_id: str,
    payload: ProcessSurveyRequest,
    db: DBSession,
):
    run = _get_survey_or_404(db, survey_id)
    if not run.source_folder:
        raise HTTPException(status_code=400, detail="Survey run has no registered input folder.")
    try:
        job = pipeline_worker.submit_job(
            db=db,
            survey_run_id=survey_id,
            prepare_only=payload.prepare_only,
            mode=payload.mode,
            device=payload.device,
            sample_interval=payload.sample_interval,
            logical_merge_only=payload.logical_merge_only,
            resume=True,
            probe_packets=payload.probe_packets,
            job_config=_extract_job_config(payload),
            session_factory=_get_session_factory_from_db(db),
        )
    except DuplicateJobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return db.get(ProcessingJob, job.id)


@router.post("/surveys/{survey_id}/retry", response_model=ProcessingJobResponse, status_code=202)
def retry_survey_processing(
    survey_id: str,
    payload: ProcessSurveyRequest,
    db: DBSession,
):
    run = _get_survey_or_404(db, survey_id)
    if not run.source_folder:
        raise HTTPException(status_code=400, detail="Survey run has no registered input folder.")
    try:
        job = pipeline_worker.submit_job(
            db=db,
            survey_run_id=survey_id,
            prepare_only=payload.prepare_only,
            mode=payload.mode,
            device=payload.device,
            sample_interval=payload.sample_interval,
            logical_merge_only=payload.logical_merge_only,
            retry_failed=True,
            probe_packets=payload.probe_packets,
            job_config=_extract_job_config(payload),
            session_factory=_get_session_factory_from_db(db),
        )
    except DuplicateJobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return db.get(ProcessingJob, job.id)


@router.get("/surveys/{survey_id}/jobs", response_model=list[ProcessingJobResponse])
def list_survey_jobs(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    stmt = (
        select(ProcessingJob)
        .where(ProcessingJob.survey_run_id == survey_id)
        .options(selectinload(ProcessingJob.stages))
        .order_by(ProcessingJob.created_at.desc())
    )
    return db.scalars(stmt).all()


@router.get("/jobs/{job_id}", response_model=ProcessingJobResponse)
def get_job_status(job_id: str, db: DBSession):
    stmt = (
        select(ProcessingJob)
        .where(ProcessingJob.id == job_id)
        .options(selectinload(ProcessingJob.stages))
    )
    job = db.scalars(stmt).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found.")
    return job


@router.post("/jobs/{job_id}/cancel", response_model=ProcessingJobResponse)
def cancel_job(job_id: str, db: DBSession):
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found.")
    job.cancel_requested = True
    if job.status == "pending":
        db.commit()
        repo.update_job_status(
            db,
            job_id,
            status="cancelled",
            error_message="Processing cancelled while pending.",
            mark_completed=True,
        )
        return db.get(ProcessingJob, job_id)
    db.commit()
    db.refresh(job)
    return job


@router.get("/jobs/{job_id}/logs")
def get_job_logs(job_id: str, db: DBSession, tail: int = Query(default=200, ge=10, le=2000)):
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found.")
    log_file = settings.logs_dir / "application.log"
    if not log_file.is_file():
        return {"job_id": job_id, "lines": []}
    all_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"job_id": job_id, "lines": all_lines[-tail:]}


# ==========================================
# RECORDING SESSIONS, VIDEO STREAMING & TELEMETRY
# ==========================================

@router.get("/surveys/{survey_id}/sessions")
def list_survey_sessions(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    proc_dir = settings.processed_data_dir / survey_id
    sm_path = proc_dir / "manifests" / "session_manifest.json"
    if not sm_path.is_file():
        return {"session_count": 0, "sessions": [], "decisions": [], "warnings": []}

    manifest = json.loads(sm_path.read_text(encoding="utf-8"))
    for sess in manifest.get("sessions") or []:
        sid = sess["session_id"]
        s_dir = proc_dir / "sessions" / sid
        merge_rep_path = s_dir / "video" / "video_merge_report.json"
        srt_rep_path = s_dir / "telemetry" / "srt_merge_report.json"
        sync_rep_path = s_dir / "synchronization" / "sync_report.json"
        preview_path = s_dir / "video" / "preview_h264.mp4"

        sess["merge_report"] = (
            json.loads(merge_rep_path.read_text(encoding="utf-8"))
            if merge_rep_path.is_file()
            else None
        )
        sess["srt_merge_report"] = (
            json.loads(srt_rep_path.read_text(encoding="utf-8"))
            if srt_rep_path.is_file()
            else None
        )
        if sess["merge_report"] is not None and sess["srt_merge_report"] is not None:
            sess["merge_report"].setdefault(
                "master_srt_entry_count",
                sess["srt_merge_report"].get("master_srt_entry_count")
                or sess["srt_merge_report"].get("total_entries"),
            )
        sess["sync_report"] = (
            json.loads(sync_rep_path.read_text(encoding="utf-8"))
            if sync_rep_path.is_file()
            else None
        )
        merged_file = s_dir / "video" / "merged_video.mp4"
        available_on_disk, downloadable, _ = _has_downloadable_session_video(survey_id, sid)
        sess["merged_video_available"] = merged_file.is_file()
        sess["merged_video_downloadable"] = downloadable
        sess["preview_video_available"] = preview_path.is_file()
    return manifest


def _resolve_session_dir(survey_id: str, session_id: str) -> Path:
    sessions_base = (settings.processed_data_dir / survey_id / "sessions").resolve()
    s_dir = (sessions_base / session_id).resolve()
    try:
        s_dir.relative_to(sessions_base)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Access denied: invalid session directory.",
        ) from exc
    return s_dir


def _load_session_clip_sources(survey_id: str, session_id: str) -> tuple[list[Path], bool]:
    s_dir = _resolve_session_dir(survey_id, session_id)
    video_dir = s_dir / "video"
    stream_copy_compatible = True

    sm_path = settings.processed_data_dir / survey_id / "manifests" / "session_manifest.json"
    manifest_clips: list[dict[str, Any]] = []
    if sm_path.is_file():
        try:
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            for sess in sm.get("sessions") or []:
                if sess.get("session_id") == session_id:
                    stream_copy_compatible = bool(sess.get("stream_copy_compatible", True))
                    manifest_clips = list(sess.get("clips") or [])
                    break
        except Exception:
            pass

    raw_clips: list[dict[str, Any]] = []
    merge_rep_path = video_dir / "video_merge_report.json"
    if merge_rep_path.is_file():
        try:
            rep = json.loads(merge_rep_path.read_text(encoding="utf-8"))
            raw_clips = list(rep.get("clip_offsets") or [])
        except Exception:
            raw_clips = []
    if not raw_clips:
        raw_clips = manifest_clips

    raw_clips.sort(key=lambda c: int(c.get("clip_index", 0)))
    clip_paths: list[Path] = []
    for item in raw_clips:
        vp = item.get("video_path")
        if not vp:
            return [], stream_copy_compatible
        resolved = Path(str(vp)).resolve()
        if not resolved.is_file() or not _is_path_permitted(resolved):
            return [], stream_copy_compatible
        clip_paths.append(resolved)
    return clip_paths, stream_copy_compatible


def _has_downloadable_session_video(survey_id: str, session_id: str) -> tuple[bool, bool, int]:
    s_dir = _resolve_session_dir(survey_id, session_id)
    merged_file = s_dir / "video" / "merged_video.mp4"
    if merged_file.is_file() and merged_file.stat().st_size > 0:
        return True, True, merged_file.stat().st_size
    clip_paths, _ = _load_session_clip_sources(survey_id, session_id)
    if clip_paths:
        return False, True, sum(p.stat().st_size for p in clip_paths)
    return False, False, 0


def _get_merged_video_sessions_summary(survey_id: str) -> dict[str, Any]:
    proc_dir = settings.processed_data_dir / survey_id
    sm_path = proc_dir / "manifests" / "session_manifest.json"
    session_ids: list[str] = []
    if sm_path.is_file():
        try:
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            session_ids = [str(s["session_id"]) for s in (sm.get("sessions") or []) if s.get("session_id")]
        except Exception:
            session_ids = []
    if not session_ids:
        sessions_dir = proc_dir / "sessions"
        if sessions_dir.is_dir():
            session_ids = sorted(d.name for d in sessions_dir.iterdir() if d.is_dir())

    sessions_info: list[dict[str, Any]] = []
    for sid in session_ids:
        avail_disk, downloadable, size_bytes = _has_downloadable_session_video(survey_id, sid)
        if not downloadable:
            continue
        sessions_info.append(
            {
                "session_id": sid,
                "available_on_disk": avail_disk,
                "downloadable": downloadable,
                "file_size_bytes": size_bytes,
                "download_url": f"{settings.api_prefix}/surveys/{survey_id}/sessions/{sid}/download/merged_video",
            }
        )

    available = len(sessions_info) > 0
    return {
        "merged_video_available": available,
        "merged_video_download_url": (
            f"{settings.api_prefix}/surveys/{survey_id}/merged-video/download"
            if available
            else None
        ),
        "merged_video_sessions": sessions_info,
    }


def _materialize_session_merged_video(survey_id: str, session_id: str) -> Path:
    s_dir = _resolve_session_dir(survey_id, session_id)
    video_dir = s_dir / "video"
    merged_file = video_dir / "merged_video.mp4"
    if merged_file.is_file() and merged_file.stat().st_size > 0:
        return _ensure_within_base(merged_file, video_dir)

    clip_paths, stream_copy_compatible = _load_session_clip_sources(survey_id, session_id)
    if not clip_paths:
        raise HTTPException(
            status_code=404,
            detail="Merged video file unavailable for this session.",
        )
    if len(clip_paths) == 1:
        return clip_paths[0]

    video_dir.mkdir(parents=True, exist_ok=True)
    concat_list_path = video_dir / "concat_list_download.txt"
    concat_list_path.write_text(
        "\n".join(_escape_concat_path(p) for p in clip_paths) + "\n",
        encoding="utf-8",
    )
    tmp_merged = video_dir / "merged_video.tmp.mp4"
    if tmp_merged.exists():
        tmp_merged.unlink(missing_ok=True)

    reencoded = not stream_copy_compatible
    if stream_copy_compatible:
        cmd_copy = [
            settings.ffmpeg_path,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_merged),
        ]
        proc = subprocess.run(cmd_copy, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_merged.is_file() or tmp_merged.stat().st_size == 0:
            reencoded = True

    if reencoded:
        cmd_re = [
            settings.ffmpeg_path,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-vsync",
            "vfr",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(tmp_merged),
        ]
        proc = subprocess.run(cmd_re, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_merged.is_file() or tmp_merged.stat().st_size == 0:
            tmp_merged.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to materialize merged video: {proc.stderr.strip()[:300]}",
            )

    tmp_merged.replace(merged_file)
    return _ensure_within_base(merged_file, video_dir)


def _resolve_session_video_file(survey_id: str, session_id: str, preview: bool) -> Path:
    s_dir = _resolve_session_dir(survey_id, session_id)
    video_dir = s_dir / "video"
    if preview:
        preview_file = video_dir / "preview_h264.mp4"
        if preview_file.is_file():
            return _ensure_within_base(preview_file, video_dir)
        raise HTTPException(
            status_code=404,
            detail="Browser preview H.264 file has not been generated yet.",
        )

    return _materialize_session_merged_video(survey_id, session_id)


@router.get("/surveys/{survey_id}/sessions/{session_id}/video")
def stream_session_video(
    survey_id: str,
    session_id: str,
    request: Request,
    db: DBSession,
    preview: bool = False,
):
    _get_survey_or_404(db, survey_id)
    target = _resolve_session_video_file(survey_id, session_id, preview=preview)
    return _stream_file_with_range(target, request, media_type="video/mp4")


@router.post("/surveys/{survey_id}/sessions/{session_id}/generate-preview")
def generate_browser_preview_video(survey_id: str, session_id: str, db: DBSession):
    """Explicitly generate an H.264 browser preview without modifying the authoritative merged video."""
    _get_survey_or_404(db, survey_id)
    source_video = _resolve_session_video_file(survey_id, session_id, preview=False)
    video_dir = settings.processed_data_dir / survey_id / "sessions" / session_id / "video"
    video_dir.mkdir(parents=True, exist_ok=True)
    preview_file = video_dir / "preview_h264.mp4"

    cmd = [
        settings.ffmpeg_path,
        "-y",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-vf",
        "scale=w=min(1280\\,iw):h=-2",
        "-movflags",
        "+faststart",
        str(preview_file),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not preview_file.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"Preview transcode failed: {proc.stderr.strip()[:400]}",
        )
    return {
        "session_id": session_id,
        "preview_available": True,
        "preview_size_bytes": preview_file.stat().st_size,
        "note": "Non-authoritative H.264 browser preview; source and merged frame indices remain authoritative.",
    }


@router.get("/surveys/{survey_id}/sessions/{session_id}/telemetry")
def get_session_telemetry_paginated(
    survey_id: str,
    session_id: str,
    db: DBSession,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=250),
    search: str | None = None,
    clip: str | None = None,
    frame: int | None = None,
):
    _get_survey_or_404(db, survey_id)
    tele_dir = settings.processed_data_dir / survey_id / "sessions" / session_id / "telemetry"
    jsonl_path = tele_dir / "master_telemetry.jsonl"
    if not jsonl_path.is_file():
        raise HTTPException(status_code=404, detail="Master telemetry JSONL not found for session.")

    matched_rows: list[dict[str, Any]] = []
    q = search.strip().lower() if search else None
    clip_q = clip.strip().lower() if clip else None

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text_line = line.strip()
            if not text_line:
                continue
            rec = json.loads(text_line)
            if frame is not None and rec.get("global_frame_index") != frame:
                continue
            if clip_q and clip_q not in Path(rec.get("source_video", "")).name.lower():
                continue
            if q:
                haystack = " ".join(
                    [
                        str(rec.get("global_subtitle_index", "")),
                        str(rec.get("global_frame_index", "")),
                        str(rec.get("global_start_timestamp", "")),
                        str(rec.get("original_recording_timestamp", "")),
                        Path(rec.get("source_video", "")).name,
                        str(rec.get("latitude", "")),
                        str(rec.get("longitude", "")),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            matched_rows.append(rec)

    total = len(matched_rows)
    start_idx = (page - 1) * page_size
    items = matched_rows[start_idx : start_idx + page_size]

    return {
        "session_id": session_id,
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items,
    }


@router.get("/surveys/{survey_id}/sessions/{session_id}/frame-lookup")
def lookup_session_frame_telemetry(
    survey_id: str,
    session_id: str,
    db: DBSession,
    timestamp_ms: float | None = None,
    frame_index: int | None = None,
):
    """Authoritative frame-to-telemetry lookup using frame_mapping.jsonl (never rounded FPS)."""
    _get_survey_or_404(db, survey_id)
    if timestamp_ms is None and frame_index is None:
        raise HTTPException(status_code=422, detail="Provide timestamp_ms or frame_index.")

    mapping_path = (
        settings.processed_data_dir
        / survey_id
        / "sessions"
        / session_id
        / "synchronization"
        / "frame_mapping.jsonl"
    )
    if not mapping_path.is_file():
        raise HTTPException(status_code=404, detail="Frame mapping artifact not found for session.")

    best_rec = None
    best_diff = float("inf")
    with mapping_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text_line = line.strip()
            if not text_line:
                continue
            rec = json.loads(text_line)
            if frame_index is not None:
                if rec.get("global_frame_index") == frame_index:
                    best_rec = rec
                    break
            elif timestamp_ms is not None:
                diff = abs(float(rec.get("global_pts_ms", 0.0)) - timestamp_ms)
                if diff < best_diff:
                    best_diff = diff
                    best_rec = rec
                elif diff > best_diff and best_rec is not None:
                    break

    if best_rec is None:
        raise HTTPException(status_code=404, detail="Matching frame record not found.")
    return best_rec


@router.get("/surveys/{survey_id}/sessions/{session_id}/download/{artifact_kind}")
def download_session_artifact(
    survey_id: str,
    session_id: str,
    artifact_kind: Literal[
        "merged_video",
        "master_srt",
        "master_telemetry",
        "frame_mapping",
        "video_merge_report",
        "srt_merge_report",
        "sync_report",
    ],
    db: DBSession,
):
    _get_survey_or_404(db, survey_id)
    s_dir = _resolve_session_dir(survey_id, session_id)
    if artifact_kind == "merged_video":
        target = _materialize_session_merged_video(survey_id, session_id)
        return FileResponse(
            path=str(target),
            media_type="video/mp4",
            filename=f"{session_id}_merged_video.mp4",
        )
    rel_map = {
        "merged_video": ("video/merged_video.mp4", "video/mp4"),
        "master_srt": ("telemetry/master.srt", "application/x-subrip"),
        "master_telemetry": ("telemetry/master_telemetry.jsonl", "application/x-ndjson"),
        "frame_mapping": ("synchronization/frame_mapping.jsonl", "application/x-ndjson"),
        "video_merge_report": ("video/video_merge_report.json", "application/json"),
        "srt_merge_report": ("telemetry/srt_merge_report.json", "application/json"),
        "sync_report": ("synchronization/sync_report.json", "application/json"),
    }
    rel_path, media_type = rel_map[artifact_kind]
    safe = _ensure_within_base(s_dir / rel_path, s_dir)
    return FileResponse(path=str(safe), media_type=media_type, filename=f"{session_id}_{safe.name}")


@router.get("/surveys/{survey_id}/merged-video/download")
def download_survey_merged_video(
    survey_id: str,
    db: DBSession,
    session_id: str | None = None,
):
    """Download the survey's original merged MP4 (or a ZIP archive when multiple sessions exist)."""
    _get_survey_or_404(db, survey_id)
    if session_id is not None:
        target = _materialize_session_merged_video(survey_id, session_id)
        return FileResponse(
            path=str(target),
            media_type="video/mp4",
            filename=f"{survey_id[:8]}_{session_id}_merged_video.mp4",
        )

    summary = _get_merged_video_sessions_summary(survey_id)
    sessions_info = summary["merged_video_sessions"]
    if not sessions_info:
        raise HTTPException(
            status_code=404,
            detail="Merged video is not available for this survey yet. Run Preparation or Full Pipeline first.",
        )

    if len(sessions_info) == 1:
        sid = sessions_info[0]["session_id"]
        target = _materialize_session_merged_video(survey_id, sid)
        return FileResponse(
            path=str(target),
            media_type="video/mp4",
            filename=f"{survey_id[:8]}_{sid}_merged_video.mp4",
        )

    downloads_dir = settings.processed_data_dir / survey_id / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    zip_path = downloads_dir / f"{survey_id[:8]}_merged_videos.zip"
    tmp_zip = downloads_dir / f"{survey_id[:8]}_merged_videos.tmp.zip"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for item in sessions_info:
            sid = item["session_id"]
            mp4_path = _materialize_session_merged_video(survey_id, sid)
            zf.write(mp4_path, arcname=f"{sid}_merged_video.mp4")
    tmp_zip.replace(zip_path)
    safe_zip = _ensure_within_base(zip_path, downloads_dir)
    return FileResponse(
        path=str(safe_zip),
        media_type="application/zip",
        filename=f"{survey_id[:8]}_merged_videos.zip",
    )


# ==========================================
# DETECTIONS & TRACKING INSPECTION
# ==========================================

@router.get("/surveys/{survey_id}/detections")
def list_survey_detections(
    survey_id: str,
    db: DBSession,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
):
    _get_survey_or_404(db, survey_id)
    det_dir = settings.processed_data_dir / survey_id / "detections"
    if not det_dir.is_dir():
        return {"total": 0, "items": []}

    rows: list[dict[str, Any]] = []
    for jf in sorted(det_dir.glob("*_detections.jsonl")):
        with jf.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    cov_path = det_dir / "detection_coverage_report.json"
    cov_report = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.is_file() else None
    total = len(rows)
    start = (page - 1) * page_size
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": rows[start : start + page_size],
        "coverage_report": cov_report,
    }


@router.get("/surveys/{survey_id}/detection-coverage")
def get_survey_detection_coverage(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    cov_path = settings.processed_data_dir / survey_id / "detections" / "detection_coverage_report.json"
    if not cov_path.is_file():
        raise HTTPException(status_code=404, detail="Detection coverage report not found for this survey.")
    return json.loads(cov_path.read_text(encoding="utf-8"))


@router.get("/surveys/{survey_id}/tracks")
def list_survey_tracks(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    tracks_dir = settings.processed_data_dir / survey_id / "tracks"
    if not tracks_dir.is_dir():
        return {"total_tracks": 0, "tracks": []}
    tracks: list[dict[str, Any]] = []
    for tf in sorted(tracks_dir.glob("*_tracks.json")):
        session_id = tf.stem.replace("_tracks", "")
        raw = json.loads(tf.read_text(encoding="utf-8"))
        for tr in raw:
            tr["session_id"] = session_id
            tracks.append(tr)
    return {"total_tracks": len(tracks), "tracks": tracks}


@router.get("/surveys/{survey_id}/evidence-frame")
def get_detection_evidence_frame(survey_id: str, path: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    allowed_base = settings.processed_data_dir / survey_id / "detections"
    safe = _ensure_within_base(Path(path), allowed_base)
    return FileResponse(path=str(safe), media_type="image/jpeg", filename=safe.name)


@router.get("/surveys/{survey_id}/sampling-estimate")
def estimate_survey_sampling(
    survey_id: str,
    db: DBSession,
    target_sampling_fps: float | None = None,
    sampling_mode: Literal["fixed_fps", "all_frames", "adaptive_fps", "legacy_interval"] = "fixed_fps",
    sample_interval: int = Query(default=1, ge=1),
    max_duration_seconds: float | None = None,
    max_frames: int | None = None,
):
    """Estimate sampled frame count and source video FPS from scanned/session metadata."""
    _get_survey_or_404(db, survey_id)
    proc_dir = settings.processed_data_dir / survey_id
    sm_path = proc_dir / "manifests" / "session_manifest.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        sessions = sm.get("sessions") or []
        sync_reports = {}
        for sess in sessions:
            sid = sess["session_id"]
            sr_path = proc_dir / "sessions" / sid / "synchronization" / "sync_report.json"
            if sr_path.is_file():
                sync_reports[sid] = json.loads(sr_path.read_text(encoding="utf-8"))
        est = estimate_sampled_frames(
            sessions,
            sync_reports=sync_reports,
            target_sampling_fps=target_sampling_fps,
            sampling_mode=sampling_mode,
            sample_interval=sample_interval,
            max_duration_seconds=max_duration_seconds,
            max_frames=max_frames,
        )
        return {"survey_run_id": survey_id, "source": "session_manifest", **est}

    # Fall back to input_manifest + metadata_summary if session_validation hasn't run yet
    in_path = proc_dir / "manifests" / "input_manifest.json"
    meta_path = proc_dir / "manifests" / "metadata_summary.json"
    if in_path.is_file():
        in_man = json.loads(in_path.read_text(encoding="utf-8"))
        enriched = _enrich_input_report_with_metadata(survey_id, in_man)
        pairs = enriched.get("pairs") or []
        total_dur = sum(float(p.get("duration_seconds") or 0.0) for p in pairs)
        total_frames = sum(int(p.get("frame_count") or 0) for p in pairs)
        pseudo_sess = {
            "session_id": "session_001",
            "total_duration_seconds": total_dur,
            "total_frames": total_frames,
            "clips": [{"r_frame_rate": p.get("fps")} for p in pairs],
        }
        est = estimate_sampled_frames(
            [pseudo_sess],
            target_sampling_fps=target_sampling_fps,
            sampling_mode=sampling_mode,
            sample_interval=sample_interval,
            max_duration_seconds=max_duration_seconds,
            max_frames=max_frames,
        )
        return {"survey_run_id": survey_id, "source": "input_manifest", **est}

    return {
        "survey_run_id": survey_id,
        "source": "unavailable",
        "total_source_frames": 0,
        "total_duration_seconds": 0.0,
        "source_video_fps": 30.0,
        "estimated_sampled_frames": 0,
    }


@router.get("/surveys/{survey_id}/live-inference")
def get_survey_live_inference(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    reports_dir = settings.processed_data_dir / survey_id / "reports"
    status_dict = live_inference_store.get_status(survey_id, reports_dir=reports_dir)

    seg_manifest_path = settings.processed_data_dir / survey_id / "annotated_segments" / "segments_manifest.json"
    if seg_manifest_path.is_file():
        try:
            sm = json.loads(seg_manifest_path.read_text(encoding="utf-8"))
            status_dict["annotated_segments_count"] = int(sm.get("finalized_segments_count") or 0)
            status_dict["partial_video_available"] = bool(sm.get("finalized_segments_count"))
        except Exception:
            pass
    final_mp4 = settings.output_dir / survey_id / "annotated_inference.mp4"
    if final_mp4.is_file() and final_mp4.stat().st_size > 0:
        status_dict["annotated_video_available"] = True
        status_dict["partial_video_available"] = True
    meta_path = settings.output_dir / survey_id / "annotated_inference_meta.json"
    if meta_path.is_file():
        try:
            meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
            if "is_finalized" in meta_json:
                status_dict["is_finalized"] = bool(meta_json["is_finalized"])
            if not status_dict.get("model_statuses") and meta_json.get("model_statuses"):
                status_dict["model_statuses"] = meta_json["model_statuses"]
        except Exception:
            pass
    status_dict.setdefault("category_color_legend", CATEGORY_COLOR_LEGEND)
    merged_summary = _get_merged_video_sessions_summary(survey_id)
    status_dict.update(merged_summary)
    return status_dict


# ==========================================
# ANNOTATED INFERENCE VIDEO (PROGRESSIVE, FINAL & RECONSTRUCTION)
# ==========================================

def _load_segments_manifest(survey_id: str) -> dict[str, Any] | None:
    m_path = settings.processed_data_dir / survey_id / "annotated_segments" / "segments_manifest.json"
    if not m_path.is_file():
        return None
    try:
        return json.loads(m_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _ensure_partial_video_file(survey_id: str) -> Path:
    seg_dir = settings.processed_data_dir / survey_id / "annotated_segments"
    manifest = _load_segments_manifest(survey_id)
    seg_paths: list[Path] = []
    if manifest:
        for s in manifest.get("segments") or []:
            p = Path(s["file_path"])
            if p.is_file() and p.stat().st_size > 0:
                seg_paths.append(p)
    if not seg_paths and seg_dir.is_dir():
        seg_paths = sorted(p for p in seg_dir.glob("segment_*.mp4") if p.is_file() and p.stat().st_size > 0)
    if not seg_paths:
        raise HTTPException(
            status_code=404,
            detail="No finalized annotated inference video segments are available yet.",
        )
    partial_path = seg_dir / "partial_annotated_inference.mp4"
    # Rebuild lossless concat whenever new segments exist or partial file missing
    newest_seg_mtime = max(p.stat().st_mtime for p in seg_paths)
    if not partial_path.is_file() or partial_path.stat().st_size == 0 or partial_path.stat().st_mtime < newest_seg_mtime:
        _concat_mp4_segments_lossless(seg_paths, partial_path, ffmpeg_path=settings.ffmpeg_path)
    return _ensure_within_base(partial_path, seg_dir)


@router.get("/surveys/{survey_id}/annotated-video/status")
def get_annotated_video_status(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    out_dir = settings.output_dir / survey_id
    final_path = out_dir / "annotated_inference.mp4"
    meta_path = out_dir / "annotated_inference_meta.json"

    final_available = final_path.is_file() and final_path.stat().st_size > 0
    final_meta: dict[str, Any] | None = None
    if final_available:
        if meta_path.is_file():
            try:
                final_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                final_meta = None
        if final_meta is None:
            art = db.scalars(
                select(ExportArtifact).where(
                    ExportArtifact.survey_run_id == survey_id,
                    ExportArtifact.format == "annotated_video",
                )
            ).first()
            if art and art.metadata_json:
                try:
                    final_meta = json.loads(art.metadata_json)
                except Exception:
                    final_meta = None
        if final_meta is None:
            try:
                vmeta = extract_video_metadata(final_path)
                final_meta = {
                    "survey_run_id": survey_id,
                    "status": "completed",
                    "file_path": str(final_path),
                    "file_size_bytes": final_path.stat().st_size,
                    "duration_seconds": round(float(vmeta.duration_seconds or 0.0), 3),
                    "encoded_frame_count": vmeta.frame_count,
                    "codec_name": vmeta.codec_name,
                    "pixel_format": vmeta.pixel_format,
                    "resolution": vmeta.resolution,
                    "output_mode": "sampled_inference",
                }
            except Exception:
                final_meta = {
                    "survey_run_id": survey_id,
                    "status": "completed",
                    "file_path": str(final_path),
                    "file_size_bytes": final_path.stat().st_size,
                }

    seg_manifest = _load_segments_manifest(survey_id)
    seg_dir = settings.processed_data_dir / survey_id / "annotated_segments"
    disk_segments = sorted(seg_dir.glob("segment_*.mp4")) if seg_dir.is_dir() else []
    partial_available = bool(
        (seg_manifest and (seg_manifest.get("finalized_segments_count") or 0) > 0) or disk_segments
    )

    readiness = inspect_survey_reconstruction_readiness(survey_id)
    overlays_path = out_dir / "annotated_inference_overlays.json"
    overlays_available = overlays_path.is_file() and overlays_path.stat().st_size > 0

    rep_path = out_dir / "processing_report.json"
    rep_data: dict[str, Any] = {}
    if rep_path.is_file():
        try:
            rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            rep_data = {}

    model_statuses = (final_meta or {}).get("model_statuses") or rep_data.get("model_statuses") or {}
    performance_metrics = (final_meta or {}).get("performance_metrics") or (
        {"track_classification": rep_data.get("track_classification_metrics")}
        if rep_data.get("track_classification_metrics")
        else {}
    )
    is_finalized = bool((final_meta or {}).get("is_finalized", False))
    merged_summary = _get_merged_video_sessions_summary(survey_id)

    return {
        "survey_run_id": survey_id,
        **merged_summary,
        "final_available": final_available,
        "final_metadata": final_meta,
        "is_finalized": is_finalized,
        "model_statuses": model_statuses,
        "category_color_legend": CATEGORY_COLOR_LEGEND,
        "performance_metrics": performance_metrics,
        "overlays_available": overlays_available,
        "overlays_url": (
            f"{settings.api_prefix}/surveys/{survey_id}/annotated-video/overlays"
            if overlays_available
            else None
        ),
        "partial_available": partial_available,
        "segments_manifest": seg_manifest,
        "reconstruction_readiness": readiness,
        "stream_url": (
            f"{settings.api_prefix}/surveys/{survey_id}/annotated-video"
            if final_available
            else None
        ),
        "partial_stream_url": (
            f"{settings.api_prefix}/surveys/{survey_id}/annotated-video?partial=true"
            if partial_available
            else None
        ),
        "download_url": (
            f"{settings.api_prefix}/surveys/{survey_id}/exports/annotated_video/download"
            if final_available
            else None
        ),
        "partial_download_url": (
            f"{settings.api_prefix}/surveys/{survey_id}/annotated-video/partial/download"
            if partial_available
            else None
        ),
    }


@router.get("/surveys/{survey_id}/annotated-video/overlays")
def get_annotated_video_overlays(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    out_dir = settings.output_dir / survey_id
    overlays_path = out_dir / "annotated_inference_overlays.json"
    if not overlays_path.is_file() or overlays_path.stat().st_size == 0:
        raise HTTPException(
            status_code=404,
            detail="Synchronized annotation overlay metadata is not available for this survey yet.",
        )
    safe = _ensure_within_base(overlays_path, out_dir)
    try:
        return json.loads(safe.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read overlay metadata: {exc}") from exc


@router.get("/surveys/{survey_id}/annotated-video")
def stream_annotated_inference_video(
    survey_id: str,
    request: Request,
    db: DBSession,
    partial: bool = False,
):
    _get_survey_or_404(db, survey_id)
    out_dir = settings.output_dir / survey_id
    final_path = out_dir / "annotated_inference.mp4"
    if not partial and final_path.is_file() and final_path.stat().st_size > 0:
        safe = _ensure_within_base(final_path, out_dir)
        return _stream_file_with_range(safe, request, media_type="video/mp4")

    if partial or not final_path.is_file():
        partial_file = _ensure_partial_video_file(survey_id)
        return _stream_file_with_range(partial_file, request, media_type="video/mp4")

    raise HTTPException(status_code=404, detail="Annotated inference video not available yet.")


@router.get("/surveys/{survey_id}/annotated-video/partial/download")
def download_partial_annotated_video(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    partial_file = _ensure_partial_video_file(survey_id)
    return FileResponse(
        path=str(partial_file),
        media_type="video/mp4",
        filename=f"{survey_id}_partial_annotated_inference.mp4",
    )


@router.get("/surveys/{survey_id}/annotated-video/segments/{segment_index}")
def stream_annotated_video_segment(
    survey_id: str,
    segment_index: int,
    request: Request,
    db: DBSession,
):
    _get_survey_or_404(db, survey_id)
    seg_dir = settings.processed_data_dir / survey_id / "annotated_segments"
    seg_path = seg_dir / f"segment_{segment_index:04d}.mp4"
    safe = _ensure_within_base(seg_path, seg_dir)
    return _stream_file_with_range(safe, request, media_type="video/mp4")


class ReconstructVideoRequest(BaseModel):
    resolution_preset: Literal["720p", "1080p", "source"] = "720p"
    timing_mode: Literal["source_duration", "accelerated"] = "source_duration"


@router.post("/surveys/{survey_id}/annotated-video/reconstruct")
def reconstruct_survey_annotated_video(
    survey_id: str,
    db: DBSession,
    payload: ReconstructVideoRequest | None = None,
):
    """Generate annotated_inference.mp4 from existing persisted detections & frames without rerunning detection."""
    _get_survey_or_404(db, survey_id)
    req = payload or ReconstructVideoRequest()

    assets = db.scalars(
        select(PhysicalAsset)
        .options(selectinload(PhysicalAsset.attribute_predictions))
        .where(PhysicalAsset.survey_run_id == survey_id)
    ).all()
    rep_path = settings.output_dir / survey_id / "processing_report.json"
    rep_data: dict[str, Any] = {}
    if rep_path.is_file():
        try:
            rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            rep_data = {}
    model_statuses = rep_data.get("model_statuses") or {}
    mat_verified_default = bool((model_statuses.get("pole_material") or {}).get("mapping_verified", False))

    track_to_asset: dict[int, dict[str, Any]] = {}
    for a in assets:
        mat_rec = next(
            (ap for ap in (a.attribute_predictions or []) if ap.attribute_name == "pole_material" or ap.model_name == "pole_material"),
            None,
        )
        mat_val = a.pole_material
        mat_conf = a.material_confidence
        mat_status = "unavailable"
        if mat_rec is not None:
            raw_av = str(getattr(mat_rec, "availability_status", "") or "")
            if mat_val and not mat_verified_default:
                mat_status = "unverified"
            elif raw_av in {"available", "finalized"} and mat_val:
                mat_status = "finalized"
            elif raw_av:
                mat_status = raw_av
            else:
                mat_status = "unavailable"
        elif mat_val:
            mat_status = "finalized" if mat_verified_default else "unverified"

        cls_status = (
            "needs_review"
            if a.review_required
            else ("finalized" if a.predicted_class else "unavailable")
        )
        try:
            tids = json.loads(a.supporting_track_ids_json) if a.supporting_track_ids_json else []
        except Exception:
            tids = []
        for tid in tids:
            track_to_asset[int(tid)] = {
                "asset_code": a.asset_code,
                "predicted_class": a.predicted_class,
                "classification_confidence": a.classification_confidence,
                "classification_status": cls_status,
                "pole_material": mat_val,
                "material_confidence": mat_conf,
                "material_status": mat_status,
                "material_mapping_verified": mat_verified_default if mat_status != "finalized" else True,
                "review_required": bool(a.review_required),
            }

    try:
        meta = reconstruct_annotated_video_from_artifacts(
            survey_run_id=survey_id,
            track_to_asset=track_to_asset,
            resolution_preset=req.resolution_preset,
            timing_mode=req.timing_mode,
            is_finalized=bool(track_to_asset),
            model_statuses=model_statuses or None,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    repo.save_export_artifact(
        db,
        survey_id,
        "annotated_video",
        Path(meta["file_path"]),
        int(meta.get("sampled_frame_count") or 0),
        metadata=meta,
    )
    return {"survey_run_id": survey_id, "reconstructed": True, "metadata": meta}


@router.get("/surveys/{survey_id}/live-inference/frame")
def get_survey_live_inference_frame(survey_id: str, db: DBSession, raw: bool = False):
    _get_survey_or_404(db, survey_id)
    reports_dir = settings.processed_data_dir / survey_id / "reports"
    jpeg = live_inference_store.get_preview_frame_jpeg(survey_id, reports_dir=reports_dir, raw=raw)
    if jpeg is None:
        raise HTTPException(status_code=404, detail="No live inference preview frame available yet.")
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@router.get("/surveys/{survey_id}/live-inference/crop")
def get_survey_live_inference_crop(survey_id: str, path: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    allowed_det = settings.processed_data_dir / survey_id / "detections"
    allowed_assets = settings.processed_data_dir / survey_id / "assets"
    target = Path(path)
    try:
        safe = _ensure_within_base(target, allowed_det)
    except HTTPException:
        safe = _ensure_within_base(target, allowed_assets)
    return FileResponse(path=str(safe), media_type="image/jpeg", filename=safe.name)


# ==========================================
# ASSETS, EVIDENCE, GEOLOCATION CONTEXT & MANUAL REVIEW
# ==========================================

@router.get("/surveys/{survey_id}/assets", response_model=list[PhysicalAssetSummaryResponse])
def list_survey_assets(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    stmt = (
        select(PhysicalAsset)
        .where(PhysicalAsset.survey_run_id == survey_id)
        .options(selectinload(PhysicalAsset.attribute_predictions))
        .order_by(PhysicalAsset.asset_code)
    )
    return db.scalars(stmt).all()


@router.get(
    "/surveys/{survey_id}/assets/review-required",
    response_model=list[PhysicalAssetSummaryResponse],
)
def list_review_required_assets(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    stmt = (
        select(PhysicalAsset)
        .where(
            PhysicalAsset.survey_run_id == survey_id,
            PhysicalAsset.review_required.is_(True),
        )
        .options(selectinload(PhysicalAsset.attribute_predictions))
        .order_by(PhysicalAsset.asset_code)
    )
    return db.scalars(stmt).all()


@router.get("/assets/{asset_id}")
def get_asset_details(asset_id: str, db: DBSession):
    stmt = (
        select(PhysicalAsset)
        .where(PhysicalAsset.id == asset_id)
        .options(
            selectinload(PhysicalAsset.selected_observations),
            selectinload(PhysicalAsset.geolocation_estimates),
            selectinload(PhysicalAsset.classification_results),
            selectinload(PhysicalAsset.attribute_predictions),
            selectinload(PhysicalAsset.review_records),
        )
    )
    asset = db.scalars(stmt).first()
    if asset is None:
        raise HTTPException(status_code=404, detail="Physical asset not found.")
    ctx = repo.get_survey_context(db, asset.survey_run_id)
    evidence_json = None
    ev_path = (
        settings.processed_data_dir
        / asset.survey_run_id
        / "assets"
        / asset.asset_code
        / "evidence.json"
    )
    if ev_path.is_file():
        evidence_json = json.loads(ev_path.read_text(encoding="utf-8"))

    cand_obs: list[dict[str, Any]] = []
    if isinstance(evidence_json, dict):
        cand_obs = list(evidence_json.get("phase5a_full_pole_candidates") or [])

    return {
        "id": asset.id,
        "survey_run_id": asset.survey_run_id,
        "internal_asset_id": (evidence_json or {}).get("internal_asset_id"),
        "candidate_full_pole_observations": cand_obs,
        "survey_context": (
            {
                "substation_name": ctx["substation"].name,
                "feeder_name": ctx["feeder"].name,
                "network_type": ctx["workspace"].network_type,
                "survey_name": ctx["survey_run"].name,
            }
            if ctx
            else None
        ),
        "asset_code": asset.asset_code,
        "association_status": asset.association_status,
        "supporting_track_ids": json.loads(asset.supporting_track_ids_json) if asset.supporting_track_ids_json else [],
        "predicted_class": asset.predicted_class,
        "detection_confidence": asset.detection_confidence,
        "classification_confidence": asset.classification_confidence,
        "detection_model_version": asset.detection_model_version,
        "classification_model_version": asset.classification_model_version,
        "latitude": asset.latitude,
        "longitude": asset.longitude,
        "coordinate_method": asset.coordinate_method,
        "coordinate_status": asset.coordinate_status,
        "coordinate_quality_score": asset.coordinate_quality_score,
        "gps_dispersion_meters": asset.gps_dispersion_meters,
        "pole_material": asset.pole_material,
        "material_confidence": asset.material_confidence,
        "source_type": getattr(asset, "source_type", "video_srt"),
        "source_image_path": getattr(asset, "source_image_path", None),
        "source_image_filename": getattr(asset, "source_image_filename", None),
        "capture_timestamp": getattr(asset, "capture_timestamp", None),
        "coordinate_source": getattr(asset, "coordinate_source", None),
        "coordinate_provenance": (
            json.loads(asset.coordinate_provenance_json)
            if getattr(asset, "coordinate_provenance_json", None)
            else None
        ),
        "source_video": asset.source_video,
        "source_srt": asset.source_srt,
        "source_frame_index": asset.source_frame_index,
        "global_frame_index": asset.global_frame_index,
        "recording_timestamp": asset.recording_timestamp,
        "review_required": asset.review_required,
        "review_reason": asset.review_reason,
        "top_view_image_path": asset.top_view_image_path,
        "classification_image_path": asset.classification_image_path,
        "evidence": evidence_json,
        "selected_observations": [
            {
                "view_type": o.view_type,
                "frame_index": o.frame_index,
                "source_frame_index": o.source_frame_index,
                "timestamp_ms": o.timestamp_ms,
                "playback_timestamp": o.playback_timestamp,
                "source_video": o.source_video,
                "bbox": json.loads(o.bbox_json) if o.bbox_json else [],
                "detection_confidence": o.detection_confidence,
                "suitability_score": o.suitability_score,
                "selection_method": o.selection_method,
                "image_path": o.image_path,
                "evidence": json.loads(o.evidence_json) if o.evidence_json else {},
                "requires_review": o.requires_review,
                "review_reason": o.review_reason,
            }
            for o in asset.selected_observations
        ],
        "geolocation_estimates": [
            {
                "latitude": g.latitude,
                "longitude": g.longitude,
                "coordinate_method": g.coordinate_method,
                "coordinate_status": g.coordinate_status,
                "selected_frame_index": g.selected_frame_index,
                "selected_telemetry_index": g.selected_telemetry_index,
                "gps_neighbourhood_size": g.gps_neighbourhood_size,
                "gps_repeat_count": g.gps_repeat_count,
                "gps_cluster_size": g.gps_cluster_size,
                "gps_dispersion_meters": g.gps_dispersion_meters,
                "top_view_suitability": g.top_view_suitability,
                "coordinate_quality_score": g.coordinate_quality_score,
                "review_required": g.review_required,
                "review_reason": g.review_reason,
                "diagnostics": json.loads(g.diagnostics_json) if g.diagnostics_json else {},
            }
            for g in asset.geolocation_estimates
        ],
        "classification_results": [
            {
                "predicted_class": c.predicted_class,
                "confidence": c.confidence,
                "probabilities": json.loads(c.probabilities_json) if c.probabilities_json else {},
                "model_name": c.model_name,
                "model_version": c.model_version,
                "used_top_region": c.used_top_region,
                "observations_used": c.observations_used,
                "contextual_mismatch": c.contextual_mismatch,
                "review_required": c.review_required,
                "review_reason": c.review_reason,
            }
            for c in asset.classification_results
        ],
        "attribute_predictions": [
            {
                "attribute_name": ap.attribute_name,
                "predicted_value": ap.predicted_value,
                "confidence": ap.confidence,
                "model_name": ap.model_name,
                "model_version": ap.model_version,
                "availability_status": ap.availability_status,
                "details": ap.details,
            }
            for ap in asset.attribute_predictions
        ],
        "reviews": [
            {
                "id": r.id,
                "reviewer": r.reviewer,
                "decision": r.decision,
                "reviewed_class": r.reviewed_class,
                "reviewed_latitude": r.reviewed_latitude,
                "reviewed_longitude": r.reviewed_longitude,
                "reviewed_material": r.reviewed_material,
                "notes": r.notes,
                "created_at": r.created_at.isoformat(),
            }
            for r in asset.review_records
        ],
    }


@router.get("/assets/{asset_id}/geolocation-context")
def get_asset_geolocation_context(
    asset_id: str,
    db: DBSession,
    window: int = Query(default=6, ge=1, le=120),
):
    """Return neighbouring SRT entries around the selected top-view observation for GPS review."""
    if window not in {6, 15, 30, 60}:
        raise HTTPException(status_code=422, detail="window must be one of 6, 15, 30, or 60.")
    stmt = (
        select(PhysicalAsset)
        .where(PhysicalAsset.id == asset_id)
        .options(selectinload(PhysicalAsset.geolocation_estimates))
    )
    asset = db.scalars(stmt).first()
    if asset is None:
        raise HTTPException(status_code=404, detail="Physical asset not found.")

    geo = asset.geolocation_estimates[-1] if asset.geolocation_estimates else None
    center_idx = geo.selected_telemetry_index if geo else None
    session_rec = (
        db.get(RecordingSessionRecord, asset.session_id) if asset.session_id else None
    )

    telemetry_path = (
        Path(session_rec.master_telemetry_path)
        if session_rec and session_rec.master_telemetry_path
        else settings.processed_data_dir
        / asset.survey_run_id
        / "sessions"
        / "session_001"
        / "telemetry"
        / "master_telemetry.jsonl"
    )
    if not telemetry_path.is_file() or center_idx is None:
        img_prov = (
            json.loads(asset.coordinate_provenance_json)
            if getattr(asset, "coordinate_provenance_json", None)
            else None
        )
        return {
            "asset_id": asset.id,
            "asset_code": asset.asset_code,
            "source_type": getattr(asset, "source_type", "video_srt"),
            "source_image_filename": getattr(asset, "source_image_filename", None),
            "capture_timestamp": getattr(asset, "capture_timestamp", None),
            "coordinate_source": getattr(asset, "coordinate_source", None),
            "coordinate_provenance": img_prov,
            "window": window,
            "selected_latitude": asset.latitude,
            "selected_longitude": asset.longitude,
            "selected_telemetry_index": center_idx,
            "coordinate_status": asset.coordinate_status,
            "coordinate_method": asset.coordinate_method,
            "gps_dispersion_meters": asset.gps_dispersion_meters,
            "entries": [],
        }

    records = [
        json.loads(line)
        for line in telemetry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start_i = max(0, center_idx - window)
    end_i = min(len(records), center_idx + window + 1)

    rep_lat = asset.latitude
    rep_lon = asset.longitude
    entries = []
    for idx in range(start_i, end_i):
        rec = records[idx]
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        dist_m = None
        in_cluster = False
        if (
            rep_lat is not None
            and rep_lon is not None
            and is_valid_coordinate(lat, lon)
        ):
            dist_m = round(haversine_meters(rep_lat, rep_lon, float(lat), float(lon)), 3)
            in_cluster = dist_m <= settings.gps_cluster_radius_meters

        entries.append(
            {
                "relative_entry": idx - center_idx,
                "telemetry_index": idx,
                "frame_index": rec.get("global_frame_index"),
                "recording_timestamp": rec.get("original_recording_timestamp"),
                "latitude": lat,
                "longitude": lon,
                "relative_altitude": rec.get("relative_altitude"),
                "distance_from_selected_m": dist_m,
                "in_cluster": in_cluster,
                "is_selected_center": idx == center_idx,
            }
        )

    return {
        "asset_id": asset.id,
        "asset_code": asset.asset_code,
        "window": window,
        "selected_latitude": rep_lat,
        "selected_longitude": rep_lon,
        "selected_telemetry_index": center_idx,
        "coordinate_status": asset.coordinate_status,
        "coordinate_method": asset.coordinate_method,
        "gps_dispersion_meters": asset.gps_dispersion_meters,
        "entries": entries,
    }


@router.get("/assets/{asset_id}/images/{view_type}")
def get_asset_evidence_image(
    asset_id: str,
    view_type: Literal[
        "top_view",
        "front_view",
        "classification_view",
        "full_view",
        "original_full_view",
        "enhanced_view",
        "material_view",
        "annotated_frame",
    ],
    db: DBSession,
):
    asset = db.get(PhysicalAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="Physical asset not found.")
    allowed_base = settings.processed_data_dir / asset.survey_run_id / "assets"
    asset_dir = allowed_base / asset.asset_code
    obs_by_type = {
        o.view_type: Path(o.image_path)
        for o in db.scalars(select(SelectedObservation).where(SelectedObservation.physical_asset_id == asset.id)).all()
        if o.image_path
    }
    candidate_map = {
        "top_view": (
            Path(asset.top_view_image_path)
            if asset.top_view_image_path
            else obs_by_type.get("top_view", asset_dir / "top_view.jpg")
        ),
        "front_view": obs_by_type.get("front_view", asset_dir / "front_view.jpg"),
        "classification_view": (
            Path(asset.classification_image_path)
            if asset.classification_image_path
            else asset_dir / "classification_view.jpg"
        ),
        "full_view": obs_by_type.get("full_view", asset_dir / "full_view.jpg"),
        "original_full_view": obs_by_type.get("full_view", asset_dir / "full_view.jpg"),
        "enhanced_view": asset_dir / "enhanced_view.jpg",
        "material_view": asset_dir / "material_view.jpg",
        "annotated_frame": asset_dir / "annotated_frame.jpg",
    }
    target = candidate_map[view_type]
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"{view_type} image not available for asset.")
    safe_file = _ensure_within_base(target, allowed_base)
    ext = safe_file.suffix.lower()
    mtype = "image/png" if ext == ".png" else ("image/tiff" if ext in {".tif", ".tiff"} else "image/jpeg")
    return FileResponse(path=str(safe_file), media_type=mtype, filename=safe_file.name)


@router.post("/assets/{asset_id}/review")
def submit_asset_review(
    asset_id: str,
    payload: ManualReviewRequest,
    db: DBSession,
):
    if (payload.reviewed_latitude is None) != (payload.reviewed_longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Provide both reviewed_latitude and reviewed_longitude together.",
        )
    try:
        rev = repo.record_manual_review(
            db=db,
            asset_id=asset_id,
            reviewer=payload.reviewer,
            decision=payload.decision,
            reviewed_class=payload.reviewed_class,
            reviewed_latitude=payload.reviewed_latitude,
            reviewed_longitude=payload.reviewed_longitude,
            reviewed_material=payload.reviewed_material,
            reviewed_top_view_frame=payload.reviewed_top_view_frame,
            reviewed_classification_view_frame=payload.reviewed_classification_view_frame,
            reviewed_classification_image_path=payload.reviewed_classification_image_path,
            reviewed_top_view_image_path=payload.reviewed_top_view_image_path,
            reviewed_full_view_image_path=payload.reviewed_full_view_image_path,
            reviewed_front_view_image_path=payload.reviewed_front_view_image_path,
            duplicate_of_asset_code=payload.duplicate_of_asset_code,
            false_positive_category=payload.false_positive_category,
            notes=payload.notes,
        )
    except ValueError as exc:
        msg = str(exc)
        status = 422 if ("Invalid pole material" in msg or "must belong to" in msg) else 404
        raise HTTPException(status_code=status, detail=msg) from exc
    return {
        "review_id": rev.id,
        "physical_asset_id": rev.physical_asset_id,
        "decision": rev.decision,
        "created_at": rev.created_at.isoformat(),
    }


# ==========================================
# EXPORTS, EXCEL PREVIEW, ARTIFACTS & REPORTS
# ==========================================

@router.get("/surveys/{survey_id}/exports", response_model=list[ExportArtifactResponse])
def list_survey_exports(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    stmt = select(ExportArtifact).where(ExportArtifact.survey_run_id == survey_id)
    return db.scalars(stmt).all()


@router.get("/surveys/{survey_id}/excel-preview")
def get_excel_preview(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    rows = repo.build_asset_export_rows(db, survey_id)
    columns = load_excel_column_mapping()
    xlsx_path = settings.output_dir / survey_id / "asset_inventory.xlsx"
    sheets = ["Asset Inventory"]
    if xlsx_path.is_file():
        try:
            import openpyxl

            wb = openpyxl.load_workbook(str(xlsx_path), read_only=True)
            if wb.sheetnames:
                sheets = list(wb.sheetnames)
            wb.close()
        except Exception:
            pass
    return {
        "survey_run_id": survey_id,
        "workbook_exists": xlsx_path.is_file(),
        "workbook_size_bytes": xlsx_path.stat().st_size if xlsx_path.is_file() else 0,
        "sheets": sheets,
        "columns": columns,
        "total_rows": len(rows),
        "review_required_rows": sum(1 for r in rows if r["review_required"]),
        "rows": rows,
    }


@router.post("/surveys/{survey_id}/exports/regenerate")
def regenerate_survey_exports(
    survey_id: str,
    db: DBSession,
    payload: RegenerateExportsRequest | None = Body(default=None),
):
    _get_survey_or_404(db, survey_id)
    policy = payload.export_policy if payload is not None else "draft_include_proposed"
    include_fp = bool(payload.include_suspected_false_positives) if payload is not None else False
    try:
        exports = repo.regenerate_exports_from_db(
            db,
            survey_id,
            export_policy=policy,
            include_suspected_false_positives=include_fp,
        )
        return {"survey_run_id": survey_id, "regenerated": True, "exports": exports}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


_FINAL_EXPORT_ARTIFACT_MAP: dict[str, tuple[str, str, str, str]] = {
    "ht_excel": ("excel/HT_pole_import.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "HT Pole Import Excel (.xlsx)", "excel"),
    "lt_excel": ("excel/LT_pole_import.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "LT Pole Import Excel (.xlsx)", "excel"),
    "dtc_excel": ("excel/DTC_import.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "DTC Import Excel (.xlsx)", "excel"),
    "ht_lt_composite_excel": ("excel/HT_LT_composite_pole_import.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "HT-LT Composite Pole Import Excel (.xlsx)", "excel"),
    "images_11kv_pole": ("downloads/images_11kv_pole.zip", "application/zip", "11kV Pole Images (ZIP)", "images"),
    "images_33kv_pole": ("downloads/images_33kv_pole.zip", "application/zip", "33kV Pole Images (ZIP)", "images"),
    "images_ht_combined": ("downloads/images_ht_combined.zip", "application/zip", "Combined HT Images (ZIP)", "images"),
    "images_lt_pole": ("downloads/images_lt_pole.zip", "application/zip", "LT Pole Images (ZIP)", "images"),
    "images_dtc": ("downloads/images_dtc.zip", "application/zip", "DTC Images (ZIP)", "images"),
    "images_ht_lt_composite": ("downloads/images_ht_lt_composite.zip", "application/zip", "HT-LT Composite Images (ZIP)", "images"),
    "images_all_poles": ("downloads/images_all_poles.zip", "application/zip", "All Finalized Pole Images (ZIP)", "images"),
    "all_excel_files": ("downloads/all_excel_files.zip", "application/zip", "All 4 Category Excel Files (ZIP)", "package"),
    "complete_survey_deliverables": ("downloads/complete_survey_deliverables.zip", "application/zip", "Complete Survey Deliverables (ZIP)", "package"),
    "geojson": ("gis/assets.geojson", "application/geo+json", "GeoJSON Export", "gis"),
    "kml": ("gis/assets.kml", "application/vnd.google-earth.kml+xml", "KML Export", "gis"),
    "csv": ("gis/asset_inventory.csv", "text/csv", "Asset Inventory CSV", "gis"),
    "json": ("gis/assets.json", "application/json", "Asset Inventory JSON", "gis"),
    "processing_report": ("reports/processing_report.json", "application/json", "Processing Report (JSON)", "report"),
    "export_validation_report": ("reports/export_validation_report.json", "application/json", "Export Validation Report (JSON)", "report"),
    "technical_xlsx": ("reports/technical_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "Technical Diagnostics Workbook (.xlsx)", "report"),
}


@router.get("/surveys/{survey_id}/final-exports")
def get_survey_final_exports(survey_id: str, db: DBSession):
    """Return Phase 8/9 final category-wise Excels, class-wise image ZIPs, and reconciliation validation status."""
    _get_survey_or_404(db, survey_id)
    final_root = settings.output_dir / survey_id / "final_exports"
    val_path = final_root / "reports" / "export_validation_report.json"
    validation_report = None
    if val_path.is_file():
        try:
            validation_report = json.loads(val_path.read_text(encoding="utf-8"))
        except Exception:
            validation_report = None

    row_counts = (validation_report or {}).get("excel_row_counts_by_category") or {}
    img_counts = (validation_report or {}).get("image_counts_by_category") or {}

    items: list[dict[str, Any]] = []
    for key, (rel_path, _, label, group) in _FINAL_EXPORT_ARTIFACT_MAP.items():
        fpath = final_root / rel_path
        exists = fpath.is_file() and fpath.stat().st_size > 0
        count: int | None = None
        if key == "ht_excel":
            count = row_counts.get("HT", 0)
        elif key == "lt_excel":
            count = row_counts.get("LT", 0)
        elif key == "dtc_excel":
            count = row_counts.get("DTC", 0)
        elif key == "ht_lt_composite_excel":
            count = row_counts.get("HTLT", 0)
        elif key == "images_ht_combined":
            count = img_counts.get("11kv_pole", 0) + img_counts.get("33kv_pole", 0)
        elif key.startswith("images_"):
            count = img_counts.get(key.removeprefix("images_"), 0)

        items.append(
            {
                "key": key,
                "label": label,
                "group": group,
                "filename": fpath.name,
                "available": exists,
                "item_count": count,
                "file_size_bytes": fpath.stat().st_size if fpath.is_file() else 0,
                "download_url": f"{settings.api_prefix}/surveys/{survey_id}/final-exports/download/{key}" if exists else None,
            }
        )

    return {
        "survey_run_id": survey_id,
        "generated": val_path.is_file(),
        "validation_report": validation_report,
        "items": items,
    }


@router.get("/surveys/{survey_id}/final-exports/preview/{category}")
def preview_final_category_excel(
    survey_id: str,
    category: str,
    db: DBSession,
    limit: int = Query(default=50, ge=1, le=250),
):
    from backend.app.engines.export.final_export_packager import CATEGORY_WORKBOOK_META

    _get_survey_or_404(db, survey_id)
    cat = category.strip().upper()
    if cat not in CATEGORY_WORKBOOK_META:
        raise HTTPException(status_code=422, detail=f"Unsupported category '{category}'. Use HT, LT, DTC, or HTLT.")
    fname, sheet = CATEGORY_WORKBOOK_META[cat]
    final_root = settings.output_dir / survey_id / "final_exports"
    xp = final_root / "excel" / fname
    if not xp.is_file():
        raise HTTPException(status_code=404, detail=f"{fname} not generated yet for survey.")

    import openpyxl

    wb = openpyxl.load_workbook(xp, read_only=True, data_only=True)
    ws = wb.active
    headers: list[str] = []
    rows: list[dict[str, Any]] = []
    total_rows = 0
    for idx, row_vals in enumerate(ws.iter_rows(values_only=True)):
        if idx == 0:
            headers = [str(v or "") for v in row_vals]
            continue
        total_rows += 1
        if len(rows) < limit:
            rows.append({h: row_vals[c_i] if c_i < len(row_vals) else None for c_i, h in enumerate(headers)})
    wb.close()

    return {
        "survey_run_id": survey_id,
        "category": cat,
        "filename": fname,
        "sheet_name": sheet,
        "column_count": len(headers),
        "headers": headers,
        "total_rows": total_rows,
        "rows": rows,
    }


@router.get("/surveys/{survey_id}/final-exports/download/{artifact_key}")
def download_final_export_artifact(survey_id: str, artifact_key: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    spec = _FINAL_EXPORT_ARTIFACT_MAP.get(artifact_key)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Unknown final export artifact '{artifact_key}'.")
    rel_path, media_type, _, _ = spec
    final_root = settings.output_dir / survey_id / "final_exports"
    target = final_root / rel_path
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Final export file '{target.name}' not found.")
    safe_file = _ensure_within_base(target, final_root)
    return FileResponse(path=str(safe_file), media_type=media_type, filename=f"{survey_id[:8]}_{safe_file.name}")


@router.get("/surveys/{survey_id}/artifacts")
def list_all_survey_artifacts(survey_id: str, db: DBSession):
    """Inventory all generated preparation, inference, and export artifacts with real availability."""
    _get_survey_or_404(db, survey_id)
    proc_dir = settings.processed_data_dir / survey_id
    out_dir = settings.output_dir / survey_id

    artifacts: list[dict[str, Any]] = []

    def add_artifact(name: str, category: str, path: Path, download_url: str | None, session_id: str | None = None):
        exists = path.is_file()
        artifacts.append(
            {
                "name": name,
                "category": category,
                "session_id": session_id,
                "available": exists,
                "file_size_bytes": path.stat().st_size if exists else 0,
                "download_url": download_url if exists else None,
            }
        )

    add_artifact(
        "Input Manifest",
        "manifest",
        proc_dir / "manifests" / "input_manifest.json",
        f"{settings.api_prefix}/surveys/{survey_id}/input-validation",
    )
    add_artifact(
        "Session Manifest",
        "manifest",
        proc_dir / "manifests" / "session_manifest.json",
        f"{settings.api_prefix}/surveys/{survey_id}/sessions",
    )

    sessions_dir = proc_dir / "sessions"
    if sessions_dir.is_dir():
        for s_dir in sorted(sessions_dir.iterdir()):
            if not s_dir.is_dir():
                continue
            sid = s_dir.name
            base_dl = f"{settings.api_prefix}/surveys/{survey_id}/sessions/{sid}/download"
            _, merged_dl_ok, merged_size = _has_downloadable_session_video(survey_id, sid)
            artifacts.append(
                {
                    "name": "Merged Video",
                    "category": "video",
                    "session_id": sid,
                    "available": merged_dl_ok,
                    "file_size_bytes": merged_size,
                    "download_url": f"{base_dl}/merged_video" if merged_dl_ok else None,
                }
            )
            add_artifact("Video Merge Report", "report", s_dir / "video" / "video_merge_report.json", f"{base_dl}/video_merge_report", sid)
            add_artifact("Master SRT", "telemetry", s_dir / "telemetry" / "master.srt", f"{base_dl}/master_srt", sid)
            add_artifact("Structured Telemetry (JSONL)", "telemetry", s_dir / "telemetry" / "master_telemetry.jsonl", f"{base_dl}/master_telemetry", sid)
            add_artifact("SRT Merge Report", "report", s_dir / "telemetry" / "srt_merge_report.json", f"{base_dl}/srt_merge_report", sid)
            add_artifact("Frame Mapping (JSONL)", "synchronization", s_dir / "synchronization" / "frame_mapping.jsonl", f"{base_dl}/frame_mapping", sid)
            add_artifact("Synchronization Report", "report", s_dir / "synchronization" / "sync_report.json", f"{base_dl}/sync_report", sid)

    export_defs = [
        ("Annotated Inference Video (MP4)", "video", "annotated_inference.mp4", "annotated_video"),
        ("Asset Inventory Excel", "excel", "asset_inventory.xlsx", "xlsx"),
        ("Technical Report Excel", "excel", "technical_report.xlsx", "technical_xlsx"),
        ("Asset Inventory CSV", "csv", "asset_inventory.csv", "csv"),
        ("Assets KML", "gis", "assets.kml", "kml"),
        ("Assets GeoJSON", "gis", "assets.geojson", "geojson"),
        ("Assets JSON", "json", "assets.json", "json"),
        ("Processing Report", "report", "processing_report.json", "report"),
    ]
    for label, cat, fname, fmt in export_defs:
        add_artifact(
            label,
            cat,
            out_dir / fname,
            f"{settings.api_prefix}/surveys/{survey_id}/exports/{fmt}/download",
        )

    seg_manifest = _load_segments_manifest(survey_id)
    if seg_manifest and (seg_manifest.get("finalized_segments_count") or 0) > 0:
        partial_p = proc_dir / "annotated_segments" / "partial_annotated_inference.mp4"
        seg_size = (
            partial_p.stat().st_size
            if partial_p.is_file()
            else sum(int(s.get("size_bytes") or 0) for s in seg_manifest.get("segments") or [])
        )
        artifacts.append(
            {
                "name": "Partial Annotated Inference Video (Progressive Segments)",
                "category": "video",
                "session_id": None,
                "available": True,
                "file_size_bytes": seg_size,
                "download_url": f"{settings.api_prefix}/surveys/{survey_id}/annotated-video/partial/download",
            }
        )

    return {"survey_run_id": survey_id, "artifacts": artifacts}


@router.get("/surveys/{survey_id}/exports/{export_format}/download")
def download_survey_export(
    survey_id: str,
    export_format: Literal["xlsx", "technical_xlsx", "csv", "kml", "geojson", "json", "report", "annotated_video"],
    db: DBSession,
):
    _get_survey_or_404(db, survey_id)
    allowed_base = settings.output_dir / survey_id
    art = db.scalars(
        select(ExportArtifact).where(
            ExportArtifact.survey_run_id == survey_id,
            ExportArtifact.format == export_format,
        )
    ).first()
    if art is None:
        if export_format == "annotated_video" and (allowed_base / "annotated_inference.mp4").is_file():
            safe_file = _ensure_within_base(allowed_base / "annotated_inference.mp4", allowed_base)
            return FileResponse(
                path=str(safe_file),
                media_type="video/mp4",
                filename=f"{survey_id}_annotated_inference.mp4",
            )
        raise HTTPException(status_code=404, detail=f"Export format '{export_format}' not found for survey.")

    safe_file = _ensure_within_base(Path(art.file_path), allowed_base)

    media_types = {
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "technical_xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "csv": "text/csv",
        "kml": "application/vnd.google-earth.kml+xml",
        "geojson": "application/geo+json",
        "json": "application/json",
        "report": "application/json",
        "annotated_video": "video/mp4",
    }
    dl_name = f"{survey_id}_{safe_file.name}" if export_format == "annotated_video" else safe_file.name
    return FileResponse(
        path=str(safe_file),
        media_type=media_types[export_format],
        filename=dl_name,
    )


@router.get("/surveys/{survey_id}/report")
def get_survey_processing_report(survey_id: str, db: DBSession):
    _get_survey_or_404(db, survey_id)
    report_path = settings.output_dir / survey_id / "processing_report.json"
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="Processing report not found for survey.")
    return json.loads(report_path.read_text(encoding="utf-8"))


# ==========================================
# SETTINGS & SYSTEM DIAGNOSTICS
# ==========================================

@router.get("/settings")
def get_application_settings():
    return {
        "read_only": {
            "app_name": settings.app_name,
            "app_version": settings.app_version,
            "environment": settings.environment,
            "api_host": settings.api_host,
            "api_port": settings.api_port,
            "api_prefix": settings.api_prefix,
            "raw_data_dir": str(settings.raw_data_dir),
            "processed_data_dir": str(settings.processed_data_dir),
            "output_dir": str(settings.output_dir),
            "models_dir": str(settings.models_dir),
            "models_config_path": str(settings.models_config_path),
            "excel_column_mapping_path": str(settings.excel_column_mapping_path),
            "ffmpeg_path": settings.ffmpeg_path,
            "ffprobe_path": settings.ffprobe_path,
            "max_processing_workers": settings.max_processing_workers,
            "allowed_input_roots": settings.allowed_input_roots,
        },
        "runtime_configurable": {
            "inference_device": settings.inference_device,
            "frame_sample_interval": settings.frame_sample_interval,
            "default_target_sampling_fps": settings.default_target_sampling_fps,
            "default_sampling_mode": settings.default_sampling_mode,
            "default_detection_runtime": settings.default_detection_runtime,
            "cpu_inference_threads": settings.cpu_inference_threads,
            "annotated_video_resolution": settings.annotated_video_resolution,
            "annotated_video_timing_mode": settings.annotated_video_timing_mode,
            "logical_merge_only": settings.logical_merge_only,
            "video_merge_fallback_strategy": settings.video_merge_fallback_strategy,
            "session_max_temporal_gap_seconds": settings.session_max_temporal_gap_seconds,
            "session_max_spatial_gap_meters": settings.session_max_spatial_gap_meters,
            "sync_tolerance_ms": settings.sync_tolerance_ms,
            "detection_confidence_threshold": settings.detection_confidence_threshold,
            "detection_strong_confidence_threshold": settings.detection_strong_confidence_threshold,
            "detection_candidate_collection_threshold": settings.detection_candidate_collection_threshold,
            "detection_filtering_mode": settings.detection_filtering_mode,
            "tracker_existing_track_support_threshold": settings.tracker_low_conf_threshold,
            "tracker_allow_low_confidence_new_tracks": settings.tracker_allow_low_confidence_new_tracks,
            "accuracy_profile": settings.accuracy_profile,
            "tracker_suppress_same_frame_duplicates": settings.tracker_suppress_same_frame_duplicates,
            "tracklet_association_enabled": settings.tracklet_association_enabled,
            "asset_grouping_auto_merge_enabled": settings.asset_grouping_auto_merge_enabled,
            "classification_min_confidence": settings.classification_min_confidence,
            "gps_neighbourhood_frames": settings.gps_neighbourhood_frames,
            "gps_cluster_radius_meters": settings.gps_cluster_radius_meters,
            "top_view_min_suitability_score": settings.top_view_min_suitability_score,
            "excel_thumbnail_width": settings.excel_thumbnail_width,
            "excel_thumbnail_height": settings.excel_thumbnail_height,
            "excel_embed_thumbnails": settings.excel_embed_thumbnails,
            "enable_optional_attributes": settings.enable_optional_attributes,
        },
    }


@router.patch("/settings")
def update_runtime_settings(payload: RuntimeSettingsUpdate):
    updates = payload.model_dump(exclude_none=True)
    for field_name, val in updates.items():
        if hasattr(settings, field_name):
            setattr(settings, field_name, val)
    return get_application_settings()


@router.get("/diagnostics")
def run_system_diagnostics(db: DBSession):
    db_ok = False
    alembic_rev = None
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
        row = db.execute(text("SELECT version_num FROM alembic_version LIMIT 1")).first()
        alembic_rev = row[0] if row else None
    except Exception:
        pass

    ffmpeg_ok = shutil.which(settings.ffmpeg_path) is not None
    ffprobe_ok = shutil.which(settings.ffprobe_path) is not None
    raw_ok = settings.raw_data_dir.exists()
    out_ok = settings.output_dir.exists() or settings.output_dir.parent.exists()

    disk_usage = shutil.disk_usage(settings.project_root)
    free_gb = round(disk_usage.free / (1024 ** 3), 2)
    total_gb = round(disk_usage.total / (1024 ** 3), 2)

    ml_runtimes = get_runtime_capabilities()
    cuda_available = False
    if ml_runtimes.get("torch"):
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    model_avail = ModelRegistry(device=settings.inference_device).check_availability()

    return {
        "backend_connectivity": True,
        "database_connected": db_ok,
        "alembic_revision": alembic_rev,
        "ffmpeg_available": ffmpeg_ok,
        "ffprobe_available": ffprobe_ok,
        "raw_data_dir_accessible": raw_ok,
        "output_dir_accessible": out_ok,
        "disk_free_gb": free_gb,
        "disk_total_gb": total_gb,
        "worker_max_threads": settings.max_processing_workers,
        "cpu_topology": detect_cpu_topology(),
        "inference_device": settings.inference_device,
        "resolved_device": resolve_inference_device(settings.inference_device),
        "cuda_available": cuda_available,
        "ml_runtimes": ml_runtimes,
        "models": model_avail,
    }


@router.get("/diagnostics/report")
def download_diagnostics_report(db: DBSession):
    data = run_system_diagnostics(db)
    content = json.dumps(data, indent=2)
    return StreamingResponse(
        iter([content.encode("utf-8")]),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="msedcl_diagnostics_report.json"'},
    )
