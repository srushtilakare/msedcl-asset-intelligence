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
from backend.app.engines.classification.pole_classifier import (
    AssetClassificationResult,
    classify_physical_pole,
)
from backend.app.engines.detection.pole_detector import PoleDetectorEngine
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
from backend.app.engines.geolocation.pole_geolocation import estimate_pole_geolocation
from backend.app.engines.input.folder_scanner import save_input_manifest, scan_input_folder
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.telemetry.master_srt import generate_master_srt
from backend.app.engines.telemetry.srt_parser import SrtEntry, SrtParseReport, parse_srt_file
from backend.app.engines.telemetry.synchronizer import synchronize_session
from backend.app.engines.tracking.asset_associator import associate_physical_assets
from backend.app.engines.tracking.tracker import ByteTrackStyleTracker
from backend.app.engines.tracking.view_selector import (
    materialize_asset_views,
    select_best_classification_view,
    select_best_material_view,
    select_best_top_view,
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
    iter_session_frames,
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
        "top_view_min_suitability_score": float(
            cfg.get("top_view_min_suitability_score")
            if cfg.get("top_view_min_suitability_score") is not None
            else settings.top_view_min_suitability_score
        ),
        "tracker_max_age_frames": int(
            cfg.get("tracker_max_age_frames")
            if cfg.get("tracker_max_age_frames") is not None
            else settings.tracker_max_age_frames
        ),
        "tracker_iou_threshold": float(
            cfg.get("tracker_iou_threshold")
            if cfg.get("tracker_iou_threshold") is not None
            else settings.tracker_iou_threshold
        ),
        "enable_optional_attributes": bool(
            cfg.get("enable_optional_attributes")
            if cfg.get("enable_optional_attributes") is not None
            else settings.enable_optional_attributes
        ),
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
            with profiler.measure("database_operations_s"):
                repo.clear_run_inference_results(self.db, run.id)
            eff_cfg = state["effective_config"]
            session_manifest = state["session_manifest"]
            reports_dir = state.get("reports_dir")
            sessions_list = session_manifest["sessions"]

            sampling_mode = str(eff_cfg.get("sampling_mode") or "legacy_interval")
            target_sampling_fps = eff_cfg.get("target_sampling_fps")
            est_info = estimate_sampled_frames(
                sessions_list,
                sync_reports=state.get("sync_reports"),
                target_sampling_fps=target_sampling_fps,
                sampling_mode=sampling_mode,
                sample_interval=eff_interval,
                max_duration_seconds=eff_cfg.get("max_duration_seconds"),
                max_frames=eff_cfg.get("max_frames"),
            )
            total_expected_all = max(1, int(est_info["estimated_sampled_frames"]))
            source_video_fps = float(est_info["source_video_fps"])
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
            active_rt = getattr(detector_adapter, "active_runtime", None) or eff_cfg.get("detection_runtime") or "pytorch"
            eff_cfg["resolved_detection_runtime"] = active_rt
            det_arch = (detector_adapter.spec.architecture or "").lower()
            eff_imgsz = eff_cfg["detection_image_size"] or max(
                detector_adapter.spec.input_width, detector_adapter.spec.input_height
            )
            eff_cfg["resolved_detection_image_size"] = eff_imgsz
            detector_engine = PoleDetectorEngine(
                detector_adapter,
                conf_threshold=eff_cfg["detection_confidence_threshold"],
                imgsz=eff_imgsz,
                crop_padding=eff_cfg["crop_padding"],
            )
            live_inference_store.start_session(
                run.id,
                job.id,
                device=detector_adapter.resolved_device,
                status_message="Detection model loaded; starting video frame sampling...",
                total_sampled_frames=total_expected_all,
                source_video_fps=source_video_fps,
                target_sampling_fps=target_sampling_fps,
                sampling_mode=sampling_mode,
                detection_runtime=active_rt,
                detection_image_size=eff_imgsz,
            )

            # Prepare progressive annotated inference video writer
            video_writer: ProgressiveAnnotatedVideoWriter | None = None
            if shutil.which(settings.ffmpeg_path) is not None and sessions_list:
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
                    model_label=f"RT-DETR-X ({active_rt} @ {eff_imgsz}px)",
                    resolution_preset=res_preset,
                    segment_size_frames=int(eff_cfg.get("annotated_video_segment_frames") or 10),
                )

            all_tracks: dict[str, list[Any]] = {}
            total_detections = 0
            total_frames_processed = 0
            selected_crops = 0
            t_det_start = time.monotonic()

            # For Ultralytics adapters pass untouched decoded frame so Ultralytics handles imgsz
            # while preserving 1:1 original-resolution crops; resize_width only for custom backends.
            frame_resize = None if det_arch in {"rtdetr", "yolo"} else eff_cfg["detection_image_size"]
            adaptive_ctrl = (
                AdaptiveSamplingController(
                    base_fps=float(target_sampling_fps or 1.0),
                    boost_fps=float(eff_cfg.get("adaptive_boost_fps") or 5.0),
                )
                if sampling_mode == "adaptive_fps"
                else None
            )

            try:
                for sess in sessions_list:
                    sid = sess["session_id"]
                    m_rep = state["merge_reports"][sid]
                    sync_rep = state["sync_reports"][sid]
                    tracker = ByteTrackStyleTracker(
                        iou_threshold=eff_cfg["tracker_iou_threshold"],
                        max_age_frames=eff_cfg["tracker_max_age_frames"],
                        sample_interval=eff_interval,
                    )
                    det_path = detections_dir / f"{sid}_detections.jsonl"
                    sampled_path = detections_dir / f"{sid}_sampled_frames.jsonl"
                    crops_dir = detections_dir / f"{sid}_crops"
                    ev_dir = detections_dir / f"{sid}_evidence"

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
                            target_sampling_fps=target_sampling_fps,
                            sampling_mode=sampling_mode,
                            adaptive_controller=adaptive_ctrl,
                            profiler=profiler,
                        ):
                            total_frames_processed += 1
                            orig_bgr = frame.original_bgr if frame.original_bgr is not None else frame.image_bgr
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
                            )
                            ft = detector_engine.last_frame_timings
                            profiler.record("model_preprocessing_s", ft["preprocess_s"])
                            profiler.record("model_forward_inference_s", ft["inference_s"])
                            profiler.record("detection_postprocessing_s", ft["postprocess_s"])
                            profiler.record("crop_generation_s", ft["crop_gen_s"])
                            profiler.record("crop_saving_s", ft["crop_save_s"])

                            total_detections += len(dets)
                            selected_crops += sum(1 for d in dets if d.crop_path)
                            if adaptive_ctrl is not None:
                                adaptive_ctrl.observe(frame.global_pts_ms, len(dets))

                            with profiler.measure("tracking_s"):
                                assigned = tracker.update(
                                    frame.global_frame_index,
                                    dets,
                                    telemetry=frame.telemetry,
                                )

                            frame_recs: list[dict[str, Any]] = []
                            for tid, d in assigned:
                                rec = d.to_dict()
                                rec["track_id"] = tid
                                det_out.write(json.dumps(rec) + "\n")
                                frame_recs.append(rec)

                            sampled_out.write(
                                json.dumps(
                                    {
                                        "global_frame_index": frame.global_frame_index,
                                        "source_frame_index": frame.source_frame_index,
                                        "source_clip_index": frame.source_clip_index,
                                        "timestamp_ms": frame.global_pts_ms,
                                        "playback_timestamp": frame.global_playback_timestamp,
                                        "detections_count": len(frame_recs),
                                    }
                                )
                                + "\n"
                            )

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

                    if repo.is_job_cancel_requested(self.db, job.id):
                        raise PipelineCancelledError("Cancelled during detection and tracking.")

                    with profiler.measure("tracking_s"):
                        tracks = tracker.finalize_all()
                    all_tracks[sid] = tracks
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

            # Immediately finalize complete annotated inference video right after detection_and_tracking!
            ann_meta: dict[str, Any] | None = None
            if video_writer is not None and video_writer.total_frames_written > 0:
                try:
                    with profiler.measure("annotated_video_generation_s"):
                        ann_meta = video_writer.finalize()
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
                        reports_dir=reports_dir,
                    )
                except Exception as vid_exc:
                    logger.warning("Annotated inference video finalization failed: %s", vid_exc)

            registry.mark_inference_verified("pole_detector")
            det_elapsed = max(1e-3, time.monotonic() - t_det_start)
            measured_fps = round(total_frames_processed / det_elapsed, 3)
            state["session_tracks"] = all_tracks
            out_refs = {"tracks_dir": str(tracks_dir), "detections_dir": str(detections_dir)}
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
                },
                out_refs,
                {
                    "frames_processed": total_frames_processed,
                    "estimated_sampled_frames": total_expected_all,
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
                },
                [],
            )

        if stage_name == "asset_association_and_views":
            session_assets: dict[str, list[dict]] = {}
            warns: list[str] = []
            asset_offset = 0
            crop_pad = state["effective_config"]["crop_padding"]

            for sid, tracks in state["session_tracks"].items():
                assets = associate_physical_assets(tracks)
                # Ensure globally unique asset codes across sessions in the same survey run
                for a in assets:
                    asset_offset += 1
                    a.asset_id = f"POLE-{asset_offset:04d}"

                bundles: list[dict] = []
                for asset in assets:
                    top_view, top_obs = select_best_top_view(
                        asset,
                        min_suitability_score=state["effective_config"]["top_view_min_suitability_score"],
                    )
                    cls_view, cls_obs = select_best_classification_view(asset)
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
                        crop_padding=crop_pad,
                    )
                    if asset.review_required:
                        warns.extend(asset.review_reasons)
                    bundles.append(
                        {
                            "asset": asset,
                            "top_view": top_view,
                            "cls_view": cls_view,
                            "mat_view": mat_view,
                        }
                    )
                session_assets[sid] = bundles

            live_inference_store.update_summary(
                run.id,
                stage="asset_association_and_views",
                estimated_assets=asset_offset,
                reports_dir=state.get("reports_dir"),
            )
            state["session_assets"] = session_assets
            return (
                {"sessions": list(session_assets.keys())},
                {"assets_dir": str(assets_dir)},
                {"physical_assets": asset_offset},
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
            warns: list[str] = []

            for sid, bundles in state["session_assets"].items():
                telemetry_path = Path(state["master_srt_reports"][sid]["master_telemetry_path"])
                telemetry_records = [
                    json.loads(line)
                    for line in telemetry_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]

                frame_pole_counts: dict[int, int] = {}
                for b in bundles:
                    for obs in b["asset"].observations:
                        frame_pole_counts[obs.frame_index] = frame_pole_counts.get(obs.frame_index, 0) + 1

                db_sess = state["session_db_records"].get(sid)
                for b in bundles:
                    asset = b["asset"]
                    top_view = b["top_view"]
                    cls_view = b["cls_view"]
                    mat_view = b.get("mat_view")

                    with profiler.measure("geolocation_s"):
                        geo_res = estimate_pole_geolocation(
                            asset=asset,
                            top_view=top_view,
                            telemetry_records=telemetry_records,
                            frame_pole_counts=frame_pole_counts,
                            neighbourhood_size=eff_cfg["gps_neighbourhood_frames"],
                            cluster_radius_meters=eff_cfg["gps_cluster_radius_meters"],
                        )
                    if classifier is not None:
                        with profiler.measure("electrical_classification_s"):
                            cls_res = classify_physical_pole(
                                asset=asset,
                                classification_view=cls_view,
                                classifier_adapter=classifier,
                                top_view=top_view,
                                network_type=network_type,
                                min_confidence=eff_cfg["classification_confidence_threshold"],
                            )
                        with profiler.measure("material_classification_s"):
                            attr_results = infer_optional_attributes(
                                classification_view=mat_view or cls_view,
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
            live_inference_store.update_summary(
                run.id,
                stage="geolocation_and_classification",
                estimated_assets=len(persisted_bundles),
                reports_dir=state.get("reports_dir"),
            )
            state["asset_bundles"] = persisted_bundles
            return (
                {"network_type": network_type, "mode": run_mode},
                {"physical_assets_persisted": len(persisted_bundles)},
                {
                    "assets_processed": len(persisted_bundles),
                    "review_required_count": sum(1 for b in persisted_bundles if b["db_asset"].review_required),
                    "classified_count": sum(1 for b in persisted_bundles if b["db_asset"].predicted_class is not None),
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
                if mat_info.get("available")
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

            exports = {
                "xlsx": xlsx_path,
                "csv": csv_path,
                "kml": kml_path,
                "geojson": geojson_path,
                "json": json_path,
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
                        repo.save_export_artifact(self.db, run.id, fmt, path_obj, len(asset_rows))

            if missing_exports:
                raise RuntimeError(
                    f"Export verification failed; missing or empty artifacts: {', '.join(missing_exports)}"
                )

            # Enrich finalized annotated video with persisted asset IDs & classifications if available in full mode
            ann_path = run_output_dir / "annotated_inference.mp4"
            if run_mode == "full" and state.get("asset_bundles") and ann_path.is_file():
                track_to_asset: dict[int, dict[str, Any]] = {}
                for b in state["asset_bundles"]:
                    pa = b["db_asset"]
                    try:
                        tids = json.loads(pa.supporting_track_ids_json) if pa.supporting_track_ids_json else []
                    except Exception:
                        tids = []
                    for tid in tids:
                        track_to_asset[int(tid)] = {
                            "asset_code": pa.asset_code,
                            "predicted_class": pa.predicted_class,
                            "pole_material": pa.pole_material,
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
            "error_message": error_message if error_message is not None else refreshed_job.error_message,
            "model_availability": state.get("model_availability"),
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
