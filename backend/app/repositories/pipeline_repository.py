"""Database persistence repository for pipeline jobs, sessions, assets, reviews, and exports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (
    AttributePredictionRecord,
    ClassificationResultRecord,
    DetectedAssetTrack,
    ExportArtifact,
    Feeder,
    GeolocationEstimate,
    PhysicalAsset,
    ProcessingJob,
    ProcessingStageResult,
    RecordingSessionRecord,
    ReviewRecord,
    SelectedObservation,
    SourceFile,
    Substation,
    SurveyRun,
    SurveyWorkspace,
    VideoSrtPairRecord,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def get_survey_context(db: Session, survey_run_id: str) -> dict[str, Any] | None:
    """Fetch SurveyRun along with Workspace, Feeder, and Substation hierarchy."""
    stmt = (
        select(SurveyRun)
        .where(SurveyRun.id == survey_run_id)
        .options(
            selectinload(SurveyRun.workspace)
            .selectinload(SurveyWorkspace.feeder)
            .selectinload(Feeder.substation)
        )
    )
    run = db.scalars(stmt).first()
    if run is None:
        return None
    ws = run.workspace
    feeder = ws.feeder
    sub = feeder.substation
    return {
        "survey_run": run,
        "workspace": ws,
        "feeder": feeder,
        "substation": sub,
    }


def ensure_cli_survey_run(
    db: Session,
    substation_name: str = "Default Substation",
    substation_code: str = "SUB-DEFAULT",
    feeder_name: str = "Default Feeder",
    feeder_code: str = "FDR-DEFAULT",
    network_type: str = "HT",
    survey_name: str | None = None,
    source_folder: str | None = None,
) -> SurveyRun:
    """Ensure a Substation -> Feeder -> Workspace -> SurveyRun exists for CLI execution."""
    sub = db.scalars(select(Substation).where(Substation.name == substation_name)).first()
    if sub is None:
        sub = Substation(name=substation_name, code=substation_code)
        db.add(sub)
        db.commit()
        db.refresh(sub)

    feeder = db.scalars(
        select(Feeder).where(Feeder.substation_id == sub.id, Feeder.name == feeder_name)
    ).first()
    if feeder is None:
        feeder = Feeder(substation_id=sub.id, name=feeder_name, code=feeder_code)
        feeder.workspaces = [
            SurveyWorkspace(network_type="HT"),
            SurveyWorkspace(network_type="LT"),
        ]
        db.add(feeder)
        db.commit()
        db.refresh(feeder)

    net = network_type.upper()
    ws = db.scalars(
        select(SurveyWorkspace).where(
            SurveyWorkspace.feeder_id == feeder.id,
            SurveyWorkspace.network_type == net,
        )
    ).first()
    if ws is None:
        raise ValueError(f"Workspace for network_type '{net}' not found.")

    run_name = survey_name or f"CLI Survey {datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run = SurveyRun(
        workspace_id=ws.id,
        name=run_name,
        source_folder=source_folder,
        status="created",
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def register_source_folder(
    db: Session,
    survey_run_id: str,
    folder_path: str,
    *,
    input_type: str | None = None,
    image_processing_mode: str | None = None,
    recursive_scan: bool | None = None,
) -> SurveyRun:
    run = db.get(SurveyRun, survey_run_id)
    if run is None:
        raise ValueError(f"SurveyRun not found: {survey_run_id}")
    run.source_folder = str(Path(folder_path).expanduser().resolve())
    if input_type is not None:
        run.input_type = input_type
        if input_type == "geotagged_images" and not (image_processing_mode or run.image_processing_mode):
            run.image_processing_mode = "individual_pole_images"
    if image_processing_mode is not None:
        run.image_processing_mode = image_processing_mode
    if recursive_scan is not None:
        run.recursive_scan = bool(recursive_scan)
    db.commit()
    db.refresh(run)
    return run


def create_processing_job(
    db: Session,
    survey_run_id: str,
    mode: str,
    device: str,
    sample_interval: int,
    stage_names: list[str],
    config_dict: dict[str, Any] | None = None,
) -> ProcessingJob:
    job = ProcessingJob(
        survey_run_id=survey_run_id,
        mode=mode,
        status="running",
        device=device,
        sample_interval=sample_interval,
        config_json=json.dumps(config_dict, ensure_ascii=False) if config_dict else None,
        started_at=utc_now(),
    )
    db.add(job)
    db.flush()

    for idx, sname in enumerate(stage_names, start=1):
        db.add(
            ProcessingStageResult(
                job_id=job.id,
                survey_run_id=survey_run_id,
                stage_name=sname,
                stage_order=idx,
                status="pending",
            )
        )
    db.commit()
    db.refresh(job)
    return job


def update_stage_result(
    db: Session,
    job_id: str,
    stage_name: str,
    status: str,
    progress_percent: float | None = None,
    input_refs: dict | None = None,
    output_refs: dict | None = None,
    stats: dict | None = None,
    warnings: list | None = None,
    error_details: str | None = None,
    mark_started: bool = False,
    mark_completed: bool = False,
) -> ProcessingStageResult:
    stage = db.scalars(
        select(ProcessingStageResult).where(
            ProcessingStageResult.job_id == job_id,
            ProcessingStageResult.stage_name == stage_name,
        )
    ).first()
    if stage is None:
        raise ValueError(f"Stage '{stage_name}' not found for job {job_id}")

    stage.status = status
    if progress_percent is not None:
        stage.progress_percent = progress_percent
    if input_refs is not None:
        stage.input_refs_json = json.dumps(input_refs, ensure_ascii=False)
    if output_refs is not None:
        stage.output_refs_json = json.dumps(output_refs, ensure_ascii=False)
    if stats is not None:
        stage.stats_json = json.dumps(stats, ensure_ascii=False)
    if warnings is not None:
        stage.warnings_json = json.dumps(warnings, ensure_ascii=False)
    if error_details is not None:
        stage.error_details = error_details
    if mark_started and stage.started_at is None:
        stage.started_at = utc_now()
    if mark_completed:
        stage.completed_at = utc_now()

    db.commit()
    db.refresh(stage)
    return stage


def update_job_status(
    db: Session,
    job_id: str,
    status: str,
    current_stage: str | None = None,
    progress_percent: float | None = None,
    error_message: str | None = None,
    mark_completed: bool = False,
) -> ProcessingJob:
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise ValueError(f"ProcessingJob not found: {job_id}")
    job.status = status
    if current_stage is not None:
        job.current_stage = current_stage
    if progress_percent is not None:
        job.progress_percent = progress_percent
    if error_message is not None:
        job.error_message = error_message
    if mark_completed:
        job.completed_at = utc_now()

    run = db.get(SurveyRun, job.survey_run_id)
    if run is not None:
        run.status = status

    db.commit()
    db.refresh(job)
    return job


def get_job_with_stages(db: Session, job_id: str) -> ProcessingJob | None:
    """Fetch a ProcessingJob with its ordered stage results eagerly loaded."""
    stmt = (
        select(ProcessingJob)
        .where(ProcessingJob.id == job_id)
        .options(selectinload(ProcessingJob.stages))
    )
    return db.scalars(stmt).first()


def is_job_cancel_requested(db: Session, job_id: str) -> bool:
    db.expire_all()
    job = db.get(ProcessingJob, job_id)
    return bool(job and job.cancel_requested)


def save_source_files_and_pairs(
    db: Session,
    survey_run_id: str,
    scan_report: dict,
    video_metadata_map: dict[str, Any] | None = None,
    srt_reports_map: dict[str, Any] | None = None,
) -> dict[int, VideoSrtPairRecord]:
    """Replace and persist source files and video-SRT pairs for a survey run."""
    db.execute(delete(VideoSrtPairRecord).where(VideoSrtPairRecord.survey_run_id == survey_run_id))
    db.execute(delete(SourceFile).where(SourceFile.survey_run_id == survey_run_id))
    db.flush()

    pair_map: dict[int, VideoSrtPairRecord] = {}
    for pair in scan_report.get("pairs") or []:
        v_path = str(Path(pair["video_path"]).resolve())
        s_path = str(Path(pair["srt_path"]).resolve())
        v_meta = (video_metadata_map or {}).get(v_path)
        s_rep = (srt_reports_map or {}).get(s_path)

        v_file = SourceFile(
            survey_run_id=survey_run_id,
            file_type="video",
            filename=Path(v_path).name,
            file_path=v_path,
            file_size_bytes=int(Path(v_path).stat().st_size) if Path(v_path).exists() else 0,
            recording_timestamp=pair.get("recording_timestamp"),
            validation_status="valid",
            metadata_json=json.dumps(v_meta.to_dict() if hasattr(v_meta, "to_dict") else v_meta) if v_meta else None,
        )
        s_file = SourceFile(
            survey_run_id=survey_run_id,
            file_type="srt",
            filename=Path(s_path).name,
            file_path=s_path,
            file_size_bytes=int(Path(s_path).stat().st_size) if Path(s_path).exists() else 0,
            recording_timestamp=pair.get("recording_timestamp"),
            validation_status=s_rep.status if hasattr(s_rep, "status") else "valid",
            metadata_json=json.dumps(s_rep.to_dict() if hasattr(s_rep, "to_dict") else s_rep) if s_rep else None,
        )
        db.add_all([v_file, s_file])
        db.flush()

        pair_rec = VideoSrtPairRecord(
            survey_run_id=survey_run_id,
            pair_index=int(pair["pair_id"]),
            filename=pair["filename"],
            video_file_id=v_file.id,
            srt_file_id=s_file.id,
            video_path=v_path,
            srt_path=s_path,
            recording_timestamp=pair.get("recording_timestamp"),
            status="valid",
        )
        db.add(pair_rec)
        db.flush()
        pair_map[int(pair["pair_id"])] = pair_rec

    db.commit()
    return pair_map


def save_source_files_from_image_scan(
    db: Session,
    survey_run_id: str,
    scan_report: dict[str, Any],
) -> list[SourceFile]:
    """Replace and persist scanned image SourceFiles cleanly without video pairs."""
    db.execute(delete(VideoSrtPairRecord).where(VideoSrtPairRecord.survey_run_id == survey_run_id))
    db.execute(delete(SourceFile).where(SourceFile.survey_run_id == survey_run_id))
    db.flush()

    created: list[SourceFile] = []
    for im in scan_report.get("images") or []:
        compact_meta = {k: v for k, v in im.items() if k != "metadata"}
        sf = SourceFile(
            survey_run_id=survey_run_id,
            file_type="image",
            filename=str(im["filename"]),
            file_path=str(im["file_path"]),
            file_size_bytes=int(im.get("file_size_bytes") or 0),
            recording_timestamp=im.get("capture_timestamp"),
            validation_status="valid",
            metadata_json=json.dumps(compact_meta, ensure_ascii=False),
        )
        db.add(sf)
        created.append(sf)

    for inv in scan_report.get("invalid_images") or []:
        sf = SourceFile(
            survey_run_id=survey_run_id,
            file_type="image",
            filename=str(inv["filename"]),
            file_path=str(inv["file_path"]),
            file_size_bytes=0,
            recording_timestamp=None,
            validation_status=str(inv.get("status") or "invalid"),
            metadata_json=json.dumps(inv, ensure_ascii=False),
        )
        db.add(sf)
        created.append(sf)

    db.commit()
    return created


def save_recording_sessions(
    db: Session,
    survey_run_id: str,
    session_manifest: dict,
    pair_map: dict[int, VideoSrtPairRecord],
) -> dict[str, RecordingSessionRecord]:
    """Persist recording sessions and link video-SRT pairs."""
    db.execute(
        delete(RecordingSessionRecord).where(RecordingSessionRecord.survey_run_id == survey_run_id)
    )
    db.flush()

    session_records: dict[str, RecordingSessionRecord] = {}
    for sess in session_manifest.get("sessions") or []:
        rec = RecordingSessionRecord(
            survey_run_id=survey_run_id,
            session_code=sess["session_id"],
            session_index=int(sess["session_index"]),
            start_time=sess.get("start_time"),
            end_time=sess.get("end_time"),
            total_duration_seconds=float(sess.get("total_duration_seconds", 0.0)),
            total_frames=int(sess.get("total_frames", 0)),
            stream_copy_compatible=bool(sess.get("stream_copy_compatible", True)),
            status="validated",
            manifest_json=json.dumps(sess, ensure_ascii=False),
        )
        db.add(rec)
        db.flush()
        for clip in sess.get("clips") or []:
            pid = clip.get("pair_id")
            if pid in pair_map:
                pair_map[pid].session_id = rec.id
        session_records[sess["session_id"]] = rec

    db.commit()
    return session_records


def update_session_artifacts(
    db: Session,
    session_record_id: str,
    merged_video_path: str | None = None,
    master_srt_path: str | None = None,
    master_telemetry_path: str | None = None,
    frame_mapping_path: str | None = None,
    status: str | None = None,
) -> None:
    rec = db.get(RecordingSessionRecord, session_record_id)
    if rec is None:
        return
    if merged_video_path is not None:
        rec.merged_video_path = merged_video_path
    if master_srt_path is not None:
        rec.master_srt_path = master_srt_path
    if master_telemetry_path is not None:
        rec.master_telemetry_path = master_telemetry_path
    if frame_mapping_path is not None:
        rec.frame_mapping_path = frame_mapping_path
    if status is not None:
        rec.status = status
    db.commit()


def clear_run_inference_results(db: Session, survey_run_id: str) -> None:
    """Clear previous tracks, physical assets, and export records before re-running inference."""
    db.execute(delete(ExportArtifact).where(ExportArtifact.survey_run_id == survey_run_id))
    db.execute(delete(PhysicalAsset).where(PhysicalAsset.survey_run_id == survey_run_id))
    db.execute(delete(DetectedAssetTrack).where(DetectedAssetTrack.survey_run_id == survey_run_id))
    db.commit()


def save_tracks(
    db: Session,
    survey_run_id: str,
    session_db_id: str | None,
    tracks: list[Any],
) -> None:
    for tr in tracks:
        db.add(
            DetectedAssetTrack(
                survey_run_id=survey_run_id,
                session_id=session_db_id,
                track_number=tr.track_id,
                start_frame=tr.start_frame,
                end_frame=tr.end_frame,
                start_timestamp_ms=tr.start_timestamp_ms,
                end_timestamp_ms=tr.end_timestamp_ms,
                hit_count=tr.hit_count,
                mean_confidence=tr.mean_confidence,
                max_confidence=tr.max_confidence,
                is_confirmed=tr.is_confirmed,
                observations_json=json.dumps([o.to_dict() for o in tr.observations], ensure_ascii=False),
            )
        )
    db.commit()


def save_physical_asset_bundle(
    db: Session,
    survey_run_id: str,
    session_db_id: str | None,
    asset: Any,
    top_view: Any,
    cls_view: Any,
    geo_res: Any,
    cls_res: Any,
    attr_results: list[Any],
    det_model_version: str,
    commit: bool = True,
) -> PhysicalAsset:
    """Persist PhysicalAsset plus selected observations, geolocation, classification, and attributes."""
    pole_material = next(
        (
            a.predicted_value
            for a in attr_results
            if a.attribute_name == "pole_material" and a.predicted_value is not None
        ),
        None,
    )

    reasons: list[str] = []
    if asset.review_required:
        reasons.extend(asset.review_reasons)
    if getattr(asset, "identity_resolution_status", "resolved") != "resolved" and not asset.review_reasons:
        reasons.append(f"Identity resolution status is '{asset.identity_resolution_status}'; review required.")
    if geo_res.review_required and geo_res.review_reason:
        reasons.append(geo_res.review_reason)
    if cls_res.review_required and cls_res.review_reason:
        reasons.append(cls_res.review_reason)
    review_required = bool(reasons) or (getattr(asset, "identity_resolution_status", "resolved") != "resolved")
    review_reason = "; ".join(dict.fromkeys(reasons)) if reasons else None

    pa = PhysicalAsset(
        survey_run_id=survey_run_id,
        session_id=session_db_id,
        asset_code=asset.asset_id,
        supporting_track_ids_json=json.dumps(asset.supporting_track_ids),
        association_status=asset.association_status,
        predicted_class=cls_res.predicted_class,
        detection_confidence=cls_view.detection_confidence,
        classification_confidence=cls_res.classification_confidence,
        latitude=geo_res.latitude,
        longitude=geo_res.longitude,
        coordinate_method=geo_res.coordinate_method,
        coordinate_status=geo_res.coordinate_status,
        coordinate_quality_score=geo_res.coordinate_quality_score,
        gps_dispersion_meters=geo_res.gps_dispersion_meters,
        pole_material=pole_material,
        top_view_image_path=top_view.image_path,
        classification_image_path=cls_view.image_path,
        source_video=top_view.source_video,
        source_srt=geo_res.source_srt,
        source_frame_index=top_view.source_frame_index,
        global_frame_index=top_view.frame_index,
        recording_timestamp=next(
            (
                o.telemetry.get("original_recording_timestamp")
                for o in asset.observations
                if o.frame_index == top_view.frame_index
            ),
            None,
        ),
        review_required=review_required,
        review_reason=review_reason,
        detection_model_version=det_model_version,
        classification_model_version=cls_res.model_version,
    )
    db.add(pa)
    db.flush()

    for view in (top_view, cls_view):
        db.add(
            SelectedObservation(
                physical_asset_id=pa.id,
                view_type=view.view_type,
                frame_index=view.frame_index,
                source_frame_index=view.source_frame_index,
                timestamp_ms=view.timestamp_ms,
                playback_timestamp=view.playback_timestamp,
                source_video=view.source_video,
                bbox_json=json.dumps(view.bounding_box),
                detection_confidence=view.detection_confidence,
                suitability_score=view.suitability_score,
                selection_method=view.selection_method,
                image_path=view.image_path,
                evidence_json=json.dumps(view.evidence),
                requires_review=view.requires_review,
                review_reason=view.review_reason,
            )
        )

    db.add(
        GeolocationEstimate(
            physical_asset_id=pa.id,
            latitude=geo_res.latitude,
            longitude=geo_res.longitude,
            coordinate_method=geo_res.coordinate_method,
            coordinate_status=geo_res.coordinate_status,
            selected_frame_index=geo_res.selected_frame_index,
            selected_telemetry_index=geo_res.selected_telemetry_index,
            source_video=geo_res.source_video,
            source_srt=geo_res.source_srt,
            gps_neighbourhood_size=geo_res.gps_neighbourhood_size,
            gps_repeat_count=geo_res.gps_repeat_count,
            gps_cluster_size=geo_res.gps_cluster_size,
            gps_dispersion_meters=geo_res.gps_dispersion_meters,
            top_view_suitability=geo_res.top_view_suitability,
            coordinate_quality_score=geo_res.coordinate_quality_score,
            review_required=geo_res.review_required,
            review_reason=geo_res.review_reason,
            diagnostics_json=json.dumps(geo_res.diagnostic_windows),
        )
    )

    db.add(
        ClassificationResultRecord(
            physical_asset_id=pa.id,
            predicted_class=cls_res.predicted_class,
            confidence=cls_res.classification_confidence,
            probabilities_json=json.dumps(cls_res.probabilities),
            model_name=cls_res.model_name,
            model_version=cls_res.model_version,
            used_top_region=cls_res.used_top_region,
            observations_used=cls_res.observations_used,
            contextual_mismatch=cls_res.contextual_mismatch,
            review_required=cls_res.review_required,
            review_reason=cls_res.review_reason,
        )
    )

    for attr in attr_results:
        db.add(
            AttributePredictionRecord(
                physical_asset_id=pa.id,
                attribute_name=attr.attribute_name,
                predicted_value=attr.predicted_value,
                confidence=attr.confidence,
                model_name=attr.model_name,
                model_version=attr.model_version,
                availability_status=attr.availability_status,
                supporting_observation=cls_view.image_path,
                details=attr.details,
            )
        )

    if commit:
        db.commit()
        db.refresh(pa)
    else:
        db.flush()
    return pa


def _table_column_allows_null(db: Session, table_name: str, col_name: str) -> bool:
    """Inspect SQLite/SQL table nullability cleanly before optional video-style child inserts."""
    try:
        from sqlalchemy import text

        rows = db.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
        for r in rows:
            if str(r[1]) == col_name:
                return int(r[3]) == 0
    except Exception:
        return True
    return True


def save_image_physical_asset(
    db: Session,
    *,
    survey_run_id: str,
    asset_code: str,
    association_status: str,
    predicted_class: str | None,
    detection_confidence: float | None,
    classification_confidence: float | None,
    probabilities: dict[str, float],
    cls_model_name: str,
    cls_model_version: str,
    det_model_version: str,
    latitude: float | None,
    longitude: float | None,
    coordinate_source: str,
    coordinate_status: str,
    coordinate_quality_score: float,
    canonical_image_path: str,
    source_image_path: str,
    source_image_filename: str,
    capture_timestamp: str | None,
    coordinate_provenance: dict[str, Any],
    attr_results: list[Any],
    review_required: bool,
    review_reason: str | None,
    cls_review_required: bool,
    cls_review_reason: str | None,
    contextual_mismatch: bool,
    bbox: list[float],
    verification_status: str,
    top_view_image_path: str | None = None,
    front_view_image_path: str | None = None,
    full_view_image_path: str | None = None,
    top_view_suitability: float | None = None,
    additional_observations: list[dict[str, Any]] | None = None,
    commit: bool = True,
) -> PhysicalAsset:
    """Persist one geotagged-image-derived PhysicalAsset without creating fake video or track records."""
    pole_material = next(
        (
            a.predicted_value
            for a in attr_results
            if a.attribute_name == "pole_material" and a.predicted_value is not None
        ),
        None,
    )
    pa = PhysicalAsset(
        survey_run_id=survey_run_id,
        session_id=None,
        asset_code=asset_code,
        supporting_track_ids_json=None,
        association_status=association_status,
        predicted_class=predicted_class,
        detection_confidence=detection_confidence,
        classification_confidence=classification_confidence,
        latitude=latitude,
        longitude=longitude,
        coordinate_method=coordinate_source,
        coordinate_status=coordinate_status,
        coordinate_quality_score=coordinate_quality_score,
        gps_dispersion_meters=None,
        pole_material=pole_material,
        top_view_image_path=top_view_image_path,
        classification_image_path=canonical_image_path,
        source_video=None,
        source_srt=None,
        source_frame_index=None,
        global_frame_index=None,
        recording_timestamp=capture_timestamp,
        source_type="geotagged_images",
        source_image_path=source_image_path,
        source_image_filename=source_image_filename,
        capture_timestamp=capture_timestamp,
        coordinate_source=coordinate_source,
        coordinate_provenance_json=json.dumps(coordinate_provenance, ensure_ascii=False),
        review_required=review_required,
        review_reason=review_reason,
        detection_model_version=det_model_version,
        classification_model_version=cls_model_version,
    )
    db.add(pa)
    db.flush()

    obs_ev = {
        "source_type": "geotagged_images",
        "source_image_path": source_image_path,
        "source_image_filename": source_image_filename,
        "capture_timestamp": capture_timestamp,
        "candidate_verification": {"verification_status": verification_status},
        "coordinate_provenance": coordinate_provenance,
    }
    if _table_column_allows_null(db, "selected_observations", "source_video"):
        db.add(
            SelectedObservation(
                physical_asset_id=pa.id,
                view_type="classification_view",
                frame_index=None,
                source_frame_index=None,
                timestamp_ms=None,
                playback_timestamp=capture_timestamp,
                source_video=None,
                bbox_json=json.dumps(bbox),
                detection_confidence=detection_confidence,
                suitability_score=1.0,
                selection_method=str(coordinate_provenance.get("image_processing_mode") or "individual_pole_images"),
                image_path=canonical_image_path,
                evidence_json=json.dumps(obs_ev, ensure_ascii=False),
                requires_review=review_required,
                review_reason=review_reason,
            )
        )
        for extra_obs in additional_observations or []:
            db.add(
                SelectedObservation(
                    physical_asset_id=pa.id,
                    view_type=str(extra_obs.get("view_type") or "supporting_view"),
                    frame_index=None,
                    source_frame_index=None,
                    timestamp_ms=None,
                    playback_timestamp=extra_obs.get("playback_timestamp"),
                    source_video=None,
                    bbox_json=json.dumps(extra_obs.get("bbox") or []),
                    detection_confidence=extra_obs.get("detection_confidence"),
                    suitability_score=extra_obs.get("suitability_score"),
                    selection_method=str(extra_obs.get("selection_method") or "multi_view_dji_images"),
                    image_path=extra_obs.get("image_path"),
                    evidence_json=json.dumps(extra_obs.get("evidence") or {}, ensure_ascii=False),
                    requires_review=bool(extra_obs.get("requires_review", False)),
                    review_reason=extra_obs.get("review_reason"),
                )
            )

    if _table_column_allows_null(db, "geolocation_estimates", "source_video"):
        db.add(
            GeolocationEstimate(
                physical_asset_id=pa.id,
                latitude=latitude,
                longitude=longitude,
                coordinate_method=coordinate_source,
                coordinate_status=coordinate_status,
                selected_frame_index=None,
                selected_telemetry_index=None,
                source_video=None,
                source_srt=None,
                gps_neighbourhood_size=0,
                gps_repeat_count=0,
                gps_cluster_size=0,
                gps_dispersion_meters=None,
                top_view_suitability=top_view_suitability,
                coordinate_quality_score=coordinate_quality_score,
                review_required=review_required,
                review_reason=review_reason,
                diagnostics_json=json.dumps(coordinate_provenance, ensure_ascii=False),
            )
        )

    db.add(
        ClassificationResultRecord(
            physical_asset_id=pa.id,
            predicted_class=predicted_class,
            confidence=classification_confidence,
            probabilities_json=json.dumps(probabilities),
            model_name=cls_model_name,
            model_version=cls_model_version,
            used_top_region=False,
            observations_used=1,
            contextual_mismatch=contextual_mismatch,
            review_required=cls_review_required,
            review_reason=cls_review_reason,
        )
    )

    for attr in attr_results:
        db.add(
            AttributePredictionRecord(
                physical_asset_id=pa.id,
                attribute_name=attr.attribute_name,
                predicted_value=attr.predicted_value,
                confidence=attr.confidence,
                model_name=attr.model_name,
                model_version=attr.model_version,
                availability_status=attr.availability_status,
                supporting_observation=canonical_image_path,
                details=attr.details,
            )
        )

    if commit:
        db.commit()
        db.refresh(pa)
    else:
        db.flush()
    return pa


def save_export_artifact(
    db: Session,
    survey_run_id: str,
    fmt: str,
    file_path: Path,
    record_count: int,
    metadata: dict[str, Any] | None = None,
) -> ExportArtifact:
    existing = db.scalars(
        select(ExportArtifact).where(
            ExportArtifact.survey_run_id == survey_run_id,
            ExportArtifact.format == fmt,
        )
    ).first()
    size = file_path.stat().st_size if file_path.exists() else 0
    meta_str = json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
    if existing is not None:
        existing.file_path = str(file_path)
        existing.file_size_bytes = size
        existing.record_count = record_count
        if meta_str is not None:
            existing.metadata_json = meta_str
        db.commit()
        db.refresh(existing)
        return existing

    art = ExportArtifact(
        survey_run_id=survey_run_id,
        format=fmt,
        file_path=str(file_path),
        file_size_bytes=size,
        record_count=record_count,
        metadata_json=meta_str,
    )
    db.add(art)
    db.commit()
    db.refresh(art)
    return art


def record_manual_review(
    db: Session,
    asset_id: str,
    reviewer: str,
    decision: str,
    reviewed_class: str | None = None,
    reviewed_latitude: float | None = None,
    reviewed_longitude: float | None = None,
    reviewed_material: str | None = None,
    reviewed_top_view_frame: int | None = None,
    reviewed_classification_view_frame: int | None = None,
    reviewed_classification_image_path: str | None = None,
    reviewed_top_view_image_path: str | None = None,
    reviewed_full_view_image_path: str | None = None,
    reviewed_front_view_image_path: str | None = None,
    duplicate_of_asset_code: str | None = None,
    false_positive_category: str | None = None,
    notes: str | None = None,
    processed_root: Path | None = None,
) -> ReviewRecord:
    from backend.app.core.config import settings
    from backend.app.engines.classification.attribute_inference import normalize_pole_material_value

    asset = db.get(PhysicalAsset, asset_id)
    if asset is None:
        raise ValueError(f"PhysicalAsset not found: {asset_id}")

    normalized_material: str | None = None
    if reviewed_material is not None and str(reviewed_material).strip():
        normalized_material, _ = normalize_pole_material_value(reviewed_material)
        if normalized_material is None:
            raise ValueError(
                f"Invalid pole material '{reviewed_material}'. Supported values are PSC or RSJ."
            )

    prev_class = asset.predicted_class
    prev_lat = asset.latitude
    prev_lon = asset.longitude
    prev_mat = asset.pole_material
    prev_review_required = bool(asset.review_required)
    prev_review_reason = asset.review_reason
    prev_coord_status = asset.coordinate_status
    prev_assoc_status = asset.association_status

    note_parts: list[str] = []
    if notes:
        note_parts.append(notes)
    if duplicate_of_asset_code:
        note_parts.append(f"Duplicate of: {duplicate_of_asset_code}")
    if false_positive_category:
        note_parts.append(f"False-positive category: {false_positive_category}")
    if reviewed_top_view_frame is not None:
        note_parts.append(f"Manual top-view frame override: {reviewed_top_view_frame}")
    if reviewed_classification_view_frame is not None:
        note_parts.append(f"Manual classification-view frame override: {reviewed_classification_view_frame}")

    # Optional non-destructive multi-view DJI image association corrections
    def _validate_and_copy_override_image(raw_path: str, dest_stem: str) -> tuple[str, Path]:
        import shutil
        run_obj = db.get(SurveyRun, asset.survey_run_id)
        p_obj = Path(raw_path)
        if not p_obj.is_file():
            raise ValueError(f"Reviewed image file not found: {raw_path}")
        proc_base = (processed_root or settings.processed_data_dir) / asset.survey_run_id
        allowed_bases = [proc_base.resolve()]
        if run_obj and run_obj.source_folder:
            allowed_bases.append(Path(run_obj.source_folder).expanduser().resolve())
        p_res = p_obj.resolve()
        if not any(p_res == b or b in p_res.parents for b in allowed_bases):
            raise ValueError("Reviewed image path must belong to this survey run or registered source folder.")
        target_dir = proc_base / "assets" / asset.asset_code
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / f"{dest_stem}{p_res.suffix or '.jpg'}"
        if p_res != dst.resolve():
            shutil.copy2(p_res, dst)
        return str(dst), p_res

    updated_top_path: str | None = None
    updated_top_lat: float | None = None
    updated_top_lon: float | None = None
    updated_top_meta: dict[str, Any] | None = None
    updated_full_copy_path: str | None = None
    updated_full_src: Path | None = None
    updated_front_copy_path: str | None = None
    updated_front_src: Path | None = None

    if reviewed_top_view_image_path:
        from backend.app.engines.input.image_metadata import extract_image_metadata

        updated_top_path, orig_top_src = _validate_and_copy_override_image(reviewed_top_view_image_path, "top_view")
        updated_top_meta = extract_image_metadata(orig_top_src, use_exiftool=False)
        if reviewed_latitude is None and reviewed_longitude is None and updated_top_meta.get("has_valid_gps"):
            updated_top_lat = updated_top_meta["latitude"]
            updated_top_lon = updated_top_meta["longitude"]
        note_parts.append(f"Manual top-view image override: {orig_top_src.name}")

    if reviewed_full_view_image_path:
        updated_full_copy_path, updated_full_src = _validate_and_copy_override_image(
            reviewed_full_view_image_path, "original_full_view"
        )
        note_parts.append(f"Manual full-view image override: {updated_full_src.name}")

    if reviewed_front_view_image_path:
        updated_front_copy_path, updated_front_src = _validate_and_copy_override_image(
            reviewed_front_view_image_path, "front_view"
        )
        note_parts.append(f"Manual front-view image override: {updated_front_src.name}")

    # Optional non-destructive alternative full-pole image switch from existing survey assets
    selected_new_cls_path: str | None = None
    if reviewed_classification_image_path or reviewed_classification_view_frame is not None:
        proc_dir = (processed_root or settings.processed_data_dir) / asset.survey_run_id
        asset_dir = proc_dir / "assets" / asset.asset_code
        cand_src: Path | None = None
        if reviewed_classification_image_path:
            p = Path(reviewed_classification_image_path)
            if p.is_file():
                try:
                    p.resolve().relative_to(proc_dir.resolve())
                    cand_src = p
                except ValueError as exc:
                    raise ValueError("Selected image path must belong to this survey's processed assets.") from exc
        elif reviewed_classification_view_frame is not None:
            ev_path = asset_dir / "evidence.json"
            if ev_path.is_file():
                try:
                    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
                    for c in ev_data.get("phase5a_full_pole_candidates") or []:
                        if int(c.get("frame_index", -1)) == int(reviewed_classification_view_frame):
                            cp = c.get("crop_path")
                            if cp and Path(cp).is_file():
                                cand_src = Path(cp)
                                break
                except Exception:
                    pass
            if cand_src is None:
                obs_match = db.scalars(
                    select(SelectedObservation).where(
                        SelectedObservation.physical_asset_id == asset.id,
                        SelectedObservation.frame_index == reviewed_classification_view_frame,
                    )
                ).first()
                if obs_match and obs_match.image_path and Path(obs_match.image_path).is_file():
                    cand_src = Path(obs_match.image_path)

        if cand_src is not None and "top_view" not in cand_src.name.lower() and "annotated" not in cand_src.name.lower():
            import shutil

            asset_dir.mkdir(parents=True, exist_ok=True)
            tag = f"manual_f{reviewed_classification_view_frame}" if reviewed_classification_view_frame is not None else "manual"
            dst = asset_dir / f"classification_view_{tag}{cand_src.suffix.lower() or '.jpg'}"
            shutil.copy2(cand_src, dst)
            selected_new_cls_path = str(dst)
            note_parts.append(f"Selected alternative classification image: {dst.name}")

    # Structured before/after provenance note (preserving original model outputs)
    change_summary: list[str] = []
    if reviewed_class is not None and reviewed_class != prev_class:
        change_summary.append(f"class:{prev_class}->{reviewed_class}")
    if reviewed_latitude is not None and reviewed_longitude is not None:
        change_summary.append(f"coords:({prev_lat},{prev_lon})->({reviewed_latitude},{reviewed_longitude})")
    if normalized_material is not None and normalized_material != prev_mat:
        change_summary.append(f"material:{prev_mat}->{normalized_material}")
    if change_summary:
        note_parts.append("Audit[" + ", ".join(change_summary) + "]")
    note_parts.append(f"PrevStatus[review_required={prev_review_required}, coord={prev_coord_status}, assoc={prev_assoc_status}]")
    combined_notes = "; ".join(note_parts) if note_parts else None

    rev = ReviewRecord(
        physical_asset_id=asset.id,
        survey_run_id=asset.survey_run_id,
        reviewer=reviewer,
        decision=decision,
        reviewed_class=reviewed_class,
        reviewed_latitude=reviewed_latitude,
        reviewed_longitude=reviewed_longitude,
        reviewed_material=normalized_material,
        notes=combined_notes,
    )
    db.add(rev)

    if decision in {"approved", "corrected", "confirm_pole"}:
        if reviewed_class is not None:
            asset.predicted_class = reviewed_class
        if reviewed_latitude is not None and reviewed_longitude is not None:
            asset.latitude = reviewed_latitude
            asset.longitude = reviewed_longitude
            asset.coordinate_status = "verified"
            asset.coordinate_method = "authorized_human_review"
        elif decision == "approved" and asset.latitude is not None and asset.longitude is not None:
            asset.coordinate_status = "verified"
        if normalized_material is not None:
            asset.pole_material = normalized_material
        if reviewed_top_view_frame is not None:
            asset.global_frame_index = reviewed_top_view_frame
        if selected_new_cls_path is not None:
            asset.classification_image_path = selected_new_cls_path
        if updated_top_path is not None:
            asset.top_view_image_path = updated_top_path
            if updated_top_lat is not None and updated_top_lon is not None:
                asset.latitude = updated_top_lat
                asset.longitude = updated_top_lon
                asset.coordinate_status = "extracted_top_view_image_metadata"
                asset.coordinate_source = "top_view_manual_reassigned"
                asset.coordinate_method = "top_view_manual_reassigned"
            top_o = db.scalars(
                select(SelectedObservation).where(
                    SelectedObservation.physical_asset_id == asset.id,
                    SelectedObservation.view_type == "top_view",
                )
            ).first()
            if top_o is not None:
                top_o.image_path = updated_top_path
                top_o.selection_method = "manual_reassigned"
        if updated_full_copy_path is not None and updated_full_src is not None:
            asset.source_image_path = str(updated_full_src)
            asset.source_image_filename = updated_full_src.name
            full_o = db.scalars(
                select(SelectedObservation).where(
                    SelectedObservation.physical_asset_id == asset.id,
                    SelectedObservation.view_type == "full_view",
                )
            ).first()
            if full_o is not None:
                full_o.image_path = updated_full_copy_path
                full_o.selection_method = "manual_reassigned"
        if updated_front_copy_path is not None and updated_front_src is not None:
            fr_o = db.scalars(
                select(SelectedObservation).where(
                    SelectedObservation.physical_asset_id == asset.id,
                    SelectedObservation.view_type == "front_view",
                )
            ).first()
            if fr_o is not None:
                fr_o.image_path = updated_front_copy_path
                fr_o.selection_method = "manual_reassigned"
            else:
                db.add(
                    SelectedObservation(
                        physical_asset_id=asset.id,
                        view_type="front_view",
                        selection_method="manual_reassigned",
                        image_path=updated_front_copy_path,
                        evidence_json=json.dumps({"original_filename": updated_front_src.name, "original_path": str(updated_front_src)}),
                    )
                )

        if decision == "approved":
            asset.review_required = False
            asset.review_reason = None
            if asset.association_status in {"potential_duplicate", "uncertain_identity", "requires_review", "suspected_false_positive"}:
                asset.association_status = "confident"
        else:
            # Preserve unrelated review flags when only one dimension was corrected/confirmed!
            remaining_reasons: list[str] = []
            if reviewed_latitude is None and asset.coordinate_status in {"unavailable", "requires_review"}:
                remaining_reasons.append(f"Coordinate status remains '{asset.coordinate_status}'; verify location separately.")
            if decision != "confirm_pole" and asset.association_status in {"potential_duplicate", "uncertain_identity", "requires_review"}:
                remaining_reasons.append(f"Identity status remains '{asset.association_status}'; confirm duplicate/split resolution.")
            elif decision == "confirm_pole" and asset.association_status in {"suspected_false_positive", "requires_pole_verification", "insufficient_observation_evidence"}:
                asset.association_status = "confident"
            if remaining_reasons:
                asset.review_required = True
                asset.review_reason = "; ".join(remaining_reasons)
            else:
                asset.review_required = False
                asset.review_reason = None
    elif decision == "flagged_duplicate":
        asset.association_status = "potential_duplicate"
        asset.review_required = True
        asset.review_reason = combined_notes or "Flagged as potential duplicate asset during manual review."
    elif decision == "confirm_duplicate":
        asset.association_status = "superseded_duplicate"
        asset.review_required = True
        asset.review_reason = combined_notes or f"Confirmed duplicate superseded by {duplicate_of_asset_code or 'canonical pole'}."
    elif decision == "mark_distinct_poles":
        asset.association_status = "distinct_physical_pole"
        rem = []
        if asset.coordinate_status in {"unavailable", "requires_review"}:
            rem.append(f"Coordinate status remains '{asset.coordinate_status}'; verify location separately.")
        asset.review_required = bool(rem)
        asset.review_reason = "; ".join(rem) if rem else None
    elif decision == "unresolved":
        asset.review_required = True
        asset.review_reason = combined_notes or "Marked unresolved during manual review."
    elif decision in {"rejected", "reject_non_pole"}:
        asset.association_status = "rejected_non_pole" if decision == "reject_non_pole" else asset.association_status
        asset.review_required = True
        asset.review_reason = combined_notes or "Rejected as non-pole during manual review."

    db.commit()
    db.refresh(rev)
    return rev


def build_asset_export_rows(db: Session, survey_run_id: str) -> list[dict[str, Any]]:
    """Build canonical export rows (one row per PhysicalAsset) from SQLite."""
    ctx = get_survey_context(db, survey_run_id)
    if ctx is None:
        raise ValueError(f"SurveyRun not found: {survey_run_id}")
    run = ctx["survey_run"]
    sub = ctx["substation"]
    feeder = ctx["feeder"]
    ws = ctx["workspace"]
    from backend.app.engines.export.unified_schema import extract_input_folder_basename

    folder_basename, folder_err = extract_input_folder_basename(getattr(run, "source_folder", None))

    db_assets = db.scalars(
        select(PhysicalAsset)
        .where(PhysicalAsset.survey_run_id == survey_run_id)
        .options(
            selectinload(PhysicalAsset.attribute_predictions),
            selectinload(PhysicalAsset.selected_observations),
            selectinload(PhysicalAsset.review_records),
        )
        .order_by(PhysicalAsset.asset_code)
    ).all()

    rows: list[dict[str, Any]] = []
    for a in db_assets:
        sorted_reviews = sorted(a.review_records, key=lambda r: r.created_at) if a.review_records else []
        latest_rev = sorted_reviews[-1] if sorted_reviews else None
        class_verified = any(
            r.decision in {"approved", "corrected"} and (r.reviewed_class is not None or r.decision == "approved")
            for r in sorted_reviews
        )
        mat_verified = any(
            r.decision in {"approved", "corrected"} and r.reviewed_material is not None
            for r in sorted_reviews
        )
        mat_attr = next(
            (ap for ap in a.attribute_predictions if ap.attribute_name == "pole_material"),
            None,
        )
        attrs = {
            ap.attribute_name: {
                "value": ap.predicted_value,
                "confidence": ap.confidence,
                "status": ap.availability_status,
            }
            for ap in a.attribute_predictions
            if ap.attribute_name != "pole_material"
        }

        top_obs = next((o for o in a.selected_observations if o.view_type == "top_view"), None)
        full_obs = next((o for o in a.selected_observations if o.view_type == "full_view"), None)
        front_obs = next((o for o in a.selected_observations if o.view_type == "front_view"), None)
        cls_obs = next(
            (o for o in a.selected_observations if o.view_type in {"classification_view", "full_view"}),
            None,
        )
        cls_ev_verif_status: str | None = None
        asset_img_mode: str | None = getattr(run, "image_processing_mode", None)
        if getattr(a, "source_type", "video_srt") == "geotagged_images" and a.coordinate_provenance_json:
            try:
                cp = json.loads(a.coordinate_provenance_json)
                if isinstance(cp, dict):
                    if cp.get("image_processing_mode"):
                        asset_img_mode = str(cp["image_processing_mode"])
                    if cp.get("duplicate_status") == "possible_duplicate":
                        cls_ev_verif_status = "requires_pole_verification"
            except Exception:
                pass
        if cls_obs and cls_obs.evidence_json:
            try:
                ev_obj = json.loads(cls_obs.evidence_json)
                if isinstance(ev_obj, dict):
                    cv_blk = ev_obj.get("candidate_verification")
                    if isinstance(cv_blk, dict) and cv_blk.get("verification_status"):
                        cls_ev_verif_status = str(cv_blk["verification_status"])
            except Exception:
                cls_ev_verif_status = None
        valid_top = bool(a.top_view_image_path)
        if valid_top and a.top_view_image_path and a.classification_image_path:
            try:
                p_top = Path(a.top_view_image_path)
                p_cls = Path(a.classification_image_path)
                if p_top.is_file() and p_cls.is_file():
                    import hashlib
                    from PIL import Image as PILImage

                    same_bytes = (
                        hashlib.md5(p_top.read_bytes()).digest()
                        == hashlib.md5(p_cls.read_bytes()).digest()
                    )
                    if same_bytes:
                        with PILImage.open(p_top) as img:
                            w, h = img.size
                        aspect_hw = h / max(1, w)
                        obs_count = int(
                            (json.loads(top_obs.evidence_json) if top_obs and top_obs.evidence_json else {}).get(
                                "observations_count",
                                1,
                            )
                        )
                        if aspect_hw > 1.65 or (
                            top_obs is not None
                            and top_obs.selection_method == "single_observation_fallback"
                            and aspect_hw > 1.45
                            and obs_count <= 1
                        ):
                            valid_top = False
            except Exception:
                pass

        mat_val: str | None = None
        mat_reason: str | None = None
        if mat_verified:
            mat_val = a.pole_material
        elif mat_attr is not None:
            st = str(mat_attr.availability_status or "").strip().lower()
            if st == "available" and mat_attr.predicted_value is not None:
                mat_val = mat_attr.predicted_value
            else:
                mat_val = None
                mat_reason = mat_attr.details or f"pole_material prediction {st or 'unavailable'}"
        elif a.pole_material is not None:
            mat_val = a.pole_material
        else:
            mat_reason = "Optional pole_material model weights unavailable; left blank for downstream VLM/manual review."

        rows.append(
            {
                "asset_id": a.asset_code,
                "substation_name": sub.name,
                "substation_code": sub.code,
                "feeder_name": feeder.name,
                "feeder_code": feeder.code,
                "network_type": ws.network_type,
                "survey_run_id": survey_run_id,
                "source_folder": getattr(run, "source_folder", None),
                "input_folder_name": folder_basename,
                "input_folder_error": folder_err,
                "predicted_asset_class": a.predicted_class,
                "detection_confidence": a.detection_confidence,
                "classification_confidence": a.classification_confidence,
                "pole_material": mat_val,
                "material_confidence": mat_attr.confidence if (mat_attr and mat_val is not None) else None,
                "material_status": (
                    "manual_verified"
                    if mat_verified
                    else (mat_attr.availability_status if mat_attr else ("available" if mat_val is not None else "unavailable"))
                ),
                "material_unavailable_reason": mat_reason,
                "latitude": a.latitude,
                "longitude": a.longitude,
                "coordinate_method": a.coordinate_method,
                "coordinate_status": a.coordinate_status,
                "coordinate_quality_score": a.coordinate_quality_score,
                "gps_dispersion_meters": a.gps_dispersion_meters,
                "additional_attributes": attrs or None,
                "pole_image": (
                    (full_obs.image_path if full_obs and full_obs.image_path else getattr(a, "source_image_path", None))
                    if asset_img_mode == "multi_view_dji_images"
                    else a.classification_image_path
                ),
                "top_view_image": a.top_view_image_path if valid_top else None,
                "front_view_image": front_obs.image_path if front_obs else None,
                "is_valid_top_view": valid_top,
                "classification_image": a.classification_image_path,
                "full_view_image": (
                    full_obs.image_path
                    if (asset_img_mode == "multi_view_dji_images" and full_obs and full_obs.image_path)
                    else a.classification_image_path
                ),
                "original_full_view_export_path": (
                    (full_obs.image_path if full_obs and full_obs.image_path else getattr(a, "source_image_path", None))
                    if asset_img_mode == "multi_view_dji_images"
                    else None
                ),
                "preserve_original_image_filename": asset_img_mode == "multi_view_dji_images",
                "image_processing_mode": asset_img_mode,
                "internal_asset_id": a.asset_code,
                "review_decision": latest_rev.decision if latest_rev else None,
                "verification_by": latest_rev.reviewer if (latest_rev and latest_rev.decision in {"approved", "corrected"}) else None,
                "verification_date": (
                    latest_rev.created_at.strftime("%Y-%m-%d %H:%M:%S UTC")
                    if (latest_rev and latest_rev.decision in {"approved", "corrected"})
                    else None
                ),
                "class_manually_verified": class_verified,
                "material_manually_verified": mat_verified,
                "source_type": getattr(a, "source_type", "video_srt"),
                "source_image_path": getattr(a, "source_image_path", None),
                "source_image_filename": getattr(a, "source_image_filename", None),
                "capture_timestamp": getattr(a, "capture_timestamp", None),
                "coordinate_source": getattr(a, "coordinate_source", None),
                "source_video": (
                    getattr(a, "source_image_filename", None)
                    if getattr(a, "source_type", "video_srt") == "geotagged_images"
                    else (Path(a.source_video).name if a.source_video else None)
                ),
                "source_srt": Path(a.source_srt).name if a.source_srt else None,
                "source_frame_index": a.source_frame_index,
                "global_frame_index": a.global_frame_index,
                "recording_timestamp": getattr(a, "capture_timestamp", None) or a.recording_timestamp,
                "association_status": a.association_status,
                "candidate_verification_status": (
                    "manually_rejected_non_pole"
                    if (latest_rev and latest_rev.decision in {"rejected", "reject_non_pole"}) or a.association_status == "rejected_non_pole"
                    else (
                        "manually_confirmed_pole"
                        if (latest_rev and latest_rev.decision in {"approved", "confirm_pole"})
                        else (
                            "suspected_false_positive"
                            if a.association_status == "suspected_false_positive"
                            else cls_ev_verif_status
                        )
                    )
                ),
                "review_required": a.review_required,
                "review_reason": a.review_reason,
                "detection_model_version": a.detection_model_version,
                "classification_model_version": a.classification_model_version,
            }
        )
    return rows


def recover_interrupted_jobs(
    db: Session,
    active_job_ids: set[str] | None = None,
) -> int:
    """Mark stale queued/running jobs left behind by an unclean restart as failed/interrupted."""
    active = active_job_ids or set()
    stale_jobs = db.scalars(
        select(ProcessingJob).where(ProcessingJob.status.in_(["pending", "queued", "running"]))
    ).all()
    recovered = 0
    now = utc_now()
    reason = "Job interrupted by server restart or unexpected shutdown. Re-run or resume from Processing Center."
    for job in stale_jobs:
        if job.id in active:
            continue
        job.status = "failed"
        job.error_message = job.error_message or reason
        job.completed_at = now
        run = db.get(SurveyRun, job.survey_run_id)
        if run is not None and run.status in ("pending", "queued", "running"):
            run.status = "failed"
        stages = db.scalars(
            select(ProcessingStageResult).where(ProcessingStageResult.job_id == job.id)
        ).all()
        for st in stages:
            if st.status in ("pending", "running", "queued"):
                st.status = "failed"
                st.error_details = st.error_details or reason
                st.completed_at = st.completed_at or now
        recovered += 1
    if recovered:
        db.commit()
    return recovered


def regenerate_exports_from_db(
    db: Session,
    survey_run_id: str,
    outputs_root: Path | None = None,
    processed_root: Path | None = None,
    export_policy: str = "draft_include_proposed",
    include_suspected_false_positives: bool = False,
) -> dict[str, Any]:
    """Regenerate legacy exports plus Phase 8/9 unified category Excels, images, GIS, and ZIP packages from current DB."""
    from backend.app.core.config import settings
    from backend.app.engines.export.excel_exporter import (
        export_excel_workbook,
        export_technical_excel_workbook,
    )
    from backend.app.engines.export.final_export_packager import generate_final_export_package
    from backend.app.engines.export.gis_exporter import (
        export_csv,
        export_geojson,
        export_json,
        export_kml,
    )

    ctx = get_survey_context(db, survey_run_id)
    if ctx is None:
        raise ValueError(f"SurveyRun not found: {survey_run_id}")

    run: SurveyRun = ctx["survey_run"]
    run = ctx["survey_run"]
    sub = ctx["substation"]
    feeder = ctx["feeder"]
    ws = ctx["workspace"]
    from backend.app.engines.export.unified_schema import extract_input_folder_basename

    folder_basename, folder_err = extract_input_folder_basename(getattr(run, "source_folder", None))

    out_dir = (outputs_root or settings.output_dir) / survey_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = (processed_root or settings.processed_data_dir) / survey_run_id

    asset_rows = build_asset_export_rows(db, survey_run_id)

    # Hydrate source rows and prior report info if available
    source_rows: list[dict[str, Any]] = []
    sm_path = proc_dir / "manifests" / "session_manifest.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        for sess in sm.get("sessions") or []:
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
    elif getattr(run, "input_type", "video_srt") == "geotagged_images":
        img_rep_path = proc_dir / "reports" / "image_input_validation_report.json"
        if img_rep_path.is_file():
            img_rep = json.loads(img_rep_path.read_text(encoding="utf-8"))
            for im in img_rep.get("images") or []:
                source_rows.append(
                    {
                        "session_id": "geotagged_images",
                        "pair_id": im.get("image_index"),
                        "filename": im.get("filename"),
                        "video_path": im.get("file_path"),
                        "srt_path": im.get("coordinate_source"),
                        "recording_timestamp": im.get("capture_timestamp"),
                        "duration_seconds": None,
                        "frame_count": 1,
                        "r_frame_rate": None,
                        "resolution": f"{im.get('width')}x{im.get('height')}" if im.get("width") else None,
                        "status": im.get("validation_status") or "valid",
                    }
                )

    quality_issues: list[dict[str, Any]] = []
    stages_summary: list[dict[str, Any]] = []
    rep_path = out_dir / "processing_report.json"
    if rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        quality_issues = rep.get("quality_issues") or []
        stages_summary = rep.get("stages") or []

    processing_summary = {
        "survey_run_id": run.id,
        "survey_name": run.name,
        "substation": sub.name,
        "feeder": feeder.name,
        "network_type": ws.network_type,
        "total_assets": len(asset_rows),
        "review_required_assets": sum(1 for r in asset_rows if r["review_required"]),
        "stages": stages_summary,
    }

    xlsx_path = export_excel_workbook(
        out_dir / "asset_inventory.xlsx",
        asset_rows=asset_rows,
        processing_summary=processing_summary,
        source_files_rows=source_rows,
        quality_issues=quality_issues,
    )
    tech_xlsx_path = export_technical_excel_workbook(
        out_dir / "technical_report.xlsx",
        asset_rows=asset_rows,
        processing_summary=processing_summary,
        source_files_rows=source_rows,
        quality_issues=quality_issues,
    )
    csv_path = export_csv(asset_rows, out_dir / "asset_inventory.csv")
    kml_path = export_kml(asset_rows, out_dir / "assets.kml")
    geojson_path = export_geojson(asset_rows, out_dir / "assets.geojson")
    json_path = export_json(asset_rows, out_dir / "assets.json")

    final_pkg = generate_final_export_package(
        survey_run_id=run.id,
        survey_name=run.name,
        out_dir=out_dir,
        asset_rows=asset_rows,
        processing_summary=processing_summary,
        source_rows=source_rows,
        quality_issues=quality_issues,
        export_policy=export_policy,
        include_suspected_false_positives=include_suspected_false_positives,
    )
    vr = final_pkg["validation_report"]

    exports = {
        "xlsx": xlsx_path,
        "technical_xlsx": tech_xlsx_path,
        "csv": csv_path,
        "kml": kml_path,
        "geojson": geojson_path,
        "json": json_path,
    }
    for fmt, p in exports.items():
        save_export_artifact(db, survey_run_id, fmt, p, len(asset_rows))

    final_map = {
        "ht_excel": (Path(final_pkg["excel_paths"]["HT"]), vr["excel_row_counts_by_category"].get("HT", 0)),
        "lt_excel": (Path(final_pkg["excel_paths"]["LT"]), vr["excel_row_counts_by_category"].get("LT", 0)),
        "dtc_excel": (Path(final_pkg["excel_paths"]["DTC"]), vr["excel_row_counts_by_category"].get("DTC", 0)),
        "ht_lt_composite_excel": (Path(final_pkg["excel_paths"]["HTLT"]), vr["excel_row_counts_by_category"].get("HTLT", 0)),
        "export_validation_report": (Path(final_pkg["reports_paths"]["export_validation_report"]), vr["included_assets_count"]),
    }
    for zkey, zpath in final_pkg["zip_paths"].items():
        final_map[zkey] = (Path(zpath), vr["included_assets_count"])
    for fmt, (fp, cnt) in final_map.items():
        save_export_artifact(db, survey_run_id, fmt, fp, cnt)

    result: dict[str, Any] = {k: str(v) for k, v in exports.items()}
    result["final_exports"] = final_pkg
    result["validation_report"] = vr
    return result
