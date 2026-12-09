"""Dedicated 9-stage processing orchestrator for Geotagged Pole Image Processing mode.

Runs independently from video/SRT stages (no FFmpeg decoding, no SRT parsing, no
temporal tracking) while reusing shared model adapters, visual enhancement, optional
verification heuristics, ConvNeXt classification, SQLite asset models, and unified 115-col exports.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.database.models import SurveyRun
from backend.app.engines.classification.attribute_inference import infer_optional_attributes
from backend.app.engines.classification.classification_config import resolve_classification_config
from backend.app.engines.classification.pole_classifier import (
    AssetClassificationResult,
    _check_network_context_mismatch,
    validate_and_normalize_prediction,
)
from backend.app.engines.detection.pole_detector import (
    PoleDetectionRecord,
    compute_laplacian_sharpness,
    crop_pole_region,
)
from backend.app.engines.enhancement.adaptive_enhancer import (
    apply_enhancement_sequence,
    plan_enhancement_operations,
)
from backend.app.engines.enhancement.enhancement_config import resolve_enhancement_config
from backend.app.engines.enhancement.enhancement_validator import validate_enhanced_candidate
from backend.app.engines.enhancement.image_quality import assess_image_degradation
from backend.app.engines.geolocation.pole_geolocation import GeolocationResult
from backend.app.engines.input.dji_multi_view import (
    associate_multi_view_dji_poles,
    write_multi_view_reports,
)
from backend.app.engines.input.image_deduplicator import analyze_image_duplicates
from backend.app.engines.input.image_metadata import (
    extract_image_metadata,
    load_orientation_corrected_bgr,
)
from backend.app.engines.input.image_scanner import (
    save_image_input_validation_report,
    scan_image_folder,
)
from backend.app.engines.models.registry import ModelRegistry
from backend.app.engines.tracking.asset_associator import PhysicalPoleAsset
from backend.app.engines.tracking.candidate_verifier import (
    _inspect_crop_visual_cues,
    suppress_same_frame_duplicate_detections,
    verify_physical_pole_candidate,
)
from backend.app.engines.tracking.tracker import TrackObservation
from backend.app.engines.tracking.view_selector import SelectedView
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PipelineCancelledError, StageBlockedError
from backend.app.workers.live_preview import live_inference_store

logger = logging.getLogger(__name__)

IMAGE_PIPELINE_STAGES: list[str] = [
    "image_input_scan",
    "image_validation",
    "image_metadata_extraction",
    "image_quality_assessment",
    "image_duplicate_check",
    "image_detection_and_cropping",
    "image_classification",
    "image_asset_creation",
    "image_export_generation",
]


class ImagePipelineOrchestrator:
    """Executes the standalone 9-stage Geotagged Pole Image workflow."""

    def __init__(
        self,
        db: Any,
        model_registry: ModelRegistry | None = None,
        processed_root: Path | None = None,
        outputs_root: Path | None = None,
    ) -> None:
        self.db = db
        self.registry = model_registry
        self.processed_root = Path(processed_root or settings.processed_data_dir)
        self.outputs_root = Path(outputs_root or settings.output_dir)

    def _get_registry(self, device: str) -> ModelRegistry:
        if self.registry is None:
            self.registry = ModelRegistry(device=device)
        return self.registry

    def _check_cancel(self, job_id: str) -> None:
        if repo.is_job_cancel_requested(self.db, job_id):
            raise PipelineCancelledError("Processing cancelled by user request.")

    def _save_report(self, path: Path, payload: dict[str, Any]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(path)

    def run(
        self,
        survey_run_id: str,
        *,
        prepare_only: bool = False,
        mode: str | None = None,
        device: str = "cpu",
        existing_job_id: str | None = None,
        job_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctx = repo.get_survey_context(self.db, survey_run_id)
        if ctx is None:
            raise ValueError(f"SurveyRun not found: {survey_run_id}")
        run: SurveyRun = ctx["survey_run"]
        if not run.source_folder:
            raise ValueError(f"SurveyRun {survey_run_id} has no registered source_folder.")

        cfg = dict(job_config or {})
        eff_mode = (
            "prepare_only"
            if prepare_only or mode == "prepare_only"
            else (mode or "full")
        )
        img_submode = str(
            cfg.get("image_processing_mode")
            or getattr(run, "image_processing_mode", None)
            or "individual_pole_images"
        )
        if img_submode not in {"individual_pole_images", "original_scene_images", "multi_view_dji_images"}:
            img_submode = "individual_pole_images"

        recursive_scan = bool(
            cfg["recursive_scan"]
            if cfg.get("recursive_scan") is not None
            else getattr(run, "recursive_scan", True)
        )
        dji_grouping_preview = bool(cfg.get("dji_grouping_preview_only", False))
        det_enabled = (
            bool(cfg["image_detection_enabled"])
            if cfg.get("image_detection_enabled") is not None
            else (img_submode in {"original_scene_images", "multi_view_dji_images"})
        )
        if dji_grouping_preview:
            eff_mode = "prepare_only"
        gps_extract_enabled = (
            bool(cfg["image_gps_extraction_enabled"])
            if cfg.get("image_gps_extraction_enabled") is not None
            else True
        )
        dup_check_enabled = (
            bool(cfg["image_duplicate_check_enabled"])
            if cfg.get("image_duplicate_check_enabled") is not None
            else True
        )
        verif_enabled = (
            bool(cfg["image_verification_enabled"])
            if cfg.get("image_verification_enabled") is not None
            else True
        )
        enh_enabled = (
            bool(cfg["image_enhancement_enabled"])
            if cfg.get("image_enhancement_enabled") is not None
            else False
        )
        batch_size = max(1, int(cfg.get("image_batch_size") or 8))
        det_collect_thresh = float(
            cfg.get("detection_candidate_collection_threshold")
            if cfg.get("detection_candidate_collection_threshold") is not None
            else (settings.detection_candidate_collection_threshold or 0.25)
        )
        det_accept_thresh = float(
            cfg.get("image_detection_confidence_threshold")
            if cfg.get("image_detection_confidence_threshold") is not None
            else (cfg.get("detection_confidence_threshold") or settings.detection_confidence_threshold or 0.50)
        )
        det_strong_thresh = float(
            cfg.get("detection_strong_confidence_threshold")
            if cfg.get("detection_strong_confidence_threshold") is not None
            else (getattr(settings, "detection_strong_confidence_threshold", 0.70) or 0.70)
        )
        det_filtering_mode = str(
            cfg.get("detection_filtering_mode") or settings.detection_filtering_mode or "two_stage_collect"
        )
        det_infer_thresh = det_accept_thresh if det_filtering_mode == "strict_inference" else min(det_collect_thresh, det_accept_thresh)
        cls_min_conf = float(
            cfg.get("classification_confidence_threshold")
            if cfg.get("classification_confidence_threshold") is not None
            else settings.classification_min_confidence
        )
        gps_conflict_m = float(cfg.get("image_gps_conflict_threshold_meters") or 5.0)
        dup_sim_thresh = float(cfg.get("image_duplicate_similarity_threshold") or 0.78)
        dup_gps_radius = float(cfg.get("image_duplicate_gps_radius_meters") or 12.0)
        dji_pitch_min = float(cfg.get("dji_top_view_pitch_min") if cfg.get("dji_top_view_pitch_min") is not None else -90.5)
        dji_pitch_max = float(cfg.get("dji_top_view_pitch_max") if cfg.get("dji_top_view_pitch_max") is not None else -85.0)
        dji_max_time_gap = float(cfg["dji_association_max_time_gap_seconds"]) if cfg.get("dji_association_max_time_gap_seconds") is not None else None
        dji_max_spatial_gap = float(cfg["dji_association_max_spatial_gap_meters"]) if cfg.get("dji_association_max_spatial_gap_meters") is not None else None
        dji_session_gap = float(cfg.get("dji_session_gap_seconds") if cfg.get("dji_session_gap_seconds") is not None else 300.0)
        dji_min_assoc_score = float(cfg.get("dji_min_group_association_score") if cfg.get("dji_min_group_association_score") is not None else 0.45)

        eff_cfg = {
            "input_type": "geotagged_images",
            "image_processing_mode": img_submode,
            "recursive_scan": recursive_scan,
            "image_detection_enabled": det_enabled,
            "image_gps_extraction_enabled": gps_extract_enabled,
            "image_duplicate_check_enabled": dup_check_enabled,
            "image_verification_enabled": verif_enabled,
            "image_enhancement_enabled": enh_enabled,
            "image_enhancement_profile": cfg.get("image_enhancement_profile") or ("balanced" if enh_enabled else "disabled"),
            "classification_input_policy": cfg.get("classification_input_policy") or "original_only",
            "detection_candidate_collection_threshold": det_collect_thresh,
            "detection_confidence_threshold": det_accept_thresh,
            "detection_strong_confidence_threshold": det_strong_thresh,
            "detection_filtering_mode": det_filtering_mode,
            "model_inference_confidence_threshold": det_infer_thresh,
            "classification_confidence_threshold": cls_min_conf,
            "image_batch_size": batch_size,
            "image_gps_conflict_threshold_meters": gps_conflict_m,
            "image_duplicate_similarity_threshold": dup_sim_thresh,
            "image_duplicate_gps_radius_meters": dup_gps_radius,
            "dji_top_view_pitch_min": dji_pitch_min,
            "dji_top_view_pitch_max": dji_pitch_max,
            "dji_association_max_time_gap_seconds": dji_max_time_gap,
            "dji_association_max_spatial_gap_meters": dji_max_spatial_gap,
            "dji_session_gap_seconds": dji_session_gap,
            "dji_min_group_association_score": dji_min_assoc_score,
            "dji_grouping_preview_only": dji_grouping_preview,
            "enable_optional_attributes": (
                bool(cfg["enable_optional_attributes"])
                if cfg.get("enable_optional_attributes") is not None
                else bool(settings.enable_optional_attributes)
            ),
            "device": device,
        }

        if existing_job_id:
            job = repo.get_job_with_stages(self.db, existing_job_id)
            if job is None:
                raise ValueError(f"Job {existing_job_id} not found.")
        else:
            job = repo.create_processing_job(
                self.db,
                survey_run_id=survey_run_id,
                mode=eff_mode,
                device=device,
                sample_interval=1,
                stage_names=IMAGE_PIPELINE_STAGES,
                config_dict=eff_cfg,
            )

        proc_dir = self.processed_root / survey_run_id
        manifests_dir = proc_dir / "manifests"
        reports_dir = proc_dir / "reports"
        assets_dir = proc_dir / "assets"
        out_dir = self.outputs_root / survey_run_id
        out_reports_dir = out_dir / "reports"
        for d in (manifests_dir, reports_dir, assets_dir, out_reports_dir):
            d.mkdir(parents=True, exist_ok=True)

        repo.update_job_status(self.db, job.id, status="running", progress_percent=1.0)
        run.status = "processing"
        self.db.commit()

        t_job_start = time.monotonic()
        registry = self._get_registry(device)
        network_type = ctx["workspace"].network_type

        live_stats: dict[str, Any] = {
            "input_type": "geotagged_images",
            "image_processing_mode": img_submode,
            "total_images": 0,
            "processed_images": 0,
            "images_with_valid_coordinates": 0,
            "missing_gps_count": 0,
            "images_with_dji_metadata": 0,
            "top_view_candidates": 0,
            "full_view_candidates": 0,
            "proposed_pole_groups": 0,
            "complete_groups": 0,
            "incomplete_groups": 0,
            "ambiguous_groups": 0,
            "duplicate_candidates": 0,
            "resolved_physical_assets": 0,
            "classification_counts": {},
            "review_required_assets": 0,
            "processing_time_s": 0.0,
            "processing_throughput_ips": 0.0,
        }

        def _publish_image_live(stage_lbl: str, prog_pct: float) -> None:
            elapsed = max(1e-3, time.monotonic() - t_job_start)
            live_stats["processing_time_s"] = round(elapsed, 2)
            live_stats["processing_throughput_ips"] = round(live_stats["processed_images"] / elapsed, 2)
            live_inference_store.update_custom_state(
                survey_run_id,
                {
                    "survey_run_id": survey_run_id,
                    "job_id": job.id,
                    "input_type": "geotagged_images",
                    "image_processing_mode": img_submode,
                    "active_stage": stage_lbl,
                    "progress_percent": round(prog_pct, 1),
                    **live_stats,
                },
            )

        total_stages = len(IMAGE_PIPELINE_STAGES)
        try:
            # Stage 1: image_input_scan
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_input_scan", progress_percent=5.0)
            repo.update_stage_result(self.db, job.id, "image_input_scan", status="running")
            scan_rep = scan_image_folder(
                run.source_folder,
                recursive=recursive_scan,
                image_processing_mode=img_submode,
                gps_conflict_threshold_meters=gps_conflict_m,
            )
            val_rep_path = save_image_input_validation_report(
                scan_rep, manifests_dir / "input_manifest.json"
            )
            save_image_input_validation_report(
                scan_rep, reports_dir / "image_input_validation_report.json"
            )
            save_image_input_validation_report(
                scan_rep, out_reports_dir / "image_input_validation_report.json"
            )
            repo.save_source_files_from_image_scan(self.db, survey_run_id, scan_rep)
            valid_imgs: list[dict[str, Any]] = list(scan_rep.get("images") or [])
            live_stats["total_images"] = len(valid_imgs)
            if not valid_imgs:
                raise StageBlockedError("No valid supported images found in input folder.")
            repo.update_stage_result(
                self.db,
                job.id,
                "image_input_scan",
                status="completed",
                progress_percent=100.0,
                output_refs={"image_input_validation_report": str(val_rep_path)},
                stats=scan_rep["summary"],
            )
            _publish_image_live("image_input_scan", 100.0 / total_stages)

            # Stage 2: image_validation
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_validation", progress_percent=15.0)
            repo.update_stage_result(self.db, job.id, "image_validation", status="running")
            validation_warnings: list[str] = []
            if scan_rep["summary"]["invalid_images"] > 0:
                validation_warnings.append(
                    f"{scan_rep['summary']['invalid_images']} invalid/empty/corrupted image(s) excluded from inference."
                )
            repo.update_stage_result(
                self.db,
                job.id,
                "image_validation",
                status="completed",
                progress_percent=100.0,
                stats={
                    "valid_images": len(valid_imgs),
                    "invalid_images": scan_rep["summary"]["invalid_images"],
                    "exact_duplicates": scan_rep["summary"]["exact_duplicates"],
                },
                warnings=validation_warnings,
            )
            _publish_image_live("image_validation", 200.0 / total_stages)

            # Stage 3: image_metadata_extraction
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_metadata_extraction", progress_percent=25.0)
            repo.update_stage_result(self.db, job.id, "image_metadata_extraction", status="running")
            if not gps_extract_enabled:
                for im in valid_imgs:
                    im["has_valid_gps"] = False
                    im["latitude"] = None
                    im["longitude"] = None
                    im["coordinate_source"] = "disabled_by_config"
                    im["coordinate_status"] = "unavailable"
                    im["review_required"] = True
                    im["review_reasons"] = ["GPS metadata extraction disabled in job configuration."]
            else:
                for im in valid_imgs:
                    if not im.get("metadata"):
                        im["metadata"] = extract_image_metadata(
                            im["file_path"],
                            conflict_threshold_meters=gps_conflict_m,
                        )
            with_gps = sum(1 for im in valid_imgs if im.get("has_valid_gps"))
            missing_gps = len(valid_imgs) - with_gps
            conflict_cnt = sum(1 for im in valid_imgs if im.get("gps_conflict"))
            with_dji = sum(1 for im in valid_imgs if im.get("has_dji_metadata"))
            live_stats["images_with_valid_coordinates"] = with_gps
            live_stats["missing_gps_count"] = missing_gps
            live_stats["images_with_dji_metadata"] = with_dji
            meta_report = {
                "report_type": "image_metadata_extraction_report",
                "gps_extraction_enabled": gps_extract_enabled,
                "total_images": len(valid_imgs),
                "images_with_gps": with_gps,
                "images_without_gps": missing_gps,
                "conflicting_metadata_count": conflict_cnt,
                "per_image_metadata": [
                    {
                        "filename": im["filename"],
                        "file_path": im["file_path"],
                        "width": im.get("width"),
                        "height": im.get("height"),
                        "exif_orientation": im.get("exif_orientation"),
                        "camera_make": im.get("camera_make"),
                        "camera_model": im.get("camera_model"),
                        "capture_timestamp": im.get("capture_timestamp"),
                        "has_valid_gps": im.get("has_valid_gps"),
                        "latitude": im.get("latitude"),
                        "longitude": im.get("longitude"),
                        "coordinate_source": im.get("coordinate_source"),
                        "coordinate_status": im.get("coordinate_status"),
                        "gps_conflict": im.get("gps_conflict"),
                        "conflict_distance_meters": im.get("conflict_distance_meters"),
                        "gps_candidates": im.get("gps_candidates"),
                        "extraction_methods": im.get("extraction_methods"),
                        "telemetry": im.get("telemetry"),
                        "review_reasons": im.get("review_reasons"),
                    }
                    for im in valid_imgs
                ],
            }
            meta_rep_path = self._save_report(reports_dir / "image_metadata_extraction_report.json", meta_report)
            self._save_report(out_reports_dir / "image_metadata_extraction_report.json", meta_report)
            repo.update_stage_result(
                self.db,
                job.id,
                "image_metadata_extraction",
                status="completed",
                progress_percent=100.0,
                output_refs={"image_metadata_extraction_report": meta_rep_path},
                stats={
                    "images_with_gps": with_gps,
                    "images_without_gps": missing_gps,
                    "conflicting_metadata_count": conflict_cnt,
                },
            )
            _publish_image_live("image_metadata_extraction", 300.0 / total_stages)

            # Stage 4: image_quality_assessment
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_quality_assessment", progress_percent=35.0)
            repo.update_stage_result(self.db, job.id, "image_quality_assessment", status="running")
            enh_cfg = resolve_enhancement_config(eff_cfg)
            for im in valid_imgs:
                self._check_cancel(job.id)
                try:
                    upright_bgr, _ = load_orientation_corrected_bgr(im["file_path"])
                    qual = assess_image_degradation(upright_bgr, enh_cfg)
                except Exception as exc:
                    qual = {"is_valid": False, "categories": ["unreadable"], "reason": str(exc)}
                im["quality_assessment"] = qual
            quality_summary = {
                "total_assessed": len(valid_imgs),
                "good_quality_count": sum(
                    1 for im in valid_imgs if set(im["quality_assessment"].get("categories") or []) == {"good_quality"}
                ),
                "degraded_count": sum(
                    1 for im in valid_imgs if set(im["quality_assessment"].get("categories") or []) != {"good_quality"}
                ),
            }
            repo.update_stage_result(
                self.db,
                job.id,
                "image_quality_assessment",
                status="completed",
                progress_percent=100.0,
                stats=quality_summary,
            )
            _publish_image_live("image_quality_assessment", 400.0 / total_stages)

            # Stage 5: image_duplicate_check
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_duplicate_check", progress_percent=45.0)
            repo.update_stage_result(self.db, job.id, "image_duplicate_check", status="running")
            mv_res: dict[str, Any] | None = None
            if img_submode == "multi_view_dji_images" and eff_mode == "prepare_only":
                # Metadata + sequence grouping preview mode (no RT-DETR or ConvNeXt inference!)
                mv_res = associate_multi_view_dji_poles(
                    valid_imgs,
                    det_adapter=None,
                    top_view_pitch_min=dji_pitch_min,
                    top_view_pitch_max=dji_pitch_max,
                    max_time_gap_seconds=dji_max_time_gap,
                    max_spatial_gap_meters=dji_max_spatial_gap,
                    session_gap_seconds=dji_session_gap,
                    min_group_association_score=dji_min_assoc_score,
                    gps_conflict_threshold_meters=gps_conflict_m,
                    duplicate_similarity_threshold=dup_sim_thresh,
                )
                groups = mv_res["groups"]
                dup_rep = {
                    "report_type": "image_duplicate_report",
                    "enabled": True,
                    "resolved_groups": len(groups),
                    "exact_duplicates_consolidated": mv_res["summary"]["exact_duplicates_consolidated"],
                    "possible_duplicate_pairs": mv_res["possible_duplicate_pairs"],
                }
                live_stats.update(
                    {
                        "top_view_candidates": mv_res["summary"]["top_view_candidates"],
                        "full_view_candidates": mv_res["summary"]["full_view_candidates"],
                        "proposed_pole_groups": mv_res["summary"]["proposed_pole_groups"],
                        "complete_groups": mv_res["summary"]["complete_groups"],
                        "incomplete_groups": mv_res["summary"]["incomplete_groups"],
                        "ambiguous_groups": mv_res["summary"]["ambiguous_groups"],
                        "duplicate_candidates": mv_res["summary"]["duplicate_candidates"] + mv_res["summary"]["exact_duplicates_consolidated"],
                    }
                )
                written_mv = write_multi_view_reports(
                    [reports_dir, out_reports_dir],
                    mv_result=mv_res,
                    summary_payload={"report_type": "image_processing_summary", "mode": "grouping_preview_only", **mv_res["summary"]},
                )
                repo.update_stage_result(
                    self.db,
                    job.id,
                    "image_duplicate_check",
                    status="completed",
                    progress_percent=100.0,
                    output_refs=written_mv,
                    stats={**mv_res["summary"], "resolved_groups": len(groups)},
                )
                _publish_image_live("image_duplicate_check", 100.0)
                repo.update_job_status(self.db, job.id, status="completed", current_stage="image_duplicate_check", progress_percent=100.0, mark_completed=True)
                run.status = "prepared"
                self.db.commit()
                return {
                    "survey_run_id": survey_run_id,
                    "job_id": job.id,
                    "status": "completed",
                    "mode": "prepare_only",
                    "input_type": "geotagged_images",
                    "image_processing_mode": img_submode,
                    "grouping_preview": mv_res["summary"],
                    "windows_used": mv_res["windows"],
                }

            dup_res = analyze_image_duplicates(
                valid_imgs,
                enabled=dup_check_enabled if img_submode != "multi_view_dji_images" else False,
                similarity_threshold=dup_sim_thresh,
                gps_proximity_meters=dup_gps_radius,
            )
            groups = dup_res["groups"]
            dup_rep = dup_res["report"]
            dup_rep_path = self._save_report(reports_dir / "image_duplicate_report.json", dup_rep)
            self._save_report(out_reports_dir / "image_duplicate_report.json", dup_rep)
            live_stats["duplicate_candidates"] = int(
                dup_rep["exact_duplicates_consolidated"] + len(dup_rep["possible_duplicate_pairs"])
            )
            repo.update_stage_result(
                self.db,
                job.id,
                "image_duplicate_check",
                status="completed",
                progress_percent=100.0,
                output_refs={"image_duplicate_report": dup_rep_path},
                stats={
                    "resolved_groups": dup_rep["resolved_groups"],
                    "exact_duplicates_consolidated": dup_rep["exact_duplicates_consolidated"],
                    "possible_duplicate_pairs": len(dup_rep["possible_duplicate_pairs"]),
                },
            )
            _publish_image_live("image_duplicate_check", 500.0 / total_stages)

            if eff_mode == "prepare_only":
                repo.update_job_status(self.db, job.id, status="completed", current_stage="image_duplicate_check", progress_percent=100.0, mark_completed=True)
                run.status = "prepared"
                self.db.commit()
                return {"survey_run_id": survey_run_id, "job_id": job.id, "status": "completed", "mode": "prepare_only"}

            # Stage 6: image_detection_and_cropping
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_detection_and_cropping", progress_percent=58.0)
            repo.update_stage_result(self.db, job.id, "image_detection_and_cropping", status="running")

            det_adapter = None
            if det_enabled:
                availability = registry.check_availability()
                if not availability.get("detect_only_ready"):
                    raise StageBlockedError(
                        f"Detection mode '{img_submode}' requires pole_detector model weights; missing={availability.get('required_missing')}"
                    )
                det_adapter = registry.get_detector()

            asset_candidates: list[dict[str, Any]] = []
            det_events: list[dict[str, Any]] = []
            scene_multi_pole_warnings = 0

            if img_submode == "multi_view_dji_images":
                mv_res = associate_multi_view_dji_poles(
                    valid_imgs,
                    det_adapter=det_adapter,
                    det_infer_thresh=det_infer_thresh,
                    det_accept_thresh=det_accept_thresh,
                    top_view_pitch_min=dji_pitch_min,
                    top_view_pitch_max=dji_pitch_max,
                    max_time_gap_seconds=dji_max_time_gap,
                    max_spatial_gap_meters=dji_max_spatial_gap,
                    session_gap_seconds=dji_session_gap,
                    min_group_association_score=dji_min_assoc_score,
                    gps_conflict_threshold_meters=gps_conflict_m,
                    duplicate_similarity_threshold=dup_sim_thresh,
                )
                groups = mv_res["groups"]
                live_stats.update(
                    {
                        "top_view_candidates": mv_res["summary"]["top_view_candidates"],
                        "full_view_candidates": mv_res["summary"]["full_view_candidates"],
                        "proposed_pole_groups": mv_res["summary"]["proposed_pole_groups"],
                        "complete_groups": mv_res["summary"]["complete_groups"],
                        "incomplete_groups": mv_res["summary"]["incomplete_groups"],
                        "ambiguous_groups": mv_res["summary"]["ambiguous_groups"],
                        "duplicate_candidates": mv_res["summary"]["duplicate_candidates"] + mv_res["summary"]["exact_duplicates_consolidated"],
                    }
                )
                for gidx, grp in enumerate(groups, start=1):
                    self._check_cancel(job.id)
                    fv = grp.get("full_view")
                    tv = grp.get("top_view")
                    fr = grp.get("front_view")
                    pri = fv or tv
                    assert pri is not None
                    asset_code = f"POLE-{len(asset_candidates) + 1:04d}"
                    a_dir = assets_dir / asset_code
                    a_dir.mkdir(parents=True, exist_ok=True)

                    orig_fv_copy: Path | None = None
                    top_copy: Path | None = None
                    front_copy: Path | None = None
                    if fv is not None:
                        orig_fv_copy = a_dir / f"original_full_view{Path(fv['file_path']).suffix or '.jpg'}"
                        shutil.copy2(fv["file_path"], orig_fv_copy)
                    if tv is not None:
                        top_copy = a_dir / f"top_view{Path(tv['file_path']).suffix or '.jpg'}"
                        shutil.copy2(tv["file_path"], top_copy)
                    if fr is not None:
                        front_copy = a_dir / f"front_view{Path(fr['file_path']).suffix or '.jpg'}"
                        shutil.copy2(fr["file_path"], front_copy)

                    upright_bgr, applied_ori = load_orientation_corrected_bgr(pri["file_path"])
                    bbox_info = grp["bbox_info"]
                    bbox = bbox_info.get("bbox") or [0.0, 0.0, float(upright_bgr.shape[1]), float(upright_bgr.shape[0])]
                    if fv is not None and bbox_info.get("selected_det") is not None:
                        crop_bgr = crop_pole_region(upright_bgr, bbox, pad_ratio=0.05)
                        mat_bgr = crop_pole_region(upright_bgr, bbox, pad_ratio=0.02)
                    else:
                        crop_bgr = upright_bgr
                        mat_bgr = upright_bgr

                    cls_crop_path = a_dir / "classification_view.jpg"
                    mat_crop_path = a_dir / "material_view.jpg"
                    cv2.imwrite(str(cls_crop_path), crop_bgr)
                    cv2.imwrite(str(mat_crop_path), mat_bgr)

                    multi_n = int(bbox_info.get("multi_pole_count") or 0)
                    if multi_n > 1:
                        scene_multi_pole_warnings += 1
                    verif_status = (
                        "incomplete_missing_full_view"
                        if fv is None
                        else (
                            "no_pole_detected_requires_review"
                            if (det_enabled and multi_n == 0)
                            else ("requires_pole_verification" if grp["review_required"] else "supported_pole_candidate")
                        )
                    )
                    asset_candidates.append(
                        {
                            "asset_code": asset_code,
                            "group": grp,
                            "primary_image": pri,
                            "full_view_image": fv,
                            "top_view_image": tv,
                            "front_view_image": fr,
                            "canonical_image_path": str(cls_crop_path),
                            "original_full_view_copy_path": str(orig_fv_copy) if orig_fv_copy else None,
                            "top_view_copy_path": str(top_copy) if top_copy else None,
                            "front_view_copy_path": str(front_copy) if front_copy else None,
                            "canonical_bgr": crop_bgr,
                            "applied_orientation": applied_ori,
                            "bbox": list(bbox),
                            "detection_confidence": bbox_info.get("detection_confidence"),
                            "detection_model_version": (
                                f"{det_adapter.spec.name}:{det_adapter.spec.model_version}"
                                if det_adapter is not None
                                else "not_applicable_bypassed"
                            ),
                            "multi_pole_scene_count": max(1, multi_n) if fv else 1,
                            "visual_cues": {"sharpness": compute_laplacian_sharpness(crop_bgr)},
                            "verif_notes": [],
                            "verif_status": verif_status,
                        }
                    )
                    live_stats["processed_images"] = gidx
            else:
                for gidx, grp in enumerate(groups, start=1):
                    self._check_cancel(job.id)
                    pri = grp["primary_image"]
                    upright_bgr, applied_ori = load_orientation_corrected_bgr(pri["file_path"])
                    img_h, img_w = upright_bgr.shape[:2]

                    if not det_enabled:
                        # Individual pole image mode: treat supplied upright image as canonical full-pole observation
                        asset_code = f"POLE-{len(asset_candidates) + 1:04d}"
                        a_dir = assets_dir / asset_code
                        a_dir.mkdir(parents=True, exist_ok=True)
                        canon_path = a_dir / "full_view.jpg"
                        cv2.imwrite(str(canon_path), upright_bgr)

                        verif_notes: list[str] = []
                        verif_status = "requires_pole_verification" if grp["review_required"] else "individual_image_submitted"
                        if verif_enabled:
                            vcues = _inspect_crop_visual_cues(str(canon_path))
                            if vcues.get("crop_available") and (vcues.get("width_px", 0) < 40 or vcues.get("height_px", 0) < 60):
                                verif_notes.append("Low image resolution (<40x60px); verify pole visibility.")
                        else:
                            vcues = {}

                        asset_candidates.append(
                            {
                                "asset_code": asset_code,
                                "group": grp,
                                "primary_image": pri,
                                "canonical_image_path": str(canon_path),
                                "canonical_bgr": upright_bgr,
                                "applied_orientation": applied_ori,
                                "bbox": [0.0, 0.0, float(img_w), float(img_h)],
                                "detection_confidence": None,
                                "detection_model_version": "not_applicable_bypassed",
                                "multi_pole_scene_count": 1,
                                "visual_cues": vcues,
                                "verif_notes": verif_notes,
                                "verif_status": verif_status,
                            }
                        )
                    else:
                        # Original scene image mode: run RT-DETR with 0.25 collection & acceptance + dedup
                        assert det_adapter is not None
                        raw_preds = det_adapter.detect(
                            upright_bgr,
                            conf_threshold=det_infer_thresh,
                        )
                        recs: list[PoleDetectionRecord] = []
                        for r_idx, rp in enumerate(raw_preds):
                            if float(rp.confidence) < det_accept_thresh:
                                continue
                            x1, y1, x2, y2 = (float(v) for v in rp.bounding_box)
                            recs.append(
                                PoleDetectionRecord(
                                    detection_id=f"img_{gidx}_{r_idx}",
                                    frame_index=gidx,
                                    source_frame_index=gidx,
                                    timestamp_ms=float(gidx * 1000),
                                    playback_timestamp=pri.get("capture_timestamp") or f"img_{gidx:04d}",
                                    bounding_box=[x1, y1, x2, y2],
                                    detection_confidence=float(rp.confidence),
                                    detected_class=rp.class_name,
                                    source_video=pri["filename"],
                                    source_clip_index=1,
                                    image_width=img_w,
                                    image_height=img_h,
                                    crop_path=None,
                                )
                            )
                        kept_dets, sup_ev = suppress_same_frame_duplicate_detections(recs, iou_threshold=0.50)
                        det_events.append(
                            {
                                "filename": pri["filename"],
                                "raw_predictions": len(raw_preds),
                                "accepted_ge_threshold": len(recs),
                                "suppressed_same_image_duplicates": len(sup_ev),
                                "final_detections": len(kept_dets),
                            }
                        )
                        if len(kept_dets) > 1:
                            scene_multi_pole_warnings += 1

                        for det in kept_dets:
                            asset_code = f"POLE-{len(asset_candidates) + 1:04d}"
                            a_dir = assets_dir / asset_code
                            a_dir.mkdir(parents=True, exist_ok=True)
                            crop_bgr = crop_pole_region(
                                upright_bgr,
                                det.bounding_box,
                                pad_ratio=0.05,
                            )
                            canon_path = a_dir / "full_view.jpg"
                            cv2.imwrite(str(canon_path), crop_bgr)

                            verif_notes = []
                            verif_status = "supported_pole_candidate"
                            if verif_enabled:
                                tmp_obs = TrackObservation(
                                    frame_index=gidx,
                                    source_frame_index=gidx,
                                    timestamp_ms=float(gidx * 1000),
                                    playback_timestamp=pri.get("capture_timestamp") or f"img_{gidx:04d}",
                                    bounding_box=list(det.bounding_box),
                                    detection_confidence=float(det.detection_confidence),
                                    detected_class=det.detected_class,
                                    source_video=pri["filename"],
                                    source_clip_index=1,
                                    image_width=img_w,
                                    image_height=img_h,
                                    crop_path=str(canon_path),
                                )
                                tmp_asset = PhysicalPoleAsset(
                                    asset_id=asset_code,
                                    supporting_track_ids=[],
                                    observations=[tmp_obs],
                                    association_status="single_observation",
                                )
                                vr = verify_physical_pole_candidate(
                                    tmp_asset,
                                    crop_image_path=str(canon_path),
                                    config={"verification_min_det_confidence": det_accept_thresh},
                                )
                                verif_status = vr.verification_status
                                verif_notes.extend(vr.review_reasons)

                            asset_candidates.append(
                                {
                                    "asset_code": asset_code,
                                    "group": grp,
                                    "primary_image": pri,
                                    "canonical_image_path": str(canon_path),
                                    "canonical_bgr": crop_bgr,
                                    "applied_orientation": applied_ori,
                                    "bbox": list(det.bounding_box),
                                    "detection_confidence": round(float(det.detection_confidence), 4),
                                    "detection_model_version": f"{det_adapter.spec.name}:{det_adapter.spec.model_version}",
                                    "multi_pole_scene_count": len(kept_dets),
                                    "visual_cues": {"sharpness": compute_laplacian_sharpness(crop_bgr)},
                                    "verif_notes": verif_notes,
                                    "verif_status": verif_status,
                                }
                            )

                    live_stats["processed_images"] = gidx
                    if gidx % 4 == 0 or gidx == len(groups):
                        _publish_image_live("image_detection_and_cropping", 500.0 / total_stages + (100.0 * gidx / max(1, len(groups))) / total_stages)

            repo.update_stage_result(
                self.db,
                job.id,
                "image_detection_and_cropping",
                status="completed",
                progress_percent=100.0,
                stats={
                    "mode": img_submode,
                    "detection_invoked": det_enabled,
                    "candidate_assets_created": len(asset_candidates),
                    "multi_pole_scenes": scene_multi_pole_warnings,
                    "scene_detection_events": det_events,
                },
            )

            if eff_mode == "detect_only":
                cls_skipped = True
                classifier = None
                opt_adapters = []
            else:
                cls_skipped = False
                avail = registry.check_availability()
                if avail.get("models", {}).get("pole_classifier", {}).get("status") != "available":
                    raise StageBlockedError("pole_classifier model (models/classification/pole_type/best.pt) is missing or unavailable.")
                classifier = registry.get_classifier()
                opt_adapters = registry.get_optional_attribute_adapters() if eff_cfg["enable_optional_attributes"] else []

            # Stage 7: image_classification
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_classification", progress_percent=72.0)
            repo.update_stage_result(self.db, job.id, "image_classification", status="running")
            cls_cfg = resolve_classification_config(eff_cfg)
            class_counts: dict[str, int] = {}

            for chunk_start in range(0, len(asset_candidates), batch_size):
                self._check_cancel(job.id)
                chunk = asset_candidates[chunk_start : chunk_start + batch_size]

                # Prepare optional enhancement (disabled by default!)
                batch_inputs: list[np.ndarray] = []
                for cand in chunk:
                    img_bgr = cand["canonical_bgr"]
                    enh_info: dict[str, Any] = {"enabled": enh_enabled, "applied": False}
                    if enh_enabled:
                        orig_qual = cand["primary_image"].get("quality_assessment") or {}
                        plan = plan_enhancement_operations(orig_qual, enh_cfg)
                        if plan.get("operations"):
                            enh_bgr, ops_applied = apply_enhancement_sequence(img_bgr, plan["operations"])
                            val_res = validate_enhanced_candidate(img_bgr, enh_bgr, orig_qual, ops_applied, enh_cfg)
                            if val_res.get("accepted"):
                                enh_info = {"enabled": True, "applied": True, "operations": ops_applied}
                                if eff_cfg["classification_input_policy"] == "enhanced_if_accepted":
                                    img_bgr = enh_bgr
                    cand["enhancement_info"] = enh_info
                    batch_inputs.append(img_bgr)

                if cls_skipped or classifier is None:
                    for cand in chunk:
                        cand["cls_result"] = AssetClassificationResult(
                            asset_id=cand["asset_code"],
                            predicted_class=None,
                            classification_confidence=None,
                            probabilities={},
                            model_name="pole_classifier",
                            model_version="skipped_detect_only",
                            used_top_region=False,
                            observations_used=1,
                            network_type_context=network_type,
                            contextual_mismatch=False,
                            review_required=True,
                            review_reason="Detect-only mode: electrical classification skipped.",
                        )
                        cand["attr_results"] = []
                    continue

                if hasattr(classifier, "classify_batch") and len(batch_inputs) > 1:
                    preds = classifier.classify_batch(batch_inputs)
                else:
                    preds = [classifier.classify(b, None) for b in batch_inputs]

                for cand, raw_pred in zip(chunk, preds):
                    norm_probs, norm_err = validate_and_normalize_prediction(raw_pred)
                    if norm_err or norm_probs is None:
                        cls_res = AssetClassificationResult(
                            asset_id=cand["asset_code"],
                            predicted_class=None,
                            classification_confidence=None,
                            probabilities={},
                            model_name=classifier.spec.name,
                            model_version=f"{classifier.spec.name}:{classifier.spec.model_version}",
                            used_top_region=False,
                            observations_used=1,
                            network_type_context=network_type,
                            contextual_mismatch=False,
                            review_required=True,
                            review_reason=f"Invalid classifier output: {norm_err}",
                            classification_status="invalid_prediction",
                        )
                    else:
                        ranked = sorted(norm_probs.items(), key=lambda kv: (-kv[1], kv[0]))
                        top_cls, top_conf = ranked[0]
                        sec_cls, sec_conf = ranked[1] if len(ranked) > 1 else (None, 0.0)
                        margin = round(top_conf - sec_conf, 4)
                        ent = 0.0
                        for pv in norm_probs.values():
                            if pv > 1e-12:
                                ent -= pv * float(np.log(pv))
                        ent_norm = round(min(1.0, max(0.0, ent / float(np.log(max(2, len(norm_probs)))))), 4)
                        mismatch, mismatch_msg = _check_network_context_mismatch(top_cls, network_type)
                        reasons: list[str] = []
                        if top_conf < cls_min_conf:
                            reasons.append(f"Low classification confidence ({top_conf:.3f} < {cls_min_conf:.2f}).")
                        if mismatch and mismatch_msg:
                            reasons.append(mismatch_msg)
                        cls_res = AssetClassificationResult(
                            asset_id=cand["asset_code"],
                            predicted_class=top_cls,
                            classification_confidence=round(float(top_conf), 4),
                            probabilities={k: round(float(v), 4) for k, v in norm_probs.items()},
                            model_name=classifier.spec.name,
                            model_version=f"{classifier.spec.name}:{classifier.spec.model_version}",
                            used_top_region=False,
                            observations_used=1,
                            network_type_context=network_type,
                            contextual_mismatch=mismatch,
                            review_required=bool(reasons),
                            review_reason="; ".join(reasons) if reasons else None,
                            second_best_class=sec_cls,
                            top2_margin=margin,
                            entropy=ent_norm,
                            review_reasons=reasons,
                            provenance={
                                "checkpoint": str(classifier.spec.weights_path or ""),
                                "source_image": cand["primary_image"]["file_path"],
                                "closed_set_note": "4-class electrical classifier cannot reliably reject non-pole objects.",
                            },
                        )
                        class_counts[top_cls] = class_counts.get(top_cls, 0) + 1

                    cand["cls_result"] = cls_res
                    dummy_view = SelectedView(
                        view_type="classification_view",
                        frame_index=1,
                        source_frame_index=1,
                        timestamp_ms=0.0,
                        playback_timestamp=cand["primary_image"].get("capture_timestamp") or "00:00:00",
                        source_video=cand["primary_image"]["filename"],
                        bounding_box=cand["bbox"],
                        detection_confidence=float(cand["detection_confidence"] or 1.0),
                        suitability_score=1.0,
                        selection_method=img_submode,
                        image_path=cand["canonical_image_path"],
                    )
                    cand["attr_results"] = infer_optional_attributes(
                        classification_view=dummy_view,
                        available_adapters=opt_adapters,
                        configured_attribute_specs=[
                            s for s in (registry.config.models.values() if registry.config else []) if s.task == "attribute"
                        ],
                    ) if opt_adapters else []

            live_stats["classification_counts"] = class_counts
            cls_report = {
                "report_type": "image_classification_report",
                "checkpoint_reference": str(classifier.spec.weights_path) if classifier else None,
                "network_type_context": network_type,
                "batch_size": batch_size,
                "total_classified": len(asset_candidates),
                "classification_counts": class_counts,
                "closed_set_limitation": "Existing 4-class ConvNeXt-Tiny classifier (11kv_pole, 33kv_pole, lt_pole, dtc) cannot reliably reject non-pole images; review flagged entries.",
                "assets": [
                    {
                        "asset_code": c["asset_code"],
                        "source_filename": c["primary_image"]["filename"],
                        "source_path": c["primary_image"]["file_path"],
                        "predicted_class": c["cls_result"].predicted_class,
                        "classification_confidence": c["cls_result"].classification_confidence,
                        "probabilities": c["cls_result"].probabilities,
                        "top2_margin": c["cls_result"].top2_margin,
                        "entropy": c["cls_result"].entropy,
                        "contextual_mismatch": c["cls_result"].contextual_mismatch,
                        "review_required": c["cls_result"].review_required,
                        "review_reason": c["cls_result"].review_reason,
                    }
                    for c in asset_candidates
                ],
            }
            cls_rep_path = self._save_report(reports_dir / "image_classification_report.json", cls_report)
            self._save_report(out_reports_dir / "image_classification_report.json", cls_report)
            repo.update_stage_result(
                self.db,
                job.id,
                "image_classification",
                status="completed",
                progress_percent=100.0,
                output_refs={"image_classification_report": cls_rep_path},
                stats={"total_classified": len(asset_candidates), "classification_counts": class_counts},
            )
            _publish_image_live("image_classification", 700.0 / total_stages)

            # Stage 8: image_asset_creation
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_asset_creation", progress_percent=84.0)
            repo.update_stage_result(self.db, job.id, "image_asset_creation", status="running")
            repo.clear_run_inference_results(self.db, survey_run_id)

            geo_report_rows: list[dict[str, Any]] = []
            review_required_total = 0
            group_to_asset_code: dict[str, str] = {}

            for cand in asset_candidates:
                self._check_cancel(job.id)
                pri = cand["primary_image"]
                grp = cand["group"]
                group_to_asset_code[str(grp["group_id"])] = cand["asset_code"]
                cls_res: AssetClassificationResult = cand["cls_result"]

                is_mv = img_submode == "multi_view_dji_images"
                fv_im = cand.get("full_view_image")
                tv_im = cand.get("top_view_image")
                fr_im = cand.get("front_view_image")

                if is_mv:
                    coord_lat = grp.get("latitude")
                    coord_lon = grp.get("longitude")
                    coord_source = grp.get("coordinate_source") or "unavailable"
                    coord_status = grp.get("coordinate_status") or "unavailable"
                else:
                    coord_lat = pri.get("latitude")
                    coord_lon = pri.get("longitude")
                    coord_source = pri.get("coordinate_source") or "unavailable"
                    coord_status = pri.get("coordinate_status") or "unavailable"
                multi_n = int(cand.get("multi_pole_scene_count") or 1)

                reasons = list(grp.get("review_reasons") or [])
                reasons.extend(cand.get("verif_notes") or [])
                if multi_n > 1 and not is_mv:
                    coord_status = "requires_review"
                    if coord_lat is not None:
                        coord_source = f"{coord_source}_multi_pole_scene_shared"
                    reasons.append(
                        f"Multiple poles ({multi_n}) detected in single scene image '{pri['filename']}'; "
                        "camera GPS alone cannot distinguish individual physical pole positions."
                    )
                if cls_res.review_reason:
                    reasons.append(cls_res.review_reason)

                if grp.get("possible_duplicate_of"):
                    assoc_status = "potential_duplicate"
                elif is_mv:
                    mv_st = str(grp.get("association_status") or "supported_same_pole")
                    assoc_status = mv_st if (mv_st != "supported_same_pole" or not reasons) else "requires_review"
                else:
                    assoc_status = "requires_review" if reasons else "confident"

                review_req = bool(
                    reasons
                    or grp.get("possible_duplicate_of")
                    or coord_status not in {"extracted_image_metadata", "extracted_top_view_image_metadata"}
                    or pri.get("gps_conflict")
                )
                if coord_lat is None:
                    review_req = True
                if review_req:
                    review_required_total += 1

                extra_obs_list: list[dict[str, Any]] = []
                if is_mv:
                    if tv_im is not None and cand.get("top_view_copy_path"):
                        extra_obs_list.append(
                            {
                                "view_type": "top_view",
                                "playback_timestamp": tv_im.get("capture_timestamp"),
                                "bbox": [],
                                "detection_confidence": None,
                                "suitability_score": (tv_im.get("view_scores") or {}).get("top_view_score"),
                                "selection_method": "dji_gimbal_pitch_anchored",
                                "image_path": cand["top_view_copy_path"],
                                "evidence": {
                                    "original_filename": tv_im["filename"],
                                    "original_path": tv_im["file_path"],
                                    "gimbal_pitch_degree": (tv_im.get("telemetry") or {}).get("gimbal_pitch_degree"),
                                    "gimbal_yaw_degree": (tv_im.get("telemetry") or {}).get("gimbal_yaw_degree"),
                                    "relative_altitude": (tv_im.get("telemetry") or {}).get("relative_altitude"),
                                    "latitude": tv_im.get("latitude"),
                                    "longitude": tv_im.get("longitude"),
                                },
                                "requires_review": coord_lat is None,
                            }
                        )
                    if fr_im is not None and cand.get("front_view_copy_path"):
                        extra_obs_list.append(
                            {
                                "view_type": "front_view",
                                "playback_timestamp": fr_im.get("capture_timestamp"),
                                "bbox": [],
                                "detection_confidence": ((fr_im.get("view_scores") or {}).get("best_detection") or {}).get("confidence"),
                                "suitability_score": (fr_im.get("view_scores") or {}).get("front_view_score"),
                                "selection_method": "dji_supporting_front_view",
                                "image_path": cand["front_view_copy_path"],
                                "evidence": {
                                    "original_filename": fr_im["filename"],
                                    "original_path": fr_im["file_path"],
                                    "gimbal_pitch_degree": (fr_im.get("telemetry") or {}).get("gimbal_pitch_degree"),
                                    "gimbal_yaw_degree": (fr_im.get("telemetry") or {}).get("gimbal_yaw_degree"),
                                },
                                "requires_review": False,
                            }
                        )
                    if fv_im is not None and cand.get("original_full_view_copy_path"):
                        extra_obs_list.append(
                            {
                                "view_type": "full_view",
                                "playback_timestamp": fv_im.get("capture_timestamp"),
                                "bbox": cand["bbox"],
                                "detection_confidence": cand["detection_confidence"],
                                "suitability_score": (fv_im.get("view_scores") or {}).get("full_view_score"),
                                "selection_method": "dji_full_view_completeness",
                                "image_path": cand["original_full_view_copy_path"],
                                "evidence": {
                                    "original_filename": fv_im["filename"],
                                    "original_path": fv_im["file_path"],
                                    "gimbal_pitch_degree": (fv_im.get("telemetry") or {}).get("gimbal_pitch_degree"),
                                    "camera_model": fv_im.get("camera_model"),
                                },
                                "requires_review": False,
                            }
                        )

                src_for_gps = tv_im if (is_mv and tv_im is not None) else pri
                prov_payload = {
                    "source_type": "geotagged_images",
                    "image_processing_mode": img_submode,
                    "original_image_path": (fv_im or pri)["file_path"],
                    "original_image_filename": (fv_im or pri)["filename"],
                    "full_view_filename": fv_im["filename"] if fv_im else None,
                    "top_view_filename": tv_im["filename"] if tv_im else None,
                    "front_view_filename": fr_im["filename"] if fr_im else None,
                    "top_view_gimbal_pitch": (tv_im.get("telemetry") or {}).get("gimbal_pitch_degree") if tv_im else None,
                    "multi_view_association_status": grp.get("association_status") if is_mv else None,
                    "is_complete_triplet": grp.get("is_complete_triplet") if is_mv else None,
                    "missing_views": grp.get("missing_views") if is_mv else None,
                    "mean_association_score": grp.get("mean_association_score") if is_mv else None,
                    "member_scores": grp.get("member_scores") if is_mv else None,
                    "consolidated_source_paths": grp["source_paths"],
                    "capture_timestamp": (fv_im or pri).get("capture_timestamp"),
                    "coordinate_source": coord_source,
                    "coordinate_status": coord_status,
                    "extraction_methods": src_for_gps.get("extraction_methods"),
                    "gps_conflict": grp.get("top_view_gps_conflict") if is_mv else pri.get("gps_conflict"),
                    "conflict_distance_meters": src_for_gps.get("conflict_distance_meters"),
                    "gps_candidates": src_for_gps.get("gps_candidates"),
                    "telemetry": src_for_gps.get("telemetry"),
                    "exif_orientation": (fv_im or pri).get("exif_orientation"),
                    "bounding_box": cand["bbox"],
                    "detection_confidence": cand["detection_confidence"],
                    "duplicate_status": grp.get("duplicate_status"),
                    "possible_duplicate_of": grp.get("possible_duplicate_of"),
                    "association_evidence": grp.get("association_evidence") if not is_mv else grp.get("member_scores"),
                    "enhancement_info": cand.get("enhancement_info"),
                }

                ev_file = assets_dir / cand["asset_code"] / "evidence.json"
                ev_file.write_text(json.dumps(prov_payload, indent=2, ensure_ascii=False), encoding="utf-8")

                top_suit = (tv_im.get("view_scores") or {}).get("top_view_score") if (is_mv and tv_im) else None
                repo.save_image_physical_asset(
                    self.db,
                    survey_run_id=survey_run_id,
                    asset_code=cand["asset_code"],
                    association_status=assoc_status,
                    predicted_class=cls_res.predicted_class,
                    detection_confidence=cand["detection_confidence"],
                    classification_confidence=cls_res.classification_confidence,
                    probabilities=cls_res.probabilities,
                    cls_model_name=cls_res.model_name,
                    cls_model_version=cls_res.model_version,
                    det_model_version=cand["detection_model_version"],
                    latitude=coord_lat,
                    longitude=coord_lon,
                    coordinate_source=coord_source,
                    coordinate_status=coord_status,
                    coordinate_quality_score=0.75 if (coord_lat is not None and not prov_payload["gps_conflict"] and (is_mv or multi_n == 1)) else (0.25 if coord_lat is not None else 0.0),
                    canonical_image_path=cand["canonical_image_path"],
                    source_image_path=(fv_im or pri)["file_path"],
                    source_image_filename=(fv_im or pri)["filename"],
                    capture_timestamp=(fv_im or pri).get("capture_timestamp"),
                    coordinate_provenance=prov_payload,
                    attr_results=cand["attr_results"],
                    review_required=review_req,
                    review_reason="; ".join(dict.fromkeys(reasons)) if reasons else None,
                    cls_review_required=cls_res.review_required,
                    cls_review_reason=cls_res.review_reason,
                    contextual_mismatch=cls_res.contextual_mismatch,
                    bbox=cand["bbox"],
                    verification_status=cand["verif_status"],
                    top_view_image_path=cand.get("top_view_copy_path"),
                    front_view_image_path=cand.get("front_view_copy_path"),
                    full_view_image_path=cand.get("original_full_view_copy_path"),
                    top_view_suitability=top_suit,
                    additional_observations=extra_obs_list,
                    commit=False,
                )
                geo_report_rows.append(
                    {
                        "asset_code": cand["asset_code"],
                        "source_filename": (fv_im or pri)["filename"],
                        "top_view_filename": tv_im["filename"] if tv_im else None,
                        "front_view_filename": fr_im["filename"] if fr_im else None,
                        "source_path": (tv_im or pri)["file_path"],
                        "latitude": round(float(coord_lat), 8) if coord_lat is not None else None,
                        "longitude": round(float(coord_lon), 8) if coord_lon is not None else None,
                        "coordinate_source": coord_source,
                        "coordinate_status": coord_status,
                        "extraction_methods": src_for_gps.get("extraction_methods"),
                        "gps_conflict": prov_payload["gps_conflict"],
                        "multi_pole_scene_count": multi_n,
                        "capture_timestamp": (fv_im or pri).get("capture_timestamp"),
                        "review_required": review_req,
                    }
                )

            self.db.commit()
            live_stats["review_required_assets"] = review_required_total
            live_stats["resolved_physical_assets"] = len(asset_candidates)

            geo_report = {
                "report_type": "image_geolocation_report",
                "total_assets": len(geo_report_rows),
                "assets_with_valid_coordinates": sum(1 for r in geo_report_rows if r["latitude"] is not None),
                "assets_missing_coordinates": sum(1 for r in geo_report_rows if r["latitude"] is None),
                "conflicting_metadata_assets": sum(1 for r in geo_report_rows if r["gps_conflict"]),
                "multi_pole_shared_gps_assets": sum(1 for r in geo_report_rows if r["multi_pole_scene_count"] > 1),
                "provenance_note": "Coordinates originate from embedded camera EXIF/XMP metadata and are not field-verified DGPS readings.",
                "assets": geo_report_rows,
            }
            geo_rep_path = self._save_report(reports_dir / "image_geolocation_report.json", geo_report)
            self._save_report(out_reports_dir / "image_geolocation_report.json", geo_report)
            repo.update_stage_result(
                self.db,
                job.id,
                "image_asset_creation",
                status="completed",
                progress_percent=100.0,
                output_refs={"image_geolocation_report": geo_rep_path},
                stats={
                    "assets_created": len(asset_candidates),
                    "review_required_assets": review_required_total,
                    "assets_with_valid_coordinates": geo_report["assets_with_valid_coordinates"],
                },
            )
            _publish_image_live("image_asset_creation", 800.0 / total_stages)

            # Stage 9: image_export_generation (reuse exact unified Excel / ZIP / GIS pipeline)
            self._check_cancel(job.id)
            repo.update_job_status(self.db, job.id, status="running", current_stage="image_export_generation", progress_percent=92.0)
            repo.update_stage_result(self.db, job.id, "image_export_generation", status="running")

            elapsed_total = round(max(0.001, time.monotonic() - t_job_start), 3)
            img_proc_summary = {
                "report_type": "image_processing_summary",
                "survey_run_id": survey_run_id,
                "survey_name": run.name,
                "input_type": "geotagged_images",
                "image_processing_mode": img_submode,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "total_images": len(valid_imgs),
                "invalid_images": scan_rep["summary"]["invalid_images"],
                "images_with_dji_metadata": live_stats["images_with_dji_metadata"],
                "top_view_candidates": live_stats["top_view_candidates"],
                "full_view_candidates": live_stats["full_view_candidates"],
                "proposed_pole_groups": live_stats["proposed_pole_groups"],
                "complete_groups": live_stats["complete_groups"],
                "incomplete_groups": live_stats["incomplete_groups"],
                "ambiguous_groups": live_stats["ambiguous_groups"],
                "exact_duplicates_consolidated": dup_rep["exact_duplicates_consolidated"] if mv_res is None else mv_res["summary"]["exact_duplicates_consolidated"],
                "possible_duplicate_pairs": len(dup_rep["possible_duplicate_pairs"]) if mv_res is None else len(mv_res["possible_duplicate_pairs"]),
                "total_assets": len(asset_candidates),
                "assets_with_valid_coordinates": geo_report["assets_with_valid_coordinates"],
                "missing_gps_count": geo_report["assets_missing_coordinates"],
                "classification_counts": class_counts,
                "review_required_assets": review_required_total,
                "processing_time_s": elapsed_total,
                "processing_throughput_ips": round(len(valid_imgs) / elapsed_total, 3),
                "effective_config": eff_cfg,
            }
            if img_submode == "multi_view_dji_images" and mv_res is not None:
                write_multi_view_reports(
                    [reports_dir, out_reports_dir],
                    mv_result=mv_res,
                    geo_report=geo_report,
                    summary_payload=img_proc_summary,
                    asset_codes_by_group_id=group_to_asset_code,
                )
            self._save_report(out_dir / "processing_report.json", img_proc_summary)
            sum_rep_path = self._save_report(reports_dir / "image_processing_summary.json", img_proc_summary)
            self._save_report(out_reports_dir / "image_processing_summary.json", img_proc_summary)

            export_res = repo.regenerate_exports_from_db(
                self.db,
                survey_run_id,
                outputs_root=self.outputs_root,
                processed_root=self.processed_root,
                export_policy="draft_include_proposed",
                include_suspected_false_positives=False,
            )
            repo.update_stage_result(
                self.db,
                job.id,
                "image_export_generation",
                status="completed",
                progress_percent=100.0,
                output_refs={
                    "image_processing_summary": sum_rep_path,
                    "final_exports_root": (export_res.get("final_exports") or {}).get("final_root"),
                },
                stats={
                    "included_assets": (export_res.get("validation_report") or {}).get("included_assets_count"),
                    "excluded_assets": (export_res.get("validation_report") or {}).get("excluded_assets_count"),
                },
            )
            repo.update_job_status(self.db, job.id, status="completed", current_stage="image_export_generation", progress_percent=100.0, mark_completed=True)
            run.status = "completed"
            self.db.commit()
            _publish_image_live("image_export_generation", 100.0)
            return {
                "survey_run_id": survey_run_id,
                "job_id": job.id,
                "status": "completed",
                "input_type": "geotagged_images",
                "image_processing_mode": img_submode,
                "assets_created": len(asset_candidates),
                "processing_time_s": elapsed_total,
            }

        except PipelineCancelledError as exc:
            self.db.rollback()
            repo.update_job_status(self.db, job.id, status="cancelled", error_message=str(exc))
            run.status = "cancelled"
            self.db.commit()
            return {"survey_run_id": survey_run_id, "job_id": job.id, "status": "cancelled", "error": str(exc)}
        except Exception as exc:
            self.db.rollback()
            logger.exception("Image pipeline failed for survey %s: %s", survey_run_id, exc)
            repo.update_job_status(self.db, job.id, status="failed", error_message=str(exc))
            run.status = "failed"
            self.db.commit()
            raise
