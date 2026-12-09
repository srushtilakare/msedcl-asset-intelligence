"""Command-line interface for running the MSEDCL Asset Intelligence backend pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.app.core.config import settings
from backend.app.core.logging_config import setup_logging
from backend.app.database.init_db import initialize_database
from backend.app.database.models import SurveyRun
from backend.app.database.session import SessionLocal
from backend.app.engines.models.registry import ModelRegistry
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.pipeline_orchestrator import PIPELINE_STAGES, PipelineOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.app.pipeline",
        description="MSEDCL Asset Intelligence backend processing pipeline CLI",
    )
    parser.add_argument(
        "--input",
        dest="input_folder",
        help="Path to input drone survey folder containing MP4/MOV and SRT files.",
    )
    parser.add_argument(
        "--survey-id",
        dest="survey_id",
        help="Existing SurveyRun ID to process or resume.",
    )
    parser.add_argument(
        "--substation",
        default="Default Substation",
        help="Substation name when creating a CLI survey run.",
    )
    parser.add_argument(
        "--feeder",
        default="Default Feeder",
        help="Feeder name when creating a CLI survey run.",
    )
    parser.add_argument(
        "--network-type",
        choices=["HT", "LT"],
        default="HT",
        help="Workspace network type (HT or LT).",
    )
    parser.add_argument(
        "--survey-name",
        default=None,
        help="Optional SurveyRun name when creating a new run via --input.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Run data preparation stages only (scan, metadata, SRT, sessions, merge, master SRT, sync).",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Run preparation, detection, tracking, crops, and geolocation without classification.",
    )
    parser.add_argument(
        "--models-config",
        default=None,
        help="Optional path to custom models.yaml configuration.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume processing from the last completed validated stage.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry failed stages while reusing validated prior artifacts.",
    )
    parser.add_argument(
        "--stage",
        choices=PIPELINE_STAGES,
        default=None,
        help="Execute a single specific pipeline stage.",
    )
    parser.add_argument(
        "--device",
        default=settings.inference_device,
        help="Inference device ('cpu', 'cuda', or 'auto').",
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=settings.frame_sample_interval,
        help="Frame sampling interval for detection inference (1 = every frame).",
    )
    parser.add_argument(
        "--target-sampling-fps",
        type=float,
        default=None,
        help="Target sampling FPS (e.g. 0.5, 1, 2, 3, 5, 10, or 0 for all frames).",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=["fixed_fps", "all_frames", "adaptive_fps", "legacy_interval"],
        default=None,
        help="Frame sampling strategy.",
    )
    parser.add_argument(
        "--detection-runtime",
        choices=["auto", "pytorch", "onnxruntime", "openvino"],
        default=None,
        help="Detection inference runtime.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Detector inference input resolution (e.g. 640, 960, 1280).",
    )
    parser.add_argument(
        "--annotated-resolution",
        choices=["720p", "1080p", "source"],
        default=None,
        help="Annotated inference MP4 output resolution.",
    )
    parser.add_argument(
        "--logical-merge-only",
        action="store_true",
        help="Compute logical merged timeline without duplicating merged MP4 bytes on disk.",
    )
    parser.add_argument(
        "--no-probe-packets",
        action="store_true",
        help="Skip per-packet FFprobe PTS probing and use exact rational FPS timeline.",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Inspect configured model availability and exit.",
    )
    parser.add_argument(
        "--input-type",
        choices=["video_srt", "geotagged_images"],
        default="video_srt",
        help="Input workflow mode (video_srt or geotagged_images).",
    )
    parser.add_argument(
        "--image-mode",
        choices=["individual_pole_images", "original_scene_images", "multi_view_dji_images"],
        default=None,
        help="Sub-mode when --input-type=geotagged_images.",
    )
    parser.add_argument(
        "--grouping-preview-only",
        action="store_true",
        help="Run metadata sorting & DJI multi-view pole grouping preview without AI inference.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Disable recursive image directory scanning.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_models:
        registry = ModelRegistry(config_path=args.models_config, device=args.device)
        report = registry.check_availability()
        print(json.dumps(report, indent=2))
        return 0 if report.get("inference_ready") else 2

    if not args.input_folder and not args.survey_id:
        parser.error("Provide --input <folder> or --survey-id <id> (or --check-models).")

    initialize_database()
    db = SessionLocal()
    try:
        if args.survey_id:
            run = db.get(SurveyRun, args.survey_id)
            if run is None:
                print(f"ERROR: SurveyRun not found: {args.survey_id}", file=sys.stderr)
                return 1
            if args.input_folder:
                repo.register_source_folder(
                    db,
                    run.id,
                    args.input_folder,
                    input_type=args.input_type if args.input_type != "video_srt" else None,
                    image_processing_mode=args.image_mode,
                    recursive_scan=not args.no_recursive,
                )
        else:
            folder_resolved = str(Path(args.input_folder).expanduser().resolve())
            run = repo.ensure_cli_survey_run(
                db,
                substation_name=args.substation,
                feeder_name=args.feeder,
                network_type=args.network_type,
                survey_name=args.survey_name,
                source_folder=folder_resolved,
            )
            if args.input_type == "geotagged_images":
                repo.register_source_folder(
                    db,
                    run.id,
                    folder_resolved,
                    input_type="geotagged_images",
                    image_processing_mode=args.image_mode or "individual_pole_images",
                    recursive_scan=not args.no_recursive,
                )

        mode = "prepare_only" if args.prepare_only else ("detect_only" if args.detect_only else "full")
        registry = ModelRegistry(
            config_path=args.models_config,
            device=args.device,
            detector_runtime=args.detection_runtime,
            detector_imgsz=args.imgsz,
        ) if (args.models_config or args.detection_runtime or args.imgsz) else None
        job_cfg = {}
        if args.target_sampling_fps is not None:
            job_cfg["target_sampling_fps"] = args.target_sampling_fps
        if args.sampling_mode is not None:
            job_cfg["sampling_mode"] = args.sampling_mode
        if args.detection_runtime is not None:
            job_cfg["detection_runtime"] = args.detection_runtime
        if args.imgsz is not None:
            job_cfg["detection_image_size"] = args.imgsz
        if args.annotated_resolution is not None:
            job_cfg["annotated_video_resolution"] = args.annotated_resolution
        if args.input_type == "geotagged_images":
            job_cfg["input_type"] = "geotagged_images"
            job_cfg["image_processing_mode"] = args.image_mode or "individual_pole_images"
            job_cfg["recursive_scan"] = not args.no_recursive
            if args.grouping_preview_only:
                job_cfg["dji_grouping_preview_only"] = True

        orchestrator = PipelineOrchestrator(db, model_registry=registry)
        result = orchestrator.run(
            survey_run_id=run.id,
            prepare_only=args.prepare_only,
            mode=mode,
            device=args.device,
            sample_interval=args.sample_interval,
            logical_merge_only=args.logical_merge_only,
            resume=args.resume,
            retry_failed=args.retry_failed,
            target_stage=args.stage,
            probe_packets=not args.no_probe_packets,
            job_config=job_cfg or None,
        )
        print(json.dumps(result, indent=2))
        status = result.get("status")
        if status == "completed":
            return 0
        if status == "blocked":
            return 2
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
