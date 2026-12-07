"""Local single-worker background job executor for long-running pipeline tasks."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import settings
from backend.app.database.models import ProcessingJob, SurveyRun
from backend.app.database.session import SessionLocal
from backend.app.engines.models.registry import ModelRegistry
from backend.app.repositories import pipeline_repository as repo
from backend.app.services.image_pipeline_orchestrator import IMAGE_PIPELINE_STAGES
from backend.app.services.pipeline_orchestrator import PIPELINE_STAGES, PipelineOrchestrator

logger = logging.getLogger(__name__)


class DuplicateJobError(RuntimeError):
    """Raised when a survey run already has an active pending/running job."""


class LocalPipelineWorker:
    """ThreadPool-backed local background worker with persistent SQLite job state."""

    def __init__(
        self,
        max_workers: int | None = None,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        self._max_workers = max(1, max_workers or settings.max_processing_workers)
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="pipeline-worker",
        )
        self._session_factory = session_factory or SessionLocal
        self._lock = threading.Lock()
        self._futures: dict[str, Future] = {}

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if getattr(self._executor, "_shutdown", False):
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="pipeline-worker",
            )
        return self._executor

    def submit_job(
        self,
        db: Session,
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
        job_config: dict | None = None,
        session_factory: sessionmaker[Session] | None = None,
        model_registry: ModelRegistry | None = None,
        processed_root: Path | None = None,
        outputs_root: Path | None = None,
    ) -> ProcessingJob:
        """Create a persistent ProcessingJob and enqueue execution in the background."""
        with self._lock:
            active = db.scalars(
                select(ProcessingJob).where(
                    ProcessingJob.survey_run_id == survey_run_id,
                    ProcessingJob.status.in_(["pending", "running"]),
                )
            ).first()
            if active is not None:
                raise DuplicateJobError(
                    f"SurveyRun {survey_run_id} already has an active processing job ({active.id})."
                )

            eff_device = device or settings.inference_device
            eff_interval = max(1, sample_interval or settings.frame_sample_interval)
            resolved_mode = (
                "prepare_only"
                if prepare_only or mode == "prepare_only"
                else ("stage" if target_stage else (mode or "full"))
            )

            run_rec = db.get(SurveyRun, survey_run_id)
            eff_input_type = (
                (job_config or {}).get("input_type")
                or (run_rec.input_type if run_rec is not None else "video_srt")
            )
            stage_list = (
                IMAGE_PIPELINE_STAGES
                if eff_input_type == "geotagged_images"
                else PIPELINE_STAGES
            )

            job = repo.create_processing_job(
                db,
                survey_run_id=survey_run_id,
                mode=resolved_mode,
                device=eff_device,
                sample_interval=eff_interval,
                stage_names=stage_list,
                config_dict=job_config,
            )
            repo.update_job_status(db, job.id, status="pending")

            factory = session_factory or self._session_factory
            executor = self._ensure_executor()
            future = executor.submit(
                self._run_in_worker,
                job.id,
                survey_run_id,
                resolved_mode,
                prepare_only,
                eff_device,
                eff_interval,
                logical_merge_only,
                resume,
                retry_failed,
                target_stage,
                probe_packets,
                job_config,
                factory,
                model_registry,
                processed_root,
                outputs_root,
            )
            self._futures[job.id] = future
            return job

    def _run_in_worker(
        self,
        job_id: str,
        survey_run_id: str,
        mode: str,
        prepare_only: bool,
        device: str,
        sample_interval: int,
        logical_merge_only: bool | None,
        resume: bool,
        retry_failed: bool,
        target_stage: str | None,
        probe_packets: bool,
        job_config: dict | None,
        factory: sessionmaker[Session],
        model_registry: ModelRegistry | None,
        processed_root: Path | None,
        outputs_root: Path | None,
    ) -> None:
        db = factory()
        try:
            orchestrator = PipelineOrchestrator(
                db=db,
                model_registry=model_registry,
                processed_root=processed_root,
                outputs_root=outputs_root,
            )
            orchestrator.run(
                survey_run_id=survey_run_id,
                prepare_only=prepare_only,
                mode=mode,
                device=device,
                sample_interval=sample_interval,
                logical_merge_only=logical_merge_only,
                resume=resume,
                retry_failed=retry_failed,
                target_stage=target_stage,
                probe_packets=probe_packets,
                existing_job_id=job_id,
                job_config=job_config,
            )
        except Exception as exc:
            logger.exception("Background job %s failed: %s", job_id, exc)
        finally:
            db.close()

    def get_future(self, job_id: str) -> Future | None:
        return self._futures.get(job_id)

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


pipeline_worker = LocalPipelineWorker()
