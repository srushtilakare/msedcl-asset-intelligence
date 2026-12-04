
import logging
from contextlib import asynccontextmanager
from backend.app.database.init_db import initialize_database
from backend.app.database.session import SessionLocal
from backend.app.repositories.pipeline_repository import recover_interrupted_jobs
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.survey import router as survey_router
from backend.app.api.health import router as health_router
from backend.app.api.pipeline import router as pipeline_router
from backend.app.core.config import settings
from backend.app.core.logging_config import setup_logging
from backend.app.workers.pipeline_worker import pipeline_worker


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    setup_logging()
    initialize_database()
    db = SessionLocal()
    try:
        recovered = recover_interrupted_jobs(db)
        if recovered:
            logger.warning("Recovered %d interrupted processing job(s) from previous session.", recovered)
    finally:
        db.close()

    directories = [
        settings.raw_data_dir,
        settings.processed_data_dir,
        settings.output_dir,
        settings.models_dir,
        settings.models_dir / "detection",
        settings.models_dir / "classification",
        settings.models_dir / "attributes",
        settings.configs_dir,
        settings.logs_dir,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    logger.info("Starting %s", settings.app_name)
    logger.info("Version: %s", settings.app_version)
    logger.info("Environment: %s", settings.environment)
    logger.info("Inference device: %s", settings.inference_device)

    yield

    pipeline_worker.shutdown(wait=False)
    logger.info("Application shutdown completed")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered electrical asset survey automation "
        "using drone videos and telemetry data."
    ),
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(
    health_router,
    prefix=settings.api_prefix,
)

app.include_router(
    survey_router,
    prefix=settings.api_prefix,
)

app.include_router(
    pipeline_router,
    prefix=settings.api_prefix,
)


@app.get("/")
def root():
    return {
        "message": "Welcome to MSEDCL Asset Intelligence",
        "version": settings.app_version,
        "documentation": "/docs",
    }
