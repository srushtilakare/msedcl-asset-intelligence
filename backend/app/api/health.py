
import shutil

from fastapi import APIRouter

from backend.app.core.config import settings


router = APIRouter(tags=["System"])


@router.get("/health")
def health_check():
    """Check application and dependency availability."""

    ffmpeg_available = shutil.which(
        settings.ffmpeg_path
    ) is not None

    ffprobe_available = shutil.which(
        settings.ffprobe_path
    ) is not None

    dependencies_ready = (
        ffmpeg_available and ffprobe_available
    )

    return {
        "status": "healthy" if dependencies_ready else "degraded",
        "application": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "inference_device": settings.inference_device,
        "dependencies": {
            "ffmpeg": ffmpeg_available,
            "ffprobe": ffprobe_available,
        },
    }
