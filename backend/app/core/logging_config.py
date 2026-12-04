
import logging
from logging.handlers import RotatingFileHandler

from backend.app.core.config import settings


def setup_logging() -> None:
    """Configure application-wide logging."""

    settings.logs_dir.mkdir(parents=True, exist_ok=True)

    log_format = (
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    formatter = logging.Formatter(log_format)

    root_logger = logging.getLogger()
    root_logger.setLevel(settings.log_level.upper())

    if getattr(root_logger, "_msedcl_configured", False):
        return

    # Terminal logging
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File logging
    file_handler = RotatingFileHandler(
        settings.logs_dir / "application.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    root_logger._msedcl_configured = True
