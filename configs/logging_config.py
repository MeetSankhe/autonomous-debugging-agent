"""Centralized logging configuration for the debugging agent system."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from configs.settings import PROJECT_ROOT, LoggingSettings, get_settings

ROOT_LOGGER_NAME = "autonomous_debugging_agent"


def configure_logging(settings: LoggingSettings | None = None) -> logging.Logger:
    """Configure and return the root project logger."""
    log_cfg = settings or get_settings().logging
    level = getattr(logging, log_cfg.level.upper(), logging.INFO)

    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(fmt=log_cfg.format, datefmt=log_cfg.date_format)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_cfg.log_to_file:
        log_dir = Path(log_cfg.log_dir)
        if not log_dir.is_absolute():
            log_dir = PROJECT_ROOT / log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "app.log"
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the project root namespace."""
    root_logger = logging.getLogger(ROOT_LOGGER_NAME)
    if not root_logger.handlers:
        configure_logging()
    if name.startswith(ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
