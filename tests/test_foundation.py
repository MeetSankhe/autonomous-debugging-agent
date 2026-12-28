"""Unit tests for Phase 1: Project Foundation."""

import importlib
import logging
from pathlib import Path

from configs.logging_config import ROOT_LOGGER_NAME, configure_logging, get_logger
from configs.settings import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    LoggingSettings,
    Settings,
    get_settings,
    load_settings,
    load_yaml_config,
)


def test_project_packages_importable() -> None:
    """Core project packages should import without errors."""
    for pkg_name in ("configs", "agents", "analysis", "ml", "execution", "backend"):
        module = importlib.import_module(pkg_name)
        assert module is not None


def test_expected_directories_exist() -> None:
    """Initial project directories should exist at the repository root."""
    expected_dirs = [
        "agents",
        "analysis",
        "ml",
        "execution",
        "backend",
        "frontend",
        "tests",
        "benchmarks",
        "configs",
        "examples",
        "docs",
    ]
    for dirname in expected_dirs:
        assert (PROJECT_ROOT / dirname).is_dir(), f"Missing directory: {dirname}"


def test_default_config_loads() -> None:
    """Default YAML config and Settings should load expected values."""
    assert DEFAULT_CONFIG_PATH.is_file()
    settings = load_settings()
    assert isinstance(settings, Settings)
    assert settings.app.name == "Autonomous Software Debugging and Repair Agent"
    assert settings.app.version == "0.1.0"
    assert settings.logging.level == "INFO"
    assert settings.workflow.max_repair_attempts == 3
    assert settings.workflow.sandbox_timeout_seconds == 60


def test_missing_yaml_config_returns_empty_dict(tmp_path: Path) -> None:
    """Missing YAML config path should return an empty dict without raising."""
    missing = tmp_path / "does_not_exist.yaml"
    assert load_yaml_config(missing) == {}


def test_env_overrides_settings(monkeypatch) -> None:
    """Environment variables should override YAML defaults."""
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("MAX_REPAIR_ATTEMPTS", "5")
    monkeypatch.setenv("SANDBOX_TIMEOUT_SECONDS", "120")

    get_settings.cache_clear()
    settings = load_settings()

    assert settings.app.environment == "testing"
    assert settings.logging.level == "DEBUG"
    assert settings.workflow.max_repair_attempts == 5
    assert settings.workflow.sandbox_timeout_seconds == 120


def test_logging_configuration_and_file_handler(tmp_path: Path) -> None:
    """Logging should configure stream and optional file handlers cleanly."""
    log_cfg = LoggingSettings(
        level="DEBUG",
        log_to_file=True,
        log_dir=str(tmp_path / "logs"),
    )
    root_logger = configure_logging(log_cfg)
    assert root_logger.name == ROOT_LOGGER_NAME
    assert root_logger.level == logging.DEBUG
    assert len(root_logger.handlers) == 2

    child = get_logger("foundation_test")
    child.info("Phase 1 logging check")

    for handler in root_logger.handlers:
        handler.flush()

    log_file = tmp_path / "logs" / "app.log"
    assert log_file.is_file()
    assert "Phase 1 logging check" in log_file.read_text(encoding="utf-8")

    # Clean up handlers so temporary log file is not locked on Windows
    for handler in list(root_logger.handlers):
        handler.close()
        root_logger.removeHandler(handler)
