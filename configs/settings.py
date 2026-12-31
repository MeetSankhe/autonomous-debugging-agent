"""Application settings management using Pydantic and YAML configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class AppSettings(BaseModel):
    """Core application metadata settings."""

    name: str = "Autonomous Software Debugging and Repair Agent"
    version: str = "0.1.0"
    environment: str = "development"


class LoggingSettings(BaseModel):
    """Logging configuration settings."""

    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    log_to_file: bool = False
    log_dir: str = "logs"


class WorkflowSettings(BaseModel):
    """Workflow execution and safety limit settings."""

    max_repair_attempts: int = Field(default=3, ge=1, le=20)
    sandbox_timeout_seconds: int = Field(default=60, ge=5, le=3600)


class SearchSettings(BaseModel):
    """Semantic code search and embedding model configuration."""

    model_name: str = "microsoft/codebert-base"
    device: str = "cpu"
    max_length: int = Field(default=256, ge=16, le=512)
    batch_size: int = Field(default=8, ge=1, le=128)
    default_top_k: int = Field(default=5, ge=1, le=100)


class Settings(BaseSettings):
    """Root application settings combining YAML defaults and environment overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app: AppSettings = Field(default_factory=AppSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    workflow: WorkflowSettings = Field(default_factory=WorkflowSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)

    # Optional environment overrides
    app_env: str | None = None
    log_level: str | None = None
    log_to_file: bool | None = None
    log_dir: str | None = None
    max_repair_attempts: int | None = None
    sandbox_timeout_seconds: int | None = None
    embedding_model_name: str | None = None
    embedding_device: str | None = None

    # Optional LLM provider credentials (never hardcoded)
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None

    def model_post_init(self, __context: Any) -> None:
        """Apply flat environment variable overrides onto nested sections."""
        if self.app_env is not None:
            self.app.environment = self.app_env
        if self.log_level is not None:
            self.logging.level = self.log_level
        if self.log_to_file is not None:
            self.logging.log_to_file = self.log_to_file
        if self.log_dir is not None:
            self.logging.log_dir = self.log_dir
        if self.max_repair_attempts is not None:
            self.workflow.max_repair_attempts = self.max_repair_attempts
        if self.sandbox_timeout_seconds is not None:
            self.workflow.sandbox_timeout_seconds = self.sandbox_timeout_seconds
        if self.embedding_model_name is not None:
            self.search.model_name = self.embedding_model_name
        if self.embedding_device is not None:
            self.search.device = self.embedding_device


def load_yaml_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load configuration dictionary from a YAML file."""
    target = config_path or DEFAULT_CONFIG_PATH
    if not target.exists():
        return {}
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def load_settings(config_path: Path | None = None) -> Settings:
    """Load settings from YAML file with environment variable overrides."""
    yaml_data = load_yaml_config(config_path)
    return Settings(**yaml_data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return load_settings()
