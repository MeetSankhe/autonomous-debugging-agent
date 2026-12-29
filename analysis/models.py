"""Structured data models for repository scanning and metadata."""

from enum import Enum

from pydantic import BaseModel, Field


class FileCategory(str, Enum):
    """Classification of a discovered repository file."""

    SOURCE = "source"
    TEST = "test"
    CONFIG = "config"
    DEPENDENCY = "dependency"
    DOCUMENTATION = "documentation"
    OTHER = "other"


class FileInfo(BaseModel):
    """Metadata describing a single discovered repository file."""

    relative_path: str
    absolute_path: str
    extension: str
    language: str
    category: FileCategory
    size_bytes: int = Field(ge=0)
    line_count: int = Field(default=0, ge=0)


class RepositoryMetadata(BaseModel):
    """Aggregated metadata produced by scanning a software repository."""

    root_path: str
    source_type: str  # "local_directory" or "zip_archive"
    total_files: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)
    skipped_files_count: int = Field(default=0, ge=0)
    languages: dict[str, int] = Field(default_factory=dict)
    primary_language: str | None = None
    source_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    config_files: list[str] = Field(default_factory=list)
    dependency_files: list[str] = Field(default_factory=list)
    files: list[FileInfo] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
