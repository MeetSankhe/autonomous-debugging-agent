"""Structured data models for parsed source code and symbol indexing."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ParseStatus(str, Enum):
    """Outcome of parsing an individual source file."""

    PARSED = "parsed"
    SYNTAX_ERROR = "syntax_error"
    UNSUPPORTED = "unsupported"
    READ_ERROR = "read_error"


class SourceLocation(BaseModel):
    """Source location span within a repository file (1-indexed lines, 0-indexed columns)."""

    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    start_col: int = Field(default=0, ge=0)
    end_col: int = Field(default=0, ge=0)


class ParameterInfo(BaseModel):
    """Metadata describing a single function or method parameter."""

    name: str
    annotation: str | None = None
    default: str | None = None
    kind: str = "positional_or_keyword"


class ImportInfo(BaseModel):
    """Metadata describing a single import or from-import statement."""

    module: str | None = None
    names: list[str] = Field(default_factory=list)
    aliases: dict[str, str] = Field(default_factory=dict)
    level: int = Field(default=0, ge=0)
    is_from_import: bool = False
    location: SourceLocation


class CallInfo(BaseModel):
    """Metadata describing a function or method call expression."""

    callee: str
    location: SourceLocation


class FunctionInfo(BaseModel):
    """Structured representation of a function, async function, or method."""

    name: str
    qualified_name: str
    is_async: bool = False
    is_method: bool = False
    parent_class: str | None = None
    parameters: list[ParameterInfo] = Field(default_factory=list)
    return_annotation: str | None = None
    decorators: list[str] = Field(default_factory=list)
    docstring: str | None = None
    calls: list[CallInfo] = Field(default_factory=list)
    source_code: str = ""
    location: SourceLocation


class ClassInfo(BaseModel):
    """Structured representation of a class definition."""

    name: str
    qualified_name: str
    parent_class: str | None = None
    bases: list[str] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)
    docstring: str | None = None
    methods: list[str] = Field(default_factory=list)
    location: SourceLocation


class ParseErrorInfo(BaseModel):
    """Structured details for a file-level parsing or read failure."""

    file_path: str
    error_type: str
    message: str
    line: int | None = None
    column: int | None = None


class ParsedFile(BaseModel):
    """Parsed structure of a single source file."""

    file_path: str
    language: str
    parse_status: ParseStatus
    imports: list[ImportInfo] = Field(default_factory=list)
    functions: list[FunctionInfo] = Field(default_factory=list)
    classes: list[ClassInfo] = Field(default_factory=list)
    module_calls: list[CallInfo] = Field(default_factory=list)
    error: ParseErrorInfo | None = None


class CodeStructureIndex(BaseModel):
    """Indexed collection of parsed source files across a repository."""

    root_path: str
    total_files_processed: int = Field(default=0, ge=0)
    parsed_files_count: int = Field(default=0, ge=0)
    failed_files_count: int = Field(default=0, ge=0)
    unsupported_files_count: int = Field(default=0, ge=0)
    files: list[ParsedFile] = Field(default_factory=list)
    errors: list[ParseErrorInfo] = Field(default_factory=list)

    def all_functions(self) -> list[FunctionInfo]:
        """Return all extracted functions and methods across parsed files."""
        return [func for parsed in self.files for func in parsed.functions]

    def all_classes(self) -> list[ClassInfo]:
        """Return all extracted classes across parsed files."""
        return [cls for parsed in self.files for cls in parsed.classes]

    def get_file(self, relative_path: str) -> ParsedFile | None:
        """Look up a parsed file by normalized relative path."""
        normalized = relative_path.replace("\\", "/")
        for parsed in self.files:
            if parsed.file_path == normalized:
                return parsed
        return None

    def find_functions_by_name(self, name: str) -> list[FunctionInfo]:
        """Return all functions or methods matching the given simple name."""
        return [func for func in self.all_functions() if func.name == name]

    def find_classes_by_name(self, name: str) -> list[ClassInfo]:
        """Return all classes matching the given simple name."""
        return [cls for cls in self.all_classes() if cls.name == name]

    def get_function(
        self, qualified_name: str, file_path: str | None = None
    ) -> FunctionInfo | None:
        """Look up a function by qualified name, optionally scoped to a file path."""
        normalized = file_path.replace("\\", "/") if file_path is not None else None
        for parsed in self.files:
            if normalized is not None and parsed.file_path != normalized:
                continue
            for func in parsed.functions:
                if func.qualified_name == qualified_name:
                    return func
        return None

    def get_class(self, qualified_name: str, file_path: str | None = None) -> ClassInfo | None:
        """Look up a class by qualified name, optionally scoped to a file path."""
        normalized = file_path.replace("\\", "/") if file_path is not None else None
        for parsed in self.files:
            if normalized is not None and parsed.file_path != normalized:
                continue
            for cls in parsed.classes:
                if cls.qualified_name == qualified_name:
                    return cls
        return None

    def get_symbols_in_file(
        self, relative_path: str
    ) -> tuple[list[FunctionInfo], list[ClassInfo]]:
        """Return (functions, classes) extracted from the specified file."""
        parsed = self.get_file(relative_path)
        if parsed is None:
            return [], []
        return list(parsed.functions), list(parsed.classes)

    def summary(self) -> dict[str, Any]:
        """Return aggregate counts across the indexed repository."""
        return {
            "total_files_processed": self.total_files_processed,
            "parsed_files_count": self.parsed_files_count,
            "failed_files_count": self.failed_files_count,
            "unsupported_files_count": self.unsupported_files_count,
            "total_functions": len(self.all_functions()),
            "total_classes": len(self.all_classes()),
            "total_imports": sum(len(parsed.imports) for parsed in self.files),
        }
