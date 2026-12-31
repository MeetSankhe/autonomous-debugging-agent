"""Repository and code analysis package."""

from analysis.ast_parser import CodeStructureExtractor, PythonASTParser
from analysis.code_indexer import (
    CodeIndexError,
    EmptyIndexError,
    IndexedCodeChunk,
    IndexPersistenceError,
    SearchResult,
    SemanticCodeIndex,
)
from analysis.code_models import (
    CallInfo,
    ClassInfo,
    CodeStructureIndex,
    FunctionInfo,
    ImportInfo,
    ParameterInfo,
    ParsedFile,
    ParseErrorInfo,
    ParseStatus,
    SourceLocation,
)
from analysis.models import FileCategory, FileInfo, RepositoryMetadata
from analysis.repository_scanner import (
    InvalidRepositoryError,
    MalformedArchiveError,
    PathTraversalError,
    RepositoryScanner,
    RepositoryScannerError,
)

__all__ = [
    "CallInfo",
    "ClassInfo",
    "CodeIndexError",
    "CodeStructureExtractor",
    "CodeStructureIndex",
    "EmptyIndexError",
    "FileCategory",
    "FileInfo",
    "FunctionInfo",
    "ImportInfo",
    "IndexPersistenceError",
    "IndexedCodeChunk",
    "InvalidRepositoryError",
    "MalformedArchiveError",
    "ParameterInfo",
    "ParseErrorInfo",
    "ParseStatus",
    "ParsedFile",
    "PathTraversalError",
    "PythonASTParser",
    "RepositoryMetadata",
    "RepositoryScanner",
    "RepositoryScannerError",
    "SearchResult",
    "SemanticCodeIndex",
    "SourceLocation",
]
