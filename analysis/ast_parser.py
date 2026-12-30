"""Python AST parser and repository code structure extractor."""

from __future__ import annotations

import ast
from pathlib import Path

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
from analysis.models import FileCategory, RepositoryMetadata
from analysis.repository_scanner import RepositoryScanner, detect_language
from configs.logging_config import get_logger

logger = get_logger(__name__)


def _safe_unparse(node: ast.AST | None) -> str | None:
    """Safely unparse an AST node back to source text."""
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _node_location(node: ast.AST, file_path: str) -> SourceLocation:
    """Build a SourceLocation from an AST node's line and column attributes."""
    start_line = getattr(node, "lineno", 1) or 1
    end_line = getattr(node, "end_lineno", None) or start_line
    start_col = getattr(node, "col_offset", 0) or 0
    end_col = getattr(node, "end_col_offset", None)
    if end_col is None:
        end_col = start_col
    return SourceLocation(
        file_path=file_path,
        start_line=start_line,
        end_line=max(end_line, start_line),
        start_col=max(start_col, 0),
        end_col=max(end_col, 0),
    )


def _extract_source_segment(source: str, node: ast.AST) -> str:
    """Extract the exact source text for an AST node, with line-slice fallback."""
    segment = ast.get_source_segment(source, node)
    if segment is not None:
        return segment
    start_line = getattr(node, "lineno", 1) or 1
    end_line = getattr(node, "end_lineno", start_line) or start_line
    lines = source.splitlines()
    return "\n".join(lines[start_line - 1 : end_line])


def _extract_callee_name(func_node: ast.AST) -> str:
    """Extract a readable callee name from a Call.func AST node."""
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        prefix = _extract_callee_name(func_node.value)
        return f"{prefix}.{func_node.attr}" if prefix else func_node.attr
    unparsed = _safe_unparse(func_node)
    return unparsed or "<unknown>"


def _extract_parameters(args: ast.arguments) -> list[ParameterInfo]:
    """Extract all parameter kinds, annotations, and defaults from ast.arguments."""
    params: list[ParameterInfo] = []

    positional_args = list(args.posonlyargs) + list(args.args)
    positional_kinds = (
        ["positional_only"] * len(args.posonlyargs)
        + ["positional_or_keyword"] * len(args.args)
    )
    num_positional = len(positional_args)
    num_defaults = len(args.defaults)
    default_offset = num_positional - num_defaults

    for idx, (arg, kind) in enumerate(zip(positional_args, positional_kinds)):
        default_node = args.defaults[idx - default_offset] if idx >= default_offset else None
        params.append(
            ParameterInfo(
                name=arg.arg,
                annotation=_safe_unparse(arg.annotation),
                default=_safe_unparse(default_node),
                kind=kind,
            )
        )

    if args.vararg is not None:
        params.append(
            ParameterInfo(
                name=args.vararg.arg,
                annotation=_safe_unparse(args.vararg.annotation),
                default=None,
                kind="var_positional",
            )
        )

    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
        params.append(
            ParameterInfo(
                name=arg.arg,
                annotation=_safe_unparse(arg.annotation),
                default=_safe_unparse(default_node),
                kind="keyword_only",
            )
        )

    if args.kwarg is not None:
        params.append(
            ParameterInfo(
                name=args.kwarg.arg,
                annotation=_safe_unparse(args.kwarg.annotation),
                default=None,
                kind="var_keyword",
            )
        )

    return params


class _CallCollector(ast.NodeVisitor):
    """Collect calls inside the current scope without descending into nested defs/classes."""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.calls: list[CallInfo] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(
            CallInfo(
                callee=_extract_callee_name(node.func),
                location=_node_location(node, self.file_path),
            )
        )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        # Do not descend into nested function bodies; they are collected in their own scope.
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return


def _collect_scope_calls(body: list[ast.stmt], file_path: str) -> list[CallInfo]:
    """Collect all CallInfo entries directly within a list of statements."""
    collector = _CallCollector(file_path=file_path)
    for stmt in body:
        collector.visit(stmt)
    return collector.calls


class _ModuleASTVisitor(ast.NodeVisitor):
    """Walk a Python AST module and extract imports, classes, functions, and calls."""

    def __init__(self, source: str, file_path: str) -> None:
        self.source = source
        self.file_path = file_path
        self.imports: list[ImportInfo] = []
        self.functions: list[FunctionInfo] = []
        self.classes: list[ClassInfo] = []
        self._scope_stack: list[tuple[str, str]] = []  # ("class" | "func", name)

    def _current_qualified_prefix(self) -> str:
        return ".".join(name for _, name in self._scope_stack)

    def _enclosing_class_qname(self) -> str | None:
        if not self._scope_stack:
            return None
        kind, _ = self._scope_stack[-1]
        if kind == "class":
            return self._current_qualified_prefix()
        return None

    def _qualify(self, name: str) -> str:
        prefix = self._current_qualified_prefix()
        return f"{prefix}.{name}" if prefix else name

    def visit_Import(self, node: ast.Import) -> None:
        names: list[str] = []
        aliases: dict[str, str] = {}
        for alias in node.names:
            names.append(alias.name)
            if alias.asname:
                aliases[alias.name] = alias.asname
        self.imports.append(
            ImportInfo(
                module=None,
                names=names,
                aliases=aliases,
                level=0,
                is_from_import=False,
                location=_node_location(node, self.file_path),
            )
        )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        names: list[str] = []
        aliases: dict[str, str] = {}
        for alias in node.names:
            names.append(alias.name)
            if alias.asname:
                aliases[alias.name] = alias.asname
        self.imports.append(
            ImportInfo(
                module=node.module,
                names=names,
                aliases=aliases,
                level=node.level,
                is_from_import=True,
                location=_node_location(node, self.file_path),
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent_class = self._enclosing_class_qname()
        qname = self._qualify(node.name)
        bases = [b for b in (_safe_unparse(base) for base in node.bases) if b is not None]
        decorators = [
            d for d in (_safe_unparse(dec) for dec in node.decorator_list) if d is not None
        ]
        direct_methods = [
            f"{qname}.{stmt.name}"
            for stmt in node.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

        class_info = ClassInfo(
            name=node.name,
            qualified_name=qname,
            parent_class=parent_class,
            bases=bases,
            decorators=decorators,
            docstring=ast.get_docstring(node),
            methods=direct_methods,
            location=_node_location(node, self.file_path),
        )
        self.classes.append(class_info)

        self._scope_stack.append(("class", node.name))
        self.generic_visit(node)
        self._scope_stack.pop()

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        is_async: bool,
    ) -> None:
        parent_class = self._enclosing_class_qname()
        is_method = parent_class is not None
        qname = self._qualify(node.name)
        decorators = [
            d for d in (_safe_unparse(dec) for dec in node.decorator_list) if d is not None
        ]

        func_info = FunctionInfo(
            name=node.name,
            qualified_name=qname,
            is_async=is_async,
            is_method=is_method,
            parent_class=parent_class,
            parameters=_extract_parameters(node.args),
            return_annotation=_safe_unparse(node.returns),
            decorators=decorators,
            docstring=ast.get_docstring(node),
            calls=_collect_scope_calls(node.body, self.file_path),
            source_code=_extract_source_segment(self.source, node),
            location=_node_location(node, self.file_path),
        )
        self.functions.append(func_info)

        self._scope_stack.append(("func", node.name))
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, is_async=True)


class PythonASTParser:
    """Parses Python source code and files into structured ParsedFile models."""

    def parse_source(self, source: str, file_path: str = "<string>") -> ParsedFile:
        """Parse Python source code string into a ParsedFile structure."""
        normalized_path = file_path.replace("\\", "/")
        try:
            tree = ast.parse(source, filename=normalized_path)
        except SyntaxError as exc:
            error = ParseErrorInfo(
                file_path=normalized_path,
                error_type="SyntaxError",
                message=exc.msg or str(exc),
                line=exc.lineno,
                column=exc.offset,
            )
            logger.warning(
                "SyntaxError parsing %s (line %s): %s",
                normalized_path,
                exc.lineno,
                error.message,
            )
            return ParsedFile(
                file_path=normalized_path,
                language="Python",
                parse_status=ParseStatus.SYNTAX_ERROR,
                error=error,
            )

        visitor = _ModuleASTVisitor(source=source, file_path=normalized_path)
        visitor.visit(tree)
        module_calls = _collect_scope_calls(tree.body, normalized_path)

        return ParsedFile(
            file_path=normalized_path,
            language="Python",
            parse_status=ParseStatus.PARSED,
            imports=visitor.imports,
            functions=visitor.functions,
            classes=visitor.classes,
            module_calls=module_calls,
        )

    def parse_file(self, file_path: str | Path, relative_path: str | None = None) -> ParsedFile:
        """Read and parse a Python file from disk without raising on read/syntax errors."""
        target = Path(file_path)
        display_path = (relative_path or target.as_posix()).replace("\\", "/")
        language = detect_language(target)

        if language != "Python":
            return ParsedFile(
                file_path=display_path,
                language=language,
                parse_status=ParseStatus.UNSUPPORTED,
            )

        try:
            source = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            error = ParseErrorInfo(
                file_path=display_path,
                error_type=type(exc).__name__,
                message=str(exc),
            )
            logger.warning("Failed to read %s: %s", display_path, exc)
            return ParsedFile(
                file_path=display_path,
                language="Python",
                parse_status=ParseStatus.READ_ERROR,
                error=error,
            )

        return self.parse_source(source=source, file_path=display_path)


class CodeStructureExtractor:
    """Builds a CodeStructureIndex from scanned repositories or file lists."""

    def __init__(self, parser: PythonASTParser | None = None) -> None:
        self.parser = parser or PythonASTParser()

    def extract_from_metadata(
        self,
        metadata: RepositoryMetadata,
        include_tests: bool = True,
    ) -> CodeStructureIndex:
        """Parse discovered source (and optionally test) files from RepositoryMetadata."""
        allowed_categories = {FileCategory.SOURCE}
        if include_tests:
            allowed_categories.add(FileCategory.TEST)

        target_files = [f for f in metadata.files if f.category in allowed_categories]
        parsed_files: list[ParsedFile] = []
        errors: list[ParseErrorInfo] = []
        parsed_count = 0
        failed_count = 0
        unsupported_count = 0

        for file_info in target_files:
            parsed = self.parser.parse_file(
                file_path=file_info.absolute_path,
                relative_path=file_info.relative_path,
            )
            parsed_files.append(parsed)

            if parsed.parse_status == ParseStatus.PARSED:
                parsed_count += 1
            elif parsed.parse_status == ParseStatus.UNSUPPORTED:
                unsupported_count += 1
            else:
                failed_count += 1
                if parsed.error is not None:
                    errors.append(parsed.error)

        index = CodeStructureIndex(
            root_path=metadata.root_path,
            total_files_processed=len(parsed_files),
            parsed_files_count=parsed_count,
            failed_files_count=failed_count,
            unsupported_files_count=unsupported_count,
            files=parsed_files,
            errors=errors,
        )
        logger.info(
            "Code structure extraction complete: %d parsed, %d failed, %d unsupported",
            parsed_count,
            failed_count,
            unsupported_count,
        )
        return index

    def extract_from_directory(
        self,
        directory: str | Path,
        scanner: RepositoryScanner | None = None,
        include_tests: bool = True,
    ) -> CodeStructureIndex:
        """Scan a local directory and extract its structured code index."""
        active_scanner = scanner or RepositoryScanner()
        metadata = active_scanner.scan_directory(directory)
        return self.extract_from_metadata(metadata, include_tests=include_tests)

    def extract_from_files(
        self,
        file_paths: list[str | Path],
        root_path: str | Path | None = None,
    ) -> CodeStructureIndex:
        """Parse an explicit list of files into a CodeStructureIndex."""
        resolved_root = Path(root_path).resolve() if root_path is not None else None
        parsed_files: list[ParsedFile] = []
        errors: list[ParseErrorInfo] = []
        parsed_count = 0
        failed_count = 0
        unsupported_count = 0

        for file_path in file_paths:
            target = Path(file_path)
            rel_path: str | None = None
            if resolved_root is not None:
                try:
                    rel_path = target.resolve().relative_to(resolved_root).as_posix()
                except ValueError:
                    rel_path = target.as_posix()

            parsed = self.parser.parse_file(target, relative_path=rel_path)
            parsed_files.append(parsed)

            if parsed.parse_status == ParseStatus.PARSED:
                parsed_count += 1
            elif parsed.parse_status == ParseStatus.UNSUPPORTED:
                unsupported_count += 1
            else:
                failed_count += 1
                if parsed.error is not None:
                    errors.append(parsed.error)

        return CodeStructureIndex(
            root_path=str(resolved_root or ""),
            total_files_processed=len(parsed_files),
            parsed_files_count=parsed_count,
            failed_files_count=failed_count,
            unsupported_files_count=unsupported_count,
            files=parsed_files,
            errors=errors,
        )
