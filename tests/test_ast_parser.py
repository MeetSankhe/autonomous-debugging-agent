"""Unit and integration tests for Phase 3: Code Parsing and Understanding."""

from pathlib import Path

from analysis import (
    CodeStructureExtractor,
    CodeStructureIndex,
    ParseStatus,
    PythonASTParser,
    RepositoryScanner,
)

SAMPLE_MODULE = '''\
"""Sample module docstring."""

import os
import sys as system
from pathlib import Path
from ..utils import helper as h


@decorator_one
class BaseService(object):
    """Service base class."""

    @staticmethod
    def ping(host: str = "localhost") -> bool:
        """Ping a host."""
        return check_host(host)

    async def fetch(
        self,
        url: str,
        /,
        retries: int = 3,
        *args: str,
        timeout: float = 5.0,
        **kwargs: object,
    ) -> dict[str, str]:
        result = self.ping(url)
        return {"ok": str(result)}


def outer(x: int) -> int:
    def inner(y: int) -> int:
        return helper_call(y)

    return inner(x)


top_level_init()
'''


def test_parse_imports_classes_functions_and_locations() -> None:
    """Parser should extract imports, classes, functions, parameters, and locations."""
    parser = PythonASTParser()
    parsed = parser.parse_source(SAMPLE_MODULE, file_path="src/service.py")

    assert parsed.parse_status == ParseStatus.PARSED
    assert parsed.language == "Python"
    assert parsed.error is None

    # Imports
    assert len(parsed.imports) == 4
    assert parsed.imports[0].names == ["os"]
    assert parsed.imports[0].is_from_import is False
    assert parsed.imports[1].aliases == {"sys": "system"}
    assert parsed.imports[2].module == "pathlib"
    assert parsed.imports[2].names == ["Path"]
    assert parsed.imports[2].is_from_import is True
    assert parsed.imports[3].module == "utils"
    assert parsed.imports[3].level == 2
    assert parsed.imports[3].aliases == {"helper": "h"}

    # Classes
    assert len(parsed.classes) == 1
    cls = parsed.classes[0]
    assert cls.name == "BaseService"
    assert cls.qualified_name == "BaseService"
    assert cls.bases == ["object"]
    assert cls.decorators == ["decorator_one"]
    assert cls.docstring == "Service base class."
    assert cls.methods == ["BaseService.ping", "BaseService.fetch"]
    assert cls.location.file_path == "src/service.py"
    assert cls.location.start_line < cls.location.end_line

    # Functions & Methods
    qnames = [f.qualified_name for f in parsed.functions]
    assert qnames == [
        "BaseService.ping",
        "BaseService.fetch",
        "outer",
        "outer.inner",
    ]

    ping = parsed.functions[0]
    assert ping.is_method is True
    assert ping.is_async is False
    assert ping.parent_class == "BaseService"
    assert ping.decorators == ["staticmethod"]
    assert ping.return_annotation == "bool"
    assert [c.callee for c in ping.calls] == ["check_host"]
    assert "def ping" in ping.source_code

    fetch = parsed.functions[1]
    assert fetch.is_async is True
    assert fetch.is_method is True
    param_kinds = [(p.name, p.kind, p.default, p.annotation) for p in fetch.parameters]
    assert param_kinds == [
        ("self", "positional_only", None, None),
        ("url", "positional_only", None, "str"),
        ("retries", "positional_or_keyword", "3", "int"),
        ("args", "var_positional", None, "str"),
        ("timeout", "keyword_only", "5.0", "float"),
        ("kwargs", "var_keyword", None, "object"),
    ]
    assert [c.callee for c in fetch.calls] == ["self.ping", "str"]

    # Scope isolation: inner's call must not leak into outer's calls
    outer_fn = parsed.functions[2]
    inner_fn = parsed.functions[3]
    assert [c.callee for c in outer_fn.calls] == ["inner"]
    assert [c.callee for c in inner_fn.calls] == ["helper_call"]
    assert inner_fn.is_method is False
    assert inner_fn.parent_class is None

    # Module-level calls
    assert [c.callee for c in parsed.module_calls] == ["top_level_init"]


def test_parse_syntax_error_handled_gracefully(tmp_path: Path) -> None:
    """Syntax errors should produce SYNTAX_ERROR status without raising."""
    bad_file = tmp_path / "broken.py"
    bad_file.write_text("def broken(:\n    pass\n", encoding="utf-8")

    parser = PythonASTParser()
    parsed = parser.parse_file(bad_file, relative_path="broken.py")

    assert parsed.parse_status == ParseStatus.SYNTAX_ERROR
    assert parsed.error is not None
    assert parsed.error.error_type == "SyntaxError"
    assert parsed.error.file_path == "broken.py"
    assert parsed.error.line == 1
    assert parsed.functions == []
    assert parsed.classes == []


def test_parse_missing_and_unsupported_files(tmp_path: Path) -> None:
    """Missing Python files return READ_ERROR; non-Python files return UNSUPPORTED."""
    parser = PythonASTParser()

    missing = parser.parse_file(tmp_path / "missing.py", relative_path="missing.py")
    assert missing.parse_status == ParseStatus.READ_ERROR
    assert missing.error is not None

    js_file = tmp_path / "index.js"
    js_file.write_text("function hello() { return 1; }\n", encoding="utf-8")
    unsupported = parser.parse_file(js_file, relative_path="index.js")
    assert unsupported.parse_status == ParseStatus.UNSUPPORTED
    assert unsupported.language == "JavaScript"
    assert unsupported.error is None


def test_code_structure_extractor_with_repository_scanner(tmp_path: Path) -> None:
    """Extractor should integrate with RepositoryScanner and survive syntax/unsupported files."""
    repo = tmp_path / "demo_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "pkg" / "math_ops.py").write_text(
        "class Calculator:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "broken.py").write_text("def bad(:\n", encoding="utf-8")
    (repo / "pkg" / "widget.js").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "tests" / "test_math.py").write_text(
        "from pkg.math_ops import Calculator\n\ndef test_calc():\n    assert True\n",
        encoding="utf-8",
    )

    scanner = RepositoryScanner()
    metadata = scanner.scan(repo)
    extractor = CodeStructureExtractor()
    index = extractor.extract_from_metadata(metadata, include_tests=True)

    assert isinstance(index, CodeStructureIndex)
    assert index.total_files_processed == 4
    assert index.parsed_files_count == 2
    assert index.failed_files_count == 1
    assert index.unsupported_files_count == 1
    assert len(index.errors) == 1
    assert index.errors[0].file_path == "pkg/broken.py"

    # Lookup helpers
    assert len(index.find_classes_by_name("Calculator")) == 1
    calc_cls = index.get_class("Calculator", file_path="pkg/math_ops.py")
    assert calc_cls is not None
    assert calc_cls.methods == ["Calculator.add"]

    add_fn = index.get_function("Calculator.add")
    assert add_fn is not None
    assert add_fn.is_method is True

    test_fns = index.find_functions_by_name("test_calc")
    assert len(test_fns) == 1
    assert test_fns[0].location.file_path == "tests/test_math.py"

    funcs, classes = index.get_symbols_in_file("pkg/math_ops.py")
    assert len(funcs) == 1
    assert len(classes) == 1

    summary = index.summary()
    assert summary["total_functions"] == 2
    assert summary["total_classes"] == 1
    assert summary["total_imports"] == 1

    # Round-trip JSON serialization
    json_payload = index.model_dump_json()
    restored = CodeStructureIndex.model_validate_json(json_payload)
    assert restored.summary() == summary


def test_extract_from_files_and_directory(tmp_path: Path) -> None:
    """extract_from_directory and extract_from_files should return valid indices."""
    repo = tmp_path / "mini"
    repo.mkdir()
    py_file = repo / "app.py"
    py_file.write_text("def run() -> None:\n    pass\n", encoding="utf-8")

    extractor = CodeStructureExtractor()
    dir_index = extractor.extract_from_directory(repo)
    assert dir_index.parsed_files_count == 1
    assert dir_index.get_function("run") is not None

    file_index = extractor.extract_from_files([py_file], root_path=repo)
    assert file_index.parsed_files_count == 1
    assert file_index.get_file("app.py") is not None
