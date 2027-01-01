"""Unit and integration tests for Phase 5: Dependency and Call Graph."""

import json

import networkx as nx
import pytest

from analysis import (
    CodeStructureIndex,
    DependencyGraphBuilder,
    PythonASTParser,
    SearchResult,
    class_node_id,
    function_node_id,
    module_node_id,
)


def _code_index(sources: dict[str, str]) -> CodeStructureIndex:
    parser = PythonASTParser()
    files = [parser.parse_source(source, file_path=path) for path, source in sources.items()]
    return CodeStructureIndex(
        root_path="sample-repo",
        total_files_processed=len(files),
        parsed_files_count=len(files),
        files=files,
    )


def test_builds_module_class_function_import_and_call_edges() -> None:
    """Local relative imports and calls should resolve to stable graph nodes."""
    index = _code_index(
        {
            "pkg/__init__.py": "from .service import entry as run\n",
            "pkg/service.py": '''\
from .helpers import normalize as clean
from .helpers import Worker

def entry(value: str) -> str:
    return clean(value)

class Service:
    def run(self, value: str) -> str:
        return clean(value)

    def delegate(self, value: str) -> str:
        return self.run(value)

def worker(value: str) -> str:
    return Worker.handle(value)
''',
            "pkg/helpers.py": '''\
def normalize(value: str) -> str:
    return value.strip()

class Worker:
    @staticmethod
    def handle(value: str) -> str:
        return normalize(value)
''',
        }
    )

    result = DependencyGraphBuilder().build(index)

    assert isinstance(result.graph, nx.DiGraph)
    assert result.node_count == 11
    assert result.graph.has_edge(
        module_node_id("pkg/service.py"), module_node_id("pkg/helpers.py")
    )
    assert result.graph[module_node_id("pkg/service.py")][module_node_id("pkg/helpers.py")][
        "kind"
    ] == "imports"

    entry_id = function_node_id("pkg/service.py", "entry")
    normalize_id = function_node_id("pkg/helpers.py", "normalize")
    service_id = class_node_id("pkg/service.py", "Service")
    service_run_id = function_node_id("pkg/service.py", "Service.run")
    service_delegate_id = function_node_id("pkg/service.py", "Service.delegate")
    worker_call_id = function_node_id("pkg/service.py", "worker")
    worker_method_id = function_node_id("pkg/helpers.py", "Worker.handle")

    assert result.graph[entry_id][normalize_id]["kind"] == "calls"
    assert result.graph[service_id][service_run_id]["kind"] == "defines"
    assert result.graph[service_delegate_id][service_run_id]["kind"] == "calls"
    assert result.graph[worker_call_id][worker_method_id]["kind"] == "calls"
    assert [node.id for node in result.callers(normalize_id)] == sorted(
        [entry_id, function_node_id("pkg/service.py", "Service.run"), worker_method_id]
    )
    assert [node.id for node in result.callees(service_delegate_id)] == [service_run_id]


def test_resolves_module_aliases_and_from_package_submodules() -> None:
    """Qualified module imports and ``from package import child`` can resolve calls."""
    index = _code_index(
        {
            "pkg/__init__.py": "",
            "pkg/api.py": '''\
import pkg.helpers as helper_module
from pkg import helpers as helpers

def first(value: str) -> str:
    return helper_module.normalize(value)

def second(value: str) -> str:
    return helpers.normalize(value)
''',
            "pkg/helpers.py": "def normalize(value: str) -> str:\n    return value.strip()\n",
        }
    )

    result = DependencyGraphBuilder().build(index)
    target = function_node_id("pkg/helpers.py", "normalize")
    assert result.graph.has_edge(function_node_id("pkg/api.py", "first"), target)
    assert result.graph.has_edge(function_node_id("pkg/api.py", "second"), target)


def test_resolves_nested_function_calls_in_their_lexical_scope() -> None:
    """Nested defs should be linked when their enclosing function calls them."""
    index = _code_index(
        {
            "app.py": '''\
def outer(value: int) -> int:
    def inner() -> int:
        return value

    return inner()
'''
        }
    )

    result = DependencyGraphBuilder().build(index)

    assert result.graph.has_edge(
        function_node_id("app.py", "outer"),
        function_node_id("app.py", "outer.inner"),
    )


def test_unresolved_relationships_are_reported_without_phantom_nodes() -> None:
    """External imports and unresolved calls remain diagnostics instead of fake edges."""
    index = _code_index(
        {
            "app.py": '''\
import requests

def run() -> None:
    requests.get("https://example.invalid")
    missing_helper()
'''
        }
    )

    result = DependencyGraphBuilder().build(index)

    assert result.node_count == 2
    assert result.graph.number_of_edges() == 1  # module defines run
    assert {(item.kind, item.symbol) for item in result.unresolved_references} == {
        ("import", "requests"),
        ("call", "requests.get"),
        ("call", "missing_helper"),
    }
    assert "module::requests" not in result.graph


def test_traversal_export_and_semantic_search_expansion(tmp_path) -> None:
    """Graph queries expand search hits and export deterministic structured JSON."""
    index = _code_index(
        {
            "service.py": '''\
def entry(value: str) -> str:
    return normalize(value)

def normalize(value: str) -> str:
    return format_value(value)

def format_value(value: str) -> str:
    return value.strip()
'''
        }
    )
    result = DependencyGraphBuilder().build(index)
    seed = SearchResult(
        rank=1,
        score=0.9,
        file_path="service.py",
        qualified_name="entry",
        name="entry",
        start_line=1,
        end_line=2,
        signature="entry(value: str) -> str",
    )

    reachable = result.traverse(
        function_node_id("service.py", "entry"),
        max_depth=2,
        direction="outgoing",
        edge_kinds={"calls"},
    )
    assert [node.qualified_name for node in reachable] == ["normalize", "format_value"]
    related = result.related_code([seed], max_depth=2, direction="outgoing")
    assert [item.node.qualified_name for item in related] == ["normalize", "format_value"]
    assert related[0].node.source_code is not None
    assert related[1].distance == 2

    export_path = tmp_path / "graphs" / "dependencies.json"
    result.save_json(export_path)
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported == result.to_dict()
    assert [item["id"] for item in exported["nodes"]] == sorted(
        item["id"] for item in exported["nodes"]
    )


def test_traversal_keeps_call_relation_when_module_also_defines_target() -> None:
    """Different relationship types on a node pair remain queryable."""
    index = _code_index(
        {
            "app.py": '''\
def run() -> None:
    pass

run()
'''
        }
    )

    result = DependencyGraphBuilder().build(index)
    module_id = module_node_id("app.py")
    run_id = function_node_id("app.py", "run")

    assert result.graph[module_id][run_id]["kind"] == "defines"
    assert result.graph[module_id][run_id]["additional_relationships"] == ["calls"]
    assert [node.id for node in result.traverse(
        module_id, direction="outgoing", edge_kinds={"calls"}
    )] == [run_id]


def test_traversal_rejects_invalid_depth() -> None:
    """Traversal validates limits rather than silently returning an empty result."""
    result = DependencyGraphBuilder().build(_code_index({"app.py": "def run():\n    pass\n"}))

    with pytest.raises(ValueError, match="max_depth must be at least 1"):
        result.traverse(function_node_id("app.py", "run"), max_depth=0)
