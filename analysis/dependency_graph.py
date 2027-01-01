"""Repository dependency and call graph construction for parsed Python code."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Literal

import networkx as nx
from pydantic import BaseModel, Field

from analysis.code_indexer import SearchResult
from analysis.code_models import (
    ClassInfo,
    CodeStructureIndex,
    FunctionInfo,
    ImportInfo,
    ParsedFile,
    ParseStatus,
)

GraphDirection = Literal["incoming", "outgoing", "both"]


class GraphNode(BaseModel):
    """Structured metadata for a module, class, or function graph node."""

    id: str
    kind: Literal["module", "class", "function"]
    file_path: str
    qualified_name: str
    name: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    is_method: bool = False
    parent_class: str | None = None
    source_code: str | None = None
    docstring: str | None = None


class GraphEdge(BaseModel):
    """Structured graph edge with source details for the relationship."""

    source: str
    target: str
    kind: str
    details: dict[str, object] = Field(default_factory=dict)


class UnresolvedReference(BaseModel):
    """Import or call that could not be mapped to a unique repository node."""

    kind: Literal["import", "call"]
    file_path: str
    symbol: str
    line: int = Field(ge=1)
    reason: str


class RelatedCode(BaseModel):
    """A function reached from a semantic search hit through call relationships."""

    seed_rank: int = Field(ge=1)
    seed_score: float
    distance: int = Field(ge=1)
    relationship_path: list[str]
    node: GraphNode


def module_node_id(file_path: str) -> str:
    """Return the stable node ID for a repository module path."""
    normalized_path = file_path.replace("\\", "/")
    return f"module::{normalized_path}"


def class_node_id(file_path: str, qualified_name: str) -> str:
    """Return the stable node ID for a class in a repository file."""
    normalized_path = file_path.replace("\\", "/")
    return f"class::{normalized_path}::{qualified_name}"


def function_node_id(file_path: str, qualified_name: str) -> str:
    """Return the stable node ID for a function or method in a repository file."""
    normalized_path = file_path.replace("\\", "/")
    return f"function::{normalized_path}::{qualified_name}"


class DependencyGraph:
    """NetworkX graph plus stable, structured queries for repository relationships."""

    def __init__(
        self,
        graph: nx.DiGraph,
        unresolved_references: list[UnresolvedReference] | None = None,
    ) -> None:
        if not isinstance(graph, nx.DiGraph):
            raise TypeError("DependencyGraph requires a networkx.DiGraph instance.")
        self.graph = graph
        self.unresolved_references = list(unresolved_references or [])

    @property
    def node_count(self) -> int:
        """Return the number of module, class, and function nodes."""
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        """Return the number of distinct directed relationships."""
        return self.graph.number_of_edges()

    def get_node(self, node_id: str) -> GraphNode | None:
        """Return node metadata, or ``None`` when the ID is not in this graph."""
        attributes = self.graph.nodes.get(node_id)
        if attributes is None:
            return None
        return GraphNode(id=node_id, **attributes)

    def find_function(self, file_path: str, qualified_name: str) -> GraphNode | None:
        """Find a function node by normalized source path and qualified name."""
        return self.get_node(function_node_id(file_path, qualified_name))

    def find_class(self, file_path: str, qualified_name: str) -> GraphNode | None:
        """Find a class node by normalized source path and qualified name."""
        return self.get_node(class_node_id(file_path, qualified_name))

    def _neighbors(
        self,
        node_id: str,
        direction: GraphDirection,
        edge_kinds: set[str] | None,
    ) -> list[str]:
        candidates: set[str] = set()
        if direction in {"outgoing", "both"}:
            candidates.update(self.graph.successors(node_id))
        if direction in {"incoming", "both"}:
            candidates.update(self.graph.predecessors(node_id))
        return sorted(
            neighbor
            for neighbor in candidates
            if edge_kinds is None
            or bool(
                edge_kinds
                & _relationship_kinds(self.graph.get_edge_data(node_id, neighbor, {}))
            )
            or bool(
                edge_kinds
                & _relationship_kinds(self.graph.get_edge_data(neighbor, node_id, {}))
            )
        )

    def traverse(
        self,
        node_id: str,
        max_depth: int = 1,
        direction: GraphDirection = "both",
        edge_kinds: set[str] | None = None,
    ) -> list[GraphNode]:
        """Return reachable nodes in stable breadth-first order, excluding the start node."""
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if direction not in {"incoming", "outgoing", "both"}:
            raise ValueError("direction must be 'incoming', 'outgoing', or 'both'.")
        if node_id not in self.graph:
            return []

        queue: deque[tuple[str, int]] = deque([(node_id, 0)])
        visited = {node_id}
        reached: list[tuple[int, str]] = []
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for neighbor in self._neighbors(current, direction, edge_kinds):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                reached.append((depth + 1, neighbor))
                queue.append((neighbor, depth + 1))

        result: list[GraphNode] = []
        for _, reached_id in sorted(reached, key=lambda item: (item[0], item[1])):
            node = self.get_node(reached_id)
            if node is not None:
                result.append(node)
        return result

    def callers(self, node_id: str) -> list[GraphNode]:
        """Return functions with a resolved call edge to ``node_id``."""
        return [
            node
            for node in self.traverse(
                node_id, max_depth=1, direction="incoming", edge_kinds={"calls"}
            )
            if node.kind == "function"
        ]

    def callees(self, node_id: str) -> list[GraphNode]:
        """Return functions called by ``node_id`` when the target is in the repository."""
        return [
            node
            for node in self.traverse(
                node_id, max_depth=1, direction="outgoing", edge_kinds={"calls"}
            )
            if node.kind == "function"
        ]

    def related_code(
        self,
        search_results: list[SearchResult],
        max_depth: int = 1,
        direction: GraphDirection = "both",
    ) -> list[RelatedCode]:
        """Expand semantic hits with nearby caller/callee functions from the call graph."""
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")

        related: dict[str, RelatedCode] = {}
        for result in search_results:
            seed_id = function_node_id(result.file_path, result.qualified_name)
            if seed_id not in self.graph:
                continue
            distances: dict[str, int] = {seed_id: 0}
            paths: dict[str, list[str]] = {seed_id: [seed_id]}
            queue: deque[str] = deque([seed_id])
            while queue:
                current = queue.popleft()
                distance = distances[current]
                if distance >= max_depth:
                    continue
                for neighbor in self._neighbors(current, direction, {"calls"}):
                    if neighbor in distances:
                        continue
                    distances[neighbor] = distance + 1
                    paths[neighbor] = [*paths[current], neighbor]
                    queue.append(neighbor)

            for reached_id, distance in distances.items():
                if distance == 0:
                    continue
                node = self.get_node(reached_id)
                if node is None or node.kind != "function":
                    continue
                path = paths[reached_id]
                relationship_path = []
                for left, right in zip(path, path[1:]):
                    edge = self.graph.get_edge_data(left, right)
                    if edge is None:
                        edge = self.graph.get_edge_data(right, left, {})
                    kinds = _relationship_kinds(edge)
                    relationship_path.append("calls" if "calls" in kinds else "related")
                candidate = RelatedCode(
                    seed_rank=result.rank,
                    seed_score=result.score,
                    distance=distance,
                    relationship_path=relationship_path,
                    node=node,
                )
                previous = related.get(reached_id)
                if previous is None or (candidate.distance, candidate.seed_rank) < (
                    previous.distance,
                    previous.seed_rank,
                ):
                    related[reached_id] = candidate

        return sorted(
            related.values(),
            key=lambda item: (item.seed_rank, item.distance, item.node.id),
        )

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-compatible graph data."""
        nodes = [
            GraphNode(id=node_id, **attributes).model_dump(mode="json")
            for node_id, attributes in sorted(self.graph.nodes(data=True))
        ]
        edges = [
            GraphEdge(
                source=source,
                target=target,
                kind=attributes["kind"],
                details={key: value for key, value in attributes.items() if key != "kind"},
            ).model_dump(mode="json")
            for source, target, attributes in sorted(
                self.graph.edges(data=True), key=lambda item: (item[0], item[1])
            )
        ]
        unresolved = [
            item.model_dump(mode="json")
            for item in sorted(
                self.unresolved_references,
                key=lambda ref: (ref.file_path, ref.line, ref.kind, ref.symbol),
            )
        ]
        return {"nodes": nodes, "edges": edges, "unresolved_references": unresolved}

    def to_json(self, indent: int = 2) -> str:
        """Serialize graph nodes, edges, and unresolved references as JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save_json(self, path: str | Path) -> None:
        """Write a structured graph export to a UTF-8 JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")


class DependencyGraphBuilder:
    """Build a best-effort graph from a Phase 3 ``CodeStructureIndex``."""

    def build(self, code_index: CodeStructureIndex) -> DependencyGraph:
        """Create module, class, function, import, and resolved call relationships."""
        graph = nx.DiGraph()
        unresolved: list[UnresolvedReference] = []
        parsed_files = [
            parsed for parsed in code_index.files if parsed.parse_status == ParseStatus.PARSED
        ]
        parsed_files.sort(key=lambda parsed: parsed.file_path.replace("\\", "/"))
        path_to_module = {
            parsed.file_path.replace("\\", "/"): _module_name(parsed.file_path)
            for parsed in parsed_files
        }
        module_to_files: dict[str, list[ParsedFile]] = {}
        for parsed in parsed_files:
            normalized_path = parsed.file_path.replace("\\", "/")
            module_to_files.setdefault(path_to_module[normalized_path], []).append(parsed)

        function_ids: dict[tuple[str, str], list[str]] = {}
        class_ids: dict[tuple[str, str], list[str]] = {}

        for parsed in parsed_files:
            file_path = parsed.file_path.replace("\\", "/")
            module_name = path_to_module[file_path]
            module_id = module_node_id(file_path)
            _add_node(
                graph,
                GraphNode(
                    id=module_id,
                    kind="module",
                    file_path=file_path,
                    qualified_name=module_name,
                    name=module_name.rsplit(".", 1)[-1],
                    start_line=1,
                    end_line=max(
                        [
                            item.location.end_line
                            for item in [*parsed.classes, *parsed.functions]
                        ]
                        or [1]
                    ),
                ),
            )

            for cls in parsed.classes:
                node_id = class_node_id(file_path, cls.qualified_name)
                _add_node(graph, _class_graph_node(node_id, file_path, cls))
                class_ids.setdefault((module_name, cls.qualified_name), []).append(node_id)
                parent_id = (
                    class_node_id(file_path, cls.parent_class)
                    if cls.parent_class is not None
                    else module_id
                )
                if parent_id in graph:
                    _add_edge(graph, parent_id, node_id, "defines")

            for function in parsed.functions:
                node_id = function_node_id(file_path, function.qualified_name)
                _add_node(graph, _function_graph_node(node_id, file_path, function))
                function_ids.setdefault((module_name, function.qualified_name), []).append(node_id)
                if function.is_method and function.parent_class is not None:
                    parent_id = class_node_id(file_path, function.parent_class)
                elif "." in function.qualified_name:
                    parent_name = function.qualified_name.rsplit(".", 1)[0]
                    parent_id = function_node_id(file_path, parent_name)
                else:
                    parent_id = module_id
                if parent_id in graph:
                    _add_edge(graph, parent_id, node_id, "defines")

        import_bindings: dict[str, list[_ImportBinding]] = {}
        for parsed in parsed_files:
            file_path = parsed.file_path.replace("\\", "/")
            module_name = path_to_module[file_path]
            bindings: list[_ImportBinding] = []
            for import_info in parsed.imports:
                bindings.extend(
                    self._process_import(
                        import_info,
                        parsed,
                        module_name,
                        module_to_files,
                        path_to_module,
                        graph,
                        unresolved,
                    )
                )
            import_bindings[file_path] = bindings

        for parsed in parsed_files:
            file_path = parsed.file_path.replace("\\", "/")
            module_name = path_to_module[file_path]
            module_id = module_node_id(file_path)
            for function in parsed.functions:
                source_id = function_node_id(file_path, function.qualified_name)
                for call in function.calls:
                    targets = self._resolve_call(
                        call.callee,
                        function,
                        module_name,
                        import_bindings.get(file_path, []),
                        function_ids,
                        class_ids,
                        module_to_files,
                        path_to_module,
                    )
                    if not targets:
                        unresolved.append(
                            UnresolvedReference(
                                kind="call",
                                file_path=file_path,
                                symbol=call.callee,
                                line=call.location.start_line,
                                reason="No unique in-repository function target was found.",
                            )
                        )
                    for target_id in targets:
                        _add_edge(
                            graph,
                            source_id,
                            target_id,
                            "calls",
                            call_sites=[
                                {"expression": call.callee, "line": call.location.start_line}
                            ],
                        )

            for call in parsed.module_calls:
                targets = self._resolve_call(
                    call.callee,
                    None,
                    module_name,
                    import_bindings.get(file_path, []),
                    function_ids,
                    class_ids,
                    module_to_files,
                    path_to_module,
                )
                if not targets:
                    unresolved.append(
                        UnresolvedReference(
                            kind="call",
                            file_path=file_path,
                            symbol=call.callee,
                            line=call.location.start_line,
                            reason="No unique in-repository function target was found.",
                        )
                    )
                for target_id in targets:
                    _add_edge(
                        graph,
                        module_id,
                        target_id,
                        "calls",
                        call_sites=[
                            {"expression": call.callee, "line": call.location.start_line}
                        ],
                    )

        return DependencyGraph(graph, unresolved)

    @staticmethod
    def _process_import(
        import_info: ImportInfo,
        parsed: ParsedFile,
        source_module: str,
        module_to_files: dict[str, list[ParsedFile]],
        path_to_module: dict[str, str],
        graph: nx.DiGraph,
        unresolved: list[UnresolvedReference],
    ) -> list[_ImportBinding]:
        source_id = module_node_id(parsed.file_path)
        bindings: list[_ImportBinding] = []
        if not import_info.is_from_import:
            for imported in import_info.names:
                target_module = imported
                local_name = import_info.aliases.get(imported, imported.split(".", 1)[0])
                resolved = _choose_module(target_module, module_to_files)
                if resolved is None:
                    unresolved.append(
                        _unresolved_import(parsed, import_info, imported)
                    )
                    continue
                target_id = module_node_id(resolved.file_path)
                _add_edge(
                    graph,
                    source_id,
                    target_id,
                    "imports",
                    import_sites=[
                        {
                            "expression": f"import {imported}",
                            "line": import_info.location.start_line,
                        }
                    ],
                )
                bindings.append(
                    _ImportBinding(
                        local_name=local_name,
                        target_module=path_to_module[resolved.file_path],
                        imported_name=None,
                        visible_module=(
                            local_name if imported in import_info.aliases else imported
                        ),
                    )
                )
            return bindings

        target_module = _relative_module_name(source_module, parsed.file_path, import_info)
        if target_module is None:
            unresolved.append(_unresolved_import(parsed, import_info, _import_label(import_info)))
            return bindings

        target_file = _choose_module(target_module, module_to_files)
        if target_file is None:
            # ``from package import child`` may refer to a repository submodule.
            for imported_name in import_info.names:
                candidate = f"{target_module}.{imported_name}".strip(".")
                child_file = _choose_module(candidate, module_to_files)
                if child_file is None:
                    unresolved.append(
                        _unresolved_import(parsed, import_info, candidate)
                    )
                    continue
                child_module = path_to_module[child_file.file_path]
                _add_edge(
                    graph,
                    source_id,
                    module_node_id(child_file.file_path),
                    "imports",
                    import_sites=[
                        {
                            "expression": _import_label(import_info),
                            "line": import_info.location.start_line,
                        }
                    ],
                )
                bindings.append(
                    _ImportBinding(
                        local_name=import_info.aliases.get(imported_name, imported_name),
                        target_module=child_module,
                        imported_name=None,
                        visible_module=imported_name,
                    )
                )
            return bindings

        target_module_name = path_to_module[target_file.file_path]
        _add_edge(
            graph,
            source_id,
            module_node_id(target_file.file_path),
            "imports",
            import_sites=[
                {
                    "expression": _import_label(import_info),
                    "line": import_info.location.start_line,
                }
            ],
        )
        for imported_name in import_info.names:
            child_name = f"{target_module}.{imported_name}".strip(".")
            child_file = _choose_module(child_name, module_to_files)
            if child_file is not None:
                child_module = path_to_module[child_file.file_path]
                _add_edge(
                    graph,
                    source_id,
                    module_node_id(child_file.file_path),
                    "imports",
                    import_sites=[
                        {
                            "expression": _import_label(import_info),
                            "line": import_info.location.start_line,
                        }
                    ],
                )
                bindings.append(
                    _ImportBinding(
                        local_name=import_info.aliases.get(imported_name, imported_name),
                        target_module=child_module,
                        imported_name=None,
                        visible_module=import_info.aliases.get(imported_name, imported_name),
                    )
                )
                continue
            bindings.append(
                _ImportBinding(
                    local_name=import_info.aliases.get(imported_name, imported_name),
                    target_module=target_module_name,
                    imported_name=imported_name,
                    visible_module=target_module_name,
                )
            )
        return bindings

    @staticmethod
    def _resolve_call(
        callee: str,
        caller: FunctionInfo | None,
        module_name: str,
        bindings: list[_ImportBinding],
        function_ids: dict[tuple[str, str], list[str]],
        class_ids: dict[tuple[str, str], list[str]],
        module_to_files: dict[str, list[ParsedFile]],
        path_to_module: dict[str, str],
    ) -> list[str]:
        direct: list[str] = []
        if caller is not None and caller.parent_class is not None and callee.startswith(
            ("self.", "cls.")
        ):
            method_name = callee.split(".", 1)[1]
            method_qname = f"{caller.parent_class}.{method_name}"
            direct.extend(function_ids.get((module_name, method_qname), []))

        candidate_names: list[str] = []
        if caller is not None and "." not in callee:
            lexical_scope = caller.qualified_name
            while lexical_scope:
                candidate_names.append(f"{lexical_scope}.{callee}")
                if "." not in lexical_scope:
                    break
                lexical_scope = lexical_scope.rsplit(".", 1)[0]
            if caller.parent_class is not None:
                candidate_names.append(f"{caller.parent_class}.{callee}")
        candidate_names.append(callee)
        for name in candidate_names:
            direct.extend(function_ids.get((module_name, name), []))
        direct = _unique_ids(direct)
        if len(direct) == 1:
            return direct
        if len(direct) > 1:
            return []

        imported_targets: list[str] = []
        for binding in bindings:
            if callee == binding.local_name:
                suffix = ""
            elif callee.startswith(f"{binding.visible_module}."):
                suffix = callee[len(binding.visible_module) + 1 :]
            elif binding.imported_name is not None and callee.startswith(
                f"{binding.local_name}."
            ):
                suffix = callee[len(binding.local_name) + 1 :]
            else:
                continue

            if binding.imported_name is not None:
                qname = binding.imported_name
                if suffix:
                    qname = f"{qname}.{suffix}"
                imported_targets.extend(function_ids.get((binding.target_module, qname), []))
                # Imported class method, e.g. ``from pkg import Worker; Worker.run()``.
                if suffix:
                    class_qname = binding.imported_name
                    if class_ids.get((binding.target_module, class_qname)):
                        imported_targets.extend(
                            function_ids.get((binding.target_module, f"{class_qname}.{suffix}"), [])
                        )
                continue

            remainder = suffix
            module_candidates = [binding.target_module]
            if remainder:
                pieces = remainder.split(".")
                module_candidates.extend(
                    f"{binding.target_module}.{'.'.join(pieces[:count])}"
                    for count in range(1, len(pieces) + 1)
                )
            for candidate_module in reversed(module_candidates):
                target_file = _choose_module(candidate_module, module_to_files)
                if target_file is None:
                    continue
                actual_module = path_to_module[target_file.file_path]
                extra_module = candidate_module[len(binding.target_module) :].lstrip(".")
                if extra_module:
                    if remainder == extra_module:
                        qname = ""
                    elif remainder.startswith(f"{extra_module}."):
                        qname = remainder[len(extra_module) + 1 :]
                    else:
                        continue
                else:
                    qname = remainder
                imported_targets.extend(function_ids.get((actual_module, qname), []))
        imported_targets = _unique_ids(imported_targets)
        return imported_targets if len(imported_targets) == 1 else []


class _ImportBinding(BaseModel):
    local_name: str
    target_module: str
    imported_name: str | None
    visible_module: str


def _add_node(graph: nx.DiGraph, node: GraphNode) -> None:
    """Add a model node as plain serializable NetworkX attributes."""
    graph.add_node(node.id, **node.model_dump(exclude={"id"}))


def _add_edge(
    graph: nx.DiGraph,
    source: str,
    target: str,
    kind: str,
    **details: object,
) -> None:
    """Add an edge or merge source locations for an existing relationship."""
    if graph.has_edge(source, target):
        edge = graph[source][target]
        if edge.get("kind") != kind:
            # Distinct relationship kinds between the same nodes need separate identity.
            existing_kinds = edge.setdefault("additional_relationships", [])
            if kind not in existing_kinds:
                existing_kinds.append(kind)
            for key, value in details.items():
                edge.setdefault(key, []).extend(value if isinstance(value, list) else [value])
            return
        for key, value in details.items():
            existing = edge.setdefault(key, [])
            additions = value if isinstance(value, list) else [value]
            for addition in additions:
                if addition not in existing:
                    existing.append(addition)
        return
    graph.add_edge(source, target, kind=kind, **details)


def _relationship_kinds(attributes: dict[str, object]) -> set[str]:
    """Return all relationship types represented by a directed graph edge."""
    primary = attributes.get("kind")
    additional = attributes.get("additional_relationships", [])
    kinds = {primary} if isinstance(primary, str) else set()
    if isinstance(additional, list):
        kinds.update(item for item in additional if isinstance(item, str))
    return kinds


def _class_graph_node(node_id: str, file_path: str, cls: ClassInfo) -> GraphNode:
    return GraphNode(
        id=node_id,
        kind="class",
        file_path=file_path,
        qualified_name=cls.qualified_name,
        name=cls.name,
        start_line=cls.location.start_line,
        end_line=cls.location.end_line,
        parent_class=cls.parent_class,
        docstring=cls.docstring,
    )


def _function_graph_node(node_id: str, file_path: str, function: FunctionInfo) -> GraphNode:
    return GraphNode(
        id=node_id,
        kind="function",
        file_path=file_path,
        qualified_name=function.qualified_name,
        name=function.name,
        start_line=function.location.start_line,
        end_line=function.location.end_line,
        is_method=function.is_method,
        parent_class=function.parent_class,
        source_code=function.source_code,
        docstring=function.docstring,
    )


def _module_name(file_path: str) -> str:
    normalized = file_path.replace("\\", "/").strip("/")
    if normalized.endswith((".py", ".pyi")):
        normalized = normalized.rsplit(".", 1)[0]
    parts = normalized.split("/") if normalized else []
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or "__root__"


def _relative_module_name(
    source_module: str,
    file_path: str,
    import_info: ImportInfo,
) -> str | None:
    module = import_info.module or ""
    if import_info.level == 0:
        return module
    parts = source_module.split(".") if source_module != "__root__" else []
    filename = file_path.replace("\\", "/").rsplit("/", 1)[-1]
    package_parts = parts if filename == "__init__.py" else parts[:-1]
    remove_count = import_info.level - 1
    if remove_count > len(package_parts):
        return None
    base = package_parts[: len(package_parts) - remove_count]
    suffix = module.split(".") if module else []
    return ".".join([*base, *suffix])


def _choose_module(
    module_name: str,
    module_to_files: dict[str, list[ParsedFile]],
) -> ParsedFile | None:
    files = module_to_files.get(module_name, [])
    return files[0] if len(files) == 1 else None


def _unresolved_import(
    parsed: ParsedFile,
    import_info: ImportInfo,
    symbol: str,
) -> UnresolvedReference:
    return UnresolvedReference(
        kind="import",
        file_path=parsed.file_path.replace("\\", "/"),
        symbol=symbol,
        line=import_info.location.start_line,
        reason="Import does not resolve to a unique parsed repository module.",
    )


def _import_label(import_info: ImportInfo) -> str:
    if import_info.is_from_import:
        prefix = "." * import_info.level + (import_info.module or "")
        return f"from {prefix} import {', '.join(import_info.names)}"
    return f"import {', '.join(import_info.names)}"


def _unique_ids(node_ids: list[str]) -> list[str]:
    return sorted(set(node_ids))


def build_dependency_graph(code_index: CodeStructureIndex) -> DependencyGraph:
    """Convenience function for building a dependency graph from a parsed index."""
    return DependencyGraphBuilder().build(code_index)
