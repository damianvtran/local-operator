"""The `bridge` tool must be offered whenever a session actually has a bridge.

WHY THIS FILE EXISTS. Until 0.84.2 `session_factory._prepare` resolved the
bridge runtime ~170 lines AFTER building the tool table. `build_bridge_tool` is
createIf: it returns ``None`` unless ``context.bridge_runtime`` is present, so
the tool was dropped from every session's table while the runtime itself was
still attached to the Session. Nothing observed the difference from outside —
enrollment committed, the gates passed, the executor would have worked — and the
model simply had no ``bridge`` tool to call. The fix moved the resolution above
``create_tools`` and handed the same value to the ToolContext.

A test that only asserted "``build_bridge_tool`` returns a tool for a context
that has a runtime" would have passed throughout the broken period, because it
never builds a real context. These tests therefore pin the ORDER in the factory
as well as the createIf semantics.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from local_operator.harness.types import ToolContext
from local_operator.team_bridge.tool import build_bridge_tool

REPO_ROOT = Path(__file__).resolve().parents[3]
FACTORY = REPO_ROOT / "local_operator" / "session_factory.py"


def _prepare_body() -> list[ast.stmt]:
    tree = ast.parse(FACTORY.read_text(encoding="utf-8"), filename=str(FACTORY))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_prepare":
            return node.body
    raise AssertionError("session_factory._prepare not found")


def _first_index(nodes: list[ast.stmt], predicate) -> int:
    for index, node in enumerate(nodes):
        if predicate(node):
            return index
    return -1


def _assigns_bridge_runtime(node: ast.stmt) -> bool:
    """`bridge_runtime = bridge_runtime_for_session(...)` as a direct statement."""

    if not isinstance(node, ast.Assign):
        return False
    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
    value = node.value
    return (
        "bridge_runtime" in targets
        and isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "bridge_runtime_for_session"
    )


def _installs_runtime_on_context(node: ast.stmt) -> bool:
    """`tool_context.bridge_runtime = bridge_runtime` as a direct statement."""

    if not isinstance(node, ast.Assign):
        return False
    return any(
        isinstance(t, ast.Attribute)
        and t.attr == "bridge_runtime"
        and isinstance(t.value, ast.Name)
        and t.value.id == "tool_context"
        for t in node.targets
    )


def _iter_immediate_stmts(node: ast.stmt) -> Iterator[ast.stmt]:
    """Yield ``node`` and control-flow descendants in the same function scope.

    Descends into compound control-flow blocks (``if``/``else``, ``try``,
    ``with``, loops, ``match``) without entering nested ``def``/``class``
    definitions, so a nested helper cannot satisfy or mask ``_prepare``'s
    execution order.
    """

    yield node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield from _iter_immediate_stmts(child)
        elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
            for sub in child.body:
                yield from _iter_immediate_stmts(sub)


def _expr_calls_create_tools(expr: ast.expr) -> bool:
    """Return True iff ``expr`` eagerly invokes ``create_tools(...)``."""

    if isinstance(expr, (ast.Lambda, ast.GeneratorExp)):
        return False
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "create_tools"
    ):
        return True
    return any(
        _expr_calls_create_tools(child)
        for child in ast.iter_child_nodes(expr)
        if isinstance(child, ast.expr)
    )


def _is_direct_tool_table_build(node: ast.stmt) -> bool:
    """`tools = create_tools(tool_context, ...)` as a single assignment."""

    if isinstance(node, ast.Assign):
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        value: ast.expr | None = node.value
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        targets = [node.target.id]
        value = node.value
    else:
        return False
    return "tools" in targets and value is not None and _expr_calls_create_tools(value)


def _builds_tool_table(node: ast.stmt) -> bool:
    """Return True if ``node`` builds ``tools = create_tools(...)`` in scope.

    Matches both direct assignments and conditional/branched assignments inside
    control-flow blocks (for example ``if construction_tools is None: ...``),
    while ignoring nested ``def``/``class`` definitions.
    """

    return any(_is_direct_tool_table_build(stmt) for stmt in _iter_immediate_stmts(node))


def test_runtime_is_resolved_before_the_tool_table_is_built() -> None:
    """The regression itself: createIf reads presence, so order is the contract.

    Both orderings are pinned, because they fail independently: resolving the
    runtime early but installing it on the context after ``create_tools`` leaves
    the tool dropped exactly as the original defect did.
    """

    body = _prepare_body()
    runtime_at = _first_index(body, _assigns_bridge_runtime)
    context_at = _first_index(body, _installs_runtime_on_context)
    tools_at = _first_index(body, _builds_tool_table)

    assert runtime_at != -1, "the bridge runtime is no longer resolved in _prepare"
    assert context_at != -1, "tool_context.bridge_runtime is no longer installed in _prepare"
    assert tools_at != -1, "the tool table is no longer built in _prepare"
    assert runtime_at < tools_at, (
        "bridge_runtime must be resolved BEFORE tools = create_tools(tool_context); "
        "building the table first drops the createIf `bridge` tool from every "
        "session that has a bridge"
    )
    assert context_at < tools_at, (
        "tool_context.bridge_runtime must be installed BEFORE create_tools inspects "
        "the context; resolving it early is not enough on its own"
    )


def test_the_same_runtime_is_installed_on_the_tool_context() -> None:
    """One resolution, so the createIf inspection and the executor agree."""

    body = _prepare_body()
    assignments = [node for node in body if _installs_runtime_on_context(node)]
    assert assignments, (
        "tool_context must carry bridge_runtime before create_tools runs: that "
        "context is what decides whether the `bridge` tool exists"
    )


def test_create_if_needs_presence_only() -> None:
    """The semantics the ordering depends on: presence, not truthiness of a gate."""

    assert build_bridge_tool(ToolContext(bridge_runtime=None)) is None

    offered = build_bridge_tool(ToolContext(bridge_runtime=object()))
    assert offered is not None
    assert offered.name == "bridge"


def test_builds_tool_table_matches_branched_builds_and_ignores_nested_defs() -> None:
    """Pin the AST matcher: branched calls count; nested defs do not."""

    direct = ast.parse("tools = create_tools(tool_context)").body[0]
    branched = ast.parse(
        "if construction_tools is None:\n"
        "    tools = create_tools(tool_context)\n"
        "else:\n"
        "    tools = create_tools(tool_context, enabled=enabled)\n"
    ).body[0]
    nested_def = ast.parse("def helper():\n    tools = create_tools(tool_context)\n").body[0]
    reordered = ast.parse(
        "def _prepare():\n"
        "    if construction_tools is None:\n"
        "        tools = create_tools(tool_context)\n"
        "    bridge_runtime = bridge_runtime_for_session()\n"
        "    tool_context.bridge_runtime = bridge_runtime\n"
    ).body[0]
    assert isinstance(reordered, ast.FunctionDef)

    assert _builds_tool_table(direct)
    assert _builds_tool_table(branched)
    assert not _builds_tool_table(nested_def)

    runtime_at = _first_index(reordered.body, _assigns_bridge_runtime)
    context_at = _first_index(reordered.body, _installs_runtime_on_context)
    tools_at = _first_index(reordered.body, _builds_tool_table)
    assert tools_at == 0
    assert not (runtime_at < tools_at and context_at < tools_at)
