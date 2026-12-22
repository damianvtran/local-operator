#!/usr/bin/env python3
"""Find stdlib names ``local_operator`` uses that Windows Python does not have.

WHY THIS EXISTS. ``os.fchmod``, ``import fcntl`` and ``signal.SIGKILL`` work on
every machine this repo is developed on and raise ``AttributeError`` or
``ImportError`` on Windows. Nothing in the ordinary suite can see that: it runs on
Linux and macOS, and the native Windows job runs a chosen handful of files. The
shared private-file writer shipped with a bare ``os.fchmod`` that way, so every
private write failed for every Windows user (#5596/#5597 follow-up).

THE RULE IS DERIVED, NOT LISTED. A hand-kept list of POSIX calls is only as good as
the memory of whoever kept it. This reads the standard library's own type stubs
(typeshed, shipped inside the pinned ``pyright`` wheel), evaluates their
``sys.platform`` / ``sys.version_info`` branches for the oldest Python the project
supports, and takes the difference: names Linux or macOS has and Windows does not.
``tests/unit/test_windows_posix_calls.py`` checks that difference against the real
modules when it runs on Windows.

WHAT COUNTS AS GUARDED. A use is reported only if Windows can reach it, so the
walk evaluates the guards this codebase writes: ``sys.platform`` / ``os.name`` /
``platform.system()`` tests, ``hasattr`` / ``getattr(os, "x", None)``, module
constants and small helpers built from those, early ``return``/``raise``, and
handlers that name the error the use would raise (``AttributeError``,
``ImportError``, ``NameError``, ``NotImplementedError``). ``except Exception`` is
deliberately NOT a guard: it turns the crash into a feature that silently never
works, which is the harder failure to notice. A guard in the CALLER is not followed;
that is what the short baseline in the test is for, with the reason written down.

LIMITS, so nobody reads a clean run as more than it is. It sees names, not
behaviour: a call that exists on Windows and does something else there
(``os.kill(pid, 0)`` terminates) is out of scope, as is anything reached through a
variable holding the module, ``signal.Signals.SIGKILL`` and
``importlib.import_module("fcntl")`` (the package has neither). Functions handed around
by string are treated as unreferenced, which reports them.

Usage:
    .venv/bin/python scripts/windows_posix_calls.py   # every unguarded use
"""

from __future__ import annotations

import ast
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "local_operator"

#: "Not decidable here" -- distinct from ``None``, which is a value guards compare to.
UNKNOWN: Any = object()

#: Errors a missing name raises. Naming one in a handler is a deliberate guard.
_MISSING_ERRORS = frozenset(
    {
        "AttributeError",
        "ImportError",
        "ModuleNotFoundError",
        "NameError",
        "NotImplementedError",
    }
)


#: The package's shared platform questions and their answer on Windows, by the name a
#: caller writes. The test beside this checks each against the real one.
HELPERS: dict[str, Any] = {
    "is_windows()": True,
    "_is_windows()": True,
    "_on_windows()": True,
    "PEER_AUTHENTICATION_SUPPORTED": False,
}


def oldest_python() -> tuple[int, int]:
    """The oldest interpreter ``pyproject.toml`` admits.

    The oldest, because Windows gains names over time (``os.fchmod`` in 3.13) and
    code must run on every version the project says it supports.
    """
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^requires-python\s*=\s*">=(\d+)\.(\d+)"', text, re.MULTILINE)
    if match is None:
        raise RuntimeError('pyproject.toml has no `requires-python = ">=X.Y"` line to read')
    return int(match.group(1)), int(match.group(2))


def typeshed_stdlib() -> Path:
    """The stdlib stubs bundled in the pinned ``pyright`` wheel (a dev dependency)."""
    import pyright

    root = Path(pyright.__file__).parent / "dist" / "dist" / "typeshed-fallback" / "stdlib"
    if not (root / "os" / "__init__.pyi").is_file():
        # A moved bundle must fail the check, never quietly report "nothing missing".
        raise RuntimeError(f"pyright's bundled typeshed is not where it was: {root}")
    return root


# --------------------------------------------------------------------------- surface


@dataclass
class Surface:
    """What Windows lacks: whole modules, module attributes, and ``os.stat`` fields."""

    modules: frozenset[str]
    attributes: dict[str, frozenset[str]]
    stat_fields: frozenset[str]

    def lacks(self, module: str, name: str) -> bool:
        return module in self.modules or name in self.attributes.get(module, frozenset())


class _Stubs:
    """Top-level names of each stub module for one platform and Python version."""

    def __init__(self, root: Path, platform: str, version: tuple[int, int]) -> None:
        self.root, self.platform, self.version = root, platform, version
        self._cache: dict[str, dict[str, ast.stmt]] = {}

    def path(self, module: str) -> Path | None:
        base = self.root.joinpath(*module.split("."))
        for candidate in (base / "__init__.pyi", base.with_suffix(".pyi")):
            if candidate.is_file():
                return candidate
        return None

    def names(self, module: str) -> dict[str, ast.stmt]:
        if module in self._cache:
            return self._cache[module]
        found: dict[str, ast.stmt] = {}
        self._cache[module] = found  # set first: stubs import each other in cycles
        path = self.path(module)
        if path is not None:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            self._collect(tree.body, found)
        return found

    def _collect(self, body: Iterable[ast.stmt], found: dict[str, ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.If):
                # Stubs only ever branch on the platform and the version.
                self._collect(node.body if self._test(node.test) else node.orelse, found)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found[node.name] = node
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                found[node.target.id] = node
            elif isinstance(node, ast.Assign):
                found.update({t.id: node for t in node.targets if isinstance(t, ast.Name)})
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    if alias.name == "*":
                        found.update(self.names(node.module))
                    elif alias.asname == alias.name:  # the stub spelling of a re-export
                        found[alias.name] = node

    def _test(self, test: ast.expr) -> bool:
        if isinstance(test, ast.BoolOp):
            values = [self._test(value) for value in test.values]
            return all(values) if isinstance(test.op, ast.And) else any(values)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return not self._test(test.operand)
        if isinstance(test, ast.Compare):
            left = ast.unparse(test.left)
            right = ast.literal_eval(test.comparators[0])
            op = test.ops[0]
            if left == "sys.platform":
                return (self.platform == right) is isinstance(op, ast.Eq)
            if left == "sys.version_info":
                if isinstance(op, ast.GtE):
                    return self.version >= right
                return self.version < right
        return False


def windows_surface(root: Path | None = None, version: tuple[int, int] | None = None) -> Surface:
    """Names Linux or macOS has at ``version`` that Windows does not."""
    root = root or typeshed_stdlib()
    version = version or oldest_python()
    windows = _Stubs(root, "win32", version)
    posix = [_Stubs(root, name, version) for name in ("linux", "darwin")]
    modules: set[str] = set()
    attributes: dict[str, frozenset[str]] = {}
    for path in sorted(root.rglob("*.pyi")):
        # A stub that never branches on the platform has nothing to compare, unless
        # it re-exports one that does. Skipping the rest saves most of the parsing.
        if not re.search(r"sys\.platform|import \*", path.read_text(encoding="utf-8")):
            continue
        parts = path.relative_to(root).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        there = windows.names(module)
        here = {name for stubs in posix for name in stubs.names(module)}
        if any(not name.startswith("_") for name in here) and all(
            name.startswith("_") for name in there
        ):
            modules.add(module)  # the module exists only as private type aliases, if at all
        elif here - there.keys():
            attributes[module] = frozenset(here - there.keys())
    fields: list[set[str]] = []
    for stubs in (windows, *posix):
        members: dict[str, ast.stmt] = {}
        node = stubs.names("os")["stat_result"]
        assert isinstance(node, ast.ClassDef)
        stubs._collect(node.body, members)
        fields.append({name for name in members if name.startswith("st_")})
    return Surface(frozenset(modules), attributes, frozenset(set().union(*fields[1:]) - fields[0]))


# ------------------------------------------------------------------------------ scan


@dataclass(frozen=True)
class Use:
    """One use of a name Windows lacks, at a place Windows can reach."""

    path: str
    line: int
    name: str


@dataclass
class _Scope:
    """Bindings of one module or function, for reading guard constants."""

    parent: "_Scope | None"
    bindings: dict[str, list[ast.expr | None]] = field(default_factory=lambda: defaultdict(list))


@dataclass
class _File:
    path: str
    tree: ast.Module
    uses: list[Use] = field(default_factory=list)


def _own_nodes(body: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Every node of one scope, without entering the functions it defines."""
    stack = list(body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


class _Walker:
    def __init__(self, file: _File, surface: Surface) -> None:
        self.file, self.surface = file, surface
        #: local name -> stdlib module it is bound to, from every import in the file.
        self.modules: dict[str, str] = {}
        for node in ast.walk(file.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.partition(".")[0]
                    self.modules[name] = alias.name if alias.asname else name
            elif isinstance(node, ast.ImportFrom):
                # ``from ours import os`` hands out a stand-in that forwards what it does
                # not change, so a name Windows lacks is just as missing from it.
                for alias in node.names:
                    if alias.name in surface.attributes:
                        self.modules[alias.asname or alias.name] = alias.name
        self.caught: list[bool] = [False]
        self.scope = self._scope(None, file.tree.body)

    # -- values ---------------------------------------------------------------

    def _scope(
        self, parent: _Scope | None, body: Iterable[ast.AST], args: ast.arguments | None = None
    ) -> _Scope:
        scope = _Scope(parent)
        if args is not None:
            for arg in ast.walk(args):
                if isinstance(arg, ast.arg):
                    scope.bindings[arg.arg].append(None)
        for node in _own_nodes(body):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        scope.bindings[target.id].append(node.value)
                    else:
                        for inner in ast.walk(target):
                            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                                scope.bindings[inner.id].append(None)
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
                if isinstance(node.target, ast.Name) and node.value is not None:
                    scope.bindings[node.target.id].append(node.value)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    module = alias.name if isinstance(node, ast.Import) else node.module or ""
                    # An import Windows cannot complete binds nothing there, which
                    # leaves the ``except ImportError: fcntl = None`` arm's value.
                    if module not in self.surface.modules:
                        scope.bindings[alias.asname or alias.name].append(None)
            elif isinstance(node, (ast.AugAssign, ast.For, ast.AsyncFor, ast.comprehension)):
                for inner in ast.walk(node.target):
                    if isinstance(inner, ast.Name):
                        scope.bindings[inner.id].append(None)
            elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name):
                scope.bindings[node.optional_vars.id].append(None)
        return scope

    def value(self, node: ast.expr | None, depth: int = 0) -> Any:
        """``node``'s value on Windows where a platform guard decides it, else UNKNOWN."""
        if node is None or depth > 12:
            return UNKNOWN

        def sub(child: ast.expr | None) -> Any:
            return self.value(child, depth + 1)

        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            items = [sub(item) for item in node.elts]
            return UNKNOWN if any(item is UNKNOWN for item in items) else tuple(items)
        if isinstance(node, ast.Name):
            if node.id == "TYPE_CHECKING":
                return False
            scope: _Scope | None = self.scope
            while scope is not None:
                if node.id in scope.bindings:
                    bound = scope.bindings[node.id]
                    return sub(bound[0]) if len(bound) == 1 else UNKNOWN
                scope = scope.parent
            return HELPERS.get(node.id, UNKNOWN)
        if isinstance(node, ast.Attribute):
            owner = self._module(node.value)
            # Windows implements ``dir_fd`` for nothing, so its support set is empty.
            known = {
                ("sys", "platform"): "win32",
                ("os", "name"): "nt",
                ("os", "supports_dir_fd"): (),
            }
            if owner is not None and (owner, node.attr) in known:
                return known[owner, node.attr]
            return HELPERS.get(node.attr, UNKNOWN) if owner is None else UNKNOWN
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = sub(node.operand)
            return UNKNOWN if inner is UNKNOWN else not inner
        if isinstance(node, ast.BoolOp):
            stop = isinstance(node.op, ast.Or)
            result: Any = not stop
            for item in node.values:
                part = sub(item)
                if part is UNKNOWN:
                    result = UNKNOWN
                elif bool(part) is stop:
                    return part
                elif result is not UNKNOWN:
                    result = part
            return result
        if isinstance(node, ast.IfExp):
            test = sub(node.test)
            return UNKNOWN if test is UNKNOWN else sub(node.body if test else node.orelse)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = sub(node.left), sub(node.comparators[0])
            if right == () and isinstance(node.ops[0], (ast.In, ast.NotIn)):
                return isinstance(node.ops[0], ast.NotIn)
            if left is UNKNOWN or right is UNKNOWN:
                return UNKNOWN
            op = node.ops[0]
            if isinstance(op, (ast.Eq, ast.Is)):
                return left == right
            if isinstance(op, (ast.NotEq, ast.IsNot)):
                return left != right
            if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, (tuple, str)):
                return (left in right) is isinstance(op, ast.In)
            return UNKNOWN
        if isinstance(node, ast.Call):
            return self._call_value(node, sub)
        return UNKNOWN

    def _call_value(self, node: ast.Call, sub: Any) -> Any:
        func, args = node.func, node.args
        if isinstance(func, ast.Name):
            if func.id in ("hasattr", "getattr") and len(args) >= 2:
                module, name = self._module(args[0]), sub(args[1])
                if module is None or not isinstance(name, str):
                    return UNKNOWN
                if func.id == "hasattr":
                    return False if self.surface.lacks(module, name) else UNKNOWN
                if self.surface.lacks(module, name) and len(args) == 3:
                    return sub(args[2])
                return UNKNOWN
            if func.id == "bool" and len(args) == 1:
                inner = sub(args[0])
                return UNKNOWN if inner is UNKNOWN else bool(inner)
            if func.id in ("frozenset", "set", "tuple") and len(args) == 1:
                return sub(args[0])
            return UNKNOWN if args else HELPERS.get(f"{func.id}()", UNKNOWN)
        if isinstance(func, ast.Attribute):
            if self._module(func.value) == "platform" and func.attr == "system":
                return "Windows"
            text = sub(func.value)
            if isinstance(text, str) and func.attr in ("startswith", "lower", "casefold"):
                values = [sub(arg) for arg in args]
                if not any(value is UNKNOWN for value in values):
                    return getattr(text, func.attr)(*values)
            return UNKNOWN if args else HELPERS.get(f"{func.attr}()", UNKNOWN)
        return UNKNOWN

    def _module(self, node: ast.AST) -> str | None:
        return self.modules.get(node.id) if isinstance(node, ast.Name) else None

    # -- control flow ---------------------------------------------------------

    def block(self, body: Iterable[ast.stmt]) -> bool:
        """Visit statements Windows reaches; ``False`` when it cannot run past them."""
        return all(self.statement(node) for node in body)

    def statement(self, node: ast.stmt) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self._definition(node)
            return True
        if isinstance(node, ast.If):
            self.expression(node.test)
            test = self.value(node.test)
            if test is UNKNOWN:
                through = [self.block(node.body), self.block(node.orelse)]
                return any(through)
            return self.block(node.body if test else node.orelse)
        if isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            head = node.test if isinstance(node, ast.While) else node.iter
            self.expression(head)
            if not (isinstance(node, ast.While) and self.value(node.test) in (False, None)):
                self.block(node.body)
            self.block(node.orelse)
            return True
        if isinstance(node, (ast.With, ast.AsyncWith)):
            suppressed = False
            for item in node.items:
                self.expression(item.context_expr)
                call = item.context_expr
                if isinstance(call, ast.Call) and ast.unparse(call.func).endswith("suppress"):
                    suppressed |= any(self._names_missing(arg) for arg in call.args)
            self.caught.append(suppressed)
            through = self.block(node.body)
            self.caught.pop()
            return through or suppressed
        if isinstance(node, (ast.Try, ast.TryStar)):
            return self._try(node)
        if isinstance(node, ast.Match):
            self.expression(node.subject)
            for case in node.cases:
                self.block(case.body)
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._import(node)
            return True
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expression(child)
        if isinstance(node, ast.Assert):
            return self.value(node.test) in (UNKNOWN, True)
        return not isinstance(node, (ast.Return, ast.Raise, ast.Continue, ast.Break))

    def _try(self, node: ast.Try | ast.TryStar) -> bool:
        guarded = any(
            handler.type is not None and self._names_missing(handler.type)
            for handler in node.handlers
        )
        self.caught.append(guarded)
        # A body whose own import cannot succeed there always lands in a handler, so
        # ``except ImportError: return`` makes what follows unreachable.
        raises = guarded and any(self._import_fails(item) for item in node.body)
        through = self.block(node.body) and not raises
        self.caught.pop()
        if through:
            through = self.block(node.orelse)
        landed = [self.block(handler.body) for handler in node.handlers]
        finished = self.block(node.finalbody)
        return finished and (through or any(landed))

    def _import_fails(self, node: ast.stmt) -> bool:
        if isinstance(node, ast.Import):
            return any(alias.name in self.surface.modules for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            module = node.module
            return any(self.surface.lacks(module, alias.name) for alias in node.names)
        return False

    @staticmethod
    def _names_missing(node: ast.expr) -> bool:
        items = node.elts if isinstance(node, ast.Tuple) else [node]
        return any(ast.unparse(item).rpartition(".")[2] in _MISSING_ERRORS for item in items)

    def _definition(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.expression(decorator)
        outer = self.scope, self.caught
        # Handlers and guards around a ``def`` do not surround its later calls.
        self.caught = [False]
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                self.expression(base)
        else:
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    self.expression(default)
            self.scope = self._scope(self.scope, node.body, node.args)
        self.block(node.body)
        self.scope, self.caught = outer

    # -- expressions ----------------------------------------------------------

    def expression(self, node: ast.AST) -> None:
        if isinstance(node, ast.BoolOp):
            for item in node.values:
                self.expression(item)
                part = self.value(item)
                if part is not UNKNOWN and bool(part) is isinstance(node.op, ast.Or):
                    return  # short-circuited: Windows never evaluates the rest
            return
        if isinstance(node, ast.IfExp):
            self.expression(node.test)
            test = self.value(node.test)
            if test is UNKNOWN or test:
                self.expression(node.body)
            if test is UNKNOWN or not test:
                self.expression(node.orelse)
            return
        if isinstance(node, ast.Attribute):
            module = self._module(node.value)
            if module is not None and module not in self.surface.modules:
                if self.surface.lacks(module, node.attr):
                    self._use(node, f"{module}.{node.attr}")
            elif module is None and node.attr in self.surface.stat_fields:
                self._use(node, f".{node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            # Two-argument getattr raises exactly like the plain attribute.
            if node.func.id == "getattr" and len(node.args) == 2:
                module, name = self._module(node.args[0]), self.value(node.args[1])
                if module and isinstance(name, str) and self.surface.lacks(module, name):
                    self._use(node, f"{module}.{name}")
        for child in ast.iter_child_nodes(node):
            self.expression(child)

    def _import(self, node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in self.surface.modules:
                    self._use(node, f"import {alias.name}")
        elif node.module and not node.level:
            for alias in node.names:
                if node.module in self.surface.modules:
                    self._use(node, f"import {node.module}")
                    break
                if self.surface.lacks(node.module, alias.name):
                    self._use(node, f"{node.module}.{alias.name}")

    def _use(self, node: ast.expr | ast.stmt, name: str) -> None:
        if not any(self.caught):
            self.file.uses.append(Use(self.file.path, node.lineno, name))


class _Filter:
    """Whether a piece of source spells a missing name at all.

    Deliberately loose (it cannot see a guard, or that ``os`` is a local variable); it
    only decides what is worth parsing.
    """

    def __init__(self, surface: Surface) -> None:
        self.surface = surface
        self.names = {name for group in surface.attributes.values() for name in group}
        self.owners = {part for name in surface.attributes for part in name.split(".")}
        self.owned = self._owned(self.owners)
        # Each starts with literal text, which ``re`` finds much faster than a class.
        self.renamed = re.compile(r"import ([\w.]+) as (\w+)")
        self.imported = re.compile(r"(?:import|from) +([\w.]+)")
        self.picked = re.compile(r"from ([\w.]+) import +(\([^)]*\)|[^\n]*)")
        self.fetched = re.compile(r"getattr\(\w+, *[\"'](\w+)[\"']\)")
        self.field = re.compile(r"\.(st_\w+)")

    @staticmethod
    def _owned(owners: set[str]) -> re.Pattern[str]:
        return re.compile(rf"\b(?:{'|'.join(sorted(owners))})\.(\w+)")

    def for_file(self, text: str) -> Callable[[str], bool]:
        """The test for ``text`` and its parts, knowing the names it gives modules."""
        renamed = {alias for module, alias in self.renamed.findall(text) if module in self.owners}
        owned = self._owned(self.owners | renamed) if renamed else self.owned

        def spells(part: str) -> bool:
            return not (
                self.names.isdisjoint(owned.findall(part))
                and self.surface.modules.isdisjoint(self.imported.findall(part))
                and self.surface.stat_fields.isdisjoint(self.field.findall(part))
                and self.names.isdisjoint(self.fetched.findall(part))
                and not any(
                    not self.names.isdisjoint(re.findall(r"\w+", names))
                    for module, names in self.picked.findall(part)
                    if module in self.surface.attributes
                )
            )

        return spells


#: A function or method with its decorators: a header, then everything indented deeper.
_FUNCTION = re.compile(
    r"^((?: {4})?)(?:@[^\n]*\n(?:\1[ )\]}#][^\n]*\n)*\1)*(?:async )?def [^\n]*\n"
    r"(?:\1[ )\]}][^\n]*\n|\n)*",
    re.MULTILINE,
)


def _parse(text: str, spells: Callable[[str], bool]) -> ast.Module:
    """``text`` as a tree, with functions that spell no missing name left out.

    A few modules are megabytes long and mention one missing name. Parsing them whole
    was most of this check's time and nearly all of its memory. Lines keep their
    numbers. A cut in the wrong place does not parse, and then the whole file is read.
    """

    def keep(match: re.Match[str]) -> str:
        chunk = match[0]
        quotes = chunk.count('"""') % 2 or chunk.count("'''") % 2
        if quotes or spells(chunk):  # an odd quote: the text at the margin is a string
            return chunk
        return match[1] + "pass" + "\n" * chunk.count("\n")

    try:
        return ast.parse(_FUNCTION.sub(keep, text))
    except SyntaxError:
        return ast.parse(text)


def scan(surface: Surface | None = None) -> list[Use]:
    """Every use of a name Windows lacks that Windows can reach, in path order.

    One file at a time, each dropped before the next: the package is ~90 MB of source.
    """
    surface = surface or windows_surface()
    wanted = _Filter(surface)
    uses: list[Use] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        spells = wanted.for_file(text)
        if spells(text):
            file = _File(path.relative_to(PACKAGE.parent).as_posix(), _parse(text, spells))
            _Walker(file, surface).block(file.tree.body)
            uses.extend(file.uses)
    return sorted(uses, key=lambda use: (use.path, use.line, use.name))


def main() -> int:
    uses = scan()
    for use in uses:
        print(f"{use.path}:{use.line}: {use.name}")
    print(f"{len(uses)} unguarded use(s) of names Windows does not have", file=sys.stderr)
    return 1 if uses else 0


if __name__ == "__main__":
    raise SystemExit(main())
