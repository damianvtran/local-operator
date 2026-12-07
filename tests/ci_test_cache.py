"""Pytest plugin that records per-test-file repo dependencies for safe test caching.

WHY THIS EXISTS
---------------
Running the entire 2,700-file unit suite on every branch or 6-hourly main batch
re-executes hundreds of pure in-process Python test files whose inputs did not
change at all. A pure static import graph cannot narrow this repository safely
because lazy function-local imports connect ~90% of files into one giant
strongly-connected component (`scripts/ci_scope.py` documents this).

Instead, this plugin observes what each test file ACTUALLY executes and reads at
runtime using Python 3.12+'s PEP 669 ``sys.monitoring`` (near-zero overhead via
``PY_START`` + ``DISABLE`` + one ``restart_events()`` per test file),
``builtins.__import__`` / ``importlib.import_module`` (catching cached
``sys.modules`` imports, ancestor packages, PEP 562 lazy attributes, and
cold-import side effects), ``pytest_fixture_setup`` (capturing shared
``session``/``package`` fixture dependencies), and ``sys.addaudithook``
(catching repo file ``open`` calls, repo directory scans via
``os.scandir``/``os.listdir``, repo-tree mutations, and any subprocess/fork/exec
escape).

FAIL-CLOSED CONTRACT
--------------------
* Completely INERT unless ``LOP_TEST_CACHE_RECORD_DIR`` is set to a directory.
* Any file that spawns a subprocess (``subprocess.Popen``, ``os.system``,
  ``os.posix_spawn``, ``os.exec``, ``os.fork``), mutates files/dirs inside the
  repository tree (write ``open``, ``os.mkdir``, ``os.remove``, ``os.rmdir``,
  ``os.rename``, ``shutil.rmtree``, ``os.chmod``, ``os.symlink``, ``os.link``,
  ``os.truncate``), has deselected items (``--deselect``, ``-k``, custom
  ``-m``), was invoked with a node selector (``path.py::test``), or fails/errors
  in collection or any test phase is marked ``tainted`` / failed and NEVER
  cached (failures actively evict stale entries).
* Compatible with ``pytest-xdist`` (including ``--dist worksteal``, where items
  from one file can run across multiple workers): the controller process emits
  ONLY a failures/metadata fragment (``is_controller=True``) — NEVER
  ``passed_nodes`` or ``duration_s`` — so a crashed worker can never produce a
  false green and durations are never double-counted.
* Compatible with ``coverage.py`` ``core = "sysmon"`` (``COVERAGE_ID == 1``):
  picks a free ``sys.monitoring`` tool slot from ``(4, 3, 2)``.
"""

from __future__ import annotations

import builtins
import functools
import importlib
import json
import os
import sys
import types
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

import pytest

RECORD_DIR_ENV = "LOP_TEST_CACHE_RECORD_DIR"
REPO_ROOT_ENV = "LOP_TEST_CACHE_REPO_ROOT"

_SPAWN_AUDIT_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.exec",
        "os.fork",
    }
)
_DIR_AUDIT_EVENTS = frozenset({"os.scandir", "os.listdir"})
# Single-path mutation events mapped to the index of their optional `dir_fd`
# argument in Python's `sys.audit` tuple (None when the event has no dir_fd).
_SINGLE_PATH_MUTATION_DIR_FD_INDEX: dict[str, int | None] = {
    "os.remove": 1,
    "os.rmdir": 1,
    "shutil.rmtree": 1,
    "os.mkdir": 2,
    "os.chmod": 2,
    "os.truncate": None,
}
_DUAL_PATH_MUTATION_EVENTS = frozenset({"os.rename", "os.link"})
_INTERESTING_AUDIT_EVENTS = frozenset(
    {
        "open",
        "os.symlink",
        *_SPAWN_AUDIT_EVENTS,
        *_DIR_AUDIT_EVENTS,
        *_SINGLE_PATH_MUTATION_DIR_FD_INDEX,
        *_DUAL_PATH_MUTATION_EVENTS,
    }
)
_UNSET: Any = object()
_EMPTY_STR_SET: frozenset[str] = frozenset()
_IGNORED_PREFIXES = (
    ".git/",
    ".venv/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".worktrees/",
    "__pycache__/",
    "build/",
    "dist/",
    "htmlcov/",
)
_IGNORED_DIR_PARTS = frozenset({".git", ".venv", ".pytest_cache", ".mypy_cache", "__pycache__"})
_IGNORED_NAMES = frozenset({".coverage", "shard_tests.txt", "e2e_tests.txt"})
_WRITE_FLAGS = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_CREAT", 0)
    | getattr(os, "O_TRUNC", 0)
    | getattr(os, "O_APPEND", 0)
)

# Module-level singleton active recorder so the process-global sys.addaudithook
# (which Python does not allow unregistering) can safely detach between sessions
# or when the plugin is loaded in tests.
_ACTIVE_RECORDER: "_DependencyRecorder | None" = None
_AUDIT_HOOK_INSTALLED = False
_THIS_FILE = __file__
_IMPORTLIB_EXTERNAL_FILENAME = "<frozen importlib._bootstrap_external>"


@contextmanager
def suspend_recording() -> Iterator[None]:
    """Pause passive dependency recording during ambient cross-test resets.

    Global ``autouse`` fixtures that only reset process-wide state when a module
    is already present in ``sys.modules`` (from an earlier test collected or run
    in the same xdist worker) must not stamp that module onto unrelated tests.
    Subprocess/repo-write taint checks remain active while suspended, and
    ``PY_START`` returns ``None`` (never ``DISABLE``) so a subsequent real call
    inside the test body still records the module.
    """
    rec = _ACTIVE_RECORDER
    if rec is None:
        yield
        return
    rec._suspend_depth += 1
    try:
        yield
    finally:
        rec._suspend_depth -= 1


def _is_importlib_filefinder_fill_cache() -> bool:
    """Return True iff the immediate external caller is ``FileFinder._fill_cache``."""
    try:
        frame: Any = sys._getframe(1)
    except (AttributeError, ValueError):
        return False
    while frame is not None and frame.f_code.co_filename == _THIS_FILE:
        frame = frame.f_back
    if frame is None:
        return False
    code = frame.f_code
    return code.co_filename == _IMPORTLIB_EXTERNAL_FILENAME and code.co_name == "_fill_cache"


def _global_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in _INTERESTING_AUDIT_EVENTS:
        return
    rec = _ACTIVE_RECORDER
    if rec is not None:
        rec.on_audit(event, args)


def _decode_audit_path(raw: Any) -> str | None:
    if isinstance(raw, os.PathLike):
        try:
            raw = os.fspath(raw)
        except Exception:
            return None
    if isinstance(raw, bytes):
        try:
            raw = os.fsdecode(raw)
        except Exception:
            return None
    if isinstance(raw, str):
        return raw
    return None


def _resolve_fd_path(fd: int) -> str | None:
    """Resolve an open file/directory descriptor to an absolute path, or None."""
    if fd < 0:
        return None
    f_getpath = getattr(fcntl, "F_GETPATH", None) if fcntl is not None else None
    if fcntl is not None and isinstance(f_getpath, int):
        try:
            # Python's fcntl.fcntl enforces a 1024-byte buffer cap (= MAXPATHLEN on macOS).
            buf = fcntl.fcntl(fd, f_getpath, b"\x00" * 1024)
            raw = buf.split(b"\x00", 1)[0]
            if raw:
                return os.fsdecode(raw)
        except (OSError, ValueError):
            return None
    if sys.platform.startswith("linux"):
        try:
            return os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return None
    return None


def _normalize_repo_rel(
    raw: str,
    raw_root: str,
    real_root: str,
    raw_prefix: str,
    real_prefix: str,
) -> str | None:
    """Return POSIX relative path inside repo (`.` for repo root), or None."""
    norm = os.path.normpath(raw)
    if norm == real_root or norm == raw_root:
        return "."
    if norm.startswith(real_prefix):
        rel = norm[len(real_prefix) :]
    elif norm.startswith(raw_prefix):
        rel = norm[len(raw_prefix) :]
    else:
        return None
    rel = rel.replace("\\", "/").lstrip("/")
    if not rel:
        return "."
    if rel in _IGNORED_NAMES or rel.startswith(_IGNORED_PREFIXES):
        return None
    parts = rel.split("/")
    if any(part in _IGNORED_DIR_PARTS for part in parts):
        return None
    if (
        rel.endswith(".pyc")
        or ".pyc." in parts[-1]
        or rel.startswith("junit-")
        or rel.startswith(".coverage.")
        or rel.startswith("__editable__.")
    ):
        return None
    return rel


def _is_write_open(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
        return True
    if isinstance(flags, int) and flags != 0 and (flags & _WRITE_FLAGS) != 0:
        return True
    return False


def _candidate_tool_id() -> int | None:
    mon = getattr(sys, "monitoring", None)
    if mon is None:
        return None
    for tid in (4, 3, 2):
        try:
            if mon.get_tool(tid) is None:
                mon.use_tool_id(tid, "lop_test_cache")
                return tid
        except ValueError:
            continue
    return None


class _FileRecord:
    __slots__ = (
        "py_files",
        "pep562_roots",
        "pep562_attrs",
        "data_files",
        "dir_deps",
        "tainted",
        "taint_reasons",
        "passed_nodes",
        "skipped_nodes",
        "failed_nodes",
        "duration_s",
    )

    def __init__(self) -> None:
        self.py_files: set[str] = set()
        # Modules directly bound as module objects (e.g. `import pkg`,
        # `from pkg import *`, `importlib.import_module('pkg')`) whose PEP 562
        # `__getattr__` exports must all be conservatively expanded.
        self.pep562_roots: set[str] = set()
        # Specific `mod_rel::attr` non-module attributes imported via `from mod import attr`.
        self.pep562_attrs: set[str] = set()
        self.data_files: set[str] = set()
        self.dir_deps: set[str] = set()
        self.tainted: bool = False
        self.taint_reasons: set[str] = set()
        self.passed_nodes: set[str] = set()
        self.skipped_nodes: set[str] = set()
        self.failed_nodes: set[str] = set()
        self.duration_s: float = 0.0

    def taint(self, reason: str) -> None:
        self.tainted = True
        self.taint_reasons.add(reason)


class _ImportFrame:
    __slots__ = ("data_files", "dir_deps", "child_py_files", "import_fill_dirs")

    def __init__(self) -> None:
        self.data_files: set[str] = set()
        self.dir_deps: set[str] = set()
        # Modules already finalized by nested child import frames so an outer
        # frame never splashes sibling reads onto unrelated inner leaf modules.
        self.child_py_files: set[str] = set()
        # Repo directories probed solely by CPython `FileFinder._fill_cache`;
        # flushed into `dir_deps` only if the import fails or resolves outside
        # the repo (or to a PEP 420 namespace package without `__file__`).
        self.import_fill_dirs: set[str] = set()


class _SharedFixtureDeps:
    __slots__ = (
        "py_files",
        "pep562_roots",
        "pep562_attrs",
        "data_files",
        "dir_deps",
        "taint_reasons",
    )

    def __init__(self) -> None:
        self.py_files: set[str] = set()
        self.pep562_roots: set[str] = set()
        self.pep562_attrs: set[str] = set()
        self.data_files: set[str] = set()
        self.dir_deps: set[str] = set()
        self.taint_reasons: set[str] = set()


class _DependencyRecorder:
    """Per-session recorder installed when ``LOP_TEST_CACHE_RECORD_DIR`` is set."""

    def __init__(
        self,
        repo_root: Path,
        record_dir: Path,
        worker_id: str,
        *,
        is_controller: bool = False,
    ) -> None:
        self.repo_root = repo_root
        self.raw_root = os.path.normpath(os.path.abspath(str(repo_root)))
        self.real_root = os.path.normpath(os.path.realpath(self.raw_root))
        self.raw_prefix = self.raw_root.rstrip(os.sep) + os.sep
        self.real_prefix = self.real_root.rstrip(os.sep) + os.sep
        self.record_dir = record_dir
        self.worker_id = worker_id
        self.is_controller = is_controller

        self.records: dict[str, _FileRecord] = {}
        self.collected_counts: dict[str, int] = defaultdict(int)
        self.deselected_files: set[str] = set()
        self.partial_files: set[str] = set()
        self.global_taint_reason: str | None = None

        # Cold-import side-effect attribution: maps a repo `.py` file to any
        # repo non-.py files/dirs opened while that module was imported for the
        # first time in this worker, so later test files reusing the cached
        # module from `sys.modules` still inherit its import-time data deps.
        self._module_import_data: dict[str, set[str]] = defaultdict(set)
        self._module_import_dirs: dict[str, set[str]] = defaultdict(set)
        # PEP 562 / lazy attribute imports: maps `(mod_rel, attr)` to repo `.py`
        # files resolved when `from mod import attr` first ran.
        self._module_attr_deps: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._import_stack: list[_ImportFrame] = []

        # Shared session/package-scoped repo fixture dependency tracking.
        self._shared_fixture_deps: dict[tuple[str, str, str], _SharedFixtureDeps] = {}
        self._fixture_stack: list[_SharedFixtureDeps] = []

        self._current_file: str | None = None
        self._last_monitored_file: str | None = None
        self._events_active: bool = False
        self._in_audit: bool = False
        self._in_import_hook: bool = False
        self._suspend_depth: int = 0

        # Performance caches (cleared on file switch where per-file):
        # `_path_cache` memoizes pure path->repo-rel normalization (capped for bounded RAM).
        # `_cur_recorded_imports` memoizes warm imports already attributed to `_current_file`
        # so tight-loop function-local imports (called 100k+ times per shard) cost one dict
        # lookup instead of copying `sys.modules`.
        self._path_cache: dict[str, str | None] = {}
        self._cur_recorded_imports: dict[tuple[Any, ...], Any] = {}
        self._cur_py_files: set[str] | None = None

        self._tool_id: int | None = None
        self._orig_builtin_import: Any = None
        self._orig_import_module: Any = None
        self._installed: bool = False

    def _rec(self, rel: str) -> _FileRecord:
        rec = self.records.get(rel)
        if rec is None:
            rec = _FileRecord()
            self.records[rel] = rec
        return rec

    def _normalize(self, abs_or_norm: str) -> str | None:
        cached = self._path_cache.get(abs_or_norm, _UNSET)
        if cached is not _UNSET:
            return cached
        res = _normalize_repo_rel(
            abs_or_norm,
            self.raw_root,
            self.real_root,
            self.raw_prefix,
            self.real_prefix,
        )
        if len(self._path_cache) < 32768 and (res is not None or abs_or_norm.endswith(".py")):
            self._path_cache[abs_or_norm] = res
        return res

    def repo_rel_path(self, path: str | os.PathLike[str]) -> str | None:
        """Resolve a pytest/repo-root-relative path (immune to ``monkeypatch.chdir``)."""
        raw = os.fspath(path)
        if not os.path.isabs(raw):
            raw = os.path.join(self.raw_root, raw)
        return self._normalize(raw)

    def cwd_rel_path(self, path: str | os.PathLike[str]) -> str | None:
        """Resolve an OS/audit path relative to current working directory."""
        raw = os.fspath(path)
        if not os.path.isabs(raw):
            raw = os.path.abspath(raw)
        return self._normalize(raw)

    def _resolve_module_file(self, mod: Any) -> str | None:
        path = getattr(mod, "__file__", None)
        if not isinstance(path, str) or not path:
            return None
        return self._normalize(path)

    def _record_py_dep(self, cur: str, rel: str) -> None:
        self._rec(cur).py_files.add(rel)
        for frame in self._fixture_stack:
            frame.py_files.add(rel)

    def _record_pep562_root(self, cur: str, rel: str) -> None:
        self._rec(cur).pep562_roots.add(rel)
        for frame in self._fixture_stack:
            frame.pep562_roots.add(rel)

    def _record_pep562_attr(self, cur: str, mod_rel: str, attr: str) -> None:
        token = f"{mod_rel}::{attr}"
        self._rec(cur).pep562_attrs.add(token)
        for frame in self._fixture_stack:
            frame.pep562_attrs.add(token)

    def _record_data_dep(self, cur: str, rel: str) -> None:
        self._rec(cur).data_files.add(rel)
        if self._import_stack:
            self._import_stack[-1].data_files.add(rel)
        for frame in self._fixture_stack:
            frame.data_files.add(rel)

    def _record_dir_dep(self, cur: str, rel: str) -> None:
        self._rec(cur).dir_deps.add(rel)
        if self._import_stack:
            self._import_stack[-1].dir_deps.add(rel)
        for frame in self._fixture_stack:
            frame.dir_deps.add(rel)

    def _record_taint(self, cur: str, reason: str) -> None:
        self._rec(cur).taint(reason)
        for frame in self._fixture_stack:
            frame.taint_reasons.add(reason)

    def _restart_monitoring(self) -> None:
        if self._tool_id is not None:
            try:
                sys.monitoring.restart_events()
            except Exception:
                pass

    def install(self) -> None:
        global _ACTIVE_RECORDER, _AUDIT_HOOK_INSTALLED
        if self._installed or self.is_controller:
            return
        self._tool_id = _candidate_tool_id()
        if self._tool_id is None:
            self.global_taint_reason = "sys_monitoring_unavailable"
        else:
            mon = sys.monitoring
            mon.register_callback(self._tool_id, mon.events.PY_START, self._on_py_start)
            # Keep PY_START disarmed until a test file becomes active so inter-test
            # pytest/xdist/pluggy hooks pay zero monitoring callback overhead.
            mon.set_events(self._tool_id, 0)
            self._events_active = False

        self._orig_builtin_import = builtins.__import__
        self._orig_import_module = importlib.import_module
        builtins.__import__ = self._wrap_builtin_import(self._orig_builtin_import)
        importlib.import_module = self._wrap_import_module(self._orig_import_module)

        _ACTIVE_RECORDER = self
        if not _AUDIT_HOOK_INSTALLED:
            sys.addaudithook(_global_audit_hook)
            _AUDIT_HOOK_INSTALLED = True
        self._installed = True

    def uninstall(self) -> None:
        global _ACTIVE_RECORDER
        if not self._installed:
            return
        self._current_file = None
        self._cur_py_files = None
        self._cur_recorded_imports.clear()
        self._events_active = False
        self._suspend_depth = 0
        if _ACTIVE_RECORDER is self:
            _ACTIVE_RECORDER = None
        if self._tool_id is not None:
            mon = sys.monitoring
            try:
                mon.set_events(self._tool_id, 0)
                mon.register_callback(self._tool_id, mon.events.PY_START, None)
                mon.free_tool_id(self._tool_id)
            except Exception:
                pass
            self._tool_id = None
        if self._orig_builtin_import is not None:
            builtins.__import__ = self._orig_builtin_import
            self._orig_builtin_import = None
        if self._orig_import_module is not None:
            importlib.import_module = self._orig_import_module
            self._orig_import_module = None
        self._installed = False

    def set_current_file(self, rel: str | None) -> None:
        self._current_file = rel
        if rel is None:
            self._cur_py_files = None
            if self._tool_id is not None and self._events_active:
                try:
                    sys.monitoring.set_events(self._tool_id, 0)
                except Exception:
                    pass
                self._events_active = False
            return
        self._cur_py_files = self._rec(rel).py_files
        file_changed = rel != self._last_monitored_file
        if file_changed:
            self._cur_recorded_imports.clear()
            self._last_monitored_file = rel
        if self._tool_id is not None:
            if not self._events_active:
                try:
                    sys.monitoring.set_events(self._tool_id, sys.monitoring.events.PY_START)
                    self._events_active = True
                except Exception:
                    pass
            if file_changed:
                self._restart_monitoring()

    def _on_py_start(self, code: Any, _offset: int) -> Any:
        cur = self._current_file
        if cur is None or self._suspend_depth > 0:
            # Never return DISABLE while suspended so a real call later in the
            # same test still fires PY_START and records the file.
            return None
        fn = code.co_filename
        if isinstance(fn, str) and fn.endswith(".py"):
            rel = self._path_cache.get(fn, _UNSET)
            if rel is _UNSET:
                rel = self._normalize(fn)
            if rel is not None:
                py_files = self._cur_py_files
                if py_files is not None:
                    py_files.add(rel)
                else:
                    self._rec(cur).py_files.add(rel)
                if self._fixture_stack:
                    for frame in self._fixture_stack:
                        frame.py_files.add(rel)
        return sys.monitoring.DISABLE

    def _bubble_module_import_reads(self, mrel: str) -> None:
        """Bubble previously recorded cold-import reads into an enclosing import frame."""
        if not self._import_stack:
            return
        parent = self._import_stack[-1]
        if mrel in self._module_import_data:
            parent.data_files |= self._module_import_data[mrel]
        if mrel in self._module_import_dirs:
            parent.dir_deps |= self._module_import_dirs[mrel]

    def _record_module_and_ancestors(
        self,
        mod: Any,
        cur: str,
        *,
        mark_root: bool = False,
        mark_ancestors_root: bool = False,
    ) -> str | None:
        rel = self._resolve_module_file(mod)
        if rel is not None and rel.endswith(".py"):
            self._record_py_dep(cur, rel)
            if mark_root:
                self._record_pep562_root(cur, rel)
            self._bubble_module_import_reads(rel)
        mod_name = getattr(mod, "__name__", None)
        if isinstance(mod_name, str) and "." in mod_name:
            parts = mod_name.split(".")
            for k in range(1, len(parts)):
                parent = sys.modules.get(".".join(parts[:k]))
                if parent is not None:
                    prel = self._resolve_module_file(parent)
                    if prel is not None and prel.endswith(".py"):
                        self._record_py_dep(cur, prel)
                        if mark_ancestors_root:
                            self._record_pep562_root(cur, prel)
                        self._bubble_module_import_reads(prel)
        return rel

    def _record_loaded_module(
        self,
        mod: Any,
        fromlist: Any,
        cur: str | None,
        new_py_files: set[str] | frozenset[str],
        *,
        mark_ancestors_when_bare: bool = True,
    ) -> None:
        if cur is None or mod is None:
            return
        bare_import = not fromlist
        is_seq_fromlist = isinstance(fromlist, (tuple, list))
        mod_rel = self._record_module_and_ancestors(
            mod,
            cur,
            mark_root=bare_import or not is_seq_fromlist,
            mark_ancestors_root=bare_import and mark_ancestors_when_bare,
        )
        if fromlist and is_seq_fromlist:
            for attr in fromlist:
                if not isinstance(attr, str) or attr == "*":
                    if mod_rel is not None and mod_rel.endswith(".py"):
                        self._record_pep562_root(cur, mod_rel)
                    continue
                if mod_rel is not None and new_py_files:
                    self._module_attr_deps[(mod_rel, attr)] |= new_py_files
                sub = getattr(mod, attr, None)
                is_sub_module = isinstance(sub, types.ModuleType)
                sub_rel = self._record_module_and_ancestors(sub, cur, mark_root=is_sub_module)
                if sub_rel is not None and sub_rel.endswith(".py") and mod_rel is not None:
                    self._module_attr_deps[(mod_rel, attr)].add(sub_rel)
                elif mod_rel is not None and mod_rel.endswith(".py"):
                    # Non-module attribute (constant, class, function, or PEP 562
                    # cached export): let `test_cache.py` resolve just this name.
                    self._record_pep562_attr(cur, mod_rel, attr)
                # Catch imported classes/functions/objects whose defining module
                # lives in the repo (e.g., PEP 562 re-exports or re-exported helpers).
                def_mod_name = getattr(sub, "__module__", None)
                if isinstance(def_mod_name, str) and def_mod_name in sys.modules:
                    def_rel = self._record_module_and_ancestors(sys.modules[def_mod_name], cur)
                    if def_rel is not None and def_rel.endswith(".py") and mod_rel is not None:
                        self._module_attr_deps[(mod_rel, attr)].add(def_rel)
                if mod_rel is not None:
                    for extra in self._module_attr_deps.get((mod_rel, attr), ()):
                        self._record_py_dep(cur, extra)

    def _record_failed_import_parent_dir(
        self, frame: _ImportFrame, name: Any, globals_dict: Any, level: Any
    ) -> None:
        """Record an already-warm repo parent package dir when an import fails.

        CPython's ``FileFinder._fill_cache()`` calls ``os.listdir`` only once
        per interpreter, so a negative ``try: import pkg.opt except ImportError``
        after an earlier test warmed ``pkg``'s finder would otherwise emit no
        audit event; recording ``pkg``'s directory closes that gap fail-closed.
        """
        if not isinstance(name, str):
            return
        full = ""
        if isinstance(level, int) and not isinstance(level, bool) and level > 0:
            pkg = globals_dict.get("__package__") if isinstance(globals_dict, dict) else None
            if isinstance(pkg, str) and pkg:
                parts = pkg.split(".")
                up = level - 1
                if up < len(parts):
                    base = ".".join(parts[:-up]) if up > 0 else pkg
                    full = f"{base}.{name}" if name else base
        else:
            full = name
        if not full:
            return
        candidates = [full]
        parts = full.split(".")
        for k in range(len(parts) - 1, 0, -1):
            candidates.append(".".join(parts[:k]))
        for cand in candidates:
            parent_mod = sys.modules.get(cand)
            if parent_mod is None:
                continue
            prel = self._resolve_module_file(parent_mod)
            if prel is not None and prel.endswith("/__init__.py"):
                pdir = prel[: -len("/__init__.py")]
                if pdir:
                    frame.import_fill_dirs.add(pdir)
                return
            mod_path = getattr(parent_mod, "__path__", None)
            if mod_path is not None:
                for entry in mod_path:
                    drel = (
                        self._normalize(os.fspath(entry))
                        if isinstance(entry, (str, os.PathLike))
                        else None
                    )
                    if drel is not None:
                        frame.import_fill_dirs.add(drel)
                return

    def _has_untracked_namespace_attr(self, mod: Any, fromlist: Any) -> bool:
        if not fromlist or not isinstance(fromlist, (tuple, list)):
            return False
        for attr in fromlist:
            if isinstance(attr, str) and attr != "*":
                sub = getattr(mod, attr, None)
                if isinstance(sub, types.ModuleType) and self._resolve_module_file(sub) is None:
                    return True
        return False

    def _finalize_import_frame(
        self,
        frame: _ImportFrame,
        before_mods: set[str],
        cur: str | None,
        *,
        flush_fill_dirs: bool = False,
    ) -> set[str]:
        if flush_fill_dirs and frame.import_fill_dirs:
            frame.dir_deps |= frame.import_fill_dirs
            if cur is not None:
                for drel in frame.import_fill_dirs:
                    self._record_dir_dep(cur, drel)
        new_py_files: set[str] = set()
        for mod_name in set(sys.modules) - before_mods:
            loaded = sys.modules.get(mod_name)
            if loaded is None:
                continue
            mrel = self._resolve_module_file(loaded)
            if mrel is not None and mrel.endswith(".py"):
                new_py_files.add(mrel)
                if cur is not None:
                    self._record_py_dep(cur, mrel)
        # Attribute frame-level reads only to modules finalized directly by THIS
        # frame (`new_py_files - frame.child_py_files`), never splashing sibling
        # reads back onto unrelated inner leaf modules whose child frames already
        # recorded their own exact cold-import dependencies.
        own_py_files = new_py_files - frame.child_py_files
        if own_py_files and (frame.data_files or frame.dir_deps):
            for mrel in own_py_files:
                if frame.data_files:
                    self._module_import_data[mrel] |= frame.data_files
                if frame.dir_deps:
                    self._module_import_dirs[mrel] |= frame.dir_deps
        if self._import_stack:
            parent = self._import_stack[-1]
            parent.child_py_files |= new_py_files
            if frame.data_files or frame.dir_deps:
                # Always bubble reads up to the enclosing import frame so parent
                # modules (`pkg/a.py`) inherit cold-import reads from nested
                # imports (`pkg/b.py`), even when `new_py_files` is non-empty.
                parent.data_files |= frame.data_files
                parent.dir_deps |= frame.dir_deps
        return new_py_files

    @staticmethod
    def _resolve_warm_import_target(
        name: Any,
        globals_dict: Any,
        fromlist: Any,
        level: Any,
    ) -> tuple[str | None, Any, tuple[str, ...] | None]:
        """Return ``(target_name, loaded_module, fl_tuple)`` iff guaranteed warm.

        A call is guaranteed warm (cannot trigger cold module execution, PEP 562
        ``__getattr__``, custom ``ModuleType`` proxy hooks, or unloaded parent
        package loading) only when ``name`` is a ``str``, ``level`` is a
        non-negative ``int``, every dotted ancestor of ``target_name`` is
        already in ``sys.modules``, ``type(mod) is types.ModuleType``, and
        ``fromlist`` is empty or a ``tuple``/``list`` of non-wildcard strings
        already present in ``mod.__dict__``.
        """
        if (
            not isinstance(name, str)
            or not isinstance(level, int)
            or isinstance(level, bool)
            or level < 0
        ):
            return (None, None, None)
        if level == 0:
            target_name = name
        else:
            pkg = globals_dict.get("__package__") if isinstance(globals_dict, dict) else None
            if not isinstance(pkg, str) or not pkg:
                return (None, None, None)
            if level == 1:
                target_name = f"{pkg}.{name}" if name else pkg
            else:
                parts = pkg.split(".")
                up = level - 1
                if up >= len(parts):
                    return (None, None, None)
                base = ".".join(parts[:-up])
                target_name = f"{base}.{name}" if name else base
        if not target_name:
            return (None, None, None)
        mod = sys.modules.get(target_name)
        if mod is None or type(mod) is not types.ModuleType:
            return (None, None, None)
        # Ensure every ancestor package is already loaded: CPython's
        # `__import__('toppkg.sub')` returns `toppkg` and will cold-import
        # `toppkg/__init__.py` if `toppkg` is absent from `sys.modules`.
        if "." in target_name:
            parts = target_name.split(".")
            for k in range(1, len(parts)):
                anc = sys.modules.get(".".join(parts[:k]))
                if anc is None or type(anc) is not types.ModuleType:
                    return (None, None, None)
        if not fromlist:
            return (target_name, mod, ())
        # Never iterate arbitrary iterables (exhausts single-use generators) or
        # non-iterables like `fromlist=True`: only plain tuples/lists take the
        # warm fast path.
        if not isinstance(fromlist, (tuple, list)):
            return (None, None, None)
        mod_dict = mod.__dict__
        fl_tuple = fromlist if isinstance(fromlist, tuple) else tuple(fromlist)
        for attr in fl_tuple:
            if not isinstance(attr, str) or attr == "*" or attr not in mod_dict:
                return (None, None, None)
        return (target_name, mod, fl_tuple)

    def _wrap_builtin_import(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_import(
            name: str,
            globals: Any = None,
            locals: Any = None,
            fromlist: Any = (),
            level: int = 0,
        ) -> Any:
            cur = self._current_file
            if self._in_import_hook or cur is None or self._suspend_depth > 0:
                return orig(name, globals, locals, fromlist, level)

            # Ultra-fast warm path: avoids copying `sys.modules` (3,000+ keys)
            # on repeated function-local imports (100k+ calls per shard).
            target_name, warm_mod, fl_tuple = self._resolve_warm_import_target(
                name, globals, fromlist, level
            )
            if warm_mod is not None and fl_tuple is not None:
                key = (target_name, fl_tuple)
                if (
                    not self._import_stack
                    and not self._fixture_stack
                    and self._cur_recorded_imports.get(key) is warm_mod
                ):
                    return orig(name, globals, locals, fromlist, level)
                mod = orig(name, globals, locals, fromlist, level)
                self._in_import_hook = True
                try:
                    self._record_loaded_module(warm_mod, fl_tuple, cur, _EMPTY_STR_SET)
                    if mod is not warm_mod:
                        self._record_loaded_module(mod, fl_tuple, cur, _EMPTY_STR_SET)
                    if not self._import_stack and not self._fixture_stack:
                        self._cur_recorded_imports[key] = warm_mod
                except Exception:
                    pass
                finally:
                    self._in_import_hook = False
                return mod

            # Cold path: new module, unloaded submodule, wildcard, or PEP 562 attr.
            before_mods = set(sys.modules)
            frame = _ImportFrame()
            self._import_stack.append(frame)
            import_failed = False
            try:
                mod = orig(name, globals, locals, fromlist, level)
            except BaseException:
                import_failed = True
                raise
            finally:
                if self._import_stack and self._import_stack[-1] is frame:
                    self._import_stack.pop()
                if import_failed:
                    self._in_import_hook = True
                    try:
                        self._record_failed_import_parent_dir(frame, name, globals, level)
                        self._finalize_import_frame(
                            frame, before_mods, self._current_file, flush_fill_dirs=True
                        )
                    except Exception:
                        pass
                    finally:
                        self._in_import_hook = False
            self._in_import_hook = True
            try:
                cur = self._current_file
                target = sys.modules.get(name) if (level == 0 and name in sys.modules) else mod
                # Flush `FileFinder._fill_cache` dir listings when the resolved
                # target (or any imported submodule in `fromlist`) sits outside
                # the repo or is a PEP 420 namespace package (`__file__ is None`).
                flush_fill = self._resolve_module_file(
                    target
                ) is None or self._has_untracked_namespace_attr(target, fromlist)
                new_py_files = self._finalize_import_frame(
                    frame, before_mods, cur, flush_fill_dirs=flush_fill
                )
                self._record_loaded_module(mod, fromlist, cur, new_py_files)
                if target is not None and target is not mod:
                    self._record_loaded_module(target, fromlist, cur, new_py_files)
            except Exception:
                pass
            finally:
                self._in_import_hook = False
            return mod

        return _tracked_import

    def _wrap_import_module(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_import_module(name: str, package: str | None = None) -> Any:
            cur = self._current_file
            if self._in_import_hook or cur is None or self._suspend_depth > 0:
                return orig(name, package=package)
            if isinstance(name, str) and name and not name.startswith("."):
                warm_mod = sys.modules.get(name)
                if warm_mod is not None and type(warm_mod) is types.ModuleType:
                    key = ("import_module", name)
                    if (
                        not self._import_stack
                        and not self._fixture_stack
                        and self._cur_recorded_imports.get(key) is warm_mod
                    ):
                        return orig(name, package=package)
                    mod = orig(name, package=package)
                    self._in_import_hook = True
                    try:
                        self._record_loaded_module(
                            mod,
                            (),
                            cur,
                            _EMPTY_STR_SET,
                            mark_ancestors_when_bare=False,
                        )
                        if not self._import_stack and not self._fixture_stack:
                            self._cur_recorded_imports[key] = mod
                    except Exception:
                        pass
                    finally:
                        self._in_import_hook = False
                    return mod
            before_mods = set(sys.modules)
            frame = _ImportFrame()
            self._import_stack.append(frame)
            import_failed = False
            try:
                mod = orig(name, package=package)
            except BaseException:
                import_failed = True
                raise
            finally:
                if self._import_stack and self._import_stack[-1] is frame:
                    self._import_stack.pop()
                if import_failed:
                    self._in_import_hook = True
                    try:
                        dots = len(name) - len(name.lstrip(".")) if isinstance(name, str) else 0
                        tail = name[dots:] if isinstance(name, str) else name
                        pkg_globals = {"__package__": package} if isinstance(package, str) else None
                        self._record_failed_import_parent_dir(frame, tail, pkg_globals, dots)
                        self._finalize_import_frame(
                            frame, before_mods, self._current_file, flush_fill_dirs=True
                        )
                    except Exception:
                        pass
                    finally:
                        self._in_import_hook = False
            self._in_import_hook = True
            try:
                cur = self._current_file
                flush_fill = self._resolve_module_file(mod) is None
                new_py_files = self._finalize_import_frame(
                    frame, before_mods, cur, flush_fill_dirs=flush_fill
                )
                self._record_loaded_module(
                    mod,
                    (),
                    cur,
                    new_py_files,
                    mark_ancestors_when_bare=False,
                )
            except Exception:
                pass
            finally:
                self._in_import_hook = False
            return mod

        return _tracked_import_module

    def _resolve_audit_target(self, raw_arg: Any, dir_fd: Any = None) -> tuple[str | None, bool]:
        """Resolve an audit path (supporting `int` fds and `dir_fd`) to repo-rel.

        Returns ``(repo_rel, unresolved_fd)``. When ``unresolved_fd`` is True,
        callers MUST fail closed because the target's location relative to the
        repo could not be proven.
        """
        if isinstance(raw_arg, int) and not isinstance(raw_arg, bool):
            fd_path = _resolve_fd_path(raw_arg)
            if fd_path is None:
                return (None, True)
            return (self.cwd_rel_path(fd_path), False)
        raw_path = _decode_audit_path(raw_arg)
        if raw_path is None:
            return (None, False)
        if (
            isinstance(dir_fd, int)
            and not isinstance(dir_fd, bool)
            and dir_fd >= 0
            and not os.path.isabs(raw_path)
        ):
            base = _resolve_fd_path(dir_fd)
            if base is None:
                return (None, True)
            return (self.cwd_rel_path(os.path.join(base, raw_path)), False)
        return (self.cwd_rel_path(raw_path), False)

    def on_audit(self, event: str, args: tuple[Any, ...]) -> None:
        cur = self._current_file
        if cur is None or self._in_audit:
            return
        self._in_audit = True
        try:
            if event in _SPAWN_AUDIT_EVENTS:
                self._record_taint(cur, f"audit:{event}")
                return
            if event == "open" and len(args) >= 3:
                raw_path = _decode_audit_path(args[0])
                if raw_path is None:
                    return
                rel = self.cwd_rel_path(raw_path)
                if rel is None:
                    return
                if _is_write_open(args[1], args[2]):
                    self._record_taint(cur, f"repo_write:open:{rel}")
                    return
                if self._suspend_depth > 0:
                    return
                if rel.endswith(".py"):
                    self._record_py_dep(cur, rel)
                else:
                    self._record_data_dep(cur, rel)
            elif event in _DIR_AUDIT_EVENTS:
                if self._suspend_depth > 0:
                    return
                raw_arg = args[0] if args else None
                if raw_arg is None:
                    rel = self.cwd_rel_path(os.getcwd())
                    unresolved = False
                else:
                    rel, unresolved = self._resolve_audit_target(raw_arg)
                if unresolved:
                    self._record_taint(cur, f"audit_unresolved_fd:{event}")
                    return
                if rel is None:
                    return
                # Buffer CPython `FileFinder._fill_cache` directory scans inside
                # an active import frame so adding an unrelated sibling file
                # (e.g. a new test in `tests/unit/providers/`) does not
                # invalidate every cached test. Negative imports, namespace
                # packages, repo root `.`, `pkgutil.iter_modules`, and direct
                # `importlib.util.find_spec` calls remain strictly tracked.
                if (
                    event == "os.listdir"
                    and rel != "."
                    and self._import_stack
                    and _is_importlib_filefinder_fill_cache()
                ):
                    self._import_stack[-1].import_fill_dirs.add(rel)
                    return
                self._record_dir_dep(cur, rel)
            elif event in _SINGLE_PATH_MUTATION_DIR_FD_INDEX and args:
                fd_idx = _SINGLE_PATH_MUTATION_DIR_FD_INDEX[event]
                dir_fd = args[fd_idx] if (fd_idx is not None and len(args) > fd_idx) else None
                rel, unresolved = self._resolve_audit_target(args[0], dir_fd)
                if unresolved:
                    self._record_taint(cur, f"repo_write_unresolved_fd:{event}")
                elif rel is not None:
                    self._record_taint(cur, f"repo_write:{event}:{rel}")
            elif event in _DUAL_PATH_MUTATION_EVENTS and len(args) >= 2:
                src_fd = args[2] if len(args) >= 3 else None
                dst_fd = args[3] if len(args) >= 4 else None
                for candidate, c_fd in ((args[0], src_fd), (args[1], dst_fd)):
                    rel, unresolved = self._resolve_audit_target(candidate, c_fd)
                    if unresolved:
                        self._record_taint(cur, f"repo_write_unresolved_fd:{event}")
                        break
                    if rel is not None:
                        self._record_taint(cur, f"repo_write:{event}:{rel}")
                        break
            elif event == "os.symlink" and len(args) >= 2:
                dir_fd = args[2] if len(args) >= 3 else None
                rel, unresolved = self._resolve_audit_target(args[1], dir_fd)
                if unresolved:
                    self._record_taint(cur, "repo_write_unresolved_fd:os.symlink")
                elif rel is not None:
                    self._record_taint(cur, f"repo_write:os.symlink:{rel}")
        except Exception:
            pass
        finally:
            self._in_audit = False

    def write_fragment(self, exitstatus: int) -> None:
        if not self.records and not self.collected_counts and not self.deselected_files:
            return
        try:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        files_payload: dict[str, dict[str, Any]] = {}
        for rel, rec in sorted(self.records.items()):
            if self.is_controller:
                # Controller fragment ONLY contributes failures (for eviction) —
                # never passed_nodes, py_files, or duration_s — so a crashed
                # xdist worker cannot produce a false green or 2x duration.
                if not rec.failed_nodes:
                    continue
                files_payload[rel] = {
                    "py_files": [],
                    "data_files": [],
                    "dir_deps": [],
                    "tainted": False,
                    "taint_reasons": [],
                    "passed_nodes": [],
                    "skipped_nodes": [],
                    "failed_nodes": sorted(rec.failed_nodes),
                    "duration_s": 0.0,
                }
                continue
            # Inherit cold-import data/dir reads for every repo module touched.
            data_files = set(rec.data_files)
            dir_deps = set(rec.dir_deps)
            for py_dep in rec.py_files:
                if py_dep in self._module_import_data:
                    data_files |= self._module_import_data[py_dep]
                if py_dep in self._module_import_dirs:
                    dir_deps |= self._module_import_dirs[py_dep]
            taint_reasons = set(rec.taint_reasons)
            if self.global_taint_reason:
                taint_reasons.add(self.global_taint_reason)
            if rel in self.deselected_files:
                taint_reasons.add("deselected")
            if rel in self.partial_files:
                taint_reasons.add("partial_invocation")
            files_payload[rel] = {
                "py_files": sorted(rec.py_files),
                "pep562_roots": sorted(rec.pep562_roots),
                "pep562_attrs": sorted(rec.pep562_attrs),
                "data_files": sorted(data_files),
                "dir_deps": sorted(dir_deps),
                "tainted": rec.tainted or bool(taint_reasons),
                "taint_reasons": sorted(taint_reasons),
                "passed_nodes": sorted(rec.passed_nodes),
                "skipped_nodes": sorted(rec.skipped_nodes),
                "failed_nodes": sorted(rec.failed_nodes),
                "duration_s": round(rec.duration_s, 4),
            }

        payload = {
            "schema": 1,
            "pid": os.getpid(),
            "worker_id": self.worker_id,
            "is_controller": self.is_controller,
            "exitstatus": int(exitstatus),
            "global_taint_reason": self.global_taint_reason,
            "collected_counts": dict(sorted(self.collected_counts.items())),
            "deselected_files": sorted(self.deselected_files),
            "partial_files": sorted(self.partial_files),
            "files": files_payload,
        }
        prefix = "controller" if self.is_controller else self.worker_id
        out = self.record_dir / f"fragment-{prefix}-{os.getpid()}.json"
        tmp = self.record_dir / f".fragment-{prefix}-{os.getpid()}.tmp"
        # A failed fragment write must never turn a green shard red: a missing
        # fragment simply means nothing from this worker is cached (fail closed).
        try:
            tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            os.replace(tmp, out)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


class _TestCachePlugin:
    def __init__(self, recorder: _DependencyRecorder) -> None:
        self.recorder = recorder
        self._collecting_file: str | None = None

    def start(self, config: pytest.Config) -> None:
        # Never cache partial file runs caused by `-k`, custom `-m`, or `path::node`.
        kw = getattr(config.option, "keyword", "") or ""
        markexpr = (getattr(config.option, "markexpr", "") or "").strip()
        if kw:
            self.recorder.global_taint_reason = "keyword_filter"
        elif markexpr and markexpr not in {"not e2e", '"not e2e"', "'not e2e'"}:
            self.recorder.global_taint_reason = f"marker_filter:{markexpr}"
        for arg in getattr(config, "args", ()) or ():
            if isinstance(arg, str) and "::" in arg:
                file_part = arg.split("::", 1)[0]
                rel = self.recorder.repo_rel_path(file_part)
                if rel is not None:
                    self.recorder.partial_files.add(rel)
        self.recorder.install()

    def pytest_unconfigure(self, config: pytest.Config) -> None:  # noqa: ARG002
        self.recorder.uninstall()

    def _fixture_key(self, fixturedef: Any) -> tuple[str, str, str] | None:
        if getattr(fixturedef, "scope", None) not in ("session", "package"):
            return None
        func = getattr(fixturedef, "func", None)
        code = getattr(func, "__code__", None)
        fn = getattr(code, "co_filename", None)
        if not isinstance(fn, str) or not fn.endswith(".py"):
            return None
        fix_rel = self.recorder._normalize(fn)
        if fix_rel is None:
            return None
        return (
            fix_rel,
            str(getattr(fixturedef, "argname", "")),
            str(getattr(fixturedef, "baseid", "")),
        )

    @pytest.hookimpl(tryfirst=True)
    def pytest_collectstart(self, collector: pytest.Collector) -> None:
        if self.recorder.is_controller:
            return
        if isinstance(collector, pytest.Module):
            rel = self.recorder.repo_rel_path(collector.path)
            if rel is not None:
                self._collecting_file = rel
                self.recorder.set_current_file(rel)

    @pytest.hookimpl(trylast=True)
    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        fspath = (
            getattr(report, "fspath", None) or str(getattr(report, "nodeid", "")).split("::", 1)[0]
        )
        rel = self.recorder.repo_rel_path(fspath) if fspath else None
        if report.failed and rel is not None and rel.endswith(".py"):
            self.recorder._rec(rel).failed_nodes.add(f"{rel}::<collect>")
        if not self.recorder.is_controller and self._collecting_file is not None:
            if rel is None or rel == self._collecting_file:
                self._collecting_file = None
                self.recorder.set_current_file(None)

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        for item in items:
            rel = self.recorder.repo_rel_path(item.path)
            if rel is not None:
                self.recorder.deselected_files.add(rel)

    def pytest_collection_modifyitems(
        self,
        config: pytest.Config,  # noqa: ARG002
        items: list[pytest.Item],
    ) -> None:
        for item in items:
            rel = self.recorder.repo_rel_path(item.path)
            if rel is not None:
                self.recorder.collected_counts[rel] += 1

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(
        self, fixturedef: Any, request: Any  # noqa: ARG002
    ) -> Generator[None, None, None]:
        if self.recorder.is_controller:
            yield
            return
        key = self._fixture_key(fixturedef)
        if key is None:
            yield
            return
        deps = self.recorder._shared_fixture_deps.setdefault(key, _SharedFixtureDeps())
        deps.py_files.add(key[0])
        self.recorder._fixture_stack.append(deps)
        # Re-arm PY_START so modules already executed by an earlier fixture or
        # test in the same worker are still attributed to this shared fixture.
        self.recorder._restart_monitoring()
        try:
            yield
        finally:
            if self.recorder._fixture_stack and self.recorder._fixture_stack[-1] is deps:
                self.recorder._fixture_stack.pop()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        if self.recorder.is_controller:
            return
        rel = self.recorder.repo_rel_path(item.path)
        self.recorder.set_current_file(rel)
        if rel is None:
            return
        # Inherit dependencies of any already-constructed session/package repo
        # fixture requested by this test (since pytest reuses `cached_result`
        # without re-running `pytest_fixture_setup` on subsequent test files).
        fixtureinfo = getattr(item, "_fixtureinfo", None)
        name2defs = getattr(fixtureinfo, "name2fixturedefs", None)
        if not isinstance(name2defs, dict):
            return
        rec = self.recorder._rec(rel)
        fixture_names = getattr(fixtureinfo, "names_closure", None) or getattr(
            item, "fixturenames", ()
        )
        for argname in fixture_names:
            for fdef in name2defs.get(argname, ()):
                key = self._fixture_key(fdef)
                if key is None:
                    continue
                shared = self.recorder._shared_fixture_deps.get(key)
                if shared is not None:
                    rec.py_files |= shared.py_files
                    rec.pep562_roots |= shared.pep562_roots
                    rec.pep562_attrs |= shared.pep562_attrs
                    rec.data_files |= shared.data_files
                    rec.dir_deps |= shared.dir_deps
                    for reason in shared.taint_reasons:
                        rec.taint(reason)
                elif getattr(fdef, "cached_result", None) is not None:
                    rec.taint(f"unobserved_shared_fixture:{argname}")

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item) -> None:
        if self.recorder.is_controller:
            return
        rel = self.recorder.repo_rel_path(item.path)
        if self.recorder._current_file != rel:
            self.recorder.set_current_file(rel)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> None:
        if self.recorder.is_controller:
            return
        rel = self.recorder.repo_rel_path(item.path)
        if self.recorder._current_file != rel:
            self.recorder.set_current_file(rel)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        fspath = getattr(report, "fspath", None)
        if not fspath:
            return
        rel = self.recorder.repo_rel_path(fspath)
        if rel is None:
            return
        rec = self.recorder._rec(rel)
        nodeid = str(getattr(report, "nodeid", ""))
        if self.recorder.is_controller:
            if report.failed:
                rec.failed_nodes.add(nodeid)
            return
        rec.duration_s += float(getattr(report, "duration", 0.0) or 0.0)
        if report.failed:
            rec.failed_nodes.add(nodeid)
            rec.passed_nodes.discard(nodeid)
            rec.skipped_nodes.discard(nodeid)
        elif report.skipped:
            if report.when in ("setup", "call") and nodeid not in rec.failed_nodes:
                rec.skipped_nodes.add(nodeid)
        elif report.passed and report.when == "call":
            if nodeid not in rec.failed_nodes:
                rec.passed_nodes.add(nodeid)
        if report.when == "teardown":
            self.recorder.set_current_file(None)

    def pytest_sessionfinish(
        self, session: pytest.Session, exitstatus: int
    ) -> None:  # noqa: ARG002
        self.recorder.set_current_file(None)
        self.recorder.write_fragment(exitstatus)


def pytest_configure(config: pytest.Config) -> None:
    record_dir = os.environ.get(RECORD_DIR_ENV, "").strip()
    if not record_dir:
        return
    repo_root_env = os.environ.get(REPO_ROOT_ENV, "").strip()
    repo_root = Path(repo_root_env) if repo_root_env else Path(str(config.rootpath))
    workerinput = getattr(config, "workerinput", None)
    is_worker = isinstance(workerinput, dict)
    numprocesses = getattr(config.option, "numprocesses", None)
    is_controller = (not is_worker) and (
        config.pluginmanager.hasplugin("dsession")
        or (numprocesses is not None and str(numprocesses).strip() not in ("", "0"))
    )
    worker_id = str(workerinput.get("workerid", "main")) if is_worker else "main"
    recorder = _DependencyRecorder(
        repo_root=repo_root,
        record_dir=Path(record_dir),
        worker_id=worker_id,
        is_controller=is_controller,
    )
    plugin = _TestCachePlugin(recorder)
    config.pluginmanager.register(plugin, name="lop_test_cache_recorder")
    plugin.start(config)
