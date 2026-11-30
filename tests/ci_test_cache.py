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
``sys.modules`` imports), and ``sys.addaudithook`` (catching repo file ``open``
calls, repo directory scans via ``os.scandir``/``os.listdir``, repo-tree writes,
and any subprocess/fork/exec escape).

FAIL-CLOSED CONTRACT
--------------------
* Completely INERT unless ``LOP_TEST_CACHE_RECORD_DIR`` is set to a directory.
* Any file that spawns a subprocess (``subprocess.Popen``, ``os.system``,
  ``os.posix_spawn``, ``os.exec``, ``os.fork``), writes inside the repository
  tree (such as ``test-artifacts/**``), has deselected items (``--deselect``,
  ``-k``, custom ``-m``), was invoked with a node selector (``path.py::test``),
  or fails/errors in any phase is marked ``tainted`` and NEVER cached.
* Compatible with ``pytest-xdist`` (including ``--dist worksteal``, where items
  from one file can run across multiple workers): each process writes an atomic
  fragment JSON, and ``scripts/test_cache.py`` merges fragments across workers
  and only accepts a file when ``executed == collected``, ``failed == 0``,
  ``passed >= 1``, and ``tainted`` is false in EVERY worker.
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
from collections import defaultdict
from pathlib import Path
from typing import Any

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


def _global_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    rec = _ACTIVE_RECORDER
    if rec is not None:
        rec.on_audit(event, args)


def _normalize_repo_rel(raw: str, raw_prefix: str, real_prefix: str) -> str | None:
    """Return POSIX relative path inside repo, or None if outside or ignored."""
    if raw.startswith(real_prefix):
        rel = raw[len(real_prefix) :]
    elif raw.startswith(raw_prefix):
        rel = raw[len(raw_prefix) :]
    else:
        return None
    rel = rel.replace("\\", "/").lstrip("/")
    if not rel:
        return "."
    if rel in _IGNORED_NAMES or rel.startswith(_IGNORED_PREFIXES):
        return None
    if "/__pycache__/" in rel or rel.endswith(".pyc") or rel.startswith("junit-"):
        return None
    return rel


def _is_write_open(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
        return True
    if isinstance(flags, int) and flags != 0 and (flags & _WRITE_FLAGS) != 0:
        return True
    return False


def _resolve_module_file(mod: Any, raw_prefix: str, real_prefix: str) -> str | None:
    path = getattr(mod, "__file__", None)
    if not isinstance(path, str) or not path:
        return None
    return _normalize_repo_rel(path, raw_prefix, real_prefix)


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


class _DependencyRecorder:
    """Per-session recorder installed when ``LOP_TEST_CACHE_RECORD_DIR`` is set."""

    def __init__(self, repo_root: Path, record_dir: Path, worker_id: str) -> None:
        self.repo_root = repo_root
        self.raw_root = os.path.abspath(str(repo_root))
        self.real_root = os.path.realpath(self.raw_root)
        self.raw_prefix = self.raw_root.rstrip(os.sep) + os.sep
        self.real_prefix = self.real_root.rstrip(os.sep) + os.sep
        self.record_dir = record_dir
        self.worker_id = worker_id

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
        self._import_stack: list[str] = []

        self._current_file: str | None = None
        self._last_monitored_file: str | None = None
        self._in_audit: bool = False
        self._in_import_hook: bool = False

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

    def rel_path(self, path: str | os.PathLike[str]) -> str | None:
        raw = os.fspath(path)
        if not os.path.isabs(raw):
            raw = os.path.abspath(raw)
        return _normalize_repo_rel(raw, self.raw_prefix, self.real_prefix)

    def install(self) -> None:
        global _ACTIVE_RECORDER, _AUDIT_HOOK_INSTALLED
        if self._installed:
            return
        self._tool_id = _candidate_tool_id()
        if self._tool_id is None:
            self.global_taint_reason = "sys_monitoring_unavailable"
        else:
            mon = sys.monitoring
            mon.register_callback(self._tool_id, mon.events.PY_START, self._on_py_start)
            mon.set_events(self._tool_id, mon.events.PY_START)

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
        if rel is not None and rel != self._last_monitored_file:
            self._last_monitored_file = rel
            if self._tool_id is not None:
                try:
                    sys.monitoring.restart_events()
                except Exception:
                    pass

    def _on_py_start(self, code: Any, _offset: int) -> Any:
        cur = self._current_file
        if cur is not None:
            fn = code.co_filename
            if isinstance(fn, str) and fn.endswith(".py"):
                rel = _normalize_repo_rel(fn, self.raw_prefix, self.real_prefix)
                if rel is not None:
                    self._rec(cur).py_files.add(rel)
        return sys.monitoring.DISABLE

    def _record_loaded_module(
        self,
        mod: Any,
        fromlist: Any,
        cur: str | None,
    ) -> None:
        if cur is None or mod is None:
            return
        rec = self._rec(cur)
        rel = _resolve_module_file(mod, self.raw_prefix, self.real_prefix)
        if rel is not None and rel.endswith(".py"):
            rec.py_files.add(rel)
        # `import a.b` returns top-level `a`; when `fromlist` is non-empty it
        # returns `a.b` and any imported submodules live as attributes on `mod`.
        if fromlist:
            for attr in fromlist:
                if isinstance(attr, str) and attr != "*":
                    sub = getattr(mod, attr, None)
                    sub_rel = _resolve_module_file(sub, self.raw_prefix, self.real_prefix)
                    if sub_rel is not None and sub_rel.endswith(".py"):
                        rec.py_files.add(sub_rel)

    def _wrap_builtin_import(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_import(
            name: str,
            globals: Any = None,
            locals: Any = None,
            fromlist: Any = (),
            level: int = 0,
        ) -> Any:
            if self._in_import_hook or self._current_file is None:
                return orig(name, globals, locals, fromlist, level)
            # Track whether this exact dotted name was cold so we can attribute
            # any import-time `open()`/`scandir()` calls to the imported module.
            was_loaded = level == 0 and name in sys.modules
            pushed_key: str | None = None
            if not was_loaded and (name or level > 0):
                pushed_key = name if level == 0 else f"<rel:{self._current_file}:{level}:{name}>"
                self._import_stack.append(pushed_key)
            try:
                mod = orig(name, globals, locals, fromlist, level)
            finally:
                if pushed_key is not None and self._import_stack:
                    self._import_stack.pop()
            self._in_import_hook = True
            try:
                cur = self._current_file
                self._record_loaded_module(mod, fromlist, cur)
                target = sys.modules.get(name) if (level == 0 and name in sys.modules) else mod
                if target is not None:
                    self._record_loaded_module(target, fromlist, cur)
                    if pushed_key is not None:
                        mod_rel = _resolve_module_file(target, self.raw_prefix, self.real_prefix)
                        if mod_rel is not None and pushed_key in self._module_import_data:
                            self._module_import_data[mod_rel] |= self._module_import_data.pop(
                                pushed_key
                            )
                        if mod_rel is not None and pushed_key in self._module_import_dirs:
                            self._module_import_dirs[mod_rel] |= self._module_import_dirs.pop(
                                pushed_key
                            )
                        # Discard unmapped temporary key if target wasn't a repo module.
                        self._module_import_data.pop(pushed_key, None)
                        self._module_import_dirs.pop(pushed_key, None)
            except Exception:
                pass
            finally:
                self._in_import_hook = False
            return mod

        return _tracked_import

    def _wrap_import_module(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_import_module(name: str, package: str | None = None) -> Any:
            mod = orig(name, package=package)
            cur = self._current_file
            if cur is not None:
                try:
                    self._record_loaded_module(mod, (), cur)
                except Exception:
                    pass
            return mod

        return _tracked_import_module

    def on_audit(self, event: str, args: tuple[Any, ...]) -> None:
        cur = self._current_file
        if cur is None or self._in_audit:
            return
        self._in_audit = True
        try:
            if event in _SPAWN_AUDIT_EVENTS:
                self._rec(cur).taint(f"audit:{event}")
                return
            if event == "open" and len(args) >= 3:
                raw_path, mode, flags = args[0], args[1], args[2]
                if isinstance(raw_path, bytes):
                    try:
                        raw_path = os.fsdecode(raw_path)
                    except Exception:
                        return
                if not isinstance(raw_path, str):
                    return
                if not os.path.isabs(raw_path):
                    raw_path = os.path.abspath(raw_path)
                rel = _normalize_repo_rel(raw_path, self.raw_prefix, self.real_prefix)
                if rel is None:
                    return
                if _is_write_open(mode, flags):
                    self._rec(cur).taint(f"repo_write:{rel}")
                    return
                if rel.endswith(".py"):
                    self._rec(cur).py_files.add(rel)
                else:
                    self._rec(cur).data_files.add(rel)
                    if self._import_stack:
                        self._module_import_data[self._import_stack[-1]].add(rel)
            elif event in _DIR_AUDIT_EVENTS and args:
                raw_dir = args[0]
                if isinstance(raw_dir, bytes):
                    try:
                        raw_dir = os.fsdecode(raw_dir)
                    except Exception:
                        return
                if not isinstance(raw_dir, str):
                    return
                if not os.path.isabs(raw_dir):
                    raw_dir = os.path.abspath(raw_dir)
                rel = _normalize_repo_rel(raw_dir, self.raw_prefix, self.real_prefix)
                if rel is None:
                    return
                self._rec(cur).dir_deps.add(rel)
                if self._import_stack:
                    self._module_import_dirs[self._import_stack[-1]].add(rel)
        except Exception:
            pass
        finally:
            self._in_audit = False

    def write_fragment(self, exitstatus: int) -> None:
        if not self.records and not self.collected_counts and not self.deselected_files:
            return
        self.record_dir.mkdir(parents=True, exist_ok=True)
        files_payload: dict[str, dict[str, Any]] = {}
        for rel, rec in sorted(self.records.items()):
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
            "exitstatus": int(exitstatus),
            "global_taint_reason": self.global_taint_reason,
            "collected_counts": dict(sorted(self.collected_counts.items())),
            "deselected_files": sorted(self.deselected_files),
            "partial_files": sorted(self.partial_files),
            "files": files_payload,
        }
        out = self.record_dir / f"fragment-{self.worker_id}-{os.getpid()}.json"
        tmp = self.record_dir / f".fragment-{self.worker_id}-{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(tmp, out)


class _TestCachePlugin:
    def __init__(self, recorder: _DependencyRecorder) -> None:
        self.recorder = recorder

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
                rel = self.recorder.rel_path(file_part)
                if rel is not None:
                    self.recorder.partial_files.add(rel)
        self.recorder.install()

    def pytest_unconfigure(self, config: pytest.Config) -> None:  # noqa: ARG002
        self.recorder.uninstall()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collectstart(self, collector: pytest.Collector) -> None:
        if isinstance(collector, pytest.Module):
            rel = self.recorder.rel_path(collector.path)
            if rel is not None:
                self.recorder.set_current_file(rel)

    @pytest.hookimpl(trylast=True)
    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if isinstance(getattr(report, "collector", None), pytest.Module):
            self.recorder.set_current_file(None)

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        for item in items:
            rel = self.recorder.rel_path(item.path)
            if rel is not None:
                self.recorder.deselected_files.add(rel)

    def pytest_collection_modifyitems(
        self,
        config: pytest.Config,  # noqa: ARG002
        items: list[pytest.Item],
    ) -> None:
        for item in items:
            rel = self.recorder.rel_path(item.path)
            if rel is not None:
                self.recorder.collected_counts[rel] += 1

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        rel = self.recorder.rel_path(item.path)
        self.recorder.set_current_file(rel)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item) -> None:
        rel = self.recorder.rel_path(item.path)
        if self.recorder._current_file != rel:
            self.recorder.set_current_file(rel)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> None:
        rel = self.recorder.rel_path(item.path)
        if self.recorder._current_file != rel:
            self.recorder.set_current_file(rel)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        fspath = getattr(report, "fspath", None)
        if not fspath:
            return
        rel = self.recorder.rel_path(fspath)
        if rel is None:
            return
        rec = self.recorder._rec(rel)
        rec.duration_s += float(getattr(report, "duration", 0.0) or 0.0)
        nodeid = str(getattr(report, "nodeid", ""))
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
    worker_id = (
        str(workerinput.get("workerid", "main")) if isinstance(workerinput, dict) else "main"
    )
    recorder = _DependencyRecorder(
        repo_root=repo_root, record_dir=Path(record_dir), worker_id=worker_id
    )
    plugin = _TestCachePlugin(recorder)
    config.pluginmanager.register(plugin, name="lop_test_cache_recorder")
    plugin.start(config)
