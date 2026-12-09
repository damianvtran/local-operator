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
  ``os.posix_spawn``, ``os.exec``, ``os.fork``, ``os.forkpty``,
  ``_posixsubprocess.fork_exec``, or ``multiprocessing.forkserver``), mutates
  files/dirs inside the repository tree (write ``open`` — including
  ``dir_fd``-scoped ``os.open`` — ``os.mkdir``, ``os.remove``, ``os.rmdir``,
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
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import operator
import os
import re
import site
import stat
import sys
import sysconfig
import threading
import types
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:
    import _posixsubprocess
except ImportError:  # pragma: no cover - Windows
    _posixsubprocess = None  # type: ignore[assignment]

try:
    import importlib._bootstrap_external as _importlib_bootstrap_external
except ImportError:  # pragma: no cover
    _importlib_bootstrap_external = None  # type: ignore[assignment]

try:
    import _pytest.assertion.rewrite as _pytest_assertion_rewrite
except ImportError:  # pragma: no cover
    _pytest_assertion_rewrite = None  # type: ignore[assignment]

try:
    import _pytest.monkeypatch as _pytest_monkeypatch
except ImportError:  # pragma: no cover
    _pytest_monkeypatch = None  # type: ignore[assignment]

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
        "os.forkpty",
    }
)
_DIR_AUDIT_EVENTS = frozenset(
    {
        "os.scandir",
        "os.listdir",
        "os.walk",
        "pathlib.Path.glob",
        "pathlib.Path.rglob",
        "pathlib.Path.walk",
    }
)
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

# Pin stdlib OS/path primitives at import time (before tests run or install
# mocks). Tests routinely patch `os.path.isdir`, `os.stat`, `os.getcwd`,
# `os.path.abspath`, `os.path.join`, etc. process-wide via `@patch(...)`;
# calling unpinned `os.path.*` attributes inside runtime import/audit hooks
# both corrupts dependency recording and leaks extra calls into test mocks
# (e.g. `mock_isdir.assert_called_once_with(...)` observing calls from
# `_collect_failed_import_dirs`).
#
# Pure-Python stdlib wrappers like `genericpath.isdir` and `posixpath.abspath`
# resolve `os.stat`, `os.getcwd`, `os.fspath`, `posixpath.join`, and
# `posixpath.normpath` dynamically via module globals, so pinning only the
# outer wrapper is insufficient; compose runtime helpers from C/leaf originals.
_ORIG_OS_NAME = os.name
_ORIG_IS_LINUX = sys.platform.startswith("linux")
_ORIG_SEP = os.sep
_ORIG_PATHLIKE = os.PathLike
_ORIG_FSPATH = os.fspath
_ORIG_INDEX = operator.index
_ORIG_GETCWD = os.getcwd
_ORIG_STAT = os.stat
_ORIG_SCANDIR = os.scandir
_ORIG_S_ISDIR = stat.S_ISDIR
_ORIG_S_ISREG = stat.S_ISREG
_ORIG_READLINK = os.readlink
_ORIG_GETPID = os.getpid
_ORIG_REPLACE = os.replace
_ORIG_FCNTL = fcntl.fcntl if fcntl is not None else None
_ORIG_F_GETPATH = getattr(fcntl, "F_GETPATH", None) if fcntl is not None else None
_ORIG_GETFRAME = getattr(sys, "_getframe", None)
_ORIG_FS_ENCODING = sys.getfilesystemencoding()
_ORIG_FS_ERRORS = sys.getfilesystemencodeerrors()
_ORIG_NORMPATH = os.path.normpath
_ORIG_REALPATH = os.path.realpath
_ORIG_ISABS = os.path.isabs
_ORIG_JOIN = os.path.join
_ORIG_GETFULLPATHNAME = getattr(os, "_getfullpathname", None)


def _orig_fsdecode_bytes(raw: bytes) -> str:
    """Decode filesystem bytes using the startup FS codec, bypassing ``os`` mocks."""
    return raw.decode(_ORIG_FS_ENCODING, _ORIG_FS_ERRORS)


def _orig_isdir(path: str) -> bool:
    """Return True iff ``path`` is an existing directory, bypassing ``os``/``os.path`` mocks."""
    try:
        return _ORIG_S_ISDIR(_ORIG_STAT(path).st_mode)
    except (OSError, ValueError):
        return False


def _orig_isfile(path: str) -> bool:
    """Return True iff ``path`` is an existing regular file, bypassing ``os``/``os.path`` mocks."""
    try:
        return _ORIG_S_ISREG(_ORIG_STAT(path).st_mode)
    except (OSError, ValueError):
        return False


def _orig_isabs(path: str) -> bool:
    """Return True iff ``path`` is absolute, bypassing ``os.path``/``os.fspath`` mocks."""
    if _ORIG_OS_NAME == "posix":
        return path.startswith("/")
    return _ORIG_ISABS(path)


def _orig_join(base: str, part: str) -> str:
    """Join two path strings, bypassing ``os.path``/``os.fspath`` mocks."""
    if _ORIG_OS_NAME == "posix":
        if part.startswith("/") or not base:
            return part
        if base.endswith("/"):
            return base + part
        return f"{base}/{part}"
    return _ORIG_JOIN(base, part)


def _orig_abspath(path: str) -> str:
    """Return normalized absolute path, bypassing ``os.path``/``os.getcwd`` mocks."""
    if _ORIG_OS_NAME == "posix":
        if not path.startswith("/"):
            path = _orig_join(_ORIG_GETCWD(), path)
        return _ORIG_NORMPATH(path)
    if _ORIG_GETFULLPATHNAME is not None:
        try:
            return _ORIG_NORMPATH(_ORIG_GETFULLPATHNAME(path))
        except (OSError, ValueError):
            pass
    if not _ORIG_ISABS(path):
        path = _ORIG_JOIN(_ORIG_GETCWD(), path)
    return _ORIG_NORMPATH(path)


def _posix_dirname(path: str) -> str:
    """Return parent dir of a normalized POSIX path, bypassing ``os.path`` mocks."""
    idx = path.rfind("/") + 1
    head = path[:idx]
    if head and head != "/" * len(head):
        head = head.rstrip("/")
    return head


@contextmanager
def suspend_recording(module_name: str | None = None) -> Iterator[None]:
    """Pause passive dependency recording during ambient cross-test resets.

    Global ``autouse`` fixtures that only reset process-wide state when a module
    is already present in ``sys.modules`` (from an earlier test collected or run
    in the same xdist worker) must not stamp that module onto unrelated tests.
    When ``module_name`` is supplied and the current test has already imported
    or executed that module (so the reset/guard would also execute in a
    standalone run), recording stays active so teardown-guard edits invalidate
    the owning test.

    Suspension is thread-local so concurrent background threads keep recording.
    Subprocess, repo-write, and unresolved-fd taint checks remain active while
    suspended, cold imports still populate ``_module_import_data``/``_dirs``
    without attributing to the current test, and ``PY_START`` returns ``None``
    (never ``DISABLE``) so a subsequent real call inside the test body still
    records the module.
    """
    rec = _ACTIVE_RECORDER
    if rec is None:
        yield
        return
    cond_frame: _SharedFixtureDeps | None = None
    if module_name is not None:
        cur = rec._current_file
        if cur is not None:
            mod = sys.modules.get(module_name)
            mrel = rec._resolve_module_file(mod) if mod is not None else None
            if mrel is not None and mrel in rec._rec(cur).py_files:
                yield
                return
            if mrel is not None and mrel.endswith(".py"):
                # Record reset/guard deps conditionally on `mrel` so warm
                # transitive importers (where `mrel` only appears after
                # `expand_closure()` during merge) still inherit guard deps.
                rec._rec(cur).conditional_gates.add(mrel)
                cond_frame = rec._conditional_deps.setdefault(mrel, _SharedFixtureDeps())
    cond_stack = rec._get_cond_stack() if cond_frame is not None else None
    rec._push_suspend()
    if cond_stack is not None and cond_frame is not None:
        cond_stack.append(cond_frame)
    try:
        yield
    finally:
        if cond_stack is not None and cond_stack and cond_stack[-1] is cond_frame:
            cond_stack.pop()
        rec._pop_suspend()


def _is_importlib_filefinder_fill_cache() -> bool:
    """Return True iff the immediate external caller is ``FileFinder._fill_cache``."""
    if _ORIG_GETFRAME is None:
        return False
    try:
        frame: Any = _ORIG_GETFRAME(1)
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
    if isinstance(raw, _ORIG_PATHLIKE):
        try:
            raw = _ORIG_FSPATH(raw)
        except Exception:
            return None
    if isinstance(raw, bytes):
        try:
            raw = _orig_fsdecode_bytes(raw)
        except Exception:
            return None
    if isinstance(raw, str):
        return raw
    return None


def _resolve_fd_path(fd: int) -> str | None:
    """Resolve an open file/directory descriptor to an absolute path, or None."""
    if fd < 0:
        return None
    if _ORIG_FCNTL is not None and isinstance(_ORIG_F_GETPATH, int):
        try:
            # Python's fcntl.fcntl enforces a 1024-byte buffer cap (= MAXPATHLEN on macOS).
            buf = _ORIG_FCNTL(fd, _ORIG_F_GETPATH, b"\x00" * 1024)
            raw = buf.split(b"\x00", 1)[0]
            if raw:
                return _orig_fsdecode_bytes(raw)
        except (OSError, ValueError):
            return None
    if _ORIG_IS_LINUX:
        try:
            return _ORIG_READLINK(f"/proc/self/fd/{fd}")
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
    norm = _ORIG_NORMPATH(raw)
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


_DIST_NORM_RE = re.compile(r"[-_.]+")
_EXTRA_MARKER_RE = re.compile(r"\bextra\s*==")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_STDLIB_NAMES: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ()))
_BUILTIN_NAMES: frozenset[str] = frozenset(sys.builtin_module_names)


def _normalize_dist_name(name: str) -> str:
    return _DIST_NORM_RE.sub("-", name.strip()).lower()


def _parse_req_dist_name(req: str) -> str | None:
    if ";" in req:
        base, marker = req.split(";", 1)
        if _EXTRA_MARKER_RE.search(marker):
            return None
    else:
        base = req
    m = _REQ_NAME_RE.match(base)
    if not m:
        return None
    norm = _normalize_dist_name(m.group(1))
    return norm if norm and norm != "local-operator" else None


_INTERPRETER_BOOTSTRAP_MODS: frozenset[str] = frozenset(
    {"_virtualenv", "sitecustomize", "usercustomize"}
)


def _collect_worker_dist_metadata() -> tuple[
    dict[str, str],
    dict[str, list[str]],
    frozenset[str],
    dict[str, list[str]],
    str,
]:
    """Snapshot installed third-party dist versions, pkg mappings, self pkgs, and requires."""
    versions: dict[str, str] = {}
    raw_reqs: dict[str, set[str]] = defaultdict(set)
    for dist in importlib.metadata.distributions():
        raw_name = dist.metadata.get("Name") or ""
        name = _normalize_dist_name(raw_name)
        if not name or name == "local-operator":
            continue
        versions[name] = str(dist.version)
        for req in dist.requires or ():
            dep = _parse_req_dist_name(req)
            if dep and dep != name:
                raw_reqs[name].add(dep)
    dist_requires: dict[str, list[str]] = {
        name: sorted(dep for dep in deps if dep in versions)
        for name, deps in sorted(raw_reqs.items())
        if deps
    }
    dist_requires = {k: v for k, v in dist_requires.items() if v}

    pkg_to_dists: dict[str, list[str]] = {}
    self_pkgs: set[str] = set()
    try:
        raw_pkgs = importlib.metadata.packages_distributions()
    except Exception:
        raw_pkgs = {}
    for pkg, ds in sorted(raw_pkgs.items()):
        if not isinstance(pkg, str) or not pkg:
            continue
        norms = [_normalize_dist_name(d) for d in ds if isinstance(d, str)]
        if any(n == "local-operator" for n in norms):
            self_pkgs.add(pkg)
        mapped = sorted({n for n in norms if n not in ("", "local-operator")})
        if mapped:
            pkg_to_dists[pkg] = mapped

    rows = sorted(versions.items())
    all_hash = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()
    return versions, pkg_to_dists, frozenset(self_pkgs), dist_requires, all_hash


def _collect_stdlib_roots(site_roots: tuple[str, ...]) -> tuple[str, ...]:
    """Collect normalized stdlib directory prefixes (excluding site-packages)."""
    out: list[str] = []
    seen: set[str] = set()
    for key in ("stdlib", "platstdlib"):
        val = sysconfig.get_path(key)
        if not val:
            continue
        for resolved in (_ORIG_NORMPATH(val), _ORIG_NORMPATH(_ORIG_REALPATH(val))):
            if not resolved:
                continue
            prefix = resolved.rstrip(_ORIG_SEP) + _ORIG_SEP
            if prefix not in seen and prefix not in site_roots:
                seen.add(prefix)
                out.append(prefix)
    return tuple(out)


def _collect_site_roots(raw_root: str, real_root: str) -> tuple[str, ...]:
    """Collect normalized site-packages prefixes outside the repository root."""
    candidates: list[str] = []
    for key in ("purelib", "platlib"):
        val = sysconfig.get_path(key)
        if val:
            candidates.append(val)
    try:
        candidates.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            candidates.append(user_site)
    except Exception:
        pass
    out: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        for resolved in (_ORIG_NORMPATH(c), _ORIG_NORMPATH(_ORIG_REALPATH(c))):
            if not resolved or resolved in (raw_root, real_root):
                continue
            prefix = resolved.rstrip(_ORIG_SEP) + _ORIG_SEP
            if prefix not in seen:
                seen.add(prefix)
                out.append(prefix)
    return tuple(out)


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
        "conditional_gates",
        "data_files",
        "dir_deps",
        "third_party_dists",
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
        # Gate module `.py` paths suspended during this test's setup/teardown.
        self.conditional_gates: set[str] = set()
        self.data_files: set[str] = set()
        self.dir_deps: set[str] = set()
        self.third_party_dists: set[str] = set()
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
    __slots__ = (
        "before_mods",
        "data_files",
        "dir_deps",
        "third_party_dists",
        "child_py_files",
        "import_fill_dirs",
        "cyclic_with_parent",
    )

    def __init__(self, before_mods: set[str] | None = None) -> None:
        self.before_mods: set[str] = before_mods if before_mods is not None else set()
        self.data_files: set[str] = set()
        self.dir_deps: set[str] = set()
        self.third_party_dists: set[str] = set()
        # Modules already finalized by nested child import frames so an outer
        # frame never splashes sibling reads onto unrelated inner leaf modules.
        self.child_py_files: set[str] = set()
        # Repo directories probed solely by CPython `FileFinder._fill_cache`;
        # flushed into `dir_deps` if the import fails, misses an attribute,
        # hits a namespace package, probes a dir that didn't yield a repo `.py`,
        # or resolves outside the repo.
        self.import_fill_dirs: set[str] = set()
        # Set when this frame (or a nested descendant) imports a module still
        # being initialized by an enclosing frame; prevents stripping cycle
        # members out of the enclosing frame's cold-import attribution.
        self.cyclic_with_parent: bool = False


class _SharedFixtureDeps:
    __slots__ = (
        "py_files",
        "pep562_roots",
        "pep562_attrs",
        "data_files",
        "dir_deps",
        "third_party_dists",
        "taint_reasons",
    )

    def __init__(self) -> None:
        self.py_files: set[str] = set()
        self.pep562_roots: set[str] = set()
        self.pep562_attrs: set[str] = set()
        self.data_files: set[str] = set()
        self.dir_deps: set[str] = set()
        self.third_party_dists: set[str] = set()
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
        self.raw_root = _ORIG_NORMPATH(_orig_abspath(str(repo_root)))
        self.real_root = _ORIG_NORMPATH(_ORIG_REALPATH(self.raw_root))
        self.raw_prefix = self.raw_root.rstrip(_ORIG_SEP) + _ORIG_SEP
        self.real_prefix = self.real_root.rstrip(_ORIG_SEP) + _ORIG_SEP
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
        self._module_import_dists: dict[str, set[str]] = defaultdict(set)
        # Per-worker third-party dist metadata captured once at startup (before
        # hooks arm) so per-test-file dist pinning stays sound without hashing
        # every unrelated PyPI package into the global `env_key`.
        if not is_controller:
            (
                self._dist_versions,
                self._pkg_to_dists,
                self._self_pkgs,
                self._dist_requires,
                self._all_dists_hash,
            ) = _collect_worker_dist_metadata()
            self._site_roots = _collect_site_roots(self.raw_root, self.real_root)
            self._stdlib_roots = _collect_stdlib_roots(self._site_roots)
        else:
            self._dist_versions = {}
            self._pkg_to_dists = {}
            self._self_pkgs = frozenset()
            self._dist_requires = {}
            self._all_dists_hash = ""
            self._site_roots = ()
            self._stdlib_roots = ()
        self._session_dists: set[str] = set()
        self._session_dists_captured: bool = False
        self._mod_dist_cache: dict[str, tuple[str, ...]] = {}
        self._file_dist_cache: dict[str, tuple[str, ...]] = {}
        # PEP 562 / lazy attribute imports: maps `(mod_rel, attr)` to repo `.py`
        # files resolved when `from mod import attr` first ran.
        self._module_attr_deps: dict[tuple[str, str], set[str]] = defaultdict(set)
        # Per-thread state so background threads keep recording while the main
        # thread executes a suspended ambient reset fixture.
        self._tls = threading.local()

        # Shared session/package-scoped repo fixture dependency tracking.
        self._shared_fixture_deps: dict[tuple[str, str, str], _SharedFixtureDeps] = {}
        self._fixture_stack: list[_SharedFixtureDeps] = []
        # Per-worker deps executed inside `suspend_recording(module_name)`,
        # unioned by `merge_fragments()` iff the gate module lies in a test's
        # expanded closure (covers warm transitive importers).
        self._conditional_deps: dict[str, _SharedFixtureDeps] = {}

        self._current_file: str | None = None
        self._last_monitored_file: str | None = None
        self._events_active: bool = False
        self._orig_find_spec: Any = None
        self._orig_mp_resolve: Any = None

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
        self._orig_loader_exec_module: Any = None
        self._orig_rewrite_exec_module: Any = None
        self._orig_dist_discover: Any = None
        self._orig_dist_at: Any = None
        self._orig_path_dist_init: Any = None
        self._orig_os_open: Any = None
        self._wrapped_os_open: Any = None
        self._os_open_swapped_in_supports_dir_fd: bool = False
        self._orig_fork_exec: Any = None
        self._forkserver_cls: Any = None
        self._orig_forkserver_connect: Any = None
        self._forkserver_mod: Any = None
        self._orig_forkserver_mod_connect: Any = None
        self._installed: bool = False

    def _get_open_dir_fd_stack(self) -> list[tuple[Any, int]]:
        stack = getattr(self._tls, "open_dir_fd_stack", None)
        if stack is None:
            stack = []
            self._tls.open_dir_fd_stack = stack
        return stack

    def _get_import_stack(self) -> list[_ImportFrame]:
        stack = getattr(self._tls, "import_stack", None)
        if stack is None:
            stack = []
            self._tls.import_stack = stack
        return stack

    def _get_cond_stack(self) -> list[_SharedFixtureDeps]:
        stack = getattr(self._tls, "cond_stack", None)
        if stack is None:
            stack = []
            self._tls.cond_stack = stack
        return stack

    def _is_suspended(self) -> bool:
        return getattr(self._tls, "suspend_depth", 0) > 0

    def _push_suspend(self) -> None:
        self._tls.suspend_depth = getattr(self._tls, "suspend_depth", 0) + 1

    def _pop_suspend(self) -> None:
        depth = getattr(self._tls, "suspend_depth", 0)
        self._tls.suspend_depth = depth - 1 if depth > 0 else 0

    def _in_audit_flag(self) -> bool:
        return bool(getattr(self._tls, "in_audit", False))

    def _in_import_hook_flag(self) -> bool:
        return bool(getattr(self._tls, "in_import_hook", False))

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
        raw = _ORIG_FSPATH(path)
        if not _orig_isabs(raw):
            raw = _orig_join(self.raw_root, raw)
        return self._normalize(raw)

    def cwd_rel_path(self, path: str | os.PathLike[str]) -> str | None:
        """Resolve an OS/audit path relative to current working directory."""
        raw = _ORIG_FSPATH(path)
        if not _orig_isabs(raw):
            raw = _orig_abspath(raw)
        return self._normalize(raw)

    def _resolve_module_file(self, mod: Any) -> str | None:
        path = getattr(mod, "__file__", None)
        if not isinstance(path, str) or not path:
            return None
        return self._normalize(path)

    def _record_py_dep(self, cur: str | None, rel: str) -> None:
        if cur is not None:
            self._rec(cur).py_files.add(rel)
            for frame in self._fixture_stack:
                frame.py_files.add(rel)
        for cframe in self._get_cond_stack():
            cframe.py_files.add(rel)

    def _record_pep562_root(self, cur: str | None, rel: str) -> None:
        if cur is not None:
            self._rec(cur).pep562_roots.add(rel)
            for frame in self._fixture_stack:
                frame.pep562_roots.add(rel)
        for cframe in self._get_cond_stack():
            cframe.pep562_roots.add(rel)

    def _record_pep562_attr(self, cur: str | None, mod_rel: str, attr: str) -> None:
        token = f"{mod_rel}::{attr}"
        if cur is not None:
            self._rec(cur).pep562_attrs.add(token)
            for frame in self._fixture_stack:
                frame.pep562_attrs.add(token)
        for cframe in self._get_cond_stack():
            cframe.pep562_attrs.add(token)

    def _record_data_dep(self, cur: str | None, rel: str) -> None:
        if cur is not None:
            self._rec(cur).data_files.add(rel)
            for frame in self._fixture_stack:
                frame.data_files.add(rel)
        for cframe in self._get_cond_stack():
            cframe.data_files.add(rel)
        stack = self._get_import_stack()
        if stack:
            stack[-1].data_files.add(rel)

    def _record_dir_dep(self, cur: str | None, rel: str) -> None:
        if cur is not None:
            self._rec(cur).dir_deps.add(rel)
            for frame in self._fixture_stack:
                frame.dir_deps.add(rel)
        for cframe in self._get_cond_stack():
            cframe.dir_deps.add(rel)
        stack = self._get_import_stack()
        if stack:
            stack[-1].dir_deps.add(rel)

    def _record_dist_dep(self, cur: str | None, dists: tuple[str, ...]) -> None:
        if not dists:
            return
        if cur is not None:
            self._rec(cur).third_party_dists.update(dists)
            for frame in self._fixture_stack:
                frame.third_party_dists.update(dists)
        for cframe in self._get_cond_stack():
            cframe.third_party_dists.update(dists)
        stack = self._get_import_stack()
        if stack:
            stack[-1].third_party_dists.update(dists)

    def _is_site_path(self, path: str) -> bool:
        if not self._site_roots:
            return False
        norm = _ORIG_NORMPATH(path)
        for prefix in self._site_roots:
            if norm.startswith(prefix):
                return True
        return False

    def _is_stdlib_path(self, path: str) -> bool:
        if not self._stdlib_roots:
            return False
        norm = _ORIG_NORMPATH(path)
        if self._is_site_path(norm):
            return False
        for prefix in self._stdlib_roots:
            if norm.startswith(prefix):
                return True
        return False

    def _is_self_or_bootstrap_pkg(self, top: str) -> bool:
        return (
            top in self._self_pkgs
            or top in _INTERPRETER_BOOTSTRAP_MODS
            or top.startswith("__editable___local_operator_")
            or top.startswith("__editable__.local_operator")
        )

    def _classify_external_file(self, fn: str) -> tuple[str, ...]:
        """Map a non-repo Python file path to third-party dist tokens (memoized)."""
        cached = self._file_dist_cache.get(fn)
        if cached is not None:
            return cached
        res: tuple[str, ...] = ()
        norm = _ORIG_NORMPATH(fn)
        for prefix in self._site_roots:
            if norm.startswith(prefix):
                tail = norm[len(prefix) :]
                first = tail.split(_ORIG_SEP, 1)[0]
                top = first[:-3] if first.endswith(".py") else first.split(".", 1)[0]
                mapped = self._pkg_to_dists.get(top)
                if mapped:
                    res = tuple(mapped)
                elif self._is_self_or_bootstrap_pkg(top):
                    res = ()
                else:
                    res = ("*",)
                break
        if len(self._file_dist_cache) < 32768:
            self._file_dist_cache[fn] = res
        return res

    def _classify_external_module(
        self,
        mod_name: str | None,
        mod: Any | None,
        *,
        allow_metadata_wildcard: bool = True,
    ) -> tuple[str, ...]:
        """Map a non-repo module object/name to third-party dist tokens."""
        if not isinstance(mod_name, str) or not mod_name:
            return ()
        # Never read or populate `_mod_dist_cache` when `mod is None`: without a
        # live module object (`__file__` / `__path__`), external modules outside
        # `pkg_to_dists` cannot be distinguished from stdlib/unresolved names and
        # would poison subsequent real imports with `()`.
        if allow_metadata_wildcard and mod is not None:
            cached = self._mod_dist_cache.get(mod_name)
            if cached is not None:
                return cached
        top = mod_name.split(".", 1)[0]
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        is_site = isinstance(mod_file, str) and bool(mod_file) and self._is_site_path(mod_file)
        if not is_site and mod is not None:
            mpath = getattr(mod, "__path__", None)
            if mpath is not None:
                try:
                    for entry in mpath:
                        if isinstance(entry, str) and self._is_site_path(entry):
                            is_site = True
                            break
                except Exception:
                    pass
        mapped = self._pkg_to_dists.get(top)
        res: tuple[str, ...] = ()
        if mapped:
            # Prefer real stdlib over a same-named backport unless loaded from site-packages.
            if top in _STDLIB_NAMES and isinstance(mod_file, str) and not is_site:
                res = ()
            else:
                res = tuple(mapped)
        elif self._is_self_or_bootstrap_pkg(top):
            res = ()
        elif is_site:
            # Aliased modules (e.g. `python -m pytest` -> `__main__` with
            # `__file__ = .../site-packages/pytest/__main__.py`) still resolve
            # via their site-packages path before failing closed to `"*"`.
            if isinstance(mod_file, str) and mod_file:
                res = self._classify_external_file(mod_file)
            else:
                res = ("*",)
        elif top == "__main__" and not allow_metadata_wildcard:
            # Console-script pytest launcher (`.../bin/pytest`) is already
            # covered by `pytest` in global `env_key` harness dists.
            res = ()
        elif (
            top in ("__main__", "__mp_main__")
            and isinstance(mod_file, str)
            and mod_file
            and mod_file == getattr(sys.modules.get("__main__"), "__file__", None)
            and os.path.basename(mod_file) in ("pytest", "py.test")
        ):
            # `multiprocessing` aliases console-script `pytest` (`__main__`) as
            # `__mp_main__`; already pinned by `pytest` in global harness dists.
            res = ()
        elif (
            top not in _STDLIB_NAMES
            and top not in _BUILTIN_NAMES
            and isinstance(mod_file, str)
            and mod_file not in ("", "built-in", "frozen")
            and not self._is_stdlib_path(mod_file)
        ):
            # Non-repo, non-stdlib file outside recognized site/stdlib roots: fail closed.
            res = ("*",)
        if allow_metadata_wildcard and mod is not None and len(self._mod_dist_cache) < 16384:
            self._mod_dist_cache[mod_name] = res
        return res

    def _is_repo_python_top(self, top: str) -> bool:
        """Return True iff repo root defines a Python module/package named ``top``."""
        if top in self._self_pkgs:
            return True
        if _orig_isfile(_orig_join(self.raw_root, f"{top}.py")) or _orig_isfile(
            _orig_join(_orig_join(self.raw_root, top), "__init__.py")
        ):
            return True
        top_dir = _orig_join(self.raw_root, top)
        if not _orig_isdir(top_dir):
            return False
        prev_audit = self._in_audit_flag()
        self._tls.in_audit = True
        try:
            for entry in _ORIG_SCANDIR(top_dir):
                if entry.name.endswith(".py") and entry.is_file():
                    return True
                if entry.is_dir() and _orig_isfile(_orig_join(entry.path, "__init__.py")):
                    return True
        except OSError:
            return False
        finally:
            self._tls.in_audit = prev_audit
        return False

    def _record_failed_external_import(
        self, name: Any, globals_dict: Any, level: Any, cur: str | None
    ) -> None:
        """Record external dist/missing-pkg token when an import or find_spec fails."""
        full = self._resolve_import_target_name(name, globals_dict, level)
        if not full:
            return
        top = full.split(".", 1)[0]
        if not top or top in _STDLIB_NAMES or top in _BUILTIN_NAMES:
            return
        # Skip genuine repo top-level Python modules/packages (already tracked
        # via repo dir_deps), without colliding with non-Python dirs like `packaging/`.
        if self._is_repo_python_top(top):
            return
        mapped = self._pkg_to_dists.get(top)
        if mapped:
            if "." in full:
                # Failed submodule import under an installed package/namespace
                # (e.g. `import opentelemetry.sdk` when only `opentelemetry-api`
                # is installed): pin both current providers and `!pkg:<top>` so
                # installing a sibling namespace dist invalidates the cache.
                self._record_dist_dep(cur, (*mapped, f"!pkg:{top}"))
            else:
                self._record_dist_dep(cur, tuple(mapped))
        else:
            self._record_dist_dep(cur, (f"!pkg:{top}",))

    def _record_missing_external_fromlist(self, mod: Any, fromlist: Any, cur: str | None) -> None:
        """Record ``!pkg:<top>`` when an external ``from pkg import attr`` misses.

        CPython's ``_handle_fromlist`` swallows ``ModuleNotFoundError`` for
        missing submodules (raising ``ImportError`` only later in ``IMPORT_FROM``),
        so ``from opentelemetry import sdk`` returns normally from ``__import__``
        without entering the ``import_failed`` branch.
        """
        if not fromlist or not isinstance(mod, types.ModuleType):
            return
        mod_name = getattr(mod, "__name__", None)
        if not isinstance(mod_name, str) or not mod_name:
            return
        top = mod_name.split(".", 1)[0]
        if (
            not top
            or top in _STDLIB_NAMES
            or top in _BUILTIN_NAMES
            or self._is_self_or_bootstrap_pkg(top)
            or self._is_repo_python_top(top)
        ):
            return
        if not isinstance(fromlist, (tuple, list)):
            self._record_dist_dep(cur, (f"!pkg:{top}",))
            return
        mod_dict = mod.__dict__ if isinstance(getattr(mod, "__dict__", None), dict) else {}
        for attr in fromlist:
            if not isinstance(attr, str) or attr == "*":
                continue
            if attr in mod_dict:
                continue
            if getattr(mod, attr, _UNSET) is not _UNSET:
                continue
            if f"{mod_name}.{attr}" in sys.modules:
                continue
            self._record_dist_dep(cur, (f"!pkg:{top}",))
            return

    def capture_session_dists(self) -> None:
        """Snapshot third-party dists already loaded in ``sys.modules`` before tests run."""
        if self.is_controller or self._session_dists_captured:
            return
        self._session_dists_captured = True
        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not isinstance(mod_name, str):
                continue
            if self._resolve_module_file(mod) is not None:
                continue
            if getattr(mod, "__file__", None) is None and self._collect_module_package_dirs(
                mod, set()
            ):
                continue
            dists = self._classify_external_module(mod_name, mod, allow_metadata_wildcard=False)
            if dists:
                self._session_dists.update(dists)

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
        self._orig_find_spec = importlib.util.find_spec
        builtins.__import__ = self._wrap_builtin_import(self._orig_builtin_import)
        importlib.import_module = self._wrap_import_module(self._orig_import_module)
        importlib.util.find_spec = self._wrap_find_spec(self._orig_find_spec)
        if _pytest_monkeypatch is not None:
            self._orig_mp_resolve = _pytest_monkeypatch.resolve
            _pytest_monkeypatch.resolve = self._wrap_mp_resolve(self._orig_mp_resolve)
        loader_cls = (
            getattr(_importlib_bootstrap_external, "_LoaderBasics", None)
            if _importlib_bootstrap_external is not None
            else None
        )
        if loader_cls is not None:
            self._orig_loader_exec_module = loader_cls.exec_module
            loader_cls.exec_module = self._wrap_exec_module(self._orig_loader_exec_module)
        if _pytest_assertion_rewrite is not None and hasattr(
            _pytest_assertion_rewrite, "AssertionRewritingHook"
        ):
            rw_cls = _pytest_assertion_rewrite.AssertionRewritingHook
            self._orig_rewrite_exec_module = rw_cls.exec_module
            rw_cls.exec_module = self._wrap_exec_module(self._orig_rewrite_exec_module)
        self._orig_dist_discover = importlib.metadata.Distribution.__dict__.get("discover")
        if self._orig_dist_discover is not None:
            dist_cls: Any = importlib.metadata.Distribution
            dist_cls.discover = self._wrap_dist_discover(self._orig_dist_discover)
        self._orig_dist_at = importlib.metadata.Distribution.__dict__.get("at")
        if self._orig_dist_at is not None:
            dist_cls = importlib.metadata.Distribution
            dist_cls.at = self._wrap_dist_at(self._orig_dist_at)
        self._orig_path_dist_init = importlib.metadata.PathDistribution.__dict__.get("__init__")
        if self._orig_path_dist_init is not None:
            pdist_cls: Any = importlib.metadata.PathDistribution
            pdist_cls.__init__ = self._wrap_path_dist_init(self._orig_path_dist_init)
        supports_dir_fd = getattr(os, "supports_dir_fd", None)
        if isinstance(supports_dir_fd, set) and os.open in supports_dir_fd:
            # Python's `sys.audit("open", path, mode, flags)` omits `dir_fd`, so
            # bare relative filenames opened via `os.open(..., dir_fd=tmp_fd)`
            # would otherwise be resolved against CWD (repo root) and falsely
            # taint clean tests as `repo_write:open`, while `dir_fd=repo_fd`
            # opens under `chdir(tmp)` would silently miss repo reads/writes.
            # Swap `_orig_os_open` -> `wrapped_open` (1-for-1) in
            # `os.supports_dir_fd` so both identity checks
            # (`os.open in os.supports_dir_fd`) and subtraction/name checks
            # (`os.supports_dir_fd - {os.open}`) preserve exact stock parity.
            self._orig_os_open = os.open
            wrapped_open = self._wrap_os_open(self._orig_os_open)
            os.open = wrapped_open
            self._wrapped_os_open = wrapped_open
            supports_dir_fd.discard(self._orig_os_open)
            supports_dir_fd.add(wrapped_open)
            self._os_open_swapped_in_supports_dir_fd = True
        if _posixsubprocess is not None and hasattr(_posixsubprocess, "fork_exec"):
            # `multiprocessing` spawn/forkserver calls `_posixsubprocess.fork_exec`
            # directly without firing `subprocess.Popen` or `os.fork` audit events.
            self._orig_fork_exec = _posixsubprocess.fork_exec
            _posixsubprocess.fork_exec = self._wrap_fork_exec(self._orig_fork_exec)
        self._ensure_forkserver_hooked()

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
        self._tls.suspend_depth = 0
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
        if self._orig_find_spec is not None:
            importlib.util.find_spec = self._orig_find_spec
            self._orig_find_spec = None
        if self._orig_mp_resolve is not None and _pytest_monkeypatch is not None:
            _pytest_monkeypatch.resolve = self._orig_mp_resolve
            self._orig_mp_resolve = None
        if self._orig_loader_exec_module is not None and _importlib_bootstrap_external is not None:
            loader_cls = getattr(_importlib_bootstrap_external, "_LoaderBasics", None)
            if loader_cls is not None:
                loader_cls.exec_module = self._orig_loader_exec_module
            self._orig_loader_exec_module = None
        if self._orig_rewrite_exec_module is not None and _pytest_assertion_rewrite is not None:
            _pytest_assertion_rewrite.AssertionRewritingHook.exec_module = (
                self._orig_rewrite_exec_module
            )
            self._orig_rewrite_exec_module = None
        if self._orig_dist_discover is not None:
            dist_cls: Any = importlib.metadata.Distribution
            dist_cls.discover = self._orig_dist_discover
            self._orig_dist_discover = None
        if self._orig_dist_at is not None:
            dist_cls = importlib.metadata.Distribution
            dist_cls.at = self._orig_dist_at
            self._orig_dist_at = None
        if self._orig_path_dist_init is not None:
            pdist_cls: Any = importlib.metadata.PathDistribution
            pdist_cls.__init__ = self._orig_path_dist_init
            self._orig_path_dist_init = None
        if self._orig_os_open is not None:
            os.open = self._orig_os_open
            if self._os_open_swapped_in_supports_dir_fd and self._wrapped_os_open is not None:
                supports_dir_fd = getattr(os, "supports_dir_fd", None)
                if isinstance(supports_dir_fd, set):
                    supports_dir_fd.discard(self._wrapped_os_open)
                    supports_dir_fd.add(self._orig_os_open)
            self._orig_os_open = None
            self._wrapped_os_open = None
            self._os_open_swapped_in_supports_dir_fd = False
        if self._orig_fork_exec is not None and _posixsubprocess is not None:
            _posixsubprocess.fork_exec = self._orig_fork_exec
            self._orig_fork_exec = None
        if self._orig_forkserver_connect is not None and self._forkserver_cls is not None:
            self._forkserver_cls.connect_to_new_process = self._orig_forkserver_connect
            self._forkserver_cls = None
            self._orig_forkserver_connect = None
        if self._orig_forkserver_mod_connect is not None and self._forkserver_mod is not None:
            self._forkserver_mod.connect_to_new_process = self._orig_forkserver_mod_connect
            self._forkserver_mod = None
            self._orig_forkserver_mod_connect = None
        open_stack = getattr(self._tls, "open_dir_fd_stack", None)
        if open_stack is not None:
            open_stack.clear()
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
        if cur is None:
            return None
        if self._is_suspended():
            cond_stack = self._get_cond_stack()
            if cond_stack:
                fn = code.co_filename
                if isinstance(fn, str) and fn.endswith(".py"):
                    rel = self._path_cache.get(fn, _UNSET)
                    if rel is _UNSET:
                        rel = self._normalize(fn)
                    if rel is not None:
                        for cframe in cond_stack:
                            cframe.py_files.add(rel)
                    else:
                        ext_dists = self._classify_external_file(fn)
                        if ext_dists:
                            for cframe in cond_stack:
                                cframe.third_party_dists.update(ext_dists)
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
            else:
                ext_dists = self._classify_external_file(fn)
                if ext_dists:
                    self._record_dist_dep(cur, ext_dists)
        return sys.monitoring.DISABLE

    def _bubble_module_import_reads(self, mrel: str, mod_name: str | None = None) -> None:
        """Bubble cold-import reads into the enclosing frame and detect cycles."""
        stack = self._get_import_stack()
        if not stack:
            return
        parent = stack[-1]
        if mrel in self._module_import_data:
            parent.data_files |= self._module_import_data[mrel]
        if mrel in self._module_import_dirs:
            parent.dir_deps |= self._module_import_dirs[mrel]
        if mrel in self._module_import_dists:
            parent.third_party_dists |= self._module_import_dists[mrel]
        # Cyclic import detection: only couple when `mod_name` was entered in
        # enclosing frame `stack[k]` (absent from `stack[k].before_mods` AND
        # already present in `stack[k + 1].before_mods`) and is either still
        # initializing (`spec._initializing` is True/unknown) or unfinalized by
        # a child frame while `stack[k]` holds buffered reads.
        if isinstance(mod_name, str) and mod_name and len(stack) >= 2:
            loaded_mod = sys.modules.get(mod_name)
            spec = getattr(loaded_mod, "__spec__", None) if loaded_mod is not None else None
            is_init = True if spec is None else bool(getattr(spec, "_initializing", True))
            for k in range(len(stack) - 1):
                if mod_name not in stack[k].before_mods and mod_name in stack[k + 1].before_mods:
                    if is_init or (
                        mrel not in stack[k].child_py_files
                        and (stack[k].data_files or stack[k].dir_deps or stack[k].third_party_dists)
                    ):
                        for j in range(k + 1, len(stack)):
                            stack[j].cyclic_with_parent = True
                    break

    def _record_module_and_ancestors(
        self,
        mod: Any,
        cur: str | None,
        *,
        mark_root: bool = False,
        mark_ancestors_root: bool = False,
    ) -> str | None:
        mod_name = getattr(mod, "__name__", None)
        rel = self._resolve_module_file(mod)
        has_cond = bool(self._get_cond_stack())
        if rel is not None and rel.endswith(".py"):
            if cur is not None or has_cond:
                self._record_py_dep(cur, rel)
                if mark_root:
                    self._record_pep562_root(cur, rel)
            self._bubble_module_import_reads(rel, mod_name if isinstance(mod_name, str) else None)
        elif isinstance(mod, types.ModuleType) and getattr(mod, "__file__", None) is None:
            # Warm/cold PEP 420 namespace packages inside the repo carry no
            # `.py` file; record their own and parent package repo dirs so
            # adding `ns.py` or `ns/__init__.py` invalidates cached consumers.
            ns_dirs: set[str] = set()
            if self._collect_module_package_dirs(mod, ns_dirs):
                if isinstance(mod_name, str) and "." in mod_name:
                    parent_mod = sys.modules.get(mod_name.rsplit(".", 1)[0])
                    if parent_mod is not None:
                        self._collect_module_package_dirs(parent_mod, ns_dirs)
                for drel in list(ns_dirs):
                    parent_dir = _posix_dirname(drel)
                    if parent_dir:
                        ns_dirs.add(parent_dir)
                for drel in ns_dirs:
                    self._record_dir_dep(cur, drel)
            else:
                ext_dists = self._classify_external_module(mod_name, mod)
                if ext_dists:
                    self._record_dist_dep(cur, ext_dists)
        elif rel is None:
            ext_dists = self._classify_external_module(mod_name, mod)
            if ext_dists:
                self._record_dist_dep(cur, ext_dists)
        if isinstance(mod_name, str) and "." in mod_name:
            parts = mod_name.split(".")
            for k in range(1, len(parts)):
                anc_name = ".".join(parts[:k])
                parent = sys.modules.get(anc_name)
                if parent is not None:
                    prel = self._resolve_module_file(parent)
                    if prel is not None and prel.endswith(".py"):
                        if cur is not None or has_cond:
                            self._record_py_dep(cur, prel)
                            if mark_ancestors_root:
                                self._record_pep562_root(cur, prel)
                        self._bubble_module_import_reads(prel, anc_name)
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
        if mod is None:
            return
        has_cond = bool(self._get_cond_stack())
        if cur is None and not self._get_import_stack() and not has_cond:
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
            mod_dict = mod.__dict__ if isinstance(getattr(mod, "__dict__", None), dict) else {}
            for attr in fromlist:
                if not isinstance(attr, str) or attr == "*":
                    if (
                        (cur is not None or has_cond)
                        and mod_rel is not None
                        and mod_rel.endswith(".py")
                    ):
                        self._record_pep562_root(cur, mod_rel)
                    continue
                if mod_rel is not None and new_py_files:
                    self._module_attr_deps[(mod_rel, attr)] |= new_py_files
                sub = mod_dict[attr] if attr in mod_dict else getattr(mod, attr, _UNSET)
                if sub is _UNSET:
                    # CPython resolves half-initialized cyclic submodules from
                    # `sys.modules["pkg.attr"]` before `setattr(pkg, attr, sub)`.
                    mod_name = getattr(mod, "__name__", None)
                    if isinstance(mod_name, str) and mod_name:
                        sub = sys.modules.get(f"{mod_name}.{attr}", _UNSET)
                if sub is _UNSET:
                    if (
                        (cur is not None or has_cond)
                        and mod_rel is not None
                        and mod_rel.endswith(".py")
                    ):
                        self._record_pep562_attr(cur, mod_rel, attr)
                    continue
                is_sub_module = isinstance(sub, types.ModuleType)
                sub_rel = self._record_module_and_ancestors(sub, cur, mark_root=is_sub_module)
                if sub_rel is not None and sub_rel.endswith(".py") and mod_rel is not None:
                    self._module_attr_deps[(mod_rel, attr)].add(sub_rel)
                elif (
                    (cur is not None or has_cond)
                    and mod_rel is not None
                    and mod_rel.endswith(".py")
                ):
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
                if (cur is not None or has_cond) and mod_rel is not None:
                    for extra in self._module_attr_deps.get((mod_rel, attr), ()):
                        self._record_py_dep(cur, extra)

    @staticmethod
    def _resolve_import_target_name(name: Any, globals_dict: Any, level: Any) -> str | None:
        """Resolve an absolute/relative import name to its dotted target module name."""
        if (
            not isinstance(name, str)
            or not isinstance(level, int)
            or isinstance(level, bool)
            or level < 0
        ):
            return None
        if level == 0:
            return name or None
        pkg = globals_dict.get("__package__") if isinstance(globals_dict, dict) else None
        if not isinstance(pkg, str) or not pkg:
            return None
        if level == 1:
            return f"{pkg}.{name}" if name else pkg
        parts = pkg.split(".")
        up = level - 1
        if up >= len(parts):
            return None
        base = ".".join(parts[:-up])
        return f"{base}.{name}" if name else base

    def _collect_module_package_dirs(self, mod: Any, out: set[str]) -> bool:
        """Collect repo package directories owned by ``mod`` into ``out``."""
        found = False
        prel = self._resolve_module_file(mod)
        if prel is not None and prel.endswith("/__init__.py"):
            pdir = prel[: -len("/__init__.py")]
            if pdir:
                out.add(pdir)
                found = True
        mod_path = getattr(mod, "__path__", None)
        if mod_path is not None:
            for entry in mod_path:
                if isinstance(entry, (str, _ORIG_PATHLIKE)):
                    raw = _ORIG_FSPATH(entry)
                    if isinstance(raw, str):
                        drel = self._normalize(raw)
                        if drel is not None:
                            out.add(drel)
                            found = True
        return found

    def _collect_repo_sys_path_dirs(self, out: set[str]) -> None:
        """Collect repo directories on ``sys.path`` for bare top-level shadowing."""
        for entry in sys.path:
            if not isinstance(entry, (str, _ORIG_PATHLIKE)):
                continue
            raw = _ORIG_FSPATH(entry)
            if not isinstance(raw, str):
                continue
            if raw == "":
                drel = self.cwd_rel_path(_ORIG_GETCWD())
            else:
                drel = self._normalize(_orig_abspath(raw))
            if drel is not None:
                out.add(drel)

    def _collect_failed_import_dirs(
        self, name: Any, globals_dict: Any, level: Any, out: set[str]
    ) -> None:
        """Collect repo parent package / ``sys.path`` dirs for a failed or missing lookup."""
        full = self._resolve_import_target_name(name, globals_dict, level)
        if not full:
            return
        if "." not in full:
            self._collect_repo_sys_path_dirs(out)
            return
        parts = full.split(".")
        for k in range(len(parts), 0, -1):
            cand = ".".join(parts[:k])
            parent_mod = sys.modules.get(cand)
            if parent_mod is not None and self._collect_module_package_dirs(parent_mod, out):
                # Also add any deeper namespace subdirectory already present on disk.
                for j in range(k + 1, len(parts)):
                    sub_rel = "/".join(parts[:j])
                    sub_abs = _orig_join(self.raw_root, sub_rel)
                    if _orig_isdir(sub_abs):
                        norm_sub = self._normalize(sub_abs)
                        if norm_sub is not None:
                            out.add(norm_sub)
                return
        # Parent package itself wasn't imported yet (e.g. cold `find_spec`).
        for k in range(len(parts) - 1, 0, -1):
            sub_rel = "/".join(parts[:k])
            sub_abs = _orig_join(self.raw_root, sub_rel)
            if _orig_isdir(sub_abs):
                norm_sub = self._normalize(sub_abs)
                if norm_sub is not None:
                    out.add(norm_sub)
        self._collect_repo_sys_path_dirs(out)

    def _needs_fromlist_dir_flush(self, mod: Any, fromlist: Any, out_dirs: set[str]) -> bool:
        """Return True iff ``fromlist`` could hide a missing, wildcard, or namespace entry.

        Handles CPython's ``_handle_fromlist`` swallowing ``ModuleNotFoundError``
        for ``from pkg import missing_submod`` (raising ``ImportError`` only later
        in ``IMPORT_FROM``), PEP 420 namespace submodules, ``from pkg import *``,
        and non-sequence ``fromlist`` iterables (sets / single-use iterators).
        """
        if not fromlist:
            return False
        if not isinstance(fromlist, (tuple, list)):
            self._collect_module_package_dirs(mod, out_dirs)
            return True
        mod_dict = mod.__dict__ if isinstance(getattr(mod, "__dict__", None), dict) else {}
        needs_flush = False
        for attr in fromlist:
            if not isinstance(attr, str):
                self._collect_module_package_dirs(mod, out_dirs)
                needs_flush = True
                continue
            if attr == "*":
                exported = mod_dict.get("__all__")
                if isinstance(exported, (tuple, list, set, frozenset)):
                    for name in exported:
                        if not isinstance(name, str) or name not in mod_dict:
                            self._collect_module_package_dirs(mod, out_dirs)
                            needs_flush = True
                            break
                        val = mod_dict[name]
                        if (
                            isinstance(val, types.ModuleType)
                            and self._resolve_module_file(val) is None
                        ):
                            self._collect_module_package_dirs(mod, out_dirs)
                            self._collect_module_package_dirs(val, out_dirs)
                            needs_flush = True
                elif exported is not None:
                    self._collect_module_package_dirs(mod, out_dirs)
                    needs_flush = True
                for val in mod_dict.values():
                    if isinstance(val, types.ModuleType) and self._resolve_module_file(val) is None:
                        self._collect_module_package_dirs(mod, out_dirs)
                        self._collect_module_package_dirs(val, out_dirs)
                        needs_flush = True
                continue
            sub = mod_dict[attr] if attr in mod_dict else getattr(mod, attr, _UNSET)
            if sub is _UNSET:
                mod_name = getattr(mod, "__name__", None)
                if isinstance(mod_name, str) and mod_name:
                    sub = sys.modules.get(f"{mod_name}.{attr}", _UNSET)
            if sub is _UNSET:
                self._collect_module_package_dirs(mod, out_dirs)
                needs_flush = True
            elif isinstance(sub, types.ModuleType) and self._resolve_module_file(sub) is None:
                self._collect_module_package_dirs(mod, out_dirs)
                self._collect_module_package_dirs(sub, out_dirs)
                needs_flush = True
        return needs_flush

    @staticmethod
    def _py_owning_dirs(py_files: set[str]) -> set[str]:
        dirs: set[str] = set()
        for rel in py_files:
            parent = _posix_dirname(rel)
            if parent:
                dirs.add(parent)
                if rel.endswith("/__init__.py"):
                    grandparent = _posix_dirname(parent)
                    if grandparent:
                        dirs.add(grandparent)
        return dirs

    def _finalize_import_frame(
        self,
        frame: _ImportFrame,
        before_mods: set[str],
        cur: str | None,
        *,
        flush_fill_dirs: bool = False,
        resolved_py_files: set[str] | None = None,
        extra_own_py: str | None = None,
    ) -> set[str]:
        new_py_files: set[str] = set()
        if extra_own_py is not None:
            new_py_files.add(extra_own_py)
            if cur is not None:
                self._record_py_dep(cur, extra_own_py)
        has_repo_ns_pkg = False
        for mod_name in set(sys.modules) - before_mods:
            loaded = sys.modules.get(mod_name)
            if loaded is None:
                continue
            mrel = self._resolve_module_file(loaded)
            if mrel is not None and mrel.endswith(".py"):
                new_py_files.add(mrel)
                if cur is not None:
                    self._record_py_dep(cur, mrel)
            elif getattr(loaded, "__file__", None) is None:
                ns_dirs: set[str] = set()
                if self._collect_module_package_dirs(loaded, ns_dirs):
                    has_repo_ns_pkg = True
                    frame.import_fill_dirs |= ns_dirs
                else:
                    ext_dists = self._classify_external_module(mod_name, loaded)
                    if ext_dists:
                        frame.third_party_dists.update(ext_dists)
                        self._record_dist_dep(cur, ext_dists)
            elif mrel is None:
                ext_dists = self._classify_external_module(mod_name, loaded)
                if ext_dists:
                    frame.third_party_dists.update(ext_dists)
                    self._record_dist_dep(cur, ext_dists)
        to_flush: set[str] = set()
        if frame.import_fill_dirs:
            if flush_fill_dirs or has_repo_ns_pkg:
                to_flush = set(frame.import_fill_dirs)
            else:
                # Flush any dir probed by `FileFinder._fill_cache` that did NOT
                # directly yield a resolved repo `.py` module (e.g. an earlier
                # negative `sys.path` entry that could shadow the winner).
                owned = self._py_owning_dirs(
                    new_py_files | (resolved_py_files if resolved_py_files else set())
                )
                to_flush = frame.import_fill_dirs - owned
            if to_flush:
                frame.dir_deps |= to_flush
                for drel in to_flush:
                    self._record_dir_dep(cur, drel)
        # Attribute frame-level reads only to modules finalized directly by THIS
        # frame (`new_py_files - frame.child_py_files`), never splashing sibling
        # reads back onto unrelated inner leaf modules (or ancestor `__init__.py`
        # packages) whose own `exec_module` / child frames already recorded their
        # exact cold-import dependencies.
        own_py_files = new_py_files - frame.child_py_files
        if own_py_files and (frame.data_files or frame.dir_deps or frame.third_party_dists):
            for mrel in own_py_files:
                if frame.data_files:
                    self._module_import_data[mrel] |= frame.data_files
                if frame.dir_deps:
                    self._module_import_dirs[mrel] |= frame.dir_deps
                if frame.third_party_dists:
                    self._module_import_dists[mrel] |= frame.third_party_dists
        # Path-resolution shadowing dirs flushed during `_find_spec` (before
        # `exec_module`) still belong to the resolved module(s) even when every
        # loaded `.py` file finalized inside its own `exec_module` child frame.
        if to_flush and resolved_py_files:
            for mrel in resolved_py_files:
                self._module_import_dirs[mrel] |= to_flush
        stack = self._get_import_stack()
        if stack:
            parent = stack[-1]
            if not frame.cyclic_with_parent:
                parent.child_py_files |= new_py_files
            if frame.data_files or frame.dir_deps or frame.third_party_dists:
                # Always bubble reads up to the enclosing import frame so parent
                # modules (`pkg/a.py`) inherit cold-import reads from nested
                # imports (`pkg/b.py`), even when `new_py_files` is non-empty.
                parent.data_files |= frame.data_files
                parent.dir_deps |= frame.dir_deps
                parent.third_party_dists |= frame.third_party_dists
        return new_py_files

    def _wrap_exec_module(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_exec_module(loader_self: Any, module: Any) -> Any:
            if getattr(module, "__name__", None) == "multiprocessing.forkserver":
                res = orig(loader_self, module)
                self._ensure_forkserver_hooked()
                return res
            cur = self._current_file
            # Stay active for repo `.py` modules once `capture_session_dists()`
            # has latched (even while `cur is None` between test files) so later
            # subdir `conftest.py` cold-imports still populate `_module_import_dists`.
            if self._in_import_hook_flag() or (cur is None and not self._session_dists_captured):
                return orig(loader_self, module)
            rel = self._resolve_module_file(module)
            if rel is None or not rel.endswith(".py"):
                return orig(loader_self, module)
            stack = self._get_import_stack()
            mod_name = getattr(module, "__name__", None)
            before_mods = set(sys.modules)
            # `_load_unlocked` inserts `module` into `sys.modules` before calling
            # `exec_module`, so discard `mod_name` from `before_mods` to make this
            # frame match normal import-frame semantics (including cycle detection).
            if isinstance(mod_name, str) and mod_name:
                before_mods.discard(mod_name)
            frame = _ImportFrame(before_mods)
            stack.append(frame)
            exec_failed = False
            try:
                return orig(loader_self, module)
            except BaseException:
                exec_failed = True
                raise
            finally:
                if stack and stack[-1] is frame:
                    stack.pop()
                self._tls.in_import_hook = True
                try:
                    eff_cur = None if self._is_suspended() else self._current_file
                    self._finalize_import_frame(
                        frame,
                        before_mods,
                        eff_cur,
                        flush_fill_dirs=False,
                        resolved_py_files={rel},
                        extra_own_py=None if exec_failed else rel,
                    )
                except Exception:
                    pass
                finally:
                    self._tls.in_import_hook = False

        return _tracked_exec_module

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
        target_name = _DependencyRecorder._resolve_import_target_name(name, globals_dict, level)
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
            stack = self._get_import_stack()
            cond_stack = self._get_cond_stack()
            if self._in_import_hook_flag() or (cur is None and not stack and not cond_stack):
                return orig(name, globals, locals, fromlist, level)
            suspended = self._is_suspended()
            eff_cur = None if (suspended or cur is None) else cur

            # Ultra-fast warm path: avoids copying `sys.modules` (3,000+ keys)
            # on repeated function-local imports (100k+ calls per shard).
            target_name, warm_mod, fl_tuple = self._resolve_warm_import_target(
                name, globals, fromlist, level
            )
            if warm_mod is not None and fl_tuple is not None:
                if (suspended or cur is None) and not stack and not cond_stack:
                    return orig(name, globals, locals, fromlist, level)
                key = (target_name, fl_tuple)
                if (
                    not suspended
                    and cur is not None
                    and not stack
                    and not self._fixture_stack
                    and self._cur_recorded_imports.get(key) is warm_mod
                ):
                    return orig(name, globals, locals, fromlist, level)
                mod = orig(name, globals, locals, fromlist, level)
                self._tls.in_import_hook = True
                try:
                    self._record_loaded_module(warm_mod, fl_tuple, eff_cur, _EMPTY_STR_SET)
                    if mod is not warm_mod:
                        self._record_loaded_module(mod, fl_tuple, eff_cur, _EMPTY_STR_SET)
                    if not suspended and cur is not None and not stack and not self._fixture_stack:
                        self._cur_recorded_imports[key] = warm_mod
                except Exception:
                    pass
                finally:
                    self._tls.in_import_hook = False
                return mod

            # Cold path (still tracked with `eff_cur=None` when suspended so
            # `_module_import_data`/`_dirs` stay populated for later tests).
            before_mods = set(sys.modules)
            frame = _ImportFrame(before_mods)
            stack.append(frame)
            import_failed = False
            try:
                mod = orig(name, globals, locals, fromlist, level)
            except BaseException:
                import_failed = True
                raise
            finally:
                if stack and stack[-1] is frame:
                    stack.pop()
                if import_failed:
                    self._tls.in_import_hook = True
                    try:
                        fail_cur = None if self._is_suspended() else self._current_file
                        self._collect_failed_import_dirs(
                            name, globals, level, frame.import_fill_dirs
                        )
                        self._record_failed_external_import(name, globals, level, fail_cur)
                        self._finalize_import_frame(
                            frame, before_mods, fail_cur, flush_fill_dirs=True
                        )
                    except Exception:
                        pass
                    finally:
                        self._tls.in_import_hook = False
            self._tls.in_import_hook = True
            try:
                eff_cur = None if self._is_suspended() else self._current_file
                resolved_name = self._resolve_import_target_name(name, globals, level)
                target = (
                    sys.modules.get(resolved_name)
                    if (resolved_name and resolved_name in sys.modules)
                    else mod
                )
                target_rel = self._resolve_module_file(target)
                resolved_py: set[str] = set()
                if target_rel is not None and target_rel.endswith(".py"):
                    resolved_py.add(target_rel)
                if fromlist and isinstance(fromlist, (tuple, list)) and target is not None:
                    tdict = (
                        target.__dict__
                        if isinstance(getattr(target, "__dict__", None), dict)
                        else {}
                    )
                    for attr in fromlist:
                        if isinstance(attr, str) and attr != "*" and attr in tdict:
                            srel = self._resolve_module_file(tdict[attr])
                            if srel is not None and srel.endswith(".py"):
                                resolved_py.add(srel)
                extra_dirs: set[str] = set()
                flush_fill = target_rel is None or self._needs_fromlist_dir_flush(
                    target, fromlist, extra_dirs
                )
                if extra_dirs:
                    frame.import_fill_dirs |= extra_dirs
                if target_rel is None and fromlist:
                    self._record_missing_external_fromlist(target, fromlist, eff_cur)
                new_py_files = self._finalize_import_frame(
                    frame,
                    before_mods,
                    eff_cur,
                    flush_fill_dirs=flush_fill,
                    resolved_py_files=resolved_py,
                )
                self._record_loaded_module(mod, fromlist, eff_cur, new_py_files)
                if target is not None and target is not mod:
                    self._record_loaded_module(target, fromlist, eff_cur, new_py_files)
            except Exception:
                pass
            finally:
                self._tls.in_import_hook = False
            return mod

        return _tracked_import

    def _wrap_import_module(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_import_module(name: str, package: str | None = None) -> Any:
            cur = self._current_file
            stack = self._get_import_stack()
            cond_stack = self._get_cond_stack()
            if self._in_import_hook_flag() or (cur is None and not stack and not cond_stack):
                return orig(name, package=package)
            suspended = self._is_suspended()
            eff_cur = None if (suspended or cur is None) else cur
            if isinstance(name, str) and name and not name.startswith("."):
                warm_mod = sys.modules.get(name)
                if warm_mod is not None and type(warm_mod) is types.ModuleType:
                    if (suspended or cur is None) and not stack and not cond_stack:
                        return orig(name, package=package)
                    key = ("import_module", name)
                    if (
                        not suspended
                        and cur is not None
                        and not stack
                        and not self._fixture_stack
                        and self._cur_recorded_imports.get(key) is warm_mod
                    ):
                        return orig(name, package=package)
                    mod = orig(name, package=package)
                    self._tls.in_import_hook = True
                    try:
                        self._record_loaded_module(
                            mod,
                            (),
                            eff_cur,
                            _EMPTY_STR_SET,
                            mark_ancestors_when_bare=False,
                        )
                        if (
                            not suspended
                            and cur is not None
                            and not stack
                            and not self._fixture_stack
                        ):
                            self._cur_recorded_imports[key] = mod
                    except Exception:
                        pass
                    finally:
                        self._tls.in_import_hook = False
                    return mod
            before_mods = set(sys.modules)
            frame = _ImportFrame(before_mods)
            stack.append(frame)
            import_failed = False
            try:
                mod = orig(name, package=package)
            except BaseException:
                import_failed = True
                raise
            finally:
                if stack and stack[-1] is frame:
                    stack.pop()
                if import_failed:
                    self._tls.in_import_hook = True
                    try:
                        fail_cur = None if self._is_suspended() else self._current_file
                        dots = len(name) - len(name.lstrip(".")) if isinstance(name, str) else 0
                        tail = name[dots:] if isinstance(name, str) else name
                        pkg_globals = {"__package__": package} if isinstance(package, str) else None
                        self._collect_failed_import_dirs(
                            tail, pkg_globals, dots, frame.import_fill_dirs
                        )
                        self._record_failed_external_import(tail, pkg_globals, dots, fail_cur)
                        self._finalize_import_frame(
                            frame, before_mods, fail_cur, flush_fill_dirs=True
                        )
                    except Exception:
                        pass
                    finally:
                        self._tls.in_import_hook = False
            self._tls.in_import_hook = True
            try:
                eff_cur = None if self._is_suspended() else self._current_file
                mod_rel = self._resolve_module_file(mod)
                resolved_py = (
                    {mod_rel} if (mod_rel is not None and mod_rel.endswith(".py")) else set()
                )
                new_py_files = self._finalize_import_frame(
                    frame,
                    before_mods,
                    eff_cur,
                    flush_fill_dirs=mod_rel is None,
                    resolved_py_files=resolved_py,
                )
                self._record_loaded_module(
                    mod,
                    (),
                    eff_cur,
                    new_py_files,
                    mark_ancestors_when_bare=False,
                )
            except Exception:
                pass
            finally:
                self._tls.in_import_hook = False
            return mod

        return _tracked_import_module

    def _wrap_find_spec(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_find_spec(name: str, package: str | None = None) -> Any:
            cur = self._current_file
            stack = self._get_import_stack()
            cond_stack = self._get_cond_stack()
            if self._in_import_hook_flag() or (cur is None and not stack and not cond_stack):
                return orig(name, package)
            suspended = self._is_suspended()
            if (suspended or cur is None) and not stack and not cond_stack:
                return orig(name, package)
            dots = len(name) - len(name.lstrip(".")) if isinstance(name, str) else 0
            tail = name[dots:] if isinstance(name, str) else name
            pkg_globals = {"__package__": package} if isinstance(package, str) else None
            failed = False
            spec: Any = None
            try:
                spec = orig(name, package)
            except BaseException:
                failed = True
                raise
            finally:
                self._tls.in_import_hook = True
                try:
                    eff_cur = None if self._is_suspended() else self._current_file
                    cur_stack = self._get_import_stack()
                    cur_cond = self._get_cond_stack()
                    if eff_cur is not None or cur_stack or cur_cond:
                        full = self._resolve_import_target_name(tail, pkg_globals, dots)
                        if full and "." in full:
                            parts = full.split(".")
                            for k in range(1, len(parts)):
                                anc = sys.modules.get(".".join(parts[:k]))
                                if anc is not None:
                                    self._record_module_and_ancestors(anc, eff_cur)
                        if failed or spec is None:
                            dirs: set[str] = set()
                            self._collect_failed_import_dirs(tail, pkg_globals, dots, dirs)
                            for drel in dirs:
                                self._record_dir_dep(eff_cur, drel)
                            self._record_failed_external_import(tail, pkg_globals, dots, eff_cur)
                        else:
                            origin = getattr(spec, "origin", None)
                            orel = (
                                self._normalize(origin)
                                if (
                                    isinstance(origin, str)
                                    and origin not in ("built-in", "frozen", "namespace")
                                )
                                else None
                            )
                            if orel is not None and orel.endswith(".py"):
                                if eff_cur is not None or cur_cond:
                                    self._record_py_dep(eff_cur, orel)
                                if cur_stack:
                                    # Bubble module-level positive `find_spec()` probes
                                    # into `_module_import_data` for warm importers.
                                    cur_stack[-1].data_files.add(orel)
                                if full and "." not in full:
                                    # Record earlier repo `sys.path` dirs that could shadow `orel`.
                                    winner_dir = self._py_owning_dirs({orel}) or {"."}
                                    for entry in sys.path:
                                        if not isinstance(entry, (str, _ORIG_PATHLIKE)):
                                            continue
                                        raw = _ORIG_FSPATH(entry)
                                        if not isinstance(raw, str):
                                            continue
                                        drel = (
                                            self.cwd_rel_path(_ORIG_GETCWD())
                                            if raw == ""
                                            else self._normalize(_orig_abspath(raw))
                                        )
                                        if drel is None:
                                            continue
                                        if drel in winner_dir:
                                            break
                                        self._record_dir_dep(eff_cur, drel)
                            elif orel is not None:
                                self._record_data_dep(eff_cur, orel)
                            else:
                                dirs = set()
                                locs = getattr(spec, "submodule_search_locations", None)
                                has_repo_loc = False
                                if locs is not None:
                                    for entry in locs:
                                        if isinstance(entry, (str, _ORIG_PATHLIKE)):
                                            raw = _ORIG_FSPATH(entry)
                                            if isinstance(raw, str):
                                                drel = self._normalize(raw)
                                                if drel is not None:
                                                    dirs.add(drel)
                                                    has_repo_loc = True
                                self._collect_failed_import_dirs(tail, pkg_globals, dots, dirs)
                                for drel in dirs:
                                    self._record_dir_dep(eff_cur, drel)
                                if not has_repo_loc and full:
                                    ext_dists: tuple[str, ...] = ()
                                    top = full.split(".", 1)[0]
                                    if isinstance(origin, str) and origin not in (
                                        "",
                                        "built-in",
                                        "frozen",
                                        "namespace",
                                    ):
                                        ext_dists = self._classify_external_file(origin)
                                        if not ext_dists and not self._is_stdlib_path(origin):
                                            mapped = self._pkg_to_dists.get(top)
                                            if mapped:
                                                ext_dists = tuple(mapped)
                                            elif (
                                                top not in _STDLIB_NAMES
                                                and top not in _BUILTIN_NAMES
                                                and not self._is_self_or_bootstrap_pkg(top)
                                            ):
                                                ext_dists = ("*",)
                                    if not ext_dists and locs is not None:
                                        loc_dists: set[str] = set()
                                        for entry in locs:
                                            if not isinstance(entry, (str, _ORIG_PATHLIKE)):
                                                continue
                                            raw = _ORIG_FSPATH(entry)
                                            if not isinstance(raw, str) or not raw:
                                                continue
                                            if self._is_site_path(raw):
                                                mapped = self._pkg_to_dists.get(top)
                                                if mapped:
                                                    loc_dists.update(mapped)
                                                elif not self._is_self_or_bootstrap_pkg(top):
                                                    loc_dists.add("*")
                                            elif (
                                                not self._is_stdlib_path(raw)
                                                and top not in _STDLIB_NAMES
                                                and top not in _BUILTIN_NAMES
                                                and not self._is_self_or_bootstrap_pkg(top)
                                            ):
                                                loc_dists.add("*")
                                        if loc_dists:
                                            ext_dists = tuple(sorted(loc_dists))
                                    if not ext_dists:
                                        ext_dists = self._classify_external_module(full, None)
                                    if ext_dists:
                                        self._record_dist_dep(eff_cur, ext_dists)
                except Exception:
                    pass
                finally:
                    self._tls.in_import_hook = False
            return spec

        return _tracked_find_spec

    def _wrap_dist_discover(self, orig_desc: Any) -> Any:
        recorder = self

        @classmethod  # type: ignore[misc]
        def _tracked_discover(cls: Any, **kwargs: Any) -> Any:
            if not recorder._in_import_hook_flag():
                eff_cur = None if recorder._is_suspended() else recorder._current_file
                if (
                    eff_cur is not None
                    or recorder._get_import_stack()
                    or recorder._get_cond_stack()
                ):
                    name = kwargs.get("name")
                    if name is None and "context" in kwargs and kwargs["context"] is not None:
                        name = getattr(kwargs["context"], "name", None)
                    if isinstance(name, str) and name.strip():
                        norm = _normalize_dist_name(name)
                        if norm == "local-operator":
                            # Editable self-dist version comes from `pyproject.toml`
                            # (whose version line is stripped from global `env_key`);
                            # pin raw `pyproject.toml` only on tests that actually
                            # read self metadata at runtime.
                            recorder._record_data_dep(eff_cur, "pyproject.toml")
                        elif norm:
                            recorder._record_dist_dep(eff_cur, (norm,))
                        else:
                            recorder._record_dist_dep(eff_cur, ("*",))
                    else:
                        recorder._record_dist_dep(eff_cur, ("*",))
            return orig_desc.__get__(None, cls)(**kwargs)

        return _tracked_discover

    def _record_dist_path_dep(self, eff_cur: str | None, path: Any) -> None:
        """Record dependency for direct ``Distribution.at`` / ``PathDistribution`` paths."""
        try:
            rel = self.cwd_rel_path(path)
        except Exception:
            rel = None
        if rel is not None:
            self._record_dir_dep(eff_cur, rel)
            return
        raw = _decode_audit_path(path)
        if raw and self._is_site_path(raw):
            base = os.path.basename(_ORIG_NORMPATH(raw))
            for suffix in (".dist-info", ".egg-info"):
                if base.endswith(suffix):
                    stem = base[: -len(suffix)]
                    dist_part = (
                        stem.rsplit("-", 1)[0] if suffix == ".dist-info" else stem.split("-", 1)[0]
                    )
                    norm = _normalize_dist_name(dist_part)
                    if norm == "local-operator":
                        self._record_data_dep(eff_cur, "pyproject.toml")
                        return
                    if norm and norm in self._dist_versions:
                        self._record_dist_dep(eff_cur, (norm,))
                        return
                    break
        self._record_dist_dep(eff_cur, ("*",))

    def _wrap_dist_at(self, orig_desc: Any) -> Any:
        recorder = self

        @staticmethod  # type: ignore[misc]
        def _tracked_at(path: Any) -> Any:
            if not recorder._in_import_hook_flag():
                eff_cur = None if recorder._is_suspended() else recorder._current_file
                if (
                    eff_cur is not None
                    or recorder._get_import_stack()
                    or recorder._get_cond_stack()
                ):
                    recorder._record_dist_path_dep(eff_cur, path)
            return orig_desc.__get__(None, importlib.metadata.Distribution)(path)

        return _tracked_at

    def _wrap_path_dist_init(self, orig_init: Any) -> Any:
        recorder = self

        @functools.wraps(orig_init)
        def _tracked_path_dist_init(dist_self: Any, path: Any) -> None:
            if not recorder._in_import_hook_flag():
                eff_cur = None if recorder._is_suspended() else recorder._current_file
                if (
                    eff_cur is not None
                    or recorder._get_import_stack()
                    or recorder._get_cond_stack()
                ):
                    recorder._record_dist_path_dep(eff_cur, path)
            orig_init(dist_self, path)

        return _tracked_path_dist_init

    def _wrap_mp_resolve(self, orig: Any) -> Any:
        @functools.wraps(orig)
        def _tracked_mp_resolve(name: str) -> Any:
            cur = self._current_file
            if self._in_import_hook_flag() or cur is None or self._is_suspended():
                return orig(name)
            found = orig(name)
            self._tls.in_import_hook = True
            try:
                eff_cur = None if self._is_suspended() else self._current_file
                if eff_cur is not None:
                    if isinstance(found, types.ModuleType):
                        self._record_module_and_ancestors(found, eff_cur, mark_root=True)
                    elif isinstance(name, str) and "." in name:
                        parts = name.split(".")
                        for k in range(len(parts) - 1, 0, -1):
                            mod = sys.modules.get(".".join(parts[:k]))
                            if isinstance(mod, types.ModuleType):
                                mrel = self._record_module_and_ancestors(mod, eff_cur)
                                if mrel is not None and mrel.endswith(".py"):
                                    self._record_pep562_attr(eff_cur, mrel, parts[k])
                                break
            except Exception:
                pass
            finally:
                self._tls.in_import_hook = False
            return found

        return _tracked_mp_resolve

    def _wrap_os_open(self, orig: Any) -> Any:
        recorder = self

        @functools.wraps(orig)
        def _wrapped_open(
            path: Any,
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> int:
            if dir_fd is not None:
                # Match CPython's `PyNumber_Index` coercion for `dir_fd`
                # (handling `int`, `bool`, and `__index__` objects) and coerce
                # `PathLike` BEFORE pushing so user `__index__`/`__fspath__`
                # hooks that open files execute outside this frame.
                try:
                    resolved_fd = _ORIG_INDEX(dir_fd)
                except TypeError:
                    return orig(path, flags, mode, dir_fd=dir_fd)
                if resolved_fd >= 0:
                    if type(path) is not str and type(path) is not bytes:
                        try:
                            path = _ORIG_FSPATH(path)
                        except TypeError:
                            return orig(path, flags, mode, dir_fd=resolved_fd)
                    stack = recorder._get_open_dir_fd_stack()
                    stack.append((path, resolved_fd))
                    try:
                        return orig(path, flags, mode, dir_fd=resolved_fd)
                    finally:
                        if stack:
                            stack.pop()
            return orig(path, flags, mode, dir_fd=dir_fd)

        return _wrapped_open

    def _wrap_fork_exec(self, orig: Any) -> Any:
        recorder = self

        @functools.wraps(orig)
        def _wrapped_fork_exec(*args: Any, **kwargs: Any) -> Any:
            cur = recorder._current_file
            if cur is not None:
                recorder._record_taint(cur, "audit:_posixsubprocess.fork_exec")
            # Subsequent `multiprocessing` `forkserver` spawns in the same
            # worker reuse the already-running forkserver over its Unix socket
            # without calling `fork_exec` again; hook `connect_to_new_process`.
            recorder._ensure_forkserver_hooked()
            return orig(*args, **kwargs)

        return _wrapped_fork_exec

    def _wrap_forkserver_connect(self, orig: Any) -> Any:
        recorder = self

        @functools.wraps(orig)
        def _wrapped_connect(fs_self: Any, *args: Any, **kwargs: Any) -> Any:
            cur = recorder._current_file
            if cur is not None:
                recorder._record_taint(cur, "audit:multiprocessing.forkserver")
            return orig(fs_self, *args, **kwargs)

        return _wrapped_connect

    def _ensure_forkserver_hooked(self) -> None:
        if self._orig_forkserver_connect is not None:
            return
        fs_mod = sys.modules.get("multiprocessing.forkserver")
        if fs_mod is None:
            return
        fs_cls = getattr(fs_mod, "ForkServer", None)
        if fs_cls is None:
            return
        orig = getattr(fs_cls, "connect_to_new_process", None)
        if orig is None:
            return
        self._forkserver_cls = fs_cls
        self._orig_forkserver_connect = orig
        fs_cls.connect_to_new_process = self._wrap_forkserver_connect(orig)
        # `multiprocessing/forkserver.py` binds the module-level alias
        # `connect_to_new_process = _forkserver.connect_to_new_process` at
        # import time, and `popen_forkserver.Popen._launch` calls that module
        # attribute directly; rebind it so both class and module calls hit the
        # wrapper once.
        fs_inst = getattr(fs_mod, "_forkserver", None)
        orig_mod_connect = getattr(fs_mod, "connect_to_new_process", None)
        if fs_inst is not None and orig_mod_connect is not None:
            self._forkserver_mod = fs_mod
            self._orig_forkserver_mod_connect = orig_mod_connect
            setattr(fs_mod, "connect_to_new_process", fs_inst.connect_to_new_process)

    def _resolve_open_target(self, raw_arg: Any, mode: Any) -> tuple[str | None, bool]:
        """Resolve an `open` audit event to `(repo_rel, unresolved_fd)`.

        Uses the active thread-local `os.open(..., dir_fd=...)` frame whenever
        `mode is None` (the `os.open` audit shape) and `raw_arg` matches the
        in-flight path, avoiding both false-positive repo writes on `tmp_path`
        `dir_fd` opens and missed repo accesses when `chdir(tmp_path)` is active.
        """
        if mode is None:
            open_stack = self._get_open_dir_fd_stack()
            if open_stack:
                frame_path, dir_fd = open_stack[-1]
                if raw_arg is frame_path or (
                    type(raw_arg) is type(frame_path) and raw_arg == frame_path
                ):
                    return self._resolve_audit_target(raw_arg, dir_fd)
        raw_path = _decode_audit_path(raw_arg)
        if raw_path is None:
            return (None, False)
        return (self.cwd_rel_path(raw_path), False)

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
            and not _orig_isabs(raw_path)
        ):
            base = _resolve_fd_path(dir_fd)
            if base is None:
                return (None, True)
            return (self.cwd_rel_path(_orig_join(base, raw_path)), False)
        return (self.cwd_rel_path(raw_path), False)

    def on_audit(self, event: str, args: tuple[Any, ...]) -> None:
        cur = self._current_file
        if self._in_audit_flag():
            return
        if cur is None:
            stack = self._get_import_stack()
            if not stack or event not in ("open", *_DIR_AUDIT_EVENTS):
                return
            self._tls.in_audit = True
            try:
                if event == "open" and len(args) >= 3:
                    if _is_write_open(args[1], args[2]):
                        return
                    rel, unresolved = self._resolve_open_target(args[0], args[1])
                    if unresolved or rel is None:
                        return
                    if not rel.endswith(".py"):
                        self._record_data_dep(None, rel)
                elif event in _DIR_AUDIT_EVENTS:
                    raw_arg = args[0] if args else None
                    if raw_arg is None:
                        rel = self.cwd_rel_path(_ORIG_GETCWD())
                        unresolved = False
                    else:
                        rel, unresolved = self._resolve_audit_target(raw_arg)
                    if unresolved or rel is None:
                        return
                    if (
                        event == "os.listdir"
                        and rel != "."
                        and _is_importlib_filefinder_fill_cache()
                    ):
                        stack[-1].import_fill_dirs.add(rel)
                        return
                    self._record_dir_dep(None, rel)
            finally:
                self._tls.in_audit = False
            return
        self._tls.in_audit = True
        try:
            if event in _SPAWN_AUDIT_EVENTS:
                self._record_taint(cur, f"audit:{event}")
                return
            suspended = self._is_suspended()
            eff_cur = None if suspended else cur
            stack = self._get_import_stack()
            if event == "open" and len(args) >= 3:
                rel, unresolved = self._resolve_open_target(args[0], args[1])
                if unresolved:
                    prefix = (
                        "repo_write_unresolved_fd"
                        if _is_write_open(args[1], args[2])
                        else "audit_unresolved_fd"
                    )
                    self._record_taint(cur, f"{prefix}:open")
                    return
                if rel is None:
                    return
                if _is_write_open(args[1], args[2]):
                    self._record_taint(cur, f"repo_write:open:{rel}")
                    return
                if rel.endswith(".py"):
                    if eff_cur is not None or self._get_cond_stack():
                        self._record_py_dep(eff_cur, rel)
                elif eff_cur is not None or stack or self._get_cond_stack():
                    # While suspended inside a cold import frame or conditional
                    # reset block, capture data reads without polluting `cur`.
                    self._record_data_dep(eff_cur, rel)
            elif event in _DIR_AUDIT_EVENTS:
                raw_arg = args[0] if args else None
                if raw_arg is None:
                    rel = self.cwd_rel_path(_ORIG_GETCWD())
                    unresolved = False
                else:
                    rel, unresolved = self._resolve_audit_target(raw_arg)
                if unresolved:
                    self._record_taint(cur, f"audit_unresolved_fd:{event}")
                    return
                if rel is None:
                    return
                if suspended and not stack and not self._get_cond_stack():
                    return
                # Buffer CPython `FileFinder._fill_cache` directory scans inside
                # an active import frame so adding an unrelated sibling file
                # does not invalidate every cached test. Negative imports,
                # missing `fromlist` names, namespace packages, negative earlier
                # `sys.path` probes, repo root `.`, `pkgutil.iter_modules`, and
                # `importlib.util.find_spec` calls remain strictly tracked.
                if (
                    event == "os.listdir"
                    and rel != "."
                    and stack
                    and _is_importlib_filefinder_fill_cache()
                ):
                    stack[-1].import_fill_dirs.add(rel)
                    return
                self._record_dir_dep(eff_cur, rel)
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
            self._tls.in_audit = False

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
            # Inherit cold-import data/dir/dist reads for every repo module touched.
            data_files = set(rec.data_files)
            dir_deps = set(rec.dir_deps)
            third_party_dists = set(rec.third_party_dists) | self._session_dists
            for py_dep in rec.py_files:
                if py_dep in self._module_import_data:
                    data_files |= self._module_import_data[py_dep]
                if py_dep in self._module_import_dirs:
                    dir_deps |= self._module_import_dirs[py_dep]
                if py_dep in self._module_import_dists:
                    third_party_dists |= self._module_import_dists[py_dep]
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
                "conditional_gates": sorted(rec.conditional_gates),
                "data_files": sorted(data_files),
                "dir_deps": sorted(dir_deps),
                "third_party_dists": sorted(third_party_dists),
                "tainted": rec.tainted or bool(taint_reasons),
                "taint_reasons": sorted(taint_reasons),
                "passed_nodes": sorted(rec.passed_nodes),
                "skipped_nodes": sorted(rec.skipped_nodes),
                "failed_nodes": sorted(rec.failed_nodes),
                "duration_s": round(rec.duration_s, 4),
            }

        cond_payload: dict[str, dict[str, list[str]]] = {}
        mod_dists_payload: dict[str, list[str]] = {}
        if not self.is_controller:
            for gate_rel, cdeps in sorted(self._conditional_deps.items()):
                cdata = set(cdeps.data_files)
                cdirs = set(cdeps.dir_deps)
                cdists = set(cdeps.third_party_dists)
                for py_dep in cdeps.py_files:
                    if py_dep in self._module_import_data:
                        cdata |= self._module_import_data[py_dep]
                    if py_dep in self._module_import_dirs:
                        cdirs |= self._module_import_dirs[py_dep]
                    if py_dep in self._module_import_dists:
                        cdists |= self._module_import_dists[py_dep]
                cond_payload[gate_rel] = {
                    "py_files": sorted(cdeps.py_files),
                    "pep562_roots": sorted(cdeps.pep562_roots),
                    "pep562_attrs": sorted(cdeps.pep562_attrs),
                    "data_files": sorted(cdata),
                    "dir_deps": sorted(cdirs),
                    "third_party_dists": sorted(cdists),
                }
            for mrel, mdists in sorted(self._module_import_dists.items()):
                if mdists:
                    mod_dists_payload[mrel] = sorted(mdists)

        pid = _ORIG_GETPID()
        payload: dict[str, Any] = {
            "schema": 1,
            "pid": pid,
            "worker_id": self.worker_id,
            "is_controller": self.is_controller,
            "exitstatus": int(exitstatus),
            "global_taint_reason": self.global_taint_reason,
            "collected_counts": dict(sorted(self.collected_counts.items())),
            "deselected_files": sorted(self.deselected_files),
            "partial_files": sorted(self.partial_files),
            "conditional_deps": cond_payload,
            "files": files_payload,
        }
        if not self.is_controller:
            payload["installed_dists"] = self._dist_versions
            payload["pkg_to_dists"] = self._pkg_to_dists
            payload["dist_requires"] = self._dist_requires
            payload["all_dists_hash"] = self._all_dists_hash
            payload["session_dists"] = sorted(self._session_dists)
            payload["module_import_dists"] = mod_dists_payload
        prefix = "controller" if self.is_controller else self.worker_id
        out = self.record_dir / f"fragment-{prefix}-{pid}.json"
        tmp = self.record_dir / f".fragment-{prefix}-{pid}.tmp"
        # A failed fragment write must never turn a green shard red: a missing
        # fragment simply means nothing from this worker is cached (fail closed).
        try:
            tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            _ORIG_REPLACE(tmp, out)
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
            self.recorder.capture_session_dists()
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
        self.recorder.capture_session_dists()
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
                    rec.third_party_dists |= shared.third_party_dists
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
