#!/usr/bin/env python3
"""Content-addressed cross-branch & local unit-test result cache.

WHY THIS EXISTS
---------------
Across local branch worktrees and 6-hourly `main` rolling batches, ~78.6% of the
unit suite (~2,137 of 2,718 files) consists of pure in-process Python tests that
spawn no subprocesses, perform no whole-tree scans, and produce no repo
artifacts. Re-running every unchanged pure-Python test file after a localized
edit wastes both developer inner-loop time and CI runner-minutes.

HOW SOUNDNESS IS GUARANTEED (FAIL-CLOSED BY CONSTRUCTION)
---------------------------------------------------------
A unit test file ``T`` is ONLY eligible for a cache hit when EVERY ONE of the
following holds:

1. **Strict static + runtime exclusion**:
   - ``T`` must live under ``tests/unit/`` (never ``tests/e2e/``).
   - ``T`` must not be in ``scripts.affected_tests.GUARD_TESTS`` (tree-wide
     ratchets always run).
   - ``T`` must not reference subprocess/fork/exec/run_bounded, package/manifest
     walks (``walk_packages``, ``.github/workflows``, ``Makefile``,
     ``pyproject.toml``), snapshot/artifact writers
     (``snap_compare``, ``test-artifacts``), ``@pytest.mark.slow`` /
     ``allow_secret_broker``, or package version metadata (``__version__``,
     ``importlib.metadata``). (``Path.rglob`` / ``os.walk`` iterate via
     ``os.scandir``, which ``tests/ci_test_cache.py`` tracks in ``dir_deps``
     with entry kind & symlink targets alongside opened ``py_files``/``data_files``.)
   - At runtime (``tests/ci_test_cache.py``), any file that triggers a
     ``subprocess.Popen`` / ``os.system`` / ``os.posix_spawn`` / ``os.exec`` /
     ``os.fork`` / ``os.forkpty`` / ``_posixsubprocess.fork_exec`` /
     ``multiprocessing.forkserver`` spawn,
     writes inside the repo tree (including via ``dir_fd``), has any deselected
     item (``--deselect``, ``-k``, custom ``-m``), was invoked via ``path::node``,
     or did not execute 100% of its collected items with zero failures is marked
     ``tainted`` and NEVER cached.

2. **Exact multi-layer dependency fingerprint**:
   - ``env_key``: schema version + ``sys.platform`` + ``platform.machine()`` +
     Python ``major.minor`` + normalized ``pyproject.toml`` (version line
     stripped so routine release version bumps keep cache warmth) + sorted
     installed third-party package versions (excluding ``local-operator``) +
     SHA-256 of global test infrastructure files (``conftest.py``,
     ``tests/conftest.py``, ``tests/ci_test_cache.py``, ``scripts/test_cache.py``,
     ``tests/shard_memory_dump.py``, ``tests/shard_stall_watchdog.py``,
     ``tests/tree_identity.py``).
   - ``dep_files``: ``T`` + every repo ``.py`` file executed at runtime
     (``sys.monitoring`` ``PY_START`` + per-file ``restart_events()``) + every
     repo module imported via ``builtins.__import__``/``importlib.import_module``
     + their top-level-only (non-``TYPE_CHECKING``, non-function-body) static
     import closure (closing module-constant reads on already-imported modules)
     + ancestor ``conftest.py``/``__init__.py`` files + every non-``.py`` repo
     file opened at runtime (including cold-import reads).
   - ``dep_dirs``: every repo directory scanned or walked via ``os.scandir`` /
     ``os.listdir`` / ``os.walk`` / ``pathlib.Path.{glob,rglob,walk}``
     (hashing sorted direct entries with entry kind, symlink targets, and
     followed symlink target kinds, plus explicit sentinels for absent or
     non-directory targets so creating a previously missing directory
     immediately invalidates the cache).
   - ``pkg_data_trees``: for every ``local_operator/<subpkg>`` subtree touched by
     ``dep_files`` (excluding ``local_operator/mobile/web``), a SHA-256 tree
     digest over all non-``.py`` package data files + paths (closing
     ``@lru_cache`` data-loader hits across tests in the same xdist worker).

3. **Always-uncached backstops**:
   - Daily nightly (``17 7 * * *``), ``workflow_dispatch``, Tier 3B
     (``run-full-suite``), and ``--no-cache`` ALWAYS run 100% uncached.
   - Any test file that fails actively EVICTS its stale cache entries.

4. **Multi-branch / multi-worktree sharing**:
   - Local runs store up to ``MAX_ENTRIES_PER_FILE`` distinct passing digests
     per ``(env_key, test_file)`` in a single shared cache file
     (``$LOP_TEST_CACHE_DIR`` / ``$XDG_CACHE_HOME/local-operator/test-cache`` /
     ``~/.cache/local-operator/test-cache``) guarded by an advisory file lock
     and atomic ``os.replace``, so branches cut from ``main`` inherit ``main``'s
     cached results safely across concurrent worktrees.

Stdlib only — safe to run from system ``python3`` or ``.venv/bin/python``.
"""

from __future__ import annotations

import argparse
import ast
import functools
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import stat
import subprocess
import sys
import tempfile
import time
import tokenize
import unicodedata
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence, TypeVar

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

if __package__:
    from . import affected_tests
else:  # pragma: no cover - invoked as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import affected_tests

SCHEMA_VERSION = 2
MAX_ENTRIES_PER_FILE = 8
MAX_ENV_KEYS = 6
DEFAULT_PRUNE_DAYS = 30
LOCK_TIMEOUT_S = 2.0

CACHE_DIR_ENV = "LOP_TEST_CACHE_DIR"
RECORD_DIR_ENV = "LOP_TEST_CACHE_RECORD_DIR"
REPO_ROOT_ENV = "LOP_TEST_CACHE_REPO_ROOT"

#: Global test-harness files whose edit invalidates every cached test file.
GLOBAL_INFRA_FILES: tuple[str, ...] = (
    "conftest.py",
    "tests/conftest.py",
    "tests/unit/conftest.py",
    "tests/ci_order_owned_first.py",
    "tests/ci_test_cache.py",
    "scripts/test_cache.py",
    "tests/shard_memory_dump.py",
    "tests/shard_stall_watchdog.py",
    "tests/tree_identity.py",
)
_GLOBAL_CONFTEST_FILES = frozenset({"conftest.py", "tests/conftest.py", "tests/unit/conftest.py"})

#: Static source patterns that immediately classify a unit test file as
#: uncacheable (fail-closed) before consulting or writing the cache.
_SPAWN_RE = re.compile(
    r"\b("
    r"subprocess|Popen|create_subprocess_exec|create_subprocess_shell|"
    r"os\.system|os\.popen|os\.posix_spawn|os\.exec\w*|os\.spawn\w*|"
    r"run_bounded|multiprocessing|pty\.fork"
    r")\b"
)
# `Path.rglob(` and `os.walk(` emit `pathlib.Path.{glob,rglob,walk}` / `os.walk`
# and `os.scandir` audit events, which `ci_test_cache.py` records in `dir_deps`
# (alongside every opened file in `py_files`/`data_files`). `dir_hash` validates
# absent/non-dir sentinels plus entry name, kind, symlink target, and followed
# target kind. Known boundary (matching existing `Path.glob`/`iterdir` caching):
# a test that inspects only `stat().st_size` / `st_mode` on unopened repo files
# or scans `_IGNORED_DIR_NAMES` without opening files is not invalidated by
# content-only edits to those unopened files.
_WALK_RE = re.compile(r"(walk_packages|\.github/workflows|pyproject\.toml|Makefile)")
_ARTIFACT_OR_META_RE = re.compile(
    r"(snap_compare|test-artifacts|allow_secret_broker|"
    r"@pytest\.mark\.slow|pytest\.mark\.slow|__version__|importlib\.metadata)"
)
_PYPROJECT_VERSION_LINE_RE = re.compile(r'^\s*version\s*=\s*"[^"]*"\s*$')
_DIST_NORM_RE = re.compile(r"[-_.]+")
_EXTRA_MARKER_RE = re.compile(r"\bextra\s*==")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_STDLIB_NAMES: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ()))
_BUILTIN_NAMES: frozenset[str] = frozenset(sys.builtin_module_names)

_IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        ".pytest_cache",
        ".mypy_cache",
        ".worktrees",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        "htmlcov",
    }
)


def _guard_file_set() -> frozenset[str]:
    return frozenset(entry.split("::", 1)[0] for entry in affected_tests.GUARD_TESTS)


def default_cache_path(
    *,
    cache_dir: Path | None = None,
    python_version: tuple[int, int] | None = None,
) -> Path:
    """Resolve the cross-worktree cache JSON path for this platform & Python."""
    if cache_dir is not None:
        base = cache_dir
    else:
        env_dir = os.environ.get(CACHE_DIR_ENV, "").strip()
        if env_dir:
            base = Path(env_dir)
        else:
            xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
            if xdg:
                base = Path(xdg) / "local-operator" / "test-cache"
            else:
                base = Path.home() / ".cache" / "local-operator" / "test-cache"
    major, minor = python_version if python_version is not None else sys.version_info[:2]
    mach = (platform.machine() or "unknown").lower()
    slug = f"{sys.platform}-{mach}-py{major}.{minor}"
    return base / f"v{SCHEMA_VERSION}" / f"{slug}.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalized_pyproject_bytes(path: Path) -> bytes:
    """Strip only the `[project]` version line so release bumps preserve cache warmth."""
    if not path.is_file():
        return b"<missing>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    in_project = False
    stripped = False
    for line in lines:
        s = line.strip()
        if s.startswith("["):
            in_project = s == "[project]"
        if in_project and not stripped and _PYPROJECT_VERSION_LINE_RE.match(line):
            stripped = True
            out.append('version = "<normalized>"')
        else:
            out.append(line)
    return "\n".join(out).encode("utf-8")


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


def _collect_dist_snapshot_inproc() -> dict[str, Any]:
    """Collect third-party dist versions, harness closure, pkg map, and requires."""
    versions: dict[str, str] = {}
    raw_reqs: dict[str, set[str]] = {}
    for dist in importlib.metadata.distributions():
        name = _normalize_dist_name(dist.metadata.get("Name") or "")
        if not name or name == "local-operator":
            continue
        versions[name] = str(dist.version)
        bucket = raw_reqs.setdefault(name, set())
        for req in dist.requires or ():
            dep = _parse_req_dist_name(req)
            if dep and dep != name:
                bucket.add(dep)
    requires: dict[str, list[str]] = {
        name: sorted(dep for dep in deps if dep in versions)
        for name, deps in sorted(raw_reqs.items())
        if deps
    }
    requires = {k: v for k, v in requires.items() if v}

    harness_roots: set[str] = {"pytest"}
    eps: Any
    try:
        eps = importlib.metadata.entry_points(group="pytest11")
    except Exception:
        eps = ()
    for ep in eps:
        ep_dist = getattr(ep, "dist", None)
        if ep_dist is not None:
            dname = _normalize_dist_name(ep_dist.metadata.get("Name") or "")
            if dname and dname != "local-operator":
                harness_roots.add(dname)

    harness_closure: set[str] = set()
    stack = list(harness_roots)
    while stack:
        cur = stack.pop()
        if cur in harness_closure or cur not in versions:
            continue
        harness_closure.add(cur)
        for dep in requires.get(cur, ()):
            if dep not in harness_closure:
                stack.append(dep)
    harness_dists = sorted(harness_closure)

    pkg_to_dists: dict[str, list[str]] = {}
    try:
        raw_pkgs = importlib.metadata.packages_distributions()
    except Exception:
        raw_pkgs = {}
    for pkg, ds in sorted(raw_pkgs.items()):
        if not isinstance(pkg, str) or not pkg:
            continue
        mapped = sorted(
            {
                _normalize_dist_name(d)
                for d in ds
                if isinstance(d, str) and _normalize_dist_name(d) not in ("", "local-operator")
            }
        )
        if mapped:
            pkg_to_dists[pkg] = mapped

    all_rows = sorted(versions.items())
    harness_rows = [(d, versions[d]) for d in harness_dists]
    return {
        "versions": versions,
        "harness_dists": harness_dists,
        "pkg_to_dists": pkg_to_dists,
        "requires": requires,
        "all_dists_hash": _sha256_bytes(
            json.dumps(all_rows, separators=(",", ":")).encode("utf-8")
        ),
        "harness_dists_hash": _sha256_bytes(
            json.dumps(harness_rows, separators=(",", ":")).encode("utf-8")
        ),
    }


_DIST_SNAPSHOT_PROBE = """
import hashlib, importlib.metadata, json, re, sys
_NORM = re.compile(r"[-_.]+")
_EXTRA = re.compile(r"\\bextra\\s*==")
_REQ = re.compile(r"^\\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
def norm(n): return _NORM.sub("-", n.strip()).lower()
versions = {}
raw_reqs = {}
for d in importlib.metadata.distributions():
    name = norm(d.metadata.get("Name") or "")
    if not name or name == "local-operator":
        continue
    versions[name] = str(d.version)
    b = raw_reqs.setdefault(name, set())
    for r in d.requires or ():
        if ";" in r:
            base, marker = r.split(";", 1)
            if _EXTRA.search(marker):
                continue
        else:
            base = r
        m = _REQ.match(base)
        if m:
            dep = norm(m.group(1))
            if dep and dep not in ("local-operator", name):
                b.add(dep)
requires = {k: sorted(x for x in v if x in versions) for k, v in sorted(raw_reqs.items()) if v}
requires = {k: v for k, v in requires.items() if v}
roots = {"pytest"}
try:
    eps = importlib.metadata.entry_points(group="pytest11")
except Exception:
    eps = ()
for ep in eps:
    ep_dist = getattr(ep, "dist", None)
    if ep_dist is not None:
        dn = norm(ep_dist.metadata.get("Name") or "")
        if dn and dn != "local-operator":
            roots.add(dn)
closure = set()
stack = list(roots)
while stack:
    cur = stack.pop()
    if cur in closure or cur not in versions:
        continue
    closure.add(cur)
    for dep in requires.get(cur, ()):
        if dep not in closure:
            stack.append(dep)
harness_dists = sorted(closure)
pkg_to_dists = {}
try:
    raw_pkgs = importlib.metadata.packages_distributions()
except Exception:
    raw_pkgs = {}
for pkg, ds in sorted(raw_pkgs.items()):
    if not isinstance(pkg, str) or not pkg:
        continue
    mapped = sorted(
        {norm(x) for x in ds if isinstance(x, str) and norm(x) not in ("", "local-operator")}
    )
    if mapped:
        pkg_to_dists[pkg] = mapped
all_rows = sorted(versions.items())
harness_rows = [(d, versions[d]) for d in harness_dists]
all_json = json.dumps(all_rows, separators=(",", ":")).encode("utf-8")
harness_json = json.dumps(harness_rows, separators=(",", ":")).encode("utf-8")
out = {
    "versions": versions,
    "harness_dists": harness_dists,
    "pkg_to_dists": pkg_to_dists,
    "requires": requires,
    "all_dists_hash": hashlib.sha256(all_json).hexdigest(),
    "harness_dists_hash": hashlib.sha256(harness_json).hexdigest(),
}
sys.stdout.write(json.dumps(out, separators=(",", ":")))
"""


def _collect_dist_snapshot(python_exe: str | None = None) -> dict[str, Any]:
    """Collect third-party distribution metadata for ``python_exe`` (or current interpreter)."""
    # Compare abspath (NOT realpath): distinct venvs often symlink to the same
    # base CPython binary, so realpath would collapse two venvs with different
    # site-packages onto the caller's distributions.
    if python_exe and os.path.abspath(python_exe) != os.path.abspath(sys.executable):
        res = subprocess.run(
            [python_exe, "-c", _DIST_SNAPSHOT_PROBE],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout)
    return _collect_dist_snapshot_inproc()


def _installed_distributions_fingerprint(python_exe: str | None = None) -> str:
    """Hash all installed third-party dist versions (excluding ``local-operator``)."""
    return str(_collect_dist_snapshot(python_exe)["all_dists_hash"])


def _harness_distributions_fingerprint(python_exe: str | None = None) -> str:
    """Hash pytest + pytest11 plugin dist closure for global ``env_key`` stability."""
    return str(_collect_dist_snapshot(python_exe)["harness_dists_hash"])


def _python_major_minor(python_exe: str | None = None) -> tuple[int, int]:
    if python_exe and os.path.abspath(python_exe) != os.path.abspath(sys.executable):
        res = subprocess.run(
            [python_exe, "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
            capture_output=True,
            text=True,
            check=True,
        )
        parts = res.stdout.strip().split()
        return int(parts[0]), int(parts[1])
    return sys.version_info[0], sys.version_info[1]


def compute_env_key(
    repo: Path,
    python_exe: str | None = None,
    *,
    _dist_snapshot: Mapping[str, Any] | None = None,
) -> str:
    """Compute the global environment fingerprint for ``repo`` + interpreter.

    Hashes ONLY the global pytest harness distribution closure (``pytest`` +
    ``pytest11`` plugins + transitive ``Requires-Dist``) here rather than all
    installed packages, so upstream PyPI bumps of unrelated packages (e.g.
    ``boto3``, ``botocore``, ``jedi``, ``parso``, ``regex``) do not wipe the
    entire shared cache; per-test-file entries soundly pin every third-party
    distribution they actually import or execute.
    """
    major, minor = _python_major_minor(python_exe)
    snap = _dist_snapshot if _dist_snapshot is not None else _collect_dist_snapshot(python_exe)
    h = hashlib.sha256()
    h.update(f"schema={SCHEMA_VERSION}\n".encode("utf-8"))
    h.update(f"platform={sys.platform}\n".encode("utf-8"))
    h.update(f"machine={(platform.machine() or 'unknown').lower()}\n".encode("utf-8"))
    h.update(f"python={major}.{minor}\n".encode("utf-8"))
    h.update(b"pyproject=")
    h.update(_sha256_bytes(_normalized_pyproject_bytes(repo / "pyproject.toml")).encode("ascii"))
    h.update(b"\nharness_dists=")
    h.update(str(snap["harness_dists_hash"]).encode("ascii"))
    h.update(b"\n")
    for rel in GLOBAL_INFRA_FILES:
        p = repo / rel
        digest = _sha256_bytes(p.read_bytes()) if p.is_file() else "<missing>"
        h.update(f"infra:{rel}={digest}\n".encode("utf-8"))
    return h.hexdigest()[:32]


def _strip_comments_and_docstrings(text: str) -> str:
    """Blank ONLY Python comments and AST docstring literals in-place.

    Preserves exact character coordinates and every executable string/code
    token; fails closed to raw ``text`` on ``SyntaxError``, ``TokenError``,
    bare CR line endings, or UTF-8 offset conversion errors.
    """
    # Normalize CRLF -> LF and fail closed on bare CR so `ast.parse`,
    # `io.StringIO.readlines()`, and `tokenize.generate_tokens` agree 1:1 on
    # line numbers (unlike `str.splitlines()`, which splits on `\x0c`/`\u2028`).
    norm = text.replace("\r\n", "\n")
    if "\r" in norm:
        return text
    try:
        tree = ast.parse(norm)
    except SyntaxError:
        return text
    lines = io.StringIO(norm).readlines()
    offsets = [0]
    for ln in lines:
        offsets.append(offsets[-1] + len(ln))
    doc_spans: set[tuple[int, int]] = set()
    try:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    stmt = node.body[0]
                    # AST `col_offset` is a UTF-8 byte offset while `tokenize`
                    # emits character columns; convert on the exact source line.
                    line_str = lines[stmt.lineno - 1]
                    char_col = len(line_str.encode("utf-8")[: stmt.col_offset].decode("utf-8"))
                    doc_spans.add((stmt.lineno, char_col))
    except (IndexError, UnicodeDecodeError):
        return text
    chars = list(norm)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(norm).readline):
            if tok.type == tokenize.COMMENT or (
                tok.type == tokenize.STRING and tok.start in doc_spans
            ):
                start = offsets[tok.start[0] - 1] + tok.start[1]
                end = offsets[tok.end[0] - 1] + tok.end[1]
                for idx in range(start, end):
                    if chars[idx] != "\n":
                        chars[idx] = " "
    except (tokenize.TokenError, IndentationError, IndexError):
        return text
    return "".join(chars)


def static_exclusion_reason(
    repo: Path,
    rel: str,
    *,
    _guard_files: frozenset[str] | None = None,
) -> str | None:
    """Return a non-empty reason if ``rel`` MUST NOT be cached, else None."""
    if "::" in rel:
        return "node_selector"
    if not rel.startswith("tests/unit/"):
        return "not_unit_tree"
    name = rel.rsplit("/", 1)[-1]
    if not (name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))):
        return "not_test_file"
    guards = _guard_file_set() if _guard_files is None else _guard_files
    if rel in guards:
        return "guard_test"
    path = repo / rel
    if not path.is_file():
        return "missing_file"
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "unreadable_file"
    # Fast path: only parse AST/tokens when raw text matches a sensitive pattern,
    # avoiding any overhead on the ~2,200 clean unit test files.
    if not (_SPAWN_RE.search(text) or _WALK_RE.search(text) or _ARTIFACT_OR_META_RE.search(text)):
        return None
    cleaned = _strip_comments_and_docstrings(text)
    if _SPAWN_RE.search(cleaned):
        return "subprocess_or_spawn"
    if _WALK_RE.search(cleaned):
        return "repo_walk_or_manifest"
    if _ARTIFACT_OR_META_RE.search(cleaned):
        return "artifact_or_metadata"
    return None


class _RepoHasher:
    """Memoized content/directory/package-data hasher for one ``repo`` snapshot."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._file_hashes: dict[str, str | None] = {}
        self._is_file_cache: dict[str, bool] = {}
        self._is_dir_cache: dict[str, bool] = {}
        self._dir_hashes: dict[str, str | None] = {}
        self._pkg_tree_hashes: dict[str, str | None] = {}
        self._pkg_has_data_cache: dict[str, bool] = {}
        self._file_entry_bytes: dict[str, bytes | None] = {}
        self._py_ancestors_cache: dict[str, tuple[tuple[str, str], ...]] = {}
        self._ns_anc_bytes: dict[str, bytes] = {}

    def is_file(self, rel: str) -> bool:
        cached = self._is_file_cache.get(rel)
        if cached is not None:
            return cached
        res = (self.repo / rel).is_file()
        self._is_file_cache[rel] = res
        return res

    def is_dir(self, rel: str) -> bool:
        cached = self._is_dir_cache.get(rel)
        if cached is not None:
            return cached
        p = self.repo if rel in ("", ".") else (self.repo / rel)
        res = p.is_dir()
        self._is_dir_cache[rel] = res
        return res

    def prime_file_bytes(self, rel: str, raw: bytes) -> None:
        """Seed ``file_hash`` and ``is_file`` from bytes already read off disk."""
        self._is_file_cache[rel] = True
        if rel not in self._file_hashes:
            self._file_hashes[rel] = _sha256_bytes(raw)

    def file_hash(self, rel: str) -> str | None:
        if rel in self._file_hashes:
            return self._file_hashes[rel]
        if not self.is_file(rel):
            self._file_hashes[rel] = None
            return None
        p = self.repo / rel
        try:
            digest = _sha256_bytes(p.read_bytes())
        except OSError:
            self._file_hashes[rel] = None
            return None
        self._file_hashes[rel] = digest
        return digest

    def _entry_file_chunk(self, rel: str) -> bytes | None:
        """Return cached ``f:`` (+ optional shadow ``s:``) digest bytes for ``rel``."""
        if rel in self._file_entry_bytes:
            return self._file_entry_bytes[rel]
        fh = self.file_hash(rel)
        if fh is None:
            self._file_entry_bytes[rel] = None
            return None
        chunk = f"f:{rel}={fh}\n".encode("utf-8")
        if rel.endswith(".py") and not rel.endswith("/__init__.py") and rel != "__init__.py":
            # Detect a newly created package `mod/__init__.py` shadowing `mod.py`.
            shadow = f"{rel[:-3]}/__init__.py"
            if self.file_hash(shadow) is not None:
                chunk += f"s:{shadow}=present\n".encode("utf-8")
        self._file_entry_bytes[rel] = chunk
        return chunk

    def _py_ancestors(self, rel: str) -> tuple[tuple[str, str], ...]:
        cached = self._py_ancestors_cache.get(rel)
        if cached is not None:
            return cached
        parts = rel.split("/")[:-1]
        out: list[tuple[str, str]] = []
        acc = ""
        for part in parts:
            acc = f"{acc}/{part}" if acc else part
            out.append((acc, f"{acc}/__init__.py"))
        res = tuple(out)
        self._py_ancestors_cache[rel] = res
        return res

    def _ns_ancestor_chunk(self, anc: str, anc_init: str) -> bytes:
        cached = self._ns_anc_bytes.get(anc)
        if cached is not None:
            return cached
        parts: list[bytes] = []
        ih = self.file_hash(anc_init)
        if ih is not None:
            parts.append(f"ns:{anc_init}={ih}\n".encode("utf-8"))
        ph = self.file_hash(f"{anc}.py")
        if ph is not None:
            parts.append(f"ns:{anc}.py={ph}\n".encode("utf-8"))
        chunk = b"".join(parts)
        self._ns_anc_bytes[anc] = chunk
        return chunk

    def dir_hash(self, rel: str) -> str | None:
        if rel in self._dir_hashes:
            return self._dir_hashes[rel]
        p = self.repo if rel in ("", ".") else (self.repo / rel)
        try:
            st = os.stat(p)
        except FileNotFoundError:
            try:
                lst = os.lstat(p)
            except FileNotFoundError:
                self._dir_hashes[rel] = "<missing>"
                return "<missing>"
            except OSError:
                self._dir_hashes[rel] = None
                return None
            sentinel = "<dangling_symlink>" if stat.S_ISLNK(lst.st_mode) else "<missing>"
            self._dir_hashes[rel] = sentinel
            return sentinel
        except NotADirectoryError:
            self._dir_hashes[rel] = "<not_dir>"
            return "<not_dir>"
        except OSError:
            self._dir_hashes[rel] = None
            return None
        if not stat.S_ISDIR(st.st_mode):
            self._dir_hashes[rel] = "<not_dir>"
            return "<not_dir>"
        try:
            entries: list[str] = []
            with os.scandir(p) as it:
                for entry in it:
                    name = entry.name
                    if name in _IGNORED_DIR_NAMES or name.endswith(".pyc"):
                        continue
                    if entry.is_symlink():
                        # Fail closed (propagate OSError -> return None) if
                        # `readlink` fails. Also hash the followed target kind
                        # so flipping a symlink target from file <-> dir <->
                        # dangling invalidates walkers (`os.walk`/`rglob`).
                        target = os.readlink(entry.path)
                        try:
                            target_st = os.stat(entry.path)
                        except OSError:
                            fkind = "x"
                        else:
                            if stat.S_ISDIR(target_st.st_mode):
                                fkind = "d"
                            elif stat.S_ISREG(target_st.st_mode):
                                fkind = "f"
                            else:
                                fkind = "o"
                        entries.append(f"l:{fkind}:{len(name)}:{name}->{target}")
                    elif entry.is_dir(follow_symlinks=False):
                        entries.append(f"d:{name}")
                    elif entry.is_file(follow_symlinks=False):
                        entries.append(f"f:{name}")
                    else:
                        entries.append(f"o:{name}")
            entries.sort()
        except OSError:
            self._dir_hashes[rel] = None
            return None
        digest = _sha256_bytes("\0".join(entries).encode("utf-8", errors="surrogateescape"))
        self._dir_hashes[rel] = digest
        return digest

    def pkg_data_tree_hash(self, tree_rel: str) -> str | None:
        """Hash all non-`.py` package data files and relative paths under ``tree_rel``."""
        if tree_rel in self._pkg_tree_hashes:
            return self._pkg_tree_hashes[tree_rel]
        root = self.repo / tree_rel
        if not root.is_dir():
            self._pkg_tree_hashes[tree_rel] = None
            return None
        h = hashlib.sha256()
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in _IGNORED_DIR_NAMES
                and not (tree_rel == "local_operator/mobile" and d == "web")
            )
            for fn in sorted(filenames):
                if fn.endswith((".py", ".pyc")):
                    continue
                files.append(Path(dirpath) / fn)
        files.sort()
        for fpath in files:
            rel = fpath.relative_to(self.repo).as_posix()
            fh = self.file_hash(rel)
            if fh is None:
                self._pkg_tree_hashes[tree_rel] = None
                return None
            h.update(f"{rel}={fh}\n".encode("utf-8"))
        digest = h.hexdigest()
        self._pkg_tree_hashes[tree_rel] = digest
        return digest

    def entry_digest(
        self,
        env_key: str,
        dep_files: Sequence[str],
        dep_dirs: Sequence[str],
        pkg_data_trees: Sequence[str],
        *,
        dep_dists: Sequence[str] = (),
        dist_versions: Mapping[str, str] | None = None,
        all_dists_hash: str | None = None,
        pkg_to_dists: Mapping[str, Sequence[str]] | None = None,
        test_rel: str = "",
    ) -> str | None:
        """Compute exact entry digest, or None if ANY dependency is missing."""
        h = hashlib.sha256()
        h.update(f"env={env_key}\n".encode("ascii"))
        if test_rel:
            # Bind presence/content of every ancestor conftest.py / __init__.py
            # slot (even currently absent ones) so creating a new ancestor
            # conftest.py immediately invalidates cached leaf tests below it.
            for slot in _ancestor_test_slots(test_rel):
                sh = self.file_hash(slot)
                h.update(f"a:{slot}={sh if sh is not None else '<missing>'}\n".encode("utf-8"))
        dep_file_set = set(dep_files)
        checked_ns_ancs: set[str] = set()
        for rel in dep_files:
            chunk = self._entry_file_chunk(rel)
            if chunk is None:
                return None
            h.update(chunk)
            if rel.endswith(".py") and "/" in rel:
                # Bind absence of `anc/__init__.py` and `anc.py` for PEP 420
                # namespace ancestors (where `anc/__init__.py` is not in `dep_files`).
                for anc, anc_init in self._py_ancestors(rel):
                    if anc in checked_ns_ancs:
                        continue
                    checked_ns_ancs.add(anc)
                    if anc_init not in dep_file_set:
                        ns_chunk = self._ns_ancestor_chunk(anc, anc_init)
                        if ns_chunk:
                            h.update(ns_chunk)
        for rel in dep_dirs:
            dh = self.dir_hash(rel)
            if dh is None:
                return None
            h.update(f"d:{rel}={dh}\n".encode("utf-8"))
        for tree in pkg_data_trees:
            th = self.pkg_data_tree_hash(tree)
            if th is None:
                return None
            h.update(f"p:{tree}={th}\n".encode("utf-8"))
        for tok in dep_dists:
            if tok == "*":
                if not all_dists_hash:
                    return None
                h.update(f"all_dists={all_dists_hash}\n".encode("ascii"))
            elif tok.startswith("!pkg:"):
                pkg = tok[5:]
                if pkg_to_dists is None:
                    return None
                providers = ",".join(sorted(pkg_to_dists.get(pkg, ()))) or "<missing>"
                h.update(f"pkg:{pkg}={providers}\n".encode("utf-8"))
            else:
                if dist_versions is None:
                    return None
                ver = dist_versions.get(tok, "<missing>")
                h.update(f"dist:{tok}={ver}\n".encode("utf-8"))
        return h.hexdigest()


_NodeT = TypeVar("_NodeT")
_NODE_EAGER = 0
_NODE_PEP = 1
_NODE_ATTR = 2
_PreciseNode = tuple[int, str] | tuple[int, str, str]
_NO_PEP562: tuple[
    bool, frozenset[str], dict[str, frozenset[str]], frozenset[str], frozenset[str]
] = (
    False,
    frozenset(),
    {},
    frozenset(),
    frozenset(),
)


def _compute_closure_tarjan(
    start: _NodeT,
    cache: dict[_NodeT, frozenset[str]],
    neighbors_fn: Callable[[_NodeT], tuple[_NodeT, ...]],
    emit_fn: Callable[[_NodeT], str | None],
) -> frozenset[str]:
    """Compute and memoize exact cycle-safe reachability via on-demand iterative Tarjan SCC.

    Any neighbor ``w`` already present in ``cache`` has its entire downstream subgraph
    finalized, so it can never belong to a cycle with any uncached node and is treated as a
    leaf during DFS. Every node in an SCC shares one ``frozenset[str]`` reference.
    """
    hit = cache.get(start)
    if hit is not None:
        return hit

    index_counter = 0
    indices: dict[_NodeT, int] = {}
    lowlink: dict[_NodeT, int] = {}
    tarjan_stack: list[_NodeT] = []
    on_stack: set[_NodeT] = set()
    local_neighbors: dict[_NodeT, tuple[_NodeT, ...]] = {}

    local_neighbors[start] = neighbors_fn(start)
    indices[start] = lowlink[start] = index_counter
    index_counter += 1
    tarjan_stack.append(start)
    on_stack.add(start)
    call_stack: list[tuple[_NodeT, int]] = [(start, 0)]

    while call_stack:
        v, idx = call_stack[-1]
        nbrs = local_neighbors[v]
        if idx < len(nbrs):
            call_stack[-1] = (v, idx + 1)
            w = nbrs[idx]
            if w in cache:
                continue
            if w not in indices:
                local_neighbors[w] = neighbors_fn(w)
                indices[w] = lowlink[w] = index_counter
                index_counter += 1
                tarjan_stack.append(w)
                on_stack.add(w)
                call_stack.append((w, 0))
            elif w in on_stack:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        else:
            call_stack.pop()
            if call_stack:
                parent = call_stack[-1][0]
                if lowlink[v] < lowlink[parent]:
                    lowlink[parent] = lowlink[v]
            if lowlink[v] == indices[v]:
                comp: list[_NodeT] = []
                while True:
                    u = tarjan_stack.pop()
                    on_stack.remove(u)
                    comp.append(u)
                    if u == v:
                        break
                comp_set = set(comp)
                files: set[str] = set()
                for u in comp:
                    emitted = emit_fn(u)
                    if emitted is not None:
                        files.add(emitted)
                    for w in local_neighbors[u]:
                        if w not in comp_set:
                            files.update(cache[w])
                frozen = frozenset(files)
                for u in comp:
                    cache[u] = frozen

    return cache[start]


class _TopLevelImportResolver:
    """Lazy, memoized resolver for top-level (non-TYPE_CHECKING) repo imports.

    Deliberately does NOT descend into function/method bodies: lazy imports
    connect ~90% of this repo into one strongly-connected component, whereas
    runtime ``sys.monitoring`` + ``builtins.__import__`` already capture every
    lazy import a test actually executes. Top-level imports close the remaining
    module-constant edge case when a module was pre-loaded in an earlier test
    within the same xdist worker.
    """

    def __init__(self, repo: Path, *, hasher: _RepoHasher | None = None) -> None:
        self.repo = repo
        self._hasher = hasher
        self._mod_to_file: dict[str, str] = {}
        self._file_to_mod: dict[str, str] = {}
        self._ancestor_cache: dict[str, frozenset[str]] = {}
        self._direct_cache: dict[str, frozenset[str]] = {}
        self._eager_cache: dict[
            str, tuple[frozenset[str], frozenset[str], frozenset[tuple[str, str]]]
        ] = {}
        self._pep562_info_cache: dict[
            str,
            tuple[
                bool,
                frozenset[str],
                dict[str, frozenset[str]],
                frozenset[str],
                frozenset[str],
            ],
        ] = {}
        self._legacy_closure_cache: dict[str, frozenset[str]] = {}
        self._precise_closure_cache: dict[_PreciseNode, frozenset[str]] = {}
        self._ext_imports_cache: dict[str, frozenset[str]] = {}
        self._index_modules()

    def _read_source_text(self, rel: str) -> str | None:
        path = self.repo / rel
        if self._hasher is not None:
            if not self._hasher.is_file(rel):
                return None
        elif not path.is_file():
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        if self._hasher is not None:
            self._hasher.prime_file_bytes(rel, raw)
        return raw.decode("utf-8", errors="ignore")

    def _parse_ast_from_text(self, text: str) -> ast.Module | None:
        try:
            return ast.parse(text)
        except SyntaxError:
            return None

    def _parse_ast(self, rel: str) -> ast.Module | None:
        text = self._read_source_text(rel)
        if text is None:
            return None
        return self._parse_ast_from_text(text)

    def _full_mod_name(self, src_rel: str, mod_name: str, level: int) -> str:
        if level > 0:
            src_mod = self._file_to_mod.get(src_rel, "")
            is_pkg = src_rel.endswith("/__init__.py")
            pkg_parts = src_mod.split(".") if is_pkg else src_mod.split(".")[:-1]
            up = level - 1
            base_parts = pkg_parts[:-up] if up > 0 else pkg_parts
            prefix = ".".join(base_parts)
            return f"{prefix}.{mod_name}" if (prefix and mod_name) else (mod_name or prefix)
        return mod_name or ""

    def _resolve_module_str(self, src_rel: str, raw: str, *, leaf_only: bool = False) -> set[str]:
        val = raw.strip()
        if not val or " " in val or "\n" in val:
            return set()
        if val.startswith("."):
            dots = len(val) - len(val.lstrip("."))
            mod_tail = val[dots:]
            if not mod_tail:
                return set()
            if leaf_only:
                full = self._full_mod_name(src_rel, mod_tail, dots)
                target = self._mod_to_file.get(full) if full else None
                return {target} if target is not None else set()
            return self._resolve(src_rel, mod_tail, dots, ())
        if val in self._mod_to_file:
            return {self._mod_to_file[val]} if leaf_only else self._resolve(src_rel, val, 0, ())
        if "." not in val and src_rel.endswith("/__init__.py"):
            pkg_mod = self._file_to_mod.get(src_rel, "")
            if pkg_mod:
                cand = f"{pkg_mod}.{val}"
                if cand in self._mod_to_file:
                    return {self._mod_to_file[cand]}
        return set()

    def _resolve_leaf_from(
        self, src_rel: str, mod_name: str, level: int, attr_name: str
    ) -> set[str]:
        """Resolve an `ImportFrom` alias to its exact leaf `.py` file (no ancestors)."""
        full = self._full_mod_name(src_rel, mod_name, level)
        if attr_name and attr_name != "*":
            sub_mod = f"{full}.{attr_name}" if full else attr_name
            sub_file = self._mod_to_file.get(sub_mod)
            if sub_file is not None:
                return {sub_file}
        base_file = self._mod_to_file.get(full) if full else None
        return {base_file} if base_file is not None else set()

    def _index_modules(self) -> None:
        for root_name in ("local_operator", "scripts", "tests"):
            root = self.repo / root_name
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIR_NAMES]
                if (
                    root_name == "local_operator"
                    and Path(dirpath).relative_to(self.repo).as_posix() == "local_operator/mobile"
                    and "web" in dirnames
                ):
                    dirnames.remove("web")
                for fn in filenames:
                    if not fn.endswith(".py"):
                        continue
                    rel = (Path(dirpath) / fn).relative_to(self.repo).as_posix()
                    parts = rel[:-3].split("/")
                    mod = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
                    self._mod_to_file[mod] = rel
                    self._file_to_mod[rel] = mod

    def _resolve(self, src_rel: str, mod_name: str, level: int, names: Sequence[str]) -> set[str]:
        out: set[str] = set()
        full = self._full_mod_name(src_rel, mod_name, level)
        candidates = [full] if full else []
        for n in names:
            if n != "*":
                candidates.append(f"{full}.{n}" if full else n)
        for cand in candidates:
            parts = cand.split(".")
            for k in range(1, len(parts) + 1):
                sub = ".".join(parts[:k])
                target = self._mod_to_file.get(sub)
                if target is not None:
                    out.add(target)
        return out

    @staticmethod
    def _is_type_checking_guard(test: ast.expr) -> bool:
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            return True
        if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
            return True
        return False

    def _collect_stmts(
        self,
        stmts: Sequence[ast.stmt],
        src_rel: str,
        out: set[str],
        *,
        include_type_checking: bool = False,
    ) -> None:
        for node in stmts:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    out |= self._resolve(src_rel, alias.name, 0, ())
            elif isinstance(node, ast.ImportFrom):
                out |= self._resolve(
                    src_rel,
                    node.module or "",
                    node.level,
                    [alias.name for alias in node.names],
                )
            elif isinstance(node, ast.If):
                if include_type_checking or not self._is_type_checking_guard(node.test):
                    self._collect_stmts(
                        node.body,
                        src_rel,
                        out,
                        include_type_checking=include_type_checking,
                    )
                self._collect_stmts(
                    node.orelse,
                    src_rel,
                    out,
                    include_type_checking=include_type_checking,
                )
            elif isinstance(node, ast.Try):
                self._collect_stmts(
                    node.body, src_rel, out, include_type_checking=include_type_checking
                )
                for handler in node.handlers:
                    self._collect_stmts(
                        handler.body, src_rel, out, include_type_checking=include_type_checking
                    )
                self._collect_stmts(
                    node.orelse, src_rel, out, include_type_checking=include_type_checking
                )
                self._collect_stmts(
                    node.finalbody, src_rel, out, include_type_checking=include_type_checking
                )
            elif isinstance(node, (ast.With, ast.For)):
                self._collect_stmts(
                    node.body, src_rel, out, include_type_checking=include_type_checking
                )

    def _collect_external_stmts(self, stmts: Sequence[ast.stmt], out: set[str]) -> None:
        """Collect non-TYPE_CHECKING top-level external (non-repo) import roots."""
        for node in stmts:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if (
                        top
                        and top not in self._mod_to_file
                        and top not in _STDLIB_NAMES
                        and top not in _BUILTIN_NAMES
                    ):
                        out.add(top)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                top = (node.module or "").split(".", 1)[0]
                if (
                    top
                    and top not in self._mod_to_file
                    and top not in _STDLIB_NAMES
                    and top not in _BUILTIN_NAMES
                ):
                    out.add(top)
            elif isinstance(node, ast.If):
                if not self._is_type_checking_guard(node.test):
                    self._collect_external_stmts(node.body, out)
                self._collect_external_stmts(node.orelse, out)
            elif isinstance(node, ast.Try):
                self._collect_external_stmts(node.body, out)
                for handler in node.handlers:
                    self._collect_external_stmts(handler.body, out)
                self._collect_external_stmts(node.orelse, out)
                self._collect_external_stmts(node.finalbody, out)
            elif isinstance(node, (ast.With, ast.For)):
                self._collect_external_stmts(node.body, out)

    def external_top_level_imports(self, rel: str) -> frozenset[str]:
        """Return memoized top-level non-repo, non-stdlib import roots for ``rel``."""
        cached = self._ext_imports_cache.get(rel)
        if cached is not None:
            return cached
        tree = self._parse_ast(rel)
        if tree is None:
            self._ext_imports_cache[rel] = frozenset()
            return frozenset()
        out: set[str] = set()
        self._collect_external_stmts(tree.body, out)
        # Drop only genuine Python repo top-level modules/packages (ignoring
        # non-Python repo directories like `packaging/` that cannot shadow a
        # Python package unless they contain `__init__.py` or `.py` files).
        filtered: set[str] = set()
        for item in out:
            if self._is_repo_python_top(item):
                continue
            filtered.add(item)
        frozen = frozenset(filtered)
        self._ext_imports_cache[rel] = frozen
        return frozen

    def _is_repo_python_top(self, item: str) -> bool:
        """Return True iff repo root defines a Python module/package named ``item``."""
        if item in self._mod_to_file:
            return True
        if self._hasher is not None:
            if self._hasher.is_file(f"{item}.py") or self._hasher.is_file(f"{item}/__init__.py"):
                return True
            if not self._hasher.is_dir(item):
                return False
        else:
            if (self.repo / f"{item}.py").is_file() or (self.repo / item / "__init__.py").is_file():
                return True
            if not (self.repo / item).is_dir():
                return False
        # PEP 420 namespace package check: a top-level repo dir only participates
        # in Python imports if it contains at least one `.py` module or subpackage.
        top_dir = self.repo / item
        try:
            for entry in top_dir.iterdir():
                if entry.is_file() and entry.name.endswith(".py"):
                    return True
                if entry.is_dir() and (entry / "__init__.py").is_file():
                    return True
        except OSError:
            return False
        return False

    def _collect_pep562_targets(self, tree: ast.Module, src_rel: str, out: set[str]) -> None:
        """Resolve lazy re-export targets for PEP 562 ``def __getattr__`` modules."""
        getattr_fn = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
            ),
            None,
        )
        if getattr_fn is None:
            return
        # Collect imports in `if TYPE_CHECKING:` blocks and inside `__getattr__`,
        # plus dotted/relative module string constants used by `_EXPORTS` maps
        # or `importlib.import_module(".submod", __name__)`.
        self._collect_stmts(tree.body, src_rel, out, include_type_checking=True)
        for subnode in ast.walk(getattr_fn):
            if isinstance(subnode, ast.Import):
                for alias in subnode.names:
                    out |= self._resolve(src_rel, alias.name, 0, ())
            elif isinstance(subnode, ast.ImportFrom):
                out |= self._resolve(
                    src_rel,
                    subnode.module or "",
                    subnode.level,
                    [alias.name for alias in subnode.names],
                )
        for subnode in ast.walk(tree):
            if isinstance(subnode, ast.Constant) and isinstance(subnode.value, str):
                out |= self._resolve_module_str(src_rel, subnode.value)

    def _ancestor_pkg_inits(self, rel: str) -> frozenset[str]:
        """Return existing ancestor package ``__init__.py`` files for ``rel``."""
        cached = self._ancestor_cache.get(rel)
        if cached is not None:
            return cached
        out: set[str] = set()
        if "//" not in rel and "\\" not in rel and not rel.startswith("./"):
            idx = rel.rfind("/")
            while idx > 0:
                init_rel = f"{rel[:idx]}/__init__.py"
                if init_rel != rel and init_rel in self._file_to_mod:
                    out.add(init_rel)
                idx = rel.rfind("/", 0, idx)
        else:
            cur = Path(rel).parent
            while str(cur) not in ("", "."):
                init_rel = (cur / "__init__.py").as_posix()
                if init_rel != rel and init_rel in self._file_to_mod:
                    out.add(init_rel)
                cur = cur.parent
        res = frozenset(out)
        self._ancestor_cache[rel] = res
        return res

    def _collect_stmts_precise(
        self,
        stmts: Sequence[ast.stmt],
        src_rel: str,
        eager_files: set[str],
        pep562_roots: set[str],
        pep562_attrs: set[tuple[str, str]],
    ) -> None:
        """Collect top-level imports separating ancestor-only packages from PEP 562 uses."""
        for node in stmts:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    # `import a.b.c` binds `a` (or `a.b.c` if aliased), allowing
                    # direct attribute reads on any bound dotted prefix.
                    resolved = self._resolve(src_rel, alias.name, 0, ())
                    eager_files |= resolved
                    if alias.asname:
                        target = self._mod_to_file.get(alias.name)
                        if target is not None:
                            pep562_roots.add(target)
                    else:
                        pep562_roots |= resolved
            elif isinstance(node, ast.ImportFrom):
                full = self._full_mod_name(src_rel, node.module or "", node.level)
                base_file = self._mod_to_file.get(full) if full else None
                if full:
                    eager_files |= self._resolve(src_rel, node.module or "", node.level, ())
                base_pep = (
                    self._pep562_info(base_file)
                    if base_file is not None and base_file not in _GLOBAL_CONFTEST_FILES
                    else None
                )
                base_has_ga = base_pep[0] if base_pep is not None else False
                for alias in node.names:
                    aname = alias.name
                    if aname == "*":
                        if base_file is not None:
                            pep562_roots.add(base_file)
                        continue
                    sub_mod = f"{full}.{aname}" if full else aname
                    sub_file = self._mod_to_file.get(sub_mod)
                    if sub_file is not None:
                        eager_files.add(sub_file)
                        eager_files |= self._ancestor_pkg_inits(sub_file)
                        # Caller holds the imported submodule object directly.
                        pep562_roots.add(sub_file)
                        # CPython checks PEP 562 `pkg.__getattr__(aname)` before
                        # importing `pkg/aname.py`, so also track `(base, aname)`
                        # when `base`'s `__getattr__` maps `aname` elsewhere.
                        if base_has_ga and base_pep is not None and base_file is not None:
                            _, _, sym_map, _, tainted_attrs = base_pep
                            mapped = sym_map.get(aname)
                            if (
                                not sym_map
                                or aname in tainted_attrs
                                or (mapped is not None and mapped != frozenset({sub_file}))
                            ):
                                pep562_attrs.add((base_file, aname))
                    elif base_has_ga and base_file is not None:
                        pep562_attrs.add((base_file, aname))
            elif isinstance(node, ast.If):
                if not self._is_type_checking_guard(node.test):
                    self._collect_stmts_precise(
                        node.body, src_rel, eager_files, pep562_roots, pep562_attrs
                    )
                self._collect_stmts_precise(
                    node.orelse, src_rel, eager_files, pep562_roots, pep562_attrs
                )
            elif isinstance(node, ast.Try):
                self._collect_stmts_precise(
                    node.body, src_rel, eager_files, pep562_roots, pep562_attrs
                )
                for handler in node.handlers:
                    self._collect_stmts_precise(
                        handler.body, src_rel, eager_files, pep562_roots, pep562_attrs
                    )
                self._collect_stmts_precise(
                    node.orelse, src_rel, eager_files, pep562_roots, pep562_attrs
                )
                self._collect_stmts_precise(
                    node.finalbody, src_rel, eager_files, pep562_roots, pep562_attrs
                )
            elif isinstance(node, (ast.With, ast.For)):
                self._collect_stmts_precise(
                    node.body, src_rel, eager_files, pep562_roots, pep562_attrs
                )

    @staticmethod
    def _mutated_dict_names(tree: ast.Module) -> set[str]:
        """Return variable names assigned more than once or mutated anywhere in ``tree``."""
        assign_counts: dict[str, int] = {}
        mutated: set[str] = set()
        mutating_methods = frozenset({"update", "setdefault", "pop", "popitem", "clear"})
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assign_counts[tgt.id] = assign_counts.get(tgt.id, 0) + 1
                    elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        mutated.add(tgt.value.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if isinstance(node.target, ast.Name):
                    assign_counts[node.target.id] = assign_counts.get(node.target.id, 0) + 1
                elif isinstance(node.target, ast.Subscript) and isinstance(
                    node.target.value, ast.Name
                ):
                    mutated.add(node.target.value.id)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name):
                    mutated.add(node.target.id)
                elif isinstance(node.target, ast.Subscript) and isinstance(
                    node.target.value, ast.Name
                ):
                    mutated.add(node.target.value.id)
            elif isinstance(node, ast.Delete):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        mutated.add(tgt.id)
                    elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                        mutated.add(tgt.value.id)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in mutating_methods
                and isinstance(node.func.value, ast.Name)
            ):
                mutated.add(node.func.value.id)
        for name, cnt in assign_counts.items():
            if cnt > 1:
                mutated.add(name)
        return mutated

    def _extract_dict_exports(
        self, rel: str, dict_node: ast.Dict, sym_map: dict[str, set[str]]
    ) -> bool:
        """Populate leaf target files from a static dict literal.

        Supports literal string entries and pure ``**dict.fromkeys((...), mod)``
        unpacks (used by ``providers/__init__.py`` and ``ui_console/__init__.py``);
        returns ``False`` (fail closed) on any other ``**spread``.
        """

        def _record_pair(k: str, v_node: ast.expr) -> bool:
            if isinstance(v_node, ast.Constant) and isinstance(v_node.value, str):
                sym_map.setdefault(k, set()).update(
                    self._resolve_module_str(rel, v_node.value, leaf_only=True)
                )
                return True
            if (
                isinstance(v_node, (ast.Tuple, ast.List))
                and v_node.elts
                and isinstance(v_node.elts[0], ast.Constant)
                and isinstance(v_node.elts[0].value, str)
            ):
                sym_map.setdefault(k, set()).update(
                    self._resolve_module_str(rel, v_node.elts[0].value, leaf_only=True)
                )
                return True
            return False

        for k_node, v_node in zip(dict_node.keys, dict_node.values):
            if k_node is None:
                if (
                    isinstance(v_node, ast.Call)
                    and isinstance(v_node.func, ast.Attribute)
                    and isinstance(v_node.func.value, ast.Name)
                    and v_node.func.value.id == "dict"
                    and v_node.func.attr == "fromkeys"
                    and len(v_node.args) == 2
                    and not v_node.keywords
                    and isinstance(v_node.args[0], (ast.Tuple, ast.List, ast.Set))
                    and all(
                        isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        for elt in v_node.args[0].elts
                    )
                ):
                    for elt in v_node.args[0].elts:
                        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        if not _record_pair(elt.value, v_node.args[1]):
                            return False
                    continue
                return False
            if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
                # Non-literal dynamic key can overwrite a static key: fail closed.
                return False
            if not _record_pair(k_node.value, v_node):
                return False
        return True

    def _extract_simple_getattr_branch(
        self, rel: str, stmts: Sequence[ast.stmt]
    ) -> set[str] | None:
        """Extract leaf import deps iff ``stmts`` unconditionally returns/raises with no calls."""
        if not stmts or not isinstance(stmts[-1], (ast.Return, ast.Raise)):
            return None
        deps: set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    target = self._mod_to_file.get(alias.name)
                    if target is None:
                        return None
                    deps.add(target)
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name == "*":
                        return None
                    leaf = self._resolve_leaf_from(rel, stmt.module or "", stmt.level, alias.name)
                    if not leaf:
                        return None
                    deps |= leaf
            elif isinstance(stmt, (ast.Assign, ast.Return, ast.Raise, ast.Pass)):
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call):
                        if not (
                            isinstance(sub.func, ast.Name)
                            and sub.func.id == "globals"
                            and not sub.args
                            and not sub.keywords
                        ):
                            return None
            else:
                return None
        return deps if deps else None

    @staticmethod
    def _may_define_getattr(text: str) -> bool:
        """Fast lexical filter: PEP 3131 identifiers are NFKC-normalized."""
        if "__getattr__" in text:
            return True
        if text.isascii():
            return False
        return "__getattr__" in unicodedata.normalize("NFKC", text)

    def _pep562_info(
        self, rel: str, *, _tree: ast.Module | None = None
    ) -> tuple[bool, frozenset[str], dict[str, frozenset[str]], frozenset[str], frozenset[str]]:
        """Return ``(has_getattr, eager_names, sym_map, all_targets, tainted_attrs)``."""
        cached = self._pep562_info_cache.get(rel)
        if cached is not None:
            return cached
        if _tree is not None:
            tree: ast.Module | None = _tree
        else:
            text = self._read_source_text(rel)
            if text is None or not self._may_define_getattr(text):
                self._pep562_info_cache[rel] = _NO_PEP562
                return _NO_PEP562
            tree = self._parse_ast_from_text(text)
        if tree is None:
            self._pep562_info_cache[rel] = _NO_PEP562
            return _NO_PEP562
        getattr_fn = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
            ),
            None,
        )
        if getattr_fn is None:
            self._pep562_info_cache[rel] = _NO_PEP562
            return _NO_PEP562

        getattr_names = {sub.id for sub in ast.walk(getattr_fn) if isinstance(sub, ast.Name)}
        mutated_names = self._mutated_dict_names(tree)
        # Unconditional top-level bindings take precedence over PEP 562 `__getattr__`.
        eager_names: set[str] = set()
        sym_map: dict[str, set[str]] = {}
        dict_tainted = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name != "__getattr__":
                    eager_names.add(node.name)
            elif isinstance(node, ast.Assign):
                target_names: set[str] = set()
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        eager_names.add(tgt.id)
                        target_names.add(tgt.id)
                used = target_names & getattr_names
                if isinstance(node.value, ast.Dict) and used:
                    if used & mutated_names or not self._extract_dict_exports(
                        rel, node.value, sym_map
                    ):
                        dict_tainted = True
            elif isinstance(node, ast.AnnAssign):
                ann_name = node.target.id if isinstance(node.target, ast.Name) else None
                if ann_name is not None and node.value is not None:
                    eager_names.add(ann_name)
                if (
                    isinstance(node.value, ast.Dict)
                    and ann_name is not None
                    and ann_name in getattr_names
                ):
                    if ann_name in mutated_names or not self._extract_dict_exports(
                        rel, node.value, sym_map
                    ):
                        dict_tainted = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    eager_names.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        eager_names.add(alias.asname or alias.name)
            elif isinstance(node, ast.If) and self._is_type_checking_guard(node.test):
                for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if isinstance(sub, ast.ImportFrom):
                        for alias in sub.names:
                            if alias.name == "*":
                                continue
                            aname = alias.asname or alias.name
                            sym_map.setdefault(aname, set()).update(
                                self._resolve_leaf_from(
                                    rel, sub.module or "", sub.level, alias.name
                                )
                            )

        # Recognize simple leading top-level `if <param> == "FOO": ...` chains
        # inside `__getattr__`. Stop on any unexpected prologue/branch (e.g. an
        # unconditional repo import before the dispatch `if`), and taint the
        # entire mapping if a prologue executes a repo import or mutates `param`.
        param_name = getattr_fn.args.args[0].arg if getattr_fn.args.args else None
        tainted_attrs: set[str] = set()
        clean_branch_ifs: set[int] = set()
        if param_name is not None and not dict_tainted:
            for stmt in getattr_fn.body:
                if isinstance(stmt, ast.Pass) or (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    continue
                if isinstance(stmt, ast.Import) and all(
                    alias.name not in self._mod_to_file for alias in stmt.names
                ):
                    continue
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    # Unconditional repo import executed on every `__getattr__` call.
                    dict_tainted = True
                    break
                if not isinstance(stmt, ast.If):
                    break
                cur_if: ast.If | None = stmt
                chain_clean = True
                while cur_if is not None:
                    if (
                        isinstance(cur_if.test, ast.Compare)
                        and isinstance(cur_if.test.left, ast.Name)
                        and cur_if.test.left.id == param_name
                        and len(cur_if.test.ops) == 1
                        and isinstance(cur_if.test.ops[0], ast.Eq)
                        and len(cur_if.test.comparators) == 1
                        and isinstance(cur_if.test.comparators[0], ast.Constant)
                        and isinstance(cur_if.test.comparators[0].value, str)
                    ):
                        k = cur_if.test.comparators[0].value
                        branch_deps = self._extract_simple_getattr_branch(rel, cur_if.body)
                        if branch_deps and k not in tainted_attrs:
                            sym_map.setdefault(k, set()).update(branch_deps)
                            clean_branch_ifs.add(id(cur_if))
                        else:
                            # Ambiguous/dynamic branch for `k`: override TYPE_CHECKING
                            # and remember `k` for submodule-shadowing checks.
                            sym_map.pop(k, None)
                            tainted_attrs.add(k)
                        if len(cur_if.orelse) == 1 and isinstance(cur_if.orelse[0], ast.If):
                            cur_if = cur_if.orelse[0]
                        elif cur_if.orelse:
                            chain_clean = False
                            cur_if = None
                        else:
                            cur_if = None
                    else:
                        chain_clean = False
                        cur_if = None
                if not chain_clean:
                    break
            # Any later/nested `if <param> == "<k>":` outside the clean leading
            # chain (e.g. after a prologue or dict dispatch) taints `<k>` so
            # neither stale TYPE_CHECKING stubs nor submodule shadowing slip past.
            if not dict_tainted:
                for sub in ast.walk(getattr_fn):
                    if (
                        isinstance(sub, ast.If)
                        and id(sub) not in clean_branch_ifs
                        and isinstance(sub.test, ast.Compare)
                        and isinstance(sub.test.left, ast.Name)
                        and sub.test.left.id == param_name
                        and len(sub.test.ops) == 1
                        and isinstance(sub.test.ops[0], ast.Eq)
                        and len(sub.test.comparators) == 1
                        and isinstance(sub.test.comparators[0], ast.Constant)
                        and isinstance(sub.test.comparators[0].value, str)
                    ):
                        k = sub.test.comparators[0].value
                        sym_map.pop(k, None)
                        tainted_attrs.add(k)

        all_targets: set[str] = set()
        self._collect_pep562_targets(tree, rel, all_targets)
        all_targets.discard(rel)
        all_targets -= _GLOBAL_CONFTEST_FILES
        frozen_map: dict[str, frozenset[str]] = {}
        if not dict_tainted:
            for k, vals in sym_map.items():
                cleaned = (vals - {rel}) - _GLOBAL_CONFTEST_FILES
                if cleaned:
                    frozen_map[k] = frozenset(cleaned)
        res = (
            True,
            frozenset(eager_names),
            frozen_map,
            frozenset(all_targets),
            frozenset(tainted_attrs),
        )
        self._pep562_info_cache[rel] = res
        return res

    def _eager_top_level_imports(
        self, rel: str
    ) -> tuple[frozenset[str], frozenset[str], frozenset[tuple[str, str]]]:
        cached = self._eager_cache.get(rel)
        if cached is not None:
            return cached
        text = self._read_source_text(rel)
        if text is None:
            empty = (frozenset(), frozenset(), frozenset())
            self._eager_cache[rel] = empty
            self._pep562_info_cache.setdefault(rel, _NO_PEP562)
            return empty
        if not self._may_define_getattr(text):
            self._pep562_info_cache.setdefault(rel, _NO_PEP562)
        tree = self._parse_ast_from_text(text)
        if tree is None:
            empty = (frozenset(), frozenset(), frozenset())
            self._eager_cache[rel] = empty
            self._pep562_info_cache.setdefault(rel, _NO_PEP562)
            return empty
        if rel not in self._pep562_info_cache:
            # Extract PEP 562 metadata while `tree` is hot so the AST can be freed immediately.
            self._pep562_info(rel, _tree=tree)
        eager_files: set[str] = set()
        pep562_roots: set[str] = set()
        pep562_attrs: set[tuple[str, str]] = set()
        self._collect_stmts_precise(tree.body, rel, eager_files, pep562_roots, pep562_attrs)
        eager_files |= self._ancestor_pkg_inits(rel)
        eager_files.discard(rel)
        eager_files -= _GLOBAL_CONFTEST_FILES
        pep562_roots.discard(rel)
        pep562_roots -= _GLOBAL_CONFTEST_FILES
        res = (frozenset(eager_files), frozenset(pep562_roots), frozenset(pep562_attrs))
        self._eager_cache[rel] = res
        return res

    def direct_top_level_imports(self, rel: str) -> frozenset[str]:
        cached = self._direct_cache.get(rel)
        if cached is not None:
            return cached
        tree = self._parse_ast(rel)
        if tree is None:
            self._direct_cache[rel] = frozenset()
            return frozenset()
        deps: set[str] = set()
        self._collect_stmts(tree.body, rel, deps)
        self._collect_pep562_targets(tree, rel, deps)
        deps |= self._ancestor_pkg_inits(rel)
        deps.discard(rel)
        # Never expand global conftests (they are in `env_key` globally and
        # their fixture helpers are captured on demand by runtime tracing).
        deps -= _GLOBAL_CONFTEST_FILES
        res = frozenset(deps)
        self._direct_cache[rel] = res
        return res

    def _pep_node(self, rel: str) -> _PreciseNode:
        if rel in _GLOBAL_CONFTEST_FILES or not self._pep562_info(rel)[0]:
            return (_NODE_EAGER, rel)
        return (_NODE_PEP, rel)

    def _attr_node(self, mod_rel: str, attr: str) -> _PreciseNode | None:
        if mod_rel in _GLOBAL_CONFTEST_FILES:
            return None
        has_ga, eager_names, sym_map, _, _ = self._pep562_info(mod_rel)
        if not has_ga or (attr in eager_names and attr not in sym_map):
            return (_NODE_EAGER, mod_rel)
        if sym_map.get(attr):
            return (_NODE_ATTR, mod_rel, attr)
        return (_NODE_PEP, mod_rel)

    def _legacy_neighbors(self, rel: str) -> tuple[str, ...]:
        ancs = self._ancestor_pkg_inits(rel)
        if rel in _GLOBAL_CONFTEST_FILES:
            return tuple(ancs)
        deps = self.direct_top_level_imports(rel)
        return tuple(ancs | deps) if ancs else tuple(deps)

    def _precise_neighbors(self, node: _PreciseNode) -> tuple[_PreciseNode, ...]:
        kind = node[0]
        if kind == _NODE_EAGER:
            rel = node[1]
            nbrs: list[_PreciseNode] = [(_NODE_EAGER, a) for a in self._ancestor_pkg_inits(rel)]
            if rel not in _GLOBAL_CONFTEST_FILES:
                e_deps, p_roots, p_attrs = self._eager_top_level_imports(rel)
                for dep in e_deps:
                    nbrs.append((_NODE_EAGER, dep))
                for root in p_roots:
                    nbrs.append(self._pep_node(root))
                for mod_rel, attr in p_attrs:
                    anode = self._attr_node(mod_rel, attr)
                    if anode is not None:
                        nbrs.append(anode)
            return tuple(dict.fromkeys(nbrs))
        if kind == _NODE_PEP:
            rel = node[1]
            nbrs = [(_NODE_EAGER, rel)]
            if rel not in _GLOBAL_CONFTEST_FILES:
                has_ga, _, _, all_targets, _ = self._pep562_info(rel)
                if has_ga:
                    cur_ancestors = self._ancestor_pkg_inits(rel)
                    for dep in all_targets:
                        if dep in cur_ancestors:
                            nbrs.append((_NODE_EAGER, dep))
                        else:
                            nbrs.append(self._pep_node(dep))
            return tuple(nbrs)
        # _NODE_ATTR
        assert len(node) == 3
        mod_rel, attr = node[1], node[2]
        if mod_rel in _GLOBAL_CONFTEST_FILES:
            return ()
        nbrs = [(_NODE_EAGER, mod_rel)]
        has_ga, eager_names, sym_map, _, _ = self._pep562_info(mod_rel)
        if not has_ga or (attr in eager_names and attr not in sym_map):
            return tuple(nbrs)
        mapped = sym_map.get(attr)
        if mapped:
            for dep in mapped:
                # Fail closed on chained PEP 562 re-export targets.
                nbrs.append(self._pep_node(dep))
        else:
            nbrs.append(self._pep_node(mod_rel))
        return tuple(nbrs)

    @staticmethod
    def _precise_emit(node: _PreciseNode) -> str | None:
        return node[1] if node[0] == _NODE_EAGER else None

    def expand_closure(
        self,
        seed_py_files: Sequence[str],
        *,
        pep562_roots: Sequence[str] | None = None,
        pep562_attrs: Sequence[tuple[str, str]] = (),
    ) -> set[str]:
        """Expand top-level import closure for ``seed_py_files``.

        When ``pep562_roots`` is ``None`` (legacy callers/fragments), every
        reached PEP 562 ``def __getattr__`` module expands all of its lazy
        targets. When supplied, ancestor-only package ``__init__.py`` files
        expand ONLY their eager top-level imports, and ``from pkg import attr``
        resolves only ``attr``'s mapped target (failing closed to full PEP 562
        expansion for bare module imports, wildcards, or unmapped attributes).
        """
        if pep562_roots is None:
            seen: set[str] = set()
            for f in seed_py_files:
                if f not in seen:
                    seen.update(
                        _compute_closure_tarjan(
                            f,
                            self._legacy_closure_cache,
                            self._legacy_neighbors,
                            lambda x: x,
                        )
                    )
            return seen

        seen = set()
        for f in seed_py_files:
            if f not in seen:
                seen.update(
                    _compute_closure_tarjan(
                        (_NODE_EAGER, f),
                        self._precise_closure_cache,
                        self._precise_neighbors,
                        self._precise_emit,
                    )
                )
        for r in pep562_roots:
            node = self._pep_node(r)
            if node[0] == _NODE_EAGER and node[1] in seen:
                continue
            seen.update(
                _compute_closure_tarjan(
                    node,
                    self._precise_closure_cache,
                    self._precise_neighbors,
                    self._precise_emit,
                )
            )
        for mod_rel, attr in pep562_attrs:
            anode = self._attr_node(mod_rel, attr)
            if anode is None:
                continue
            if anode[0] == _NODE_EAGER and anode[1] in seen:
                continue
            seen.update(
                _compute_closure_tarjan(
                    anode,
                    self._precise_closure_cache,
                    self._precise_neighbors,
                    self._precise_emit,
                )
            )
        return seen


@functools.lru_cache(maxsize=4096)
def _ancestor_test_slots(test_rel: str) -> tuple[str, ...]:
    """Return every ancestor subdir ``conftest.py`` and ``__init__.py`` slot for ``test_rel``."""
    slots: list[str] = []
    cur = Path(test_rel).parent
    while str(cur) not in ("", "."):
        for special in ("conftest.py", "__init__.py"):
            cand = (cur / special).as_posix()
            if cand not in _GLOBAL_CONFTEST_FILES:
                slots.append(cand)
        cur = cur.parent
    return tuple(sorted(set(slots)))


def _ancestor_test_files(
    repo: Path,
    test_rel: str,
    *,
    is_file_fn: Callable[[str], bool] | None = None,
) -> set[str]:
    """Return existing subdir `conftest.py` and `__init__.py` ancestors of ``test_rel``."""
    if is_file_fn is not None:
        return {slot for slot in _ancestor_test_slots(test_rel) if is_file_fn(slot)}
    return {slot for slot in _ancestor_test_slots(test_rel) if (repo / slot).is_file()}


def _touched_pkg_data_trees(
    repo: Path,
    dep_py_files: Sequence[str],
    *,
    has_data_cache: dict[str, bool] | None = None,
) -> list[str]:
    """Discover `local_operator/<subpkg>` subtrees with non-`.py` data touched by deps."""
    subpkgs: set[str] = set()
    for rel in dep_py_files:
        if not rel.startswith("local_operator/"):
            continue
        parts = rel.split("/")
        if len(parts) >= 3 and not rel.startswith("local_operator/mobile/web/"):
            subpkgs.add(f"local_operator/{parts[1]}")
    out: list[str] = []
    for tree in sorted(subpkgs):
        cached = has_data_cache.get(tree) if has_data_cache is not None else None
        if cached is not None:
            if cached:
                out.append(tree)
            continue
        root = repo / tree
        if not root.is_dir():
            if has_data_cache is not None:
                has_data_cache[tree] = False
            continue
        # Only attach trees that actually contain at least one non-.py file.
        has_data = False
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _IGNORED_DIR_NAMES
                and not (tree == "local_operator/mobile" and d == "web")
            ]
            if any(not fn.endswith((".py", ".pyc")) for fn in filenames):
                has_data = True
                break
        if has_data_cache is not None:
            has_data_cache[tree] = has_data
        if has_data:
            out.append(tree)
    return out


@contextmanager
def _cache_lock(cache_path: Path) -> Iterator[bool]:
    """Acquire a short-timeout advisory lock beside ``cache_path``."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:  # pragma: no cover - Windows
        yield True
        return
    lock_path = cache_path.parent / f"{cache_path.name}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    deadline = time.monotonic() + LOCK_TIMEOUT_S
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _expand_dist_tokens(
    raw_tokens: set[str],
    external_pkgs: set[str],
    *,
    pkg_to_dists: Mapping[str, Sequence[str]],
    dist_requires: Mapping[str, Sequence[str]],
) -> list[str]:
    """Resolve runtime dist tokens + static AST external pkgs + transitive requires."""
    if "*" in raw_tokens:
        return ["*"]
    dists: set[str] = set()
    missing_pkgs: set[str] = set()
    for tok in raw_tokens:
        if tok == "*":
            return ["*"]
        if tok.startswith("!pkg:"):
            pkg = tok[5:]
            if pkg:
                # Always keep `!pkg:<pkg>` even when `pkg` already has one or
                # more providers (e.g. PEP 420 namespace `opentelemetry-api`) so
                # installing a sibling dist (`opentelemetry-sdk`) invalidates.
                missing_pkgs.add(tok)
                mapped = pkg_to_dists.get(pkg)
                if mapped:
                    dists.update(mapped)
        elif tok:
            dists.add(tok)
    for pkg in external_pkgs:
        mapped = pkg_to_dists.get(pkg)
        if mapped:
            dists.update(mapped)
        elif pkg:
            missing_pkgs.add(f"!pkg:{pkg}")
    closure: set[str] = set()
    stack = list(dists)
    while stack:
        cur = stack.pop()
        if cur in closure:
            continue
        closure.add(cur)
        for dep in dist_requires.get(cur, ()):
            if dep not in closure:
                stack.append(dep)
    return sorted(closure | missing_pkgs)


def _empty_store() -> dict[str, Any]:
    return {"schema": SCHEMA_VERSION, "paths": [], "dists": [], "envs": {}}


def load_store(cache_path: Path) -> dict[str, Any]:
    """Load cache JSON (plain or `.gz`) fail-open: missing/corrupt returns empty store."""
    if not cache_path.is_file():
        return _empty_store()
    try:
        raw_bytes = cache_path.read_bytes()
        if cache_path.name.endswith(".gz") or raw_bytes.startswith(b"\x1f\x8b"):
            raw_text = gzip.decompress(raw_bytes).decode("utf-8")
        else:
            raw_text = raw_bytes.decode("utf-8")
        data = json.loads(raw_text)
    except (
        OSError,
        EOFError,
        gzip.BadGzipFile,
        zlib.error,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return _empty_store()
    if (
        not isinstance(data, dict)
        or data.get("schema") != SCHEMA_VERSION
        or not isinstance(data.get("paths"), list)
        or not isinstance(data.get("envs"), dict)
    ):
        return _empty_store()
    raw_dists = data.get("dists")
    if raw_dists is None:
        data["dists"] = []
    elif not isinstance(raw_dists, list):
        return _empty_store()
    return data


def _safe_float(value: Any, default: float | None = None) -> float | None:
    """Parse finite numeric values fail-open; reject booleans and corrupt strings."""
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num or num in (float("inf"), float("-inf")):
        return default
    return num


def _compact_and_save_store(
    cache_path: Path,
    store: dict[str, Any],
    *,
    prune_days: int = DEFAULT_PRUNE_DAYS,
    max_entries_per_file: int = MAX_ENTRIES_PER_FILE,
    max_env_keys: int = MAX_ENV_KEYS,
) -> None:
    """Prune stale entries, re-intern path indices, and write atomically (plain or `.gz`)."""
    now = time.time()
    cutoff = now - max(prune_days, 1) * 86400
    max_entries = max(max_entries_per_file, 1)
    max_envs = max(max_env_keys, 1)
    old_paths_raw = store.get("paths", [])
    old_paths: list[str] = [p for p in old_paths_raw if isinstance(p, str)]
    old_dists_raw = store.get("dists", [])
    old_dists: list[str] = [d for d in old_dists_raw if isinstance(d, str)]

    # Prune old/corrupt entries & drop empty files/envs.
    envs_raw: dict[str, Any] = store.get("envs", {})
    env_latest_ts: list[tuple[float, str]] = []
    cleaned_envs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for env_key, env_obj in envs_raw.items():
        if not isinstance(env_key, str) or not isinstance(env_obj, dict):
            continue
        files_map = env_obj.get("files", {})
        if not isinstance(files_map, dict):
            continue
        new_files: dict[str, list[dict[str, Any]]] = {}
        latest = 0.0
        for test_rel, entries in files_map.items():
            if not isinstance(test_rel, str) or not isinstance(entries, list):
                continue
            kept_pairs: list[tuple[float, dict[str, Any]]] = []
            for e in entries:
                if not isinstance(e, dict) or not isinstance(e.get("digest"), str):
                    continue
                rec_ts = _safe_float(e.get("recorded_at"))
                if rec_ts is None or rec_ts < cutoff:
                    continue
                kept_pairs.append((rec_ts, e))
            kept_pairs.sort(key=lambda pair: pair[0], reverse=True)
            kept_pairs = kept_pairs[:max_entries]
            if kept_pairs:
                new_files[test_rel] = [pair[1] for pair in kept_pairs]
                latest = max(latest, kept_pairs[0][0])
        if new_files:
            cleaned_envs[env_key] = new_files
            env_latest_ts.append((latest, env_key))

    env_latest_ts.sort(reverse=True)
    kept_env_keys = {ek for _, ek in env_latest_ts[:max_envs]}

    # Rebuild compact interned path and dist tables referencing only surviving entries.
    path_to_id: dict[str, int] = {}
    new_paths: list[str] = []
    dist_to_id: dict[str, int] = {}
    new_dists: list[str] = []

    def intern(p: str) -> int:
        idx = path_to_id.get(p)
        if idx is None:
            idx = len(new_paths)
            path_to_id[p] = idx
            new_paths.append(p)
        return idx

    def intern_dist(d: str) -> int:
        idx = dist_to_id.get(d)
        if idx is None:
            idx = len(new_dists)
            dist_to_id[d] = idx
            new_dists.append(d)
        return idx

    def decode_list(raw_list: Any, table: list[str]) -> list[str]:
        if not isinstance(raw_list, list):
            return []
        res: list[str] = []
        for item in raw_list:
            if isinstance(item, int) and not isinstance(item, bool) and 0 <= item < len(table):
                res.append(table[item])
            elif isinstance(item, str):
                res.append(item)
        return res

    out_envs: dict[str, Any] = {}
    for env_key in sorted(kept_env_keys):
        re_files: dict[str, list[dict[str, Any]]] = {}
        for test_rel, entries in sorted(cleaned_envs[env_key].items()):
            re_entries: list[dict[str, Any]] = []
            for e in entries:
                dur = _safe_float(e.get("duration_s", 0.0), default=0.0)
                rec_ts = _safe_float(e.get("recorded_at", now), default=now)
                raw_x = e.get("x")
                decoded_x = decode_list(raw_x, old_dists) if isinstance(raw_x, list) else ["*"]
                re_entries.append(
                    {
                        "digest": e["digest"],
                        "f": [intern(p) for p in decode_list(e.get("f", []), old_paths)],
                        "d": [intern(p) for p in decode_list(e.get("d", []), old_paths)],
                        "p": [intern(p) for p in decode_list(e.get("p", []), old_paths)],
                        "x": [intern_dist(d) for d in decoded_x],
                        "duration_s": round(dur if dur is not None else 0.0, 4),
                        "recorded_at": round(rec_ts if rec_ts is not None else now, 2),
                    }
                )
            re_files[test_rel] = re_entries
        out_envs[env_key] = {"files": re_files}

    final = {
        "schema": SCHEMA_VERSION,
        "paths": new_paths,
        "dists": new_dists,
        "envs": out_envs,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.parent / f"{cache_path.name}.{os.getpid()}.tmp"
    payload = json.dumps(final, separators=(",", ":")).encode("utf-8")
    if cache_path.name.endswith(".gz"):
        tmp.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    else:
        tmp.write_bytes(payload)
    for attempt in range(5):
        try:
            os.replace(tmp, cache_path)
            return
        except (PermissionError, OSError):
            if attempt < 4:
                time.sleep(0.02 * (attempt + 1))
    # Fail open if a concurrent Windows writer still holds the target file.
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


@dataclass(frozen=True)
class FilterResult:
    hits: tuple[str, ...]
    misses: tuple[str, ...]
    uncacheable: tuple[tuple[str, str], ...]
    estimated_saved_s: float
    env_key: str


def filter_targets(
    repo: Path,
    cache_path: Path,
    targets: Sequence[str],
    *,
    python_exe: str | None = None,
) -> FilterResult:
    """Partition ``targets`` into verified cache hits vs files that must run."""
    dist_snap = _collect_dist_snapshot(python_exe)
    env_key = compute_env_key(repo, python_exe=python_exe, _dist_snapshot=dist_snap)
    store = load_store(cache_path)
    paths_table: list[str] = store.get("paths", [])
    dists_table: list[str] = store.get("dists", [])
    env_files: Mapping[str, Any] = (store.get("envs", {}).get(env_key) or {}).get("files", {})
    hasher = _RepoHasher(repo)
    guard_files = _guard_file_set()

    hits: list[str] = []
    misses: list[str] = []
    uncacheable: list[tuple[str, str]] = []
    saved_s = 0.0

    for raw_target in targets:
        target = raw_target.strip()
        if not target:
            continue
        reason = static_exclusion_reason(repo, target, _guard_files=guard_files)
        if reason is not None:
            uncacheable.append((target, reason))
            misses.append(target)
            continue
        entries = env_files.get(target)
        if not isinstance(entries, list) or not entries:
            misses.append(target)
            continue
        matched_duration: float | None = None
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            expected_digest = entry.get("digest")
            if not isinstance(expected_digest, str):
                continue
            raw_x = entry.get("x")
            try:
                dep_files = [paths_table[i] for i in entry.get("f", ())]
                dep_dirs = [paths_table[i] for i in entry.get("d", ())]
                pkg_trees = [paths_table[i] for i in entry.get("p", ())]
                dep_dists = [dists_table[i] for i in raw_x] if isinstance(raw_x, list) else ["*"]
            except (IndexError, TypeError):
                continue
            current_digest = hasher.entry_digest(
                env_key,
                dep_files,
                dep_dirs,
                pkg_trees,
                dep_dists=dep_dists,
                dist_versions=dist_snap["versions"],
                all_dists_hash=dist_snap["all_dists_hash"],
                pkg_to_dists=dist_snap["pkg_to_dists"],
                test_rel=target,
            )
            if current_digest is not None and current_digest == expected_digest:
                dur = _safe_float(entry.get("duration_s", 0.0), default=0.0)
                matched_duration = dur if dur is not None else 0.0
                break
        if matched_duration is not None:
            hits.append(target)
            saved_s += matched_duration
        else:
            misses.append(target)

    return FilterResult(
        hits=tuple(hits),
        misses=tuple(misses),
        uncacheable=tuple(uncacheable),
        estimated_saved_s=round(saved_s, 2),
        env_key=env_key,
    )


@dataclass(frozen=True)
class MergeStats:
    fragments_read: int
    cached: int
    evicted: int
    skipped_tainted: int
    skipped_incomplete: int
    skipped_static: int
    env_key: str


def merge_fragments(
    repo: Path,
    cache_path: Path,
    fragments_dir: Path,
    *,
    python_exe: str | None = None,
    env_key: str | None = None,
    prune_days: int = DEFAULT_PRUNE_DAYS,
    max_entries_per_file: int = MAX_ENTRIES_PER_FILE,
    max_env_keys: int = MAX_ENV_KEYS,
) -> MergeStats:
    """Merge recorded pytest fragments into ``cache_path`` atomically."""
    if env_key is not None:
        if not re.fullmatch(r"[0-9a-f]{32}", env_key):
            raise ValueError(f"invalid env_key (expected 32 lowercase hex chars): {env_key!r}")
        resolved_env_key = env_key
    else:
        resolved_env_key = compute_env_key(repo, python_exe=python_exe)
    fragment_paths = (
        sorted(fragments_dir.rglob("fragment-*.json")) if fragments_dir.is_dir() else []
    )
    if not fragment_paths:
        return MergeStats(0, 0, 0, 0, 0, 0, resolved_env_key)

    # Aggregate across workers/shards by test file.
    collected_max: dict[str, int] = {}
    deselected_all: set[str] = set()
    partial_all: set[str] = set()
    agg_py: dict[str, set[str]] = {}
    agg_pep562_roots: dict[str, set[str]] = {}
    agg_pep562_attrs: dict[str, set[tuple[str, str]]] = {}
    agg_pep562_precise: dict[str, bool] = {}
    agg_cond_gates: dict[str, set[str]] = {}
    agg_cond_deps: dict[str, dict[str, Any]] = {}
    corrupt_cond_gates: set[str] = set()
    agg_data: dict[str, set[str]] = {}
    agg_dirs: dict[str, set[str]] = {}
    agg_dists: dict[str, set[str]] = {}
    agg_mod_dists: dict[str, set[str]] = {}
    agg_file_workers: dict[str, list[int]] = {}
    worker_dist_meta: list[dict[str, Any] | None] = []
    agg_tainted: dict[str, bool] = {}
    agg_passed: dict[str, set[str]] = {}
    agg_skipped: dict[str, set[str]] = {}
    agg_failed: dict[str, set[str]] = {}
    agg_duration: dict[str, float] = {}

    read_ok = 0
    for fpath in fragment_paths:
        try:
            frag = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(frag, dict) or frag.get("schema") != 1:
            continue
        read_ok += 1
        for rel, cnt in (frag.get("collected_counts") or {}).items():
            if isinstance(rel, str) and isinstance(cnt, int):
                collected_max[rel] = max(collected_max.get(rel, 0), cnt)
        for rel in frag.get("deselected_files") or ():
            if isinstance(rel, str):
                deselected_all.add(rel)
        for rel in frag.get("partial_files") or ():
            if isinstance(rel, str):
                partial_all.add(rel)
        global_taint = bool(frag.get("global_taint_reason"))
        is_controller = bool(frag.get("is_controller"))
        worker_idx = -1
        worker_session_dists: set[str] = set()
        if not is_controller:
            raw_inst = frag.get("installed_dists")
            raw_p2d = frag.get("pkg_to_dists")
            raw_req = frag.get("dist_requires")
            raw_all_hash = frag.get("all_dists_hash")
            if (
                isinstance(raw_inst, dict)
                and isinstance(raw_p2d, dict)
                and isinstance(raw_req, dict)
                and isinstance(raw_all_hash, str)
                and raw_all_hash
            ):
                worker_meta: dict[str, Any] | None = {
                    "versions": {
                        str(k): str(v)
                        for k, v in raw_inst.items()
                        if isinstance(k, str) and isinstance(v, str)
                    },
                    "pkg_to_dists": {
                        str(k): [str(x) for x in v if isinstance(x, str)]
                        for k, v in raw_p2d.items()
                        if isinstance(k, str) and isinstance(v, list)
                    },
                    "requires": {
                        str(k): [str(x) for x in v if isinstance(x, str)]
                        for k, v in raw_req.items()
                        if isinstance(k, str) and isinstance(v, list)
                    },
                    "all_dists_hash": raw_all_hash,
                }
            else:
                worker_meta = None
            worker_idx = len(worker_dist_meta)
            worker_dist_meta.append(worker_meta)
            raw_sess_dists = frag.get("session_dists")
            if isinstance(raw_sess_dists, list) and all(
                isinstance(x, str) and x for x in raw_sess_dists
            ):
                worker_session_dists = set(raw_sess_dists)
            elif raw_sess_dists is not None:
                # Corrupt session_dists payload: fail closed to all_dists_hash.
                worker_session_dists = {"*"}
            raw_mod_dists = frag.get("module_import_dists")
            if isinstance(raw_mod_dists, dict):
                for mrel, mdists in raw_mod_dists.items():
                    if isinstance(mrel, str) and isinstance(mdists, list):
                        agg_mod_dists.setdefault(mrel, set()).update(
                            x for x in mdists if isinstance(x, str) and x
                        )
        raw_cond_deps = frag.get("conditional_deps")
        if not is_controller and raw_cond_deps is not None:
            if isinstance(raw_cond_deps, dict):
                for gate_rel, cinfo in raw_cond_deps.items():
                    if not isinstance(gate_rel, str) or not isinstance(cinfo, dict):
                        continue
                    bucket = agg_cond_deps.setdefault(
                        gate_rel,
                        {
                            "py_files": set(),
                            "pep562_roots": set(),
                            "pep562_attrs": set(),
                            "precise": True,
                            "data_files": set(),
                            "dir_deps": set(),
                            "third_party_dists": set(),
                        },
                    )
                    bucket["py_files"].update(
                        x for x in (cinfo.get("py_files") or ()) if isinstance(x, str)
                    )
                    bucket["data_files"].update(
                        x for x in (cinfo.get("data_files") or ()) if isinstance(x, str)
                    )
                    bucket["dir_deps"].update(
                        x for x in (cinfo.get("dir_deps") or ()) if isinstance(x, str)
                    )
                    bucket["third_party_dists"].update(
                        x
                        for x in (cinfo.get("third_party_dists") or ())
                        if isinstance(x, str) and x
                    )
                    croots = cinfo.get("pep562_roots")
                    cattrs = cinfo.get("pep562_attrs")
                    if isinstance(croots, list) and isinstance(cattrs, list):
                        for r in croots:
                            if isinstance(r, str) and r:
                                bucket["pep562_roots"].add(r)
                            else:
                                bucket["precise"] = False
                        for tok in cattrs:
                            if isinstance(tok, str) and "::" in tok:
                                mrel, aname = tok.split("::", 1)
                                if mrel and aname:
                                    bucket["pep562_attrs"].add((mrel, aname))
                                    continue
                            bucket["precise"] = False
                    else:
                        bucket["precise"] = False
        for rel, info in (frag.get("files") or {}).items():
            if not isinstance(rel, str) or not isinstance(info, dict):
                continue
            agg_failed.setdefault(rel, set()).update(info.get("failed_nodes") or ())
            if is_controller:
                # Controller fragments only carry failures/metadata; never trust
                # them for passed_nodes, py_files, or duration_s (a crashed
                # worker's missing fragment must fail closed).
                if global_taint or bool(info.get("tainted")):
                    agg_tainted[rel] = True
                continue
            agg_file_workers.setdefault(rel, []).append(worker_idx)
            agg_py.setdefault(rel, set()).update(info.get("py_files") or ())
            raw_roots = info.get("pep562_roots")
            raw_attrs = info.get("pep562_attrs")
            if isinstance(raw_roots, list) and isinstance(raw_attrs, list):
                valid_meta = True
                parsed_roots: list[str] = []
                for r in raw_roots:
                    if isinstance(r, str) and r:
                        parsed_roots.append(r)
                    else:
                        valid_meta = False
                        break
                parsed_attrs: list[tuple[str, str]] = []
                if valid_meta:
                    for tok in raw_attrs:
                        if isinstance(tok, str) and "::" in tok:
                            mrel, aname = tok.split("::", 1)
                            if mrel and aname:
                                parsed_attrs.append((mrel, aname))
                                continue
                        valid_meta = False
                        break
                if valid_meta:
                    if rel not in agg_pep562_precise:
                        agg_pep562_precise[rel] = True
                    agg_pep562_roots.setdefault(rel, set()).update(parsed_roots)
                    agg_pep562_attrs.setdefault(rel, set()).update(parsed_attrs)
                else:
                    # Corrupt fragment metadata: fail closed to full expansion.
                    agg_pep562_precise[rel] = False
            else:
                # Fail closed if any worker fragment lacks precise PEP 562 metadata.
                agg_pep562_precise[rel] = False
            raw_gates = info.get("conditional_gates")
            if raw_gates is not None:
                if isinstance(raw_gates, list) and all(isinstance(g, str) and g for g in raw_gates):
                    agg_cond_gates.setdefault(rel, set()).update(raw_gates)
                else:
                    corrupt_cond_gates.add(rel)
            agg_data.setdefault(rel, set()).update(info.get("data_files") or ())
            agg_dirs.setdefault(rel, set()).update(info.get("dir_deps") or ())
            raw_file_dists = info.get("third_party_dists")
            if isinstance(raw_file_dists, list) and all(
                isinstance(x, str) and x for x in raw_file_dists
            ):
                agg_dists.setdefault(rel, set()).update(raw_file_dists)
                agg_dists[rel] |= worker_session_dists
            else:
                # Legacy/corrupt fragment without valid per-file dists: fail closed.
                agg_dists.setdefault(rel, set()).add("*")
            agg_tainted[rel] = (
                agg_tainted.get(rel, False) or bool(info.get("tainted")) or global_taint
            )
            agg_passed.setdefault(rel, set()).update(info.get("passed_nodes") or ())
            agg_skipped.setdefault(rel, set()).update(info.get("skipped_nodes") or ())
            dur = _safe_float(info.get("duration_s", 0.0), default=0.0)
            agg_duration[rel] = agg_duration.get(rel, 0.0) + (dur if dur is not None else 0.0)

    if read_ok == 0:
        return MergeStats(0, 0, 0, 0, 0, 0, resolved_env_key)

    hasher = _RepoHasher(repo)
    resolver = _TopLevelImportResolver(repo, hasher=hasher)
    guard_files = _guard_file_set()
    now = time.time()
    fallback_dist_snap: dict[str, Any] | None = None

    new_entries: dict[str, dict[str, Any]] = {}
    evict_files: set[str] = set()
    skipped_tainted = 0
    skipped_incomplete = 0
    skipped_static = 0

    for rel in sorted(agg_py.keys() | agg_passed.keys() | agg_failed.keys()):
        failed = agg_failed.get(rel, set())
        if failed:
            evict_files.add(rel)
            continue
        if static_exclusion_reason(repo, rel, _guard_files=guard_files) is not None:
            skipped_static += 1
            continue
        if agg_tainted.get(rel, False) or rel in deselected_all or rel in partial_all:
            skipped_tainted += 1
            continue
        passed = agg_passed.get(rel, set())
        skipped = agg_skipped.get(rel, set())
        expected = collected_max.get(rel, 0)
        executed = len(passed | skipped)
        if not passed or expected <= 0 or executed != expected:
            skipped_incomplete += 1
            continue
        runtime_py = agg_py.get(rel, set())
        if not runtime_py:
            skipped_incomplete += 1
            continue

        if rel in corrupt_cond_gates:
            skipped_incomplete += 1
            continue
        ancestors = _ancestor_test_files(repo, rel, is_file_fn=hasher.is_file)
        file_py = (runtime_py | ancestors | {rel}) - _GLOBAL_CONFTEST_FILES
        file_data = set(agg_data.get(rel, set()))
        file_dirs = set(agg_dirs.get(rel, set()))
        file_dists = set(agg_dists.get(rel, set()))
        precise = agg_pep562_precise.get(rel, False)
        file_roots = set(agg_pep562_roots.get(rel, set())) - _GLOBAL_CONFTEST_FILES
        file_attrs = set(agg_pep562_attrs.get(rel, set()))
        gates = agg_cond_gates.get(rel, set())
        applied_gates: set[str] = set()
        missing_gate = False
        if precise:
            expanded_py = resolver.expand_closure(
                sorted(file_py),
                pep562_roots=sorted(file_roots),
                pep562_attrs=sorted(file_attrs),
            )
        else:
            expanded_py = resolver.expand_closure(sorted(file_py))
        while gates:
            triggered = (gates - applied_gates) & expanded_py
            if not triggered:
                break
            added_py: set[str] = set()
            added_roots: set[str] = set()
            added_attrs: set[tuple[str, str]] = set()
            flipped_to_legacy = False
            for gate_rel in sorted(triggered):
                applied_gates.add(gate_rel)
                cdeps = agg_cond_deps.get(gate_rel)
                if cdeps is None:
                    missing_gate = True
                    break
                new_py = cdeps["py_files"] - _GLOBAL_CONFTEST_FILES
                file_py |= new_py
                added_py |= new_py
                file_data |= cdeps["data_files"]
                file_dirs |= cdeps["dir_deps"]
                file_dists |= cdeps["third_party_dists"]
                if not cdeps["precise"]:
                    if precise:
                        flipped_to_legacy = True
                    precise = False
                else:
                    new_roots = cdeps["pep562_roots"] - _GLOBAL_CONFTEST_FILES
                    new_attrs = cdeps["pep562_attrs"]
                    file_roots |= new_roots
                    file_attrs |= new_attrs
                    added_roots |= new_roots
                    added_attrs |= new_attrs
            if missing_gate:
                break
            if flipped_to_legacy:
                expanded_py = resolver.expand_closure(sorted(file_py))
            elif precise:
                expanded_py |= resolver.expand_closure(
                    sorted(added_py - expanded_py),
                    pep562_roots=sorted(added_roots),
                    pep562_attrs=sorted(added_attrs),
                )
            else:
                expanded_py |= resolver.expand_closure(sorted(added_py - expanded_py))
        if missing_gate:
            skipped_incomplete += 1
            continue
        dep_files = sorted(
            f
            for f in (expanded_py | ancestors | file_data)
            if f not in _GLOBAL_CONFTEST_FILES and hasher.is_file(f)
        )
        # Keep absent/non-dir repo-relative paths in `dep_dirs`: `dir_hash()`
        # binds them to explicit sentinels (`<missing>`, `<not_dir>`,
        # `<dangling_symlink>`) so creating a previously missing walked
        # directory invalidates cached tests immediately.
        dep_dirs = sorted(
            d
            for d in file_dirs
            if d == "."
            or (isinstance(d, str) and d and not d.startswith("/") and ".." not in d.split("/"))
        )
        pkg_trees = _touched_pkg_data_trees(
            repo, list(expanded_py), has_data_cache=hasher._pkg_has_data_cache
        )
        # Resolve per-file third-party dists using worker metadata (never
        # requiring the merge process itself to have project deps installed).
        worker_metas = [worker_dist_meta[i] for i in agg_file_workers.get(rel, ())]
        if worker_metas and all(m is not None for m in worker_metas):
            primary_meta = worker_metas[0]
            assert primary_meta is not None
            # Layer 1 (cold-import bubbling across expanded repo py closure) +
            # Layer 2 (static top-level external AST imports across closure).
            # Skip the cache harness files themselves (`tests/ci_test_cache.py`,
            # `scripts/test_cache.py`) because they import `importlib.metadata`
            # solely for dependency recording, not as a test dependency.
            ext_pkgs: set[str] = set()
            for py_rel in expanded_py | ancestors:
                if py_rel in agg_mod_dists:
                    file_dists |= agg_mod_dists[py_rel]
                if py_rel not in ("tests/ci_test_cache.py", "scripts/test_cache.py"):
                    ext_pkgs |= resolver.external_top_level_imports(py_rel)
            dep_dists = _expand_dist_tokens(
                file_dists,
                ext_pkgs,
                pkg_to_dists=primary_meta["pkg_to_dists"],
                dist_requires=primary_meta["requires"],
            )
            # Fail closed if multiple workers executed items of the SAME test
            # file under disagreeing versions of any dist it depends on.
            consistent = True
            for other in worker_metas[1:]:
                assert other is not None
                for tok in dep_dists:
                    if tok == "*":
                        if other["all_dists_hash"] != primary_meta["all_dists_hash"]:
                            consistent = False
                            break
                    elif tok.startswith("!pkg:"):
                        pkg = tok[5:]
                        if sorted(other["pkg_to_dists"].get(pkg, ())) != sorted(
                            primary_meta["pkg_to_dists"].get(pkg, ())
                        ):
                            consistent = False
                            break
                    else:
                        if other["versions"].get(tok) != primary_meta["versions"].get(tok):
                            consistent = False
                            break
                if not consistent:
                    break
            if not consistent:
                skipped_incomplete += 1
                continue
            digest = hasher.entry_digest(
                resolved_env_key,
                dep_files,
                dep_dirs,
                pkg_trees,
                dep_dists=dep_dists,
                dist_versions=primary_meta["versions"],
                all_dists_hash=primary_meta["all_dists_hash"],
                pkg_to_dists=primary_meta["pkg_to_dists"],
                test_rel=rel,
            )
        else:
            # Legacy/synthetic fragment without worker dist metadata: fail
            # closed to `all_dists_hash` from the merge interpreter.
            if fallback_dist_snap is None:
                fallback_dist_snap = _collect_dist_snapshot(python_exe)
            dep_dists = ["*"]
            digest = hasher.entry_digest(
                resolved_env_key,
                dep_files,
                dep_dirs,
                pkg_trees,
                dep_dists=dep_dists,
                dist_versions=fallback_dist_snap["versions"],
                all_dists_hash=fallback_dist_snap["all_dists_hash"],
                pkg_to_dists=fallback_dist_snap["pkg_to_dists"],
                test_rel=rel,
            )
        if digest is None:
            skipped_incomplete += 1
            continue
        new_entries[rel] = {
            "digest": digest,
            "f": dep_files,
            "d": dep_dirs,
            "p": pkg_trees,
            "x": dep_dists,
            "duration_s": round(agg_duration.get(rel, 0.0), 4),
            "recorded_at": round(now, 2),
        }

    if not new_entries and not evict_files:
        return MergeStats(
            read_ok,
            0,
            0,
            skipped_tainted,
            skipped_incomplete,
            skipped_static,
            resolved_env_key,
        )

    evicted_count = 0
    max_entries = max(max_entries_per_file, 1)
    with _cache_lock(cache_path) as acquired:
        if not acquired:
            return MergeStats(
                read_ok,
                0,
                0,
                skipped_tainted,
                skipped_incomplete,
                skipped_static,
                resolved_env_key,
            )
        store = load_store(cache_path)
        env_obj = store.setdefault("envs", {}).setdefault(resolved_env_key, {"files": {}})
        files_map: dict[str, list[dict[str, Any]]] = env_obj.setdefault("files", {})
        for rel in evict_files:
            if rel in files_map:
                del files_map[rel]
                evicted_count += 1
        for rel, entry in new_entries.items():
            existing = files_map.get(rel, [])
            # Replace matching digest in-place; otherwise prepend and cap LRU.
            deduped = [
                e for e in existing if isinstance(e, dict) and e.get("digest") != entry["digest"]
            ]
            files_map[rel] = [entry] + deduped[: max_entries - 1]
        _compact_and_save_store(
            cache_path,
            store,
            prune_days=prune_days,
            max_entries_per_file=max_entries,
            max_env_keys=max_env_keys,
        )

    return MergeStats(
        fragments_read=read_ok,
        cached=len(new_entries),
        evicted=evicted_count,
        skipped_tainted=skipped_tainted,
        skipped_incomplete=skipped_incomplete,
        skipped_static=skipped_static,
        env_key=resolved_env_key,
    )


def _expand_local_targets(repo: Path, raw_targets: Sequence[str]) -> list[str]:
    """Expand directories into sorted unit test files; preserve explicit selectors."""
    expanded: list[str] = []
    seen: set[str] = set()

    def add(item: str) -> None:
        if item not in seen:
            seen.add(item)
            expanded.append(item)

    items = list(raw_targets) if raw_targets else ["tests/unit"]
    for raw in items:
        if "::" in raw:
            add(raw)
            continue
        p = Path(raw)
        abs_p = p if p.is_absolute() else (repo / p)
        if abs_p.is_dir():
            candidates = sorted({*abs_p.rglob("test_*.py"), *abs_p.rglob("*_test.py")})
            for f in candidates:
                if f.is_file():
                    try:
                        rel = f.relative_to(repo).as_posix()
                    except ValueError:
                        continue
                    if not rel.startswith("tests/e2e/"):
                        add(rel)
        elif abs_p.is_file():
            try:
                add(abs_p.relative_to(repo).as_posix())
            except ValueError:
                add(raw)
        else:
            add(raw)
    return expanded


def _cmd_filter(args: argparse.Namespace) -> int:
    repo = Path(args.root).resolve()
    cache_path = Path(args.cache)
    raw_lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    targets = [ln.strip() for ln in raw_lines if ln.strip()]
    res = filter_targets(repo, cache_path, targets, python_exe=args.python)
    out_path = Path(args.output)
    out_path.write_text(("\n".join(res.misses) + ("\n" if res.misses else "")), encoding="utf-8")
    if args.hits_out:
        Path(args.hits_out).write_text(
            ("\n".join(res.hits) + ("\n" if res.hits else "")),
            encoding="utf-8",
        )
    msg = (
        f"test-cache filter (env={res.env_key[:12]}): "
        f"{len(res.hits)}/{len(targets)} cached hits skipped "
        f"(est {res.estimated_saved_s:.1f}s saved), "
        f"{len(res.misses)} to run ({len(res.uncacheable)} uncacheable)"
    )
    print(msg)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(f"- {msg}\n")
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    repo = Path(args.root).resolve()
    cache_path = Path(args.cache)
    stats = merge_fragments(
        repo,
        cache_path,
        Path(args.fragments_dir),
        python_exe=args.python,
        env_key=args.env_key or None,
        prune_days=args.prune_days,
        max_entries_per_file=args.max_entries_per_file,
        max_env_keys=args.max_env_keys,
    )
    print(
        f"test-cache merge (env={stats.env_key[:12]}): "
        f"fragments={stats.fragments_read} cached={stats.cached} evicted={stats.evicted} "
        f"skipped_tainted={stats.skipped_tainted} skipped_incomplete={stats.skipped_incomplete} "
        f"skipped_static={stats.skipped_static}"
    )
    return 0


def _cmd_env_key(args: argparse.Namespace) -> int:
    repo = Path(args.root).resolve()
    print(compute_env_key(repo, python_exe=args.python))
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    repo = Path(args.root).resolve()
    python_exe = args.python or None
    py_ver = _python_major_minor(python_exe)
    cache_path = Path(args.cache) if args.cache else default_cache_path(python_version=py_ver)
    env_key = compute_env_key(repo, python_exe=python_exe)
    if not cache_path.is_file():
        print(f"test-cache stats: no cache file at {cache_path} (env={env_key[:12]})")
        return 0
    store = load_store(cache_path)
    envs = store.get("envs", {})
    cur_files = (envs.get(env_key) or {}).get("files", {})
    total_entries = sum(len(v) for v in cur_files.values() if isinstance(v, list))
    size_kb = cache_path.stat().st_size / 1024.0
    print(
        f"test-cache stats: {cache_path} ({size_kb:.1f} KiB) | "
        f"envs={len(envs)} | current_env={env_key[:12]} "
        f"files={len(cur_files)} entries={total_entries} paths={len(store.get('paths', []))}"
    )
    return 0


def _cmd_clear(args: argparse.Namespace) -> int:
    python_exe = getattr(args, "python", None) or None
    py_ver = _python_major_minor(python_exe)
    cache_path = Path(args.cache) if args.cache else default_cache_path(python_version=py_ver)
    if cache_path.exists():
        cache_path.unlink()
        print(f"test-cache clear: removed {cache_path}")
    else:
        print(f"test-cache clear: nothing at {cache_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    repo = Path(args.root).resolve()
    python_exe = args.python or sys.executable
    py_ver = _python_major_minor(python_exe)
    cache_path = Path(args.cache) if args.cache else default_cache_path(python_version=py_ver)

    if args.affected:
        since_rev = args.since or "origin/main"
        base = affected_tests.ci_scope.resolve_base(since_rev, cwd=repo)
        if base is None:
            print(
                f"test-cache: cannot resolve base {since_rev!r}; pass explicit targets instead",
                file=sys.stderr,
            )
            return 2
        paths = affected_tests.ci_scope.collect_paths(base, local=True, cwd=repo)
        if paths is None:
            print("test-cache: git diff failed; pass explicit targets instead", file=sys.stderr)
            return 2
        sel = affected_tests.select(repo, paths)
        targets = list(sel.targets)
        if sel.wide:
            print(
                f"test-cache: INFRA paths touched ({', '.join(sel.wide)}); "
                "cache lookup bypassed for safety."
            )
            args.no_cache = True
    else:
        targets = _expand_local_targets(repo, args.targets)

    if not targets:
        print("test-cache: no test targets selected.")
        return 0

    extra_pytest = list(args.pytest_args or ())
    if extra_pytest and extra_pytest[0] == "--":
        extra_pytest = extra_pytest[1:]

    # Partial selection flags disable cache hits cleanly (fail-closed).
    has_filter_flag = any(
        a in ("-k", "-m", "--deselect", "--lf", "--last-failed", "--ff")
        or a.startswith(("-k", "-m", "--deselect="))
        for a in extra_pytest
    )
    use_lookup = (not args.no_cache) and (not args.record_only) and (not has_filter_flag)

    t0 = time.monotonic()
    if use_lookup:
        fres = filter_targets(repo, cache_path, targets, python_exe=python_exe)
        to_run = list(fres.misses)
        hits_count = len(fres.hits)
        saved_s = fres.estimated_saved_s
        uncacheable_count = len(fres.uncacheable)
    else:
        to_run = list(targets)
        hits_count = 0
        saved_s = 0.0
        uncacheable_count = 0

    if not to_run:
        dt = time.monotonic() - t0
        print(
            f"test-cache: {hits_count}/{len(targets)} cached hits "
            f"(0 to run, est {saved_s:.1f}s saved) in {dt:.2f}s"
        )
        return 0

    print(
        f"test-cache: {hits_count}/{len(targets)} cached hits skipped "
        f"(est {saved_s:.1f}s saved); running {len(to_run)} target(s) "
        f"({uncacheable_count} uncacheable)..."
    )

    with tempfile.TemporaryDirectory(prefix="lop-test-cache-run-") as tmp_root:
        frag_dir = Path(tmp_root) / "fragments"
        frag_dir.mkdir(parents=True, exist_ok=True)
        cmd = [python_exe, "-m", "pytest", "-p", "tests.ci_test_cache"]
        if args.workers is not None:
            cmd.extend(["-n", str(args.workers)])
        elif len(to_run) <= 3:
            cmd.extend(["-n", "0"])
        else:
            cmd.extend(["-n", "4"])
        cmd.extend(extra_pytest)
        cmd.extend(to_run)

        if args.isolate:
            iso_home = Path(tmp_root) / "home"
            iso_home.mkdir(parents=True, exist_ok=True)
            env = {
                "HOME": str(iso_home),
                "LOCAL_OPERATOR_CONFIG_DIR": str(iso_home / ".local-operator"),
                "LOCAL_OPERATOR_NO_NOTIFICATIONS": "1",
                "PATH": os.environ.get("PATH", ""),
                "TERM": os.environ.get("TERM", "xterm-256color"),
                "PYTHONPATH": str(repo),
                RECORD_DIR_ENV: str(frag_dir),
                REPO_ROOT_ENV: str(repo),
            }
            if sys.platform == "win32":
                iso_tmp = Path(tmp_root) / "tmp"
                iso_tmp.mkdir(parents=True, exist_ok=True)
                for key in (
                    "SYSTEMROOT",
                    "COMSPEC",
                    "PATHEXT",
                    "WINDIR",
                    "OS",
                    "PROCESSOR_ARCHITECTURE",
                    "NUMBER_OF_PROCESSORS",
                    "SYSTEMDRIVE",
                ):
                    if key in os.environ:
                        env[key] = os.environ[key]
                env["USERPROFILE"] = str(iso_home)
                env["APPDATA"] = str(iso_home / "AppData" / "Roaming")
                env["LOCALAPPDATA"] = str(iso_home / "AppData" / "Local")
                env["TEMP"] = str(iso_tmp)
                env["TMP"] = str(iso_tmp)
            elif "TMPDIR" in os.environ:
                env["TMPDIR"] = os.environ["TMPDIR"]
        else:
            env = dict(os.environ)
            env.setdefault("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1")
            env[RECORD_DIR_ENV] = str(frag_dir)
            env[REPO_ROOT_ENV] = str(repo)

        proc = subprocess.run(cmd, cwd=str(repo), env=env)
        mstats = merge_fragments(
            repo,
            cache_path,
            frag_dir,
            python_exe=python_exe,
            prune_days=args.prune_days,
        )
        dt = time.monotonic() - t0
        print(
            f"test-cache summary: exit={proc.returncode} | "
            f"hits={hits_count} ran={len(to_run)} newly_cached={mstats.cached} "
            f"evicted={mstats.evicted} | wall={dt:.2f}s | cache={cache_path}"
        )
        return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Content-addressed cross-branch & local unit-test result cache."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("filter", help="Filter a newline-separated test list against a cache.")
    pf.add_argument("--cache", required=True, help="Path to cache JSON file.")
    pf.add_argument("--in", dest="input", required=True, help="Input test file list.")
    pf.add_argument("--out", dest="output", required=True, help="Output filtered test list.")
    pf.add_argument(
        "--hits-out", default="", help="Optional path to write skipped cache-hit files."
    )
    pf.add_argument("--summary", default="", help="Optional markdown summary file to append to.")
    pf.add_argument("--root", default=".", help="Repository root.")
    pf.add_argument("--python", default=None, help="Target Python interpreter for env_key.")
    pf.set_defaults(func=_cmd_filter)

    pm = sub.add_parser("merge", help="Merge recorded fragment JSONs into a cache file.")
    pm.add_argument("--cache", required=True, help="Path to cache JSON (or .json.gz) file.")
    pm.add_argument("--fragments-dir", required=True, help="Directory holding fragment-*.json.")
    pm.add_argument("--root", default=".", help="Repository root.")
    pm.add_argument("--python", default=None, help="Target Python interpreter for env_key.")
    pm.add_argument(
        "--env-key",
        default="",
        help="Explicit 32-hex env_key captured from recording shards (skips interpreter probe).",
    )
    pm.add_argument("--prune-days", type=int, default=DEFAULT_PRUNE_DAYS)
    pm.add_argument("--max-entries-per-file", type=int, default=MAX_ENTRIES_PER_FILE)
    pm.add_argument("--max-env-keys", type=int, default=MAX_ENV_KEYS)
    pm.set_defaults(func=_cmd_merge)

    pe = sub.add_parser("env-key", help="Print the 32-hex environment cache key.")
    pe.add_argument("--root", default=".", help="Repository root.")
    pe.add_argument("--python", default=None, help="Target Python interpreter for env_key.")
    pe.set_defaults(func=_cmd_env_key)

    ps = sub.add_parser("stats", help="Show cache stats.")
    ps.add_argument("--cache", default="", help="Optional explicit cache JSON path.")
    ps.add_argument("--root", default=".", help="Repository root.")
    ps.add_argument("--python", default=None, help="Target Python interpreter.")
    ps.set_defaults(func=_cmd_stats)

    pc = sub.add_parser("clear", help="Delete the local cache file.")
    pc.add_argument("--cache", default="", help="Optional explicit cache JSON path.")
    pc.add_argument("--python", default=None, help="Target Python interpreter.")
    pc.set_defaults(func=_cmd_clear)

    pr = sub.add_parser("run", help="Run unit tests with cross-branch local caching.")
    pr.add_argument("targets", nargs="*", help="Files or directories to run (default: tests/unit).")
    pr.add_argument(
        "--affected", action="store_true", help="Select tests via scripts/affected_tests.py."
    )
    pr.add_argument("--since", default="", help="Base revision for --affected.")
    pr.add_argument("--cache", default="", help="Optional explicit cache JSON path.")
    pr.add_argument("--no-cache", action="store_true", help="Skip cache lookup (still records).")
    pr.add_argument("--record-only", action="store_true", help="Run all targets and record cache.")
    pr.add_argument("--python", default="", help="Python interpreter to invoke pytest with.")
    pr.add_argument("--workers", type=int, default=None, help="Override pytest -n worker count.")
    pr.add_argument("--isolate", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--root", default=".", help="Repository root.")
    pr.add_argument("--prune-days", type=int, default=DEFAULT_PRUNE_DAYS)
    pr.set_defaults(func=_cmd_run)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Split on `--` BEFORE argparse so `run <target> -- -k <expr>` never lets
    # `targets` (`nargs="*"`) swallow post-`--` pytest flags.
    if "--" in raw:
        idx = raw.index("--")
        pre_dash = raw[:idx]
        post_dash = raw[idx + 1 :]
    else:
        pre_dash = raw
        post_dash = []
    parser = build_parser()
    args = parser.parse_args(pre_dash)
    args.pytest_args = post_dash
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
