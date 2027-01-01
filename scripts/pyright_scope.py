#!/usr/bin/env python3
"""Scope PR `pyright` runs to changed Python files plus depth-1 reverse importers.

WHY THIS EXISTS (GH #4074)
--------------------------
Whole-tree `pyright` across ~4,600 Python files takes ~530 s (~9 min) on
ubuntu-latest — 26% of `ci.yml`'s entire runtime — on every single PR push.
Measured on 2 changed files, scoped `pyright` takes ~6 s (~86x faster).

Including **depth-1 reverse importers** catches caller type breaks when a
function signature or return type changes, while keeping PR pushes under ~30 s.
Whole-tree `pyright` still runs on:
  * non-PR events (`schedule` nightly, `workflow_dispatch`, release `push: main`),
  * any PR touching type-checking / dependency / CI config (`pyproject.toml`,
    `pyrightconfig.json`, `uv.lock`, `.github/workflows/ci.yml`,
    `scripts/pyright_scope.py`, or any `.pyi` stub),
  * any PR whose changed + depth-1 set exceeds `MAX_SCOPED_FILES`,
  * any git/diff error (strictly fail-open to `mode=full`).

Stdlib only, so a broken install never decides what gets type-checked.
"""

from __future__ import annotations

import argparse
import ast
import functools
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

FULL_FALLBACK_PATHS: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "pyrightconfig.json",
        "uv.lock",
        ".github/workflows/ci.yml",
        "scripts/pyright_scope.py",
    }
)

#: Above this many files, whole-tree pyright is safer. Because `ci.yml` batches
#: large pyright target lists into bounded ~1,100-file invocations (avoiding
#: both ARG_MAX and V8 heap/GC thrashing), 2,000 (~39% of the ~5,166-file tree)
#: keeps core hub-module PRs (e.g. config/types/asks with ~1,100-1,600 depth-1
#: importers) on the fast scoped path instead of running all ~5,166 files.
MAX_SCOPED_FILES = 2000
GIT_TIMEOUT_S = 60

#: Pyright 1.1.414 built-in excludes used when `[tool.pyright].exclude` is unset.
_DEFAULT_PYRIGHT_EXCLUDES: tuple[str, ...] = (
    "**/node_modules",
    "**/__pycache__",
    "**/.*",
    "**/__editable__.*",
)

_IMPORT_LINE_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+([A-Za-z_][A-Za-z0-9_.]*)[ \t]+import[ \t]+([^\n#]+)"
    r"|import[ \t]+([^\n#]+))",
    re.MULTILINE,
)

# Zero-wildcard trigger regex: jumps directly to lines containing triple quotes
# or `import` at C speed, skipping ~95% of non-import Python source lines.
_IMPORT_TRIGGER_RE = re.compile(r'"""|\'\'\'|\bimport\b')
_IMPORT_LINE_TOK_RE = re.compile(
    r"#[^\n]*"
    r'|(?<![A-Za-z0-9_])(?:[fF][rR]?|[rR][fF])(?="""|\'\'\'|"|\')'
    r'|"""|\'\'\''
    r'|"(?:[^"\\\n]|\\.)*"'
    r"|'(?:[^'\\\n]|\\.)*'"
    r"""|["']"""
    r"|(?:^|[;:])[ \t]*("
    r"from(?:(?:[ \t]|\\\r?\n)*\.+[A-Za-z0-9_.]*(?:[ \t]|\\\r?\n)+"
    r"|(?:[ \t]|\\\r?\n)*\.+"
    r"|(?:[ \t]|\\\r?\n)+[A-Za-z_][A-Za-z0-9_.]*(?:[ \t]|\\\r?\n)+)"
    r"import(?:(?:[ \t]|\\\r?\n)+|(?=[(*]))"
    r"|import(?:[ \t]|\\\r?\n)+"
    r")",
    re.MULTILINE,
)


@dataclass(frozen=True)
class PyrightScope:
    mode: str  # "full" | "changed" | "none"
    reason: str
    files: tuple[str, ...]
    benchmarks_changed: bool


def _load_pyright_excludes(root: Path) -> list[str]:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return list(_DEFAULT_PYRIGHT_EXCLUDES)
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return list(_DEFAULT_PYRIGHT_EXCLUDES)
    pyright_cfg = data.get("tool", {}).get("pyright", {})
    if "exclude" not in pyright_cfg:
        return list(_DEFAULT_PYRIGHT_EXCLUDES)
    raw = pyright_cfg.get("exclude", [])
    return [str(x).strip().strip("/").removeprefix("./") for x in raw if str(x).strip()]


@functools.lru_cache(maxsize=256)
def _compile_exclude_pattern(pat: str) -> re.Pattern[str]:
    """Compile one Pyright-style glob exclude pattern to an anchored regex.

    Matches Pyright's path-glob semantics: ``**/`` matches zero or more path
    segments, ``**`` matches any substring, ``*`` matches within a single path
    segment, ``?`` matches one non-slash character, and matching a directory
    excludes all descendants beneath it.
    """
    norm = pat.replace("\\", "/").strip().strip("/").removeprefix("./")
    out = ["^"]
    idx = 0
    length = len(norm)
    while idx < length:
        if norm[idx : idx + 3] == "**/":
            out.append("(?:.*/)?")
            idx += 3
        elif norm[idx : idx + 2] == "**":
            out.append(".*")
            idx += 2
        elif norm[idx] == "*":
            out.append("[^/]*")
            idx += 1
        elif norm[idx] == "?":
            out.append("[^/]")
            idx += 1
        else:
            out.append(re.escape(norm[idx]))
            idx += 1
    out.append("(?:/.*)?$")
    return re.compile("".join(out))


def _is_excluded(rel: str, excludes: Sequence[str]) -> bool:
    norm_rel = rel.replace("\\", "/").removeprefix("./")
    for pat in excludes:
        if _compile_exclude_pattern(pat).match(norm_rel):
            return True
    return False


def discover_project_files(root: Path) -> list[str] | None:
    """Discover all non-excluded ``.py``/``.pyi`` files matching Pyright's default root scan.

    Returns ``None`` (fail-safe to monolithic ``pyright``) if a separate
    ``pyrightconfig.json`` exists or ``[tool.pyright]`` defines an explicit
    ``include`` list, so batched whole-tree invocation can never diverge from
    custom config discovery rules.
    """
    if (root / "pyrightconfig.json").is_file():
        return None
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return None
        pyright_cfg = data.get("tool", {}).get("pyright", {})
        if pyright_cfg.get("include"):
            return None
    excludes = _load_pyright_excludes(root)
    compiled = [_compile_exclude_pattern(pat) for pat in excludes]

    def _excluded(rel: str) -> bool:
        return any(rx.match(rel) for rx in compiled)

    discovered: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        dirnames[:] = sorted(
            d for d in dirnames if not _excluded(f"{rel_dir}/{d}" if rel_dir else d)
        )
        for name in sorted(filenames):
            if name.endswith((".py", ".pyi")):
                rel = f"{rel_dir}/{name}" if rel_dir else name
                if not _excluded(rel):
                    discovered.append(rel)
    discovered.sort()
    return discovered


def _module_name(rel: str) -> str | None:
    if not rel.endswith(".py"):
        return None
    stripped = rel[:-3]
    if stripped.endswith("/__init__"):
        stripped = stripped[: -len("/__init__")]
    elif stripped == "__init__":
        return None
    parts = stripped.split("/")
    if not all(p.isidentifier() for p in parts):
        return None
    return ".".join(parts)


def _add_with_ancestors(modules: set[str], dotted: str) -> None:
    parts = dotted.split(".")
    for idx in range(1, len(parts) + 1):
        modules.add(".".join(parts[:idx]))


def _regex_imported_modules(text: str) -> set[str]:
    """Fallback single-line extractor used only when a file fails `ast.parse`."""
    modules: set[str] = set()
    for match in _IMPORT_LINE_RE.finditer(text):
        from_mod, from_names, imp_names = match.groups()
        if from_mod:
            _add_with_ancestors(modules, from_mod)
            if from_names:
                for item in from_names.split(","):
                    name = item.strip().split(" as ", 1)[0].strip().strip("()")
                    if name and name != "*" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                        modules.add(f"{from_mod}.{name}")
        elif imp_names:
            for item in imp_names.split(","):
                name = item.strip().split(" as ", 1)[0].strip()
                if name and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name):
                    _add_with_ancestors(modules, name)
    return modules


def _find_triple_end(text: str, quote: str, pos: int) -> int:
    """Return index immediately after closing triple quote, or ``len(text)``."""
    n = len(text)
    while pos < n:
        idx = text.find(quote, pos)
        if idx < 0:
            return n
        bs = 0
        k = idx - 1
        while k >= 0 and text[k] == "\\":
            bs += 1
            k -= 1
        if bs % 2 == 0:
            end = idx + 3
            while end < n and text[end] == quote[0]:
                end += 1
            if (end - idx) in (4, 5):
                return end
            return idx + 3
        pos = idx + 1
    return n


def _read_import_stmt(text: str, start: int, after_kw: int) -> tuple[str, int]:
    """Slice one import statement from ``start`` across parens/backslashes."""
    n = len(text)
    pos = after_kw
    depth = 0
    while pos < n:
        ch = text[pos]
        if ch == "#":
            nl = text.find("\n", pos)
            pos = n if nl < 0 else nl
            continue
        if ch == "(":
            depth += 1
            pos += 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
            pos += 1
            continue
        if ch == "\\":
            if pos + 1 < n and text[pos + 1] == "\n":
                pos += 2
                continue
            if pos + 2 < n and text[pos + 1 : pos + 3] == "\r\n":
                pos += 3
                continue
            pos += 1
            continue
        if ch == "\n" or (ch == ";" and depth == 0):
            if depth == 0:
                # Keep `;` unconsumed so `_IMPORT_LINE_TOK_RE` sees the statement
                # boundary before any semicolon-chained follow-up import.
                return text[start:pos], pos if ch == ";" else pos + 1
            pos += 1
            continue
        pos += 1
    return text[start:n], n


def _extract_import_statements(text: str) -> list[str] | None:
    """Extract only import statements from ``text`` without parsing the full AST.

    Returns ``None`` if a preceding backslash continuation makes line-level
    skipping ambiguous, letting the caller fall back cleanly to full ``ast.parse``.
    """
    if "import" not in text:
        return []
    stmts: list[str] = []
    pos = 0
    n = len(text)
    trig_search = _IMPORT_TRIGGER_RE.search
    tok_search = _IMPORT_LINE_TOK_RE.search
    while pos < n:
        tm0 = trig_search(text, pos)
        if tm0 is None:
            break
        hit = tm0.start()
        line_start = text.rfind("\n", 0, hit) + 1
        nl = text.find("\n", hit)
        line_end = n if nl < 0 else nl
        if line_start >= 2 and (
            text[line_start - 2] == "\\"
            or (line_start >= 3 and text[line_start - 2] == "\r" and text[line_start - 3] == "\\")
        ):
            return None
        lpos = max(pos, line_start)
        jumped = False
        while lpos < line_end:
            tm = tok_search(text, lpos, line_end)
            if tm is None:
                break
            kw = tm.group(1)
            if kw is not None:
                stmt, next_pos = _read_import_stmt(text, tm.start(1), tm.end(1))
                stmts.append(stmt)
                pos = next_pos
                if pos > line_end:
                    jumped = True
                    break
                lpos = pos
                continue
            tok = tm.group(0)
            if tok[0] in "fFrR":
                # Python 3.12+ PEP 701 allows arbitrary quotes and newlines inside
                # f-string `{...}` expressions; fall back to full `ast.parse` on any
                # triple-quoted f-string or interpolated f-string on a triggered line.
                if "{" in text[tm.end() : line_end] or text.startswith(('"""', "'''"), tm.end()):
                    return None
                lpos = tm.end()
                continue
            if tok == '"""' or tok == "'''":
                next_pos = _find_triple_end(text, tok, tm.end())
                if next_pos > line_end:
                    pos = next_pos
                    jumped = True
                    break
                lpos = next_pos
                continue
            if tok in ('"', "'"):
                # Unclosed or unpaired quote (e.g. closing half of a multiline
                # PEP 701 f-string); fall back to full `ast.parse`.
                return None
            lpos = tm.end()
        if not jumped:
            pos = line_end + 1
    return stmts


def _modules_from_import_nodes(nodes: Sequence[ast.AST], *, rel: str | None) -> set[str]:
    pkg_parts: list[str] | None = None
    if rel:
        norm_rel = rel.replace("\\", "/").removeprefix("./")
        pkg_parts = norm_rel.split("/")[:-1]

    modules: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    _add_with_ancestors(modules, alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if pkg_parts is None:
                    continue
                up = node.level - 1
                if up > len(pkg_parts):
                    continue
                base_parts = pkg_parts[: len(pkg_parts) - up] if up else list(pkg_parts)
                if node.module:
                    base_parts.extend(node.module.split("."))
                from_mod = ".".join(base_parts)
            else:
                from_mod = node.module or ""

            if from_mod:
                _add_with_ancestors(modules, from_mod)
                for alias in node.names:
                    if alias.name and alias.name != "*":
                        modules.add(f"{from_mod}.{alias.name}")
            else:
                for alias in node.names:
                    if alias.name and alias.name != "*":
                        modules.add(alias.name)
    return modules


def direct_imported_modules(text: str, *, rel: str | None = None) -> set[str]:
    """Return dotted module names directly imported by Python source ``text``.

    Extracts only import statements (preserving multiline parenthesized imports,
    backslash continuations, ``if TYPE_CHECKING:`` blocks, lazy function-local
    imports, and relative imports resolved against ``rel`` while skipping
    strings and comments) and parses that compact block with ``ast.parse``,
    falling back to full-file ``ast.parse`` on any ambiguity or syntax error.
    Shared with ``scripts/merge_gate_plan.py`` (stdlib-only so both scripts
    remain runnable standalone when extracted from trusted ``HEAD^1``).
    """
    stmts = _extract_import_statements(text)
    if stmts is not None:
        if not stmts:
            return set()
        try:
            tree = ast.parse("\n".join(stmts))
        except (SyntaxError, ValueError):
            pass
        else:
            return _modules_from_import_nodes(tree.body, rel=rel)

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return _regex_imported_modules(text)
    return _modules_from_import_nodes(list(ast.walk(tree)), rel=rel)


def _direct_imported_modules(text: str, *, rel: str | None = None) -> set[str]:
    return direct_imported_modules(text, rel=rel)


def _git_env() -> dict[str, str]:
    # Prevent partial clones / promisor remotes from hanging on network fetches
    # when verifying a missing commit SHA; non-interactive fail-open is required.
    env = dict(os.environ)
    env["GIT_NO_LAZY_FETCH"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _repo_python_files(root: Path, excludes: Sequence[str]) -> list[str]:
    try:
        proc = subprocess.run(
            ["git", "-c", "core.quotePath=false", "ls-files", "-z", "--", "*.py"],
            cwd=root,
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        proc = None
    if proc is not None and proc.returncode == 0:
        candidates = [p for p in proc.stdout.split("\0") if p and (root / p).is_file()]
    else:
        candidates = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if p.is_file()]
    return sorted(p for p in candidates if not _is_excluded(p, excludes))


def _build_prefilter(
    target_modules: set[str],
    changed_paths: Sequence[str] = (),
) -> tuple[tuple[tuple[str, str | None, str | None], ...], tuple[str, ...]]:
    """Build mathematically sound substring/path prefilters for ``target_modules``.

    Any file outside ``a/b/`` that statically imports ``a.b.c`` must name BOTH
    ``b`` and ``c`` in its source text (even via relative ``from ..b import c``);
    only files inside ``a/b/`` can omit ``b`` via ``from .c`` / ``from ..c``.
    Files inside an edited package's ``__init__.py`` directory can also omit
    the package name via ``from . import X``.
    """
    filters: list[tuple[str, str | None, str | None]] = []
    for mod in sorted(target_modules):
        parts = mod.split(".")
        stem = parts[-1]
        if len(parts) >= 2:
            filters.append((stem, parts[-2], "/".join(parts[:-1]) + "/"))
        else:
            filters.append((stem, None, None))
    init_pkg_prefixes = tuple(
        sorted(
            {rel[: -len("__init__.py")] for rel in changed_paths if rel.endswith("/__init__.py")}
        )
    )
    return tuple(filters), init_pkg_prefixes


def _may_import_target(
    rel: str,
    text: str,
    filters: Sequence[tuple[str, str | None, str | None]],
    init_pkg_prefixes: Sequence[str],
) -> bool:
    if init_pkg_prefixes and any(rel.startswith(prefix) for prefix in init_pkg_prefixes):
        return True
    for stem, parent, parent_dir in filters:
        if stem not in text:
            continue
        if (
            parent is None
            or parent in text
            or (parent_dir is not None and rel.startswith(parent_dir))
        ):
            return True
    return False


def _depth1_importers(root: Path, changed_py: Sequence[str], excludes: Sequence[str]) -> set[str]:
    changed_set = set(changed_py)
    target_modules = {m for rel in changed_set if (m := _module_name(rel))}
    if not target_modules:
        return set()
    filters, init_pkg_prefixes = _build_prefilter(target_modules, tuple(changed_set))
    importers: set[str] = set()
    for rel in _repo_python_files(root, excludes):
        if rel in changed_set:
            continue
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not _may_import_target(rel, text, filters, init_pkg_prefixes):
            continue
        if direct_imported_modules(text, rel=rel) & target_modules:
            importers.add(rel)
    return importers


def _verify_commit(root: Path, rev: str) -> bool:
    """Return True only when ``rev`` resolves locally to a real commit object."""
    try:
        verify = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
            cwd=root,
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return verify.returncode == 0


def _git_diff_changed_paths(root: Path, base: str, head: str) -> list[str] | None:
    """Return all changed paths between ``base`` and ``head`` (both sides of renames).

    Uses ``--name-status -z -M`` so deleted (``D``) and renamed (``R``) modules
    keep their old paths for reverse-importer lookup. Returns ``None`` on any
    git error or timeout so callers fail open to ``mode="full"``.
    """
    cmd = ["git", "-c", "core.quotePath=false", "diff", "--name-status", "-z", "-M", base, head]
    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            env=_git_env(),
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    parts = [p for p in proc.stdout.split("\0") if p]
    paths: list[str] = []
    idx = 0
    while idx < len(parts):
        status = parts[idx]
        code = status[:1]
        if code in ("R", "C") and idx + 2 < len(parts):
            if code == "R":
                paths.append(parts[idx + 1])
            paths.append(parts[idx + 2])
            idx += 3
        elif idx + 1 < len(parts):
            paths.append(parts[idx + 1])
            idx += 2
        else:
            break
    return sorted(set(p.replace("\\", "/").removeprefix("./") for p in paths if p))


def select(
    root: Path,
    *,
    event: str,
    base: str = "HEAD^1",
    head: str = "HEAD",
    all_changed: Sequence[str] | None = None,
    existing_py_changed: Sequence[str] | None = None,
) -> PyrightScope:
    """Decide whether to run whole-tree, scoped, or no `pyright`."""
    if event != "pull_request":
        return PyrightScope(
            mode="full",
            reason=f"event is {event!r}, not pull_request",
            files=(),
            benchmarks_changed=True,
        )

    if all_changed is None:
        if not _verify_commit(root, base):
            return PyrightScope(
                mode="full",
                reason=f"{base} unresolvable (fail-open)",
                files=(),
                benchmarks_changed=True,
            )
        all_changed = _git_diff_changed_paths(root, base, head)
        if all_changed is None:
            return PyrightScope(
                mode="full",
                reason="git diff failed (fail-open)",
                files=(),
                benchmarks_changed=True,
            )

    changed_list = [p.replace("\\", "/").removeprefix("./") for p in all_changed if p]
    if not changed_list:
        return PyrightScope(
            mode="full",
            reason=f"empty diff against {base} (fail-open)",
            files=(),
            benchmarks_changed=True,
        )

    benchmarks_changed = any(p.startswith("benchmarks/harness_cost/") for p in changed_list)

    config_hits = sorted(p for p in changed_list if p in FULL_FALLBACK_PATHS or p.endswith(".pyi"))
    if config_hits:
        return PyrightScope(
            mode="full",
            reason=f"config/stub/workflow touched: {', '.join(config_hits[:5])}",
            files=(),
            benchmarks_changed=True,
        )

    excludes = _load_pyright_excludes(root)
    # Include deleted and renamed-from `.py` paths when looking up reverse
    # importers so callers with newly broken `reportMissingImports` are still
    # type-checked, while passing ONLY files that still exist on disk to pyright.
    py_candidates = sorted(
        {
            p
            for p in (
                *changed_list,
                *(
                    p.replace("\\", "/").removeprefix("./")
                    for p in (existing_py_changed or ())
                    if p
                ),
            )
            if p.endswith(".py") and not _is_excluded(p, excludes)
        }
    )
    if not py_candidates:
        return PyrightScope(
            mode="none",
            reason=f"0 unexcluded .py files in diff ({len(changed_list)} path(s) changed)",
            files=(),
            benchmarks_changed=benchmarks_changed,
        )

    existing_py = sorted(p for p in py_candidates if (root / p).is_file())
    importers = _depth1_importers(root, py_candidates, excludes)
    targets = tuple(sorted(set(existing_py) | importers))
    if not targets:
        return PyrightScope(
            mode="none",
            reason=(
                f"0 surviving .py files and 0 depth-1 importers "
                f"({len(py_candidates)} deleted .py path(s))"
            ),
            files=(),
            benchmarks_changed=benchmarks_changed,
        )

    if len(targets) > MAX_SCOPED_FILES:
        return PyrightScope(
            mode="full",
            reason=(
                f"{len(targets)} changed + depth-1 importer file(s) exceeds "
                f"MAX_SCOPED_FILES={MAX_SCOPED_FILES}; falling back to whole-tree"
            ),
            files=(),
            benchmarks_changed=benchmarks_changed,
        )

    deleted_count = len(py_candidates) - len(existing_py)
    deleted_note = f" + {deleted_count} deleted/renamed .py path(s)" if deleted_count else ""
    return PyrightScope(
        mode="changed",
        reason=(
            f"{len(existing_py)} changed .py file(s){deleted_note} + "
            f"{len(importers)} depth-1 importer(s)"
        ),
        files=targets,
        benchmarks_changed=benchmarks_changed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Select PR-scoped pyright targets")
    ap.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    ap.add_argument("--base", default="HEAD^1")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--root", default=".")
    ap.add_argument(
        "--out-file",
        default=str(Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "pyright_files.txt"),
    )
    ap.add_argument("--github-output")
    ns = ap.parse_args(argv)

    result = select(Path(ns.root).resolve(), event=ns.event, base=ns.base, head=ns.head)
    out_file = Path(ns.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(
        b"".join(
            f"{('./' + item if item.startswith('-') else item)}\0".encode("utf-8")
            for item in result.files
        )
    )

    print(f"pyright scope: mode={result.mode} ({result.reason})")
    lines = [
        f"mode={result.mode}",
        f"count={len(result.files)}",
        f"benchmarks_changed={'true' if result.benchmarks_changed else 'false'}",
    ]
    if ns.github_output:
        with open(ns.github_output, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
