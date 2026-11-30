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
import fnmatch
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

#: Above this many files, whole-tree pyright is safer and avoids huge argv lists.
MAX_SCOPED_FILES = 300
GIT_TIMEOUT_S = 60

_IMPORT_LINE_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+([A-Za-z_][A-Za-z0-9_.]*)[ \t]+import[ \t]+([^\n#]+)"
    r"|import[ \t]+([^\n#]+))",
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
        return []
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    raw = data.get("tool", {}).get("pyright", {}).get("exclude", [])
    return [str(x).strip().strip("/").removeprefix("./") for x in raw if str(x).strip()]


def _is_excluded(rel: str, excludes: Sequence[str]) -> bool:
    parts = Path(rel).parts
    for pat in excludes:
        if rel == pat or rel.startswith(f"{pat}/"):
            return True
        if fnmatch.fnmatch(rel, pat) or any(fnmatch.fnmatch(p, pat) for p in parts):
            return True
    return False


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


def _direct_imported_modules(text: str) -> set[str]:
    modules: set[str] = set()
    for match in _IMPORT_LINE_RE.finditer(text):
        from_mod, from_names, imp_names = match.groups()
        if from_mod:
            modules.add(from_mod)
            if from_names:
                for item in from_names.split(","):
                    name = item.strip().split(" as ", 1)[0].strip().strip("()")
                    if name and name != "*" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                        modules.add(f"{from_mod}.{name}")
        elif imp_names:
            for item in imp_names.split(","):
                name = item.strip().split(" as ", 1)[0].strip()
                if name and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name):
                    modules.add(name)
    return modules


def _repo_python_files(root: Path, excludes: Sequence[str]) -> list[str]:
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z", "--", "*.py"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
        check=False,
    )
    if proc.returncode == 0:
        candidates = [p for p in proc.stdout.split("\0") if p and (root / p).is_file()]
    else:
        candidates = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if p.is_file()]
    return sorted(p for p in candidates if not _is_excluded(p, excludes))


def _depth1_importers(root: Path, changed_py: Sequence[str], excludes: Sequence[str]) -> set[str]:
    target_modules = {m for rel in changed_py if (m := _module_name(rel))}
    if not target_modules:
        return set()
    stems = tuple({m.rsplit(".", 1)[-1] for m in target_modules})
    importers: set[str] = set()
    for rel in _repo_python_files(root, excludes):
        if rel in changed_py:
            continue
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not any(stem in text for stem in stems):
            continue
        if _direct_imported_modules(text) & target_modules:
            importers.add(rel)
    return importers


def _git_diff_names(
    root: Path,
    base: str,
    head: str,
    *,
    flags: Sequence[str] = (),
    pathspecs: Sequence[str] = (),
) -> list[str] | None:
    cmd = ["git", "-c", "core.quotePath=false", "diff", "-z", "--name-only", *flags, base, head]
    if pathspecs:
        cmd.extend(["--", *pathspecs])
    proc = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return [p for p in proc.stdout.split("\0") if p]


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
        verify = subprocess.run(
            ["git", "rev-parse", "--verify", base],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
        if verify.returncode != 0:
            return PyrightScope(
                mode="full",
                reason=f"{base} unresolvable (fail-open)",
                files=(),
                benchmarks_changed=True,
            )
        all_changed = _git_diff_names(root, base, head)
        if all_changed is None:
            return PyrightScope(
                mode="full",
                reason="git diff failed (fail-open)",
                files=(),
                benchmarks_changed=True,
            )

    changed_list = [p for p in all_changed if p]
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

    if existing_py_changed is None:
        raw_py = _git_diff_names(
            root, base, head, flags=("--diff-filter=ACMR",), pathspecs=("*.py",)
        )
        if raw_py is None:
            return PyrightScope(
                mode="full",
                reason="git diff *.py failed (fail-open)",
                files=(),
                benchmarks_changed=True,
            )
        existing_py_changed = [p for p in raw_py if (root / p).is_file()]

    excludes = _load_pyright_excludes(root)
    changed_py = sorted(
        p
        for p in existing_py_changed
        if p.endswith(".py") and (root / p).is_file() and not _is_excluded(p, excludes)
    )
    if not changed_py:
        return PyrightScope(
            mode="none",
            reason=f"0 unexcluded .py files in diff ({len(changed_list)} path(s) changed)",
            files=(),
            benchmarks_changed=benchmarks_changed,
        )

    importers = _depth1_importers(root, changed_py, excludes)
    targets = tuple(sorted(set(changed_py) | importers))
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

    return PyrightScope(
        mode="changed",
        reason=f"{len(changed_py)} changed .py file(s) + {len(importers)} depth-1 importer(s)",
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
