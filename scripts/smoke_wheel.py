#!/usr/bin/env python3
"""Install a local-operator wheel into a throwaway venv and start it.

WHY THIS EXISTS
---------------
v0.77.0 shipped to PyPI unstartable on Python 3.14. ``import
local_operator.server.app`` raised::

    TypeError: 'function' object is not subscriptable

``RadientTranscriptionResponseData`` annotates ``removed: list[dict[str, Any]]``
in a class body that also defines ``def dict(...)``. Under PEP 649 the deferred
annotation is evaluated lazily in that class namespace, so ``dict`` resolved to
the method rather than the builtin. The source tree was green on the CI Python
(3.12); the artifact was not, on the interpreter the project's own
``requires-python`` and classifiers admit.

Neither existing gate could see it:

* ``ci.yml``'s ``server-sanity`` does ``pip install -e ".[server]"`` on 3.12 —
  it tests the source tree, never the built artifact;
* ``publish.yml`` builds and uploads the wheel but never installs or starts it;
* ``lop --version`` exits 0 on the broken wheel, because it reads installed
  metadata and deliberately avoids importing the server stack. A version check
  is not a startability check.

So this script exercises the artifact the user will actually run, in the TWO
INSTALL SHAPES the project ships:

* **base** (``pip install local-operator``) — the shape every ``uv tool install``
  / ``lop update`` user gets. It imports ``local_operator``,
  ``local_operator.cli`` and ``local_operator.clients.radient`` and checks
  ``lop --version``. ``clients.radient`` is the discriminator: it is part of the
  base install and it is the module that raised the v0.77.0 TypeError.
* **server extra** (``pip install "local-operator[server]"``) — installed INTO
  THE SAME venv after the base phase, because that is what a user adding the
  extra does. It imports ``local_operator.server.app`` and starts ``lop serve``.

A ``[server]``-only smoke would miss the base shape entirely, and a base-only
smoke would not start the HTTP surface. The base phase costs one extra pip
resolution (~5-10s), not another CI job.

WHY THE IMPORT RUNS OUTSIDE THE REPO
------------------------------------
``import local_operator`` from the repository root resolves to the source tree,
which is exactly the thing that was green while the wheel was broken. The import
subprocess therefore runs with ``cwd`` set to a scratch directory and with
``-I`` (isolated: no ``PYTHONPATH``, no user site), and asserts the reported
``__file__`` is under the venv's ``site-packages``. Without that assertion a
green check could be a check of the checkout.

Only the standard library is used: this must run on the interpreter CI selected
(3.12/3.13/3.14) before the project is installed anywhere, and it must not add a
dependency to the smoke it is testing.

USAGE
-----
    python scripts/smoke_wheel.py --wheel dist/local_operator-0.79.0-py3-none-any.whl
    python scripts/smoke_wheel.py --index-version 0.79.0

``--expect-failure`` is the negative control: it requires the BASE-install import
(the ``clients.radient`` module, the one that actually raised) to FAIL and
exits 0, proving the harness detects the v0.77.0 failure mode rather than
passing vacuously.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import venv
from pathlib import Path
from typing import Any, cast

INDEX_URL = "https://pypi.org/simple"
DEFAULT_SERVER_TIMEOUT = 90
DEFAULT_INDEX_WAIT = 300
#: Teardown bounds. The grace is how long the whole GROUP gets after SIGTERM;
#: the leader wait inside it is incidental. The kill-wait is how long the group
#: may take to disappear after SIGKILL before the smoke reports a leak.
REAP_GRACE_SECONDS = 10.0
REAP_KILL_WAIT_SECONDS = 5.0
#: A server that answers /health and then dies is not healthy. This window is
#: long enough for a one-shot responder to exit after writing its payload (the
#: failing shape) and short enough not to change the happy path's cost.
POST_HEALTH_SETTLE_SECONDS = 1.0
#: Installation pulls ~10 server dependencies; the bound is generous and exists
#: only so a wedged pip cannot hang the job. It is not the server-start timeout
#: (`--timeout`), which is the one a caller tunes.
INSTALL_TIMEOUT = 900
#: Lines of captured output shown on failure. Full logs live in the venv root,
#: but the root is removed by then, so the useful tail is printed eagerly.
TAIL_LINES = 40
#: A wheel filename is ``local_operator-<version>[-<build>]-<python>-<abi>-<plat>.whl``
#: and a normalized version cannot contain ``-``.
WHEEL_VERSION_RE = re.compile(r"^local_operator-(?P<version>[^-]+)-")

#: pip error fragments that mean "the index has not caught up yet", and nothing
#: else. Every other failure (bad dependency set, missing build tag, network
#: refused) is a real failure and must not be retried into a 300 second timeout.
PROPAGATION_ERRORS = (
    "no matching distribution",
    "could not find a version that satisfies",
    "404 client error",
    "not found for url",
    "no version of local-operator",
    "was not found in the package registry",
)

#: The base install's import probe. `clients.radient` is part of the base
#: install and is the v0.77.0 discriminator (the annotation that resolved `dict`
#: to the method). `local_operator.cli` guards the console-script import path.
BASE_IMPORT = (
    "import local_operator; import local_operator.cli; "
    "import local_operator.clients.radient; print(local_operator.__file__)"
)

#: The server extra's import probe, the v0.77.0 symptom itself.
SERVER_IMPORT = (
    "import local_operator.server.app; import local_operator; print(local_operator.__file__)"
)


class SmokeError(RuntimeError):
    """A check failed; ``args[0]`` is the message shown to the user."""


def _step(name: str, passed: bool, detail: str = "") -> None:
    suffix = f" - {detail}" if detail else ""
    print(f"STEP {name}: {'PASS' if passed else 'FAIL'}{suffix}", flush=True)


def _tail(text: str | bytes | None) -> str:
    if not text:
        return "<empty>"
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    lines = text.rstrip().splitlines()
    if len(lines) > TAIL_LINES:
        lines = lines[-TAIL_LINES:]
    return "\n".join(lines)


@contextlib.contextmanager
def _without_inherited_python_env():
    """Hide interpreter-selection variables while `venv` shells out.

    Only the `EnvBuilder` call needs this; every other subprocess gets the
    explicit `_clean_env` mapping. Restored in `finally` so the harness's own
    Python is unaffected.
    """
    saved = {
        name: os.environ[name]
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
        if name in os.environ
    }
    try:
        for name in saved:
            del os.environ[name]
        yield
    finally:
        os.environ.update(saved)


def _clean_env(root: Path) -> dict[str, str]:
    """A deliberately minimal environment for every subprocess.

    Inherited ``PYTHONPATH``/``PYTHONHOME``/``VIRTUAL_ENV`` would point at the
    caller's interpreter or checkout; ``CMUX_*``/``LOP_*`` belong to a host
    session and must not steer the artifact. ``HOME`` and
    ``LOCAL_OPERATOR_CONFIG_DIR`` are inside the scratch root so nothing this
    smoke writes can reach the operator's real config or credentials.
    """
    home = root / "home"
    config = root / "config"
    home.mkdir(exist_ok=True)
    config.mkdir(exist_ok=True)
    return {
        "PATH": os.defpath,
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(config),
        # The server this smoke starts is a harness child nobody is watching.
        # Without the product's gate, a mock-backed session could put its own
        # reply on the operator's lock screen; tests/unit/test_notification_isolation.py
        # requires every builder of a local-operator child environment to carry
        # it, and a builder that merely inherits it is not the property wanted.
        "LOCAL_OPERATOR_NO_NOTIFICATIONS": "1",
        "TERM": "xterm-256color",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }


def _run(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    timeout: float,
    label: str,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            env=env,
            cwd=cwd,
            timeout=timeout,
            text=True,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SmokeError(
            f"{label} timed out after {timeout:.0f}s\n{_tail(exc.stdout)}\n{_tail(exc.stderr)}"
        ) from exc


def _python_paths(python: Path, env: dict[str, str], cwd: Path) -> Path:
    """The venv's ``purelib``, asked of the venv's own interpreter.

    Computed rather than guessed from ``lib/pythonX.Y`` so a platform layout
    difference cannot make the ``__file__`` assertion compare against the wrong
    directory.
    """
    proc = _run(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        env=env,
        cwd=cwd,
        timeout=60,
        label="venv path probe",
    )
    if proc.returncode != 0:
        raise SmokeError(f"could not read the venv's purelib path\n{_tail(proc.stderr)}")
    return Path(proc.stdout.strip())


def _wheel_path(args: argparse.Namespace) -> Path:
    # Resolve here, once: pip runs with cwd set to the scratch directory, so a
    # relative wheel path from the caller would otherwise not be found.
    return Path(args.wheel).expanduser().resolve()


def _expected_version(args: argparse.Namespace) -> str:
    if args.index_version:
        return args.index_version
    match = WHEEL_VERSION_RE.match(_wheel_path(args).name)
    if not match:
        raise SmokeError(
            f"cannot read a version from wheel filename {_wheel_path(args).name!r}; "
            "expected local_operator-<version>-...whl"
        )
    return match.group("version")


def _uv_install_env(env: dict[str, str]) -> dict[str, str]:
    """Copy ``env`` for a fast cached ``uv pip install`` without leaking cache into runtime env."""
    install_env = dict(env)
    for var in (
        "UV_CACHE_DIR",
        "XDG_CACHE_HOME",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
    ):
        val = os.environ.get(var)
        if val:
            install_env[var] = val
    return install_env


def _install(
    python: Path,
    spec: str,
    *,
    from_index: bool,
    index_wait: float,
    env: dict[str, str],
    cwd: Path,
    label: str,
) -> subprocess.CompletedProcess[str]:
    uv_bin = shutil.which("uv") if os.environ.get("LOP_SMOKE_USE_UV") == "1" else None
    if uv_bin:
        if from_index:
            command = [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(python),
                "--default-index",
                INDEX_URL,
                # `--reinstall-package` implies `--refresh-package` so newly
                # published releases bypass stale index metadata while keeping
                # dependency wheels cached across runs.
                "--reinstall-package",
                "local-operator",
                spec,
            ]
            run_env = _uv_install_env(env)
            run_label = f"{label} (uv)"
        else:
            command = [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(python),
                "--reinstall-package",
                "local-operator",
                spec,
            ]
            return _run(
                command,
                env=_uv_install_env(env),
                cwd=cwd,
                timeout=INSTALL_TIMEOUT,
                label=f"{label} (uv)",
            )
    else:
        command = [
            str(python),
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--disable-pip-version-check",
        ]
        if from_index:
            command += ["--index-url", INDEX_URL, spec]
        run_env = env
        run_label = label
    if from_index:
        deadline = time.monotonic() + index_wait
        while True:
            # PyPI propagation is eventually consistent: a release that the
            # upload job just published can 404 on the simple index for a
            # minute or two. Retry ONLY that class of failure — retrying a
            # broken dependency resolution would just delay an honest red.
            last = _run(command, env=run_env, cwd=cwd, timeout=INSTALL_TIMEOUT, label=run_label)
            if last.returncode == 0:
                return last
            combined = f"{last.stdout}\n{last.stderr}".lower()
            retryable = any(fragment in combined for fragment in PROPAGATION_ERRORS)
            if not retryable or time.monotonic() >= deadline:
                return last
            print(
                f"  installer has not seen {spec} yet; retrying for up to "
                f"{index_wait:.0f}s (index propagation)",
                flush=True,
            )
            time.sleep(10)
    command.append(spec)
    return _run(command, env=run_env, cwd=cwd, timeout=INSTALL_TIMEOUT, label=run_label)


def _resolved_version(python: Path, env: dict[str, str], cwd: Path) -> str:
    proc = _run(
        [
            str(python),
            "-I",
            "-c",
            "import importlib.metadata as m; print(m.version('local-operator'))",
        ],
        env=env,
        cwd=cwd,
        timeout=60,
        label="metadata version probe",
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise SmokeError(f"importlib.metadata.version failed\n{_tail(proc.stderr)}")
    return proc.stdout.strip().splitlines()[-1]


def _is_optional_import_guard(node: ast.Try) -> bool:
    """Does this ``try`` say, by name, that a failed import is expected?"""
    caught = [
        name
        for handler in node.handlers
        if handler.type is not None
        for name in ast.walk(handler.type)
        if isinstance(name, ast.Name)
    ]
    return any(name.id in ("ImportError", "ModuleNotFoundError") for name in caught)


_UNRESOLVED = object()


class _UnknownExport(Exception):
    """An export table the scanner cannot read without importing the package."""


def _as_export_collection(value: object) -> list[object]:
    if isinstance(value, dict):
        return list(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    raise _UnknownExport("not a collection")


def _static_export_value(node: ast.AST, env: dict[str, object]) -> object:
    """Evaluate the constant expressions a lazy-export table is built from.

    Only literals, names bound earlier in the same module, ``dict.fromkeys``,
    ``frozenset``/``set``/``tuple``/``list``/``sorted``, ``+`` and ``**`` unpacking:
    the shapes the packages here use for ``_EXPORTS``-style maps. Anything else — a
    call into the package's own code, an attribute read — raises :class:`_UnknownExport`
    so the caller treats that table as unreadable rather than guessing at its names.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        value = env.get(node.id, _UNRESOLVED)
        if value is _UNRESOLVED:
            raise _UnknownExport(node.id)
        return value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items: list[object] = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                items.extend(_as_export_collection(_static_export_value(element.value, env)))
            else:
                items.append(_static_export_value(element, env))
        if isinstance(node, ast.List):
            return items
        if isinstance(node, ast.Tuple):
            return tuple(items)
        return set(items)
    if isinstance(node, ast.Dict):
        merged: dict[object, object] = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                unpacked = _static_export_value(value, env)
                if not isinstance(unpacked, dict):
                    raise _UnknownExport("unpacking a non-dict")
                merged.update(unpacked)
            else:
                merged[_static_export_value(key, env)] = _static_export_value(value, env)
        return merged
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _static_export_value(node.left, env)
        right = _static_export_value(node.right, env)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        return [*_as_export_collection(left), *_as_export_collection(right)]
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in {
            "frozenset",
            "set",
            "tuple",
            "list",
            "sorted",
        }:
            items = (
                _as_export_collection(_static_export_value(node.args[0], env)) if node.args else []
            )
            if func.id == "frozenset":
                return frozenset(items)
            if func.id == "set":
                return set(items)
            if func.id == "tuple":
                return tuple(items)
            if func.id == "list":
                return items
            try:
                # The values are compared with ``<`` at runtime and a TypeError
                # makes the table unknown below; the cast only tells the checker
                # that this is the heterogeneous list ``sorted`` is being asked to
                # order.
                return sorted(cast("list[Any]", items))
            except TypeError as exc:
                raise _UnknownExport("unsortable table") from exc
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "fromkeys"
            and isinstance(func.value, ast.Name)
            and func.value.id == "dict"
            and node.args
        ):
            return dict.fromkeys(_as_export_collection(_static_export_value(node.args[0], env)))
    raise _UnknownExport(type(node).__name__)


def _module_export_constants(tree: ast.Module) -> dict[str, object]:
    """Module-level names whose values can be read without running the module."""
    env: dict[str, object] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets: list[ast.expr] = list(statement.targets)
            value = statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
            value = statement.value
        else:
            continue
        try:
            evaluated: object = _static_export_value(value, env)
        except _UnknownExport:
            evaluated = _UNRESOLVED
        for target in targets:
            if isinstance(target, ast.Name):
                env[target.id] = evaluated
    return env


def _safe_static(node: ast.AST, env: dict[str, object]) -> object:
    try:
        return _static_export_value(node, env)
    except _UnknownExport:
        return _UNRESOLVED


def _getattr_served_names(tree: ast.Module, env: dict[str, object]) -> set[str] | None:
    """The names a PEP 562 ``__getattr__`` dispatches to, or ``None`` if dynamic.

    Reads the export tables it branches on: ``EXPORTS.get(name)``, ``EXPORTS[name]``,
    ``name == "x"``, ``name in {...}`` and ``name in _NAMES``. A function with no
    readable source of names — or one that branches on something this cannot
    evaluate, or computes a name from a method call on ``name`` — serves unknown
    names, and the caller must keep treating that one package as unknown rather
    than exempting nothing or exempting everything.
    """
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
        ),
        None,
    )
    if function is None or not function.args.args:
        return None
    parameter = function.args.args[0].arg
    served: set[str] = set()
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Name)
            and node.id == parameter
            and not isinstance(node.ctx, ast.Load)
        ):
            return None
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == parameter
        ):
            if len(node.ops) != 1:
                return None
            op, comparator = node.ops[0], node.comparators[0]
            if isinstance(op, ast.Eq):
                value = _safe_static(comparator, env)
                if not isinstance(value, str):
                    return None
                served.add(value)
            elif isinstance(op, ast.In):
                table = _safe_static(comparator, env)
                if not isinstance(table, (dict, list, tuple, set, frozenset)):
                    return None
                served.update(item for item in table if isinstance(item, str))
            elif isinstance(op, (ast.NotEq, ast.NotIn)):
                continue
            else:
                return None
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == parameter
            ):
                return None
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == parameter
            ):
                table = _safe_static(func.value, env)
                if not isinstance(table, dict):
                    return None
                served.update(key for key in table if isinstance(key, str))
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.slice, ast.Name)
            and node.slice.id == parameter
        ):
            # ``EXPORTS[name]`` is a dispatch table; ``globals()[name]`` is the
            # function caching what a static branch above resolved (not a source
            # of names on its own — a bare ``return globals()[name]`` leaves
            # ``served`` empty and reads as dynamic below).
            table = _safe_static(node.value, env)
            if isinstance(table, dict):
                served.update(key for key in table if isinstance(key, str))
        elif (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Name)
            and node.value.id == parameter
        ):
            return None
    return served or None


def missing_import_targets(package: Path) -> list[str]:
    """Modules of its own that the installed package imports but does not contain.

    WHY STATIC. Nearly all first-party imports here are function-local, so importing
    the entry points proves nothing about them: a module left out of the wheel would
    pass every other step and fail in front of a user, on first use. Pyright resolves
    the same imports, but against the SOURCE tree, which has the file whether or not
    it was packaged.

    ``from package import name`` counts as a module when ``name`` is neither bound in
    that package's ``__init__`` nor served by its ``__getattr__``: that is the form
    whose failure reads "cannot import name". What ``__getattr__`` serves is read
    from the export table it branches on (``_EXPORTS``-style mappings and name sets),
    not assumed to be every name: packages here reach submodules as ``from
    local_operator.providers import shared_catalogue``, and a scanner that exempted
    any name for the mere presence of ``__getattr__`` missed exactly those. Only a
    genuinely dynamic ``__getattr__`` (nothing statically readable) leaves its
    package unknown. An import under a ``TYPE_CHECKING`` block never runs, and one
    inside ``except ImportError`` is optional by its own account; a broad ``except
    Exception`` is NOT taken as that, because it usually guards the work and would
    hide exactly the omission this looks for.

    Fails loudly on a package tree with no Python files: an empty or absent path
    would otherwise scan to ``[]`` and read as a clean bill of health.
    """
    files = sorted(package.rglob("*.py")) if package.is_dir() else []
    if not files:
        raise SmokeError(f"no Python files under {package}: refusing to report a clean scan")
    root = package.name
    bound: dict[Path, set[str] | None] = {}

    @functools.cache
    def locate(dotted: str) -> Path | None:
        base = package.parent.joinpath(*dotted.split("."))
        if (base / "__init__.py").is_file():
            return base
        # A module beats a bare directory of the same name, as it does for Python:
        # ``i18n/catalogues.py`` sits beside the data directory ``i18n/catalogues``.
        modules = [base.with_name(base.name + ".py"), *base.parent.glob(f"{base.name}.*.so")]
        return next((path for path in modules if path.is_file()), base if base.is_dir() else None)

    def names_in(directory: Path) -> set[str] | None:
        """What a package's ``__init__`` binds or serves; ``None`` when it decides at runtime."""
        if directory not in bound:
            init = directory / "__init__.py"
            tree = ast.parse(init.read_bytes()) if init.is_file() else ast.Module([], [])
            names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names.update((a.asname or a.name).split(".")[0] for a in node.names)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    names.add(node.id)
            if "*" in names:
                # A star import binds whatever its source exports: unknowable statically.
                bound[directory] = None
            elif "__getattr__" in names:
                served = _getattr_served_names(tree, _module_export_constants(tree))
                bound[directory] = None if served is None else names | served
            else:
                bound[directory] = names
        return bound[directory]

    def targets(node: ast.Import | ast.ImportFrom, module: str, is_package: bool) -> list[str]:
        if isinstance(node, ast.Import):
            return [a.name for a in node.names if a.name.split(".")[0] == root]
        source = node.module or ""
        if node.level:
            parts = module.split(".")
            parts = parts[: len(parts) - node.level + is_package]
            source = ".".join([*parts, *([source] if source else [])])
        if source.split(".")[0] != root:
            return []
        found = locate(source)
        if found is None or not found.is_dir():
            return [source]
        names = names_in(found)
        if names is None:
            return []
        return [f"{source}.{a.name}" for a in node.names if a.name not in names and a.name != "*"]

    missing: list[str] = []
    for path in files:
        relative = path.relative_to(package.parent)
        is_package = path.name == "__init__.py"
        module = ".".join(relative.parent.parts if is_package else relative.with_suffix("").parts)
        pending: list[ast.AST] = [ast.parse(path.read_bytes(), str(relative))]
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                missing += [
                    f"{relative}:{node.lineno}: {target}"
                    for target in targets(node, module, is_package)
                    if locate(target) is None
                ]
            elif isinstance(node, ast.Try) and _is_optional_import_guard(node):
                pending += [*node.handlers, *node.orelse, *node.finalbody]
            elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
                pending += node.orelse
            else:
                pending += ast.iter_child_nodes(node)
    return sorted(missing)


def _import_check(
    python: Path, code: str, label: str, env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    # -I plus cwd=<scratch> is the load-bearing isolation: from the repo root
    # this would import the checkout and prove nothing about the wheel.
    return _run(
        [str(python), "-I", "-c", code],
        env=env,
        cwd=cwd,
        timeout=120,
        label=label,
    )


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _group_alive(pgid: int) -> bool:
    """Whether any process remains in ``pgid``.

    ``killpg(pgid, 0)`` is the only check that sees children the leader spawned
    and may have re-parented. A group owned by another user cannot happen here
    (the smoke owns everything it starts), but treating EPERM as alive is the
    conservative reading rather than a false "gone".
    """
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _reap(proc: subprocess.Popen[bytes]) -> None:
    """Kill the server's WHOLE process group and prove the group is gone.

    Waiting for the leader says nothing about its workers: a child that ignores
    SIGTERM survives the leader's exit, and a leader that exited before this
    call (a one-shot responder) leaves the group alive behind it. So SIGKILL is
    unconditional, not a fallback for a leader that timed out, and success is
    decided by ``killpg(pgid, 0)`` rather than by ``proc.poll()``.

    The leader is reaped between SIGTERM and SIGKILL because a zombie leader
    still counts as a member of its group: polling the group before reaping it
    would wait forever. ``start_new_session=True`` guarantees ``proc.pid`` is
    the group id.
    """
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=REAP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass

    # UNCONDITIONAL. This is the finding: gating SIGKILL on the leader's wait
    # timing out leaves a SIGTERM-ignoring worker alive whenever the leader
    # exits promptly (or had already exited).
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=REAP_KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        pass

    deadline = time.monotonic() + REAP_KILL_WAIT_SECONDS
    while _group_alive(pgid):
        if time.monotonic() >= deadline:
            raise SmokeError(
                f"process group {pgid} still exists {REAP_KILL_WAIT_SECONDS:.0f}s "
                "after SIGKILL; a child escaped teardown"
            )
        time.sleep(0.05)
    # After the group is gone the leader must already be reaped by the wait
    # above; this call is just the idempotent final reaping for resource
    # accounting when the group vanished before the SIGKILL wait.
    proc.wait()


def _serve_check(
    lop: Path,
    expected_version: str,
    env: dict[str, str],
    cwd: Path,
    timeout: float,
    log_path: Path,
) -> None:
    port = _free_loopback_port()
    # A fresh process session gives the whole uvicorn tree one pgid to reap, so
    # neither a worker nor a re-parented child survives a failed assertion.
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            [str(lop), "serve", "--port", str(port)],
            env=env,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + timeout
        last_error = "no response"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise SmokeError(
                    f"`lop serve` exited with {proc.returncode} before /health answered\n"
                    f"{_tail(log_path.read_text(errors='replace'))}"
                )
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    status = response.status
                    body = json.loads(response.read().decode("utf-8"))
                break
            except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(1)
        else:
            raise SmokeError(
                f"/health did not answer within {timeout:.0f}s ({last_error})\n"
                f"{_tail(log_path.read_text(errors='replace'))}"
            )

        problems = []
        if not isinstance(body, dict):
            raise SmokeError(f"/health returned JSON that is not an object: {body!r}")
        if status != 200:
            problems.append(f"HTTP status is {status}, expected 200")
        if body.get("status") != 200:
            problems.append(f"body status is {body.get('status')!r}, expected 200")
        if body.get("message") != "ok":
            problems.append(f"body message is {body.get('message')!r}, expected 'ok'")
        result = body.get("result") or {}
        if result.get("version") != expected_version:
            problems.append(
                f"result.version is {result.get('version')!r}, expected {expected_version!r}"
            )
        # The proof that the artifact being exercised is the installed one: a
        # source checkout reports `editable`, a uv tool install `uv-tool`.
        if result.get("install_kind") != "pip":
            problems.append(
                f"result.install_kind is {result.get('install_kind')!r}, expected 'pip'"
            )
        if problems:
            raise SmokeError(
                "/health answered but the payload is wrong:\n  " + "\n  ".join(problems)
            )
        # A payload is a snapshot, not a liveness claim. Wait out the settle
        # window and check the leader again: a one-shot responder that writes a
        # valid body and exits (17 in the regression) must fail, not race the
        # return and leave a half-dead server looking healthy.
        time.sleep(POST_HEALTH_SETTLE_SECONDS)
        if proc.poll() is not None:
            raise SmokeError(
                f"`lop serve` exited with {proc.returncode} just after answering "
                f"/health\n{_tail(log_path.read_text(errors='replace'))}"
            )
        print(f"  /health: {json.dumps(body, sort_keys=True)}", flush=True)
    finally:
        _reap(proc)


def _run_checks(args: argparse.Namespace, root: Path, venv_dir: Path) -> None:
    expected = _expected_version(args)
    env = _clean_env(root)
    scratch = root / "scratch"
    scratch.mkdir()
    bin_dir = venv_dir / "bin"
    python = bin_dir / "python"
    lop = bin_dir / "lop"

    # STEP 1 - an isolated interpreter, with its own HOME/config under the root.
    # EnvBuilder's own subprocesses inherit this process's environment, so the
    # same variables a caller could have set for an unrelated interpreter are
    # removed for the duration of creation; `env` below is what every later
    # subprocess gets.
    use_uv = os.environ.get("LOP_SMOKE_USE_UV") == "1" and bool(shutil.which("uv"))
    with _without_inherited_python_env():
        # `symlinks=True` matches the `python -m venv` CLI default on POSIX and
        # is not cosmetic: EnvBuilder defaults to COPYING the interpreter, and a
        # copy of a uv-managed CPython dies in ensurepip with SIGABRT (`python
        # -m venv` succeeds because the CLI passes symlinks=True). Measured on
        # this host, CPython 3.14.3 (uv-managed): EnvBuilder(with_pip=True) →
        # ensurepip SIGABRT; the same call with symlinks=True → venv OK.
        venv.EnvBuilder(with_pip=not use_uv, clear=True, symlinks=os.name != "nt").create(venv_dir)
    purelib = _python_paths(python, env, scratch)
    _step("venv", True, f"{venv_dir} (python {sys.version.split()[0]}, purelib {purelib})")

    # STEP 2 - the BASE install shape, which is what `uv tool install` and
    # `lop update` produce. Installed before the extra so the base shape is
    # proved on its own rather than inferred from the extra's success.
    wheel = _wheel_path(args) if args.wheel else None
    from_index = bool(args.index_version)
    base_spec = f"local-operator=={args.index_version}" if from_index else str(wheel)
    server_spec = (
        f"local-operator[server]=={args.index_version}" if from_index else f"{wheel}[server]"
    )
    install = _install(
        python,
        base_spec,
        from_index=from_index,
        index_wait=args.index_wait,
        env=env,
        cwd=scratch,
        label="pip install (base)",
    )
    if install.returncode != 0:
        _step("install-base", False)
        raise SmokeError(
            f"pip install (base) failed\n{_tail(install.stdout)}\n{_tail(install.stderr)}"
        )
    resolved = _resolved_version(python, env, scratch)
    print(f"  pip resolved local-operator {resolved}", flush=True)
    if resolved != expected:
        _step("install-base", False, f"resolved {resolved}, expected {expected}")
        raise SmokeError(
            f"pip installed local-operator {resolved}, but the artifact under test is {expected}"
        )
    _step("install-base", True, f"local-operator {resolved} (no extras)")

    # STEP 3 - the base imports, outside the repo, from the installed location.
    # `clients.radient` is deliberate: it ships in the base install and it is
    # the module whose v0.77.0 annotation raised the TypeError.
    imported = _import_check(python, BASE_IMPORT, "import base modules", env, scratch)
    if args.expect_failure:
        if imported.returncode == 0:
            _step("import-base", False, "expected the import to fail")
            raise SmokeError(
                "base import unexpectedly succeeded; the negative control proves nothing\n"
                f"reported module: {imported.stdout.strip()}"
            )
        _step("import-base", True, "failed as expected (negative control)")
        print(_tail(imported.stderr), flush=True)
        print("EXPECTED FAILURE OBSERVED", flush=True)
        return
    if imported.returncode != 0:
        _step("import-base", False)
        raise SmokeError(f"base import failed\n{_tail(imported.stderr)}\n{_tail(imported.stdout)}")
    reported = imported.stdout.strip().splitlines()[-1] if imported.stdout.strip() else ""
    if not reported or purelib.resolve() not in Path(reported).resolve().parents:
        _step("import-base", False, "module was not imported from the venv")
        raise SmokeError(
            "base import succeeded but local_operator came from outside the venv's "
            f"site-packages:\n{imported.stdout.strip()}"
        )
    _step("import-base", True, imported.stdout.strip())

    # STEP 3b - every module of its own that the wheel imports is IN the wheel.
    missing = missing_import_targets(purelib / "local_operator")
    if missing:
        _step("import-targets", False, f"{len(missing)} missing")
        raise SmokeError(
            "the wheel imports modules it does not contain:\n" + "\n".join(missing[:40])
        )
    _step("import-targets", True, "every first-party import resolves in the wheel")

    # STEP 4 - the console script reports the version the artifact carries.
    version = _run(
        [str(lop), "--version"], env=env, cwd=scratch, timeout=120, label="lop --version"
    )
    if version.returncode != 0 or version.stdout.strip() != f"v{expected}":
        _step("version", False)
        raise SmokeError(
            f"`lop --version` returned rc={version.returncode}, stdout="
            f"{version.stdout.strip()!r} (expected 'v{expected}')\n{_tail(version.stderr)}"
        )
    _step("version", True, version.stdout.strip())

    # STEP 5 - add the server extra INTO THE SAME venv: that is what a user who
    # wants the HTTP surface does, and it must not require a fresh install.
    install = _install(
        python,
        server_spec,
        from_index=from_index,
        index_wait=args.index_wait,
        env=env,
        cwd=scratch,
        label="pip install (server extra)",
    )
    if install.returncode != 0:
        _step("install-server", False)
        raise SmokeError(
            f"pip install (server extra) failed\n{_tail(install.stdout)}\n{_tail(install.stderr)}"
        )
    _step("install-server", True, "local-operator[server]")

    # STEP 6 - the server import, from the installed location.
    imported = _import_check(
        python, SERVER_IMPORT, "import local_operator.server.app", env, scratch
    )
    if imported.returncode != 0:
        _step("import-server", False)
        raise SmokeError(
            f"server import failed\n{_tail(imported.stderr)}\n{_tail(imported.stdout)}"
        )
    reported = imported.stdout.strip().splitlines()[-1] if imported.stdout.strip() else ""
    if not reported or purelib.resolve() not in Path(reported).resolve().parents:
        _step("import-server", False, "module was not imported from the venv")
        raise SmokeError(
            "server import succeeded but local_operator came from outside the venv's "
            f"site-packages:\n{imported.stdout.strip()}"
        )
    _step("import-server", True, imported.stdout.strip())

    # STEP 7 - start the real server and read its own report of what is running.
    _serve_check(lop, expected, env, scratch, args.timeout, root / "serve.log")
    _step("serve", True, "/health reports status=200, message=ok, install_kind=pip")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wheel", help="wheel file to install")
    source.add_argument("--index-version", help="version to install from https://pypi.org/simple")
    parser.add_argument(
        "--expect-failure",
        action="store_true",
        help="require the base-install import to fail (negative control); only valid with --wheel",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_SERVER_TIMEOUT,
        help=f"seconds to wait for the server's /health (default {DEFAULT_SERVER_TIMEOUT})",
    )
    parser.add_argument(
        "--index-wait",
        type=float,
        default=DEFAULT_INDEX_WAIT,
        help=f"seconds to retry a not-yet-propagated PyPI release (default {DEFAULT_INDEX_WAIT})",
    )
    parser.add_argument(
        "--keep-venv",
        help="create the smoke venv at this path and preserve it on success for downstream reuse",
    )
    args = parser.parse_args(argv)
    if args.expect_failure and not args.wheel:
        parser.error("--expect-failure requires --wheel")

    root = Path(tempfile.mkdtemp(prefix="local-operator-wheel-smoke-"))
    venv_dir = Path(args.keep_venv).expanduser().resolve() if args.keep_venv else (root / "venv")
    keep_venv = bool(args.keep_venv)
    passed = False
    try:
        _run_checks(args, root, venv_dir)
    except SmokeError as exc:
        print(f"\nSMOKE FAILED\n{exc}", file=sys.stderr, flush=True)
        print(f"venv: {venv_dir}", file=sys.stderr, flush=True)
        return 1
    except Exception:
        # Unexpected exceptions still get the cleanup and the venv location;
        # re-raised so the traceback names the defect.
        print(f"venv: {venv_dir}", file=sys.stderr, flush=True)
        raise
    else:
        passed = True
        print("\nWHEEL SMOKE PASSED", flush=True)
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)
        if keep_venv and not passed:
            shutil.rmtree(venv_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
