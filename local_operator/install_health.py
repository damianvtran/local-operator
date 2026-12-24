"""Dependency and runtime health verification for installed ``local-operator`` trees.

Kept lightweight at import time (stdlib + ``packaging`` only) so the updater,
pre-promotion gate, and ``lop install {check,repair,rollback}`` can verify a
candidate or live venv without importing the full agent stack into the caller.

Every verification runs inside ONE bounded subprocess launched with the target
venv's own interpreter (``-B -P``, isolated ``HOME`` / config / XDG dirs,
``__PYVENV_LAUNCHER__`` stripped, exact process-group teardown). The bound is
progress-aware rather than a fixed wall-clock deadline: the probe marks
stage transitions and app import progress. The parent kills it after a
stall window with no progress (``DEFAULT_VERIFY_TIMEOUT_S``) or an
absolute ceiling (``DEFAULT_VERIFY_CEILING_S``). Running inside the target
interpreter ensures:

1. PEP 508 environment markers (e.g. ``python_version < '3.14'``) evaluate
   against the TARGET interpreter, not the caller's Python version.
2. Imports of ``local_operator`` and ``local_operator.server.app`` exercise the
   candidate tree's actual installed packages and ABI.
3. The in-process ASGI ``GET /health`` probe verifies end-to-end middleware and
   route execution (catching runtime mismatches such as FastAPI native
   telemetry crashing on ``opentelemetry-api 1.46.0``) with zero port binding
   and zero mutations to live user state.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

#: Sentinel line emitted by the child probe so stray stdout during package
#: imports never breaks JSON parsing in the parent.
_RESULT_SENTINEL = "__LOP_INSTALL_HEALTH_JSON__:"

#: Keep the former 30 s bound for a stalled probe, not the whole verification:
#: on a loaded Mac the app import alone took 23.4 s of a 30.4 s healthy run.
DEFAULT_VERIFY_TIMEOUT_S = 30.0

#: Loaded 0.129.8 probes on 2026-12-20 (n=4) took 19, 28.8, 30.4, 40.67 s
#: (median 29.6 s). Allow over twice the slowest even if imports keep coming,
#: but leave 120 s of the bootstrap/controller's shared 300 s budget for work
#: outside two probes. This is a per-probe bound, not a transaction deadline.
DEFAULT_VERIFY_CEILING_S = 90.0

#: How often the parent polls the probe while waiting for exit or a timeout.
_PROBE_POLL_INTERVAL_S = 0.05

#: Patterns that indicate an installer failure or runtime crash is caused by
#: dependency resolution, missing packages, or an API/ABI mismatch between
#: installed distributions (as opposed to transient network/disk errors).
_DEPENDENCY_FAILURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bunsatisfiable\b", re.IGNORECASE),
    re.compile(r"\bno solution found\b", re.IGNORECASE),
    re.compile(r"\bcannot be resolved\b", re.IGNORECASE),
    re.compile(r"\bresolution\s*impossible\b", re.IGNORECASE),
    re.compile(r"\bdependency conflict", re.IGNORECASE),
    re.compile(r"\bconflicting dependencies\b", re.IGNORECASE),
    re.compile(r"\bversion solving failed\b", re.IGNORECASE),
    re.compile(r"\bincompatible\b", re.IGNORECASE),
    re.compile(r"\brequires\s+.+,\s*but\s+.+\s+is installed\b", re.IGNORECASE),
    re.compile(r"\bwhich is not installed\b", re.IGNORECASE),
    re.compile(r"\bdistributionnotfound\b", re.IGNORECASE),
    re.compile(r"\bversionconflict\b", re.IGNORECASE),
    re.compile(r"\bmodulenotfounderror\b", re.IGNORECASE),
    re.compile(r"\bimporterror\b", re.IGNORECASE),
    re.compile(r"\bcannot import name\b", re.IGNORECASE),
    re.compile(r"\bopentelemetry\b", re.IGNORECASE),
    re.compile(r"\bproxyloggerprovider\b", re.IGNORECASE),
    re.compile(r"\bget_logger\b", re.IGNORECASE),
    re.compile(r"\btypeerror\b.*\b(positional argument|keyword argument)\b", re.IGNORECASE),
    re.compile(r"\breturned http 500\b", re.IGNORECASE),
)

#: Self-contained probe executed inside the target venv interpreter.
#: Keeps dependencies to stdlib (+ ``packaging`` if present) so even a broken
#: venv produces structured failure diagnostics instead of an opaque traceback.
_PROBE_SCRIPT = r"""
import asyncio
import importlib.metadata as md
import json
import os
import site
import sys
import sysconfig
from pathlib import Path

SENTINEL = "__LOP_INSTALL_HEALTH_JSON__:"


class _ImportProgress:
    # Observe the long app import without resolving any modules ourselves.
    # Only a growing module graph renews the clock, not a loop retrying a
    # missing import, a sleeping interpreter, or a background heartbeat.
    def __init__(self, progress):
        self.progress = progress
        self.high_water = len(sys.modules)

    def find_spec(self, fullname, path=None, target=None):
        count = len(sys.modules)
        if count > self.high_water:
            self.high_water = count
            self.progress.write(b".")
        return None


def _includes_system_site_packages() -> bool:
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    if not cfg.is_file():
        return False
    try:
        text = cfg.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip().lower() == "include-system-site-packages":
            return val.strip().lower() == "true"
    return False


def _target_site_dirs() -> list[str]:
    include_system = _includes_system_site_packages()
    candidates: list[str] = []
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        value = paths.get(key)
        if value:
            candidates.append(value)
    try:
        for entry in site.getsitepackages():
            candidates.append(entry)
    except Exception:
        pass
    allowed_prefixes: list[Path] = [Path(sys.prefix).resolve()]
    if include_system:
        for base in (getattr(sys, "base_prefix", ""), getattr(sys, "base_exec_prefix", "")):
            if not base:
                continue
            try:
                base_resolved = Path(base).resolve()
            except OSError:
                continue
            if base_resolved not in allowed_prefixes:
                allowed_prefixes.append(base_resolved)
            try:
                for entry in site.getsitepackages([base]):
                    candidates.append(entry)
            except Exception:
                pass
        for entry in sys.path:
            if not entry:
                continue
            p = Path(entry)
            if p.name in ("site-packages", "dist-packages"):
                candidates.append(entry)
    seen: set[str] = set()
    ordered: list[str] = []
    for item in candidates:
        p = Path(item)
        if not p.is_dir():
            continue
        try:
            resolved = str(p.resolve())
        except OSError:
            resolved = str(p)
        if resolved in seen:
            continue
        # Stay inside the target venv's own prefix (plus base_prefix when
        # pyvenv.cfg sets include-system-site-packages = true) so system-wide
        # packages outside an isolated tool env do not produce unrelated noise.
        resolved_path = Path(resolved)
        if not any(resolved_path.is_relative_to(pref) for pref in allowed_prefixes):
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def _check_dependencies(site_dirs: list[str]) -> list[str]:
    try:
        from packaging.markers import default_environment
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name
        from packaging.version import InvalidVersion, Version
    except Exception as exc:
        return [f"packaging is unavailable in target environment: {type(exc).__name__}: {exc}"]

    if not site_dirs:
        return ["target environment has no site-packages directory"]

    env = dict(default_environment())
    env["extra"] = ""

    installed: dict[str, tuple[str, Version]] = {}
    unversioned: set[str] = set()
    issues: set[str] = set()
    active_dists: list[md.Distribution] = []
    claimed_by_earlier_dir: set[str] = set()

    for site_dir in site_dirs:
        dir_dists = list(md.distributions(path=[site_dir]))
        seen_in_dir: dict[str, list[str]] = {}
        seen_names_in_dir: dict[str, str] = {}
        for dist in dir_dists:
            try:
                meta = dist.metadata
                name = meta.get("Name") if meta is not None else None
                raw_ver = dist.version
            except Exception:
                continue
            if not name:
                continue
            key = canonicalize_name(name)
            # Earlier site-packages dirs shadow later ones (e.g. venv over
            # base_prefix when include-system-site-packages = true), while
            # duplicates inside the SAME directory indicate metadata corruption.
            if key in claimed_by_earlier_dir:
                continue
            seen_in_dir.setdefault(key, []).append(raw_ver or "(unversioned)")
            seen_names_in_dir.setdefault(key, name)
            active_dists.append(dist)
            if key not in installed and key not in unversioned:
                if not raw_ver:
                    unversioned.add(key)
                else:
                    try:
                        parsed = Version(raw_ver)
                    except InvalidVersion:
                        unversioned.add(key)
                    else:
                        installed[key] = (name, parsed)
        for key, versions in seen_in_dir.items():
            if len(versions) > 1:
                display_name = seen_names_in_dir.get(key, key)
                issues.add(f"duplicate metadata for {display_name}: {', '.join(sorted(versions))}")
        claimed_by_earlier_dir.update(seen_in_dir)

    for dist in active_dists:
        try:
            meta = dist.metadata
            owner = (meta.get("Name") if meta is not None else None) or "?"
            owner_ver = dist.version or "?"
            requires = dist.requires or ()
        except Exception:
            continue
        for raw_req in requires:
            try:
                req = Requirement(raw_req)
            except InvalidRequirement:
                continue
            if req.marker is not None:
                try:
                    if not req.marker.evaluate(env):
                        continue
                except Exception:
                    continue
            dep_key = canonicalize_name(req.name)
            if dep_key not in installed:
                if dep_key in unversioned:
                    continue
                issues.add(
                    f"{owner} {owner_ver} requires {req.name}{req.specifier}, "
                    "which is not installed"
                )
                continue
            _, inst_ver = installed[dep_key]
            if req.specifier and not req.specifier.contains(inst_ver, prereleases=True):
                issues.add(
                    f"{owner} {owner_ver} requires {req.name}{req.specifier}, "
                    f"but {inst_ver} is installed"
                )
    return sorted(issues)


async def _probe_health_asgi(app: object) -> tuple[int | None, str]:
    status: int | None = None
    chunks: list[bytes] = []

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, object]) -> None:
        nonlocal status
        msg_type = message.get("type")
        if msg_type == "http.response.start":
            raw_status = message.get("status")
            if isinstance(raw_status, int):
                status = raw_status
        elif msg_type == "http.response.body":
            chunk = message.get("body")
            if isinstance(chunk, (bytes, bytearray)):
                chunks.append(bytes(chunk))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1")],
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 80),
    }
    try:
        await app(scope, receive, send)  # type: ignore[misc]
    except BaseException as exc:
        detail = f"{type(exc).__name__}: {exc}"
        if status is not None:
            return status, detail
        raise
    body = b"".join(chunks).decode("utf-8", "replace")
    return status, body[:400]


def main(progress) -> int:
    check_server = os.environ.get("LOP_HEALTH_CHECK_SERVER", "1") != "0"
    checks: list[str] = []
    version = ""
    runtime_error = ""

    progress.write(b".")
    site_dirs = _target_site_dirs()
    dep_issues = _check_dependencies(site_dirs)
    progress.write(b".")
    if dep_issues:
        checks.append(f"dependencies: {len(dep_issues)} issue(s)")
    else:
        checks.append("dependencies: ok")

    imported_ok = False
    try:
        import local_operator  # noqa: F401

        version = md.version("local-operator")
        imported_ok = True
        checks.append(f"import local_operator: ok ({version})")
    except BaseException as exc:
        runtime_error = f"import local_operator failed: {type(exc).__name__}: {exc}"
        checks.append("import local_operator: failed")
    progress.write(b".")

    if check_server and imported_ok:
        try:
            observer = _ImportProgress(progress)
            sys.meta_path.insert(0, observer)
            try:
                from local_operator.server.app import app
            finally:
                sys.meta_path.remove(observer)

            progress.write(b".")
            status, body = asyncio.run(_probe_health_asgi(app))
            progress.write(b".")
            if status == 200:
                checks.append("server /health: ok (HTTP 200)")
            else:
                snippet = " ".join(body.split())[:240]
                runtime_error = f"GET /health returned HTTP {status}" + (
                    f": {snippet}" if snippet else ""
                )
                checks.append(f"server /health: failed (HTTP {status})")
        except BaseException as exc:
            runtime_error = f"server /health failed: {type(exc).__name__}: {exc}"
            checks.append("server /health: failed")

    ok = (not dep_issues) and (not runtime_error) and imported_ok
    payload = {
        "ok": ok,
        "version": version,
        "dependency_issues": dep_issues,
        "runtime_error": runtime_error,
        "checks": checks,
    }
    sys.stdout.write("\n" + SENTINEL + json.dumps(payload) + "\n")
    sys.stdout.flush()
    return 0 if ok else 1


if __name__ == "__main__":
    # The payload write above already flushed stdout; skip interpreter teardown
    # via os._exit. Measured on 2026-12-20 at host load 36-68: shutting down the
    # full app import graph took 6.6-13.8 s AFTER the verdict was printed,
    # during which no further progress can be made.
    with open(os.environ["LOP_HEALTH_PROGRESS"], "ab", buffering=0) as progress:
        _exit_code = main(progress)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.flush()
        except Exception:
            pass
    os._exit(_exit_code)
"""


@dataclass(frozen=True)
class InstallHealthReport:
    """Structured result of verifying an installed ``local-operator`` root."""

    ok: bool
    install_root: Path
    python: Path | None
    version: str
    dependency_issues: tuple[str, ...]
    runtime_error: str
    checks: tuple[str, ...]

    def summary(self) -> str:
        """One-line human summary suitable for CLI fields and error sentences."""
        if self.ok:
            if self.version:
                return f"healthy (local-operator {self.version})"
            return "healthy"
        parts: list[str] = []
        if self.dependency_issues:
            count = len(self.dependency_issues)
            first = self.dependency_issues[0]
            if count == 1:
                parts.append(f"1 dependency conflict ({first})")
            else:
                parts.append(f"{count} dependency conflicts (e.g. {first})")
        if self.runtime_error:
            parts.append(self.runtime_error)
        return "; ".join(parts) if parts else "install health check failed"

    def detail_lines(self, *, max_issues: int = 10) -> list[str]:
        """Bounded list of diagnostic lines for operator output or error messages."""
        lines: list[str] = []
        for issue in self.dependency_issues[:max_issues]:
            lines.append(f"dependency: {issue}")
        remaining = len(self.dependency_issues) - max_issues
        if remaining > 0:
            lines.append(f"dependency: ... and {remaining} more issue(s)")
        if self.runtime_error:
            lines.append(f"runtime: {self.runtime_error}")
        return lines


def _locate_venv_python(install_root: Path) -> Path | None:
    """Return the venv interpreter under ``install_root``, or ``None``."""
    candidates = (
        install_root / "bin" / "python3",
        install_root / "bin" / "python",
        install_root / "Scripts" / "python.exe",
        install_root / "Scripts" / "python",
    )
    for candidate in candidates:
        if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
            return candidate
    return None


def inspect_site_packages_dependencies(
    site_packages: Path,
    *,
    marker_env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Check installed distributions in ``site_packages`` for missing or conflicting deps.

    Uses ``importlib.metadata.distributions(path=[str(site_packages)])`` and
    ``packaging`` directly. Requirements gated on an extra (``extra == ...``)
    are skipped unless ``marker_env`` explicitly selects that extra, and
    unparseable legacy metadata entries are ignored safely instead of crashing.
    """
    if not site_packages.is_dir():
        return ()

    env: dict[str, str] = {str(k): str(v) for k, v in default_environment().items()}
    if marker_env is not None:
        env.update({str(k): str(v) for k, v in marker_env.items()})
    env.setdefault("extra", "")

    dists = list(importlib.metadata.distributions(path=[str(site_packages)]))
    installed: dict[str, tuple[str, Version]] = {}
    unversioned: set[str] = set()
    seen_versions: dict[str, list[str]] = {}
    seen_names: dict[str, str] = {}
    issues: set[str] = set()

    for dist in dists:
        try:
            meta = dist.metadata
            name = meta.get("Name") if meta is not None else None
            raw_ver = dist.version
        except Exception:  # noqa: BLE001 — tolerate corrupt legacy metadata
            continue
        if not name:
            continue
        key = canonicalize_name(name)
        seen_versions.setdefault(key, []).append(raw_ver or "(unversioned)")
        seen_names.setdefault(key, name)
        if key in installed or key in unversioned:
            continue
        if not raw_ver:
            unversioned.add(key)
            continue
        try:
            parsed = Version(raw_ver)
        except InvalidVersion:
            unversioned.add(key)
            continue
        installed[key] = (name, parsed)

    for key, versions in seen_versions.items():
        if len(versions) > 1:
            display_name = seen_names.get(key, key)
            issues.add(f"duplicate metadata for {display_name}: {', '.join(sorted(versions))}")

    for dist in dists:
        try:
            meta = dist.metadata
            owner = (meta.get("Name") if meta is not None else None) or "?"
            owner_ver = dist.version or "?"
            requires = dist.requires or ()
        except Exception:  # noqa: BLE001 — tolerate corrupt legacy metadata
            continue
        for raw_req in requires:
            try:
                req = Requirement(raw_req)
            except InvalidRequirement:
                continue
            if req.marker is not None:
                try:
                    if not req.marker.evaluate(env):
                        continue
                except Exception:  # noqa: BLE001 — skip unknown marker envs safely
                    continue
            dep_key = canonicalize_name(req.name)
            if dep_key not in installed:
                if dep_key in unversioned:
                    continue
                issues.add(
                    f"{owner} {owner_ver} requires {req.name}{req.specifier}, "
                    "which is not installed"
                )
                continue
            _, inst_ver = installed[dep_key]
            if req.specifier and not req.specifier.contains(inst_ver, prereleases=True):
                issues.add(
                    f"{owner} {owner_ver} requires {req.name}{req.specifier}, "
                    f"but {inst_ver} is installed"
                )
    return tuple(sorted(issues))


def _isolated_probe_env(tmp_home: Path, *, check_server: bool) -> dict[str, str]:
    """Allowlist subprocess env isolated from the host's live config and PYTHONPATH."""
    tmp_dir = tmp_home / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {
        "HOME": str(tmp_home),
        "USERPROFILE": str(tmp_home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_home / ".local-operator"),
        "XDG_CONFIG_HOME": str(tmp_home / ".config"),
        "XDG_DATA_HOME": str(tmp_home / ".local" / "share"),
        "XDG_CACHE_HOME": str(tmp_home / ".cache"),
        "XDG_STATE_HOME": str(tmp_home / ".local" / "state"),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_COLOR": "1",
        "LOP_HEALTH_CHECK_SERVER": "1" if check_server else "0",
    }
    for key in (
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    ):
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    # Explicitly never forward Apple's venv launcher override or host PYTHONPATH.
    env.pop("__PYVENV_LAUNCHER__", None)
    return env


def _reap_process_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate and reap the exact process group spawned for a probe."""
    if os.name == "nt":
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def _parse_probe_payload(stdout: str) -> dict[str, object] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_RESULT_SENTINEL):
            raw = line[len(_RESULT_SENTINEL) :]
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _output_snapshot(stream: BinaryIO) -> str:
    # A descendant can inherit stdout/stderr and outlive the probe's process
    # group. Read only the bytes present at exit; never wait for pipe EOF or
    # chase a writer that is still appending.
    size = os.fstat(stream.fileno()).st_size
    stream.seek(0)
    return stream.read(size).decode("utf-8", "replace")


def verify_install_root(
    install_root: Path,
    *,
    timeout_s: float = DEFAULT_VERIFY_TIMEOUT_S,
    check_server: bool = True,
    ceiling_s: float = DEFAULT_VERIFY_CEILING_S,
) -> InstallHealthReport:
    """Verify dependency consistency and runtime health of ``install_root``.

    Spawns ONE bounded subprocess using ``install_root``'s own Python
    interpreter (``-B -P``) inside an isolated temporary ``HOME`` /
    ``LOCAL_OPERATOR_CONFIG_DIR`` / ``XDG_*`` environment, checking:

    1. Dependency consistency across its own ``site-packages`` (markers
       evaluated by the target interpreter).
    2. ``import local_operator`` and ``importlib.metadata.version("local-operator")``.
    3. When ``check_server=True``, ``from local_operator.server.app import app``
       and an in-process ASGI ``GET /health`` request returning HTTP 200.

    The bound is progress-aware: ``timeout_s`` is the no-progress stall window
    (time since the last stage transition or app import progress) and
    ``ceiling_s`` is the absolute ceiling even while progress keeps arriving.
    """
    root = Path(install_root)
    python = _locate_venv_python(root)
    if python is None:
        return InstallHealthReport(
            ok=False,
            install_root=root,
            python=None,
            version="",
            dependency_issues=(),
            runtime_error=f"no Python interpreter found under {root}",
            checks=("interpreter: missing",),
        )

    argv = [str(python), "-B", "-P", "-c", _PROBE_SCRIPT]
    with (
        tempfile.TemporaryDirectory(prefix="lop-install-health-") as tmp_dir,
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
        open(Path(tmp_dir) / "progress", "wb") as progress,
    ):
        env = _isolated_probe_env(Path(tmp_dir), check_server=check_server)
        env["LOP_HEALTH_PROGRESS"] = progress.name
        process: subprocess.Popen[bytes] | None = None
        timed_out_reason: str | None = None
        try:
            popen_kwargs: dict[str, object] = {
                "env": env,
                "stdin": subprocess.DEVNULL,
                "stdout": stdout_file,
                "stderr": stderr_file,
            }
            if os.name == "nt":
                # CREATE_NO_WINDOW for the same reason as procstate.detached_popen_kwargs:
                # the probe's stdout/stderr already go to files, and without it the
                # console-subsystem interpreter allocates a visible console window on
                # Windows 11 (issue #5780).
                popen_kwargs["creationflags"] = int(
                    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                ) | int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                popen_kwargs["start_new_session"] = True
            process = subprocess.Popen(argv, **popen_kwargs)  # type: ignore[call-overload]
            spawn_time = time.monotonic()
            last_progress = spawn_time
            marks = 0
            while True:
                returncode = process.poll()
                if returncode is not None:
                    break
                now = time.monotonic()
                # Ceiling is checked first so a probe that reports progress
                # forever is bounded deterministically even if ceiling_s < timeout_s.
                if now - spawn_time >= ceiling_s:
                    timed_out_reason = "ceiling"
                    break
                # Ordinary stdout/stderr (including repeated errors) cannot
                # keep an otherwise stuck probe alive.
                count = os.fstat(progress.fileno()).st_size
                if count > marks:
                    marks = count
                    last_progress = now
                if now - last_progress >= timeout_s:
                    timed_out_reason = "stall"
                    break
                time.sleep(_PROBE_POLL_INTERVAL_S)
        except OSError as exc:
            return InstallHealthReport(
                ok=False,
                install_root=root,
                python=python,
                version="",
                dependency_issues=(),
                runtime_error=f"could not run {python}: {exc}",
                checks=("interpreter: spawn failed",),
            )
        finally:
            if process is not None:
                _reap_process_group(process)

        if timed_out_reason == "stall":
            return InstallHealthReport(
                ok=False,
                install_root=root,
                python=python,
                version="",
                dependency_issues=(),
                runtime_error=(
                    f"health verification timed out after {timeout_s:g}s without progress"
                ),
                checks=(f"probe: timed out ({timeout_s:g}s without progress)",),
            )
        if timed_out_reason == "ceiling":
            return InstallHealthReport(
                ok=False,
                install_root=root,
                python=python,
                version="",
                dependency_issues=(),
                runtime_error=(
                    f"health verification timed out after {ceiling_s:g}s (absolute ceiling)"
                ),
                checks=(f"probe: timed out ({ceiling_s:g}s ceiling)",),
            )
        stdout = _output_snapshot(stdout_file)
        stderr = _output_snapshot(stderr_file)

    payload = _parse_probe_payload(stdout)
    if payload is None:
        tail = "\n".join(line.strip() for line in (stderr or stdout).splitlines() if line.strip())
        snippet = tail[-400:] if tail else f"exited {returncode} with no output"
        return InstallHealthReport(
            ok=False,
            install_root=root,
            python=python,
            version="",
            dependency_issues=(),
            runtime_error=f"health probe exited {returncode}: {snippet}",
            checks=(f"probe: exited {returncode}",),
        )

    dep_raw = payload.get("dependency_issues")
    dependency_issues = tuple(str(item) for item in dep_raw) if isinstance(dep_raw, list) else ()
    checks_raw = payload.get("checks")
    checks = tuple(str(item) for item in checks_raw) if isinstance(checks_raw, list) else ()
    version = str(payload.get("version") or "")
    runtime_error = str(payload.get("runtime_error") or "")
    ok = bool(payload.get("ok")) and returncode == 0 and not dependency_issues and not runtime_error

    return InstallHealthReport(
        ok=ok,
        install_root=root,
        python=python,
        version=version,
        dependency_issues=dependency_issues,
        runtime_error=runtime_error,
        checks=checks,
    )


def looks_like_dependency_failure(output: str) -> bool:
    """Return True when installer or runtime output points at a dependency/API conflict."""
    if not output:
        return False
    return any(pattern.search(output) for pattern in _DEPENDENCY_FAILURE_PATTERNS)


__all__ = [
    "DEFAULT_VERIFY_CEILING_S",
    "DEFAULT_VERIFY_TIMEOUT_S",
    "InstallHealthReport",
    "inspect_site_packages_dependencies",
    "looks_like_dependency_failure",
    "verify_install_root",
]
