"""Async wrapper around the ``LOPLocation`` CoreLocation Swift helper on macOS.

Only invoked AFTER Layer-1 consent is granted. Coordinates travel exclusively
on the child process's stdout JSON — never on argv, never logged, never written
to disk. Authorization-status queries only READ TCC state and never prompt.

Binary resolution (S-9): ONLY bundled package paths or ``<config_dir>/bin``
fallback bundles — NEVER ``PATH`` lookup or environment-supplied executable
paths (an attacker-controlled env var must never pick code we execute). When a
source wheel has no prebuilt ``.app``, macOS compiles the bundled ``.swift`` into
``<config_dir>/bin/LOPLocation.app`` with ``swiftc`` and ad-hoc signs it so macOS
TCC attributes permission prompts to a stable bundle identifier.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

from local_operator.atomic_files import atomic_write_text, set_descriptor_mode


class MacLocationError(RuntimeError):
    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def _set_exec_mode(path: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        set_descriptor_mode(fd, 0o755)
    finally:
        os.close(fd)


def candidate_helper_paths(config_dir: Path | str | None = None) -> list[Path]:
    here = Path(__file__).resolve().parent
    names = [
        here / "macos" / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location",
        here / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location",
    ]
    if config_dir is not None:
        names.append(
            Path(config_dir) / "bin" / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location"
        )
    return names


def _is_trusted_helper_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        resolved = path.resolve()
    except OSError:
        return False
    # Must live inside a LOPLocation.app bundle (never a loose script from PATH/env).
    if resolved.parent.name != "MacOS" or resolved.parent.parent.name != "Contents":
        return False
    if resolved.parent.parent.parent.name != "LOPLocation.app":
        return False
    return os.access(str(resolved), os.X_OK)


def find_location_helper(config_dir: Path | str | None = None) -> Path | None:
    for candidate in candidate_helper_paths(config_dir=config_dir):
        if _is_trusted_helper_file(candidate):
            return candidate.resolve()
    return None


def _source_hash() -> str | None:
    src_dir = Path(__file__).resolve().parent / "macos"
    swift = src_dir / "lop-location.swift"
    plist = src_dir / "LOPLocation-Info.plist"
    if not swift.is_file() or not plist.is_file():
        return None
    h = hashlib.sha256()
    h.update(swift.read_bytes())
    h.update(b"\0")
    h.update(plist.read_bytes())
    return h.hexdigest()


def _run_group_bounded(argv: list[str], *, timeout_s: float) -> tuple[int, bytes]:
    """Run a build/codesign subprocess bounded by ``timeout_s``; kill group on timeout."""
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(sys.platform != "win32"),
    )
    try:
        out, _err = proc.communicate(timeout=timeout_s)
        return int(proc.returncode or 0), out or b""
    except subprocess.TimeoutExpired:
        if sys.platform == "darwin":
            try:
                import signal

                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.kill()
        out, _err = proc.communicate(timeout=10.0)
        return 124, out or b""


def ensure_location_helper(
    config_dir: Path | str | None = None,
    *,
    compile_timeout_s: float = 60.0,
) -> Path | None:
    """Return a trusted helper binary, compiling into ``<config>/bin`` if needed.

    Returns ``None`` immediately off macOS (never touches filesystem or spawns).
    """
    if sys.platform != "darwin":
        return None
    bundled = find_location_helper(config_dir=config_dir)
    if bundled is not None:
        return bundled

    if config_dir is None:
        from local_operator.paths import config_dir as default_config_dir

        bin_root = Path(default_config_dir()) / "bin"
    else:
        bin_root = Path(config_dir) / "bin"
    app_dir = bin_root / "LOPLocation.app"
    exe_path = app_dir / "Contents" / "MacOS" / "lop-location"
    stamp_path = app_dir / ".source-sha256"

    digest = _source_hash()
    if digest is None:
        return None
    try:
        prev_stamp = stamp_path.read_text(encoding="utf-8").strip()
    except OSError:
        prev_stamp = ""
    if _is_trusted_helper_file(exe_path) and prev_stamp == digest:
        return exe_path.resolve()

    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None

    (app_dir / "Contents" / "MacOS").mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent / "macos"
    shutil.copyfile(
        str(src_dir / "LOPLocation-Info.plist"), str(app_dir / "Contents" / "Info.plist")
    )
    rc, out = _run_group_bounded(
        [
            swiftc,
            "-O",
            "-swift-version",
            "5",
            str(src_dir / "lop-location.swift"),
            "-o",
            str(exe_path),
        ],
        timeout_s=compile_timeout_s,
    )
    if rc != 0 or not exe_path.is_file():
        return None
    _set_exec_mode(exe_path)
    codesign = shutil.which("codesign")
    if codesign:
        _run_group_bounded(
            [codesign, "--force", "--sign", "-", "--timestamp=never", str(app_dir)],
            timeout_s=15.0,
        )
    if not _is_trusted_helper_file(exe_path):
        return None
    try:
        atomic_write_text(stamp_path, digest + "\n", mode=0o600)
    except OSError:
        pass
    return exe_path.resolve()


async def _terminate_async_proc(proc: asyncio.subprocess.Process) -> None:
    if sys.platform == "darwin":
        try:
            import signal

            if proc.pid is not None:
                os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:  # noqa: BLE001 — best-effort reap
        pass


async def read_authorization_status_json(
    helper: Path | None = None, *, config_dir: Path | str | None = None
) -> dict[str, Any]:
    """Run helper ``--authorization-status-json`` (pure TCC read, zero OS prompt)."""
    binary = helper or find_location_helper(config_dir=config_dir)
    if binary is None and sys.platform == "darwin":
        binary = await asyncio.to_thread(ensure_location_helper, config_dir)
    if binary is None:
        return {"ok": False, "error": "helper_unavailable"}
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        "--authorization-status-json",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(sys.platform != "win32"),
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
    except TimeoutError:
        await _terminate_async_proc(proc)
        return {"ok": False, "error": "helper_timeout"}
    try:
        data = json.loads(out.decode("utf-8"))
        return data if isinstance(data, dict) else {"ok": False, "error": "malformed_helper_output"}
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "malformed_helper_output"}


async def capture_local_mac_fix(
    *,
    precision: str = "balanced",
    timeout_s: float = 12.0,
    helper: Path | None = None,
    runner: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Capture one fresh CoreLocation fix on this Mac (Layer-1 caller only)."""
    if runner is not None:
        return await runner(precision=precision, timeout_s=timeout_s)
    if helper is None:
        if sys.platform != "darwin":
            raise MacLocationError("unsupported_platform", "local GPS helper is macOS-only")
        binary = await asyncio.to_thread(ensure_location_helper, config_dir)
    else:
        binary = helper
    if binary is None:
        raise MacLocationError("helper_unavailable", "location helper is not installed")
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        "--capture-json",
        "--precision",
        precision,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(sys.platform != "win32"),
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s + 3.0)
    except TimeoutError as exc:
        await _terminate_async_proc(proc)
        raise MacLocationError("timeout", "location capture timed out") from exc
    try:
        data = json.loads(out.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise MacLocationError("helper_failed", "location helper returned invalid output") from exc
    if not isinstance(data, dict) or data.get("ok") is not True:
        code = str((data or {}).get("error") or "helper_failed")[:40]
        raise MacLocationError(code, code)
    return data
