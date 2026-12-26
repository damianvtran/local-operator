"""Async wrapper around the bundled ``LOPLocation`` CoreLocation Swift helper.

Only invoked AFTER Layer-1 consent is granted. Coordinates travel exclusively
on the child process's stdout JSON — never on argv, never logged, never written
to disk. Authorization-status queries only READ TCC state and never prompt.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable


class MacLocationError(RuntimeError):
    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def candidate_helper_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    names = (
        here / "macos" / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location",
        here / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location",
        here.parent / "operator" / "macos" / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location",
        Path(sys.prefix) / "lib" / "lop" / "LOPLocation.app" / "Contents" / "MacOS" / "lop-location",
    )
    found: list[Path] = list(names)
    override = os.environ.get("LOP_LOCATION_HELPER")
    if override:
        found.insert(0, Path(override))
    return found


def find_location_helper() -> Path | None:
    override = os.environ.get("LOP_LOCATION_HELPER")
    for candidate in candidate_helper_paths():
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    which = shutil.which("lop-location")
    if which and override is None:
        return Path(which)
    return None


async def read_authorization_status_json(helper: Path | None = None) -> dict[str, Any]:
    """Run helper ``--authorization-status-json`` (pure TCC read, zero OS prompt)."""
    binary = helper or find_location_helper()
    if binary is None:
        return {"ok": False, "error": "helper_unavailable"}
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        "--authorization-status-json",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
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
) -> dict[str, Any]:
    """Capture one fresh CoreLocation fix on this Mac (Layer-1 caller only)."""
    if runner is not None:
        return await runner(precision=precision, timeout_s=timeout_s)
    binary = helper or find_location_helper()
    if binary is None:
        raise MacLocationError("helper_unavailable", "location helper is not installed")
    if sys.platform != "darwin" and os.environ.get("LOP_LOCATION_HELPER") is None:
        raise MacLocationError("unsupported_platform", "local GPS helper is macOS-only")
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        "--capture-json",
        "--precision",
        precision,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s + 3.0)
    except TimeoutError as exc:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        raise MacLocationError("timeout", "location capture timed out") from exc
    try:
        data = json.loads(out.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise MacLocationError("helper_failed", "location helper returned invalid output") from exc
    if not isinstance(data, dict) or data.get("ok") is not True:
        code = str((data or {}).get("error") or "helper_failed")[:40]
        raise MacLocationError(code, code)
    return data
