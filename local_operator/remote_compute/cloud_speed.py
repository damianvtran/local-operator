"""Terminal Cloud launches: remember a chosen speed, not a server or session default."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.atomic_files import atomic_write_text
from local_operator.paths import config_dir
from local_operator.remote_compute.cloud_tiers import is_valid_compute_mode
from local_operator.remote_compute.errors import RemoteComputeError
from local_operator.tunnels.errors import LoginRequired

if TYPE_CHECKING:
    from local_operator.server.utils.cloud_facade import CloudLogin

logger = logging.getLogger(__name__)
FIRST_CLOUD_SPEED = "fast"


def speed_argument(word: str) -> str | None:
    """Keep an omitted speed distinct from an explicit choice of the default."""
    return {"cheap": "cheap", "cheaper": "cheap", "fast": "fast", "faster": "fast"}.get(
        word.casefold()
    )


def _speed_path(login: CloudLogin) -> Path:
    # This is last-choice state, not a config override or a cache. A new login
    # incarnation for the same account retains it; a reused credential ID does
    # not. One file per account avoids read/modify/write across concurrent users.
    scope = hashlib.sha256(f"{login.api_url}\0{login.owner}".encode()).hexdigest()
    return config_dir() / "cloud-speed" / scope


def _saved_speed(login: CloudLogin) -> str:
    try:
        saved = _speed_path(login).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return FIRST_CLOUD_SPEED
    return saved if is_valid_compute_mode(saved) else FIRST_CLOUD_SPEED


def preview_terminal_speed() -> str:
    """Read local metadata once on picker entry; never list, quote or start a VM."""
    from local_operator.server.utils.cloud_facade import cloud_login

    login = cloud_login()
    return _saved_speed(login) if login is not None else FIRST_CLOUD_SPEED


def _remember_speed(login: CloudLogin, mode: str) -> None:
    path = _speed_path(login)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_text(path, mode + "\n", mode=0o600)
    except OSError:
        # A successful create must never look retryable because local storage
        # was read-only. In particular, do not retry it at another speed.
        logger.warning("Could not save the last Cloud speed")


async def create_terminal_session(
    *, mode: str | None, model: str | None, prompt: str | None, preview: str | None = None
) -> tuple[dict[str, Any], str]:
    """Resolve once against the login pinned to the POST, outside paid prepare."""
    from local_operator.server.utils.cloud_facade import cloud_login

    login = await asyncio.to_thread(cloud_login)
    if login is None:
        raise LoginRequired("radient_identity_changed")
    chosen = mode if mode is not None else await asyncio.to_thread(_saved_speed, login)
    # Another window may have changed the preference (or login) while the
    # picker was open. Never silently substitute a different tier on Enter.
    if mode is None and preview is not None and chosen != preview:
        raise RemoteComputeError("cloud_speed_changed")
    client = login.client()
    try:
        result = await client.create_session(model=model, compute_mode=chosen, prompt=prompt)
        # An implicit launch, a rejected create or a changed server pool is not
        # a user selection. Never infer one from the session listing either.
        if mode is not None and str(result.get("session_id") or "").strip():
            await asyncio.to_thread(_remember_speed, login, mode)
        return result, chosen
    finally:
        await client.aclose()
