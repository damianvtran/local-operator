"""Short-lived GitHub tokens for one repository, minted on the owner and ended after the job.

A GitHub worker's stored secret is its App's private key. It signs one request, "make a
token", and everything else runs on the token that comes back. Each token names ONE
repository and only the permissions of the operation it is for, and what GitHub says it
granted is compared with what was asked before the token is used.

TOKENS LIVE IN A SCOPE: one job of one device. Inside it the same token is reused; when the
job ends, is killed or the relay stops, every token of the scope is deleted at GitHub. They
are held in memory only. One that could not be deleted (a relay that was killed outright, a
network that is gone, an answer that was lost on its way here) ends by itself within the hour
GitHub gives it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.network.credentials.forge import workers
from local_operator.network.credentials.forge.api import (
    ForgeHttp,
    StatusRefusal,
    UnconfirmedWrite,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.github import (
    GITHUB_API_BASE,
    GITHUB_API_VERSION,
    GithubAppKey,
    _app_jwt,
)

if TYPE_CHECKING:
    import httpx

    from local_operator.network.credentials.forge.workers import ForgeWorker

logger = logging.getLogger(__name__)

#: Tests point this at a local fake; ``None`` is httpx's own certificate-checking default.
TRANSPORT: httpx.BaseTransport | None = None

#: How long a stopping relay waits for its tokens to be deleted.
CLOSE_WAIT_S = 5.0

Permissions = Mapping[str, str]
_LEVELS = {"read": 1, "write": 2, "admin": 3}


def unchecked() -> None:
    """For a question asked by POST, and for ending a token, which a cut-off must not stop."""


def connect(worker: ForgeWorker, read_token: Any, *, before_write: Any, api: str = "") -> ForgeHttp:
    """HTTPS to ``worker``'s GitHub: github.com's API host, or a server's own ``/api``."""
    base = GITHUB_API_BASE if worker.host == "github.com" else f"https://{worker.host}/api/v3"
    return ForgeHttp(
        worker,
        base=api or base,
        headers=lambda token: {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
        },
        read_token=read_token,
        before_write=before_write,
        transport=TRANSPORT,
    )


def as_app(
    worker: ForgeWorker, root: Path | None, *, before_write: Callable[[], object] = unchecked
) -> ForgeHttp:
    """Calls signed with the App's key. GitHub accepts these only under ``/app``."""

    def signed() -> str:
        key = workers.read_secret(worker, root)
        try:
            return _app_jwt(GithubAppKey(str(worker.app_id), str(worker.installation_id), key))
        except Exception:  # noqa: BLE001 — not chained: a parser can quote what it was given
            pass
        raise ForgeRefusal(
            "forge_error", f"the credential of the {worker.name} worker is not an App private key"
        )

    return connect(worker, signed, before_write=before_write)


@dataclass(frozen=True)
class Token:
    #: Out of ``repr`` so that a logged token record says nothing.
    value: str = field(repr=False)
    expires_at: str


@dataclass(eq=False)
class _Scope:
    worker_name: str
    device_id: str
    #: Raises once the job was ended or its switch is off. Read again before each token is made.
    check: Callable[[], object]
    tokens: dict[tuple[Any, ...], tuple[ForgeWorker, Token]] = field(default_factory=dict)
    ended: bool = False


_lock = threading.Lock()
_scopes: set[_Scope] = set()
_deleting: set[threading.Thread] = set()
_here = threading.local()


@contextmanager
def scope(
    worker_name: str = "", device_id: str = "", check: Callable[[], object] = unchecked
) -> Iterator[Callable[[], None]]:
    """Tokens asked for inside belong to this job and end with it. Nested scopes join.

    Yields what ends them early, for a kill from another thread.
    """
    outer: _Scope | None = getattr(_here, "scope", None)
    if outer is not None:
        yield partial(_end, outer)
        return
    mine = _Scope(worker_name, device_id, check)
    with _lock:
        _scopes.add(mine)
    _here.scope = mine
    try:
        yield partial(_end, mine)
    finally:
        _here.scope = None
        _end(mine)


def end_scopes(worker_name: str | None = None, device_id: str | None = None) -> None:
    """Delete the tokens of every matching job now, without waiting for the job to unwind."""
    with _lock:
        found = [
            scope
            for scope in _scopes
            if worker_name in (None, scope.worker_name) and device_id in (None, scope.device_id)
        ]
    for one in found:
        _end(one)


def wait_for_deletions(timeout: float = CLOSE_WAIT_S) -> None:
    """Give the deletions that are under way a bounded chance to finish."""
    until = time.monotonic() + timeout
    with _lock:
        waiting = list(_deleting)
    for thread in waiting:
        thread.join(max(0.0, until - time.monotonic()))


def token(worker: ForgeWorker, root: Path | None, repo: str, permissions: Permissions) -> Token:
    """This job's token for exactly ``repo`` and ``permissions``. Needs a :func:`scope`."""
    mine: _Scope | None = getattr(_here, "scope", None)
    if mine is None:
        raise RuntimeError("a GitHub token was asked for outside a job")
    key = (worker.name, repo.casefold(), tuple(sorted(permissions.items())))
    with _lock:
        held = mine.tokens.get(key)
        ended = mine.ended
    if ended:
        raise _stopped()
    if held is not None:
        return held[1]
    made = _mint(worker, root, repo, permissions, mine.check)
    with _lock:
        ended = mine.ended
        if not ended:
            mine.tokens[key] = (worker, made)
    if ended:
        # Cut off while GitHub was answering: nobody else will delete this one.
        _delete_soon(worker, made)
        raise _stopped()
    return made


def end(worker: ForgeWorker, repo: str, permissions: Permissions) -> None:
    """Delete one token now, before its job is over."""
    mine: _Scope | None = getattr(_here, "scope", None)
    key = (worker.name, repo.casefold(), tuple(sorted(permissions.items())))
    with _lock:
        held = mine.tokens.pop(key, None) if mine is not None else None
    if held is not None:
        _delete_soon(*held)


def _stopped() -> ForgeRefusal:
    return ForgeRefusal("access_off", "access was turned off while this was running")


def _mint(
    worker: ForgeWorker,
    root: Path | None,
    repo: str,
    permissions: Permissions,
    check: Callable[[], object],
) -> Token:
    # The request takes bare names, so it cannot say WHOSE repository is meant; the answer
    # can, and is checked below.
    body = {"repositories": [repo.rpartition("/")[2]], "permissions": dict(permissions)}
    path = ("app", "installations", int(worker.installation_id or 0), "access_tokens")
    try:
        answer = as_app(worker, root, before_write=check).write("POST", *path, body=body)
    except UnconfirmedWrite as lost:
        # Nothing of the node's was sent yet, so for it this is a plain failure.
        raise ForgeRefusal(lost.code, f"no token for this operation: {lost.message}") from None
    except StatusRefusal as refusal:
        if refusal.status != 422:
            raise
        # The one answer GitHub has for all of these.
        raise ForgeRefusal(
            "forge_error",
            f"{worker.login} has no access to {repo} for this. The repository was renamed or "
            "moved, or the App is not installed on it, or lacks a permission.",
        ) from None
    value = answer.get("token")
    if not isinstance(value, str) or not value:
        raise ForgeRefusal("forge_error", "the forge gave no token for this operation")
    made = Token(value, str(answer.get("expires_at") or ""))
    if not _is_narrow(answer, repo, permissions):
        _delete_soon(worker, made)
        raise ForgeRefusal(
            "forge_error",
            f"the forge's token for {repo} covers something else than was asked. It was not used.",
        )
    return made


def _is_narrow(answer: Mapping[str, Any], repo: str, permissions: Permissions) -> bool:
    repositories, granted = answer.get("repositories"), answer.get("permissions")
    if not isinstance(repositories, list) or not isinstance(granted, dict):
        return False
    names = [row.get("full_name") if isinstance(row, dict) else None for row in repositories]
    # Every App token can read a repository's metadata, whatever was asked.
    allowed = {"metadata": "read", **permissions}
    return [str(name).casefold() for name in names] == [repo.casefold()] and all(
        _LEVELS.get(str(level), 9) <= _LEVELS.get(allowed.get(name, ""), 0)
        for name, level in granted.items()
    )


def _end(one: _Scope) -> None:
    with _lock:
        one.ended = True
        _scopes.discard(one)
        tokens = list(one.tokens.values())
        one.tokens.clear()
    for worker, made in tokens:
        _delete_soon(worker, made)


def _delete_soon(worker: ForgeWorker, made: Token) -> None:
    """Delete on a thread of its own: a cut-off and a finished job wait for nobody."""

    def run() -> None:
        try:
            for attempt in range(2):
                try:
                    connect(worker, lambda: made.value, before_write=unchecked).delete(
                        "installation", "token"
                    )
                    return
                except ForgeRefusal as refusal:
                    if getattr(refusal, "status", 0) == 401:
                        return  # already over
                    if attempt:
                        logger.warning(
                            "forge: a token of %s was not deleted; it ends by itself at %s",
                            worker.name,
                            made.expires_at or "the end of the hour",
                        )
        finally:
            with _lock:
                _deleting.discard(threading.current_thread())

    thread = threading.Thread(target=run, name=f"forge-token-{worker.name}", daemon=True)
    with _lock:
        _deleting.add(thread)
    thread.start()
