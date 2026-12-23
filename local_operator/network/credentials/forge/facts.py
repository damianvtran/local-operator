"""What the push rules need to know from the forge, and the one door they ask through.

Each kind of forge registers an implementation of :class:`ForgeFacts`. Nothing here is
remembered: every rule reads the forge's answer for the operation it decides.

AN ANSWER THAT IS MISSING, INCOMPLETE OR OF THE WRONG TYPE REFUSES. A rule that treated it as
"nothing is protected" would fail open exactly when the forge is having trouble.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from local_operator.network.credentials.forge import gate
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.workers import ForgeWorker

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class RepoFacts:
    #: The path the forge itself uses for the repository, after any rename or transfer.
    canonical_path: str
    default_branch: str
    #: Names and wildcard patterns of every branch the forge protects.
    protected: tuple[str, ...]


@dataclass(frozen=True)
class RequestFacts:
    """One open merge or pull request whose source is the branch that was asked about."""

    #: Opened by the worker's own account, compared by its numeric id.
    by_bot: bool
    #: Set to merge by itself (auto-merge, merge when the pipeline succeeds, a merge queue).
    auto_merge: bool


@dataclass(frozen=True)
class BotIdentity:
    """The name and email the forge gives commits made as the bot."""

    name: str
    email: str


class ForgeFacts(Protocol):
    """``root`` is the relay's config folder, where the worker's secret is stored. A relay may
    run on another folder than this process's default one, so it is always passed on.
    """

    def repository(self, worker: ForgeWorker, repo: str, *, root: Path) -> RepoFacts: ...

    def open_requests(
        self, worker: ForgeWorker, repo: str, branch: str, *, root: Path
    ) -> list[RequestFacts]: ...

    def identity(self, worker: ForgeWorker, *, root: Path) -> BotIdentity: ...


_sources: dict[str, ForgeFacts] = {}


def register_facts(kind: str, source: ForgeFacts) -> None:
    """Answer for workers of ``kind`` ("gitlab" or "github") with ``source``."""
    _sources[kind] = source


def _ask(worker: ForgeWorker, what: str, ask: Callable[[ForgeFacts], T]) -> T:
    source = _sources.get(worker.kind)
    if source is None:
        raise ForgeRefusal("forge_error", f"{worker.name} cannot be used for git yet")
    try:
        return ask(source)
    except ForgeRefusal:
        raise
    except Exception as exc:  # noqa: BLE001 — no answer is a refusal, whatever the cause
        # The type only: an HTTP error's text can quote the request it was made with.
        logger.warning("forge facts: %s failed (%s)", what, type(exc).__name__)
        raise _unanswered(worker, what) from None


def _unanswered(worker: ForgeWorker, what: str) -> ForgeRefusal:
    return ForgeRefusal(
        "forge_error", f"{worker.host} did not give {what}, so nothing was done. Try again soon."
    )


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def repository(worker: ForgeWorker, repo: str, root: Path) -> RepoFacts:
    """The repository's facts, or a refusal. ``wrong_org`` when it now lives elsewhere.

    An old path keeps working on the forge after a move (it redirects), so a repository that
    left this worker's owner would otherwise still be served under its old name.
    """
    what = "the repository's settings"
    found = _ask(worker, what, lambda source: source.repository(worker, repo, root=root))
    if (
        not isinstance(found, RepoFacts)
        or not _is_text(found.canonical_path)
        or not isinstance(found.default_branch, str)
        or not isinstance(found.protected, tuple)
        or not all(_is_text(item) for item in found.protected)
    ):
        raise _unanswered(worker, what)
    if gate.canonical_repo(worker, found.canonical_path).lower() != repo.lower():
        raise ForgeRefusal(
            "wrong_org",
            f"{repo} has moved on {worker.host}. Point the remote at its new path.",
            host=worker.host,
            owner=worker.owner,
        )
    return found


def open_requests(worker: ForgeWorker, repo: str, branch: str, root: Path) -> list[RequestFacts]:
    what = f"the open requests of {branch}"
    found = _ask(worker, what, lambda source: source.open_requests(worker, repo, branch, root=root))
    if not isinstance(found, list) or not all(
        isinstance(item, RequestFacts)
        and isinstance(item.by_bot, bool)
        and isinstance(item.auto_merge, bool)
        for item in found
    ):
        raise _unanswered(worker, what)
    return found


def identity(worker: ForgeWorker, root: Path) -> BotIdentity:
    what = "the bot's commit name and email"
    found = _ask(worker, what, lambda source: source.identity(worker, root=root))
    if (
        not isinstance(found, BotIdentity)
        or not _is_text(found.name)
        or not _is_text(found.email)
        # Git writes these between ``<``, ``>`` and line ends, so such a value could never
        # match a commit and must not reach the borrower's git settings either.
        or any(ch in "<>" or not ch.isprintable() for ch in found.name + found.email)
    ):
        raise _unanswered(worker, what)
    return found
