"""A runtime's boot commits a cwd move only once its own record is discoverable.

``committed`` MEANS OBSERVED (``cwd_move.reconcile_move``): the successor booted
in the destination and can be found there. A boot that wrote the stage before
its first discovery publication let a reader see ``committed`` for a session it
could not find — and, when that publication then failed, the stage stayed
``committed`` for a runtime that never became visible at all (CI, v0.122.2,
``tests/e2e/test_cwd_move_e2e.py::
test_a_real_successor_boot_commits_the_move_and_nothing_else_does``).

These drive a REAL thread-mode boot (``RuntimeServer.start()`` against an
isolated config root) and gate only ``RecordPublisher.publish``, so the order
under test is the production one rather than a re-spelling of it:

* publication held   -> the intent is untouched; released -> committed, with
  this pid's record naming the destination;
* publication fails  -> the intent keeps its prior stage, no record exists, and
  the boot follows the existing failed-first-publish contract;
* the instant the commit is written, this pid's record already names the
  destination (the exact property the e2e cell reads);
* the waker is still registered before publication, so a move queued mid-boot
  finds this runtime; and a handoff booted elsewhere is still superseded.
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import cwd_move
from local_operator.session.runtime import registry
from local_operator.session.runtime.server import RuntimeServer
from tests.unit.session.runtime.test_server import FakeHandle

SESSION_ID = "s1"  # FakeHandle's projection id


class _CwdHandle(FakeHandle):
    """FakeHandle whose session lives in ``cwd`` — the record's cwd source."""

    def __init__(self, cwd: Path) -> None:
        super().__init__()
        self._projection = dataclasses.replace(self._projection, cwd=str(cwd))


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    config = tmp_path / "config"
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    for directory in (config, source, destination):
        directory.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    return config, source, destination


def _intent(root: Path, *, stage: str, source: Path, destination: Path) -> cwd_move.MoveIntent:
    intent = cwd_move.enqueue_self_move(
        root,
        SESSION_ID,
        requested_cwd=str(destination),
        effective_cwd=str(source),
        owner_pid=os.getpid(),
    )
    if stage == cwd_move.STAGE_HANDOFF:
        handed = cwd_move.accept_handoff(root, SESSION_ID, intent)
        assert handed is not None
        intent = handed
    assert intent.stage == stage
    return intent


def _own_record_cwd(root: Path) -> str | None:
    for record, _state in registry.scan(root):
        if getattr(record, "pid", None) == os.getpid():
            return str(getattr(record, "cwd", "") or "") or None
    return None


def _stage(root: Path) -> str:
    intent = cwd_move.read_move_intent(root, SESSION_ID)
    return intent.stage if intent is not None else ""


async def _until(predicate: Any, what: str, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [cwd_move.STAGE_QUEUED, cwd_move.STAGE_HANDOFF])
async def test_a_held_first_publish_leaves_the_move_uncommitted(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    config, source, destination = tree
    intent = _intent(config, stage=stage, source=source, destination=destination)

    entered = threading.Event()
    release = threading.Event()
    real_publish = registry.RecordPublisher.publish
    held_once: list[bool] = []

    def held_first_publish(self: registry.RecordPublisher) -> None:
        if not held_once:
            held_once.append(True)
            entered.set()
            release.wait(30)
        real_publish(self)

    monkeypatch.setattr(registry.RecordPublisher, "publish", held_first_publish)
    server = RuntimeServer(_CwdHandle(destination), kind="tui")
    server.start()
    try:
        assert await asyncio.to_thread(entered.wait, 30), "the boot never reached its publish"
        # The boot is past every earlier step (bind, attest, waker) and parked in
        # the publication: nothing discoverable exists, so nothing is observed.
        assert _own_record_cwd(config) is None
        assert _stage(config) == stage, "committed before the successor was discoverable"
        release.set()
        await _until(lambda: _stage(config) == cwd_move.STAGE_COMMITTED, "the commit")
        assert _own_record_cwd(config) == intent.destination_cwd
        stored = cwd_move.read_move_intent(config, SESSION_ID)
        assert stored is not None and stored.request_id == intent.request_id
    finally:
        release.set()
        server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [cwd_move.STAGE_QUEUED, cwd_move.STAGE_HANDOFF])
async def test_a_failed_first_publish_leaves_the_move_at_its_prior_stage(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    config, source, destination = tree
    intent = _intent(config, stage=stage, source=source, destination=destination)

    def failing_publish(self: registry.RecordPublisher) -> None:
        raise OSError(errno.EIO, "injected first-publish failure")

    monkeypatch.setattr(registry.RecordPublisher, "publish", failing_publish)
    server = RuntimeServer(_CwdHandle(destination), kind="tui")
    server.start()
    try:
        thread = server._thread
        assert thread is not None
        # The existing failure contract: the boot raises out of ``_serve`` (thread
        # mode logs it), the publisher is rolled back, and a caller waiting for
        # publication is told it never happened.
        assert await server.wait_until_published(timeout=10) is False
        assert server._publisher is None, "the rollback kept the publisher installed"
        assert _own_record_cwd(config) is None, "a failed boot left a record behind"
        stored = cwd_move.read_move_intent(config, SESSION_ID)
        assert stored is not None
        assert stored.stage == stage, f"a boot nobody can find settled the move: {stored.stage}"
        assert stored.request_id == intent.request_id
    finally:
        server.close()


@pytest.mark.asyncio
async def test_the_commit_is_written_only_behind_this_pids_published_record(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the instant ``committed`` hits the disk, this pid is discoverable there."""
    config, source, destination = tree
    intent = _intent(config, stage=cwd_move.STAGE_QUEUED, source=source, destination=destination)

    seen_at_commit: list[str | None] = []
    real_write = cwd_move._write

    def observing_write(root: Path, written: cwd_move.MoveIntent) -> None:
        if written.stage == cwd_move.STAGE_COMMITTED:
            seen_at_commit.append(_own_record_cwd(config))
        real_write(root, written)

    monkeypatch.setattr(cwd_move, "_write", observing_write)
    server = RuntimeServer(_CwdHandle(destination), kind="tui")
    server.start()
    try:
        assert await server.wait_until_published(timeout=10) is True
        await _until(lambda: _stage(config) == cwd_move.STAGE_COMMITTED, "the commit")
        assert seen_at_commit == [intent.destination_cwd], (
            "the move was committed before this runtime's record named the destination: "
            f"{seen_at_commit!r}"
        )
        assert _own_record_cwd(config) == intent.destination_cwd
    finally:
        server.close()


@pytest.mark.asyncio
async def test_a_move_queued_during_the_held_publish_still_finds_its_runtime(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The waker is registered BEFORE publication, so the watcher moving after the
    reconcile loses no request: a tool call queueing a move mid-boot is answered by
    this runtime, and the watcher exists once the boot is through."""
    from local_operator.session.runtime.server import notify_move_queued

    config, _source, destination = tree
    entered = threading.Event()
    release = threading.Event()
    real_publish = registry.RecordPublisher.publish
    held_once: list[bool] = []

    def held_first_publish(self: registry.RecordPublisher) -> None:
        if not held_once:
            held_once.append(True)
            entered.set()
            release.wait(30)
        real_publish(self)

    monkeypatch.setattr(registry.RecordPublisher, "publish", held_first_publish)
    server = RuntimeServer(_CwdHandle(destination), kind="tui")
    server.start()
    try:
        assert await asyncio.to_thread(entered.wait, 30), "the boot never reached its publish"
        assert notify_move_queued(SESSION_ID, config) != "", "no runtime answered mid-boot"
        release.set()
        assert await server.wait_until_published(timeout=10) is True
        await _until(lambda: server._queued_move_task is not None, "the move watcher")
    finally:
        release.set()
        server.close()


@pytest.mark.asyncio
async def test_a_handoff_booted_elsewhere_is_still_superseded_after_publication(
    tree: tuple[Path, Path, Path],
) -> None:
    """The wrong-cwd half of the reconcile is unchanged by the new ordering."""
    config, source, destination = tree
    _intent(config, stage=cwd_move.STAGE_HANDOFF, source=source, destination=destination)
    server = RuntimeServer(_CwdHandle(source), kind="tui")
    server.start()
    try:
        assert await server.wait_until_published(timeout=10) is True
        await _until(lambda: _stage(config) == cwd_move.STAGE_SUPERSEDED, "the supersede")
        assert _own_record_cwd(config) == str(source)
    finally:
        server.close()
