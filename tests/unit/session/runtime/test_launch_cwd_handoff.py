"""The engage guard that honours a session's OWN recorded cwd move.

A session that moved itself with nobody attached writes its destination to the
move marker and stops (``cwd_move.accept_handoff``). Every later engage passes
through ``_spawn_runtime``, which reads that record and starts the session in
the destination — unless the caller names a third directory, which is an
explicit choice and wins.

These cells drive the decision itself (``_engage_cwd_for_recorded_move``) and
then ONE engage, far enough to observe the directory the spawn receives. The real
spawn is the e2e cell's job (``tests/e2e/test_cwd_move_e2e.py``); a unit test that
forked a runtime would be paying for a race, not for this decision.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from local_operator.session import cwd_move
from local_operator.session.runtime import launch
from local_operator.session.runtime.launch import (
    RuntimeStartupError,
    _engage_cwd_for_recorded_move,
    engage_runtime,
)

OWN = "engage000000001"
CONFIG = "cfg"


def _handoff(root: Path, *, source: Path, destination: Path) -> cwd_move.MoveIntent:
    """The state a viewer-less move leaves behind: recorded, not yet observed."""
    intent = cwd_move.enqueue_self_move(
        root, OWN, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    handoff = cwd_move.accept_handoff(root, OWN, intent)
    assert handoff is not None and handoff.stage == cwd_move.STAGE_HANDOFF
    return handoff


@pytest.fixture()
def tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """(config root, source directory, destination directory)."""
    config = tmp_path / CONFIG
    source = tmp_path / "src"
    destination = tmp_path / "dest"
    for path in (config, source, destination):
        path.mkdir()
    return config, source, destination


def test_no_record_means_the_callers_directory_is_used(tree: tuple[Path, Path, Path]) -> None:
    """The ordinary engage pays one `stat` and changes nothing."""
    config, source, _destination = tree
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(source)
    assert _engage_cwd_for_recorded_move(config, OWN, "") == ""
    assert not cwd_move.marker_path(config, OWN).exists()


def test_a_queued_request_is_not_a_recorded_move(tree: tuple[Path, Path, Path]) -> None:
    """Only ``handoff`` says where the next process starts.

    A ``queued`` request belongs to the runtime that is still running: it has not
    recorded anything as the session's truth yet, so an engage must not act on it
    — the runtime's own idle point does. "Still running" is read from the
    session's lease, which this cell holds the way a live host does.
    """
    from local_operator.session_lease import acquire_session_lease

    config, source, destination = tree
    cwd_move.enqueue_self_move(
        config, OWN, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    lease = acquire_session_lease(config / "sessions" / OWN)
    try:
        assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(source)
        assert _engage_cwd_for_recorded_move(config, OWN, "") == ""
    finally:
        lease.release()
    kept = cwd_move.read_move_intent(config, OWN)
    assert kept is not None and kept.stage == cwd_move.STAGE_QUEUED


def test_an_orphaned_queued_request_is_published_for_a_caller_with_no_opinion(
    tree: tuple[Path, Path, Path],
) -> None:
    """THE 2026-12-10 INCIDENT, at the decision: nobody is left to act on the request.

    A `lop exec` host answered "handing off" and exited with the request still
    ``queued`` (0.120.0). The peer message that woke the session next carried no
    directory, the successor booted in the OLD one, consumed the request as its
    own and retired itself 0.17 s after it started — "delivered and woke", and no
    turn. With no process holding the session, the engage is the idle point: the
    request becomes the handoff its asker never wrote and this start is told the
    destination.
    """
    config, source, destination = tree
    cwd_move.enqueue_self_move(
        config, OWN, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    assert cwd_move.orphaned_request(config, OWN) is not None, "no lease: nobody hosts it"
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(destination)
    published = cwd_move.read_move_intent(config, OWN)
    assert published is not None and published.stage == cwd_move.STAGE_HANDOFF
    # ...which the boot in the destination then commits, like any other handoff.
    settled = cwd_move.reconcile_move(config, OWN, effective_cwd=str(destination))
    assert settled is not None and settled.stage == cwd_move.STAGE_COMMITTED


def test_an_orphaned_queued_request_leaves_a_named_directory_alone(
    tree: tuple[Path, Path, Path],
) -> None:
    """A caller that NAMES a directory keeps it, exactly as before.

    That caller is an attached viewer (which learns a new directory only from the
    ``retiring`` frame of the runtime it attaches to, so redirecting its spawn
    would leave it pointing at the old tree) or `lop exec` (its own host, which
    hands the request off when it stops). Neither is redirected and nothing is
    written: the request is still the next runtime's to act on.
    """
    config, source, destination = tree
    cwd_move.enqueue_self_move(
        config, OWN, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(source)
    assert _engage_cwd_for_recorded_move(config, OWN, str(destination)) == str(destination)
    kept = cwd_move.read_move_intent(config, OWN)
    assert kept is not None and kept.stage == cwd_move.STAGE_QUEUED


def test_an_orphaned_request_whose_destination_is_gone_is_not_published(
    tree: tuple[Path, Path, Path],
) -> None:
    """Nothing is started in, or recorded toward, a directory that is not there.

    The caller keeps its own answer and the request stays ``queued`` and
    UNMARKED: the runtime that boots holds it with ``destination_unavailable``
    and announces that, and a reason written here would silence it (the hold's
    announcement is keyed off the marker's reason).
    """
    config, source, destination = tree
    cwd_move.enqueue_self_move(
        config, OWN, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    destination.rmdir()
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(source)
    kept = cwd_move.read_move_intent(config, OWN)
    assert kept is not None and kept.stage == cwd_move.STAGE_QUEUED
    assert kept.blocked_reason == ""


def test_a_caller_naming_the_source_gets_the_destination(
    tree: tuple[Path, Path, Path],
) -> None:
    """THE ORDINARY CASE: a wake, a message, or a shell in the old directory."""
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(destination)


def test_a_caller_naming_nothing_gets_the_destination(tree: tuple[Path, Path, Path]) -> None:
    """An empty cwd is "wherever this session lives", which the record owns."""
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(destination)


def test_a_symlinked_spelling_of_the_source_still_gets_the_destination(
    tree: tuple[Path, Path, Path],
) -> None:
    """Both sides realpath-ed: ``/var`` vs ``/private/var`` is one directory."""
    config, source, destination = tree
    link = source.parent / "src-link"
    link.symlink_to(source)
    _handoff(config, source=source, destination=destination)
    assert _engage_cwd_for_recorded_move(config, OWN, str(link)) == str(destination)


def test_a_caller_naming_a_third_directory_keeps_it(tree: tuple[Path, Path, Path]) -> None:
    """AN EXPLICIT CHOICE WINS, and the record is settled by the boot that follows.

    No substitution and no error here: the runtime this engage starts reconciles
    the record against where it actually booted, which turns the handoff into
    ``superseded`` — the one place that decision is made.
    """
    config, source, destination = tree
    third = source.parent / "third"
    third.mkdir()
    _handoff(config, source=source, destination=destination)
    assert _engage_cwd_for_recorded_move(config, OWN, str(third)) == str(third)
    pending = cwd_move.read_move_intent(config, OWN)
    assert pending is not None and pending.stage == cwd_move.STAGE_HANDOFF
    # The boot that lands there settles it, once.
    settled = cwd_move.reconcile_move(config, OWN, effective_cwd=str(third))
    assert settled is not None and settled.stage == cwd_move.STAGE_SUPERSEDED
    # And a later engage is the caller's again, with nothing left to honour.
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(source)


def test_a_caller_naming_the_destination_gets_the_destination(
    tree: tuple[Path, Path, Path],
) -> None:
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    assert _engage_cwd_for_recorded_move(config, OWN, str(destination)) == str(destination)


def test_an_unreadable_record_refuses_the_engage(tree: tuple[Path, Path, Path]) -> None:
    """FAIL CLOSED: a wrong spawn is worse than a sentence.

    The document exists and cannot be parsed, so the destination is unknown.
    Proceeding would start the session in the directory the move was leaving;
    the engage raises instead, naming the file so it can be repaired or deleted.
    """
    config, source, _destination = tree
    marker = cwd_move.marker_path(config, OWN)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{not json")
    with pytest.raises(RuntimeStartupError) as refused:
        _engage_cwd_for_recorded_move(config, OWN, str(source))
    assert str(marker) in str(refused.value)
    assert "cannot be read" in str(refused.value)


def test_a_committed_move_still_says_where_the_session_lives(
    tree: tuple[Path, Path, Path],
) -> None:
    """ONCE OBSERVED, THE DESTINATION IS THE SESSION'S ADDRESS, not a one-shot hint.

    This cell used to assert the opposite — that a committed record stops
    redirecting — and that reading is what made a successful move survive exactly
    one start: a wake row, a shell still standing in the old directory, or the
    daemon's placeholder then started the session back at the source, with the
    record saying it lives somewhere else (QA round 2 measured `['src','dst','src']`).

    A caller naming a THIRD directory is still an explicit choice and still wins;
    that half lives in the resolver's own cell.
    """
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    cwd_move.reconcile_move(config, OWN, effective_cwd=str(destination))
    settled = cwd_move.read_move_intent(config, OWN)
    assert settled is not None and settled.stage == cwd_move.STAGE_COMMITTED
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(destination)
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(destination)


@pytest.mark.asyncio
async def test_the_spawn_receives_the_destination_not_the_callers_directory(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """END TO END AT THE SEAM THAT MATTERS: what the actual fork route is handed.

    Everything between the guard and the fork is the engine's own arbitration, so
    the fake spawn stops the engage the moment it is asked to fork. The assertion
    is the argument, not a record: the record would be written by the child that
    never ran.
    """
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    seen: list[str] = []

    def _refuse_spawn(session_id: str, cwd: str, **_: Any) -> Any:
        seen.append(cwd)
        raise RuntimeStartupError("spawn refused by the test")

    from local_operator import memory_guard
    from local_operator.session.runtime import session_host

    monkeypatch.setattr(session_host, "spawn_authority", lambda: session_host.AUTHORITY_LOCAL)
    monkeypatch.setattr(launch, "_spawn_runtime_local", _refuse_spawn)
    monkeypatch.setattr(
        memory_guard,
        "admission_check",
        lambda *_a, **_k: type("A", (), {"admitted": True, "reason": ""})(),
    )
    monkeypatch.setattr(launch, "find_runtime_record", lambda *_a, **_k: None, raising=False)
    errand = launch.WakeErrand(schedule_id="", occurrence_ms=0, command_id="c1")
    with pytest.raises((RuntimeStartupError, TimeoutError)):
        await asyncio.wait_for(
            engage_runtime(OWN, str(source), errand, config_dir=config, deadline_s=5.0),
            timeout=30,
        )
    assert seen == [str(destination)], "the fork is handed the recorded destination"


def test_a_handoff_whose_destination_vanished_starts_in_the_old_directory(
    tree: tuple[Path, Path, Path],
) -> None:
    """A handoff is DESIGNED to wait, so its destination can be gone by then.

    Substituting the dead destination forked the session into a directory that
    was not there and the boot settled the request ``committed``, which nothing
    rolls back (agent review round 1, MAJOR-1). The first repair REFUSED the
    engage, which kept the record but left a headless session nothing could
    start: every message and wake failed, and only the caller that tried was
    told. Now the publication is withdrawn and the session starts where it was;
    the request is ``queued`` again, for the runtime that boots to hold with
    ``destination_unavailable`` and announce (operator notice + the agent's
    journal). Nothing is committed toward the missing directory, and a directory
    that comes back is still honoured.
    """
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    destination.rmdir()
    # Every spelling a caller uses for "the session": its old directory, nothing,
    # or the destination it was promised.
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(source)
    withdrawn = cwd_move.read_move_intent(config, OWN)
    assert withdrawn is not None and withdrawn.stage == cwd_move.STAGE_QUEUED
    assert withdrawn.destination_cwd == str(destination), "the request itself is kept"
    assert withdrawn.blocked_reason == "", "the booted runtime records and announces the reason"
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(source)
    assert _engage_cwd_for_recorded_move(config, OWN, str(destination)) == str(
        destination
    ), "a caller that names a directory keeps it while the request is only queued"
    # The boot in the old directory settles nothing: not committed, not superseded.
    booted = cwd_move.reconcile_move(config, OWN, effective_cwd=str(source))
    assert booted is not None and booted.stage == cwd_move.STAGE_QUEUED
    # The directory comes back and the SAME request is honoured at the next
    # engage that has no opinion.
    destination.mkdir()
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(destination)
    again = cwd_move.read_move_intent(config, OWN)
    assert again is not None and again.stage == cwd_move.STAGE_HANDOFF
    assert again.request_id == withdrawn.request_id


class _BootedHost:
    """The slice of a session handle the boot's hold announcement touches.

    ``may_refresh``/``begin_retire`` are what make a host one that COULD act on a
    move (``_cwd_move_host_hold``); ``_session`` is where a handle without
    ``call_on_session`` is journalled, inline, by a caller already on its loop.
    """

    def __init__(self) -> None:
        self.journalled: list[str] = []
        self._session = self

    def may_refresh(self) -> str:
        return ""

    def begin_retire(self) -> bool:
        return True

    async def queue_notice(self, text: str, level: str = "info") -> None:
        return None

    async def journal_incident(self, raw: str, *, rendered: str = "", **_: Any) -> bool:
        self.journalled.append(rendered)
        return True


@pytest.mark.asyncio
async def test_a_withdrawn_handoff_is_said_once_and_honoured_when_the_directory_returns(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE WAKE ROUTE'S BOOT: told before the first turn, once, and nothing is lost.

    ``process.amain`` awaits ``hold_unreachable_cwd_move_at_boot`` before its
    inbox drain — the first thing in a runtime child that can open a turn — so
    the model's first request after a withdrawal carries the hold (agent review
    round 1, MAJOR-1; the real child is the e2e cell's job). What this pins is
    the rest of the contract around that call: every later wake boots the same
    way and must NOT say it again, and the request survives being held — the
    same ``request_id`` is published the moment its directory is back.
    """
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.session.runtime.server import hold_unreachable_cwd_move_at_boot
    from local_operator.tools.builtin import sessions_move_hold_sentence

    config, source, destination = tree
    monkeypatch.setenv(CONFIG_DIR_ENV, str(config))
    recorded = _handoff(config, source=source, destination=destination)
    destination.rmdir()
    host = _BootedHost()
    for wake in range(3):
        # Each wake resolves its directory first (the withdrawal), then boots.
        assert _engage_cwd_for_recorded_move(config, OWN, "") == str(source)
        assert await hold_unreachable_cwd_move_at_boot(host, OWN) is (wake == 0)
    sentence = sessions_move_hold_sentence("destination_unavailable", str(destination))
    assert host.journalled == [f"[session incident] {sentence}"], "one notice across three wakes"
    held = cwd_move.read_move_intent(config, OWN)
    assert held is not None and held.stage == cwd_move.STAGE_QUEUED
    assert held.blocked_reason == "destination_unavailable"
    assert held.request_id == recorded.request_id

    destination.mkdir()
    assert _engage_cwd_for_recorded_move(config, OWN, "") == str(destination.resolve())
    honoured = cwd_move.read_move_intent(config, OWN)
    assert honoured is not None and honoured.stage == cwd_move.STAGE_HANDOFF
    assert honoured.request_id == recorded.request_id, "the same request, not a new one"
    assert honoured.blocked_reason == "", "the hold ended with the condition"
    assert not await hold_unreachable_cwd_move_at_boot(host, OWN)
    assert len(host.journalled) == 1


def test_a_committed_move_whose_destination_vanished_still_refuses(
    tree: tuple[Path, Path, Path],
) -> None:
    """The session was OBSERVED living there, so no older directory is its own.

    Unlike an unobserved handoff there is nothing to withdraw: starting it in the
    recorded source would undo a move that succeeded. The caller is told, with
    the guidance intact through ``AttachedSession``'s re-wrap.
    """
    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    committed = cwd_move.reconcile_move(config, OWN, effective_cwd=str(destination))
    assert committed is not None and committed.stage == cwd_move.STAGE_COMMITTED
    destination.rmdir()
    with pytest.raises(RuntimeStartupError) as refused:
        _engage_cwd_for_recorded_move(config, OWN, str(source))
    assert "can no longer be entered" in str(refused.value)
    assert f"cd /existing/directory && lop exec --resume {OWN} 'continue'" in str(
        refused.value
    ), str(refused.value)
    assert refused.value.actionable, "the guidance must survive AttachedSession's re-wrap"
    fresh = cwd_move.read_move_intent(config, OWN)
    assert fresh is not None and fresh.stage == cwd_move.STAGE_COMMITTED
    destination.mkdir()
    assert _engage_cwd_for_recorded_move(config, OWN, str(source)) == str(destination)


def test_an_unreadable_record_refusal_is_actionable(tree: tuple[Path, Path, Path]) -> None:
    """MINOR-1: a bare ``RuntimeStartupError`` loses its guidance at the surface.

    ``AttachedSession`` re-raises a ``RuntimeStartupError`` as a plain
    ``ConnectionError`` unless it carries ``actionable``, and the generic sentence
    that replaces it tells nobody to delete or repair the file.
    """
    config, source, _destination = tree
    marker = cwd_move.marker_path(config, OWN)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{not json")
    with pytest.raises(RuntimeStartupError) as refused:
        _engage_cwd_for_recorded_move(config, OWN, str(source))
    assert refused.value.actionable and "delete that file" in refused.value.actionable
    assert str(marker) in refused.value.actionable


def test_every_spawn_path_shares_one_resolver(tree: tuple[Path, Path, Path]) -> None:
    """The property the whole fix rests on: ONE decision, several spawn sites.

    ``engage_runtime`` is not the only place a runtime is started — the mobile
    daemon's resume route and ``lop exec --resume`` start one too, and both call
    this function rather than re-deriving the rule. ``None`` for
    ``requested_cwd``/third-directory handling therefore holds for all three.
    """
    from local_operator.session.cwd_move import spawn_cwd_for_session

    config, source, destination = tree
    third = source.parent / "third"
    third.mkdir()
    # No record: the caller's directory, untouched.
    assert spawn_cwd_for_session(config, OWN, str(third)) == str(third)
    _handoff(config, source=source, destination=destination)
    # The record wins over a caller who names its source, or nothing.
    assert spawn_cwd_for_session(config, OWN, str(source)) == str(destination)
    assert spawn_cwd_for_session(config, OWN, "") == str(destination)
    # An explicit third directory still wins, and the record stays pending until a
    # boot settles it.
    assert spawn_cwd_for_session(config, OWN, str(third)) == str(third)
    pending = cwd_move.read_move_intent(config, OWN)
    assert pending is not None and pending.stage == cwd_move.STAGE_HANDOFF


@pytest.mark.parametrize("route", ["local", "host"])
@pytest.mark.parametrize("choice", ["omitted", "home", "third"])
def test_spawn_boundary_resolves_every_producer_but_keeps_explicit_choices(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, route: str, choice: str
) -> None:
    """No producer owns policy; both actual fork routes see the same decision."""
    from local_operator.session.runtime import session_host

    config, source, destination = tree
    _handoff(config, source=source, destination=destination)
    third = source.parent / "third"
    third.mkdir()
    requested = {"omitted": "", "home": str(Path.home()), "third": str(third)}[choice]
    expected = str(destination) if choice == "omitted" else requested
    seen: list[str] = []

    def fork(session_id: str, cwd: str, **kwargs: Any) -> Any:
        seen.append(cwd)
        return object()

    monkeypatch.setattr(session_host, "spawn_authority", lambda: route)
    monkeypatch.setattr(launch, "_spawn_runtime_local", fork)
    monkeypatch.setattr(launch, "_spawn_runtime_hosted", fork)
    launch._spawn_runtime(OWN, requested, defer_materialise=False, config_dir=config)
    assert seen == [expected]
    settled = cwd_move.reconcile_move(config, OWN, effective_cwd=expected)
    assert settled is not None
    assert settled.stage == ("committed" if choice == "omitted" else "superseded")
