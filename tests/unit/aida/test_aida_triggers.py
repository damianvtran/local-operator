"""The trigger consume protocol: one row per record, settled only after persist.

THE CONTRACT UNDER TEST (design §3.2): the engine is the ONE writer of her
schedule list, so a pending trigger record is consumed HERE — re-verified
against the authoritative staleness rule, armed as at most ONE
``aida-trigger-*`` row, and settled only after the caller's persist lands. The
tests drive the same seams production does (``reconcile`` over an in-memory
list, ``consume_triggers`` over a fabricated record, the session's
settle-after-persist hook over a stub transcript) rather than private helpers.

Fail-proof notes: the idempotence test re-consumes with the row PRESENT (a
version that re-armed unconditionally would show two rows); the settle test
checks the record file, so a version that deleted the record up front would
fail it; the class-hold test flips the same input the active test arms from.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.aida import proactive
from local_operator.harness.wake_types import WakeSchedule
from local_operator.wakes import store as wake_store
from local_operator.wakes import triggers
from tests.unit.aida.conftest import write_config

SESSION_ID = "aida00000001"
NOW_MS = int(time.time() * 1000)


def _root_with_row(root: Path, *, stale: bool = True) -> Path:
    """An isolated root: her state, her session, and one project row."""
    session_dir = root / "sessions" / SESSION_ID
    session_dir.mkdir(parents=True)
    (session_dir / "transcript.jsonl").write_text("")
    (session_dir / "attachment.json").write_text(
        json.dumps({"team": "", "agent": "aida", "goal": ""})
    )
    (root / "aida").mkdir(exist_ok=True)
    (root / "aida" / "state.json").write_text(
        json.dumps({"schema_version": 1, "session_id": SESSION_ID})
    )
    stamp = time.time() - (6 * 3600 if stale else 60)
    (root / "projects").mkdir(exist_ok=True)
    (root / "projects" / "atlas.json").write_text(
        json.dumps(
            {
                "id": "atlas",
                "name": "atlas-migration",
                "title": "Atlas migration",
                "status": "active",
                "progress": "did a thing",
                "progress_updated_at": stamp,
                "sessions": [],
            }
        )
    )
    return root


def _record(
    root: Path, instances: list[dict[str, Any]], *, updated_at: int | None = None
) -> dict[str, Any]:
    payload = {
        "schema_version": 1,
        "target": SESSION_ID,
        "noted_at_ms": NOW_MS,
        "updated_at_ms": NOW_MS if updated_at is None else updated_at,
        "next_attempt_ms": 0,
        "attempts": 0,
        "instances": instances,
    }
    path = triggers.pending_path(root, SESSION_ID)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload


def _instance_entry(key: str = "atlas") -> dict[str, Any]:
    return {
        "source": "project_staleness",
        "key": key,
        "fingerprint": [key, "active", int(time.time()) - 6 * 3600],
        "age_s": 21600,
        "payload": {
            "display_name": "Atlas migration",
            "status": "active",
            "progress_age_s": 21600,
            "sessions": [],
        },
    }


# -- consume ---------------------------------------------------------------------


def test_consume_arms_exactly_one_row_and_re_consume_is_idempotent(
    isolated_root: Path,
) -> None:
    root = _root_with_row(isolated_root)
    record = _record(root, [_instance_entry()])

    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.changed is True
    assert len(out.schedules) == 1
    row = out.schedules[0]
    assert row.id == triggers.trigger_row_id(record["instances"])
    assert row.id.startswith("aida-trigger-")
    assert row.next_due_at == NOW_MS
    assert row.every_ms is None
    assert "Atlas migration" in row.message
    assert out.settle is not None and out.settle[0] == SESSION_ID

    # Re-consume with the row present: NO second row; skip-and-settle token.
    again = proactive.consume_triggers(
        list(out.schedules), config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS + 1
    )
    assert again.changed is False
    assert len(again.schedules) == 1
    assert again.settle is not None


def test_a_refresh_between_record_and_consume_drops_the_instance(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    _record(root, [_instance_entry()])
    # The refresh lands after the record was written.
    row = json.loads((root / "projects" / "atlas.json").read_text())
    row["progress_updated_at"] = time.time()
    (root / "projects" / "atlas.json").write_text(json.dumps(row))

    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.changed is False
    assert out.schedules == []
    assert out.settle is not None  # the record settles even though nothing armed
    assert triggers.read_pending_record(root, SESSION_ID) is not None  # not yet — caller settles


def test_a_missing_project_row_drops_the_instance(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    _record(root, [_instance_entry(key="ghost")])
    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.changed is False and out.settle is not None


def test_an_unknown_source_is_left_alone(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    entry = _instance_entry()
    entry["source"] = "some_future_source"
    _record(root, [entry])
    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.changed is False
    assert out.settle is not None and out.settle[1] == ()  # nothing verified ⇒ nothing settled


def test_the_cap_skips_with_a_note_and_does_not_settle(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    _record(root, [_instance_entry()])
    full = [
        WakeSchedule(id=f"w{i}", message="m", next_due_at=NOW_MS, created_at=NOW_MS)
        for i in range(16)
    ]
    out = proactive.consume_triggers(full, config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.changed is False
    assert len(out.schedules) == 16
    assert out.notes and "full" in out.notes[0]
    assert out.settle is None
    assert triggers.read_pending_record(root, SESSION_ID) is not None


# -- reconcile integration -------------------------------------------------------


def test_reconcile_appends_the_row_and_returns_the_settle_token(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    entry = _instance_entry()
    _record(root, [entry])

    result = proactive.reconcile([], config_dir=root, session_id=SESSION_ID, class_reactive=False)
    assert result.changed is True
    # The cadence/greeting rows arm in the same pass; the check-in must be
    # among them, with the deterministic id.
    assert triggers.trigger_row_id([entry]) in [row.id for row in result.schedules]
    assert result.settle is not None


def test_reconcile_on_a_hold_leaves_the_record(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    _record(root, [_instance_entry()])

    result = proactive.reconcile([], config_dir=root, session_id=SESSION_ID, class_reactive=True)
    assert result.changed is False
    assert result.settle is None
    assert triggers.read_pending_record(root, SESSION_ID) is not None

    write_config(root, {"aida": {"cadence": {"paused": True}}})
    result = proactive.reconcile([], config_dir=root, session_id=SESSION_ID, class_reactive=False)
    assert result.changed is False
    assert triggers.read_pending_record(root, SESSION_ID) is not None


def test_consume_skips_while_the_master_switch_is_off(isolated_root: Path) -> None:
    """Round 1 (R2): the master switch was creation-only — a record pending
    when it flipped still armed a row and fired a real check-in.

    ``consume_triggers`` now asks the same gate the pass and the supervisor
    use; the record is LEFT (nothing settles), so a re-enable inside its TTL
    reconsiders it and the TTL drops it otherwise.
    """
    root = _root_with_row(isolated_root)
    _record(root, [_instance_entry()])
    settings = root / "wakes" / "triggers" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        json.dumps({"schema_version": 1, "values": {"wakes.triggers.enabled": False}})
    )

    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.schedules == []
    assert out.settle is None
    assert triggers.read_pending_record(root, SESSION_ID) is not None

    settings.write_text(
        json.dumps({"schema_version": 1, "values": {"wakes.triggers.enabled": True}})
    )
    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert len(out.schedules) == 1
    assert out.schedules[0].id.startswith("aida-trigger-")
    assert out.settle is not None


# -- settle and the session seams -------------------------------------------------


def test_settle_triggers_is_compare_and_delete(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    record = _record(root, [_instance_entry()])

    assert (
        proactive.settle_triggers(
            root,
            SESSION_ID,
            (SESSION_ID, (("project_staleness", "atlas"),), record["updated_at_ms"] - 1),
        )
        is False
    )
    assert triggers.read_pending_record(root, SESSION_ID) is not None
    assert (
        proactive.settle_triggers(
            root,
            SESSION_ID,
            (SESSION_ID, (("project_staleness", "atlas"),), record["updated_at_ms"]),
        )
        is True
    )
    assert triggers.read_pending_record(root, SESSION_ID) is None
    # A token for another target is refused.
    assert proactive.settle_triggers(root, SESSION_ID, ("someone-else", (("s", "k"),), 0)) is False


@pytest.mark.asyncio
async def test_the_session_settle_hook_journals_then_deletes(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    record = _record(root, [_instance_entry()])

    class _Transcript:
        def __init__(self) -> None:
            self.entries: list[tuple[str, dict[str, Any]]] = []

        async def append_custom(
            self, kind: str, payload: dict[str, Any], *, preserve_mtime: bool = False
        ) -> None:
            self.entries.append((kind, payload))

    class _Stub:
        _session_id = SESSION_ID
        _aida_duty = True
        _aida_pending_trigger_settle: tuple[str, tuple[tuple[str, str], ...], int] | None = (
            SESSION_ID,
            (("project_staleness", "atlas"),),
            record["updated_at_ms"],
        )

        def __init__(self) -> None:
            self._transcript = _Transcript()

    stub = _Stub()
    from local_operator.session.session import Session

    # The unbound method is exercised against the stub on purpose (it only
    # needs ``_transcript``, ``_session_id`` and the stash), so the cast is
    # the honest spelling: this is not a real Session.
    await Session._aida_settle_triggers_after_persist(cast("Any", stub))

    kind, payload = stub._transcript.entries[0]
    assert kind == proactive.TRIGGER_CUSTOM_ENTRY_TYPE
    assert payload["target"] == SESSION_ID
    assert payload["instances"] == [["project_staleness", "atlas"]]
    assert stub._aida_pending_trigger_settle is None
    assert triggers.read_pending_record(root, SESSION_ID) is None


def test_has_pending_triggers_is_a_stat(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    assert proactive.has_pending_triggers(root, SESSION_ID) is False
    _record(root, [_instance_entry()])
    assert proactive.has_pending_triggers(root, SESSION_ID) is True


# -- message and label ------------------------------------------------------------


def test_the_message_summarises_overflow_and_clips_user_text() -> None:
    instances = [
        _instance_entry(),
        {
            **_instance_entry(key="billing"),
            "payload": {**_instance_entry()["payload"], "display_name": "x" * 500},
        },
    ]
    message = proactive.compose_trigger_message(instances, overflow=3)
    assert "and 3 more stale project(s)." in message
    assert "x" * 400 not in message  # clipped, never the raw field
    assert "session verify and record closure" in message
    assert "live ownership, policy, review/CI and holds" in message
    assert "do not update the records yourself" in message


def test_the_trigger_row_gets_a_readable_label() -> None:
    label = proactive.wake_display_label("aida-trigger-1234abcd")
    assert "1234abcd" not in label
    assert "check-in" in label


# -- helpers the design pins ------------------------------------------------------


def test_consume_never_touches_a_missing_record(isolated_root: Path) -> None:
    root = _root_with_row(isolated_root)
    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    assert out.changed is False and out.settle is None and out.schedules == []
    assert wake_store.read_entry(root, SESSION_ID) is None  # nothing engaged, nothing written


def test_trigger_project_still_stale_respects_refresh_and_created_at_grace(
    isolated_root: Path,
) -> None:
    """Authoritative consume re-check mirrors project_staleness._is_stale."""
    root = _root_with_row(isolated_root)
    now = time.time()
    (root / "projects" / "refreshed.json").write_text(
        json.dumps(
            {
                "id": "refreshed",
                "name": "refreshed-proj",
                "status": "active",
                "progress": "waiting on review",
                "progress_updated_at": now - 10 * 3600,
                "progress_refreshed_at": now - 30 * 60,
                "created_at": now - 20 * 3600,
                "sessions": [],
            }
        )
    )
    (root / "projects" / "newempty.json").write_text(
        json.dumps(
            {
                "id": "newempty",
                "name": "new-empty",
                "status": "planning",
                "progress": "",
                "progress_updated_at": None,
                "created_at": now - 120,
                "sessions": [],
            }
        )
    )
    (root / "projects" / "oldempty.json").write_text(
        json.dumps(
            {
                "id": "oldempty",
                "name": "old-empty",
                "status": "planning",
                "progress": "",
                "progress_updated_at": None,
                "created_at": now - 5 * 3600,
                "sessions": [],
            }
        )
    )

    assert proactive._trigger_project_still_stale(root, "refreshed") is False
    assert proactive._trigger_project_still_stale(root, "newempty") is False
    assert proactive._trigger_project_still_stale(root, "oldempty") is True


def test_compose_trigger_message_renders_enriched_fields_and_legacy_fallback() -> None:
    """Enriched triage payloads render compactly; legacy payloads degrade cleanly."""
    enriched = {
        "source": "project_staleness",
        "key": "atlas",
        "fingerprint": ["atlas", "validation", 1],
        "age_s": 21600,
        "payload": {
            "name": "atlas-migration",
            "display_name": "Atlas migration",
            "status": "validation",
            "progress_age_s": 21600,
            "milestones_done": 3,
            "milestones_total": 3,
            "progress_snippet": "2026-11-30: PR merged and shipped in v0.113.33",
            "refreshed_age_s": 18000,
            "sessions": [
                {"id": "ab12cd34ef56", "live": "live", "busy": True, "last_activity_age_s": 120},
                {"id": "deadbeef0001", "live": "wedged", "last_activity_age_s": None},
            ],
        },
    }
    legacy = _instance_entry(key="legacy-id")
    message = proactive.compose_trigger_message([enriched, legacy])

    assert "atlas-migration (Atlas migration)" in message
    assert "M 3/3" in message
    assert "PR merged and shipped in v0.113.33" in message
    assert "refreshed 5h" in message
    assert "ab12cd34ef56 (live, busy, idle 2m)" in message
    assert "deadbeef0001 (wedged)" in message
    assert "legacy-id" in message
    assert "session verify and record closure" in message
    assert "live ownership, policy, review/CI and holds" in message
    assert "do not update the records yourself" in message
    assert "without expanding scope" in message
    assert "Actively unblock" in message


@pytest.mark.asyncio
async def test_tick_aida_triggers_drains_live_idle_and_latches_declined_file(
    isolated_root: Path,
) -> None:
    """Real ``is_busy`` + ``_background_tasks``: no self-deadlock, idle drains, paused latches."""
    import asyncio
    from collections import deque

    from local_operator.session.runtime.serving import ServingSessionHandle

    root = _root_with_row(isolated_root)
    loop = asyncio.get_running_loop()

    class _FakeSession:
        def __init__(
            self,
            *,
            aida_duty: bool,
            settle_on_reconcile: bool,
            streaming: bool = False,
            reconcile_returns: list[bool] | None = None,
        ) -> None:
            self._aida_duty = aida_duty
            self._config_dir = root
            self.session_id = SESSION_ID
            self._settle = settle_on_reconcile
            self.is_streaming = streaming
            self._compacting = False
            self._holding_job_results = 0
            self._turn_lock = asyncio.Lock()
            self._parked_wakes: list[Any] = []
            self.jobs = None
            self._returns = list(reconcile_returns or [])
            self.calls = 0

        def running_subagents(self) -> int:
            return 0

        async def _aida_reconcile_now(self) -> bool:
            self.calls += 1
            if self._returns:
                ok = self._returns.pop(0)
                if not ok:
                    return False
            if self._settle:
                triggers.pending_path(root, SESSION_ID).unlink(missing_ok=True)
            return True

    def _make_real_handle(
        session: _FakeSession, *, disposing: bool = False
    ) -> ServingSessionHandle:
        handle = object.__new__(ServingSessionHandle)
        handle._session = cast("Any", session)
        handle._loop = loop
        handle._config_dir = root
        handle._disposing = disposing
        handle._goal_loop = None
        handle._mcp_grant_tasks = set()
        handle._mcp_reload_tasks = set()
        handle._prompt_queue = deque()
        handle._prompt_drain_task = None
        handle._pending_futures = {}
        handle._background_tasks = set()
        handle._aida_trigger_drain_queued = False
        handle._aida_trigger_seen_stat = None
        return handle

    # 1. Non-Aida session: zero I/O, never calls reconcile.
    _record(root, [_instance_entry()])
    non_aida = _FakeSession(aida_duty=False, settle_on_reconcile=True)
    _make_real_handle(non_aida).tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert non_aida.calls == 0

    # 2. Busy Aida session (real is_busy via streaming OR another background task): skips.
    busy_aida = _FakeSession(aida_duty=True, settle_on_reconcile=True, streaming=True)
    _make_real_handle(busy_aida).tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert busy_aida.calls == 0

    bg_blocker = asyncio.Event()
    other_task = asyncio.create_task(bg_blocker.wait())
    try:
        bg_aida = _FakeSession(aida_duty=True, settle_on_reconcile=True)
        bg_handle = _make_real_handle(bg_aida)
        bg_handle._background_tasks.add(other_task)
        bg_handle.tick_aida_triggers()
        await asyncio.sleep(0.05)
        assert bg_aida.calls == 0
    finally:
        bg_blocker.set()
        await other_task

    # 3. Disposing Aida handle: skips without running reconcile.
    disposing_aida = _FakeSession(aida_duty=True, settle_on_reconcile=True)
    _make_real_handle(disposing_aida, disposing=True).tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert disposing_aida.calls == 0

    # 4. Live-idle Aida session with paused/declined file (stays on disk):
    # uses REAL is_busy + _background_tasks without self-deadlock, drains ONCE,
    # and latches stat_key so repeated beats do not loop.
    declined_aida = _FakeSession(aida_duty=True, settle_on_reconcile=False)
    declined_handle = _make_real_handle(declined_aida)
    declined_handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert declined_aida.calls == 1
    assert declined_handle._aida_trigger_seen_stat is not None
    assert declined_handle._aida_trigger_drain_queued is False

    declined_handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert declined_aida.calls == 1  # latched!

    # A new merge replaces the pending file (new size/mtime) -> unlatches and drains.
    _record(root, [_instance_entry(), _instance_entry(key="beta")], updated_at=NOW_MS + 1000)
    declined_handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert declined_aida.calls == 2

    # 5. Transient reconcile failure (returns False) leaves stat unlatched for retry.
    flaky_aida = _FakeSession(
        aida_duty=True, settle_on_reconcile=True, reconcile_returns=[False, True]
    )
    flaky_handle = _make_real_handle(flaky_aida)
    flaky_handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert flaky_aida.calls == 1
    assert flaky_handle._aida_trigger_seen_stat is None
    assert triggers.pending_path(root, SESSION_ID).exists()

    # Next heartbeat retries and settles the record cleanly.
    flaky_handle.tick_aida_triggers()
    await asyncio.sleep(0.05)
    assert flaky_aida.calls == 2
    assert flaky_handle._aida_trigger_seen_stat is None
    assert not triggers.pending_path(root, SESSION_ID).exists()


@pytest.mark.asyncio
async def test_aida_reconcile_now_returns_false_on_persist_failure_and_true_on_success(
    isolated_root: Path,
) -> None:
    """``Session._aida_reconcile_now`` reports False on persist failure so heartbeat retries."""
    from local_operator.session.session import Session

    class _WakeStub:
        def __init__(self) -> None:
            self.schedules: list[WakeSchedule] = []

    class _SessionStub:
        def __init__(self, *, fail_persist: bool) -> None:
            self._aida_duty = False
            self._wake = _WakeStub()
            self._fail_persist = fail_persist
            self._settled = False

        async def _aida_reconcile_rows(self, schedules: list[WakeSchedule]) -> list[WakeSchedule]:
            return [WakeSchedule(id="aida-trigger-1", message="m", next_due_at=1, created_at=1)]

        async def set_wake_schedules(self, schedules: list[WakeSchedule]) -> None:
            if self._fail_persist:
                raise OSError("disk full")
            self._wake.schedules = list(schedules)

        async def _aida_settle_triggers_after_persist(self) -> None:
            self._settled = True

    failing = _SessionStub(fail_persist=True)
    assert await Session._aida_reconcile_now(cast("Any", failing)) is False

    succeeding = _SessionStub(fail_persist=False)
    assert await Session._aida_reconcile_now(cast("Any", succeeding)) is True


@pytest.mark.parametrize("project_id", ["1234abcd56784aef8b90123456789abc", "a" * 128])
def test_trigger_guidance_preserves_exact_project_id(isolated_root: Path, project_id: str) -> None:
    from local_operator.variables import VariableStore

    root = _root_with_row(isolated_root)
    done_id = "9876dcba43214fed9abc56789012abcd"
    entries = []
    # A pending namesake may have finished before the actual check-in arms.
    for key, status in ((project_id, "validation"), (done_id, "done")):
        entry = _instance_entry(key=key)
        entry["payload"].update(name="staging-sync-pipeline", status="validation")
        entries.append(entry)
        row = {
            "id": key,
            "name": "staging-sync-pipeline",
            "status": status,
            "progress_updated_at": 1,
            "progress": "Waiting",
        }
        (root / "projects" / f"{key}.json").write_text(json.dumps(row))
    _record(root, entries)
    out = proactive.consume_triggers([], config_dir=root, session_id=SESSION_ID, now_ms=NOW_MS)
    (armed,) = out.schedules
    assert project_id in VariableStore(cwd=str(root)).redact(armed.message)
    assert done_id not in armed.message
    assert "staging-sync-pipeline" in armed.message and "status validation" in armed.message
    assert "exact project id" in armed.message and "name=" in armed.message
    assert "do not update the records yourself" in armed.message
