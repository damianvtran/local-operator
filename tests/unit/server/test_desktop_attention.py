"""Desktop read receipts: a cold durable path that never admits or binds.

The desktop control surface reaches sessions through `DesktopSessionBridge`,
which acquires a `AttachedSession` and can START an owner. A read receipt must
not do any of that: the user is looking at a conversation that already ended,
frequently with no owner alive at all, and marking it read is not a reason to
spawn a process. These tests pin that separation plus the ordering rules the
shared receipt clock depends on.
"""

import asyncio
import contextlib
import os
import sqlite3
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.server.routes import capabilities, desktop_sessions
from local_operator.server.utils.desktop_sessions import (
    DesktopSessionBridge,
    DesktopSessions,
)
from local_operator.session.attention import AttentionStore

# A 12-character id in exactly the shape a session id has, but uppercase.
#
# Written out as a literal rather than derived from a live id with ``.upper()``,
# and that is a fix rather than a style choice: ids are ``uuid4().hex[:12]``, so
# roughly one draw in ``(16/10)**12`` (~282) contains no letter at all, and
# ``.upper()`` of such an id is that id unchanged -- a perfectly VALID session.
# The arms below then demand a rejection for a real conversation (and a 422 for
# a real batch item), so they redden a shard at a rate rare enough to pass review
# and recur in CI. Uppercase hex cannot be a generated id (``.hex`` only ever
# emits lowercase), so this id is refused for its CASE on every draw, which is
# the arm under test.
UPPERCASE_SESSION_ID = "ABCDEF012345"

#: Upper bound on an awaited event, never a budget to sleep through (the same
#: guard ``test_desktop_read_without_owner`` uses).
DEADLOCK_GUARD_S = 20.0


def _publish(root, session_id: str, anchor: str, kind: str = "complete") -> str:
    token = str(uuid.uuid4())
    AttentionStore(root / "attention.db").publish(f"session/{session_id}", token, anchor, kind)
    return token


async def _attention_settled(bridge: DesktopSessionBridge) -> None:
    """Wait for the bridge's attention read to land, on the event, not the clock.

    ``snapshot`` does not pace its attention read past ``ATTENTION_SNAPSHOT_WAIT_S``
    (B-F6): the read that produces the receipt state is the shared refresh task
    (``bridge.attention_refresh``), so a test that asserts that state waits for
    the task rather than sleeping through its own guess.
    """
    deadline = time.monotonic() + DEADLOCK_GUARD_S
    while time.monotonic() < deadline:
        task = bridge.attention_refresh
        if task is None:
            return
        if task.done():
            if not task.cancelled() and task.exception() is not None:
                raise AssertionError("the attention read failed") from task.exception()
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the attention read never settled")


@pytest.mark.asyncio
async def test_a_read_receipt_never_acquires_a_session_or_starts_an_owner(tmp_path, monkeypatch):
    """The cold path is the point: no bridge, no attach, no spawn.

    `DesktopSessions.session()` is the only other way in, and it constructs a
    `AttachedSession` that will start an owner for a cold session. Reading is not
    an admission, so this route must not reach it -- an exploding `session()`
    is how that stays true if someone later "simplifies" the implementation.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")

    def forbidden(*args, **kwargs):
        raise AssertionError("a read receipt must not acquire a session bridge")

    monkeypatch.setattr(DesktopSessions, "session", forbidden)
    state = await pool.acknowledge_attention(sid, token)
    assert state["unseen"] is False and state["revision"] == [1, 1]
    assert not (tmp_path / "sessions" / sid / ".session.pid").exists()
    assert not pool.bridges


@pytest.mark.asyncio
async def test_only_a_real_user_session_in_this_root_can_be_acknowledged(tmp_path):
    """Identity is validated the same way the bridge validates it.

    A path from the caller, a traversal, or another root's session id must be
    a 404 rather than a receipt written against a fabricated conversation.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")
    for bogus in ("../../etc", "not-hex", "a" * 12, UPPERCASE_SESSION_ID, ""):
        with pytest.raises(KeyError):
            await pool.acknowledge_attention(bogus, token)
    # A valid-shaped id that is not a session on disk is equally unknown.
    with pytest.raises(KeyError):
        await pool.acknowledge_attention("0123456789ab", token)
    # Unchanged by every rejection above.
    assert AttentionStore(tmp_path / "attention.db").state(f"session/{sid}")["unseen"]
    assert (await pool.acknowledge_attention(sid, token))["unseen"] is False


@pytest.mark.asyncio
async def test_a_delayed_receipt_for_an_older_completion_never_clears_a_newer_one(tmp_path):
    """A slow client acknowledging A must not mark B read.

    The renderer captures the token with the anchor it actually saw, so a receipt
    that arrives after the next turn finished is addressed to the OLD outcome.
    Two wrong answers are available and both are refused here: advancing to "now"
    (which would silently swallow an unread result -- the exact failure the
    mobile bodyless `/seen` had before this contract existed) and answering 200
    for a receipt that cannot make the conversation read, which is what stranded
    the operator's checkmark (both shipped clients latch on a resolved call).
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    first = _publish(tmp_path, sid, "result-1")
    second = _publish(tmp_path, sid, "result-2")

    # The refusal TYPE is read by name rather than imported: the name is what
    # the surfaces key on (`detail.code` / the mobile `code`), and a name check
    # keeps this module importable against a pre-fix tree, so the assertion that
    # fails there is about BEHAVIOUR (no refusal, or a moved receipt) rather
    # than about a symbol having been added.
    with pytest.raises(ValueError) as refused:
        await pool.acknowledge_attention(sid, first)
    assert type(refused.value).__name__ == "SupersededCompletionToken", refused.value
    untouched = AttentionStore(tmp_path / "attention.db").state(f"session/{sid}")
    assert untouched["unseen"] is True and untouched["revision"] == [2, 0]

    caught_up = await pool.acknowledge_attention(sid, second)
    assert caught_up["unseen"] is False and caught_up["revision"] == [2, 2]

    # Reordered duplicate delivery of the old receipt converges, never regresses.
    assert (await pool.acknowledge_attention(sid, first))["unseen"] is False


@pytest.mark.asyncio
async def test_the_route_refuses_a_superseded_token_with_a_machine_code(tmp_path, monkeypatch):
    """The wire answer a client has to be able to act on, over the REAL route.

    A 200 whose body said `unseen: true` was the defect the operator reported:
    both shipped clients treat a resolved `sessions.seen` as "read" and stop
    retrying, so the one completion they were looking at stayed unseen forever.
    The refusal is therefore a 409 carrying the machine code they need to take
    the re-arm path instead of backing off as if the store had failed.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "synthetic-desktop-token")
    app = FastAPI()
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    sid = await pool.create(str(tmp_path))
    stale = _publish(tmp_path, sid, "result-1")
    current = _publish(tmp_path, sid, "result-2")
    store = AttentionStore(tmp_path / "attention.db")

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer synthetic-desktop-token"},
    ) as client:
        route = f"/v1/desktop/sessions/{sid}/seen"
        refused = await client.post(route, json={"completion_token": stale})
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "superseded_completion_token"
        assert "current token" in refused.json()["detail"]["text"]
        assert store.state(f"session/{sid}")["unseen"] is True

        read = await client.post(route, json={"completion_token": current})
        assert read.status_code == 200
        assert read.json()["result"]["unseen"] is False
        assert store.state(f"session/{sid}")["unseen"] is False

        # And the two refusals stay distinguishable by TYPE on the class a
        # caller catches, not only by the code on the wire.
        unknown = await client.post(route, json={"completion_token": str(uuid.uuid4())})
        assert unknown.status_code == 409
        assert unknown.json()["detail"] == "unknown completion token"


@pytest.mark.asyncio
async def test_a_late_publication_supersedes_the_token_a_client_already_holds(
    tmp_path, monkeypatch
):
    """The completion the ladder lands is LATE, and that is what makes a held token stale.

    A client renders a conversation, reads it, and holds that receipt. The session
    then finishes a turn whose publish lost to a busy store and the in-process
    republish ladder lands it seconds later -- a NEW sequence for the same
    conversation, published after the client rendered. The held receipt must
    therefore be refused with the 409 the client re-arms from, and NOT answered
    200: both shipped clients latch on a resolved `seen`, so a silent success here
    is exactly how the operator's checkmark stayed cleared over an unread result.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "synthetic-desktop-token")
    app = FastAPI()
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    sid = await pool.create(str(tmp_path))
    store = AttentionStore(tmp_path / "attention.db")

    held = _publish(tmp_path, sid, "result-1")
    assert (await pool.acknowledge_attention(sid, held))["unseen"] is False
    # The ladder's publication, which lands after the client rendered and read.
    late = _publish(tmp_path, sid, "result-2")
    assert store.state(f"session/{sid}")["unseen"] is True

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {os.environ['LOCAL_OPERATOR_DESKTOP_TOKEN']}"},
    ) as client:
        route = f"/v1/desktop/sessions/{sid}/seen"
        refused = await client.post(route, json={"completion_token": held})
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "superseded_completion_token"
        assert store.state(f"session/{sid}")["unseen"] is True, "a refusal marks nothing read"

        caught_up = await client.post(route, json={"completion_token": late})
        assert caught_up.status_code == 200
        assert caught_up.json()["result"]["unseen"] is False
        assert store.state(f"session/{sid}")["unseen"] is False


@pytest.mark.asyncio
async def test_an_unknown_or_foreign_token_is_refused_without_touching_state(tmp_path):
    """Tokens are membership-checked against THIS conversation.

    Rejecting a well-formed token that belongs to another session matters more
    than rejecting garbage: the ids are uniform, so a mixed-up client would
    otherwise clear a conversation the user never opened.
    """
    pool = DesktopSessions(tmp_path)
    mine = await pool.create(str(tmp_path))
    other = tmp_path / "other"
    other.mkdir()
    theirs = await pool.create(str(other))
    foreign = _publish(tmp_path, theirs, "their-result")
    _publish(tmp_path, mine, "my-result")

    for bad in (foreign, str(uuid.uuid4()), "not-a-uuid"):
        with pytest.raises(ValueError):
            await pool.acknowledge_attention(mine, bad)
    store = AttentionStore(tmp_path / "attention.db")
    assert store.state(f"session/{mine}")["unseen"]
    assert store.state(f"session/{theirs}")["unseen"]


@pytest.mark.asyncio
async def test_the_session_list_reports_durable_receipts_without_an_owner(tmp_path):
    """Unread state is a cold read, one connection for the whole list.

    The list is painted before any conversation is opened, so it cannot depend
    on a live owner or a per-row database connection.
    """
    pool = DesktopSessions(tmp_path)
    read = await pool.create(str(tmp_path))
    unread = await pool.create(str(tmp_path))
    token = _publish(tmp_path, read, "seen-result")
    _publish(tmp_path, unread, "unseen-result")
    await pool.acknowledge_attention(read, token)

    rows = {row["id"]: row["attention"] for row in (await pool.list(50)).rows}
    assert rows[read]["unseen"] is False and rows[read]["revision"] == [1, 1]
    assert rows[unread]["unseen"] is True
    assert rows[unread]["conversation_id"] == f"session/{unread}"
    # A session that never completed a turn is present and simply has nothing.
    quiet = await pool.create(str(tmp_path))
    assert (await pool.list(50)).rows[0]["id"] is not None
    assert {row["id"]: row["attention"] for row in (await pool.list(50)).rows}[quiet][
        "completion_token"
    ] is None


@pytest.mark.asyncio
async def test_concurrent_receipts_and_publications_converge(tmp_path):
    """Independent processes write this store; the API must not serialize it.

    Interleaving a burst of acknowledgements with a new publication has exactly
    two correct outcomes per acknowledgement -- read through the token it named,
    or refused because a newer completion is already current -- and one outcome
    that is never correct: accepted while the conversation reads as unread.
    Neither may lose the newer completion or report a receipt ahead of what was
    acknowledged.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")

    async def publish_later():
        await asyncio.sleep(0.01)
        return await asyncio.to_thread(_publish, tmp_path, sid, "result-2")

    async def acknowledge_once():
        try:
            return await pool.acknowledge_attention(sid, token)
        except ValueError as refused:
            assert type(refused).__name__ == "SupersededCompletionToken", refused
            return None

    receipts, second = await asyncio.gather(
        asyncio.gather(*[acknowledge_once() for _ in range(8)]), publish_later()
    )
    store = AttentionStore(tmp_path / "attention.db")
    final = store.state(f"session/{sid}")
    published, acknowledged = final["revision"]
    assert published == 2 and acknowledged == 1
    assert final["unseen"] is True and final["anchor_id"] == "result-2"
    accepted = [state for state in receipts if state is not None]
    assert accepted, "every acknowledgement was refused; the race did not run"
    for state in accepted:
        # An accepted receipt belongs to the token it named: the watermark reads
        # 1, and the state names `result-1` as the completion it is about. An
        # acknowledgement that ran before the publication was therefore HONEST
        # when it answered -- the newer completion simply landed after it, which
        # is the whole reason the clients must read the returned state rather
        # than the fact that the call resolved.
        assert state["revision"][1] == 1 and state["completion_token"] == token
    # The newer completion's own receipt is the one that closes it.
    assert store.acknowledge(f"session/{sid}", second)["unseen"] is False


def _hold_write_lock(root):
    """Hold the store's write lock from a second connection.

    REAL contention rather than a simulated error, and deterministic *because*
    the lock is held for the whole attempt: the store's own busy timeout expires
    against this holder and raises ``SQLITE_BUSY``, which the shared classifier
    answers with the retryable 503. Nothing races here -- the outcome is fixed
    by the fact that this connection never lets go until the caller does.
    """
    conn = sqlite3.connect(root / "attention.db", timeout=5)
    conn.execute("BEGIN IMMEDIATE")
    return conn


def _break_store(root) -> None:
    """Drop the table a read needs, leaving a file that still opens.

    The UNCLASSIFIED store failure: an error the classifier cannot name as
    contention, a full disk or a missing file, so it takes the deliberate
    default -- 500 ``store_unavailable``, "retrying will not help". Contention
    is exercised for real by :func:`_hold_write_lock` instead.
    """
    import sqlite3 as _sqlite3

    with contextlib.closing(_sqlite3.connect(root / "attention.db")) as conn:
        conn.execute("DROP TABLE completions")
        conn.commit()


class _RevisionProbe:
    """Records every REAL ``AttentionStore.revision`` outcome the poller sees.

    A recording shim around the real method, never a replacement: the store, the
    SQLite file and the poller are all real, so the failures below are SQLite's
    own. It exists so the tests wait on EVENTS ("a read failed", "two reads
    succeeded") instead of sleeping through a guess about the 1 s poll cadence --
    the old 2.5 s wait plus a manual ``attention_poll_key = None`` is what let a
    first refresh still in flight race the reset.
    """

    def __init__(self, monkeypatch) -> None:
        self.ok: list[tuple[int, int, int]] = []
        self.failed: list[BaseException] = []
        original = AttentionStore.revision

        def recording(store: AttentionStore) -> tuple[int, int, int]:
            try:
                value = original(store)
            except BaseException as error:  # noqa: BLE001 -- recorded, then re-raised
                self.failed.append(error)
                raise
            self.ok.append(value)
            return value

        monkeypatch.setattr(AttentionStore, "revision", recording)


async def _wait_for(predicate, what: str) -> None:
    """Poll ``predicate`` until true; the deadline is a deadlock backstop only."""
    deadline = time.monotonic() + DEADLOCK_GUARD_S
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"never observed: {what}")


async def _first_poll_committed(bridge: DesktopSessionBridge, token: str) -> None:
    """Wait for the body AND the comparison key of the first successful poll.

    The key is committed AFTER the refresh lands, so "body present" alone leaves
    the first refresh able to overwrite whatever the test does next.
    """
    await _wait_for(
        lambda: bridge.attention.get("completion_token") == token
        and bridge.attention_poll_key is not None,
        "the first poll's body and comparison key",
    )


@pytest.mark.asyncio
async def test_a_store_error_costs_one_poll_not_the_whole_loop(tmp_path, monkeypatch):
    """A transient store failure must not end cross-process read sync.

    The loop was a bare `while True`, so ONE `database is locked` stopped the
    poller for the life of the bridge: the phone and the TUI would clear an
    unread completion while the desktop kept showing it, forever and silently.
    That is a new way to hide an unread result -- the failure this feature
    exists to prevent.

    The store is rebuilt from scratch after a REAL failed poll, so its counters
    restart: the new completion B reads ``(1, 0, 0)``, the SAME revision the
    bridge cached for the old completion A. Recovery must still show B with no
    remount, no further publish and no manual reset of the poller's cache.
    """
    probe = _RevisionProbe(monkeypatch)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")
    async with pool.session(sid) as bridge:
        await _first_poll_committed(bridge, token)
        assert bridge.attention["unseen"] is True
        assert bridge.attention_poll_key is not None
        cached_revision, supported_before = bridge.attention_poll_key
        assert cached_revision == (1, 0, 0)

        _break_store(tmp_path)
        # A real failed poll, observed rather than slept through.
        await _wait_for(lambda: bool(probe.failed), "a failed attention poll")
        assert isinstance(probe.failed[0], sqlite3.Error)
        assert (
            bridge.attention_task is not None and not bridge.attention_task.done()
        ), "the poll loop died on a transient store error"
        # Visible attention survives the outage; only the comparison key goes.
        assert bridge.attention["completion_token"] == token

        # Deleting the file is how the schema is rebuilt from scratch by the
        # store itself; B != A yet the counters collide with the cached key.
        (tmp_path / "attention.db").unlink()
        recovered = _publish(tmp_path, sid, "result-2")
        assert recovered != token
        assert AttentionStore(tmp_path / "attention.db").revision() == cached_revision
        seen = len(probe.ok)

        # Two successful reads after recovery: the second can only start after
        # the first poll's refresh finished, so the body is settled by then.
        await _wait_for(lambda: len(probe.ok) >= seen + 2, "two post-recovery reads")
        assert probe.ok[-2:] == [cached_revision] * 2
        assert bridge.attention_poll_key is not None
        assert bridge.attention_poll_key[1] == supported_before
        assert bridge.attention_task is not None and not bridge.attention_task.done()
        assert bridge.attention["completion_token"] == recovered
        assert bridge.attention["unseen"] is True


@pytest.mark.asyncio
async def test_repeated_store_errors_keep_the_last_visible_attention_and_log_once(
    tmp_path, monkeypatch, caplog
):
    """A flapping store neither blanks the unread mark nor floods the log."""
    probe = _RevisionProbe(monkeypatch)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")
    async with pool.session(sid) as bridge:
        await _first_poll_committed(bridge, token)
        with caplog.at_level("INFO", logger="local_operator.server.utils.desktop_sessions"):
            _break_store(tmp_path)
            await _wait_for(lambda: len(probe.failed) >= 3, "three failed polls")
            assert bridge.attention_task is not None and not bridge.attention_task.done()
            assert bridge.attention["completion_token"] == token
            assert bridge.attention["unseen"] is True
        failures = [r for r in caplog.records if "attention poll failed" in r.getMessage()]
        assert len(failures) == 1, "only the transition is logged, not every tick"


@pytest.mark.asyncio
async def test_an_unchanged_revision_without_an_error_never_refreshes_again(tmp_path, monkeypatch):
    """Clearing the key on failure must not make the healthy steady state chatty."""
    probe = _RevisionProbe(monkeypatch)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")
    async with pool.session(sid) as bridge:
        await _first_poll_committed(bridge, token)
        refreshes = 0
        original = bridge._shared_attention_refresh

        async def counting() -> None:
            nonlocal refreshes
            refreshes += 1
            await original()

        monkeypatch.setattr(bridge, "_shared_attention_refresh", counting)
        seen = len(probe.ok)
        await _wait_for(lambda: len(probe.ok) >= seen + 3, "three healthy reads")
        assert not probe.failed
        assert refreshes == 0


@pytest.mark.asyncio
async def test_a_remote_bridge_never_reads_the_local_revision_and_recovers_once(
    tmp_path, monkeypatch
):
    """A peer's key is its state; an error there also costs exactly one refresh.

    Only the PEER READ is stubbed (it is a network hop with no local analogue);
    the poller is the real one. The local SQLite revision must not be consulted.
    """
    probe = _RevisionProbe(monkeypatch)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")
    async with pool.session(sid) as bridge:
        await _first_poll_committed(bridge, token)
        reads: list[str] = []
        refreshes: list[str] = []
        fail_next = False

        async def peer_read() -> dict[str, str]:
            reads.append("read")
            if fail_next:
                raise ConnectionError("peer unreachable")
            return {"completion_token": "peer-token"}

        async def counting_refresh() -> None:
            refreshes.append("refresh")

        monkeypatch.setattr(bridge, "_read_attention", peer_read)
        monkeypatch.setattr(bridge, "_shared_attention_refresh", counting_refresh)
        monkeypatch.setattr(bridge, "remote_row", object())

        # A poll already inside the thread may still record one local read; the
        # first peer read proves the loop has switched, so baseline there.
        await _wait_for(lambda: len(reads) >= 1, "the first peer read")
        local_reads = len(probe.ok) + len(probe.failed)
        await _wait_for(lambda: len(reads) >= 3, "two more peer reads")
        assert len(probe.ok) + len(probe.failed) == local_reads
        assert len(refreshes) == 1, "an unchanged peer state refreshes only on first sight"

        fail_next = True
        await _wait_for(lambda: bridge.attention_poll_key is None, "the error clearing the key")
        fail_next = False
        await _wait_for(lambda: len(refreshes) == 2, "one refresh after recovery")
        mark = len(reads)
        await _wait_for(lambda: len(reads) >= mark + 2, "two quiet peer reads")
        assert len(refreshes) == 2
        assert len(probe.ok) + len(probe.failed) == local_reads


@pytest.mark.asyncio
async def test_a_dead_poll_task_can_never_strand_the_session_owner(tmp_path):
    """Teardown must dispose the owner even when the poller already failed.

    `_detach` awaited the attention task FIRST and suppressed only
    `CancelledError`, so awaiting an already-failed task re-raised: leaving a
    conversation raised, `dispose()` never ran, and the owner plus its
    subscriptions leaked while `users` had already reached 0. A read receipt
    must never strand a session owner.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    _publish(tmp_path, sid, "result-1")
    disposed: list[bool] = []
    async with pool.session(sid) as bridge:
        remote = bridge.remote
        assert remote is not None
        original = remote.dispose

        async def record_dispose():
            disposed.append(True)
            await original()

        remote.dispose = record_dispose  # type: ignore[method-assign]

        # Kill the task the way a store error would, and PROVE it is dead
        # before asserting teardown survives it.
        assert bridge.attention_task is not None
        bridge.attention_task.cancel()
        with contextlib.suppress(BaseException):
            await bridge.attention_task

        async def already_failed() -> None:
            raise sqlite3.OperationalError("database is locked")

        bridge.attention_task = asyncio.create_task(already_failed())
        await asyncio.sleep(0)
        assert bridge.attention_task.done() and bridge.attention_task.exception() is not None

    # Leaving the conversation did not raise, and teardown completed.
    assert disposed == [True], "the owner session was never disposed"
    assert bridge.attention_task is None
    assert bridge.remote is None and bridge.users == 0
    assert not bridge.unsubscribers, "frontend subscriptions leaked"


@pytest.mark.asyncio
async def test_a_degraded_store_never_breaks_opening_or_listing(tmp_path):
    """Unread badges are decoration; they must not fail primary navigation.

    Before this field existed neither path touched `attention.db`, so letting a
    busy sidecar 500 the session list and the transcript is a straight
    availability regression on paths that have nothing to do with receipts.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    _publish(tmp_path, sid, "result-1")
    async with pool.session(sid) as bridge:
        # The first frame may serve the last known state -- the empty one on a
        # fresh bridge -- when the store read outlasts the snapshot's glance
        # (B-F6; CI run 36478233980 read exactly that frame). It starts the
        # read; the frame that CARRIES the receipt is the one after it lands.
        await bridge.snapshot()
        await _attention_settled(bridge)
        healthy = await bridge.snapshot()
        assert healthy["payload"]["frontend"]["snapshot"]["attention"]["unseen"] is True
        assert (await pool.list(50)).rows[0]["attention"]["unseen"] is True

        _break_store(tmp_path)
        with pytest.raises(sqlite3.Error):
            AttentionStore(tmp_path / "attention.db").state(f"session/{sid}")

        # The conversation still OPENS, and the list still lists.
        degraded = await bridge.snapshot()
        assert degraded["payload"]["frontend"]["snapshot"]["session_id"] == sid
        rows = (await pool.list(50)).rows
        assert [row["id"] for row in rows] == [sid]
        # Omitted rather than fabricated: absent state is "not ackable" on the
        # client, which is correct. A false "read" would not be.
        assert "attention" not in rows[0]


# ---------------------------------------------------------------------------
# The bulk route: POST /v1/desktop/attention/seen
#
# Same cold contract as the per-session route above, reached by a gesture that
# means "these" rather than "this one". The wire shape is frozen in the design
# (`DESIGN.md` §3.1), so these tests pin the SHAPE as well as the behaviour --
# including the two things a caller depends on and cannot re-derive: which
# bucket an item landed in, and that a `read` entry is the store's own state
# dict rather than a response model that would add a `supported: null`.
# ---------------------------------------------------------------------------

TOKEN_ENV = "LOCAL_OPERATOR_DESKTOP_TOKEN"


@contextlib.asynccontextmanager
async def _bulk_client(tmp_path, monkeypatch):
    """A real ASGI client over the real router, at an isolated config root."""
    monkeypatch.setenv(TOKEN_ENV, "bulk-token")
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer bulk-token"},
    ) as client:
        yield client, pool


async def _session_with_completion(pool, tmp_path, anchor: str) -> tuple[str, str]:
    session_id = await pool.create(str(tmp_path))
    return session_id, _publish(tmp_path, session_id, anchor)


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
async def test_retained_reply_is_a_read_target_but_not_a_sweep(tmp_path, monkeypatch, bulk):
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid = await pool.create(str(tmp_path))
        conversation = f"session/{sid}"
        store = AttentionStore(tmp_path / "attention.db")
        old, reply = str(uuid.uuid4()), str(uuid.uuid4())
        store.publish(conversation, old, "previous", "complete", human_at_ms=100)
        state = store.publish(conversation, reply, "answer", "complete", human_at_ms=200)
        ambient = _publish(tmp_path, sid, "automation")
        cold = {row["id"]: row["attention"] for row in (await pool.list(50)).rows}[sid]
        assert (
            cold["human_unread"]
            == state["human_unread"]
            == {
                "sequence": 2,
                "completion_token": reply,
                "anchor_id": "answer",
                "kind": "complete",
                "at_ms": 200,
            }
        )
        assert cold["completion_token"] == ambient
        route = f"/v1/desktop/sessions/{sid}/seen"
        if bulk:
            url = "/v1/desktop/attention/seen"
            target = {"session_id": sid, "completion_token": reply}
            invalid = await client.post(url, json={"items": [target], "human": True})
            assert invalid.status_code == 422  # No batch-wide opt-in.
            response = await client.post(
                url,
                json={
                    "items": [
                        {**target, "completion_token": old, "human": True},
                        target,  # Same token, different intent: still superseded.
                        {**target, "human": True},
                    ]
                },
            )
            assert response.status_code == 200
            assert response.json()["result"]["superseded"] == [sid, sid]
            [read] = response.json()["result"]["read"]
        else:
            for body in (
                {"completion_token": old, "human": True},
                {"completion_token": reply},
                {"completion_token": reply, "human": False},
            ):
                stale = await client.post(route, json=body)
                assert stale.status_code == 409
                assert stale.json()["detail"]["code"] == "superseded_completion_token"
            invalid = await client.post(route, json={"completion_token": reply, "human": 1})
            assert invalid.status_code == 422
            assert store.state(conversation)["revision"] == [3, 0]
            response = await client.post(route, json={"completion_token": reply, "human": True})
            assert response.status_code == 200
            read = response.json()["result"]
        assert read["revision"] == [3, 2] and read["unseen"]
        assert read["human_unread"] is None
        restarted = AttentionStore(tmp_path / "attention.db")
        assert restarted.state(conversation)["human_unread"] is None
        newer = restarted.publish(
            conversation, str(uuid.uuid4()), "failure", "error", human_at_ms=300
        )
        assert newer["human_unread"]["kind"] == "error"
        stale = await client.post(route, json={"completion_token": reply, "human": True})
        assert stale.status_code == 409
        assert restarted.state(conversation) == newer


@pytest.mark.asyncio
async def test_the_bulk_route_reports_a_verdict_per_item(tmp_path, monkeypatch):
    """One call, three buckets, and every item answered -- including the misses.

    A batch that clears nothing is still 200: the verdicts ARE the answer, and a
    non-2xx would make the renderer discard the partial result it did get.
    """
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")
        superseded_id, superseded_token = await _session_with_completion(pool, tmp_path, "result-2")
        _publish(tmp_path, superseded_id, "result-2b")
        absent = "0123456789ab"

        response = await client.post(
            "/v1/desktop/attention/seen",
            json={
                "items": [
                    {"session_id": sid, "completion_token": token},
                    {"session_id": superseded_id, "completion_token": superseded_token},
                    {"session_id": absent, "completion_token": str(uuid.uuid4())},
                ]
            },
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["message"] == "Completion receipts marked read."
        assert body["status"] == 200
        assert body["result"]["superseded"] == [superseded_id]
        assert body["result"]["unknown"] == [absent]
        assert len(body["result"]["read"]) == 1
        state = body["result"]["read"][0]
        assert state["conversation_id"] == f"session/{sid}"
        assert state["completion_token"] == token and state["unseen"] is False
        # R8: the store's own dict, never `AttentionState`. That model defaults
        # `supported` to None, and the renderer treats `null` as "you know this
        # one" rather than "inherit" -- which would switch off its visible-read
        # receipt for the conversation this batch just cleared.
        assert "supported" not in state, state
        # And the store really moved, for the one item that was ackable.
        store = AttentionStore(tmp_path / "attention.db")
        assert store.state(f"session/{sid}")["unseen"] is False
        assert store.state(f"session/{superseded_id}")["unseen"] is True


@pytest.mark.asyncio
async def test_a_batch_that_clears_nothing_is_still_a_200(tmp_path, monkeypatch):
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, _token = await _session_with_completion(pool, tmp_path, "result-1")
        response = await client.post(
            "/v1/desktop/attention/seen",
            json={"items": [{"session_id": sid, "completion_token": str(uuid.uuid4())}]},
        )
        assert response.status_code == 200, response.text
        assert response.json()["result"] == {"read": [], "superseded": [], "unknown": [sid]}


@pytest.mark.asyncio
async def test_the_bulk_route_refuses_a_malformed_batch_with_422(tmp_path, monkeypatch):
    """The admission rules, one per arm, all of them before any store call."""
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")
        item = {"session_id": sid, "completion_token": token}
        cases = {
            "empty": {"items": []},
            "missing": {},
            "over the cap": {"items": [item] * 501},
            "short id": {"items": [dict(item, session_id="abc")]},
            "uppercase id": {"items": [dict(item, session_id=UPPERCASE_SESSION_ID)]},
            "non-uuid token": {"items": [dict(item, completion_token="now")]},
            # `extra="forbid"` like every other Input in this module: a
            # conversation identity is DERIVED, so a caller cannot name one.
            "caller-named identity": {"items": [dict(item, conversation_id="session/x")]},
            "unknown top-level field": {"items": [item], "all": True},
        }
        for name, payload in cases.items():
            response = await client.post("/v1/desktop/attention/seen", json=payload)
            assert response.status_code == 422, (name, response.status_code, response.text)
        assert AttentionStore(tmp_path / "attention.db").state(f"session/{sid}")["unseen"] is True


@pytest.mark.asyncio
async def test_the_bulk_route_is_cold_and_never_acquires_a_bridge(tmp_path, monkeypatch):
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")

        def forbidden(*args, **kwargs):
            raise AssertionError("a bulk read receipt must not acquire a session bridge")

        monkeypatch.setattr(DesktopSessions, "session", forbidden)
        response = await client.post(
            "/v1/desktop/attention/seen",
            json={"items": [{"session_id": sid, "completion_token": token}]},
        )
        assert response.status_code == 200, response.text
        assert not (tmp_path / "sessions" / sid / ".session.pid").exists()
        assert not pool.bridges


@pytest.mark.asyncio
async def test_the_bulk_route_requires_the_desktop_credential(tmp_path, monkeypatch):
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")
        payload = {"items": [{"session_id": sid, "completion_token": token}]}
        # An EMPTY Authorization rather than no header at all: this client sets a
        # default bearer, and httpx merges per-request headers over it, so an
        # absent key would keep the fixture's own token and assert nothing.
        for headers in ({"Authorization": ""}, {"Authorization": "Bearer wrong-token"}):
            response = await client.post(
                "/v1/desktop/attention/seen", json=payload, headers=headers
            )
            assert response.status_code == 401, headers
        # The refusal happens before the handler: nothing was cleared.
        assert AttentionStore(tmp_path / "attention.db").state(f"session/{sid}")["unseen"] is True


@pytest.mark.asyncio
async def test_the_bulk_capability_is_advertised_with_its_own_key(tmp_path, monkeypatch):
    """`completion_ack_bulk`, beside `completion_ack` rather than on top of it.

    The renderer gates the control on this key, so a key that never reaches the
    wire is a feature no client can discover. It is deliberately NOT a bump of
    `completion_ack`: the per-session ack must keep working against a backend
    that lacks the batch route, which is why the two versions answer different
    questions and why nothing else may be gated on either.
    """
    async with _bulk_client(tmp_path, monkeypatch) as (client, _pool):
        features = (await client.get("/v1/capabilities")).json()["result"]["features"]
        assert features["completion_ack_bulk"] == 1
        assert features["completion_ack"] == 1, "the per-session ack keeps its version"


@pytest.mark.asyncio
async def test_store_contention_costs_the_whole_batch_and_writes_nothing(tmp_path, monkeypatch):
    """R4 end to end: the 503 promises nothing moved, and one transaction keeps it.

    The retryable arm. Contention is created by a second connection holding the
    write lock for the whole attempt, so the store's own busy timeout raises
    ``SQLITE_BUSY`` through the identical call path a busy daemon would -- not a
    patched exception that only proves the test's own stub.
    """
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")
        other, other_token = await _session_with_completion(pool, tmp_path, "result-2")
        holder = _hold_write_lock(tmp_path)
        try:
            response = await client.post(
                "/v1/desktop/attention/seen",
                json={
                    "items": [
                        {"session_id": sid, "completion_token": token},
                        {"session_id": other, "completion_token": other_token},
                    ]
                },
            )
        finally:
            holder.rollback()
            holder.close()
        assert response.status_code == 503, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "store_busy", response.text
        assert "busy" in detail["message"]
        # The remedy rides the sentence because a client paints this text and
        # reads only the code: "it will catch up on its own" would be unearned for
        # a write the caller initiated (QA round 2, Q1).
        assert "Try again in a moment" in detail["message"], detail["message"]
        assert "catch up on its own" not in detail["message"], detail["message"]
        # …and this route is not a message send, so the send path's nouns are
        # absent from every arm of its refusal (QA round 2, Q1).
        assert "message" not in detail["message"], detail["message"]
        assert "send it again" not in detail["message"], detail["message"]
        with contextlib.closing(sqlite3.connect(tmp_path / "attention.db")) as conn:
            receipts = conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
        assert receipts == 0, "a refused batch left a receipt behind"


@pytest.mark.asyncio
async def test_an_unreadable_store_costs_the_whole_batch_and_writes_nothing(tmp_path, monkeypatch):
    """R4's other arm: the store failure the classifier cannot name as transient.

    ``session/store_failures`` splits the three sqlite conditions rather
    than answering all of them with the contention sentence; this route must
    inherit that split instead of flattening it, so an unreadable store answers
    the 500 that says retrying will not help. The batch-wide guarantee is the
    same in both arms: nothing was written.
    """
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")
        other, other_token = await _session_with_completion(pool, tmp_path, "result-2")
        _break_store(tmp_path)

        response = await client.post(
            "/v1/desktop/attention/seen",
            json={
                "items": [
                    {"session_id": sid, "completion_token": token},
                    {"session_id": other, "completion_token": other_token},
                ]
            },
        )
        assert response.status_code == 500, response.text
        assert response.json()["detail"]["code"] == "store_unavailable", response.text
        with contextlib.closing(sqlite3.connect(tmp_path / "attention.db")) as conn:
            receipts = conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
        assert receipts == 0, "a refused batch left a receipt behind"


@pytest.mark.asyncio
async def test_a_full_volume_answers_with_the_receipts_own_sentence(tmp_path, monkeypatch):
    """QA round 2, Q1: the receipts route is not a message send, and says so.

    The classifier's out-of-space sentence belongs to the send path — "the message
    could not be written ... and send it again" — and a bulk read receipt has no
    message in it and sends nothing. Driven through the real handler, because the
    sentence is chosen at the route's arm, and the assertion that the send path's
    phrasings are ABSENT is what makes it evidence rather than a restatement of
    the code.
    """
    async with _bulk_client(tmp_path, monkeypatch) as (client, pool):
        sid, token = await _session_with_completion(pool, tmp_path, "result-1")

        def full(self, items):  # noqa: ANN001 — mirrors the bound method's shape
            error = sqlite3.OperationalError("database or disk is full")
            error.sqlite_errorname = "SQLITE_FULL"
            raise error

        monkeypatch.setattr(AttentionStore, "acknowledge_many", full)
        response = await client.post(
            "/v1/desktop/attention/seen",
            json={"items": [{"session_id": sid, "completion_token": token}]},
        )

    assert response.status_code == 507, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "store_out_of_space", response.text
    assert "out of disk space" in detail["message"], detail["message"]
    assert "nothing was written" in detail["message"], detail["message"]
    assert "then try again" in detail["message"], detail["message"]
    assert "message" not in detail["message"], detail["message"]
    assert "send it again" not in detail["message"], detail["message"]
    with contextlib.closing(sqlite3.connect(tmp_path / "attention.db")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == 0


def test_every_receipts_refusal_arm_is_composed_for_this_route():
    """The three arms, pinned as copy: what a client paints, per condition.

    The codes and the statuses are the classifier's (and are asserted elsewhere);
    this pins the SENTENCES, which are this route's, because that split is the
    whole finding.
    """
    from local_operator.server.utils.store_failures import (
        STORE_BUSY,
        STORE_OUT_OF_SPACE,
        STORE_UNAVAILABLE,
        StoreFailure,
    )

    arms = (
        # code, what the sentence must make true for a receipt clear
        (STORE_BUSY, "nothing was written", "Try again in a moment."),
        (STORE_OUT_OF_SPACE, "nothing was written", "Free some space on the volume holding"),
        (STORE_UNAVAILABLE, "could not be written", "Retrying will not help;"),
    )
    for code, claim, remedy in arms:
        failure = StoreFailure(500, code, "SENTINEL-SEND-PATH-PROSE", 40, False)
        text = desktop_sessions.receipts_refusal(failure, None)
        # The classifier's own sentence never reaches this route's client...
        assert "SENTINEL-SEND-PATH-PROSE" not in text, text
        assert "message" not in text and "send it again" not in text, text
        # ...and the arm is still true about the operation and actionable.
        assert claim in text, (code, text)
        assert remedy in text, (code, text)


@pytest.mark.asyncio
async def test_the_single_receipt_route_answers_in_its_own_nouns(tmp_path, monkeypatch):
    """M1: BOTH receipt routes compose their copy, pinned at each handler.

    ``POST /v1/desktop/sessions/{session_id}/seen`` is the shipped
    ``sessions.seen`` contract, and it was left on the classifier's send-path
    sentences (a full volume: "the message could not be written ... and send it
    again"; contention: "it will catch up on its own") after the bulk route was
    fixed -- the same defect class graded MAJOR twice in this PR. Dropping the
    composer at either route has to fail a test, so this one drives both arms on
    THIS route rather than asserting the composer's own output.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "synthetic-desktop-token")
    app = FastAPI()
    app.include_router(desktop_sessions.router)
    pool = DesktopSessions(tmp_path)
    app.state.desktop_sessions = pool
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-1")
    store = AttentionStore(tmp_path / "attention.db")

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer synthetic-desktop-token"},
    ) as client:
        route = f"/v1/desktop/sessions/{sid}/seen"

        # A real full volume, raised from the store call the route makes.
        def full(self, conversation, observed, *, human=False):  # noqa: ANN001
            assert human is False
            error = sqlite3.OperationalError("database or disk is full")
            error.sqlite_errorname = "SQLITE_FULL"
            raise error

        with monkeypatch.context() as patch:
            patch.setattr(AttentionStore, "acknowledge", full)
            response = await client.post(route, json={"completion_token": token})
        assert response.status_code == 507, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "store_out_of_space", response.text
        assert "Free some space on the volume holding" in detail["message"], detail["message"]
        assert "message" not in detail["message"], detail["message"]
        assert "send it again" not in detail["message"], detail["message"]
        assert store.state(f"session/{sid}")["unseen"] is True

        # Real contention: a second writer holding the store's write lock.
        holder = sqlite3.connect(tmp_path / "attention.db")
        holder.execute("BEGIN IMMEDIATE")
        try:
            busy = await client.post(route, json={"completion_token": token})
        finally:
            holder.rollback()
            holder.close()
        assert busy.status_code == 503, busy.text
        busy_detail = busy.json()["detail"]
        assert busy_detail["code"] == "store_busy", busy.text
        assert "Try again in a moment" in busy_detail["message"], busy_detail["message"]
        assert "catch up on its own" not in busy_detail["message"], busy_detail["message"]
        assert "message" not in busy_detail["message"], busy_detail["message"]
        assert store.state(f"session/{sid}")["unseen"] is True

        # …and the healthy path still clears, so the composer did not cost the
        # route its job.
        read = await client.post(route, json={"completion_token": token})
        assert read.status_code == 200, read.text
        assert read.json()["result"]["unseen"] is False


@pytest.mark.asyncio
async def test_snapshot_does_not_publish_redundant_attention_when_refresh_lands_before_capture(
    tmp_path, monkeypatch
):
    """A refresh that finishes during snapshot's own gather must not advance seq.

    Regression for the ``attention_served_stale`` race seen in CI: when
    ``_wait_attention`` hits ``ATTENTION_SNAPSHOT_WAIT_S`` while ``_read_history``
    is still running, the shielded refresh can finish before snapshot captures
    its watermark. Marking ``attention_served_stale`` inside ``_wait_attention``
    caused ``_apply_attention_state`` to emit a redundant ``attention`` frame
    (bumping ``bridge.sequence`` from 0 to 1) even though the snapshot already
    captured the confirmed attention state. Conversely, if the refresh is STILL
    in flight when snapshot captures, the stale flag must still arm so the late
    refresh publishes a confirming frame.
    """
    from local_operator.server.utils import desktop_sessions as desktop_sessions_util

    monkeypatch.setattr(desktop_sessions_util, "ATTENTION_SNAPSHOT_WAIT_S", 0.005)

    # Disable the background AttentionCoordinator poll so both arms drive the
    # bridge's own snapshot attention-refresh path deterministically rather
    # than racing with coordinator pushes that bypass `_read_attention`.
    async def _noop_poll(self: DesktopSessionBridge) -> None:
        return

    monkeypatch.setattr(DesktopSessionBridge, "_poll_attention", _noop_poll)
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    _publish(tmp_path, sid, "result-1")

    try:
        # Case A: attention read misses the 5ms glance timeout, but lands while
        # history is still running (before snapshot's watermark capture).
        async with pool.session(sid) as bridge:
            orig_read = bridge._read_attention
            orig_history = bridge.history
            refresh_landed = asyncio.Event()
            slow_read_completed = False

            async def slow_then_land() -> dict[str, object]:
                nonlocal slow_read_completed
                await asyncio.sleep(0.03)
                state = await orig_read()
                slow_read_completed = True
                return state

            orig_apply = bridge._apply_attention_state

            async def tracked_apply(state, **kwargs):  # noqa: ANN001, ANN003
                result = await orig_apply(state, **kwargs)
                refresh_landed.set()
                return result

            async def history_after_refresh(*args, **kwargs):  # noqa: ANN002, ANN003
                await asyncio.wait_for(refresh_landed.wait(), timeout=DEADLOCK_GUARD_S)
                return await orig_history(*args, **kwargs)

            monkeypatch.setattr(bridge, "_read_attention", slow_then_land)
            monkeypatch.setattr(bridge, "_apply_attention_state", tracked_apply)
            monkeypatch.setattr(bridge, "history", history_after_refresh)

            frame = await bridge.snapshot()
            assert slow_read_completed is True
            assert frame["seq"] == 0
            assert bridge.sequence == 0
            assert bridge.attention_served_stale is False
            assert len(bridge.replay) == 0
            assert frame["payload"]["frontend"]["snapshot"]["attention"]["unseen"] is True
    finally:
        await pool.close()

    # Case B: attention read stays blocked past snapshot capture; releasing it
    # afterwards MUST still publish the confirming ``attention`` frame.
    pool2 = DesktopSessions(tmp_path)
    try:
        async with pool2.session(sid) as bridge2:
            orig_read2 = bridge2._read_attention
            release_read = asyncio.Event()

            async def blocked_read() -> dict[str, object]:
                await asyncio.wait_for(release_read.wait(), timeout=DEADLOCK_GUARD_S)
                return await orig_read2()

            monkeypatch.setattr(bridge2, "_read_attention", blocked_read)
            frame2 = await bridge2.snapshot()
            assert frame2["seq"] == 0
            assert bridge2.attention_served_stale is True
            release_read.set()
            await _attention_settled(bridge2)
            assert bridge2.attention_served_stale is False
            assert bridge2.sequence == 1
            assert bridge2.replay[-1][0]["type"] == "attention"
    finally:
        await pool2.close()


@pytest.mark.asyncio
async def test_a_confirmed_attention_answers_the_snapshot_without_another_read(
    tmp_path, monkeypatch
):
    """A poll-confirmed attention value serves the first frame with no new read.

    The shared coordinator confirms the store unchanged at the revision the
    bridge's ``attention`` was applied at on every tick. The snapshot must
    answer from that value -- no refresh task, no ``attention_served_stale``,
    no extra ``attention`` frame -- instead of spending
    ``ATTENTION_SNAPSHOT_WAIT_S`` on a read whose answer is already in hand.
    """
    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-confirmed")
    try:
        async with pool.session(sid) as bridge:
            await _first_poll_committed(bridge, token)
            refreshes = 0
            original = bridge._shared_attention_refresh

            def counting_refresh():
                nonlocal refreshes
                refreshes += 1
                return original()

            monkeypatch.setattr(bridge, "_shared_attention_refresh", counting_refresh)
            frame = await bridge.snapshot()
            assert refreshes == 0, "the snapshot read the store for a confirmed value"
            assert bridge.attention_served_stale is False
            snapshot = frame["payload"]["frontend"]["snapshot"]
            assert snapshot["attention"]["completion_token"] == token
            assert snapshot["attention"]["unseen"] is True
            assert bridge.sequence == 0
            assert len(bridge.replay) == 0
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_an_expired_confirmation_falls_back_to_the_bounded_read(tmp_path, monkeypatch):
    """Outside the freshness window the snapshot keeps its own bounded read."""
    from local_operator.server.utils import desktop_sessions as desktop_sessions_util

    pool = DesktopSessions(tmp_path)
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-expired")
    try:
        async with pool.session(sid) as bridge:
            await _first_poll_committed(bridge, token)
            monkeypatch.setattr(desktop_sessions_util, "ATTENTION_SNAPSHOT_FRESH_S", 0.0)
            refreshes = 0
            original = bridge._shared_attention_refresh

            def counting_refresh():
                nonlocal refreshes
                refreshes += 1
                return original()

            monkeypatch.setattr(bridge, "_shared_attention_refresh", counting_refresh)
            frame = await bridge.snapshot()
            assert refreshes == 1, "the expired confirmation skipped the read"
            assert bridge.attention_served_stale is False
            snapshot = frame["payload"]["frontend"]["snapshot"]
            assert snapshot["attention"]["completion_token"] == token
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_a_write_the_poll_has_not_confirmed_is_served_then_published(
    tmp_path,
):
    """The reuse window never loses a completion: the poll still publishes it.

    With the coordinator's cadence parked (manual ticks only), a completion
    written after the last confirmation is served from that confirmation by the
    next snapshot -- the window's accepted staleness -- and the following
    coordinator tick publishes the ``attention`` frame that carries it.
    """
    pool = DesktopSessions(tmp_path)
    # Manual ticks only: the poll loop's first tick establishes the baseline,
    # then this cadence parks it so the test drives the next tick itself.
    pool.attention_coordinator._poll_interval_s = 3600.0
    sid = await pool.create(str(tmp_path))
    first = _publish(tmp_path, sid, "result-first")
    try:
        async with pool.session(sid) as bridge:
            await _first_poll_committed(bridge, first)
            confirmed = await bridge.snapshot()
            assert (
                confirmed["payload"]["frontend"]["snapshot"]["attention"]["completion_token"]
                == first
            )

            second = _publish(tmp_path, sid, "result-second")
            # No tick has run: the bridge's last confirmation is the only answer.
            served = await bridge.snapshot()
            assert (
                served["payload"]["frontend"]["snapshot"]["attention"]["completion_token"] == first
            )
            assert bridge.attention_served_stale is False

            watcher = bridge.subscribe()
            assert await pool.attention_coordinator.tick() is True
            deadline = time.monotonic() + DEADLOCK_GUARD_S
            published = None
            while time.monotonic() < deadline:
                item = await asyncio.wait_for(watcher.queue.get(), timeout=DEADLOCK_GUARD_S)
                assert item is not None
                if item[0]["type"] == "attention":
                    published = item[0]
                    break
            assert published is not None
            assert published["payload"]["completion_token"] == second
            assert bridge.attention["completion_token"] == second
            # The applied push is a confirmation again: the next snapshot is free.
            after = await bridge.snapshot()
            assert (
                after["payload"]["frontend"]["snapshot"]["attention"]["completion_token"] == second
            )
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_a_write_to_an_unrelated_conversation_keeps_a_bridges_attention_fresh(
    tmp_path, monkeypatch
):
    """A store write for another conversation must not disable A's freshness.

    ``attention.db`` is one store for every conversation: publishing an
    unrelated completion moves its revision, and the coordinator's changed tick
    re-reads all subscribed sessions in one ``state_many``. A's held state is
    still the store's answer, so the snapshot keeps answering from it without a
    refresh read, and the following tick confirms it again.
    """
    pool = DesktopSessions(tmp_path)
    # Manual ticks only: the poll loop's first tick establishes the baseline,
    # then this cadence parks it so the test drives the next ticks itself.
    pool.attention_coordinator._poll_interval_s = 3600.0
    sid = await pool.create(str(tmp_path))
    token = _publish(tmp_path, sid, "result-a")
    unrelated = "abcdef012345"
    try:
        async with pool.session(sid) as bridge:
            await _first_poll_committed(bridge, token)
            refreshes = 0
            original = bridge._shared_attention_refresh

            def counting_refresh():
                nonlocal refreshes
                refreshes += 1
                return original()

            monkeypatch.setattr(bridge, "_shared_attention_refresh", counting_refresh)

            _publish(tmp_path, unrelated, "result-other")
            assert await pool.attention_coordinator.tick() is True
            frame = await bridge.snapshot()
            assert refreshes == 0, "an unrelated conversation's write disabled the reuse"
            snapshot = frame["payload"]["frontend"]["snapshot"]
            assert snapshot["attention"]["completion_token"] == token
            assert bridge.attention_served_stale is False

            # The next tick (nothing moved) confirms A's held state again.
            assert await pool.attention_coordinator.tick() is False
            again = await bridge.snapshot()
            assert refreshes == 0
            assert (
                again["payload"]["frontend"]["snapshot"]["attention"]["completion_token"] == token
            )
    finally:
        await pool.close()
