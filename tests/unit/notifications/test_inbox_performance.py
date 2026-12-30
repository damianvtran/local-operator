"""Inbox read cost and the session-id grammar (notifications list/detail perf PR).

Opening Notifications and clicking between items were slow because every
request rebuilt the project registry (a parse of every ``projects/*.json``),
read the open asks twice, and the app paged the whole store to count rows per
conversation. These tests pin the fixes: one shared registry that still sees a
changed project, one open-asks read per request, one grouped ``session_counts``
read matching the app's old walk, and a session-id grammar that admits the
core's own pseudo-session (``network-credentials``) and nothing arbitrary.

Cold-path throughout, ``tmp_path`` config roots, a synthetic bearer.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from local_operator.notifications import items as inbox
from local_operator.notifications.store import (
    NETWORK_CREDENTIALS_SESSION_ID,
    PSEUDO_SESSION_IDS,
    NotificationStore,
)

SYNTHETIC_TOKEN = "-".join(("synthetic", "inbox", "perf", "bearer"))
AUTH = {"Authorization": "Bearer " + SYNTHETIC_TOKEN}
URL = "/v1/desktop/notifications"
SID = "a1" * 6
OTHER = "b2" * 6
PSEUDO = NETWORK_CREDENTIALS_SESSION_ID


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from local_operator.config import ConfigManager
    from local_operator.server.app import app

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", SYNTHETIC_TOKEN)
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)
    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as test_client:
        monkeypatch.setattr(app.state, "config_manager", ConfigManager(tmp_path))
        yield test_client


@pytest.fixture(autouse=True)
def _close_shared_registries():
    """Stop every refresher thread a test started, so none outlives its root."""
    yield
    with inbox._SHARED_REGISTRIES_LOCK:
        entries = list(inbox._SHARED_REGISTRIES.values())
        inbox._SHARED_REGISTRIES.clear()
    for entry in entries:
        entry.close()


def _wait_for(predicate, *, within: float) -> None:
    deadline = time.monotonic() + within
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.02)


def _open_ask(root: Path, session_id: str = SID, ask_id: str = "ask_1") -> None:
    from local_operator.asks import store as ask_store

    (root / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
    ask_store.write_entry(
        root,
        session_id,
        cwd="/tmp/work",
        asks=[
            {
                "ask_id": ask_id,
                "created_at": int(time.time() * 1000),
                "expires_at": 0,
                "timeout_s": 0,
                "urgent": False,
                "status": "open",
                "delivered": True,
                "questions": [{"question": "Ship it?", "header": "Ship"}],
            }
        ],
    )


# ---------------------------------------------------------------------------
# One shared project registry, still fresh
# ---------------------------------------------------------------------------


def test_the_project_registry_is_built_once_across_requests_and_sees_a_new_link(
    tmp_path: Path, monkeypatch
) -> None:
    from local_operator import projects

    built = 0
    real_init = projects.ProjectRegistry.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal built
        built += 1
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(projects.ProjectRegistry, "__init__", counting_init)
    item = NotificationStore(tmp_path).notify(SID, title="PR #1", body_md="b")
    first = inbox.list_page(tmp_path, state="all")
    assert first["items"][0]["projects"] == []
    assert built == 1
    inbox.list_page(tmp_path, state="unread")
    inbox.detail(tmp_path, item.item_id)
    inbox.list_page(tmp_path, state="all", limit=10)
    # Before the fix every request (and the detail) constructed its own.
    assert built == 1, built

    # A peer process links the session: a SEPARATE registry instance publishes
    # (temp-write + os.replace), which moves projects/'s mtime. The shared
    # snapshot must pick the link up from its background refresh, inside the
    # 5 s interval, without being rebuilt.
    writer = projects.ProjectRegistry(tmp_path)
    writer.create_project(projects.ProjectEdit(name="perf-proj", title="Perf"), sessions=[SID])
    built_after_writer = built
    shared = inbox.shared_project_registry(tmp_path)
    _wait_for(lambda: shared.projects_for_session(SID), within=4.0)
    page = inbox.list_page(tmp_path, state="all")
    assert page["items"][0]["projects"] == [
        {"key": "perf-proj", "name": "Perf", "status": "active"}
    ]
    one = inbox.detail(tmp_path, item.item_id)
    assert one is not None and one["projects"][0]["key"] == "perf-proj"
    assert built == built_after_writer, "a changed project file needs no rebuild"


def test_a_failed_registry_build_is_not_cached(tmp_path: Path, monkeypatch) -> None:
    from local_operator import projects

    NotificationStore(tmp_path).notify(SID, title="x")
    real_init = projects.ProjectRegistry.__init__
    calls = 0

    def failing_once(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("transient")
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(projects.ProjectRegistry, "__init__", failing_once)
    # Degrades to "no projects" (context, not the item) and retries next time.
    assert inbox.list_page(tmp_path, state="all")["items"][0]["projects"] == []
    inbox.list_page(tmp_path, state="all")
    assert calls == 2


def test_a_read_after_the_interval_serves_the_snapshot_and_refreshes_off_thread(
    tmp_path: Path, monkeypatch
) -> None:
    """QA round 1, Q1: the post-interval re-stat must not run on the request.

    The registry's reload is GATED and records its thread. A read after the
    interval must return the CURRENT snapshot while that reload cannot yet
    have finished, the reload must run on the refresher thread, and the change
    it picks up must then be served.

    The gate replaces a 0.6 s sleep measured against `elapsed < 0.3`: that
    ceiling crossed on a runner that stalled the read by 300 ms with the
    off-thread code intact (docs/TEST_TIME_ASSERTIONS.md). "The reload had not
    finished when the read answered" is ordering, which load cannot invert.
    """
    from local_operator import projects

    shared = inbox.shared_project_registry(tmp_path)
    assert shared.projects_for_session(SID) == []
    reload_threads: list[int] = []
    started = threading.Event()
    gate = threading.Event()
    reloaded = threading.Event()
    real_refresh = projects.ProjectRegistry.refresh

    def gated_refresh(self) -> None:
        reload_threads.append(threading.get_ident())
        started.set()
        # Bounded only so a mutant that reloads on the request finishes (and
        # fails below) rather than hanging; a correct read never waits on it.
        gate.wait(10.0)
        real_refresh(self)
        reloaded.set()

    # Gated BEFORE the change lands: the refresher thread ticks on its own, and
    # under CPU starvation a tick between the write and the patch reloaded the
    # change for real, so the read served it and the old arm failed on
    # `served == []` with the off-thread code intact.
    monkeypatch.setattr(projects.ProjectRegistry, "refresh", gated_refresh)
    # An in-place-equivalent change the directory mtime alone would also
    # catch; the interval is what is under test, so expire it explicitly.
    projects.ProjectRegistry(tmp_path).create_project(
        projects.ProjectEdit(name="late-proj", title="Late"), sessions=[SID]
    )
    rows, dir_mtime, _loaded = shared._snapshot
    shared._snapshot = (rows, dir_mtime, time.monotonic() - 3600)

    try:
        served = shared.projects_for_session(SID)
        reloaded_at_answer = reloaded.is_set()
    finally:
        gate.set()
    assert served == [], "the read serves the snapshot it already has"
    assert not reloaded_at_answer, "the read waited on a reload"
    assert started.wait(5.0), "the read woke the background refresher"
    assert reload_threads and threading.get_ident() not in reload_threads
    _wait_for(lambda: shared.projects_for_session(SID), within=4.0)
    assert [p.name for p in shared.projects_for_session(SID)] == ["late-proj"]


def test_an_idle_refresher_does_not_scan(tmp_path: Path, monkeypatch) -> None:
    """No reads in the active window: the daemon's refresher costs nothing."""
    from local_operator import projects

    shared = inbox.shared_project_registry(tmp_path)
    calls: list[int] = []
    monkeypatch.setattr(projects.ProjectRegistry, "refresh", lambda self: calls.append(1))
    monkeypatch.setattr(inbox, "_REFRESH_TICK_S", 0.05)
    shared._last_read = time.monotonic() - 3600
    rows, dir_mtime, _loaded = shared._snapshot
    shared._snapshot = (rows, dir_mtime, time.monotonic() - 3600)
    # Longer than the tick the refresher is already sleeping (1 s) plus
    # several at the patched rate, all with the snapshot "due".
    time.sleep(1.4)
    assert calls == []


def test_server_startup_warms_the_registry_without_blocking(tmp_path: Path, monkeypatch) -> None:
    """Review R1-1 / QA Q2: ``lop serve`` builds the snapshot off the startup path."""
    release = threading.Event()
    real_init = inbox.SharedProjectRegistry.__init__

    built = threading.Event()

    def gated_init(self, config_dir):
        # The build cannot finish until the test releases it, AFTER the warm
        # has returned -- so "the warm returned before its build finished" is
        # ordering, not the `< 0.2 s` wall ceiling this replaced, which a
        # loaded runner crosses with the warm still off-thread
        # (docs/TEST_TIME_ASSERTIONS.md). The 10 s only bounds a mutant that
        # joins the build: it finishes then, and fails below.
        release.wait(10.0)
        real_init(self, config_dir)
        built.set()

    monkeypatch.setattr(inbox.SharedProjectRegistry, "__init__", gated_init)
    try:
        thread = inbox.warm_shared_project_registry(tmp_path)
        built_at_return = built.is_set()
    finally:
        release.set()
    assert not built_at_return, "the warm must not wait on the build"
    assert thread.daemon
    thread.join(5.0)
    assert str(Path(tmp_path)) in inbox._SHARED_REGISTRIES


def test_a_failed_warm_is_not_cached(tmp_path: Path, monkeypatch) -> None:
    def failing_init(self, config_dir):
        raise OSError("transient")

    monkeypatch.setattr(inbox.SharedProjectRegistry, "__init__", failing_init)
    inbox.warm_shared_project_registry(tmp_path).join(5.0)
    assert str(Path(tmp_path)) not in inbox._SHARED_REGISTRIES


def test_the_server_lifespan_starts_the_warm(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from local_operator.server.app import app

    warmed: list[Path] = []
    monkeypatch.setattr(inbox, "warm_shared_project_registry", lambda root: warmed.append(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", SYNTHETIC_TOKEN)
    with TestClient(app, headers={"Host": "127.0.0.1:1111"}):
        # The same root the notifications routes read (``_config_dir``), so
        # the warmed snapshot is the one the first request finds.
        served_root = Path(app.state.config_manager.config_dir)
    assert warmed == [served_root] or [Path(w) for w in warmed] == [served_root]


# ---------------------------------------------------------------------------
# One open-asks read per request
# ---------------------------------------------------------------------------


def test_a_list_page_and_a_patch_read_the_open_asks_once(tmp_path: Path, monkeypatch) -> None:
    _open_ask(tmp_path)
    store = NotificationStore(tmp_path)
    item = store.notify(SID, title="t")
    reads = 0
    real = inbox.open_asks

    def counted(*args, **kwargs):
        nonlocal reads
        reads += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(inbox, "open_asks", counted)
    page = inbox.list_page(tmp_path, state="unread")
    assert reads == 1, reads  # was 2: badge figures + waiting group
    assert page["waiting_count"] == 1 and len(page["waiting"]) == 1
    reads = 0
    result = inbox.apply_patch(tmp_path, "read", ids=[{"id": item.item_id, "revision": 1}])
    assert reads == 1, reads  # was 2: open refs + badge
    assert result["changed"] == [item.item_id] and result["waiting_count"] == 1


# ---------------------------------------------------------------------------
# session_counts: the app's whole-store walk as one grouped read
# ---------------------------------------------------------------------------


def _ui_walk(client, through_seq: int) -> dict[str, int]:
    """The app's ``readSessionDismissCounts``, verbatim in rule."""
    counts: dict[str, int] = {}
    cursor = None
    while True:
        params = {"state": "all", "source": "notify", "limit": 100, "through_seq": through_seq}
        if cursor:
            params["cursor"] = cursor
        page = client.get(URL, headers=AUTH, params=params).json()["result"]
        for row in page["items"]:
            if not row["dismissed"] and row["source"] != "ask":
                counts[row["session"]["id"]] = counts.get(row["session"]["id"], 0) + 1
        cursor = page["next_cursor"]
        if not cursor:
            return counts


def test_session_counts_match_the_app_walk_and_ignore_page_filters(client, tmp_path: Path) -> None:
    _open_ask(tmp_path)  # an open ask is never counted
    store = NotificationStore(tmp_path)
    store.notify(SID, title="unread one", priority="low")
    read = store.notify(SID, title="read one")
    store.apply("read", ids=[(read.item_id, 1)])
    gone = store.notify(SID, title="dismissed")
    store.apply("dismiss", ids=[(gone.item_id, 1)])
    for n in range(3):
        store.notify(OTHER, title=f"other {n}", priority="high")
    store.notify(PSEUDO, title="repair", priority="high")
    only_dismissed = store.notify("c3" * 6, title="only dismissed")
    store.apply("dismiss", ids=[(only_dismissed.item_id, 1)])

    # Filters and paging on the page do NOT narrow the counts.
    answer = client.get(
        URL,
        headers=AUTH,
        params={
            "include_session_counts": "true",
            "state": "unread",
            "priority": "high",
            "limit": 1,
        },
    ).json()["result"]
    # SID's unread row is ``priority="low"`` (badge-silent), so ``undismissed``
    # still reports 2 for "Dismiss all from this conversation" while badge
    # ``unread`` reports 0.
    expected = {
        SID: {"undismissed": 2, "unread": 0},
        OTHER: {"undismissed": 3, "unread": 3},
        PSEUDO: {"undismissed": 1, "unread": 1},
    }
    assert answer["session_counts"] == expected
    walk = _ui_walk(client, answer["high_water"])
    assert {sid: c["undismissed"] for sid, c in answer["session_counts"].items()} == walk

    # Absent unless asked for: the field is additive.
    assert "session_counts" not in client.get(URL, headers=AUTH).json()["result"]


def test_agent_unread_clock_is_not_the_global_badge_or_a_park(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    # Badge-silent `low` notifications must NOT lift a session into Unread.
    store.notify(SID, title="Quiet note", key="quiet", priority="low", now=50)
    direct = store.notify(SID, title="Callout", key="build", priority="normal", now=100)
    for key in ("gate:approval:1", "team-bridge-held", "remote-notice:d:s:remote-ask:a"):
        store.notify(SID, title=key, key=key, now=200)
    store.notify(OTHER, title="Remote", key="remote-notice:d:s:build", now=300)
    answer = inbox.list_page(tmp_path, state="all", include_session_counts=True)
    assert answer["agent_unread_at_ms"] == {SID: 100, OTHER: 300}
    assert answer["agent_urgent_at_ms"] == {}
    store.apply("read", ids=[(direct.item_id, 1)])
    assert store.session_facts()[1] == {OTHER: 300}


def test_session_attention_facts_separates_low_normal_and_high_priorities(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    low = store.notify(SID, title="Quiet", key="k-low", priority="low", now=100)
    normal = store.notify(SID, title="Update", key="k-norm", priority="normal", now=200)
    urgent = store.notify(SID, title="Disk full", key="k-high", priority="high", now=300)
    # System/gate/remote-ask rows stay out of agent_unread & agent_urgent even at priority="high".
    store.notify(OTHER, title="Gate", key="gate:approval:9", priority="high", now=350)
    store.notify(
        OTHER, title="Remote ask", key="remote-notice:d:s:remote-ask:x", priority="high", now=360
    )
    # Forwarded remote high-priority notice lifts agent_urgent as well as agent_unread.
    remote_high = store.notify(
        OTHER, title="Remote urgent", key="remote-notice:d:s:alert", priority="high", now=400
    )

    counts, unread_at, urgent_at = store.session_attention_facts()
    assert counts[SID] == {"undismissed": 3, "unread": 2}
    assert unread_at == {SID: 300, OTHER: 400}
    assert urgent_at == {SID: 300, OTHER: 400}

    answer = inbox.list_page(tmp_path, state="all", include_session_counts=True)
    assert answer["agent_unread_at_ms"] == {SID: 300, OTHER: 400}
    assert answer["agent_urgent_at_ms"] == {SID: 300, OTHER: 400}

    # Reading the high-priority item removes urgent while leaving normal unread.
    store.apply("read", ids=[(urgent.item_id, 1)])
    _, unread_at, urgent_at = store.session_attention_facts()
    assert unread_at == {SID: 200, OTHER: 400}
    assert urgent_at == {OTHER: 400}

    # Reading normal leaves only `low`, which stays out of agent_unread.
    store.apply("read", ids=[(normal.item_id, 1)])
    _, unread_at, urgent_at = store.session_attention_facts()
    assert SID not in unread_at
    assert SID not in urgent_at
    assert low.priority == "low"
    assert remote_high.priority == "high"

    # Read-only helpers for push_worker: high_water, high_priority_since, get_item.
    # high_priority_since returns only unread, undismissed priority='high' items.
    hw = store.high_water()
    assert hw >= 6
    rows = store.high_priority_since(0)
    ids = {r["id"] for r in rows}
    assert urgent.item_id not in ids
    assert remote_high.item_id in ids
    assert all(r["priority"] == "high" for r in rows)
    assert store.high_priority_since(hw) == []
    # Single-snapshot high_priority_since_with_high_water pairs rows + high_water
    # so callers can advance past trailing non-high / read rows safely.
    snap_rows, snap_hw = store.high_priority_since_with_high_water(0)
    assert snap_hw == hw
    assert [r["id"] for r in snap_rows] == [r["id"] for r in rows]
    store.notify(SID, title="Quiet trailing normal", priority="normal")
    empty_rows, after_normal_hw = store.high_priority_since_with_high_water(hw)
    assert empty_rows == []
    assert after_normal_hw == store.high_water() > hw
    fetched = store.get_item(urgent.item_id)
    assert fetched is not None and fetched["id"] == urgent.item_id and fetched["read_rev"] == 1
    assert store.get_item("nonexistent-id") is None


def test_session_counts_are_taken_at_the_responses_high_water(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    store.notify(SID, title="before")
    _, high_water = store.counts()
    store.notify(SID, title="after the boundary")
    page = inbox.list_page(
        tmp_path, state="all", through_seq=high_water, include_session_counts=True
    )
    assert page["high_water"] == high_water
    assert page["session_counts"] == {SID: {"undismissed": 1, "unread": 1}}


def test_session_counts_on_a_store_that_does_not_exist_is_empty(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    assert store.session_counts() == {}
    assert not store.path.exists()


def test_changes_since_with_high_water_reads_all_states_without_creating_store(
    tmp_path: Path,
) -> None:
    absent = NotificationStore(tmp_path)
    assert absent.changes_since_with_high_water(0) == ([], 0)
    assert absent.read_state_marks_with_high_water() == ({}, 0)
    assert not absent.path.exists(), "read-only sync helpers must never create notifications.db"

    store = NotificationStore(tmp_path)
    normal = store.notify(SID, title="Normal", key="k-n", priority="normal")
    low = store.notify(SID, title="Low", key="k-l", priority="low")
    high = store.notify(OTHER, title="High", key="k-h", priority="high")

    # Page with limit=2 while another write lands between pages: ordered seq
    # cursor paging never drops or duplicates rows across the moving boundary.
    page1, hw1 = store.changes_since_with_high_water(0, limit=2)
    assert [row["id"] for row in page1] == [normal.item_id, low.item_id]
    extra = store.notify(OTHER, title="Later", key="k-later", priority="low")
    page2, _ = store.changes_since_with_high_water(int(page1[-1]["seq"]), limit=2)
    page3, hw3 = store.changes_since_with_high_water(int(page2[-1]["seq"]), limit=2)
    combined = page1 + page2 + page3
    assert [row["id"] for row in combined] == [
        normal.item_id,
        low.item_id,
        high.item_id,
        extra.item_id,
    ]
    assert hw1 == 3 and hw3 == 4
    for row in combined:
        for key in ("id", "session_id", "seq", "priority", "revision", "read_rev", "dismissed_at"):
            assert key in row

    # Read + dismiss move seq and are visible to changes_since (unlike
    # high_priority_since, which filters them out).
    assert store.changes_since_with_high_water(hw3) == ([], hw3)
    store.apply("read", ids=[(normal.item_id, normal.revision)])
    store.apply("dismiss", ids=[(low.item_id, low.revision)])
    rows, hw = store.changes_since_with_high_water(hw3)
    assert len(rows) == 2
    by_id = {row["id"]: row for row in rows}
    assert by_id[normal.item_id]["read_rev"] == normal.revision
    assert by_id[low.item_id]["dismissed_at"] is not None
    assert hw == store.high_water() == int(rows[-1]["seq"])
    # Unbounded-state cursor starting at 0 sees read/dismissed rows too.
    all_rows, _ = store.changes_since_with_high_water(0, limit=50)
    all_ids = {normal.item_id, low.item_id, high.item_id, extra.item_id}
    assert {row["id"] for row in all_rows} == all_ids


def test_read_state_marks_with_high_water_tracks_boolean_verdicts(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    item = store.notify(SID, title="v1", key="k-read", priority="normal", body_md="one")
    marks, hw = store.read_state_marks_with_high_water()
    assert marks == {item.item_id: (False, False)}
    assert hw == item.seq

    store.apply("read", ids=[(item.item_id, 1)])
    marks, _ = store.read_state_marks_with_high_water()
    assert marks[item.item_id] == (True, False)

    store.apply("dismiss", ids=[(item.item_id, 1)])
    marks, _ = store.read_state_marks_with_high_water()
    assert marks[item.item_id] == (True, True)

    # Content update on an already-read item bumps revision past read_rev WITHOUT
    # changing raw read_rev: the boolean verdict flips back to unread.
    store.notify(SID, title="v2", key="k-read", priority="normal", body_md="two")
    updated = store.get_by_key(SID, "k-read")
    assert updated is not None and updated["revision"] == 2 and updated["read_rev"] == 1
    marks, _ = store.read_state_marks_with_high_water()
    assert marks[item.item_id] == (False, True)


# ---------------------------------------------------------------------------
# Session-id grammar: 12 hex + the allowlisted core pseudo-sessions only
# ---------------------------------------------------------------------------


def test_the_repair_writer_files_under_an_allowlisted_pseudo_session() -> None:
    from local_operator.network.credentials import repair_inbox

    assert repair_inbox.SESSION_ID in PSEUDO_SESSION_IDS


def test_dismiss_all_from_a_pseudo_session_is_accepted(client, tmp_path: Path) -> None:
    """Reproduces "Invalid desktop operation": this PATCH was a 422 before."""
    store = NotificationStore(tmp_path)
    repair = store.notify(PSEUDO, title="Repair the mesh credential")
    kept = store.notify(SID, title="unrelated")
    page = client.get(URL, headers=AUTH, params={"state": "all", "session_id": PSEUDO})
    assert page.status_code == 200, page.text
    listed = page.json()["result"]
    assert [row["id"] for row in listed["items"]] == [repair.item_id]
    response = client.patch(
        URL,
        headers=AUTH,
        json={
            "op": "dismiss",
            "session_id": PSEUDO,
            "through_seq": listed["high_water"],
            "observed": listed["observed"],
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"]["changed"] == [repair.item_id]
    kept_row = store.get(kept.item_id)
    assert kept_row is not None
    assert kept_row["dismissed"] is False
    preview = client.get(
        URL,
        headers=AUTH,
        params={"preview": "true", "state": "all", "count_session_ids": [PSEUDO, SID]},
    )
    assert preview.status_code == 200, preview.text


@pytest.mark.parametrize(
    "junk",
    [
        "network-credentialsx",
        "xnetwork-credentials",
        "NETWORK-CREDENTIALS",
        "network",
        "a1a1a1a1a1a1a1",
        "a1a1a1a1a1",
        "../etc",
        "network-credentials\n",
    ],
)
def test_other_session_ids_stay_refused(client, junk: str) -> None:
    assert client.get(URL, headers=AUTH, params={"session_id": junk}).status_code == 422
    assert (
        client.get(
            URL, headers=AUTH, params={"preview": "true", "count_session_ids": [junk]}
        ).status_code
        == 422
    )
    body = {"op": "dismiss", "session_id": junk, "through_seq": 1, "observed": []}
    assert client.patch(URL, headers=AUTH, json=body).status_code == 422


def test_the_relay_query_model_shares_the_grammar_and_the_counts_flag() -> None:
    from pydantic import ValidationError

    from local_operator.server.routes.desktop_notifications import NotificationsQuery

    query = NotificationsQuery.model_validate(
        {"session_id": PSEUDO, "include_session_counts": "true"}
    )
    assert query.session_id == PSEUDO and query.include_session_counts is True
    with pytest.raises(ValidationError):
        NotificationsQuery.model_validate({"session_id": "network-credentialsx"})


def test_open_asks_requests_open_only_without_nested_row_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """inbox.open_asks passes open_only=True, copy_rows=False to ask_store.index_asks."""
    from local_operator.asks import store as ask_store

    seen: list[dict[str, object]] = []
    real_index_asks = ask_store.index_asks

    def spy_index_asks(*args, **kwargs):
        seen.append(dict(kwargs))
        return real_index_asks(*args, **kwargs)

    monkeypatch.setattr(ask_store, "index_asks", spy_index_asks)
    assert inbox.open_asks(tmp_path) == []
    assert seen == [{"include_orphans": True, "open_only": True, "copy_rows": False}]
