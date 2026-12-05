"""Structural invariant tests for WS5b/WS6a derived indexes, stat-cached stores, & catalog."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from local_operator import resume
from local_operator.aida import state as aida_state
from local_operator.asks import store as ask_store
from local_operator.monitors import store as monitor_store
from local_operator.server.utils import settings_intents
from local_operator.session import catalog, placement, session_tags
from local_operator.session.attention import AttentionStore
from local_operator.wakes import goals as wake_goals
from local_operator.wakes import store as wake_store


def _make_session_dir(root: Path, sid: str, *, text: str = "hello") -> Path:
    session_dir = root / "sessions" / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    transcript = session_dir / "transcript.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": f"q-{sid}"}]},
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "payload": {"role": "assistant", "content": [{"type": "text", "text": text}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return session_dir


# ---------------------------------------------------------------------------
# 1. Flat derived index for settings_intents
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_settings_intents_flat_index_o_active_and_read_only_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After backfill, ``sessions_with_intents`` scans only ``settings-intents/`` (never
    ``sessions/``), creates nothing on reads before migration, and cleans up markers
    when slots are cleared."""
    for idx in range(200):
        (tmp_path / "sessions" / f"{idx:012x}").mkdir(parents=True, exist_ok=True)

    active_local = f"{1:012x}"
    active_peer = "beefcafe0001"
    (tmp_path / "peer-session-intents" / active_peer).mkdir(parents=True, exist_ok=True)

    doc_payload = {
        "schema": settings_intents.SCHEMA,
        "generation": 1,
        "slots": {
            "fast": {
                "kind": "fast",
                "value": True,
                "effort": None,
                "request_id": "r1",
                "generation": 1,
                "base": False,
                "state": "pending",
                "attempts": 0,
            }
        },
        "seen": {"r1": "fast"},
    }
    # Hand-write both files directly on disk to simulate pre-upgrade fixtures.
    (tmp_path / "sessions" / active_local / settings_intents.INTENT_FILE).write_text(
        json.dumps(doc_payload), encoding="utf-8"
    )
    (tmp_path / "peer-session-intents" / active_peer / settings_intents.INTENT_FILE).write_text(
        json.dumps(doc_payload), encoding="utf-8"
    )

    store = settings_intents.IntentStore(tmp_path)
    assert not store.is_migrated()

    # Before migration: fallback glob finds both AND creates nothing on disk.
    assert store.sessions_with_intents() == sorted([active_local, active_peer])
    assert not store.index_dir.exists(), "read-only call must create nothing"

    # Run lifecycle resume (backfill creates .migrated-v1 + active markers).
    class _NoopDriver:
        async def current(self, session_id: str) -> settings_intents.Current:
            return settings_intents.Current()

        async def apply(
            self, session_id: str, kind: str, value: Any, effort: str | None, *, request_id: str
        ) -> settings_intents.Outcome:
            return settings_intents.Outcome("retry", "runtime_busy", "busy")

    applier = settings_intents.SettingsApplier(tmp_path, _NoopDriver())
    applier._closed = True  # prevent background workers from firing
    armed = await applier.resume()
    assert armed == 2
    assert store.is_migrated()
    assert store.marker_path(active_local).is_file()
    assert store.marker_path(active_peer).is_file()

    # After migration: sessions_with_intents() must NEVER touch sessions/ via glob or scandir!
    real_scandir = os.scandir
    real_glob = Path.glob
    sessions_root = tmp_path / "sessions"

    def guard_scandir(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, Path)) and Path(path) == sessions_root:
            raise AssertionError("sessions_with_intents scanned sessions/ after migration")
        return real_scandir(path, *args, **kwargs)

    def guard_glob(self: Path, pattern: str, *args: Any, **kwargs: Any) -> Any:
        if self == sessions_root:
            raise AssertionError("sessions_with_intents globbed sessions/ after migration")
        return real_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", guard_scandir)
    monkeypatch.setattr(Path, "glob", guard_glob)

    assert store.sessions_with_intents() == sorted([active_local, active_peer])

    # Stale marker whose authoritative file vanished is skipped WITHOUT mutating disk on read.
    stale_id = "deadbeef0000"
    store.marker_path(stale_id).write_bytes(b"")
    assert store.sessions_with_intents() == sorted([active_local, active_peer])
    assert store.marker_path(stale_id).is_file(), "read must not unlink stale marker"

    # Clearing all slots via save() unlinks the active marker.
    store.save(active_local, {"schema": settings_intents.SCHEMA, "generation": 2, "slots": {}})
    assert not store.marker_path(active_local).exists()
    assert store.sessions_with_intents() == [active_peer]

    # Saving a new active slot re-creates the marker after authoritative write.
    store.save(active_local, doc_payload)
    assert store.marker_path(active_local).is_file()
    assert (tmp_path / "sessions" / active_local / settings_intents.INTENT_FILE).is_file()
    assert store.sessions_with_intents() == sorted([active_local, active_peer])


# ---------------------------------------------------------------------------
# 2. Flat derived index for wakes/goals + write_goal_record mtime preservation
# ---------------------------------------------------------------------------


def _make_due_goal(root: Path, sid: str, *, hand_written: bool = False) -> Path:
    session_dir = _make_session_dir(root, sid)
    doc = {
        "status": "active",
        "goal": f"Finish {sid}",
        "token": f"tok-{sid}",
        "judge": {"state": "waiting", "verdict": "continue", "run": 1, "failures": 0},
    }
    if hand_written:
        (session_dir / resume.GOAL_SIDECAR_NAME).write_text(json.dumps(doc), encoding="utf-8")
    else:
        resume.write_goal_record(session_dir, doc)
    old = time.time() - wake_goals.GOAL_RETRY_S - 5
    os.utime(session_dir / resume.GOAL_SIDECAR_NAME, (old, old))
    return session_dir


def test_wakes_goals_flat_index_o_active_fallback_and_mtime_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``write_goal_record`` preserves ``session_dir`` mtime while mirroring active goals
    into ``wakes/goals/``; ``goals.candidates`` scans O(active) once backfilled and falls
    back cleanly on hand-written unmigrated fixtures."""
    for idx in range(200):
        (tmp_path / "sessions" / f"{idx:012x}").mkdir(parents=True, exist_ok=True)

    g1 = "aaaa00000001"
    g2 = "aaaa00000002"
    # Hand-write g1 (pre-upgrade / fixture) and write g2 through write_goal_record.
    _make_due_goal(tmp_path, g1, hand_written=True)
    d2 = _make_session_dir(tmp_path, g2)
    mtime_before = d2.stat().st_mtime
    time.sleep(0.02)
    resume.write_goal_record(
        d2,
        {
            "status": "active",
            "goal": "Ship g2",
            "token": "tok-g2",
            "judge": {"state": "waiting", "verdict": "continue", "run": 1, "failures": 0},
        },
    )
    assert d2.stat().st_mtime == mtime_before, "write_goal_record must preserve session_dir mtime"
    old = time.time() - wake_goals.GOAL_RETRY_S - 5
    os.utime(d2 / resume.GOAL_SIDECAR_NAME, (old, old))
    assert (wake_goals.goals_index_dir(tmp_path) / f"{g2}.json").is_file()

    # Before backfill (.indexed-v1 absent): fallback glob finds BOTH g1 and g2.
    assert not wake_goals.is_goal_index_ready(tmp_path)
    before = wake_goals.candidates(tmp_path, {})
    assert sorted(row[0] for row in before) == [g1, g2]

    # Run supervisor backfill -> populates g1 marker + stamps .indexed-v1.
    wake_goals.backfill_goal_index(tmp_path)
    assert wake_goals.is_goal_index_ready(tmp_path)
    assert (wake_goals.goals_index_dir(tmp_path) / f"{g1}.json").is_file()
    assert (wake_goals.goals_index_dir(tmp_path) / f"{g2}.json").is_file()

    # After backfill: candidates() must NEVER glob or scandir sessions/!
    sessions_root = tmp_path / "sessions"
    real_scandir = os.scandir
    real_glob = Path.glob

    def guard_scandir(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, Path)) and Path(path) == sessions_root:
            raise AssertionError("goals.candidates scanned sessions/ after backfill")
        return real_scandir(path, *args, **kwargs)

    def guard_glob(self: Path, pattern: str, *args: Any, **kwargs: Any) -> Any:
        if self == sessions_root:
            raise AssertionError("goals.candidates globbed sessions/ after backfill")
        return real_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", guard_scandir)
    monkeypatch.setattr(Path, "glob", guard_glob)

    after = wake_goals.candidates(tmp_path, {})
    assert sorted(row[0] for row in after) == [g1, g2]

    # Marking g2 done preserves session_dir mtime and unlinks its marker.
    mtime_done_before = d2.stat().st_mtime
    time.sleep(0.02)
    resume.write_goal_record(d2, {"status": "done", "goal": "Ship g2", "token": "tok-g2"})
    assert d2.stat().st_mtime == mtime_done_before
    assert not (wake_goals.goals_index_dir(tmp_path) / f"{g2}.json").exists()
    assert [row[0] for row in wake_goals.candidates(tmp_path, {})] == [g1]


# ---------------------------------------------------------------------------
# 3. Stat-cached control stores (wakes, monitors, asks)
# ---------------------------------------------------------------------------


def test_control_stores_cache_hits_inplace_invalidation_and_defensive_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2nd read parses 0 unchanged files; in-place edit invalidates immediately;
    caller mutations never corrupt the cache."""
    # Empty config dir reads create nothing.
    assert wake_store.read_index(tmp_path) == {}
    assert monitor_store.read_index(tmp_path) == {}
    assert ask_store.read_index(tmp_path) == {}
    assert not (tmp_path / "wakes").exists()
    assert not (tmp_path / "monitors").exists()
    assert not (tmp_path / "asks").exists()

    # Seed 2 entries in each store.
    _make_session_dir(tmp_path, "s1")
    _make_session_dir(tmp_path, "s2")
    now = ask_store.now_ms()
    for sid in ("s1", "s2"):
        wake_store.write_entry(
            tmp_path,
            sid,
            cwd=str(tmp_path),
            schedules=[{"id": "w1", "next_due_at": now + 60_000}],
        )
        monitor_store.write_entry(
            tmp_path,
            sid,
            cwd=str(tmp_path),
            monitors=[{"id": "m1", "every_ms": 60_000, "next_due_at": now + 60_000}],
        )
        ask_store.write_entry(
            tmp_path,
            sid,
            cwd=str(tmp_path),
            asks=[
                {
                    "ask_id": "a-1111",
                    "status": ask_store.STATUS_OPEN,
                    "created_at": now,
                    "expires_at": now + 3_600_000,
                    "timeout_s": 3600,
                    "urgent": False,
                    "delivered": False,
                    "questions": [],
                }
            ],
        )

    # Clear caches to start from a deterministic cold state.
    wake_store._dir_cache().clear()
    monitor_store._dir_cache().clear()
    ask_store._dir_cache().clear()

    real_json_load = json.load
    loads = 0

    def counting_json_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal loads
        loads += 1
        return real_json_load(*args, **kwargs)

    monkeypatch.setattr(json, "load", counting_json_load)

    # Cold reads parse 2 files per store.
    w1 = wake_store.read_index(tmp_path)
    assert loads == 2
    loads = 0
    m1 = monitor_store.read_index(tmp_path)
    assert loads == 2
    loads = 0
    a1 = ask_store.read_index(tmp_path, now=now)
    assert loads == 2

    # Mutate returned nested structures in all three stores.
    w1["s1"]["schedules"].append({"id": "poison"})
    m1["s1"]["monitors"].clear()
    a1["s1"]["asks"].append({"ask_id": "a-poison"})

    # Warm reads parse ZERO files AND return uncorrupted copies.
    loads = 0
    w2 = wake_store.read_index(tmp_path)
    m2 = monitor_store.read_index(tmp_path)
    a2 = ask_store.read_index(tmp_path, now=now)
    assert loads == 0
    assert len(w2["s1"]["schedules"]) == 1
    assert len(m2["s1"]["monitors"]) == 1
    assert len(a2["s1"]["asks"]) == 1

    # Negative control: in-place edit (same inode) invalidates ONLY the edited entry.
    for store_mod, path, field_key, mutated in (
        (
            wake_store,
            wake_store.entry_path(tmp_path, "s2"),
            "schedules",
            [
                {"id": "w1", "next_due_at": now + 120_000},
                {"id": "w2", "next_due_at": now + 180_000},
            ],
        ),
        (
            monitor_store,
            monitor_store.entry_path(tmp_path, "s2"),
            "monitors",
            [
                {"id": "m1", "every_ms": 60_000, "next_due_at": now + 120_000},
                {"id": "m2", "every_ms": 60_000, "next_due_at": now + 180_000},
            ],
        ),
        (
            ask_store,
            ask_store.entry_path(tmp_path, "s2"),
            "asks",
            [
                {
                    "ask_id": "a-2222",
                    "status": ask_store.STATUS_OPEN,
                    "created_at": now + 1,
                    "expires_at": now + 7_200_000,
                    "timeout_s": 7200,
                    "urgent": True,
                    "delivered": False,
                    "questions": [],
                }
            ],
        ),
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload[field_key] = mutated
        ino = path.stat().st_ino
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, separators=(",", ":")))
        assert path.stat().st_ino == ino

        loads = 0
        refreshed = (
            store_mod.read_index(tmp_path, now=now)
            if store_mod is ask_store
            else store_mod.read_index(tmp_path)
        )
        assert loads == 1, f"expected exactly 1 re-parse on in-place edit for {store_mod.__name__}"
        assert refreshed["s2"][field_key] == mutated


# ---------------------------------------------------------------------------
# 4. Sidecar stat caches + single scandir + CatalogPage.attention_by_id
# ---------------------------------------------------------------------------


def test_sidecar_readers_are_stat_cached_and_defensively_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "a1b2c3d4e5f6"
    sdir = _make_session_dir(tmp_path, sid, text="initial reply")

    # Seed attachment, mesh stamp, aida state, and session tags.
    digest = "a" * 64
    resume.write_session_attachment(
        sdir,
        team="lopdev",
        agent="coder",
        goal="fast",
        skill_manifest={"a": digest},
        skill_manifest_pinned=True,
    )
    placement.write_stamp(
        tmp_path,
        placement.MeshStamp(
            session_id=sid,
            network_id="n_1",
            home_device="d_home",
            placement=placement.SessionPlacement(
                mode="local", network_id="n_1", home_device="d_home"
            ),
            origin={"kind": "user"},
            replicas=["d_peer"],
        ),
    )
    aida_state.write_state(tmp_path, {"session_id": sid, "created_at": 1})
    cats = session_tags.write_categories(tmp_path, [(None, "Ops"), (None, "Urgent")])
    session_tags.set_entity_tags(
        tmp_path, "session", sid, [cats[0]["id"], cats[1]["id"]], cats[0]["id"]
    )

    # Warm all caches once.
    att1 = resume.read_session_attachment(sdir)
    assert att1 is not None and att1.skill_manifest == {"a": digest}
    assert att1.skill_manifest is not None
    att1.skill_manifest["a"] = "mutated"

    stamp1 = placement.read_stamp(tmp_path, sid)
    assert stamp1 is not None and stamp1.replicas == ["d_peer"]
    stamp1.replicas.append("mutated")
    stamp1.origin["kind"] = "mutated"

    assert aida_state.is_aida_session(tmp_path, sid) is True
    st1 = aida_state.read_state(tmp_path)
    assert st1 is not None
    st1["session_id"] = "mutated"

    assert resume.session_preview(sdir) == "initial reply"
    cats1 = session_tags.read_categories(tmp_path)
    cats1.append({"id": "0000000000", "name": "Mutated"})
    tags1 = session_tags.read_entity_tags(tmp_path, "session", sid)
    assert tags1["tags"] == [cats[0]["id"], cats[1]["id"]]

    # Count actual file opens across warm calls -> ZERO opens!
    real_read_text = Path.read_text
    real_open = Path.open
    opens = 0

    def counting_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal opens
        opens += 1
        return real_read_text(self, *args, **kwargs)

    def counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        nonlocal opens
        opens += 1
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    monkeypatch.setattr(Path, "open", counting_open)

    att2 = resume.read_session_attachment(sdir)
    assert att2 is not None and att2.skill_manifest == {"a": digest}
    stamp2 = placement.read_stamp(tmp_path, sid)
    assert stamp2 is not None
    assert stamp2.replicas == ["d_peer"] and stamp2.origin == {"kind": "user"}
    assert aida_state.is_aida_session(tmp_path, sid) is True
    assert aida_state.read_state(tmp_path)["session_id"] == sid  # type: ignore[index]
    assert resume.session_preview(sdir) == "initial reply"
    assert len(session_tags.read_categories(tmp_path)) == 2
    assert session_tags.read_entity_tags(tmp_path, "session", sid)["tags"] == [
        cats[0]["id"],
        cats[1]["id"],
    ]
    assert opens == 0, f"expected 0 file opens on warm sidecar caches, saw {opens}"

    # Appending to transcript invalidates session_preview immediately.
    monkeypatch.undo()
    with (sdir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "type": "message",
                    "payload": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "newer reply"}],
                    },
                }
            )
            + "\n"
        )
    assert resume.session_preview(sdir) == "newer reply"

    # Deleting a category invalidates read_entity_tags pruning immediately.
    session_tags.write_categories(tmp_path, [(cats[0]["id"], "Ops")])
    assert session_tags.read_entity_tags(tmp_path, "session", sid)["tags"] == [cats[0]["id"]]


def test_catalogue_page_single_scandir_and_populates_attention_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``catalogue_page`` walks ``sessions/`` ONCE (including desktop drafts) and
    carries ``attention_by_id`` from its single ``AttentionStore.state_many`` call."""
    for idx in range(10):
        _make_session_dir(tmp_path, f"aa000000000{idx}")
    # Also add a transcript-less desktop draft so unlisted_names path is proven.
    draft_id = "dd0000000001"
    draft_dir = tmp_path / "sessions" / draft_id
    draft_dir.mkdir(parents=True, exist_ok=True)
    (draft_dir / "desktop.json").write_text("{}", encoding="utf-8")

    # Record a real completion in attention.db for one session.
    store = AttentionStore(tmp_path / "attention.db")
    store.publish("session/aa0000000000", str(uuid.uuid4()), "entry-1", "complete")

    sessions_root = tmp_path / "sessions"
    real_scandir = os.scandir
    session_scandirs = 0

    def counting_scandir(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
        nonlocal session_scandirs
        if isinstance(path, (str, Path)) and Path(path) == sessions_root:
            session_scandirs += 1
        return real_scandir(path, *args, **kwargs)

    real_state_many = AttentionStore.state_many
    state_many_calls = 0

    def counting_state_many(self: AttentionStore, conversations: Any) -> dict[str, dict[str, Any]]:
        nonlocal state_many_calls
        state_many_calls += 1
        return real_state_many(self, conversations)

    monkeypatch.setattr(os, "scandir", counting_scandir)
    monkeypatch.setattr(AttentionStore, "state_many", counting_state_many)

    page = catalog.catalogue_page(tmp_path, limit=20)
    assert session_scandirs == 1, f"expected 1 scandir(sessions), saw {session_scandirs}"
    assert state_many_calls == 1, f"expected 1 state_many call, saw {state_many_calls}"

    ids = {entry.id for entry in page.entries}
    assert draft_id in ids, "transcript-less desktop draft must survive single-scandir pass"
    assert "aa0000000000" in ids
    # Every returned entry's attention state is present in page.attention_by_id.
    assert set(page.attention_by_id) == ids
    assert page.attention_by_id["aa0000000000"]["unseen"] is True
    assert page.attention_by_id["aa0000000001"]["unseen"] is False
