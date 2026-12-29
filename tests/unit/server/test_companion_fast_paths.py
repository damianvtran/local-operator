"""Companion route fast paths: split/cached registries, SharedProjectRegistry, single-open counts.

Covers Workstream 6c structural invariants:
1. ``GET /v1/desktop/profiles`` constructs 0 ``TeamRegistry``s and
   ``GET /v1/desktop/teams`` constructs 0 ``AgentRegistry``s.
2. ``AgentRegistry`` and ``TeamRegistry`` stat-cache parsed YAML manifests
   (0 re-parses for unchanged files, isolated copies so mutations never corrupt
   cache, immediate invalidation on external edits/deletes).
3. ``/v1/desktop/projects*`` reuses the warmed ``SharedProjectRegistry``
   (0 fresh ``ProjectRegistry`` constructions on warm reads, immediate
   reflection of route mutations and external edits, creates nothing on absent
   ``projects/``).
4. ``/notifications/count`` (and ``notifications.items.counts``) opens
   ``notifications.db`` once inside a single read-only SQLite snapshot
   transaction (0 opens on absent DB), and ``NotificationStore`` memoizes
   ``(realpath, st_dev, st_ino)`` schema/WAL verification cleanly across reads
   and writes while re-verifying replaced DB inodes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
import yaml
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator import agents as agents_mod
from local_operator import projects as projects_mod
from local_operator import teams as teams_mod
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.asks import store as ask_store
from local_operator.config import ConfigManager
from local_operator.notifications import items as inbox
from local_operator.notifications import store as notif_store_mod
from local_operator.notifications.store import NotificationStore, ask_ref
from local_operator.projects import ProjectEdit, ProjectRegistry
from local_operator.server.routes import (
    desktop_notifications,
    desktop_profiles,
    desktop_projects,
)
from local_operator.server.utils.executors import ServerExecutors
from local_operator.teams import TeamEditFields, TeamRegistry

TOKEN = "synthetic-companion-fast-paths-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
SID = "a1b2c3d4e5f6"


@pytest.fixture(autouse=True)
def _cleanup_shared_state():
    """Stop SharedProjectRegistry refresher threads and clear per-process caches."""
    agents_mod._AGENT_YAML_CACHE.clear()
    teams_mod._TEAM_YAML_CACHE.clear()
    yield
    with inbox._SHARED_REGISTRIES_LOCK:
        entries = list(inbox._SHARED_REGISTRIES.values())
        inbox._SHARED_REGISTRIES.clear()
    for entry in entries:
        entry.close()
        entry._thread.join(timeout=5.0)
    agents_mod._AGENT_YAML_CACHE.clear()
    teams_mod._TEAM_YAML_CACHE.clear()


@pytest_asyncio.fixture
async def companion_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", raising=False)

    executors = ServerExecutors(interactive_workers=4, background_workers=2, snapshot_workers=1)
    app = FastAPI()
    app.state.executors = executors
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(desktop_profiles.router)
    app.include_router(desktop_projects.router)
    app.include_router(desktop_notifications.router)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers=HEADERS,
    ) as client:
        yield client, app, tmp_path

    executors.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
# 1. Split AgentRegistry / TeamRegistry on desktop_profiles routes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_profiles_and_teams_routes_only_construct_their_own_registry(
    companion_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/profiles`` builds 0 TeamRegistrys; ``/teams`` builds 0 AgentRegistrys."""
    client, _app, root = companion_client

    # Seed one profile and one team on disk.
    AgentRegistry(root).create_agent(
        AgentEditFields.model_validate({"name": "scout", "description": "Scout"})
    )
    TeamRegistry(root).create_team(TeamEditFields(name="alpha-team", manager="manager"))

    agent_inits = 0
    team_inits = 0
    real_agent_init = AgentRegistry.__init__
    real_team_init = TeamRegistry.__init__

    def count_agent_init(self, *args: Any, **kwargs: Any) -> None:
        nonlocal agent_inits
        agent_inits += 1
        real_agent_init(self, *args, **kwargs)

    def count_team_init(self, *args: Any, **kwargs: Any) -> None:
        nonlocal team_inits
        team_inits += 1
        real_team_init(self, *args, **kwargs)

    monkeypatch.setattr(AgentRegistry, "__init__", count_agent_init)
    monkeypatch.setattr(TeamRegistry, "__init__", count_team_init)

    # /v1/desktop/profiles and /v1/desktop/profiles/{name} -> 0 TeamRegistrys.
    r_profiles = await client.get("/v1/desktop/profiles")
    assert r_profiles.status_code == 200, r_profiles.text
    assert agent_inits == 1 and team_inits == 0

    r_profile = await client.get("/v1/desktop/profiles/scout")
    assert r_profile.status_code == 200, r_profile.text
    assert agent_inits == 2 and team_inits == 0

    # /v1/desktop/teams and /v1/desktop/teams/{name} -> 0 AgentRegistrys.
    r_teams = await client.get("/v1/desktop/teams")
    assert r_teams.status_code == 200, r_teams.text
    assert agent_inits == 2 and team_inits == 1

    r_team = await client.get("/v1/desktop/teams/alpha-team")
    assert r_team.status_code == 200, r_team.text
    assert agent_inits == 2 and team_inits == 2


# ---------------------------------------------------------------------------
# 2. Stat-cached YAML loading in AgentRegistry and TeamRegistry
# ---------------------------------------------------------------------------


def test_agent_registry_stat_caches_yaml_returns_copies_and_invalidates_external_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2nd AgentRegistry load parses 0 unchanged YAML files; external edit re-parses only 1."""
    reg = AgentRegistry(tmp_path)
    created = [
        reg.create_agent(
            AgentEditFields.model_validate({"name": f"role-{i}", "description": f"Desc {i}"})
        )
        for i in range(4)
    ]

    parses = 0
    real_safe_load = yaml.safe_load

    def counting_safe_load(stream: Any) -> Any:
        nonlocal parses
        parses += 1
        return real_safe_load(stream)

    monkeypatch.setattr(agents_mod.yaml, "safe_load", counting_safe_load)

    # Start from a cold YAML cache so the first scan parses all 4 manifests.
    agents_mod._AGENT_YAML_CACHE.clear()
    first = AgentRegistry(tmp_path)
    assert parses == 4

    # Mutate returned AgentData in memory; cached entry must stay isolated.
    first_agent = first.get_agent(created[0].id)
    first_agent.description = "MUTATED-IN-MEMORY"
    first_agent.tags.append("mutated-tag")

    # 2nd scan hits StatFileCache -> 0 YAML parses and untouched copy.
    second = AgentRegistry(tmp_path)
    assert parses == 4
    clean_agent = second.get_agent(created[0].id)
    assert clean_agent.description == "Desc 0"
    assert "mutated-tag" not in clean_agent.tags

    # External edit to ONE agent.yml -> re-parses ONLY that 1 file.
    yml_path = tmp_path / "agents" / created[1].id / "agent.yml"
    raw = real_safe_load(yml_path.read_text(encoding="utf-8"))
    raw["description"] = "Externally Updated Description"
    yml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    third = AgentRegistry(tmp_path)
    assert parses == 5
    assert third.get_agent(created[1].id).description == "Externally Updated Description"


def test_team_registry_stat_caches_yaml_returns_copies_and_invalidates_external_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2nd TeamRegistry load parses 0 unchanged YAML files; external edit re-parses only 1."""
    reg = TeamRegistry(tmp_path)
    created = [
        reg.create_team(
            TeamEditFields(name=f"team-{i}", description=f"Team {i}", manager="manager")
        )
        for i in range(4)
    ]

    parses = 0
    real_safe_load = yaml.safe_load

    def counting_safe_load(stream: Any) -> Any:
        nonlocal parses
        parses += 1
        return real_safe_load(stream)

    monkeypatch.setattr(teams_mod.yaml, "safe_load", counting_safe_load)

    # Start from a cold YAML cache so the first load parses all 4 manifests.
    teams_mod._TEAM_YAML_CACHE.clear()
    first = TeamRegistry(tmp_path)
    assert parses == 4

    # In-place mutation of briefs/description must not corrupt the cached metadata row.
    first_team = first._teams[created[0].id]
    first_team.instructions = "HYDRATED-MUTATION"
    first_team.description = "MUTATED-IN-MEMORY"

    # 2nd load hits StatFileCache -> 0 YAML parses and clean metadata-only copy.
    second = TeamRegistry(tmp_path)
    assert parses == 4
    clean = second._teams[created[0].id]
    assert clean.description == "Team 0"
    assert clean.instructions == ""

    # External edit to ONE team.yml -> re-parses ONLY that 1 file.
    yml_path = tmp_path / "teams" / created[2].id / "team.yml"
    raw = real_safe_load(yml_path.read_text(encoding="utf-8"))
    raw["description"] = "Externally Updated Team Description"
    yml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    third = TeamRegistry(tmp_path)
    assert parses == 5
    assert third._teams[created[2].id].description == "Externally Updated Team Description"


# ---------------------------------------------------------------------------
# 3. SharedProjectRegistry reuse on /v1/desktop/projects*
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_desktop_projects_reuses_shared_registry_and_reflects_all_mutations(
    companion_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read routes reuse SharedProjectRegistry (0 new inits), see mutations, create nothing."""
    client, _app, root = companion_client

    # Absent projects/ directory: GET creates nothing.
    empty = await client.get("/v1/desktop/projects")
    assert empty.status_code == 200
    assert empty.json()["result"]["projects"] == []
    assert not (root / "projects").exists()

    # Create 3 projects through the route.
    ids: list[str] = []
    for name in ("alpha", "beta", "gamma"):
        created = await client.post("/v1/desktop/projects", json={"name": name})
        assert created.status_code == 200
        ids.append(created.json()["result"]["id"])

    # Warm one read so the shared registry snapshot is current.
    assert len((await client.get("/v1/desktop/projects")).json()["result"]["projects"]) == 3

    # Stop and join the background refresher thread before asserting exact
    # synchronous `json.load` counts and performing an in-place `write_text`:
    # the `PATCH` below calls `invalidate()` and wakes
    # `lop-inbox-projects-refresh`, which can otherwise read `ids[1].json`
    # mid-truncate (`O_TRUNC` -> `write`), log a `JSONDecodeError`, and add a
    # second `json.load` call. `registry_for_read()` and `_reload()` remain
    # completely live and synchronous after `close()`.
    shared_reg = inbox.shared_project_registry(root)
    shared_reg.close()
    shared_reg._thread.join(timeout=5.0)
    assert not shared_reg._thread.is_alive()

    inits = 0
    json_loads = 0
    real_init = ProjectRegistry.__init__
    real_json_load = projects_mod.json.load

    def count_init(self, *args: Any, **kwargs: Any) -> None:
        nonlocal inits
        inits += 1
        real_init(self, *args, **kwargs)

    def count_json_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal json_loads
        json_loads += 1
        return real_json_load(*args, **kwargs)

    monkeypatch.setattr(ProjectRegistry, "__init__", count_init)
    monkeypatch.setattr(projects_mod.json, "load", count_json_load)

    # All read routes must construct 0 fresh ProjectRegistrys and perform 0 JSON parses.
    assert (await client.get("/v1/desktop/projects")).status_code == 200
    assert (await client.get("/v1/desktop/projects/search?q=alpha")).status_code == 200
    assert (await client.get("/v1/desktop/projects/timeline")).status_code == 200
    assert (await client.get(f"/v1/desktop/sessions/{SID}/projects")).status_code == 200
    assert (await client.get(f"/v1/desktop/projects/{ids[0]}")).status_code == 200
    assert inits == 0
    assert json_loads == 0

    # Route mutation invalidates immediately -> next GET reflects it (0 fresh constructions).
    patched = await client.patch(
        f"/v1/desktop/projects/{ids[0]}", json={"description": "Updated via PATCH"}
    )
    assert patched.status_code == 200
    detail = await client.get(f"/v1/desktop/projects/{ids[0]}")
    assert detail.json()["result"]["project"]["description"] == "Updated via PATCH"
    assert inits == 0

    # External atomic edit (as every core CLI/TUI writer performs via temp + os.replace,
    # bumping directory mtime) is visible immediately and re-parses ONLY the modified row
    # (not the other 2 unchanged rows!).
    json_loads = 0
    target = root / "projects" / f"{ids[1]}.json"
    raw = json.loads(target.read_text(encoding="utf-8"))
    raw["description"] = "Externally Edited Atomically With Extra Bytes"
    staging = target.with_name(f".{target.name}.tmp")
    staging.write_text(json.dumps(raw), encoding="utf-8")
    os.replace(staging, target)

    listed = await client.get("/v1/desktop/projects")
    assert listed.status_code == 200
    by_id = {row["id"]: row for row in listed.json()["result"]["projects"]}
    assert by_id[ids[1]]["description"] == "Externally Edited Atomically With Extra Bytes"
    assert inits == 0
    assert json_loads == 1  # Only the 1 externally modified project was re-parsed!

    # Warm unchanged read trusts dir_mtime (0 scandir / 0 json.load calls).
    json_loads = 0
    scandirs = 0
    real_scandir = os.scandir

    def count_scandir(*args: Any, **kwargs: Any):
        nonlocal scandirs
        scandirs += 1
        return real_scandir(*args, **kwargs)

    monkeypatch.setattr(os, "scandir", count_scandir)
    assert (await client.get("/v1/desktop/projects")).status_code == 200
    assert scandirs == 0
    assert json_loads == 0

    # Synthetic in-place rewrite (without bumping dir_mtime) is still picked up on
    # force_scan=True or once the calm in-place fallback TTL elapses.
    raw["description"] = "Externally Edited In Place"
    target.write_text(json.dumps(raw), encoding="utf-8")
    shared_reg.registry_for_read(force_scan=True)
    listed_inplace = await client.get("/v1/desktop/projects")
    by_id_inplace = {row["id"]: row for row in listed_inplace.json()["result"]["projects"]}
    assert by_id_inplace[ids[1]]["description"] == "Externally Edited In Place"
    assert json_loads == 1
    monkeypatch.setattr(os, "scandir", real_scandir)

    # External atomic create via a separate process/registry is also visible immediately.
    real_writer = ProjectRegistry.__new__(ProjectRegistry)
    real_init(real_writer, root)
    real_writer.create_project(ProjectEdit(name="external-cli-proj"))
    listed_after = await client.get("/v1/desktop/projects")
    names = {row["name"] for row in listed_after.json()["result"]["projects"]}
    assert "external-cli-proj" in names


# ---------------------------------------------------------------------------
# 4. Single-open /notifications/count & inode schema/WAL memo in NotificationStore
# ---------------------------------------------------------------------------


def _seed_open_ask(root: Path, session_id: str, ask_id: str) -> None:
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
                "questions": [{"question": f"Approve {ask_id}?", "header": "Approve"}],
            }
        ],
    )


@pytest.mark.asyncio
async def test_notifications_count_opens_sqlite_once_and_creates_nothing_when_absent(
    companion_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/notifications/count uses 1 SQLite snapshot open (0 when DB absent)."""
    client, _app, root = companion_client

    opens = 0
    real_connect = notif_store_mod.sqlite3.connect

    def counting_connect(*args: Any, **kwargs: Any):
        nonlocal opens
        opens += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(notif_store_mod.sqlite3, "connect", counting_connect)

    # Absent DB -> 0 SQLite opens and creates nothing.
    empty = await client.get("/v1/desktop/notifications/count")
    assert empty.status_code == 200
    assert empty.json()["result"] == {
        "unread_count": 0,
        "low_unread_count": 0,
        "waiting_count": 0,
        "waiting_unread_count": 0,
        "high_water": 0,
    }
    assert opens == 0
    assert not (root / "notifications.db").exists()

    # Seed 2 unread notifications + 2 open asks (1 marked read, 1 unread).
    store = NotificationStore(root)
    store.notify(SID, title="First", body_md="body 1")
    store.notify(SID, title="Second", body_md="body 2")
    _seed_open_ask(root, SID, "ask_1")
    _seed_open_ask(root, "b2" * 6, "ask_2")
    store.mark_refs([ask_ref(SID, "ask_1")], read=True)

    # Reset counter and hit /v1/desktop/notifications/count -> EXACTLY 1 SQLite open!
    opens = 0
    resp = await client.get("/v1/desktop/notifications/count")
    assert resp.status_code == 200, resp.text
    result = resp.json()["result"]
    assert result["unread_count"] == 2
    assert result["waiting_count"] == 2
    assert result["waiting_unread_count"] == 1
    assert result["high_water"] >= 3
    assert opens == 1, f"expected 1 single-snapshot SQLite open, observed {opens}"


def test_notification_store_memoizes_schema_and_wal_by_inode_and_rechecks_replaced_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified DB inodes skip redundant WAL/schema PRAGMAs; replaced inodes re-verify."""
    store = NotificationStore(tmp_path)
    store.notify(SID, title="Warm inode")

    traced_sql: list[str] = []
    real_connect = notif_store_mod.sqlite3.connect

    def tracing_connect(*args: Any, **kwargs: Any):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(traced_sql.append)
        return conn

    monkeypatch.setattr(notif_store_mod.sqlite3, "connect", tracing_connect)

    # Repeated reads on the already-verified inode skip user_version & table_info.
    traced_sql.clear()
    for _ in range(3):
        unread, _hw, _marks = store.counts_and_ref_states([ask_ref(SID, "ask_x")])
        assert unread == 1
    assert not any("user_version" in sql for sql in traced_sql), traced_sql
    assert not any("table_info" in sql for sql in traced_sql), traced_sql

    # Repeated writes on the already-verified inode skip WAL & sqlite_master / table_info.
    traced_sql.clear()
    store.notify(SID, title="Second write")
    assert not any("journal_mode=WAL" in sql for sql in traced_sql), traced_sql
    assert not any("sqlite_master" in sql for sql in traced_sql), traced_sql
    assert not any("table_info" in sql for sql in traced_sql), traced_sql

    # Negative control: delete DB and plant a pre-migration DB (missing read_surface &
    # delivered_at) at the SAME path -> new inode misses memo and upgrades automatically!
    for suffix in ("", "-wal", "-shm"):
        p = store.path.with_name(store.path.name + suffix) if suffix else store.path
        if p.exists():
            p.unlink()

    with closing(sqlite3.connect(store.path)) as legacy:
        with legacy:
            legacy.execute("""
                CREATE TABLE items (
                  id TEXT PRIMARY KEY,
                  seq INTEGER NOT NULL UNIQUE,
                  session_id TEXT NOT NULL,
                  session_title TEXT NOT NULL DEFAULT '',
                  agent_id TEXT NOT NULL DEFAULT '',
                  team_id TEXT NOT NULL DEFAULT '',
                  priority TEXT NOT NULL,
                  title TEXT NOT NULL,
                  body_md TEXT NOT NULL DEFAULT '',
                  links_json TEXT NOT NULL DEFAULT '[]',
                  key TEXT NOT NULL DEFAULT '',
                  content_hash TEXT NOT NULL,
                  revision INTEGER NOT NULL DEFAULT 1,
                  repeat_count INTEGER NOT NULL DEFAULT 1,
                  anchor_id TEXT NOT NULL DEFAULT '',
                  created_at INTEGER NOT NULL,
                  updated_at INTEGER NOT NULL,
                  read_rev INTEGER NOT NULL DEFAULT 0,
                  read_at INTEGER,
                  read_via TEXT,
                  dismissed_at INTEGER,
                  dismissed_via TEXT,
                  delivered_rev INTEGER NOT NULL DEFAULT 0,
                  delivered_by TEXT
                )
                """)
            legacy.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
            legacy.execute("INSERT INTO meta(k, v) VALUES ('next_seq', '1')")
            legacy.execute(
                "CREATE TABLE ref_state (ref TEXT PRIMARY KEY, read_at INTEGER, seq INTEGER)"
            )
            legacy.execute("PRAGMA user_version=3")

    traced_sql.clear()
    unread, hw, marks = store.counts_and_ref_states([])
    assert (unread, hw, marks) == (0, 0, {})
    assert any("table_info" in sql for sql in traced_sql)
    assert any("ALTER TABLE items ADD COLUMN read_surface" in sql for sql in traced_sql)
    assert any("ALTER TABLE items ADD COLUMN delivered_at" in sql for sql in traced_sql)


def test_notification_store_recovers_from_same_inode_truncation(tmp_path: Path) -> None:
    """In-place truncation (same inode, 0 bytes) evicts memo, reads empty, and heals on write."""
    store = NotificationStore(tmp_path)
    store.notify(SID, title="Before truncate")
    assert store.counts()[0] == 1
    assert store.counts_and_ref_states([ask_ref(SID, "a1")])[0] == 1

    before_stat = store.path.stat()
    with store.path.open("r+b") as fh:
        fh.truncate(0)
    after_stat = store.path.stat()
    assert after_stat.st_dev == before_stat.st_dev
    assert after_stat.st_ino == before_stat.st_ino
    assert after_stat.st_size == 0

    # Read-only paths must report empty cleanly without raising OperationalError
    # or recreating tables on disk.
    assert store.counts() == (0, 0)
    assert store.counts_and_ref_states([ask_ref(SID, "a1")]) == (0, 0, {})
    assert store.path.stat().st_size == 0

    # Subsequent write re-initializes the schema on the same inode and succeeds.
    outcome = store.notify(SID, title="After truncate")
    assert outcome.action == "created"
    assert store.counts()[0] == 1
    assert store.counts_and_ref_states([ask_ref(SID, "a1")])[0] == 1


def test_notification_store_recovers_from_same_inode_schema_reset(tmp_path: Path) -> None:
    """Dropping ``items`` on the same inode invalidates schema_version memo cleanly."""
    store = NotificationStore(tmp_path)
    store.notify(SID, title="Before schema reset")
    assert store.counts()[0] == 1

    before_stat = store.path.stat()
    with closing(sqlite3.connect(store.path)) as raw:
        with raw:
            # Keeps the same inode, non-zero st_size, and user_version == SCHEMA_VERSION,
            # while bumping PRAGMA schema_version and removing ``items``.
            raw.execute("DROP TABLE items")
    after_stat = store.path.stat()
    assert after_stat.st_dev == before_stat.st_dev
    assert after_stat.st_ino == before_stat.st_ino
    assert after_stat.st_size > 0

    # Read-only paths notice PRAGMA schema_version changed, see missing ``items``,
    # and report empty without mutating the file.
    assert store.counts() == (0, 0)
    assert store.counts_and_ref_states([ask_ref(SID, "a1")]) == (0, 0, {})
    with closing(sqlite3.connect(store.path)) as check:
        assert (
            check.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='items'"
            ).fetchone()
            is None
        )

    # Subsequent write detects the missing table, recreates the schema, and succeeds.
    outcome = store.notify(SID, title="After schema reset")
    assert outcome.action == "created"
    assert store.counts()[0] == 1
    assert store.counts_and_ref_states([ask_ref(SID, "a1")])[0] == 1


def test_shared_project_registry_lite_mode_detail_fidelity_o1_sessions_and_zero_mutation_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SharedProjectRegistry uses lite=True, O(1) by_session, single-scan reload, full detail."""
    import os

    from local_operator.projects import MilestoneEdit

    attachment_src = tmp_path / "evidence.txt"
    attachment_src.write_text("proof bytes", encoding="utf-8")

    writer = ProjectRegistry(tmp_path)
    p1 = writer.create_project(
        ProjectEdit(name="alpha-proj", progress="initial update one"),
        sessions=[SID],
    )
    writer.update_project(
        p1.id,
        ProjectEdit(progress="second update with evidence"),
        attachments=[attachment_src],
    )
    p2 = writer.create_project(
        ProjectEdit(name="beta-proj", progress="beta update"),
        coordination_sessions=[SID],
    )

    shared = inbox.shared_project_registry(tmp_path)
    try:
        shared.close()
        shared._thread.join(timeout=5.0)
        reg = shared.registry_for_read()
        assert reg._lite is True

        # Listing rows are lite (updates omitted) while retaining search text.
        listed = {p.id: p for p in reg.list_projects()}
        assert listed[p1.id]._updates_omitted is True
        assert listed[p1.id].updates == []
        assert "initial update one" in listed[p1.id]._updates_search_text
        assert "second update with evidence" in listed[p1.id]._updates_search_text

        # O(1) by_session lookup returns sorted projects for both work & coordination links.
        assert [p.name for p in shared.projects_for_session(SID)] == ["alpha-proj", "beta-proj"]
        assert [p.name for p in reg.projects_for_session(SID)] == ["alpha-proj", "beta-proj"]
        assert SID in shared._by_session

        # Full detail via get_project, get_project_by_name, and project_for_read includes
        # complete updates + attachments, and project_for_read skips scanning projects/.
        scandirs = 0
        real_scandir = os.scandir

        def count_scandir(*args: Any, **kwargs: Any):
            nonlocal scandirs
            scandirs += 1
            return real_scandir(*args, **kwargs)

        monkeypatch.setattr(os, "scandir", count_scandir)
        _r, via_fast = shared.project_for_read(p1.id)
        assert via_fast is not None
        assert scandirs == 0, "id-addressed project_for_read must not scan projects/"
        assert via_fast._updates_omitted is False
        assert len(via_fast.updates) == 2
        assert len(via_fast.updates[1].attachments) == 1
        assert via_fast.updates[1].attachments[0].name == "evidence.txt"

        via_id = reg.get_project(p1.id)
        assert len(via_id.updates) == 2 and len(via_id.updates[1].attachments) == 1
        via_name = reg.get_project_by_name("alpha-proj")
        assert via_name is not None and len(via_name.updates) == 2

        # Mutations on the lite registry must NEVER drop existing updates/attachments.
        reg.update_project(p1.id, ProjectEdit(description="mutated via lite registry"))
        reg.link_session(p1.id, "b2" * 6)
        reg.set_milestone(p1.id, MilestoneEdit(name="m1"))
        reloaded = ProjectRegistry(tmp_path).get_project(p1.id)
        assert reloaded.description == "mutated via lite registry"
        assert len(reloaded.updates) == 2
        assert len(reloaded.updates[1].attachments) == 1
        assert "b2" * 6 in reloaded.sessions
        assert [m.name for m in reloaded.milestones] == ["m1"]

        # Direct save of a lite projection is refused by _save_project_locked.
        lite_row = reg.list_projects()[0]
        assert lite_row._updates_omitted is True
        with pytest.raises(ValueError, match="lite project projection"):
            with reg._persistence_lock():
                reg._save_project_locked(lite_row)

        # Steady unchanged read does 0 directory scans; atomic external edit (or
        # explicit force_scan=True for an in-place write) scans projects/ ONCE (not 3x).
        shared.invalidate()
        shared.registry_for_read()
        scandirs = 0
        shared.registry_for_read()
        assert scandirs == 0, f"expected 0 directory scans when dir_mtime unchanged, got {scandirs}"

        target = tmp_path / "projects" / f"{p2.id}.json"
        raw = json.loads(target.read_text(encoding="utf-8"))
        raw["description"] = "external edit triggering single scan reload"
        staging = target.with_name(f".{target.name}.tmp")
        staging.write_text(json.dumps(raw), encoding="utf-8")
        os.replace(staging, target)

        scandirs = 0
        shared.registry_for_read()
        assert scandirs == 1, f"expected 1 directory scan on dirty reload, got {scandirs}"

        # In-place rewrite without bumping dir_mtime also scans ONCE under force_scan=True.
        raw["description"] = "in-place edit triggering single scan fallback"
        target.write_text(json.dumps(raw), encoding="utf-8")
        scandirs = 0
        shared.registry_for_read(force_scan=True)
        assert scandirs == 1, f"expected 1 directory scan on force_scan reload, got {scandirs}"
    finally:
        shared.close()
