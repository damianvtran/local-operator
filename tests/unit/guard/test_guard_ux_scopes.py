"""Tests for Guard UX discovery, WorkScopeStore v2, guard_work_scope op, CLI, and runtime fixes.

Covers:
1. Lossless SQLite v1 -> v2 WorkScopeStore migration and future-version refusal.
2. Granular team/agent/Chief-of-Staff scope modes + single-destination invariants
   + Chief of Staff exclusion from standalone agents list.
3. Fast discovery: 60s background poller (non-Team zero cost vs Team poll + queue flush)
   and on-demand POST /v1/desktop/guard/check + mobile relay POST /api/guard/check.
4. Granular desktop/mobile wire contracts (populated teams+agents even when not_sharing,
   session bind selector validation).
5. Typed approval op ``guard_work_scope`` (propose -> deny leaves unchanged; propose ->
   signed approve-operation applies exact scope; consent-required refusal when waiting).
6. ``lop guard status|check|settings`` CLI + agent-shell refusal.
7. Auto-bind eligible work sessions by team slug/UUID, agent, and Chief of Staff.
8. Durable ``.guard-buffer.json`` persistence across process restarts + clean wipe on
   Finish / Keep private / Pause + ``lop exec`` batch auto-finish non-failing exit code.
9. Rich zero-content ``guard_trace_v2`` telemetry (provider/model/effort/tokens/cost/
   guardrail counts) + free-text rejection.
10. TUI ``GuardWorkScreen`` granular scope controls and unclipped layout at 60x20 & 80x24.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import stat
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from local_operator import exec_session
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.guard import _trace_recorder as tr
from local_operator.guard import activity as act
from local_operator.guard import cli as guard_cli
from local_operator.guard import consent as C
from local_operator.guard import decisions as gd
from local_operator.guard import ingest
from local_operator.guard import session_scope as SS
from local_operator.guard import surface
from local_operator.guard import v2_queue as V2Q
from local_operator.guard import work_runtime as WR
from local_operator.guard import work_scope as WS
from local_operator.guard import work_scope_op
from local_operator.harness.types import Message, TextContent, ToolCall, Usage
from local_operator.hub_sync import identity as hub_id
from local_operator.hub_sync import provenance as hub_prov
from local_operator.mobile import guard_relay
from local_operator.network import approvals as A
from local_operator.network.credentials import desktop_approval
from local_operator.network.types import MeshRefusal
from local_operator.operator import trust as op_trust
from local_operator.server import app as server_app
from local_operator.server.routes import desktop_approvals as approval_routes
from local_operator.server.routes import desktop_credentials as operation_routes
from local_operator.server.routes import desktop_guard as desktop_guard_routes
from local_operator.session import session as session_mod
from local_operator.session import temporary as temp_mod
from local_operator.teams import TeamEditFields, TeamRegistry
from local_operator.tools import guard_tool
from local_operator.tui.widgets.guard_view import GuardWorkScreen
from tests.unit.network.test_approvals_store import _make_key

ACCOUNT = "acct_ux_scopes"
ORG_A = "tenant_alpha"
ORG_B = "tenant_beta"
TERMS = "sha256:" + "cd" * 32
DESKTOP_BEARER = "desktop-bearer-guard-ux"


class _MemoryKeyStore:
    name = "memory"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def load(self, install_id: str) -> str | None:
        return self.items.get(install_id)

    def store(self, install_id: str, secret_hex: str) -> None:
        self.items[install_id] = secret_hex

    def delete(self, install_id: str) -> None:
        self.items.pop(install_id, None)


def _write_team_catalogue(
    root: Path,
    orgs: list[tuple[str, str, str]],
    *,
    account_id: str = ACCOUNT,
) -> None:
    from local_operator.hub_org import eligibility

    path = eligibility.record_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": eligibility.SCHEMA,
        "base_url": eligibility._configured_base_url(root),
        "checked_at": time.time(),
        "account_id": account_id,
        "orgs": [
            {
                "tenant_id": tid,
                "tenant_name": name,
                "role": role,
            }
            for tid, name, role in orgs
        ],
    }
    path.write_text(json.dumps(record), encoding="utf-8")


def _create_team(root: Path, name: str, *, description: str | None = None) -> Any:
    reg = TeamRegistry(root)
    return reg.create_team(TeamEditFields(name=name, description=description or f"Team {name}"))


def _queue_offer(
    root: Path,
    tenant: str,
    org_name: str,
    *,
    key_store: _MemoryKeyStore | None = None,
    scopes: list[str] | None = None,
    mirror: bool = False,
) -> C.GuardConsentHost:
    host = C.GuardConsentHost(root, transport=None, mirror=mirror, key_store=key_store)
    offer = C.ConsentOffer.from_wire(
        {
            "tenant": tenant,
            "org_display_name": org_name,
            "collection_rev": 1,
            "revocation_gen": 0,
            "scopes": scopes
            or ["decisions", "task_time", "review_cycles", "reports", "trace_detail"],
            "added_scopes": [],
            "rendered_terms_digest": TERMS,
            "reason": "new_org",
        }
    )
    assert host.offer(offer).status in ("queued", "duplicate")
    return host


def _grant_live_consent(
    root: Path,
    tenant: str,
    org_name: str,
    *,
    key_store: _MemoryKeyStore,
    scopes: list[str] | None = None,
) -> str:
    chosen_scopes = scopes or ["decisions", "task_time", "review_cycles", "reports", "trace_detail"]

    class _FakeTransport:
        def guard_status(self, tenant_id: str, *, install_id: str | None = None) -> dict[str, Any]:
            del install_id
            return {"tenant": tenant_id}

        def guard_enroll(self, body: Mapping[str, Any]) -> dict[str, Any]:
            return {"install_id": body["install_id"], "enrolled": True}

        def guard_grant(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
            return {"status": "granted", "tenant": envelope["payload"]["tenant"]}

        def guard_revoke(
            self, tenant_id: str, *, namespace_epoch: int | None = None
        ) -> dict[str, Any]:
            del namespace_epoch
            return {"status": "revoked", "tenant": tenant_id}

    host = C.GuardConsentHost(root, transport=_FakeTransport(), mirror=False, key_store=key_store)
    offer = C.ConsentOffer.from_wire(
        {
            "tenant": tenant,
            "org_display_name": org_name,
            "collection_rev": 1,
            "revocation_gen": 0,
            "scopes": chosen_scopes,
            "added_scopes": [],
            "rendered_terms_digest": TERMS,
            "reason": "new_org",
        }
    )
    assert host.offer(offer).status in ("queued", "duplicate")
    row = host.prompt(tenant, 1)
    assert row is not None
    outcome = host.accept(
        tenant,
        1,
        capability=True,
        signature=None,
        source="tui",
        expected_digest=row.digest,
    )
    assert outcome.status == "granted"
    inst = host.enrolled_install_id()
    assert inst
    return inst


def _create_session_dir(root: Path, session_id: str) -> Path:
    sdir = root / "sessions" / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir


def _build_desktop_client(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, can_answer: bool = True
) -> TestClient:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_BEARER)
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=root)
    app.state.guard_host_can_answer = can_answer
    app.state.guard_notices_listed = set()
    app.include_router(desktop_guard_routes.router)
    return TestClient(app)


def _desktop_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {DESKTOP_BEARER}"}


def _create_agent(root: Path, name: str, *, description: str = "Helper agent") -> Any:
    reg = AgentRegistry(root, initialize=False, migrate=False)
    return reg.create_agent(
        AgentEditFields.model_validate({"name": name, "description": description})
    )


def _stamp_org_provenance(
    root: Path, kind: Literal["team", "agent"], item_id: str, tenant_id: str
) -> None:
    if kind == "team":
        fields = hub_prov.team_fields(
            description="managed", manager="mgr", members=[], instructions="inst", project="proj"
        )
        fp = hub_prov.fingerprint_team(fields)
    else:
        fields = {"name": f"agent_{item_id}"}
        fp = "sha256:" + "ab" * 32
    ident = hub_id.LinkIdentity(
        kind=kind,
        local_id=item_id,
        hub_source="https://hub.radienthq.com/v1",
        visibility="org",
        tenant_id=tenant_id,
        hub_id=f"hub-{kind}-{item_id}",
    )
    hub_prov.write_baseline(
        root,
        hub_prov.BaselineRecord(
            kind=kind,
            local_id=item_id,
            hub_id=f"hub-{kind}-{item_id}",
            tenant_id=tenant_id,
            fingerprint=fp,
            fields=fields,
            identity=ident,
        ),
    )


def _setup_operator_anchor(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Create a real file-only Ed25519 operator anchor (no OS keychain/Touch ID)."""

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    def _absent(uid: int | str | None = None) -> Any:
        return op_trust.AnchorLoad(
            anchor=None,
            path=op_trust.anchor_path(uid),
            root_owned=False,
            reason="pinned absent by test",
            exists=False,
        )

    monkeypatch.setattr(op_trust, "load_anchor", _absent)
    monkeypatch.setattr(desktop_approval, "assurance", lambda: ("file_only", "operator-file-only"))
    desktop_approval._ATTEMPTS.clear()
    desktop_approval._CANCELLED.clear()
    _make_key(root)


# ---------------------------------------------------------------------------
# 1. SQLite v1 -> v2 lossless migration & future-version refusal
# ---------------------------------------------------------------------------


def test_work_scope_sqlite_v1_to_v2_lossless_migration_and_future_version_refusal(
    tmp_path: Path,
) -> None:
    db_path = WS.work_scope_path(tmp_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Seed a genuine v1 schema database with pre-existing policy + team selection.
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE org_work_policy (
            account_id   TEXT NOT NULL,
            tenant_id    TEXT NOT NULL,
            work_paused  INTEGER NOT NULL DEFAULT 0 CHECK (work_paused IN (0, 1)),
            policy_gen   INTEGER NOT NULL DEFAULT 1,
            updated_at   REAL NOT NULL,
            PRIMARY KEY (account_id, tenant_id)
        );
        CREATE TABLE org_team_selections (
            account_id          TEXT NOT NULL,
            tenant_id           TEXT NOT NULL,
            team_id             TEXT NOT NULL,
            team_source         TEXT NOT NULL CHECK (team_source IN ('org', 'local')),
            team_name_snapshot  TEXT NOT NULL,
            selected_at         REAL NOT NULL,
            policy_gen          INTEGER NOT NULL,
            PRIMARY KEY (account_id, tenant_id, team_id)
        );
        INSERT INTO org_work_policy (account_id, tenant_id, work_paused, policy_gen, updated_at)
        VALUES ('acct_v1', 'tenant_v1', 1, 7, 1700000000.0);
        INSERT INTO org_team_selections (
            account_id, tenant_id, team_id, team_source, team_name_snapshot, selected_at, policy_gen
        ) VALUES ('acct_v1', 'tenant_v1', 'team-v1-a', 'local', 'Team V1', 1700000000.0, 7);
        PRAGMA user_version = 1;
        """)
    conn.commit()
    conn.close()

    store = WS.WorkScopeStore(tmp_path)
    pol = store.policy("acct_v1", "tenant_v1")
    assert pol.paused is True
    assert pol.policy_gen == 7
    assert pol.selected_team_ids == ("team-v1-a",)
    assert pol.team_scope_mode == WS.TEAM_SCOPE_SELECTED
    assert pol.agent_scope_mode == WS.AGENT_SCOPE_NONE
    assert pol.selected_agent_ids == ()
    assert pol.include_chief_of_staff is False

    # Verify user_version upgraded to 2 and org_agent_selections exists.
    check_conn = sqlite3.connect(db_path)
    assert check_conn.execute("PRAGMA user_version").fetchone()[0] == 2
    tables = {
        r[0]
        for r in check_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert "org_agent_selections" in tables
    check_conn.close()

    # Unknown future version (> 2) must still fail closed.
    future_root = tmp_path / "future"
    future_db = WS.work_scope_path(future_root)
    future_db.parent.mkdir(parents=True, exist_ok=True)
    fconn = sqlite3.connect(future_db)
    fconn.execute("PRAGMA user_version = 99")
    fconn.commit()
    fconn.close()
    from local_operator.guard._sqlite import GuardStoreRefused

    with pytest.raises(GuardStoreRefused):
        WS.WorkScopeStore(future_root).policy("acct_v1", "tenant_v1")


# ---------------------------------------------------------------------------
# 2. Granular WorkScopeStore v2 modes & single-destination invariants
# ---------------------------------------------------------------------------


def test_work_scope_v2_granular_modes_and_single_destination_invariants(tmp_path: Path) -> None:
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member"), (ORG_B, "Beta", "member")])

    org_team_a = _create_team(tmp_path, "alpha-org", description="Alpha Org Team")
    local_team = _create_team(tmp_path, "local-dev", description="Local Dev Team")
    _stamp_org_provenance(tmp_path, "team", org_team_a.id, ORG_A)

    org_agent_a = _create_agent(tmp_path, "Alpha Analyst")
    local_agent = _create_agent(tmp_path, "Personal Coder")
    _create_agent(tmp_path, "aida", description="Chief of Staff")
    _stamp_org_provenance(tmp_path, "agent", org_agent_a.id, ORG_A)

    store = WS.WorkScopeStore(tmp_path)

    # Chief of Staff (aida) must never be double-listed in standalone agents.
    resolved_agents_a = store.resolve_agents(ACCOUNT, ORG_A)
    agent_names = {a.name.lower() for a in resolved_agents_a}
    assert "aida" not in agent_names
    assert {a.id for a in resolved_agents_a} == {org_agent_a.id, local_agent.id}

    # Org B does not see Org A's org-managed agent.
    resolved_agents_b = store.resolve_agents(ACCOUNT, ORG_B)
    assert {a.id for a in resolved_agents_b} == {local_agent.id}

    # Defaults are C4 safe (unshared).
    pol_a = store.policy(ACCOUNT, ORG_A)
    assert pol_a.team_scope_mode == WS.TEAM_SCOPE_SELECTED
    assert pol_a.selected_team_ids == ()
    assert pol_a.agent_scope_mode == WS.AGENT_SCOPE_NONE
    assert pol_a.include_chief_of_staff is False
    assert not store.is_team_eligible(ACCOUNT, ORG_A, org_team_a.id)[0]
    assert not store.is_agent_eligible(ACCOUNT, ORG_A, local_agent.id)[0]
    assert not store.is_chief_of_staff_eligible(ACCOUNT, ORG_A)[0]

    # all_org_teams matches Org A's org team, NOT local team.
    store.set_work_scope(ACCOUNT, ORG_A, team_scope_mode=WS.TEAM_SCOPE_ALL_ORG)
    assert store.is_team_eligible(ACCOUNT, ORG_A, org_team_a.id)[0]
    assert not store.is_team_eligible(ACCOUNT, ORG_A, local_team.id)[0]

    # Setting Org B to all_teams + agent_scope_mode="all" + include_chief_of_staff=True
    store.set_work_scope(
        ACCOUNT,
        ORG_B,
        team_scope_mode=WS.TEAM_SCOPE_ALL,
        agent_scope_mode=WS.AGENT_SCOPE_ALL,
        include_chief_of_staff=True,
    )
    assert store.is_team_eligible(ACCOUNT, ORG_B, local_team.id)[0]
    assert store.is_agent_eligible(ACCOUNT, ORG_B, local_agent.id)[0]
    assert store.is_chief_of_staff_eligible(ACCOUNT, ORG_B)[0]

    # Moving all_teams, agent_scope_mode="all", and Chief of Staff to Org A MUST
    # downgrade/clear Org B to uphold the single-destination invariant.
    store.set_work_scope(
        ACCOUNT,
        ORG_A,
        team_scope_mode=WS.TEAM_SCOPE_ALL,
        agent_scope_mode=WS.AGENT_SCOPE_ALL,
        include_chief_of_staff=True,
    )
    pol_b = store.policy(ACCOUNT, ORG_B)
    assert pol_b.team_scope_mode == WS.TEAM_SCOPE_ALL_ORG
    # Org B's agent_scope_mode downgrades from "all" to "selected" with local agents stripped
    # (preserving any Org B org-managed agents while enforcing single-destination for local agents).
    assert pol_b.agent_scope_mode == WS.AGENT_SCOPE_SELECTED
    assert pol_b.selected_agent_ids == ()
    assert pol_b.include_chief_of_staff is False
    assert not store.is_team_eligible(ACCOUNT, ORG_B, local_team.id)[0]
    assert not store.is_agent_eligible(ACCOUNT, ORG_B, local_agent.id)[0]
    assert not store.is_chief_of_staff_eligible(ACCOUNT, ORG_B)[0]

    assert store.is_team_eligible(ACCOUNT, ORG_A, local_team.id)[0]
    assert store.is_agent_eligible(ACCOUNT, ORG_A, local_agent.id)[0]
    assert store.is_chief_of_staff_eligible(ACCOUNT, ORG_A)[0]

    # Team scope mode "none" disables all teams for Org A.
    store.set_work_scope(ACCOUNT, ORG_A, team_scope_mode=WS.TEAM_SCOPE_NONE)
    assert not store.is_team_eligible(ACCOUNT, ORG_A, org_team_a.id)[0]
    assert not store.is_team_eligible(ACCOUNT, ORG_A, local_team.id)[0]


# ---------------------------------------------------------------------------
# 3. Fast discovery: POST /check (desktop + mobile) and 60s background poller
# ---------------------------------------------------------------------------


def test_check_routes_non_team_zero_cost_and_team_on_demand_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        C,
        "check_point",
        lambda root, *, boundary, **kw: (calls.append(boundary), [])[1],
    )

    # Non-Team account: POST /v1/desktop/guard/check and mobile POST /api/guard/check
    # do ZERO check_point / network calls and create ZERO Guard files.
    client = _build_desktop_client(tmp_path, monkeypatch)
    resp = client.post("/v1/desktop/guard/check", headers=_desktop_headers())
    assert resp.status_code == 200
    assert resp.json()["result"]["mode"] == "non_team"
    assert calls == []
    assert not (tmp_path / "guard").exists()

    relay_res = guard_relay.check(tmp_path, can_answer=True)
    assert relay_res["mode"] == "non_team"
    assert calls == []

    # Team account: POST /check runs check_point(boundary="desktop_check") and returns
    # the freshly discovered org state!
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])

    def _discover_offer(root: Path, *, boundary: str, **kw: Any) -> list[Any]:
        calls.append(boundary)
        if not C.guard_consent_path(root).is_file():
            _queue_offer(root, ORG_A, "Alpha")
        return []

    monkeypatch.setattr(C, "check_point", _discover_offer)
    resp2 = client.post("/v1/desktop/guard/check", headers=_desktop_headers())
    assert resp2.status_code == 200
    body2 = resp2.json()["result"]
    assert body2["mode"] == "orgs"
    assert body2["orgs"][0]["state"] == "waiting"
    assert calls == ["desktop_check"]

    relay_res2 = guard_relay.check(tmp_path, can_answer=True)
    assert relay_res2["mode"] == "orgs"
    assert calls == ["desktop_check", "desktop_check"]


def test_background_guard_status_poller_zero_cost_non_team_and_team_poll_plus_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poll_calls: list[str] = []
    flush_calls: list[Path] = []
    monkeypatch.setattr(
        C,
        "check_point",
        lambda root, *, boundary, **kw: (poll_calls.append(boundary), [])[1],
    )
    monkeypatch.setattr(
        server_app,
        "_flush_pending_guard_v2_queue",
        lambda root: flush_calls.append(Path(root)),
    )

    async def _run_brief(root: Path) -> None:
        task = asyncio.create_task(
            server_app._run_guard_status_poller(root, initial_delay=0.0, interval=0.02)
        )
        await asyncio.sleep(0.06)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    # Non-Team root: zero check_point calls, zero flush calls, zero Guard files.
    non_team_root = tmp_path / "non_team"
    non_team_root.mkdir()
    asyncio.run(_run_brief(non_team_root))
    assert poll_calls == []
    assert flush_calls == []
    assert not (non_team_root / "guard").exists()

    # Team root: poller triggers check_point(boundary="poll") + pending queue flush.
    team_root = tmp_path / "team"
    team_root.mkdir()
    _write_team_catalogue(team_root, [(ORG_A, "Alpha", "member")])
    asyncio.run(_run_brief(team_root))
    assert "poll" in poll_calls
    assert team_root in flush_calls


# ---------------------------------------------------------------------------
# 4. Granular desktop routes (populated before consent + session bind selectors)
# ---------------------------------------------------------------------------


def test_desktop_work_scope_populated_while_waiting_and_session_bind_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    team = _create_team(tmp_path, "lopdev", description="Local Operator Development")
    agent = _create_agent(tmp_path, "Researcher")
    _create_agent(tmp_path, "aida")

    # Queue consent offer (NOT yet granted -> state == "waiting").
    _queue_offer(tmp_path, ORG_A, "Alpha")

    client = _build_desktop_client(tmp_path, monkeypatch)
    ws_resp = client.get(
        f"/v1/desktop/guard/work-scope?tenant_id={ORG_A}", headers=_desktop_headers()
    )
    assert ws_resp.status_code == 200
    ws_data = ws_resp.json()["result"]
    assert ws_data["available"] is False
    assert ws_data["unavailable_reason"] == "not_sharing"
    # Teams and standalone agents MUST still be populated for the Consent Approval dialog!
    assert [t["id"] for t in ws_data["teams"]] == [team.id]
    assert [a["id"] for a in ws_data["agents"]] == [agent.id]
    assert ws_data["team_scope_mode"] == "selected"
    assert ws_data["agent_scope_mode"] == "none"
    assert ws_data["include_chief_of_staff"] is False

    # Now grant live consent and exercise granular PUT + session bind selectors.
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)
    upd = client.put(
        "/v1/desktop/guard/work-scope",
        headers=_desktop_headers(),
        json={
            "tenant_id": ORG_A,
            "team_scope_mode": "selected",
            "team_ids": [team.id],
            "agent_scope_mode": "selected",
            "agent_ids": [agent.id],
            "include_chief_of_staff": True,
        },
    )
    assert upd.status_code == 200
    upd_data = upd.json()["result"]
    assert upd_data["available"] is True
    assert upd_data["selected_team_ids"] == [team.id]
    assert upd_data["selected_agent_ids"] == [agent.id]
    assert upd_data["include_chief_of_staff"] is True

    # Session bind: team_id, agent_id, chief_of_staff=True, and invalid 0/2 selectors -> 422.
    _create_session_dir(tmp_path, "sess_team")
    _create_session_dir(tmp_path, "sess_agent")
    _create_session_dir(tmp_path, "sess_cos")
    _create_session_dir(tmp_path, "sess_bad")

    r_team = client.post(
        "/v1/desktop/guard/sessions/sess_team/bind",
        headers=_desktop_headers(),
        json={"tenant_id": ORG_A, "team_id": team.id},
    )
    assert r_team.status_code == 200
    assert r_team.json()["result"]["scope_kind"] == "team"

    r_agent = client.post(
        "/v1/desktop/guard/sessions/sess_agent/bind",
        headers=_desktop_headers(),
        json={"tenant_id": ORG_A, "agent_id": agent.id},
    )
    assert r_agent.status_code == 200
    assert r_agent.json()["result"]["scope_kind"] == "agent"
    assert r_agent.json()["result"]["agent_id"] == agent.id

    r_cos = client.post(
        "/v1/desktop/guard/sessions/sess_cos/bind",
        headers=_desktop_headers(),
        json={"tenant_id": ORG_A, "chief_of_staff": True},
    )
    assert r_cos.status_code == 200
    assert r_cos.json()["result"]["scope_kind"] == "chief_of_staff"
    assert r_cos.json()["result"]["chief_of_staff"] is True

    r_zero = client.post(
        "/v1/desktop/guard/sessions/sess_bad/bind",
        headers=_desktop_headers(),
        json={"tenant_id": ORG_A},
    )
    assert r_zero.status_code == 422
    r_two = client.post(
        "/v1/desktop/guard/sessions/sess_bad/bind",
        headers=_desktop_headers(),
        json={"tenant_id": ORG_A, "team_id": team.id, "agent_id": agent.id},
    )
    assert r_two.status_code == 422


# ---------------------------------------------------------------------------
# 5. Typed approval op ``guard_work_scope`` + ``tool://guard`` workflows
# ---------------------------------------------------------------------------


def test_guard_tool_propose_settings_and_typed_approval_op_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    _setup_operator_anchor(tmp_path, monkeypatch)
    monkeypatch.setattr(guard_tool, "_config_dir", lambda: tmp_path)

    team = _create_team(tmp_path, "lopdev", description="Local Operator Development")
    agent = _create_agent(tmp_path, "Architect")

    # While Guard is waiting (not sharing yet), propose_settings refreshes once and refuses
    # with guard_consent_required instead of filing a work-scope card.
    _queue_offer(tmp_path, ORG_A, "Alpha")
    monkeypatch.setattr(C, "check_point", lambda root, *, boundary, **kw: [])
    res_wait = asyncio.run(
        guard_tool.execute_guard(
            "call-wait",
            {"action": "propose_settings", "team_scope_mode": "all_teams"},
        )
    )
    assert res_wait.is_error is True
    assert res_wait.details is not None
    assert res_wait.details.get("code") == "guard_consent_required"

    # Grant live consent.
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)

    # Proposal #1 -> DENY leaves settings untouched.
    res_p1 = asyncio.run(
        guard_tool.execute_guard(
            "call-p1",
            {
                "action": "propose_settings",
                "team_scope_mode": "all_teams",
                "include_chief_of_staff": True,
            },
        )
    )
    assert res_p1.is_error is False
    assert res_p1.details is not None
    aid1 = str(res_p1.details["approval_id"])
    assert res_p1.details["applied"] is False
    # Nothing mutated before approval!
    pol_before = WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A)
    assert pol_before.team_scope_mode == WS.TEAM_SCOPE_SELECTED
    assert pol_before.include_chief_of_staff is False

    # Generic approval must refuse typed card.
    from local_operator.network import approval_ops

    rec1 = A.load_record(aid1, root=tmp_path)
    with pytest.raises(MeshRefusal) as exc_info:
        approval_ops.require_generic_approvable(rec1, aid1, surface=approval_ops.SURFACE_DESKTOP)
    assert exc_info.value.code == "guard_work_scope_typed_approval_required"

    # Deny proposal #1 -> settings stay untouched.
    A.deny(aid1, root=tmp_path)
    pol_after_deny = WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A)
    assert pol_after_deny.team_scope_mode == WS.TEAM_SCOPE_SELECTED
    assert pol_after_deny.include_chief_of_staff is False

    # Proposal #2 -> signed approve-operation via real FastAPI approval routes!
    res_p2 = asyncio.run(
        guard_tool.execute_guard(
            "call-p2",
            {
                "action": "propose_settings",
                "team_scope_mode": "selected",
                "selected_team_ids": [team.id],
                "agent_scope_mode": "selected",
                "selected_agent_ids": [agent.id],
                "include_chief_of_staff": True,
            },
        )
    )
    assert res_p2.is_error is False
    assert res_p2.details is not None
    aid2 = str(res_p2.details["approval_id"])

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP_BEARER)
    app = FastAPI()
    app.state.config_manager = SimpleNamespace(config_dir=tmp_path)
    app.include_router(approval_routes.router)
    app.include_router(operation_routes.router)
    client = TestClient(app)

    listed = client.get("/v1/desktop/approvals", headers=_desktop_headers())
    assert listed.status_code == 200
    rows = listed.json()["result"]["approvals"]
    card = next(r for r in rows if r["approval_id"] == aid2)
    typed = card["typed_approval"]
    assert typed["operation"] == work_scope_op.OP
    assert typed["signable_here"] is True

    approved = client.post(
        f"/v1/desktop/approvals/{aid2}/approve-operation",
        headers=_desktop_headers(),
        json={
            "operation": work_scope_op.OP,
            "request_digest": typed["request_digest"],
            "disclosure_digest": typed["disclosure_digest"],
        },
    )
    assert approved.status_code == 200
    assert approved.json()["result"]["applied"]["ok"] is True

    pol_after_apply = WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A)
    assert pol_after_apply.team_scope_mode == WS.TEAM_SCOPE_SELECTED
    assert pol_after_apply.selected_team_ids == (team.id,)
    assert pol_after_apply.agent_scope_mode == WS.AGENT_SCOPE_SELECTED
    assert pol_after_apply.selected_agent_ids == (agent.id,)
    assert pol_after_apply.include_chief_of_staff is True


# ---------------------------------------------------------------------------
# 6. ``lop guard`` CLI (status, check, settings, agent-shell refusal)
# ---------------------------------------------------------------------------


def test_lop_guard_cli_status_check_settings_and_agent_shell_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="subcommand")
    guard_cli.add_parser(subs)

    # Non-Team: zero network, zero files, clean JSON output.
    args_non_team = parser.parse_args(["guard", "status", "--json"])
    rc = guard_cli.main(args_non_team, config_dir=tmp_path)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"]["mode"] == "non_team"
    assert not (tmp_path / "guard").exists()

    # Team + live consent + agent/team.
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)
    team = _create_team(tmp_path, "lopdev", description="Lopdev")
    agent = _create_agent(tmp_path, "Reviewer")

    # Mutating settings from an agent shell must be refused!
    monkeypatch.setenv("LOCAL_OPERATOR_AGENT_SHELL", "1")
    args_refused = parser.parse_args(
        ["guard", "settings", "--tenant", ORG_A, "--team-scope", "all_teams", "--json"]
    )
    assert guard_cli.main(args_refused, config_dir=tmp_path) == 1
    refused_out = json.loads(capsys.readouterr().out)
    assert refused_out["code"] == "guard_answer_not_admitted"

    # Mutating settings from a person's terminal succeeds!
    monkeypatch.delenv("LOCAL_OPERATOR_AGENT_SHELL", raising=False)
    monkeypatch.setattr(surface, "host_can_answer", lambda: True)
    args_ok = parser.parse_args(
        [
            "guard",
            "settings",
            "--tenant",
            ORG_A,
            "--team-scope",
            "selected",
            "--teams",
            team.id,
            "--agent-scope",
            "selected",
            "--agents",
            agent.id,
            "--chief-of-staff",
            "on",
            "--json",
        ]
    )
    assert guard_cli.main(args_ok, config_dir=tmp_path) == 0
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["selected_team_ids"] == [team.id]
    assert ok_out["selected_agent_ids"] == [agent.id]
    assert ok_out["include_chief_of_staff"] is True


# ---------------------------------------------------------------------------
# 7. Auto-bind eligible sessions (team slug + UUID, agent, Chief of Staff)
# ---------------------------------------------------------------------------


def test_auto_bind_work_session_by_team_slug_uuid_agent_and_chief_of_staff(
    tmp_path: Path,
) -> None:
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)

    team = _create_team(tmp_path, "lopdev", description="Local Operator Development")
    agent = _create_agent(tmp_path, "Researcher")
    WS.WorkScopeStore(tmp_path).set_work_scope(
        ACCOUNT,
        ORG_A,
        team_scope_mode=WS.TEAM_SCOPE_SELECTED,
        team_ids=[team.id],
        agent_scope_mode=WS.AGENT_SCOPE_SELECTED,
        agent_ids=[agent.id],
        include_chief_of_staff=True,
    )

    # 1. Bind by team slug (e.g. ``lop exec --team lopdev``) -> resolves to stable UUID!
    _create_session_dir(tmp_path, "sess_slug")
    b_slug = SS.auto_bind_work_session(tmp_path, "sess_slug", team_name="lopdev")
    assert b_slug is not None
    assert b_slug.team_id == team.id
    assert b_slug.scope_kind == SS.SCOPE_KIND_TEAM
    assert SS.get_session_guard_status(tmp_path, "sess_slug")["bound"] is True

    # 2. Bind by team UUID directly.
    _create_session_dir(tmp_path, "sess_uuid")
    b_uuid = SS.auto_bind_work_session(tmp_path, "sess_uuid", team_id=team.id)
    assert b_uuid is not None and b_uuid.team_id == team.id

    # 3. Bind standalone agent by name.
    _create_session_dir(tmp_path, "sess_agent_auto")
    b_agent = SS.auto_bind_work_session(tmp_path, "sess_agent_auto", agent_name="Researcher")
    assert b_agent is not None
    assert b_agent.scope_kind == SS.SCOPE_KIND_AGENT
    assert b_agent.agent_id == agent.id

    # 4. Bind Chief of Staff (via aida state file AND via agent_name="aida").
    _create_session_dir(tmp_path, "sess_aida_state")
    aida_dir = tmp_path / "aida"
    aida_dir.mkdir(parents=True, exist_ok=True)
    (aida_dir / "state.json").write_text(
        json.dumps({"session_id": "sess_aida_state"}), encoding="utf-8"
    )
    b_cos = SS.auto_bind_work_session(tmp_path, "sess_aida_state", agent_name="aida")
    assert b_cos is not None
    assert b_cos.scope_kind == SS.SCOPE_KIND_CHIEF_OF_STAFF
    assert b_cos.chief_of_staff is True

    # 5. Private and temporary sessions must NEVER auto-bind.
    sdir_priv = _create_session_dir(tmp_path, "sess_priv")
    assert temp_mod.mark_guard_private(tmp_path, "sess_priv", expected_session_dir=sdir_priv)
    assert SS.auto_bind_work_session(tmp_path, "sess_priv", team_name="lopdev") is None

    _create_session_dir(tmp_path, "sess_temp")
    assert temp_mod.write_mark(tmp_path, "sess_temp", True, by="test").ok
    assert SS.auto_bind_work_session(tmp_path, "sess_temp", team_name="lopdev") is None


# ---------------------------------------------------------------------------
# 8. Durable ``.guard-buffer.json`` + ``lop exec`` batch auto-finish
# ---------------------------------------------------------------------------


def test_durable_guard_buffer_persists_across_restarts_and_wipes_cleanly(tmp_path: Path) -> None:
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)
    team = _create_team(tmp_path, "lopdev", description="Lopdev")
    WS.WorkScopeStore(tmp_path).set_work_scope(
        ACCOUNT, ORG_A, team_scope_mode=WS.TEAM_SCOPE_SELECTED, team_ids=[team.id]
    )

    sdir = _create_session_dir(tmp_path, "sess_durable")
    binding = SS.auto_bind_work_session(tmp_path, "sess_durable", team_name="lopdev")
    assert binding is not None

    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_durable"):
        gd.emit_decision(
            gd.OUTCOME_ALLOW,
            gd.RULE_CLASS_CUSTOM,
            "shell",
        )
        WR.begin_active_trace(workflow_class="coder")
        with WR.trace_span(tr._SpanKind.MODEL_CALL):
            pass
        WR.end_active_trace(
            outcome=act.TERMINAL_DONE,
            metadata={"provider": "anthropic", "model_id": "claude-opus-4-6", "input_tokens": 500},
        )

    buf_path = sdir / WR.WORK_BUFFER_FILENAME
    assert buf_path.is_file()
    assert stat.S_IMODE(buf_path.stat().st_mode) == 0o600

    # Simulate a brand-new process: wipe in-memory buffer table completely!
    WR._BUFFERS.clear()
    hydrated = WR.get_session_buffer(tmp_path, "sess_durable")
    assert hydrated is not None
    assert len(hydrated.decisions) == 1
    assert len(hydrated.traces) == 1
    assert hydrated.traces[0]["model_id"] == "claude-opus-4-6"

    # Finish promotes hydrated records into GuardV2Queue AND removes .guard-buffer.json!
    WR._BUFFERS.clear()
    status = WR.finish_work_session(
        tmp_path,
        "sess_durable",
        messages=[{"role": "user", "text": "Fix unit test in repo"}],
        transport_factory=lambda: None,  # offline -> stays queued
        key_store=ks,
        enable_loopback_llm=False,
    )
    assert status["sealed"] is True
    assert status["share_state"] == SS.SHARE_STATE_QUEUED
    assert not buf_path.exists()
    q = V2Q.GuardV2Queue(tmp_path)
    assert q.pending_count_for_session("sess_durable") == 2

    # Keep private on another session must wipe .guard-buffer.json too.
    sdir2 = _create_session_dir(tmp_path, "sess_priv_wipe")
    assert SS.auto_bind_work_session(tmp_path, "sess_priv_wipe", team_name="lopdev") is not None
    with WR.active_work_session(tmp_path, "sess_priv_wipe"):
        gd.emit_decision(
            gd.OUTCOME_BLOCK,
            gd.RULE_CLASS_DANGEROUS_DELETE,
            "shell",
        )
    assert (sdir2 / WR.WORK_BUFFER_FILENAME).is_file()
    assert SS.mark_session_private(tmp_path, "sess_priv_wipe")
    assert not (sdir2 / WR.WORK_BUFFER_FILENAME).exists()


def test_exec_auto_finish_promotes_and_never_fails_exit_code_on_upload_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)
    team = _create_team(tmp_path, "lopdev", description="Lopdev")
    WS.WorkScopeStore(tmp_path).set_work_scope(
        ACCOUNT, ORG_A, team_scope_mode=WS.TEAM_SCOPE_SELECTED, team_ids=[team.id]
    )

    _create_session_dir(tmp_path, "sess_exec_ok")
    assert SS.auto_bind_work_session(tmp_path, "sess_exec_ok", team_name="lopdev") is not None
    WR.ensure_work_runtime_sinks()
    with WR.active_work_session(tmp_path, "sess_exec_ok"):
        gd.emit_decision(
            gd.OUTCOME_ALLOW,
            gd.RULE_CLASS_CUSTOM,
            "shell",
        )

    # Simulate network/uploader explosion: auto-finish MUST NOT raise!
    def _boom(self: Any) -> Any:
        raise RuntimeError("simulated network outage")

    monkeypatch.setattr(WR.WorkV2Uploader, "flush_all", _boom)
    fake_session = SimpleNamespace(_config_dir=tmp_path, session_id="sess_exec_ok")
    fake_args = SimpleNamespace(workstream=False)

    # Workstream runs must NOT auto-finish.
    asyncio.run(
        exec_session._auto_finish_exec_work_session(
            fake_session, SimpleNamespace(workstream=True), "succeeded"
        )
    )
    assert SS.is_session_sealed(tmp_path, "sess_exec_ok") is False

    # Failed runs must NOT auto-finish.
    asyncio.run(exec_session._auto_finish_exec_work_session(fake_session, fake_args, "failed"))
    assert SS.is_session_sealed(tmp_path, "sess_exec_ok") is False

    # Clean batch run auto-finishes without raising despite uploader error.
    asyncio.run(exec_session._auto_finish_exec_work_session(fake_session, fake_args, "succeeded"))
    assert SS.is_session_sealed(tmp_path, "sess_exec_ok") is True
    assert V2Q.GuardV2Queue(tmp_path).pending_count_for_session("sess_exec_ok") == 1


# ---------------------------------------------------------------------------
# 9. Rich zero-content ``guard_trace_v2`` telemetry & Session extraction
# ---------------------------------------------------------------------------


def test_guard_trace_v2_rich_metadata_validation_and_session_extraction(tmp_path: Path) -> None:
    builder = WR.ActiveTraceBuilder(workflow_class="coder")
    builder.record_decision(gd.OUTCOME_ALLOW)
    builder.record_decision(gd.OUTCOME_ALLOW)
    builder.record_decision(gd.OUTCOME_BLOCK)
    t_model = builder.start_span(tr._SpanKind.MODEL_CALL)
    builder.end_span(t_model)
    t_wait = builder.start_span(tr._SpanKind.APPROVAL_WAIT)
    builder.end_span(t_wait)
    t_tool = builder.start_span(tr._SpanKind.TOOL_WORK, tool_class="shell")
    builder.end_span(t_tool)

    trace = builder.finalize(
        outcome=act.TERMINAL_DONE,
        metadata={
            "provider": "anthropic",
            "model_id": "claude-opus-4-6",
            "effort": "high",
            "input_tokens": 4200,
            "output_tokens": 950,
            "cache_read_tokens": 3100,
            "cache_write_tokens": 500,
            "reasoning_tokens": 200,
            "estimated_usd_cost": 0.04125,
            "turn_count": 2,
            "tool_call_count": 3,
            "team_label": "Local Operator Development",
            "client_version": "0.118.0",
            # Any unknown free-text key must be silently dropped by sanitizer:
            "prompt_text": "SECRET SHOULD NEVER APPEAR",
        },
    )
    assert trace is not None
    assert trace["provider"] == "anthropic"
    assert trace["model_id"] == "claude-opus-4-6"
    assert trace["effort"] == "high"
    assert trace["input_tokens"] == 4200
    assert trace["output_tokens"] == 950
    assert trace["cache_read_tokens"] == 3100
    assert trace["cache_write_tokens"] == 500
    assert trace["reasoning_tokens"] == 200
    assert trace["estimated_usd_cost"] == pytest.approx(0.04125)
    assert trace["turn_count"] == 2
    assert trace["tool_call_count"] == 3
    assert trace["guardrail_allows"] == 2
    assert trace["guardrail_asks"] == 1
    assert trace["guardrail_blocks"] == 1
    assert trace["team_label"] == "Local Operator Development"
    assert trace["client_version"] == "0.118.0"
    assert "prompt_text" not in trace

    # Full payload build preserves every optional structured telemetry field.
    payload = ingest.build_trace_payload(
        tenant=ORG_A,
        install_id="inst_1",
        collection_rev=1,
        revocation_gen=0,
        namespace_epoch=None,
        traces=[trace],
        ts=int(time.time()),
    )
    assert payload["traces"][0]["model_id"] == "claude-opus-4-6"
    assert payload["traces"][0]["cache_read_tokens"] == 3100

    # Direct ingest validation rejects unknown free-text keys & control chars.
    bad_extra = dict(trace, raw_prompt="never allowed")
    assert ingest.validate_trace_record(bad_extra) is False
    bad_ctrl = dict(trace, team_label="Team\nInjected")
    assert ingest.validate_trace_record(bad_ctrl) is False

    # Verify Session._build_guard_trace_metadata aggregates real Message/Usage objects.
    fake_self = SimpleNamespace(
        _config_dir=tmp_path,
        _session_id="sess_meta",
        effective_model=SimpleNamespace(
            provider="openai", model_id="gpt-6.2-sol", reasoning_effort="xhigh"
        ),
        _model=None,
        active_team=SimpleNamespace(name="lopdev", label="Local Operator Development"),
        active_agent="",
        _turn_tool_calls=4,
    )
    msgs = [
        Message(
            role="assistant",
            content=[TextContent(text="Working")],
            tool_calls=[ToolCall(id="tc1", name="bash", arguments={"command": "pytest"})],
            usage=Usage(
                provider="openai",
                model_id="gpt-6.2-sol",
                input_tokens=1000,
                output_tokens=300,
                cache_read_tokens=800,
                cache_write_tokens=100,
                reasoning_tokens=50,
                usd_cost=0.012,
            ),
        ),
        Message(
            role="assistant",
            content=[TextContent(text="Done")],
            usage=Usage(
                provider="openai",
                model_id="gpt-6.2-sol",
                input_tokens=500,
                output_tokens=200,
                cache_read_tokens=400,
                estimated_usd_cost=0.008,
            ),
        ),
    ]
    extracted = session_mod.Session._build_guard_trace_metadata(
        fake_self,  # type: ignore[arg-type]
        msgs,
    )
    assert extracted["provider"] == "openai"
    assert extracted["model_id"] == "gpt-6.2-sol"
    assert extracted["effort"] == "xhigh"
    assert extracted["input_tokens"] == 1500
    assert extracted["output_tokens"] == 500
    assert extracted["cache_read_tokens"] == 1200
    assert extracted["cache_write_tokens"] == 100
    assert extracted["reasoning_tokens"] == 50
    assert extracted["estimated_usd_cost"] == pytest.approx(0.02)
    assert extracted["turn_count"] == 2
    assert extracted["tool_call_count"] == 2
    assert extracted["team_label"] == "Local Operator Development"
    assert extracted["client_version"]


# ---------------------------------------------------------------------------
# 10. TUI GuardWorkScreen granular controls & 60x20 / 80x24 layout check
# ---------------------------------------------------------------------------


def test_tui_guard_work_screen_granular_scopes_and_layout(tmp_path: Path) -> None:
    from textual.app import App
    from textual.widgets import Button

    _write_team_catalogue(tmp_path, [(ORG_A, "Alpha", "member")])
    ks = _MemoryKeyStore()
    _grant_live_consent(tmp_path, ORG_A, "Alpha", key_store=ks)
    _create_team(tmp_path, "lopdev", description="Lopdev")
    agent = _create_agent(tmp_path, "Researcher")

    css_path = Path(GuardWorkScreen.__module__.replace(".", "/") + ".py")
    del css_path
    tcss_file = (
        Path(__file__).resolve().parents[3] / "local_operator" / "tui" / "local_operator.tcss"
    )

    from local_operator.tui.theme import tcss_variable_map

    class _HostApp(App[None]):
        CSS_PATH = str(tcss_file)

        def get_css_variables(self) -> dict[str, str]:
            return {**super().get_css_variables(), **tcss_variable_map()}

    async def _exercise(size: tuple[int, int], *, toggle: bool) -> None:
        clock_now = [100.0]
        app = _HostApp()
        async with app.run_test(size=size) as pilot:
            screen = GuardWorkScreen(
                tmp_path,
                can_answer=True,
                clock=lambda: clock_now[0],
            )
            await app.push_screen(screen)
            await pilot.pause()

            footer = screen.query_one("#guard-buttons")
            footer_buttons = list(footer.query(Button))
            assert len(footer_buttons) <= 2
            # Every footer button must sit inside the viewport (no clipping).
            for btn in footer_buttons:
                assert btn.region.width > 0
                assert btn.region.height > 0
                assert btn.region.right <= size[0]
                assert btn.region.bottom <= size[1]

            if toggle:

                async def _press_and_wait(button_id: str) -> None:
                    clock_now[0] += 5.0
                    screen.query_one(f"#{button_id}", Button).press()
                    for _ in range(40):
                        await pilot.pause(0.02)
                        if not screen._busy:
                            break
                    await pilot.pause(0.02)

                # Cycle team scope: selected -> all_org_teams
                await _press_and_wait("guard-work-team-mode")
                assert (
                    WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A).team_scope_mode
                    == WS.TEAM_SCOPE_ALL_ORG
                )

                # Cycle agent scope: none -> selected
                await _press_and_wait("guard-work-agent-mode")
                assert (
                    WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A).agent_scope_mode
                    == WS.AGENT_SCOPE_SELECTED
                )

                # Toggle standalone agent #0
                await _press_and_wait("guard-work-agent-0")
                assert WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A).selected_agent_ids == (
                    agent.id,
                )

                # Toggle Chief of Staff on
                await _press_and_wait("guard-work-cos")
                assert (
                    WS.WorkScopeStore(tmp_path).policy(ACCOUNT, ORG_A).include_chief_of_staff
                    is True
                )

    asyncio.run(_exercise((60, 20), toggle=False))
    asyncio.run(_exercise((80, 24), toggle=True))
