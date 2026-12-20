"""Auto-enrol: new organization items reach this machine without being asked.

Pins the contract in ``hub_org.enrol``: gated by the Radient Team record,
single-flight, independent minute-scale summary floors, only unseen items handed to
``pull_all`` with ``on_conflict="adopt-link"`` and no auto-push, ``failed``
items retried, the setting's off switch, the adopted report recorded for
``lop hub org``, and the sign-in hook firing exactly once per login.
Stub only the remote summaries, local standing and pull results.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from local_operator.hub_org import eligibility as el
from local_operator.hub_org import enrol

BASE = "https://hub.example.test/v1"
ORG = el.OrgRef("t-1", "Acme", "member")


@dataclass
class Item:
    kind: str
    hub_id: str
    name: str
    local: str = "absent"


class Hub:
    """Stub catalogue + pull recording every call."""

    def __init__(self, items: list[Item]) -> None:
        self.items = items
        self.lists = 0
        self.pulls: list[dict[str, Any]] = []
        self.failed: set[str] = set()
        self.adopted: list[dict[str, Any]] = []

    def list_catalogue(self, _client, tenant, kind):
        assert tenant == ORG.tenant_id
        self.lists += 1
        return [{"id": i.hub_id, "name": i.name} for i in self.items if i.kind == kind]

    def pull_all(self, _cm, tenant, **kwargs):
        from local_operator.hub_org.pull import OrgPullReport, PullOutcome

        wanted = kwargs["discovered_items"]
        self.pulls.append({"tenant": tenant, "names": [i.hub_id for i in wanted], **kwargs})
        adopted = tuple(a for a in self.adopted if a["kind"] == wanted[0].kind)
        outcomes = tuple(
            PullOutcome(
                i.kind,
                i.hub_id,
                i.name,
                (
                    "failed"
                    if i.hub_id in self.failed
                    else "adopt-linked" if i.local == "conflict" else "pulled"
                ),
            )
            for i in wanted
        )
        return OrgPullReport(items=outcomes, adopted=adopted)


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    el.reset_memo()
    monkeypatch.setattr(el, "_configured_base_url", lambda _c: BASE)
    monkeypatch.setattr(el, "person_client", lambda *_a, **_k: (object(), "acct"))
    el.record_path(tmp_path).parent.mkdir(parents=True)
    el.record_path(tmp_path).write_text(
        json.dumps(
            {
                "schema": el.SCHEMA,
                "account_id": "acct",
                "base_url": BASE,
                "checked_at": time.time(),
                "orgs": [{"tenant_id": "t-1", "tenant_name": "Acme", "role": "member"}],
            }
        )
    )
    return tmp_path


def _wire(monkeypatch: pytest.MonkeyPatch, hub: Hub) -> None:
    from local_operator.hub_org import team_catalogue

    monkeypatch.setattr(team_catalogue, "_remote_rows", hub.list_catalogue)
    monkeypatch.setattr(
        team_catalogue,
        "summary_items",
        lambda _cfg, _rows, kind: [i for i in hub.items if i.kind == kind],
    )
    monkeypatch.setattr(enrol, "pull_all", hub.pull_all)


def test_fast_pass_isolates_kinds_and_retries_unconfirmed_writes(cfg, monkeypatch):
    from local_operator.hub_org import pull

    class Client:
        calls: list[str] = []

        def list_org_agents(self, tenant, **kwargs):
            self.calls.append("agent")
            raise OSError("temporarily offline")

        def list_org_teams(self, tenant):
            self.calls.append("team")
            return []

        def list_org_skills(self, tenant):
            self.calls.append("skill")
            return [{"id": k, "name": k} for k in ("omitted", "ok", "removed")]

    client = Client()
    attempts = []

    def partial(manager, tenant, **kwargs):
        attempts.append(tenant)
        return pull.OrgPullReport(items=(pull.PullOutcome("skill", "ok", "ok", "pulled"),))

    el.update_record(cfg, lambda row: row.update(seen={ORG.tenant_id: {"skill": ["removed"]}}))
    monkeypatch.setattr(el, "person_client", lambda *_: (client, "acct"))
    monkeypatch.setattr(enrol, "pull_all", partial)
    enrol.sync_new_teams(cfg)
    assert sorted(client.calls) == ["agent", "skill", "team"]
    assert attempts == [ORG.tenant_id]
    record = _record(cfg)
    assert set(record["seen"][ORG.tenant_id]["skill"]) == {"ok", "removed"}
    assert record["skill_pull_retries"][ORG.tenant_id]["omitted"]["after"] > time.time()
    assert record["agent_catalogue"][ORG.tenant_id]["failures"] == 1
    enrol.run_boundary(cfg, "timer")
    assert attempts == [ORG.tenant_id] and len(client.calls) == 3


def test_fast_team_list_failure_is_backed_off_then_retried(cfg: Path, monkeypatch) -> None:
    class Unavailable:
        calls = 0

        def list_org_teams(self, tenant):
            assert tenant == ORG.tenant_id
            self.calls += 1
            if self.calls == 1:
                raise OSError("synthetic transport timeout")
            return []

    client = Unavailable()
    monkeypatch.setattr(el, "person_client", lambda *_: (client, "acct"))
    enrol.sync_new_teams(cfg)
    state = _record(cfg)["team_catalogue"][ORG.tenant_id]
    assert state["failures"] == 1 and state["next_check"] > time.time() + 60
    enrol.sync_new_teams(cfg)
    assert client.calls == 1 and "rows" not in state
    el.update_record(cfg, lambda r: r["team_catalogue"][ORG.tenant_id].update(next_check=0))
    enrol.sync_new_teams(cfg)
    state = _record(cfg)["team_catalogue"][ORG.tenant_id]
    assert client.calls == 2 and state["rows"] == [] and "failures" not in state


@pytest.mark.parametrize("after_failure", ["off", "account", "base", "denied", "not-member"])
def test_first_sync_clears_pending_on_definitive_loss(
    cfg: Path, monkeypatch, after_failure
) -> None:
    from local_operator.hub_org.settings import TeamSubscription

    el.update_record(cfg, lambda data: data.update(orgs=[]))
    pref = TeamSubscription(BASE, "acct", ORG.tenant_id)
    pref.set_selection(cfg, {"team": True, "agent": False, "skill": False})
    account = "acct"

    class MembershipError(Exception):
        def __init__(self, status: int) -> None:
            self.status_code = status

    class Client:
        requests = 0

        def list_memberships(self) -> list[Any]:
            self.requests += 1
            if self.requests == 1:
                raise MembershipError(503)
            if after_failure == "denied":
                raise MembershipError(403)
            return []

    client = Client()
    monkeypatch.setattr(el, "person_client", lambda *_: (client, account))
    assert not enrol.refresh_team_gate(cfg, pref)
    assert client.requests == 1 and not el.eligible_orgs(cfg)
    if after_failure == "off":
        pref.set_enabled(cfg, False)
    elif after_failure == "account":
        account = "another-account"
    elif after_failure == "base":
        monkeypatch.setattr(el, "_configured_base_url", lambda _: "https://new.example.test/v1")
    assert enrol.refresh_team_gate(cfg, pref)
    assert client.requests == (2 if after_failure in ("denied", "not-member") else 1)
    assert not el.eligible_orgs(cfg)


def test_first_enrol_pulls_everything_with_adopt_link(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder"), Item("skill", "s1", "deploy", local="conflict")])
    hub.adopted = [
        {"name": "deploy", "kind": "skill", "hub_id": "s1", "result": "identical", "backup": "/b"}
    ]
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(cfg)
    assert [call["names"] for call in hub.pulls] == [["a1"], ["s1"]]
    for call in hub.pulls:
        assert call["on_conflict"] == "adopt-link"
        # Unattended: never a model merge (design review U1, agent review R4).
        assert call["allow_llm"] is False
        assert call["subscribe"] is False and call["auto_push"] is False
    record = _record(cfg)
    assert record["seen"]["t-1"] == {"agent": ["a1"], "skill": ["s1"]}
    last = enrol.last_enrol(cfg)["t-1"]
    assert last["adopted"] == hub.adopted and last["pulled"] == 1


def test_subscribe_is_not_a_category_and_changes_invalidate_pending_work(cfg, monkeypatch):
    from local_operator.hub_org.settings import TeamSubscription

    pref = TeamSubscription(BASE, "acct", ORG.tenant_id)
    off = {"agent": False, "team": False, "skill": False, "subscribe": True}
    pref.set_selection(cfg, off)
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    with monkeypatch.context() as m:
        m.setattr(el, "person_client", lambda *_: pytest.fail("unexpected token refresh"))
        enrol.sync_new_teams(cfg)
        assert enrol.refresh_team_gate(cfg, pref)
    assert hub.lists == 0
    enabled = {**off, "agent": True}
    pref.set_selection(cfg, enabled)
    enrol.sync_new_teams(cfg)
    [pull] = hub.pulls
    monkeypatch.setattr(
        "local_operator.hub_org.team_catalogue.subscription_is_current", lambda *a, **kw: True
    )
    assert pull["subscribe"] and pull["policy_commit_admit"]()
    pref.set_selection(cfg, {**enabled, "subscribe": False})
    assert not pull["policy_commit_admit"]() and not pull["admit"]()


def test_linked_items_are_left_to_the_runner(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder", local="linked")])
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(cfg)
    assert hub.pulls == []
    assert _record(cfg)["seen"]["t-1"] == {"agent": ["a1"]}


def test_floor_skips_a_second_listing_within_the_minute(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(cfg)
    enrol.sync_new_teams(cfg)
    assert hub.lists == 3  # each kind only once
    due = _record(cfg)["agent_catalogue"]["t-1"]["next_check"]
    assert time.time() < due <= time.time() + 66


def test_enabling_skills_catches_up_even_with_a_recent_healthy_list(cfg, monkeypatch):
    from local_operator.hub_org.settings import TeamSubscription

    pref = TeamSubscription(BASE, "acct", ORG.tenant_id)
    enabled = {"skill": True, "team": False, "agent": False}
    pref.set_selection(cfg, enabled)
    hub = Hub([])
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(cfg)
    assert hub.lists == 1
    pref.set_selection(cfg, {**enabled, "skill": False})
    hub.items.append(Item("skill", "s9", "delivery"))
    assert pref.set_selection(cfg, enabled)
    enrol.sync_new_teams(cfg)
    assert [p["names"] for p in hub.pulls] == [["s9"]]
    assert hub.lists == 2


def test_new_id_after_the_floor_is_the_only_one_pulled(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(cfg)
    hub.items.append(Item("skill", "s9", "delivery"))

    def _elapse(data):
        data["skill_catalogue"]["t-1"]["next_check"] = time.time() - 1

    el.update_record(cfg, _elapse)
    enrol.sync_new_teams(cfg)
    assert [p["names"] for p in hub.pulls] == [["a1"], ["s9"]]


def test_failed_item_is_retried_next_floor(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder"), Item("agent", "a2", "qa")])
    hub.failed = {"a2"}
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(cfg)
    assert _record(cfg)["seen"]["t-1"] == {"agent": ["a1"]}
    hub.failed.clear()
    el.update_record(cfg, lambda data: data["agent_pull_retries"]["t-1"]["a2"].update(after=0))
    enrol.sync_new_teams(cfg)
    assert [call["names"] for call in hub.pulls] == [["a1", "a2"], ["a2"]]
    assert _record(cfg)["seen"]["t-1"] == {"agent": ["a1", "a2"]}


def test_lock_loser_skips(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    with el.refresh_lock(cfg):
        enrol.sync_new_teams(cfg)
    assert hub.lists == 0 and hub.pulls == []


def test_ineligible_does_nothing(tmp_path: Path, monkeypatch) -> None:
    el.reset_memo()
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    enrol.sync_new_teams(tmp_path)
    assert hub.lists == 0


def test_setting_off_means_nothing_is_pulled(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    monkeypatch.setattr(el, "_fetch_memberships", lambda *_: pytest.fail("ttl fresh"))
    (cfg / "config.yml").write_text("values:\n  hub:\n    org:\n      auto_enrol: false\n")
    el.reset_memo()
    enrol.run_boundary(cfg, "timer")
    assert hub.lists == 0 and hub.pulls == []


def test_setting_default_on(cfg: Path, monkeypatch) -> None:
    hub = Hub([Item("agent", "a1", "coder")])
    _wire(monkeypatch, hub)
    enrol.run_boundary(cfg, "timer")
    assert len(hub.pulls) == 1


def test_team_plan_required_closes_the_gate(cfg: Path, monkeypatch) -> None:
    class Refused(Exception):
        status_code = 403
        code = "team_plan_required"

    def refuse(*_a, **_k):
        raise Refused()

    hub = Hub([])
    hub.list_catalogue = refuse  # type: ignore[assignment]
    _wire(monkeypatch, hub)
    monkeypatch.setattr(el, "_fetch_memberships", lambda *_: ("acct", []))
    enrol.sync_new_teams(cfg)
    assert el.is_eligible(cfg) is False


def test_boundary_never_raises(cfg: Path, monkeypatch) -> None:
    monkeypatch.setattr(el, "refresh", lambda *a, **k: (_ for _ in ()).throw(RuntimeError()))
    enrol.run_boundary(cfg, "sign-in")


def test_background_boundary_runs_on_a_thread(cfg: Path, monkeypatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(enrol, "run_boundary", lambda c, b, **k: seen.append(b))
    thread = enrol.on_boundary(cfg, "daemon-start")
    assert thread is not None
    thread.join(5)
    assert seen == ["daemon-start"]


@pytest.mark.parametrize(
    "case",
    [
        "proxy_rotated",
        "wrong_account",
        "destination",
        "queued_switch",
        "switch",
        "refused",
        "outage",
        "not_member",
        "verified",
    ],
)
def test_activation_hint_requires_verified_membership(cfg: Path, monkeypatch, case: str) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from local_operator.providers.auth_store import AuthStore

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    store = AuthStore(db_path=cfg / "auth.db")
    seen = []

    class Client:
        def list_memberships(self):
            seen.append("GET")
            if case == "switch":
                store.observe_desktop_login("radient", "synthetic-b", "b")
            if case in {"outage", "refused"}:

                class Unavailable(Exception):
                    status_code = 503 if case == "outage" else 403

                raise Unavailable()
            if case == "not_member":
                return []
            return [
                dict(tenant_id="t-1", role="member", status="active", plan={"status": "active"})
            ]

    from local_operator.team_bridge import client as bridge

    def discipline(root, base_url):
        assert (root, base_url) == (cfg, BASE)
        return SimpleNamespace(team_activated=lambda account: seen.append(("bridge", account)))

    monkeypatch.setattr(bridge, "get_status_discipline", discipline)
    monkeypatch.setattr(el, "person_client", lambda *_: (Client(), "a"))
    monkeypatch.setattr(enrol, "refresh_team_tools", lambda *_, **kw: seen.append("tools"))
    monkeypatch.setattr(enrol, "sync_new_teams", lambda *_: seen.append("sync"))
    try:
        for account in ("a", "b"):
            store.upsert_credential(
                "radient",
                {
                    "type": "oauth",
                    "account_id": account,
                    "access": f"synthetic-{account}",
                    "expires": int(time.time() * 1000) + 3_600_000,
                },
            )
        store.observe_desktop_login("radient", "synthetic-a", "a")
        before = el.record_path(cfg).read_bytes()
        with el.refresh_lock(cfg) if case == "queued_switch" else nullcontext():
            thread = enrol.on_desktop_team_change(
                cfg,
                store,
                base=BASE + "/other" if case == "destination" else BASE,
                tenants={ORG.tenant_id},
                boundary="desktop-team" if case == "verified" else "team-trial",
                account_id="b" if case == "wrong_account" else "a",
                bearer="synthetic-b" if case == "proxy_rotated" else "synthetic-a",
            )
            if case == "queued_switch":
                assert thread is not None
                store.observe_desktop_login("radient", "synthetic-b", "b")
        if thread is not None:
            thread.join(5)
            assert not thread.is_alive()
        if case == "verified":
            assert seen == ["GET", ("bridge", "a"), "tools", "sync"]
            return
        if case in {"proxy_rotated", "wrong_account", "destination", "queued_switch"}:
            assert seen == []
        else:
            assert seen == ["GET"]
        if case in {"refused", "outage", "not_member"}:
            # The old person's Team cannot survive a failed switch to A.
            assert not el.eligible_orgs(cfg)
            assert _record(cfg)["account_id"] == "a"
        else:
            assert el.record_path(cfg).read_bytes() == before
    finally:
        store.close()


@pytest.mark.parametrize("change", ["row", "account", "approval", "verdict", "resolver"])
def test_team_status_admission_is_pinned_across_resolution_and_return(cfg, monkeypatch, change):
    from types import SimpleNamespace

    row = SimpleNamespace(id=7, created_at=123, data={"account_id": "acct"})
    store = SimpleNamespace(
        db_path=cfg / "auth.db", current_local_oauth_credential=lambda *a, **kw: row
    )
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    read = el.TeamRead.capture(el.DesktopLogin.capture(store, BASE))
    assert read is not None and read.current() and read.client() is not None
    if change == "row":
        row.created_at += 1  # same visible account, replacement OAuth row
    elif change == "account":
        row.data["account_id"] = "other"
    elif change == "approval":
        monkeypatch.delenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE")
    elif change == "verdict":
        el.update_record(cfg, lambda d: d.update(checked_at=read.checked_at + 1))
    else:

        def moved(*_):
            row.id += 1
            return object(), "acct"

        monkeypatch.setattr(el, "person_client", moved)
    with pytest.raises(PermissionError):
        read.client()
    assert not read.current()


def test_radient_sign_in_fires_the_boundary_once_and_logout_clears(
    tmp_path: Path, monkeypatch
) -> None:
    """The REAL store's login completion and logout hooks."""
    from local_operator.providers.auth_store import AuthStore

    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(enrol, "on_boundary", lambda c, b, **k: calls.append((c, b, k)))
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        store._org_hub_boundary("sign-in")
        assert calls == [(tmp_path, "sign-in", {"force": True})]
        el.record_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        el.record_path(tmp_path).write_text("{}")
        store.upsert_credential("radient", {"api_key": "synthetic", "type": "api_key"})
        store.delete_credentials_for_provider("radient")
        assert not el.record_path(tmp_path).exists()
    finally:
        store.close()


def test_desktop_account_removal_closes_the_gate(tmp_path: Path) -> None:
    """R2: ``DELETE /v1/auth/accounts/{id}`` takes the same close as `lop logout`."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from local_operator.providers.auth_store import AuthStore
    from local_operator.server.desktop import require_desktop
    from local_operator.server.routes import auth as auth_routes

    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row = store.upsert_credential("radient", {"api_key": "[redacted]", "type": "api_key"})
        el.record_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        el.record_path(tmp_path).write_text("{}")
        app = FastAPI()
        app.include_router(auth_routes.router)
        app.dependency_overrides[require_desktop] = lambda: None
        app.dependency_overrides[auth_routes.get_desktop_auth] = lambda: type(
            "H", (), {"store": store}
        )()
        response = TestClient(app).delete(f"/v1/auth/accounts/{row.id}")
        assert response.status_code == 200, response.text
        assert not el.record_path(tmp_path).exists()
    finally:
        store.close()


def test_cli_login_waits_for_the_gate_refresh_only(tmp_path: Path, monkeypatch) -> None:
    """R3: the gate refresh is awaited (bounded); the enrol stays in the background."""
    import threading

    from local_operator.providers.auth_store import AuthStore

    release_enrol = threading.Event()
    order: list[str] = []
    monkeypatch.setattr(el, "refresh", lambda *a, **k: order.append("refresh") or [ORG])
    monkeypatch.setattr(enrol, "auto_enrol_enabled", lambda _c: True)
    monkeypatch.setattr(
        enrol, "sync_new_teams", lambda *_a: (order.append("enrol"), release_enrol.wait(5))
    )
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        store._org_hub_boundary("sign-in")
        assert store.wait_org_hub_gate(5) is True
        assert order[0] == "refresh"
        release_enrol.set()
    finally:
        store.close()


def _record(config_dir: Path) -> dict[str, Any]:
    record = el.read_record(config_dir)
    assert record is not None
    return record
