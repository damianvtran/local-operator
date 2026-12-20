"""Default-on (opt-out) Team Bridge enrolment under ``bridge_consent_v2``.

Everything runs the REAL :class:`StatusDiscipline` / :class:`TeamBridgeClient`
over a stateful ``httpx.MockTransport`` hub, with the REAL config document and
native store on ``tmp_path``. The paired served-v1 / served-v2 fixtures differ
ONLY in the consent version the hub serves, which is the whole point: v1 must
stay byte-identical to the consent hold (#2712), v2 enrols exactly once.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

from local_operator import config_watch
from local_operator.team_bridge import availability
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge.client import (
    CONSENT_VERSION_V1,
    CONSENT_VERSION_V2,
    Boundary,
    StatusDiscipline,
    default_on_in_force,
    surface_projection,
)
from local_operator.team_bridge.settings import TeamBridgeSettings
from local_operator.team_bridge.store import Store
from tests.unit.team_bridge.test_client import FakeRow, FakeStore
from tests.unit.team_bridge.test_discipline import _local, _ok, _set_local

pytestmark = pytest.mark.asyncio

V2_TEXT = "served v2 consent text"
V1_TEXT = "served v1 consent text"
V3_TEXT = "served v3 consent text (names #general)"
#: Spelled as a literal, not imported: the test must fail if the client's
#: constant ever drifts from the hub's wire identifier.
CONSENT_VERSION_V3 = "bridge_consent_v3"
_SERVED_TEXT = {CONSENT_VERSION_V2: V2_TEXT, CONSENT_VERSION_V3: V3_TEXT}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)
    availability.clear()
    # The discipline reads the local gates through the per-directory config
    # watcher, whose change fingerprint can match across tests: a passing test's
    # ``tmp_path`` is deleted and its name (and inode) reused by the next
    # parameter, which would then see the PREVIOUS row's marker/key. That made a
    # zero-write gate row pass for the wrong reason, so start each test cold.
    config_watch._reset_for_tests()
    yield
    availability.clear()
    config_watch._reset_for_tests()


class Hub:
    """A scripted hub: serves a consent version and one enrolment route."""

    def __init__(
        self,
        *,
        version: str = CONSENT_VERSION_V2,
        accepted: Any = "default",
        endpoint: dict[str, Any] | None = None,
        eligible: bool = True,
        enroll: Callable[[httpx.Request], httpx.Response] | None = None,
    ) -> None:
        self.version = version
        # ``None`` means "the hub sends no accepted set" (a hub predating it).
        self.accepted = (
            [CONSENT_VERSION_V1, CONSENT_VERSION_V2] if accepted == "default" else accepted
        )
        self.endpoint = endpoint
        self.eligible = eligible
        self.enroll_override = enroll
        self.requests: list[httpx.Request] = []

    @property
    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method != "GET"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "GET" and path.endswith("/messaging/status"):
            consent: dict[str, Any] = {
                "version": self.version,
                "text": _SERVED_TEXT.get(self.version, V1_TEXT),
            }
            if self.accepted is not None:
                consent["accepted_versions"] = self.accepted
            return _ok(
                {
                    "api_version": "1",
                    "available": True,
                    "tenants": [
                        {
                            "tenant_id": "tnt_1",
                            "tenant_name": "Org",
                            "eligible": self.eligible,
                            "endpoint": self.endpoint,
                            "counts": {"unread": 0, "requests_pending": 0, "blocked": 0},
                        }
                    ],
                    "consent": consent,
                }
            )
        if request.method == "POST" and path.endswith("/messaging/enrollment"):
            if self.enroll_override is not None:
                return self.enroll_override(request)
            # Like the hub: the record cites the version the body echoed (the
            # hub refuses an echo that is not the served version).
            echoed = json.loads(request.content)["consent_version"]
            self.endpoint = _default_on_endpoint(version=echoed)
            return _ok({"endpoint": self.endpoint, "settings": {"tenant_id": "tnt_1"}})
        if request.method == "PUT" and path.endswith("/messaging/settings"):
            body = json.loads(request.content)
            assert self.endpoint is not None
            self.endpoint = {**self.endpoint, "state": body["state"]}
            return _ok({"endpoint": self.endpoint, "settings": {"tenant_id": "tnt_1"}})
        return httpx.Response(404, json={"error": "nope", "code": "not_found"})


def _default_on_endpoint(
    state: str = "active", via: str = "default_on", *, version: str = CONSENT_VERSION_V2
) -> dict[str, Any]:
    return {
        "id": "bep_1",
        "state": state,
        "label": "My agent",
        "consent": {"version": version, "consented_via": via, "current": True},
    }


def _discipline(hub: Hub, root: Path, *, account: str = "acc_1") -> StatusDiscipline:
    return StatusDiscipline(
        root,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(hub),
        store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": account})]),
    )


def _enrolment_writes(hub: Hub) -> list[httpx.Request]:
    return [r for r in hub.writes if r.url.path.endswith("/messaging/enrollment")]


# -- the happy path ----------------------------------------------------------


async def test_verified_activation_refreshes_only_its_accounts_negative(tmp_path: Path):
    hub = Hub(eligible=False, version=CONSENT_VERSION_V3, accepted=[CONSENT_VERSION_V3])
    discipline = _discipline(hub, tmp_path)
    await discipline.check(Boundary.SIGN_IN)
    hub.eligible = True
    discipline.team_activated("another")
    assert (await discipline.check(Boundary.WINDOW_FOCUS)).from_cache
    assert not hub.writes
    discipline.team_activated("acc_1")
    assert not (await discipline.check(Boundary.WINDOW_FOCUS)).from_cache
    assert (await discipline.check(Boundary.APP_START)).from_cache
    assert len(_enrolment_writes(hub)) == 1


@pytest.mark.parametrize("winner", ["sign-in", "profile"])
async def test_verified_setup_wakes_the_same_negative_once(tmp_path: Path, monkeypatch, winner):
    from local_operator.hub_org import eligibility as el
    from local_operator.hub_org import enrol
    from local_operator.hub_org.team_catalogue import desktop_login
    from local_operator.providers.auth_store import AuthStore

    base = "https://hub.example/v1"
    hub = Hub(eligible=False)
    discipline = _discipline(hub, tmp_path)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    monkeypatch.setattr(el, "_configured_base_url", lambda _: base)
    monkeypatch.setattr(tb_client, "get_status_discipline", lambda *a, **kw: discipline)
    monkeypatch.setattr(enrol, "_refresh_vault_gate", lambda *a, **kw: None)
    monkeypatch.setattr(enrol, "sync_new_teams", lambda *_: None)
    # A Team without Guard still needs the edge, but not during the worker.
    seen = []
    monkeypatch.setattr(
        enrol,
        "_guard_check_point",
        lambda *a, **kw: seen.append(enrol.team_setup_revision(tmp_path)),
    )

    outage = False

    class Memberships:
        def list_memberships(self):
            if outage:
                raise OSError("synthetic outage")
            if not hub.eligible:
                return []
            return [
                dict(tenant_id="tnt_1", role="member", status="active", plan={"status": "active"})
            ]

    monkeypatch.setattr(el, "person_client", lambda *_: (Memberships(), "acc_1"))
    store = AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)

    def login(account):
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": account,
                "access": f"synthetic-{account}",
                "expires": int(time.time() * 1000) + 3_600_000,
            },
        )
        store.observe_desktop_login("radient", f"synthetic-{account}", account)

    def hint():
        return enrol.on_desktop_team_change(
            tmp_path,
            store,
            base=base,
            boundary="desktop-team",
            tenants={"tnt_1"},
            account_id="acc_1",
        )

    try:
        login("acc_1")
        assert not el.refresh(tmp_path, boundary="sign-in", force=True)
        await discipline.check(Boundary.SIGN_IN)
        hub.eligible = True
        assert (await discipline.check(Boundary.WINDOW_FOCUS)).from_cache
        assert enrol.team_setup_revision(tmp_path) is None
        if winner == "sign-in":
            enrol.run_boundary(tmp_path, "sign-in", force=True)
            assert hint() is None  # the verified sign-in already won
        else:
            worker = hint()
            assert worker is not None
            worker.join(5)
            assert not worker.is_alive()
        assert seen == [None] and not hub.writes
        revision = enrol.team_setup_revision(tmp_path)
        assert revision and "acc_1" not in revision and "tnt_1" not in revision
        assert not (await discipline.check(Boundary.WINDOW_FOCUS)).from_cache
        assert len(_enrolment_writes(hub)) == 1
        enrol.run_boundary(tmp_path, "sign-in", force=True)
        assert hint() is None and enrol.team_setup_revision(tmp_path) == revision
        assert (await discipline.check(Boundary.SIGN_IN)).from_cache
        assert len(_enrolment_writes(hub)) == 1
        hub.eligible = False
        assert not el.refresh(tmp_path, boundary="timer", force=True)
        assert enrol.team_setup_revision(tmp_path) is None
        hub.eligible = True
        assert el.refresh(tmp_path, boundary="timer", force=True)
        assert enrol.team_setup_revision(tmp_path) is None  # not completed yet
        outage = True
        enrol.run_boundary(tmp_path, "sign-in", force=True)
        # A retained positive record on network failure is no new verification.
        assert el.eligible_orgs(tmp_path) and enrol.team_setup_revision(tmp_path) is None
        outage = False
        enrol.run_boundary(tmp_path, "timer", force=True)
        assert enrol.team_setup_revision(tmp_path) not in (None, revision)
        login("acc_2")
        with desktop_login(store, refresh=False):
            assert enrol.team_setup_revision(tmp_path) is None
    finally:
        store.close()
        el.reset_memo()


async def test_activation_overtakes_an_inflight_negative(tmp_path: Path, monkeypatch):
    hub = Hub(eligible=False, version=CONSENT_VERSION_V3, accepted=[CONSENT_VERSION_V3])
    discipline = _discipline(hub, tmp_path)
    status = discipline._client.status

    async def read(**kwargs):
        payload = await status(**kwargs)
        if not hub.eligible:
            hub.eligible = True
            discipline.team_activated("acc_1")
        return payload

    monkeypatch.setattr(discipline._client, "status", read)
    await discipline.check(Boundary.SIGN_IN)
    assert not hub.writes
    assert not (await discipline.check(Boundary.APP_START)).from_cache
    assert (await discipline.check(Boundary.WINDOW_FOCUS)).from_cache
    assert len(_enrolment_writes(hub)) == 1


async def test_v2_enrols_once_commits_the_v2_receipt_and_sends_no_consented_via(tmp_path: Path):
    hub = Hub()
    check = await _discipline(hub, tmp_path).check(Boundary.APP_START)

    posts = _enrolment_writes(hub)
    assert len(posts) == 1
    body = json.loads(posts[0].content)
    # The client NEVER asserts provenance: this body is the whole request.
    assert body == {"consent_version": CONSENT_VERSION_V2, "tenant_id": "tnt_1"}
    assert "consented_via" not in posts[0].content.decode()

    store = Store(tmp_path)
    owner = store.active_owner()
    assert owner is not None and (owner.account_id, owner.endpoint_id) == ("acc_1", "bep_1")
    receipt = store.owner_consent_receipt(owner)
    assert receipt is not None
    assert receipt == {"consent_version": CONSENT_VERSION_V2, "consent_ref": "bep_1"}
    # The receipt satisfies the accepted-set currency rule for the served v2
    # (scheduler._consent_receipt_is_current, #2778): with and without a set.
    from local_operator.team_bridge.scheduler import (
        _consent_receipt_is_current as current,
    )

    assert current(receipt["consent_version"], CONSENT_VERSION_V2, ())
    assert current(
        receipt["consent_version"], CONSENT_VERSION_V2, (CONSENT_VERSION_V1, CONSENT_VERSION_V2)
    )

    local = _local(tmp_path)
    assert local.enabled is True and local.enabled_is_set
    assert local.default_enrollment == {"acc_1": "done"}
    # The adopted post-enrolment answer shows the endpoint, not B.
    assert surface_projection(check)["surface_state"] == "C"
    # Nothing but status reads + the one POST (and the bounded head read) fired.
    assert {(r.method, r.url.path.rsplit("/", 1)[-1]) for r in hub.writes} == {
        ("POST", "enrollment")
    }


async def test_a_second_fresh_read_does_not_enrol_again(tmp_path: Path):
    hub = Hub()
    discipline = _discipline(hub, tmp_path)
    await discipline.check(Boundary.APP_START)
    discipline.invalidate()
    await discipline.check(Boundary.SURFACE_OPEN)
    assert len(_enrolment_writes(hub)) == 1


async def test_v3_enrols_once_echoing_v3_never_v2(tmp_path: Path):
    """A hub serving ``bridge_consent_v3`` (agent-server #258, the #general
    disclosure) defaults on exactly like v2, and the enrolment echoes the
    version the member was SHOWN: claiming v2 for v3 bytes would record a
    consent to text the member never saw."""

    hub = Hub(
        version=CONSENT_VERSION_V3,
        accepted=[CONSENT_VERSION_V1, CONSENT_VERSION_V2, CONSENT_VERSION_V3],
    )
    await _discipline(hub, tmp_path).check(Boundary.APP_START)

    posts = _enrolment_writes(hub)
    assert len(posts) == 1
    assert json.loads(posts[0].content) == {
        "consent_version": CONSENT_VERSION_V3,
        "tenant_id": "tnt_1",
    }
    store = Store(tmp_path)
    owner = store.active_owner()
    assert owner is not None
    assert store.owner_consent_receipt(owner) == {
        "consent_version": CONSENT_VERSION_V3,
        "consent_ref": "bep_1",
    }
    from local_operator.team_bridge.scheduler import (
        _consent_receipt_is_current as current,
    )

    assert current(
        CONSENT_VERSION_V3,
        CONSENT_VERSION_V3,
        (CONSENT_VERSION_V1, CONSENT_VERSION_V2, CONSENT_VERSION_V3),
    )
    assert _local(tmp_path).default_enrollment == {"acc_1": "done"}


async def test_v3_served_but_hub_records_v2_commits_nothing(tmp_path: Path):
    """The local commit needs the hub's record to cite the version WE echoed."""

    def enroll(request: httpx.Request) -> httpx.Response:
        return _ok({"endpoint": _default_on_endpoint(), "settings": {"tenant_id": "tnt_1"}})

    hub = Hub(
        version=CONSENT_VERSION_V3,
        accepted=[CONSENT_VERSION_V2, CONSENT_VERSION_V3],
        enroll=enroll,
    )
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert len(_enrolment_writes(hub)) == 1
    assert Store(tmp_path).committed_owner_count() == 0


# -- every gate, failing individually => ZERO writes --------------------------

GATES = [
    pytest.param(
        dict(version=CONSENT_VERSION_V1, accepted=[CONSENT_VERSION_V1]), {}, id="served-v1"
    ),
    pytest.param(
        dict(version=CONSENT_VERSION_V1, accepted=[CONSENT_VERSION_V1, CONSENT_VERSION_V2]),
        {},
        id="served-v1-accepting-v1-and-v2",
    ),
    pytest.param(dict(accepted=None), {}, id="no-accepted-set"),
    pytest.param(dict(accepted=[CONSENT_VERSION_V1]), {}, id="v2-not-in-accepted"),
    pytest.param(dict(accepted=[]), {}, id="empty-accepted-set"),
    # Exact membership, never ordering: unknown later versions fail closed.
    pytest.param(dict(version="bridge_consent_v4", accepted=["bridge_consent_v4"]), {}, id="v4"),
    pytest.param(dict(version="bridge_consent_v10", accepted=["bridge_consent_v10"]), {}, id="v10"),
    pytest.param(
        dict(version=CONSENT_VERSION_V3, accepted=[CONSENT_VERSION_V1, CONSENT_VERSION_V2]),
        {},
        id="v3-not-in-accepted",
    ),
    pytest.param(dict(eligible=False), {}, id="not-eligible-F-or-A"),
    pytest.param(
        dict(endpoint=_default_on_endpoint("active", "settings")), {}, id="B-with-endpoint-active"
    ),
    pytest.param(dict(endpoint=_default_on_endpoint("paused")), {}, id="endpoint-paused"),
    pytest.param(dict(endpoint=_default_on_endpoint("disabled")), {}, id="endpoint-disabled"),
    pytest.param({}, dict(enabled=False), id="explicit-local-off"),
    pytest.param({}, dict(marker=True), id="account-marker-present"),
    # The status answer was read for acc_other but the signed-in account is
    # acc_1: the write must not be pinned to an account the answer is not for.
    pytest.param({}, dict(answer_account="acc_other"), id="answer-account-mismatch"),
]


@pytest.mark.parametrize(("hub_kwargs", "local_kwargs"), GATES)
async def test_each_gate_failing_alone_performs_zero_writes(
    tmp_path: Path, hub_kwargs: dict[str, Any], local_kwargs: dict[str, Any]
):
    if "enabled" in local_kwargs:
        _set_local(tmp_path, enabled=local_kwargs["enabled"])
    if local_kwargs.get("marker"):
        from local_operator.team_bridge.settings import record_default_enrollment

        record_default_enrollment(tmp_path, "acc_1")
    hub = Hub(**hub_kwargs)
    discipline = _discipline(hub, tmp_path)
    if "answer_account" in local_kwargs:
        real_payload_check = discipline._payload_check

        def _foreign_answer(*args: Any, **kwargs: Any):
            return replace(
                real_payload_check(*args, **kwargs),
                account_id=local_kwargs["answer_account"],
            )

        discipline._payload_check = _foreign_answer  # type: ignore[method-assign]

    await discipline.check(Boundary.APP_START)

    assert hub.writes == []
    assert Store(tmp_path).committed_owner_count() == 0


async def test_a_machine_that_already_holds_an_owner_does_not_ask_the_hub(tmp_path: Path):
    """No local commit is possible, so no hub endpoint is created either."""
    from local_operator.team_bridge.store import OwnerReceipt
    from local_operator.team_bridge.types import OwnerSnapshot

    Store(tmp_path).commit_enrollment(
        OwnerSnapshot(
            credential_id=9,
            account_id="acc_other",
            tenant_id="tnt_9",
            endpoint_id="bep_9",
            canonical_base_url="https://hub.example/v1",
            enrollment_generation=1,
        ).validated(),
        OwnerReceipt(consent_version=CONSENT_VERSION_V1, consent_ref="bep_9"),
    )
    hub = Hub()
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert hub.writes == []


async def test_a_signed_out_machine_makes_no_requests(tmp_path: Path):
    hub = Hub()
    discipline = StatusDiscipline(
        tmp_path,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(hub),
        store=FakeStore(rows=[]),
    )
    await discipline.check(Boundary.APP_START)
    assert hub.requests == []


async def test_a_login_switch_between_read_and_write_is_refused_locally(tmp_path: Path):
    """Gate 5: the write is pinned to the account the answer was read for."""
    hub = Hub()
    fake = FakeStore(
        rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})],
        switch_to=[FakeRow(2, data={"access": "tok2", "account_id": "acc_2"})],
        switch_after=2,  # the read resolves acc_1; the pinned write sees acc_2
    )
    discipline = StatusDiscipline(
        tmp_path,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(hub),
        store=fake,
    )
    await discipline.check(Boundary.APP_START)
    assert _enrolment_writes(hub) == []
    assert Store(tmp_path).committed_owner_count() == 0


# -- silence: older hub, 409, transport ---------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(
            lambda r: httpx.Response(404, json={"error": "x", "code": "not_found"}), id="404"
        ),
        pytest.param(
            lambda r: httpx.Response(405, json={"error": "x", "code": "bad_method"}), id="405"
        ),
        pytest.param(
            lambda r: httpx.Response(
                409,
                json={
                    "error": "x",
                    "code": "consent_version_unknown",
                    "details": {"current_version": "bridge_consent_v1"},
                },
            ),
            id="409",
        ),
        pytest.param(
            lambda r: httpx.Response(503, json={"error": "x", "code": "messaging_unavailable"}),
            id="503",
        ),
    ],
)
async def test_hub_refusals_leave_no_state_and_no_retry_loop(tmp_path: Path, answer):
    hub = Hub(enroll=answer)
    discipline = _discipline(hub, tmp_path)

    first = await discipline.check(Boundary.APP_START)
    discipline.invalidate()
    second = await discipline.check(Boundary.SURFACE_OPEN)

    assert len(_enrolment_writes(hub)) == 1  # debounced: never a loop
    for check in (first, second):
        assert check.error is None and check.state == "ready"
        assert surface_projection(check)["surface_state"] == "B"
    assert Store(tmp_path).committed_owner_count() == 0
    assert _local(tmp_path) == TeamBridgeSettings()


async def test_a_transport_failure_is_silent(tmp_path: Path):
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    hub = Hub(enroll=boom)
    check = await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert check.error is None
    assert surface_projection(check)["surface_state"] == "B"
    assert Store(tmp_path).committed_owner_count() == 0


async def test_a_hub_noop_commits_nothing(tmp_path: Path):
    """The hub answers 200 with the EXISTING (dialog) endpoint: nothing created here."""
    existing = _default_on_endpoint("active", "dialog")
    hub = Hub(enroll=lambda r: _ok({"endpoint": existing, "settings": {}}))
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert Store(tmp_path).committed_owner_count() == 0
    assert _local(tmp_path).default_enrollment == {}


# -- v1 is byte-identical to the hold -----------------------------------------


async def test_served_v1_and_served_v2_pair(tmp_path: Path):
    v1_root, v2_root = tmp_path / "v1", tmp_path / "v2"
    v1_root.mkdir()
    v2_root.mkdir()
    v1 = Hub(version=CONSENT_VERSION_V1, accepted=[CONSENT_VERSION_V1])
    v2 = Hub()
    await _discipline(v1, v1_root).check(Boundary.APP_START)
    await _discipline(v2, v2_root).check(Boundary.APP_START)

    assert [r.method for r in v1.requests] == ["GET"]  # the hold, unchanged
    assert not (v1_root / "config.yml").exists() or _local(v1_root) == TeamBridgeSettings()
    assert Store(v1_root).committed_owner_count() == 0
    assert len(_enrolment_writes(v2)) == 1
    assert Store(v2_root).committed_owner_count() == 1


def test_the_composed_default_follows_the_served_consent_only_when_absent():
    absent = TeamBridgeSettings.from_values({})
    assert absent.enabled is False  # DEFAULT_TEAM_BRIDGE_ENABLED is unchanged
    assert absent.enabled_given(False) is False
    assert absent.enabled_given(True) is True
    off = TeamBridgeSettings.from_values({"team_bridge": {"enabled": False}})
    on = TeamBridgeSettings.from_values({"team_bridge": {"enabled": True}})
    assert off.enabled_given(True) is False
    assert on.enabled_given(False) is True
    # A present-but-unreadable value fails closed even under a served v2.
    junk = TeamBridgeSettings.from_values({"team_bridge": {"enabled": None}})
    assert junk.enabled_given(True) is False


async def test_enabled_by_default_alone_starts_no_work_for_an_unenrolled_account(tmp_path: Path):
    """Absent key + v2 served + NO committed owner: every offline consumer is still off."""
    from local_operator.config import ConfigManager
    from local_operator.team_bridge.authority import authority_fence
    from local_operator.team_bridge.host import bridge_runtime_for_session

    hub = Hub(enroll=lambda r: httpx.Response(404, json={"error": "x", "code": "not_found"}))
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    runtime = bridge_runtime_for_session(config_manager=ConfigManager(tmp_path), session_id="s")
    assert runtime is None

    class _Runtime:
        config_dir = tmp_path
        owner = None

    assert authority_fence(_Runtime()) is not None


def test_default_on_in_force_requires_the_exact_accepted_pair():
    def check_for(version: str, accepted: Any):
        from local_operator.team_bridge.client import AcceptedTexts, StatusCheck

        texts = AcceptedTexts()
        consent = {"version": version, "text": "t"}
        if accepted is not None:
            consent["accepted_versions"] = accepted
        payload = {
            "api_version": "1",
            "tenants": [{"tenant_id": "t", "eligible": True, "endpoint": None}],
            "consent": consent,
        }
        texts.accept("consent", version=version, text="t")
        return StatusCheck(
            state="ready",
            boundary="x",
            payload=payload,
            from_cache=False,
            fetched_at=1.0,
            checked_at=1.0,
            error=None,
            account_id="acc_1",
            texts=texts.snapshot(),
        )

    assert default_on_in_force(check_for(CONSENT_VERSION_V2, [CONSENT_VERSION_V2])) is True
    assert default_on_in_force(check_for(CONSENT_VERSION_V2, None)) is False
    assert default_on_in_force(check_for(CONSENT_VERSION_V2, "bridge_consent_v2")) is False
    assert default_on_in_force(check_for(CONSENT_VERSION_V2, [CONSENT_VERSION_V1])) is False
    served_v1_both = check_for(CONSENT_VERSION_V1, [CONSENT_VERSION_V1, CONSENT_VERSION_V2])
    assert default_on_in_force(served_v1_both) is False
    # bridge_consent_v3 (the #general disclosure) defaults on like v2 ...
    v3 = "bridge_consent_v3"
    assert default_on_in_force(check_for(v3, [CONSENT_VERSION_V2, v3])) is True
    assert default_on_in_force(check_for(v3, [CONSENT_VERSION_V2])) is False
    # ... and nothing past it is inferred by ordering.
    for later in ("bridge_consent_v4", "bridge_consent_v10"):
        assert default_on_in_force(check_for(later, [CONSENT_VERSION_V2, v3, later])) is False
    # Served v3 bytes that differ from the bytes this client accepted for v3
    # (a changed-in-place re-serve) authorise nothing.
    mismatched = check_for(v3, [v3])
    assert isinstance(mismatched.payload, dict)
    mismatched.payload["consent"]["text"] = "different v3 bytes"
    assert default_on_in_force(mismatched) is False


async def test_v3_changed_in_place_is_refused_and_never_defaults_on(tmp_path: Path):
    """Same version, different bytes, on a later answer: refused by the
    accepted-text record (immutable once versioned), so nothing is enrolled."""

    from local_operator.team_bridge.client import AcceptedTexts

    texts = AcceptedTexts()
    assert texts.accept("consent", version="bridge_consent_v3", text=V3_TEXT) is not None
    assert texts.accept("consent", version="bridge_consent_v3", text="edited v3") is None
    assert texts.rejected == ["consent"]


# -- Turn off: sticky across restart, refresh and re-sign-in ------------------


async def test_turn_off_is_sticky_across_restart_refresh_and_resignin(tmp_path: Path):
    hub = Hub()
    discipline = _discipline(hub, tmp_path)
    await discipline.check(Boundary.APP_START)
    assert len(_enrolment_writes(hub)) == 1

    client = tb_client.TeamBridgeClient(
        tmp_path,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(hub),
        store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})]),
    )
    result = await client.put_settings(
        state="disabled", tenant_id="tnt_1", expected_account_id="acc_1"
    )
    assert result["endpoint"]["state"] == "disabled"
    puts = [r for r in hub.writes if r.method == "PUT"]
    assert puts
    assert json.loads(puts[-1].content) == {"state": "disabled", "tenant_id": "tnt_1"}

    local = _local(tmp_path)
    assert local.enabled is False and local.enabled_is_set
    assert local.default_enrollment == {"acc_1": "done"}

    # The marker layer, pinned after a REAL Turn off: delete the explicit key
    # (as a hand edit would) and a fresh discipline must still not enrol.
    _remove_enabled_key(tmp_path)
    assert not _local(tmp_path).enabled_is_set
    hub.endpoint = None
    before_marker_only = len(hub.writes)
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert len(hub.writes) == before_marker_only
    _set_local(tmp_path, enabled=False)

    # Restart-like: a FRESH discipline, status refresh, and a re-sign-in as the
    # same account; and even a hub that (wrongly) reports no endpoint again.
    hub.endpoint = None
    before = len(hub.writes)
    for _ in range(2):
        fresh = _discipline(hub, tmp_path)
        await fresh.check(Boundary.APP_START)
        fresh.invalidate()
        await fresh.check(Boundary.SURFACE_OPEN)
    assert len(hub.writes) == before
    assert len(_enrolment_writes(hub)) == 1


async def test_removing_only_the_explicit_key_still_does_not_re_enrol(tmp_path: Path):
    """The per-account marker is the second layer of stickiness."""
    from local_operator.team_bridge.settings import record_default_enrollment

    record_default_enrollment(tmp_path, "acc_1")
    hub = Hub()
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert hub.writes == []


async def test_enroll_default_on_body_never_carries_consented_via(tmp_path: Path):
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen.append(request.content)
            return _ok({"endpoint": _default_on_endpoint(), "settings": {}})
        return httpx.Response(404, json={"error": "x", "code": "not_found"})

    client = tb_client.TeamBridgeClient(
        tmp_path,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(handler),
        store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})]),
    )
    await client.enroll_default_on(
        tenant_id="tnt_1", expected_account_id="acc_1", consent_version=CONSENT_VERSION_V2
    )
    assert seen and b"consented_via" not in seen[0]
    import inspect

    assert "consented_via" not in inspect.signature(client.enroll_default_on).parameters


@pytest.mark.parametrize(
    "version", ["bridge_consent_v1", "bridge_consent_v4", "bridge_consent_v10"]
)
async def test_enroll_default_on_refuses_a_non_default_on_version_before_any_io(
    tmp_path: Path, version: str
):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"endpoint": _default_on_endpoint(), "settings": {}})

    client = tb_client.TeamBridgeClient(
        tmp_path,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(handler),
        store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})]),
    )
    with pytest.raises(ValueError):
        await client.enroll_default_on(
            tenant_id="tnt_1", expected_account_id="acc_1", consent_version=version
        )
    assert seen == []


def _remove_enabled_key(root: Path) -> None:
    """Delete ``team_bridge.enabled`` from the real document, keeping siblings.

    ``settings_io._delete`` rather than a rebuilt section: the config writer
    copies every disk value the payload does not model straight back, so a
    delete that is not DECLARED is undone by the very write that performs it
    (``drop=`` in ``ConfigManager._write_config`` is the only removal path).
    This is main's rule for every settings write; the helper predates it.
    """

    from local_operator import settings_io
    from local_operator.config import ConfigManager

    settings_io._delete(ConfigManager(root), ("team_bridge", "enabled"))


# -- M1: an explicit OFF landing DURING the enrolment round trip wins ----------


def _async_hub(hub: Hub, during_enroll: Callable[[], Any]):
    """Wrap ``hub`` so ``during_enroll`` runs after the hub accepted the POST and
    before the client sees the answer: the exact window the review found."""

    async def handler(request: httpx.Request) -> httpx.Response:
        response = hub(request)
        if request.method == "POST" and request.url.path.endswith("/messaging/enrollment"):
            await during_enroll()
        return response

    return handler


def _discipline_over(handler: Any, root: Path) -> StatusDiscipline:
    return StatusDiscipline(
        root,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(handler),
        store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})]),
    )


async def test_an_explicit_off_landing_during_the_post_is_not_overwritten(tmp_path: Path):
    hub = Hub()

    async def settings_edit() -> None:
        _set_local(tmp_path, enabled=False)

    discipline = _discipline_over(_async_hub(hub, settings_edit), tmp_path)
    await discipline.check(Boundary.APP_START)

    local = _local(tmp_path)
    assert local.enabled is False and local.enabled_is_set  # never flipped to true
    # No owner or receipt: explicit false always wins, so nothing was committed.
    assert Store(tmp_path).committed_owner_count() == 0


async def test_a_turn_off_landing_between_the_post_and_the_writes_wins(tmp_path: Path):
    hub = Hub()

    async def turn_off() -> None:
        client = tb_client.TeamBridgeClient(
            tmp_path,
            base_url="https://hub.example/v1",
            transport=httpx.MockTransport(hub),
            store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})]),
        )
        await client.put_settings(state="disabled", tenant_id="tnt_1", expected_account_id="acc_1")

    discipline = _discipline_over(_async_hub(hub, turn_off), tmp_path)
    await discipline.check(Boundary.APP_START)

    puts = [r for r in hub.writes if r.method == "PUT"]
    assert len(puts) == 1 and json.loads(puts[0].content)["state"] == "disabled"
    local = _local(tmp_path)
    assert local.enabled is False and local.enabled_is_set
    assert local.default_enrollment == {"acc_1": "done"}  # the Turn-off marker
    assert Store(tmp_path).committed_owner_count() == 0


async def test_the_post_enrol_write_never_overwrites_an_explicit_value(tmp_path: Path):
    """Even past the commit veto, the ``enabled`` write is conditional on absence."""
    from local_operator.team_bridge.settings import record_local_enabled_if_unset

    assert record_local_enabled_if_unset(tmp_path) is True
    assert _local(tmp_path).enabled is True
    _set_local(tmp_path, enabled=False)
    assert record_local_enabled_if_unset(tmp_path) is False
    assert _local(tmp_path).enabled is False


async def test_an_off_landing_after_the_owner_commit_is_not_overwritten_with_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The residual window: past the veto, the ``enabled`` write is still conditional.

    The veto and the commit have no await between them, so the only OFF that can
    still land is one after the commit. It keeps its ``false`` (the committed
    owner then sits behind the explicit-OFF fences every consumer reads, exactly
    as after any explicit disable) instead of being flipped to ``true``.
    """
    real = tb_client.record_default_enrollment

    def record_then_turn_off(config_dir: Path, account_id: str) -> None:
        real(config_dir, account_id)
        _set_local(config_dir, enabled=False)

    monkeypatch.setattr(tb_client, "record_default_enrollment", record_then_turn_off)
    await _discipline(Hub(), tmp_path).check(Boundary.APP_START)

    local = _local(tmp_path)
    assert local.enabled is False and local.enabled_is_set


async def test_turn_off_writes_its_own_marker_without_help_from_the_enrol_path(tmp_path: Path):
    """Pin ``_apply_local_opt_out``'s marker on its own.

    The default enrolment also writes the marker, so a test that enrols first
    cannot tell the two writers apart. Here the endpoint pre-exists (enabled by
    hand elsewhere, no marker), the member turns it off, the explicit key is then
    removed and the endpoint is gone again: only the Turn-off marker stands
    between that account and a re-enrolment.
    """
    hub = Hub(endpoint=_default_on_endpoint("active", "settings"))
    client = tb_client.TeamBridgeClient(
        tmp_path,
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(hub),
        store=FakeStore(rows=[FakeRow(1, data={"access": "tok", "account_id": "acc_1"})]),
    )
    await client.put_settings(state="disabled", tenant_id="tnt_1", expected_account_id="acc_1")
    assert _local(tmp_path).default_enrollment == {"acc_1": "done"}

    _remove_enabled_key(tmp_path)
    assert not _local(tmp_path).enabled_is_set
    hub.endpoint = None
    before = len(hub.writes)
    await _discipline(hub, tmp_path).check(Boundary.APP_START)
    assert len(hub.writes) == before
    assert _enrolment_writes(hub) == []
