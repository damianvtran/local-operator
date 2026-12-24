"""Forge workers on the owner: the switch, the front door and the secret that never leaves.

The borrower is treated as hostile, so the rules are driven by raw ``net_broker`` frames
over a real link between two relays, never through a borrower-side helper. The job pool is
a small fake with ``ForgeJobs``' interface: this file is about what may reach it.
"""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
import yaml

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.network import relay, store
from local_operator.network.credentials import offers
from local_operator.network.credentials import owner as owner_mod
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials import sync
from local_operator.network.credentials.forge import dispatch, gate, workers
from local_operator.network.credentials.forge.errors import (
    REFUSAL_CODES,
    ForgeConfigError,
    ForgeRefusal,
)
from local_operator.network.credentials.types import FORGE_KINDS
from local_operator.network.types import MeshRefusal
from tests.unit.network.test_credentials_real_link import _lop_network
from tests.unit.network.test_github_source_ladder import _seed_secret
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _pair,
    devices,
)

SECRET_NAME = "ACME_BOT_TOKEN"
SECRET_VALUE = "marker-value-of-the-acme-bot"
ACME = {
    "host": "gitlab.example",
    "owner": "acme",
    "login": "acme-bot",
    "bot_id": 1001,
    "assignee_id": 2002,
    "secret": SECRET_NAME,
}
GLOBEX = {
    "host": "github.example",
    "owner": "globex",
    "login": "globex-bot[bot]",
    "bot_id": 1002,
    "app_id": 11,
    "installation_id": 12,
    "secret": "GLOBEX_BOT_KEY",
}


def _configure(root: Path, configured: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.yml"
    forge = {"workers": configured, "github_enabled": True}
    values = {"network": {"credentials": {"forge": forge}}}
    path.write_text(yaml.safe_dump({"version": "0.0.0", "values": values}), encoding="utf-8")


class _FakeJobs:
    """``ForgeJobs``' interface. ``hold`` keeps started work waiting until released."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.by_request: dict[str, str] = {}
        self.killed: list[tuple[str | None, str | None, str]] = []
        self.calls: list[str] = []
        self.closed = False
        self.hold = threading.Event()
        self.hold.set()

    def start(self, worker: Any, device_id: str, verb: str, fn: Any, request_id: str) -> Any:
        # The pool's replay rule: a repeated id gets the earlier job, whatever was asked.
        if request_id and request_id in self.by_request:
            return {"job": self.by_request[request_id]}
        job_id = f"job{len(self.jobs)}"
        self.by_request[request_id] = job_id
        row: dict[str, Any] = {"device": device_id, "state": "running"}
        self.jobs[job_id] = row

        def work() -> None:
            self.hold.wait(20)
            try:
                row.update(result=fn(SimpleNamespace(id=job_id)), state="done")
            except ForgeRefusal as exc:
                row.update(error=exc.to_detail(), state="failed")

        row["thread"] = threading.Thread(target=work, daemon=True)
        row["thread"].start()
        return {"job": job_id}

    def _row(self, job_id: str, device_id: str) -> dict[str, Any]:
        row = self.jobs[job_id]
        assert row["device"] == device_id
        return row

    def poll(self, job_id: str, device_id: str) -> dict[str, Any]:
        self.calls.append("poll")
        row = self._row(job_id, device_id)
        return {"job": job_id, **{k: row[k] for k in ("state", "result", "error") if k in row}}

    def cancel(self, job_id: str, device_id: str) -> dict[str, Any]:
        self.calls.append("cancel")
        return {"job": job_id, "state": "failed"}

    def chunk_put(self, job_id: str, device_id: str, offset: int, data: bytes) -> dict[str, Any]:
        self.calls.append("chunk_put")
        return {"received": offset + len(data)}

    def chunk_get(self, job_id: str, device_id: str, offset: int, limit: int) -> dict[str, Any]:
        self.calls.append("chunk_get")
        return {"data": "", "offset": offset, "size": limit, "eof": True}

    def kill(
        self, worker_name: str | None = None, device_id: str | None = None, *, cause: str
    ) -> int:
        self.killed.append((worker_name, device_id, cause))
        return 1

    def close(self) -> None:
        self.closed = True

    def finish(self) -> None:
        self.hold.set()
        for row in self.jobs.values():
            row["thread"].join(20)


@pytest.fixture()
def verbs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The verb table, emptied of the real verbs for this test."""
    table: dict[str, Any] = {}
    monkeypatch.setattr(dispatch, "_handlers", table)
    monkeypatch.setattr(dispatch, "_loaded", True)
    return table


@pytest.fixture()
def mesh(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, verbs: dict[str, Any]
) -> Iterator[Any]:
    """Owner A with two workers configured, borrower B linked to it with ``broker_credential``.

    B gets the capability up front so that a refusal here is the forge code's own and not
    the transport's.
    """
    pair_devices = request.getfixturevalue("devices")
    server_a, server_b, host, port = pair_devices
    record, _host, _port = _pair(pair_devices, monkeypatch, role="drive")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
    borrower = server_b.identity.device_id
    with store.mutate(record.network_id, server_a.root) as mine:
        relay.set_member_capabilities(mine, device_id=borrower, grant=["broker_credential"])
        store.save(mine, server_a.root)
    with store.mutate(record.network_id, server_b.root) as copy:
        owner_row = copy.member(server_a.identity.device_id)
        assert owner_row is not None
        owner_row.endpoints = [f"{host}:{port}"]
        store.save(copy, server_b.root)
    _configure(server_a.root, {"acme": ACME, "globex": GLOBEX})
    _seed_secret(server_a.root, SECRET_NAME, SECRET_VALUE)
    jobs = _FakeJobs()
    monkeypatch.setattr(dispatch, "_new_jobs", lambda _server: jobs)
    server_b.start()
    verbs["echo"] = lambda ctx, fields: {"device": ctx.device_id, "fields": fields}
    try:
        yield SimpleNamespace(
            a=server_a,
            b=server_b,
            network_id=record.network_id,
            owner=server_a.identity.device_id,
            borrower=borrower,
            jobs=jobs,
            verbs=verbs,
        )
    finally:
        jobs.finish()
        server_b.stop()


def _raw(mesh: Any, **frame: Any) -> dict[str, Any]:
    """One hand-built frame from B's relay to A's, and the reply detail."""
    link, _why = mesh.b._ensure_link_with_reason(mesh.owner)  # noqa: SLF001 — the dial seam
    assert link is not None
    reply = link.request(
        {"op": "net_broker", "req": mesh.b._next_relay_req(), **frame},  # noqa: SLF001
        timeout=20.0,
    )
    assert isinstance(reply, dict), reply
    assert SECRET_VALUE not in json.dumps(reply) and SECRET_NAME not in json.dumps(reply)
    detail = reply.get("detail")
    assert isinstance(detail, dict), reply
    return detail


def _switch(mesh: Any, on: bool, name: str = "acme", device: str = "") -> None:
    """The holder row, written the way the owner's verbs write it."""
    key = workers.forge_key(name)
    with placement_mod.mutate(mesh.network_id, mesh.a.root, self_device=mesh.owner) as document:
        if on and document.entry(key) is None:
            kind, _provider, label = offers.shape_for_key(key, mesh.a.root)
            document.declare(
                key,
                owner_device=mesh.owner,
                kind=kind,
                identity_label=label,
                by=mesh.owner,
            )
        target = device or mesh.borrower
        if on:
            document.grant(key, target, scope="device", by=mesh.owner)
        else:
            document.revoke(key, target, by=mesh.owner)


def _start(mesh: Any, **frame: Any) -> dict[str, Any]:
    return _raw(mesh, **{"kind": "forge_start", "key": "forge:acme", "verb": "echo", **frame})


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------


def test_every_kind_is_refused_while_the_switch_is_off(mesh: Any) -> None:
    """Never on, then on and off again: a job started meanwhile yields nothing more."""
    for kind in sorted(FORGE_KINDS):
        for key in ({"key": "forge:acme"}, {}):
            assert _raw(mesh, kind=kind, verb="echo", job="x", **key)["code"] == "access_off"

    _switch(mesh, True)
    job = _start(mesh)["job"]
    mesh.jobs.finish()
    assert _raw(mesh, kind="forge_poll", key="forge:acme", job=job)["state"] == "done"
    mesh.jobs.calls.clear()

    _switch(mesh, False)
    for kind in sorted(FORGE_KINDS):
        detail = _raw(mesh, kind=kind, key="forge:acme", verb="echo", job=job, data="")
        assert detail["code"] == "access_off", kind
    assert mesh.jobs.calls == [] and len(mesh.jobs.jobs) == 1, "a refused kind reached the pool"


def test_an_open_worker_is_described_without_its_secret_and_the_other_stays_unknown(
    mesh: Any,
) -> None:
    _switch(mesh, True)
    expected = {k: v for k, v in ACME.items() if k != "secret"} | {"name": "acme", "kind": "gitlab"}
    assert _raw(mesh, kind="forge_describe", key="forge:acme") == {
        "kind": "forge",
        "workers": [expected],
    }
    assert _raw(mesh, kind="forge_describe", key="forge:globex")["code"] == "access_off"
    # "Off" and "no such worker" are one answer, apart from the name the borrower itself sent.
    off = _raw(mesh, kind="forge_describe", key="forge:globex")["message"]
    unknown = _raw(mesh, kind="forge_describe", key="forge:nosuch")["message"]
    assert off.replace("globex", "nosuch") == unknown


def test_the_caller_is_the_link_and_not_the_frame(mesh: Any) -> None:
    other = "d-" + "0" * 20
    _switch(mesh, True, name="globex", device=other)
    claim = {"from_device": other, "device_id": other}
    assert _start(mesh, key="forge:globex", **claim)["code"] == "access_off"

    _switch(mesh, True)
    job = _start(mesh, fields={"device_id": other}, **claim)["job"]
    mesh.jobs.finish()
    result = _raw(mesh, kind="forge_poll", key="forge:acme", job=job)["result"]
    assert result["device"] == mesh.borrower


def test_a_borrower_cannot_write_the_switch(mesh: Any) -> None:
    """Every frame that carries placement rows, naming either device as the owner."""
    from local_operator.network.credentials.reconcile import PUSH_ORIGIN
    from local_operator.network.credentials.share_push import SHARE_PUSH_ORIGIN

    def rows(owner: str, holders: list[str]) -> dict[str, Any]:
        return {
            "schema": placement_mod.PLACEMENT_SCHEMA,
            "network_id": mesh.network_id,
            "credentials": [
                {
                    "key": "forge:acme",
                    "provider": "forge:acme",
                    "kind": "forge-worker",
                    "owner_device": owner,
                    "holders": [{"device": d, "scope": "device"} for d in holders],
                    "doc_rev": 999,
                }
            ],
        }

    def push(document: dict[str, Any]) -> None:
        for origin in ("", PUSH_ORIGIN, SHARE_PUSH_ORIGIN):
            _raw(mesh, kind="placement", origin=origin, document=document, **document)

    _switch(mesh, True, "globex")  # the owner lends something, so it reads placement frames
    both = [mesh.owner, mesh.borrower]
    for owner in both:
        push(rows(owner, both))
        assert _start(mesh)["code"] == "access_off"
    # The claim did not take the key either: the owner can still switch it on.
    _switch(mesh, True)
    assert "job" in _start(mesh)
    # Nor can the borrower take it away again.
    push(rows(mesh.owner, [mesh.owner]))
    push(rows(mesh.borrower, [mesh.borrower]))
    assert "job" in _start(mesh)


def test_a_peers_claim_adopted_before_the_worker_existed_opens_nothing(mesh: Any) -> None:
    """Such a row can be on disk already, naming the borrower as owner and as holder."""
    key = workers.forge_key("acme")
    with placement_mod.mutate(mesh.network_id, mesh.a.root, self_device=mesh.owner) as document:
        document.declare(key, owner_device=mesh.borrower, kind="forge-worker", by=mesh.borrower)
    assert _start(mesh)["code"] == "access_off"


def test_only_the_owner_may_share_or_revoke_and_only_for_a_device(mesh: Any) -> None:
    _switch(mesh, True)
    document = placement_mod.PlacementDocument.load(mesh.network_id, mesh.a.root)
    for call in (document.grant, document.revoke):
        with pytest.raises(MeshRefusal) as refused:
            call("forge:acme", mesh.borrower, by=mesh.borrower)
        assert refused.value.code == "not_owner"
    with pytest.raises(MeshRefusal, match="not for one session"):
        document.grant("forge:acme", mesh.borrower, scope="session", by=mesh.owner)


def test_a_session_scoped_row_in_a_hand_written_file_is_off(mesh: Any) -> None:
    _switch(mesh, True)
    path = placement_mod.placement_path(mesh.network_id, mesh.a.root)
    data = json.loads(path.read_text())
    for row in data["credentials"]:
        for holder in row["holders"]:
            holder["scope"] = "session"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _start(mesh)["code"] == "access_off"


def test_a_forge_key_lends_no_grant_and_no_copy(mesh: Any) -> None:
    _switch(mesh, True)
    assert _raw(mesh, kind="grant", key="forge:acme", provider="forge:acme")["code"] == (
        "unsupported"
    )
    assert _raw(mesh, kind="copy", key="forge:acme")["kind"] == "error"


@pytest.mark.parametrize("cause", ["removed", "panic", "revoked"])
def test_access_that_ends_outside_the_holder_row_is_off(mesh: Any, cause: str) -> None:
    """Each source of "no" alone, with the holder row still naming the borrower."""
    _switch(mesh, True)
    acme = workers.load_workers(mesh.a.root)["acme"]
    gate.require_open(mesh.a, mesh.network_id, mesh.borrower, acme)
    if cause == "revoked":
        from local_operator.network.credentials import consent

        consent.restrict_and_revoke(
            mesh.network_id,
            mesh.owner,
            mesh.borrower,
            {"credential_key": "forge:acme"},
            "owner-revoke:1",
            mesh.a.root,
        )
        _switch(mesh, True)  # a stale or hand-restored row
    else:
        with store.mutate(mesh.network_id, mesh.a.root) as record:
            if cause == "panic":
                record.trust = "untrusted"
            else:
                member = record.member(mesh.borrower)
                assert member is not None
                member.removed_at = 1.0
            store.save(record, mesh.a.root)
    with pytest.raises(ForgeRefusal) as refused:
        gate.require_open(mesh.a, mesh.network_id, mesh.borrower, acme)
    assert refused.value.code == "access_off"


# ---------------------------------------------------------------------------
# Verbs and jobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verb", ["merge", "approve", "rerun", "", None, 3, ["echo"]])
def test_an_unregistered_verb_never_starts(mesh: Any, verb: Any) -> None:
    _switch(mesh, True)
    assert _start(mesh, verb=verb)["code"] == "mac_only"
    assert mesh.jobs.jobs == {}


def test_the_switch_is_read_again_when_work_begins_and_before_a_write(mesh: Any) -> None:
    wrote: list[str] = []
    entered, go = threading.Event(), threading.Event()

    def write(ctx: Any, fields: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        assert go.wait(20)
        ctx.recheck()
        wrote.append(ctx.device_id)
        return {}

    mesh.verbs["write"] = write
    _switch(mesh, True)
    running = _start(mesh, verb="write")["job"]
    assert entered.wait(20)
    mesh.jobs.hold.clear()
    queued = _start(mesh, verb="write")["job"]
    entered.clear()
    _switch(mesh, False)
    go.set()
    mesh.jobs.finish()
    assert wrote == [] and not entered.is_set(), "queued work began, or a write went through"
    _switch(mesh, True)
    for job in (running, queued):
        reply = _raw(mesh, kind="forge_poll", key="forge:acme", job=job)
        assert reply["error"]["code"] == "access_off"


def test_a_changed_worker_ends_the_operations_begun_for_the_old_one(mesh: Any) -> None:
    _switch(mesh, True)
    acme = workers.load_workers(mesh.a.root)["acme"]
    _configure(mesh.a.root, {"acme": {**ACME, "owner": "initech"}})
    with pytest.raises(ForgeRefusal):
        gate.require_open(mesh.a, mesh.network_id, mesh.borrower, acme)


def test_a_job_is_reachable_only_through_the_worker_it_was_started_with(mesh: Any) -> None:
    _switch(mesh, True)
    _switch(mesh, True, name="globex")
    job = _start(mesh)["job"]
    _switch(mesh, False)
    assert _raw(mesh, kind="forge_poll", key="forge:globex", job=job)["code"] == "forge_error"
    for forged in (job.split(".")[0], job[:-1] + "x", "é", None, 7):
        assert _raw(mesh, kind="forge_poll", key="forge:globex", job=forged)["kind"] == "error"
    assert mesh.jobs.calls == []


def test_an_unexpected_failure_reveals_nothing(mesh: Any) -> None:
    def broken(ctx: Any, fields: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(f"remote said {SECRET_VALUE}")

    mesh.verbs["broken"] = broken
    _switch(mesh, True)
    job = _start(mesh, verb="broken")["job"]
    mesh.jobs.finish()
    reply = _raw(mesh, kind="forge_poll", key="forge:acme", job=job)  # asserts the marker is absent
    assert reply["error"]["code"] == "forge_error"


def test_malformed_operations_are_refused(mesh: Any) -> None:
    _switch(mesh, True)
    assert _start(mesh, fields=["x"])["code"] == "forge_error"
    assert _start(mesh, request_id="a b")["code"] == "forge_error"
    job = _start(mesh)["job"]
    put = {"kind": "forge_chunk_put", "key": "forge:acme", "job": job}
    assert _raw(mesh, **put, offset=2, data=base64.b64encode(b"abc").decode())["received"] == 5
    assert _raw(mesh, **put, offset=-1, data="")["code"] == "forge_error"
    assert _raw(mesh, **put, offset=True, data="")["code"] == "forge_error"
    assert _raw(mesh, **put, offset=0, data="%%")["code"] == "forge_error"
    big = base64.b64encode(b"x" * (dispatch.MAX_CHUNK_BYTES + 3)).decode()
    assert _raw(mesh, **put, offset=0, data=big)["code"] == "too_large"
    get = {**put, "kind": "forge_chunk_get", "offset": 0, "limit": 1 << 40}
    assert _raw(mesh, **get)["size"] == dispatch.MAX_CHUNK_BYTES


def test_a_repeated_request_id_replays_only_the_same_request(mesh: Any) -> None:
    _switch(mesh, True)
    mesh.verbs["other"] = mesh.verbs["echo"]
    mesh.verbs["echo_id"] = lambda ctx, fields: {"request_id": ctx.request_id}

    def start(verb: str, request_id: str = "r-1", **fields: Any) -> str:
        return str(_start(mesh, verb=verb, request_id=request_id, fields=fields)["job"])

    first = start("echo", body="one", n=1)
    assert start("echo", n=1, body="one") == first, "a lost reply is retried under one job"
    others = {start("echo", body="two", n=1), start("other", body="one", n=1)}
    others |= {start("echo", "r-2", body="one", n=1), start("echo", "", body="one", n=1)}
    others.add(start("echo", "", body="one", n=1))
    assert len(others) == 5 and first not in others
    # The handler still gets the borrower's own id: its replay store is keyed by it.
    job = start("echo_id", "r-3")
    mesh.jobs.finish()
    reply = _raw(mesh, kind="forge_poll", key=workers.forge_key("acme"), job=job)
    assert reply["result"] == {"request_id": "r-3"}


def test_each_operation_leaves_one_audit_row(mesh: Any) -> None:
    _switch(mesh, True)
    _start(mesh)
    mesh.jobs.finish()
    _start(mesh, verb="merge")
    mesh.a.audit.flush()
    rows = [r["detail"] for r in mesh.a.audit.tail(200) if r.get("event") == "credential.forge"]
    assert [(r["verb"], r["code"], r["sub"]) for r in rows] == [
        ("echo", "ok", mesh.borrower),
        ("unknown", "mac_only", mesh.borrower),
    ]


# ---------------------------------------------------------------------------
# Cut-off
# ---------------------------------------------------------------------------


def test_the_operators_verbs_switch_on_and_off_and_end_running_work(
    mesh: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """``credential share|revoke`` through the real parser and the owner's own relay."""
    name = mesh.b.identity.name
    assert _lop_network("credential", "share", "forge:acme", "--with", name) == 0
    assert "job" in _start(mesh)
    assert _lop_network("credential", "revoke", "forge:acme", "--from", name) == 0
    assert ("acme", mesh.borrower, "revoked") in mesh.jobs.killed
    out = capsys.readouterr().out
    assert "running operations ended: 1" in out and "token expires" not in out
    acme = workers.load_workers(mesh.a.root)["acme"]
    with pytest.raises(ForgeRefusal):
        gate.require_open(mesh.a, mesh.network_id, mesh.borrower, acme)


def test_panic_removal_and_shutdown_end_running_work_without_a_broker(mesh: Any) -> None:
    _switch(mesh, True)
    _start(mesh)
    setattr(mesh.a, owner_mod._BROKER_ATTR, None)  # noqa: SLF001 — a relay that lent nothing
    owner_mod.revoke_lent_on_panic(mesh.a, "another-network")
    owner_mod.revoke_lent_on_removal(mesh.a, "another-network", [mesh.borrower])
    assert mesh.jobs.killed == [(None, None, "panic"), (None, mesh.borrower, "member_removed")]
    mesh.a.stop()
    assert mesh.jobs.closed
    with pytest.raises(ForgeRefusal, match="shutting down"):
        dispatch.jobs_for_relay(mesh.a)


# ---------------------------------------------------------------------------
# The bot's secret
# ---------------------------------------------------------------------------

VARIANTS = [SECRET_NAME, SECRET_NAME.lower(), SECRET_NAME.title(), f" {SECRET_NAME} "]


@pytest.mark.parametrize("name", VARIANTS)
def test_no_row_can_be_written_for_a_workers_secret(mesh: Any, name: str) -> None:
    document = placement_mod.PlacementDocument(mesh.network_id, root=mesh.a.root)
    key = f"secret:{name}"
    with pytest.raises(MeshRefusal) as refused:
        document.declare(key, owner_device=mesh.owner, by=mesh.owner)
    assert refused.value.code == "local_only"
    assert sync.SyncState(mesh.network_id, root=mesh.a.root).mark_for(key) == sync.MARK_LOCAL_ONLY


def test_the_share_and_mark_verbs_refuse_a_workers_secret(mesh: Any) -> None:
    name = mesh.b.identity.name
    for argv in (
        ("credential", "share", f"secret:{SECRET_NAME}", "--with", name),
        ("credential", "share", SECRET_NAME, "--with", name),
        ("credential", "mark", SECRET_NAME, "sync"),
    ):
        try:
            assert _lop_network(*argv) != 0, argv
        except MeshRefusal as refusal:
            assert refusal.code == "local_only", argv
    document = placement_mod.PlacementDocument.load(mesh.network_id, mesh.a.root)
    assert document.entry(f"secret:{SECRET_NAME}") is None


def test_a_row_older_than_the_worker_is_neither_served_nor_named(mesh: Any) -> None:
    """The secret was shared as an ordinary one, then a worker was configured with it."""
    key = f"secret:{SECRET_NAME}"
    configured = {"acme": ACME, "globex": GLOBEX}
    _configure(mesh.a.root, {"globex": GLOBEX})
    with placement_mod.mutate(mesh.network_id, mesh.a.root, self_device=mesh.owner) as document:
        document.declare(key, owner_device=mesh.owner, kind="store-secret", by=mesh.owner)
        document.grant(key, mesh.borrower, by=mesh.owner)
        entry = document.entry(key)
    assert entry is not None
    assert sync.read_copy_value(None, key, entry, root=mesh.a.root) is not None, "control"

    _configure(mesh.a.root, configured)
    _switch(mesh, True, "globex")  # the owner lends something else, so it has a broker
    link, _why = mesh.b._ensure_link_with_reason(mesh.owner)  # noqa: SLF001
    frame = {"op": "net_broker", "req": 90001, "kind": "copy", "key": key}
    reply = link.request(frame, timeout=20.0)
    assert reply["detail"]["code"] == "local_only" and SECRET_VALUE not in json.dumps(reply)
    # ``_raw`` asserts that neither the value nor the name is in the document it pulls.
    assert "document" in _raw(mesh, kind="placement", want="pull")
    assert sync.read_copy_value(None, key, entry, root=mesh.a.root) is None
    engine = sync.sync_for_relay(mesh.a)
    if engine is not None:
        assert engine._pending_announces(mesh.borrower)[1] == []  # noqa: SLF001


def test_offers_list_workers_switched_off_and_never_their_secrets(mesh: Any) -> None:
    _seed_secret(mesh.a.root, "ORDINARY", "ordinary")
    for network_id in ("", mesh.network_id):
        items = {i["key"]: i for i in offers.build_items(mesh.a.root, network_id=network_id)}
        assert {"forge:acme", "forge:globex", "secret:ORDINARY"} <= set(items)
        assert items["forge:acme"]["share"] is False
        assert f"secret:{SECRET_NAME}" not in items
    assert offers.is_pool_excluded_key("forge:acme")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MALFORMED: dict[str, Any] = {
    "not a mapping": ["acme"],
    "entry not a mapping": {"acme": "x"},
    "bad name": {"Ac me": ACME},
    "unknown field": {"acme": {**ACME, "hots": "x"}},
    "no secret": {"acme": {k: v for k, v in ACME.items() if k != "secret"}},
    "url as host": {"acme": {**ACME, "host": "https://gitlab.example"}},
    "owner escapes": {"acme": {**ACME, "owner": "acme/.."}},
    "boolean id": {"acme": {**ACME, "bot_id": True}},
    "half an app": {"acme": {**ACME, "app_id": 1}},
    "github with a token": {"acme": {**ACME, "host": "github.com"}},
    "lent another way": {"acme": {**ACME, "secret": "github_token"}},
    "github with a token on a port": {"acme": {**ACME, "host": "github.com:443"}},
    "port out of range": {"acme": {**ACME, "host": "gitlab.example:70000"}},
    "overlap on the usual port": {
        "acme": ACME,
        "same": {**ACME, "host": "gitlab.example:0443"},
    },
    "overlap": {"acme": ACME, "sub": {**ACME, "owner": "ACME/team"}},
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_a_malformed_entry_stops_every_worker_and_shares_nothing(tmp_path: Path, case: str) -> None:
    _configure(tmp_path, {"globex": GLOBEX, **MALFORMED[case]} if case != "not a mapping" else [1])
    with pytest.raises(ForgeConfigError, match="network.credentials.forge.workers") as refused:
        workers.load_workers(tmp_path)
    assert SECRET_NAME not in str(refused.value)
    assert offers.credential_here("forge:globex", tmp_path) is False
    assert workers.is_worker_secret(GLOBEX["secret"], tmp_path)
    with pytest.raises(MeshRefusal) as told:
        workers.require_configured("forge:globex", tmp_path)
    assert told.value.code == "forge_config_invalid"


def test_a_malformed_configuration_tells_the_borrower_only_that(mesh: Any) -> None:
    _switch(mesh, True)
    _configure(mesh.a.root, MALFORMED["unknown field"])
    assert _raw(mesh, kind="forge_describe", key="forge:acme")["code"] == "forge_error"
    refused = _start(mesh)
    assert refused["code"] == "forge_error" and "hots" not in json.dumps(refused)
    # A device without the switch is not told even that.
    assert _start(mesh, key="forge:globex")["code"] == "access_off"


def test_a_damaged_config_file_does_not_free_the_secret(tmp_path: Path) -> None:
    _configure(tmp_path, {"acme": ACME})
    assert not workers.is_worker_secret("ORDINARY", tmp_path)
    (tmp_path / "config.yml").write_text("values: [unclosed", encoding="utf-8")
    assert workers.is_worker_secret(SECRET_NAME, tmp_path)
    ConfigManager(tmp_path)  # any reader moves the damaged file aside
    assert not (tmp_path / "config.yml").exists()
    assert workers.is_worker_secret(SECRET_NAME, tmp_path)


def test_defaults_written_after_the_damage_do_not_free_the_secret(tmp_path: Path) -> None:
    _configure(tmp_path, {"acme": ACME})
    (tmp_path / "config.yml").write_text("network: {credentials: {forge: [", encoding="utf-8")
    ConfigManager(tmp_path)
    (tmp_path / "config.yml").write_text("values: {}\n", encoding="utf-8")
    assert workers.is_worker_secret(SECRET_NAME, tmp_path)
    with pytest.raises(ForgeConfigError, match="moved aside"):
        workers.load_workers(tmp_path)
    _configure(tmp_path, {})  # which says that there are none
    assert not workers.is_worker_secret(SECRET_NAME, tmp_path)


def test_a_device_without_workers_is_not_held_to_their_rules(tmp_path: Path) -> None:
    (tmp_path / "config.yml").write_text("values: [unclosed", encoding="utf-8")
    assert not workers.is_worker_secret("ORDINARY", tmp_path)
    ConfigManager(tmp_path)
    assert not workers.is_worker_secret("ORDINARY", tmp_path)


def test_no_settings_writer_can_change_the_workers(tmp_path: Path) -> None:
    """The settings page, ``lop config`` and an agent's ``setting`` call share this writer."""
    _configure(tmp_path, {"acme": ACME})
    setting = settings_io.BY_KEY[workers.WORKERS_SETTING]
    manager = ConfigManager(tmp_path)
    assert "config.yml" in str(settings_io.validate(setting, {}))
    for write in (
        lambda: settings_io.write_setting(manager, setting, {}),
        lambda: settings_io.reset_setting(manager, setting),
    ):
        with pytest.raises(ValueError, match="config.yml"):
            write()
    assert set(workers.load_workers(tmp_path)) == {"acme"}


def test_the_secret_is_read_at_use_and_its_absence_does_not_name_it(tmp_path: Path) -> None:
    _configure(tmp_path, {"acme": ACME, "globex": GLOBEX})
    _seed_secret(tmp_path, SECRET_NAME, SECRET_VALUE)
    configured = workers.load_workers(tmp_path)
    assert SECRET_NAME not in repr(configured)
    assert workers.read_secret(configured["acme"], tmp_path) == SECRET_VALUE
    with pytest.raises(ForgeRefusal) as refused:
        workers.read_secret(configured["globex"], tmp_path)
    assert GLOBEX["secret"] not in str(refused.value) and refused.value.__context__ is None


# ---------------------------------------------------------------------------
# Repositories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "acme",
        "acme/",
        "initech/app",
        "acmecorp/app",
        "acme/../initech/app",
        "acme/./app",
        "acme//app",
        "/acme/app",
        "acme/app/",
        "acme%2Fapp",
        "acme/%2e%2e/initech",
        "acme/app\n",
        "acme/app\x00",
        "acme/app?x",
        "acme/app#x",
        "acme\\app",
        "gitlab.example/acme/app",
        "https://gitlab.example/acme/app",
        "acme/.git",
        "ａcme/app",
        None,
        7,
    ],
)
def test_a_repository_outside_the_owner_is_refused(tmp_path: Path, raw: Any) -> None:
    _configure(tmp_path, {"acme": ACME})
    with pytest.raises(ForgeRefusal) as refused:
        gate.canonical_repo(workers.load_workers(tmp_path)["acme"], raw)
    assert refused.value.code == "wrong_org"


def test_a_repository_inside_the_owner_gets_one_spelling(tmp_path: Path) -> None:
    _configure(tmp_path, {"acme": ACME, "globex": GLOBEX})
    configured = workers.load_workers(tmp_path)
    assert gate.canonical_repo(configured["acme"], "ACME/team/App.git") == "acme/team/App"
    assert gate.canonical_repo(configured["globex"], "globex/app") == "globex/app"
    with pytest.raises(ForgeRefusal):
        gate.canonical_repo(configured["globex"], "globex/app/more")


def test_the_usual_port_is_no_port_and_another_must_be_configured(tmp_path: Path) -> None:
    _configure(tmp_path, {"acme": {**ACME, "host": "GitLab.example:443"}})
    assert workers.load_workers(tmp_path)["acme"].host == "gitlab.example"
    _configure(tmp_path, {"acme": {**ACME, "host": "gitlab.example:8443"}})
    assert workers.load_workers(tmp_path)["acme"].host == "gitlab.example:8443"


def test_work_that_began_ends_with_the_right_to_borrow(mesh: Any) -> None:
    _switch(mesh, True)
    assert gate.is_open(mesh.a, mesh.network_id, mesh.borrower, "acme")
    with store.mutate(mesh.network_id, mesh.a.root) as mine:
        relay.set_member_capabilities(mine, device_id=mesh.borrower, revoke=["broker_credential"])
        store.save(mine, mesh.a.root)
    assert not gate.is_open(mesh.a, mesh.network_id, mesh.borrower, "acme")


def test_the_refusal_codes_are_closed() -> None:
    assert {"access_off", "wrong_org", "quick_action", "not_ours", "too_large"} <= REFUSAL_CODES
    with pytest.raises(ValueError):
        ForgeRefusal("nope", "x")
