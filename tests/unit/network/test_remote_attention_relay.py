"""Remote attention over two REAL relays: the owner stamps only its origin's rows.

The strongest proof this repo can give without a second machine: two
``RelayServer``s in one process, paired by the shared fixture's real ceremony,
with a real authenticated ``PeerLink`` between them and the production
``net_catalog`` op answering over it. Device B dials device A, so A is the OWNER
answering and B the VIEWER asking; the session lives on A's disk with a stamp
naming its origin.

Pinned here, each over the wire rather than against a helper:

* the origin viewer gets ``attention``/``notices`` on the session's row, and the
  origin's watcher turns that reply into exactly one ``remote-notice:`` row in
  ITS inbox, at the owner item's own time — and NO ``remote-done:`` row (a
  remote turn-end is never a notification, operator rule 2026-11-13);
* a viewer that is NOT the session's origin gets the row without either field;
* an OLD viewer (one that does not advertise ``remote-attention-v1``; the list
  is narrowed exactly as ``test_relay_e2e``'s old-peer cells do) gets the exact
  row shape it always did.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import operator_binding, relay
from local_operator.network import store as net_store
from local_operator.network import types, wire
from local_operator.network.projection import PeerRow
from local_operator.notification_claims import (
    TEAM_NOT_ATTACHED_FIELD,
    TEAM_NOT_ATTACHED_KIND,
    TEAM_NOT_ATTACHED_SOURCE_FIELD,
)
from local_operator.notifications import remote_attention as ra
from local_operator.notifications import store as notification_store
from local_operator.notifications import team_restore
from local_operator.notifications.store import NotificationStore, now_ms
from local_operator.session import peer_rows
from local_operator.session.attention import AttentionStore
from local_operator.session.placement import MeshStamp, SessionPlacement, write_stamp
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _live_link,
    _pair,
    _pair_settled,
    devices,
    serve_shaped_relay,
)

SID = "c0ffee123456"
# A real UUID: the completion store refuses any other token shape.
TOKEN = str(uuid.uuid5(uuid.NAMESPACE_URL, "remote-attention-relay-test"))

Devices = tuple[relay.RelayServer, relay.RelayServer, str, int]


@pytest.fixture()
def pair(request: pytest.FixtureRequest) -> Devices:
    """The shared two-relay fixture under a name these tests can take (F811)."""
    value: Devices = request.getfixturevalue("devices")
    return value


@pytest.fixture(autouse=True)
def _fresh_peer_listing_cache(request: pytest.FixtureRequest) -> None:
    request.addfinalizer(peer_rows.clear_cache)
    peer_rows.clear_cache()


def _own_session(owner: relay.RelayServer, origin_device: str) -> None:
    """A session on ``owner``'s disk that ``origin_device`` started there."""
    directory = owner.root / "sessions" / SID
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("", encoding="utf-8")
    write_stamp(
        owner.root,
        MeshStamp(
            session_id=SID,
            network_id="n_test",
            home_device=owner.identity.device_id,
            placement=SessionPlacement(
                mode="peer",
                network_id="n_test",
                home_device=owner.identity.device_id,
                stamp_revision=1,
            ),
            # ``started_by: operator`` is the attestation an operator-started
            # create stamps (#4001): notify items are default-deny without it,
            # so this fixture models the attested case the relay tests cover.
            origin={
                "kind": "user",
                "source_device": origin_device,
                "source_session_id": "",
                "started_by": "operator",
            },
        ),
    )
    AttentionStore(owner.root / "attention.db").publish(
        f"session/{SID}", TOKEN, "anchor-1", "complete"
    )
    NotificationStore(owner.root).notify(
        SID, title="Release cut — sign-off needed", priority="high", key="release"
    )


def _catalog_row(link: relay.PeerLink, session_id: str = SID) -> dict[str, Any]:
    reply = link.request({"op": "net_catalog", "req": 41, "locality": "remote"})
    assert reply is not None and reply.get("op") == "ack", reply
    rows = [row for row in reply["detail"]["sessions"] if row.get("session_id") == session_id]
    assert len(rows) == 1, reply["detail"]["sessions"]
    return dict(rows[0])


def test_the_origin_gets_both_fields_and_its_watcher_raises_the_rows(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server_a, server_b, _host, _port = pair
    head = tmp_path / "head-inbox"
    # The head first watched the owner BEFORE the notice was posted there, so the
    # no-backfill rule lets it through.
    ra.origin_baseline_ms(head, server_a.identity.device_id)
    time.sleep(0.002)
    _record, link = _live_link(pair, monkeypatch)
    try:
        _own_session(server_a, server_b.identity.device_id)
        assert wire.REMOTE_ATTENTION_V1 in link.capabilities
        row = _catalog_row(link)
    finally:
        link.close("test")
    assert row["attention"] == {"token": TOKEN, "outcome": "complete"}
    [notice_block] = row["notices"]
    assert notice_block["key"] == "release"
    assert notice_block["priority"] == "high"

    # THE ORIGIN HALF, from the bytes that crossed: the production parse, the
    # production row builder, the production watcher.
    owner = server_a.identity.device_id

    class _Peer:
        device_id = owner
        name = "lop-remote-node-2"
        network_id = "n_test"
        reachable = True
        reason = ""

    class _Catalog:
        def peers(self) -> list[Any]:
            return [_Peer()]

        def rows(self) -> list[Any]:
            return [PeerRow.from_json(row, device_id=owner)]

    monkeypatch.setattr(ra, "_deliver_async", lambda *_a, **_k: None)
    rows = peer_rows.peer_session_rows(None, ttl_s=0, catalog=_Catalog())
    ra.RemoteAttentionWatcher(head).observe(rows)
    items, _ = NotificationStore(head).list_items(state="all", limit=10)
    assert [item["key"] for item in items] == [ra.notice_key(owner, SID, "release")]
    [notice] = items
    assert notice["priority"] == "high"
    # Written at the OWNER item's time, not the sync moment.
    assert notice["created_at"] == notice_block["at"] > 0


def _control(server: relay.RelayServer, op: str, **fields: Any) -> dict[str, Any]:
    reply = relay.control_request(server.peer_record(), op, **fields)
    assert reply is not None and reply.get("op") == "ack", reply
    return reply["detail"]


def _bind_team_restore_head(pair: Devices, link: relay.PeerLink, monkeypatch) -> None:
    from local_operator.network.approvals import approve
    from local_operator.network.onboard_approvals import request_device
    from local_operator.operator import trust
    from tests.unit.network.test_approvals_store import _make_key, _sign_decision

    owner, head, _, _ = pair
    anchor = _make_key(head.root)
    monkeypatch.setattr(
        trust,
        "load_anchor",
        lambda uid=None: trust.AnchorLoad(
            anchor=anchor, path=trust.anchor_path(uid), root_owned=True, reason="", exists=True
        ),
    )
    operator_binding._reset_caches()
    card = request_device(
        host="node.test",
        user="fixture-user",
        host_key_fp="SHA256:fixture",
        network=link.network_id,
        credential_ref="fixture-ref",
        root=head.root,
    )
    at = time.time()
    approve(
        card["approval_id"],
        signature_hex=_sign_decision(head.root, card, "approve", at),
        decided_at=at,
        root=head.root,
    )
    assert operator_binding.record_onboarded(
        head.root,
        approval_id=card["approval_id"],
        network_id=link.network_id,
        device_id=owner.identity.device_id,
    )
    answer = operator_binding.present(head, link)
    assert answer is not None and answer["detail"]["accepted"] is True, answer


def _restore_case(owner, sid, *, origin=None, network="", label="") -> Path:
    from local_operator.resume import mark_session_origin

    directory = owner.root / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").touch()
    if origin:
        write_stamp(
            owner.root,
            MeshStamp(
                session_id=sid,
                network_id=network,
                home_device=owner.identity.device_id,
                placement=SessionPlacement(
                    mode="peer", network_id=network, home_device=owner.identity.device_id
                ),
                origin=origin,
            ),
        )
    if label:
        mark_session_origin(directory, label)
    return directory


def _post_restore(owner, sid) -> bool:
    # The production owner-writer records the current episode, as on an
    # unattended restore refusal (no viewing/attachment is required).
    return team_restore.write_owner_notice(
        owner.root,
        sid,
        team_restore.TeamRestoreRefusal("fixture-refusal", "changed", TOKEN),
        session_title="Owner-controlled session title",
        after_reattach=False,
    )


def _typed_items(store: NotificationStore) -> list[dict[str, Any]]:
    return [
        item
        for item in store.list_items(state="all", limit=80)[0]
        if ":team-not-attached:" in item["key"]
    ]


def test_network_team_restore_waits_for_bound_head_and_drains_through_real_catalogue(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from starlette.testclient import TestClient

    from local_operator.asks import store as ask_store
    from local_operator.guardrails.provenance import ensure_lineage_registry
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.network.projection import write_tombstone
    from local_operator.notifications import items as inbox_items
    from local_operator.resume import (
        ORIGIN_AGENT_WORKSTREAM,
        ORIGIN_NAME,
        ORIGIN_SUBAGENT,
    )

    owner, head, host, port = pair
    network, link = _live_link(pair, monkeypatch)
    owner_id, head_id = owner.identity.device_id, head.identity.device_id
    foreign = "d_" + "c" * 32
    assert ensure_lineage_registry(owner.root) is not None
    assert ensure_lineage_registry(head.root) is not None

    def add_asks(sid: str, count: int) -> None:
        ask_time = ask_store.now_ms()
        for i in range(count):
            ask_store.append_event(
                ask_store.session_dir(owner.root, sid),
                {
                    "v": ask_store.EVENT_SCHEMA,
                    "kind": ask_store.EVENT_QUEUED,
                    "at": ask_time,
                    "ask_id": f"q{i}",
                    "expires_at": ask_time + 3_600_000,
                    "questions": [{"id": "q0", "question": "Local ask", "options": []}],
                },
            )

    # The same authenticated catalogue is still a VIEW for an unbound reader.
    with net_store.mutate(network.network_id, owner.root) as record:
        member = record.member(head_id)
        assert member is not None
        member.role = "read"
        member.capabilities = sorted(types.capabilities_for_role("read"))
        net_store.save(record, owner.root)
    _restore_case(owner, SID)
    assert _post_restore(owner, SID)
    add_asks(SID, ra.NOTICES_ON_WIRE)
    NotificationStore(owner.root).notify(SID, key="ordinary", title="Owner-only notice")
    bare = _catalog_row(link)
    assert TEAM_NOT_ATTACHED_FIELD not in bare and "notices" not in bare
    incoming = owner._link_for(head_id)
    assert incoming is not None
    assert incoming.role_capabilities() == types.capabilities_for_role("read")
    assert types.OP_CAPABILITY["net_session_create"] not in incoming.role_capabilities()
    _bind_team_restore_head(pair, link, monkeypatch)
    assert _catalog_row(link)[TEAM_NOT_ATTACHED_FIELD]["code"] == "changed"
    head.stop()
    assert not link.alive and not head.links

    # HEAD is offline during these refusals. The first four cover a receipt-less
    # desktop/phone-shaped peer placement, an agent's top-level peer session,
    # a move from HEAD (same canonical id), and a node-created workstream.
    sids = [SID, *(f"a000000000{i:02x}" for i in range(19))]
    desktop, agent, moved, workstream = sids[1:5]
    origins = {
        desktop: {"kind": "user", "source_device": head_id, "source_session_id": ""},
        agent: {"kind": "agent", "source_device": foreign, "started_by": "agent"},
        moved: {"kind": "moved", "source_device": foreign, "source_session_id": moved},
    }
    for sid in sids[1:]:
        _restore_case(
            owner,
            sid,
            origin=origins.get(sid),
            network=network.network_id,
            label=ORIGIN_AGENT_WORKSTREAM if sid == workstream else "",
        )
        assert _post_restore(owner, sid), sid
    write_tombstone(moved, device_id=owner_id, network_id=network.network_id, config_dir=head.root)
    # A malicious origin label does not turn a canonically delegated child into
    # a top-level session, even if the owner store already has a legacy receipt.
    child_sid = "baaa00000001"
    child = _restore_case(
        owner, child_sid, origin={"kind": "user", "source_device": foreign}, label=ORIGIN_SUBAGENT
    )
    (child / ORIGIN_NAME).unlink()
    assert not _post_restore(owner, child_sid)
    assert NotificationStore(owner.root).record_team_restore_refusal(
        child_sid, cause="legacy", code="changed", team_id=TOKEN, title="Do not forward", body_md=""
    )
    NotificationStore(owner.root).notify(moved, key="ordinary", title="Do not widen regular notify")
    add_asks(moved, 1)

    head = relay.RelayServer(root=head.root, settings=head.settings, identity=head.identity)
    request.addfinalizer(head.stop)

    def reconnect() -> relay.PeerLink:
        current, reason = head.dial(
            network.network_id,
            host=f"{host}:{port}",
            epoch=network.epoch,
            expected_device=owner_id,
        )
        assert current is not None, reason
        return current

    with monkeypatch.context() as legacy:
        v1_caps = tuple(
            cap
            for cap in wire.LINK_CAPABILITIES
            if cap != wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V2
        ) + ("remote-attention-team-not-attached-v1",)
        legacy.setattr(wire, "LINK_CAPABILITIES", v1_caps)
        head.start()
        old_link = reconnect()
        old = _catalog_row(old_link)
        assert TEAM_NOT_ATTACHED_FIELD not in old
        assert len(old["notices"]) == ra.NOTICES_ON_WIRE
        assert all(block["key"].startswith(ra.ASK_NOTICE_PREFIX) for block in old["notices"])
        old_workstream = _catalog_row(old_link, workstream)
        assert TEAM_NOT_ATTACHED_FIELD not in old_workstream and "notices" not in old_workstream
        old_link.close("test")
    link = reconnect()
    assert link.peer_verified
    assert wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V2 in link.local_capabilities
    full = {row["session_id"]: row for row in _control(head, "peer_session_rows")["sessions"]}
    expected = {"kind": TEAM_NOT_ATTACHED_KIND, "code": "changed", "team_id": TOKEN}
    assert len(full[SID]["notices"]) == ra.NOTICES_ON_WIRE
    assert "notices" not in full[agent] and "notices" not in full[moved]
    assert TEAM_NOT_ATTACHED_FIELD not in full[child_sid] and "notices" not in full[child_sid]
    for sid in (SID, desktop, agent, moved, workstream):
        direct = _control(head, "peer_session_facts", peer=owner_id, session_id=sid)["record"]
        assert direct[TEAM_NOT_ATTACHED_FIELD] == full[sid][TEAM_NOT_ATTACHED_FIELD] == expected
        expected_source = {
            "device_id": owner_id,
            "network_id": network.network_id,
            "epoch": link.epoch,
        }
        assert direct[TEAM_NOT_ATTACHED_SOURCE_FIELD] == expected_source
        assert full[sid][TEAM_NOT_ATTACHED_SOURCE_FIELD] == expected_source
        parsed = PeerRow.from_json(direct, device_id=owner_id, local_catalogue=True)
        assert parsed.team_restore is not None and parsed.team_restore.claim.team_id == TOKEN
    assert TEAM_NOT_ATTACHED_SOURCE_FIELD not in _catalog_row(link, desktop)

    origin_store = NotificationStore(head.root)
    assert not origin_store.path.exists()  # Neither catalogue writes the inbox.
    watcher = ra.RemoteAttentionWatcher(head.root)
    stamp = now_ms()
    clock = [stamp]
    monkeypatch.setattr(notification_store, "now_ms", lambda: clock[0])

    def poll(current_watcher):
        rows, unanswered = peer_rows.read_listing(head.root, ttl_s=0)
        assert not unanswered
        current_watcher.observe(rows)
        return rows

    poll(watcher)
    first = _typed_items(origin_store)
    assert len(first) == 8
    poll(watcher)
    assert len(_typed_items(origin_store)) == 8
    # A fresh watcher and removed inbox row do not refund a slot or the cause.
    evicted = first[0]["session_id"]
    origin_store.delete_session(evicted)
    watcher = ra.RemoteAttentionWatcher(head.root)
    clock[0] = stamp + 59_999
    cached = poll(watcher)
    assert len(_typed_items(origin_store)) == 7
    clock[0] = stamp + 60_000
    watcher.observe(cached)
    # Replacing a cache tuple or constructing a new watcher cannot spend the
    # same authenticated pull again (or confer authority on a seeded row).
    peer_rows.seed_peer_row(head.root, cached[0]._replace(id="b0b000000001"))
    merged, _ = peer_rows.read_listing(head.root)
    assert merged is not cached
    ra.RemoteAttentionWatcher(head.root).observe(merged)
    assert len(_typed_items(origin_store)) == 7
    poll(watcher)
    assert len(_typed_items(origin_store)) == 15
    clock[0] = stamp + 120_000
    poll(watcher)
    items = _typed_items(origin_store)
    assert {item["session_id"] for item in items} == set(sids) - {evicted}
    reporter = net_store.load(network.network_id, head.root).member(owner_id)
    assert reporter is not None and reporter.name == "device-a"
    for item in items:
        assert (item["title"], item["body_md"]) == team_restore.render_notice(
            head.root, team_restore.TeamNotAttached("changed", TOKEN), reporter=reporter.name
        )
        assert "device-a" in item["body_md"] and "Owner-controlled" not in item["body_md"]
        assert item["session_title"] == ""
        key_prefix = ra.notice_key(owner_id, item["session_id"], "team-not-attached:")
        assert item["key"].startswith(key_prefix)

    # A phone served by HEAD reads the same durable row and existing remote
    # session key. Listing the inbox neither creates the item nor opens a session.
    phone = TestClient(build_app(MobileDaemon(port=0, password="fixture")), follow_redirects=False)
    try:
        assert phone.post("/login", data={"password": "fixture"}).status_code in (200, 303)
        item = items[0]
        page = phone.get("/api/notifications", params={"session_id": item["session_id"]})
        assert page.status_code == 200, page.text
        [mirrored] = [row for row in page.json()["items"] if row["id"] == item["id"]]
        assert mirrored["title"] == item["title"] and mirrored["key"] == item["key"]
        assert mirrored["session"]["id"] == item["session_id"]
        assert not mirrored.get("conversation_deleted")
    finally:
        phone.close()
        # This route lazily starts a project snapshot reader for this test root.
        with inbox_items._SHARED_REGISTRIES_LOCK:
            project_reader = inbox_items._SHARED_REGISTRIES.pop(str(head.root), None)
        if project_reader is not None:
            project_reader.close()
            project_reader._thread.join(timeout=2)
            assert not project_reader._thread.is_alive()
    link.close("test")


def test_network_team_restore_fails_closed_if_membership_changes_before_commit(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, head, _, _ = pair
    network, link = _live_link(pair, monkeypatch)
    _bind_team_restore_head(pair, link, monkeypatch)
    _restore_case(owner, SID)
    assert _post_restore(owner, SID)
    rows, unanswered = peer_rows.read_listing(head.root, ttl_s=0)
    assert not unanswered and len(rows) == 1 and rows[0].remote_team_restore is not None
    prepare = NotificationStore._prepare_notify
    revoked = []

    def intercept(self, *args, **kwargs):
        stage = prepare(self, *args, **kwargs)

        def write(conn):
            result = stage(conn)
            # The actual SQLite item is staged, but no COMMIT has happened.
            with net_store.mutate(network.network_id, head.root) as record:
                device = owner.identity.device_id
                record.members = [m for m in record.members if m.device_id != device]
                record.removed_ids.append(device)
                net_store.save(record, head.root)
            revoked.append(result.item_id)
            return result

        return write

    monkeypatch.setattr(NotificationStore, "_prepare_notify", intercept)
    ra.RemoteAttentionWatcher(head.root).observe(rows)
    assert len(revoked) == 1
    store = NotificationStore(head.root)
    assert _typed_items(store) == []
    with closing(sqlite3.connect(f"{store.path.as_uri()}?mode=ro", uri=True)) as conn:
        assert (
            conn.execute(
                "SELECT k FROM meta WHERE k LIKE 'team-restore-admission:%' "
                "OR k LIKE 'team-restore-window:%'"
            ).fetchall()
            == []
        )
    link.close("test")


def _set_owner_view(owner, network_id, head_id, *, allowed):
    with net_store.mutate(network_id, owner.root) as record:
        peer = record.member(head_id)
        assert peer is not None and peer.device_id == head_id
        peer.role = "read"
        peer.capabilities = ["list", "view"] if allowed else ["list"]
        net_store.save(record, owner.root)


@pytest.mark.parametrize("change", ["view", "handoff"])
def test_network_team_restore_rechecks_view_and_custody_after_staging(
    pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    from local_operator.session.placement import (
        HANDOFF_PHASE_PREPARED,
        write_handoff_entry,
    )

    owner, head, _, _ = pair
    network, link = _live_link(pair, monkeypatch)
    _bind_team_restore_head(pair, link, monkeypatch)
    head_id = head.identity.device_id
    _restore_case(owner, SID)
    assert _post_restore(owner, SID)
    _set_owner_view(owner, network.network_id, head_id, allowed=False)
    assert TEAM_NOT_ATTACHED_FIELD not in _catalog_row(link)  # LIST is still allowed.
    _set_owner_view(owner, network.network_id, head_id, allowed=True)
    assert TEAM_NOT_ATTACHED_FIELD in _catalog_row(link)

    # The exact server-side mate of the client `link`: LinkCrypto derives one
    # shared link_id for both ends and RelayServer.links is keyed by it. The
    # owner can also hold its own live outbound link to the same head device,
    # so `owner._link_for(...)` picks the first alive match by insertion order
    # and may wrap the wrong PeerLink._write — the revocation would then never
    # run on the request path and the product would rightly keep the notice.
    inbound = owner.links.get(link.link_id)
    assert inbound is not None
    assert inbound.device_id == head_id and inbound.network_id == network.network_id
    write = inbound._write
    observed = []

    def revoke_in_writer(frame):
        if isinstance(frame, relay._StagedTeamRestoreAck):
            assert TEAM_NOT_ATTACHED_FIELD in frame["detail"]["sessions"][0]
            observed.append(frame["req"])
            if change == "view":
                _set_owner_view(owner, network.network_id, head_id, allowed=False)
            else:
                # A live move belongs to this relay. Its asynchronous startup recovery
                # rightly rolls back a prepared entry left by a previous instance.
                write_handoff_entry(
                    owner.root,
                    SID,
                    {"phase": HANDOFF_PHASE_PREPARED, "instance_id": str(owner.instance_id)},
                )
        write(frame)

    monkeypatch.setattr(inbound, "_write", revoke_in_writer)
    assert TEAM_NOT_ATTACHED_FIELD not in _catalog_row(link)
    assert observed == [41]


def test_network_team_restore_requires_current_local_signer_not_presentable_proof(
    pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.operator.keychain import default_file_path

    owner, head, _, _ = pair
    network, link = _live_link(pair, monkeypatch)
    _bind_team_restore_head(pair, link, monkeypatch)
    _restore_case(owner, SID)
    assert _post_restore(owner, SID)
    key = default_file_path(head.root)
    held = key.with_suffix(".held-for-test")
    key.rename(held)
    try:
        assert operator_binding.own_proofs(
            head.root, network.network_id, for_device=owner.identity.device_id
        )
        assert TEAM_NOT_ATTACHED_FIELD in _catalog_row(link)  # Genuine holder ACK.
        rows, _ = peer_rows.read_listing(head.root, ttl_s=0)
        assert rows and rows[0].remote_team_restore is None
        ra.RemoteAttentionWatcher(head.root).observe(rows)
        assert _typed_items(NotificationStore(head.root)) == []
    finally:
        held.rename(key)
    rows, _ = peer_rows.read_listing(head.root, ttl_s=0)
    assert rows[0].remote_team_restore is not None
    # A competing holder observed after the real pull may veto it, but a cache
    # merge cannot confer authority or mint the fresh retry.
    peer_rows.seed_peer_row(
        head.root, rows[0]._replace(owner_device="d_" + "c" * 32, remote_team_restore=None)
    )
    merged, _ = peer_rows.read_listing(head.root)
    ra.RemoteAttentionWatcher(head.root).observe(merged)
    assert _typed_items(NotificationStore(head.root)) == []
    rows, _ = peer_rows.read_listing(head.root, ttl_s=0)
    ra.RemoteAttentionWatcher(head.root).observe(rows)
    assert [item["session_id"] for item in _typed_items(NotificationStore(head.root))] == [SID]


def test_network_team_restore_same_peer_uses_proved_network_without_duplicate_rows(
    pair: Devices,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, head, host, port = pair
    # Control when the real reconnect happens; no socket, proof or authorizer
    # is stubbed. Two inbound links would trip the real duplicate fence.
    monkeypatch.setattr(owner.redial, "due", lambda: [])
    monkeypatch.setattr(head.redial, "due", lambda: [])
    first, _, _ = _pair(pair, monkeypatch, role="read")
    proved_network, _, _ = _pair(pair, monkeypatch, role="read")
    assert first.network_id != proved_network.network_id
    head.start()
    owner_id, head_id = owner.identity.device_id, head.identity.device_id
    ordinary, reason = head.dial(
        first.network_id, host=f"{host}:{port}", epoch=first.epoch, expected_device=owner_id
    )
    assert ordinary is not None, reason
    # Use opposite directions so each side admits one inbound link under the
    # existing identity rule. The actual fan-out must reuse, not replace either.
    reverse, reason = owner.dial(
        proved_network.network_id,
        host=f"127.0.0.1:{head.settings.port}",
        epoch=proved_network.epoch,
        expected_device=head_id,
    )
    assert reverse is not None, reason
    proved = head._link_for(owner_id, network_id=proved_network.network_id)
    assert proved is not None and not proved.outbound
    assert head._link_for(owner_id) is ordinary
    _bind_team_restore_head(pair, proved, monkeypatch)
    _restore_case(owner, SID)
    assert _post_restore(owner, SID)
    assert TEAM_NOT_ATTACHED_FIELD not in _catalog_row(ordinary)
    assert TEAM_NOT_ATTACHED_FIELD in _catalog_row(proved)
    # A control-only real pull reads each relevant link once, keeping one
    # ordinary row regardless of which network supplied its typed evidence.
    requests = []
    send = relay.PeerLink.request

    def capture(self, frame, **kwargs):
        if self.server is head and frame.get("op") == "net_catalog":
            requests.append(self.network_id)
        return send(self, frame, **kwargs)

    monkeypatch.setattr(relay.PeerLink, "request", capture)
    rows, unanswered = peer_rows.read_listing(head.root, ttl_s=0)
    assert not unanswered and len(rows) == 1, rows
    [row] = rows
    assert (
        row.remote_team_restore is not None
        and row.remote_team_restore.source.network_id == proved_network.network_id
    )
    assert requests == [ordinary.network_id, proved_network.network_id]

    # If the ordinary primary no longer grants LIST, the exact proved
    # network is still discoverable; there is still only one ordinary row.
    with net_store.mutate(ordinary.network_id, owner.root) as record:
        viewer = record.member(head.identity.device_id)
        assert viewer is not None
        viewer.capabilities = []
        net_store.save(record, owner.root)
    rows, unanswered = peer_rows.read_listing(head.root, ttl_s=0)
    assert not unanswered and len(rows) == 1
    assert rows[0].remote_team_restore == row.remote_team_restore
    _set_owner_view(owner, first.network_id, head_id, allowed=True)

    # A warm but unproved network stays up if no proved alternate is live.
    proved.close("test")
    assert reverse._closed.wait(timeout=3)
    requests.clear()
    rows, unanswered = peer_rows.read_listing(head.root, ttl_s=0)
    assert not unanswered and len(rows) == 1 and rows[0].remote_team_restore is None
    assert requests == [first.network_id]
    assert head._link_for(owner_id) is ordinary and ordinary.alive
    assert _catalog_row(ordinary).get(TEAM_NOT_ATTACHED_FIELD) is None

    # After natural link loss, the same bounded cold dial prefers the exact
    # proof target without weakening the duplicate fence or duplicating rows.
    incoming = owner._link_for(head_id, network_id=first.network_id)
    assert incoming is not None
    ordinary.close("test")
    assert incoming._closed.wait(timeout=3)
    assert head._link_for(owner_id) is None
    requests.clear()
    rows, unanswered = peer_rows.read_listing(head.root, ttl_s=0)
    assert not unanswered and len(rows) == 1
    assert rows[0].remote_team_restore == row.remote_team_restore
    assert requests == [proved_network.network_id]
    ra.RemoteAttentionWatcher(head.root).observe(rows)
    assert [item["session_id"] for item in _typed_items(NotificationStore(head.root))] == [SID]


def test_network_team_restore_single_proved_network_resumes_on_background_redial(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    import threading

    from tests.unit.network import conftest as net_fixtures

    owner, head, _, _ = pair
    network, link = _live_link(pair, monkeypatch)
    _bind_team_restore_head(pair, link, monkeypatch)
    owner_id, head_id = owner.identity.device_id, head.identity.device_id
    _set_owner_view(owner, network.network_id, head_id, allowed=True)
    inbound = owner._link_for(head_id)
    assert inbound is not None
    head.stop()
    assert inbound._closed.wait(timeout=3) and not head.links
    _restore_case(owner, SID)
    assert _post_restore(owner, SID)  # No HEAD relay or inbox watcher during the refusal.
    assert _typed_items(NotificationStore(head.root)) == []

    restarted = relay.RelayServer(root=head.root, settings=head.settings, identity=head.identity)
    request.addfinalizer(restarted.stop)
    dials, listings = [], []
    dial, send = restarted.dial, relay.PeerLink.request

    def observe_dial(*args, **kwargs):
        dials.append(threading.current_thread().name)
        return dial(*args, **kwargs)

    def observe_listing(self, frame, **kwargs):
        if self.server is restarted and frame.get("op") == "net_catalog":
            listings.append(self.network_id)
        return send(self, frame, **kwargs)

    monkeypatch.setattr(restarted, "dial", observe_dial)
    monkeypatch.setattr(relay.PeerLink, "request", observe_listing)
    restarted.start()
    assert net_fixtures.wait_for(lambda: restarted._link_for(owner_id) is not None)
    current = restarted._link_for(owner_id)
    assert current is not None and current.outbound and current.peer_verified
    assert current.network_id == network.network_id
    assert dials and set(dials) == {"mesh-redial"} and not listings
    # Only now let an ordinary poll transport the notice and repeat the poll.
    revisions = []
    for _ in range(2):
        rows, unanswered = peer_rows.read_listing(restarted.root, ttl_s=0)
        assert not unanswered and len(rows) == 1 and rows[0].remote_team_restore is not None
        ra.RemoteAttentionWatcher(restarted.root).observe(rows)
        [item] = _typed_items(NotificationStore(restarted.root))
        assert item["session_id"] == SID and item["repeat_count"] == 1
        revisions.append((item["id"], item["revision"]))
    assert revisions[0] == revisions[1]
    assert listings == [network.network_id] * 2


def _close_inbox_project_reader(root: Path) -> None:
    from local_operator.notifications import items as inbox_items

    with inbox_items._SHARED_REGISTRIES_LOCK:
        project_reader = inbox_items._SHARED_REGISTRIES.pop(str(root), None)
    if project_reader is not None:
        project_reader.close()
        project_reader._thread.join(timeout=2)
        assert not project_reader._thread.is_alive()


@pytest.fixture()
def view_pair(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Devices:
    """Leave the wire to the viewer and the listing polls this test drives."""
    from local_operator.network import definitions
    from local_operator.tui.app import OperatorApp

    # The spy counts every request. A definitions tick or membership pull can
    # speak on the same link, and the closed-sidebar watch can refill the very
    # cache the cold-detail check clears. Park only their schedulers, before
    # requesting the pair (the devices fixture starts the owner immediately).
    monkeypatch.setattr(definitions, "ensure_syncer", lambda _server: None)
    monkeypatch.setattr(relay.RelayServer, "_membership_loop", lambda _server: None)
    monkeypatch.setattr(OperatorApp, "_watch_remote_parks", lambda _app: None)
    value: Devices = request.getfixturevalue("pair")
    return value


@pytest.mark.asyncio
async def test_network_team_restore_open_uses_view_on_phone_and_tui(
    view_pair: Devices, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from starlette.testclient import TestClient

    from local_operator.config import ConfigManager
    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.server.app import app as desktop_app
    from local_operator.session.transcript import Transcript
    from tests.unit.notifications.test_inbox import AUTH, SYNTHETIC_TOKEN
    from tests.unit.tui.test_notifications_page import _app, _page, _page_idle, _settle

    owner, head, _, _ = view_pair
    network, link = await asyncio.to_thread(_live_link, view_pair, monkeypatch)
    await asyncio.to_thread(_bind_team_restore_head, view_pair, link, monkeypatch)
    _set_owner_view(owner, network.network_id, head.identity.device_id, allowed=True)
    directory = _restore_case(owner, SID)
    transcript = Transcript(directory)
    await transcript.append_message(Message.user("Earlier issuer row"))
    await transcript.append_message(Message.user("Read-only peer history evidence"))
    assert _post_restore(owner, SID)
    rows, _ = await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    await asyncio.to_thread(ra.RemoteAttentionWatcher(head.root).observe, rows)
    [item] = _typed_items(NotificationStore(head.root))
    request.addfinalizer(lambda: _close_inbox_project_reader(head.root))
    requests, control_calls = [], []
    send, control = relay.PeerLink.request, relay.control_request

    def observe(self, frame, **kwargs):
        if self.server is head:
            requests.append((self.device_id, frame.get("op")))
            if frame.get("op") == "net_session_history":
                assert TEAM_NOT_ATTACHED_SOURCE_FIELD not in frame
        return send(self, frame, **kwargs)

    def observe_control(record, op, **kwargs):
        if record.device_id == head.identity.device_id:
            control_calls.append(op)
        return control(record, op, **kwargs)

    monkeypatch.setattr(relay.PeerLink, "request", observe)
    monkeypatch.setattr(relay, "control_request", observe_control)
    exact_read = (owner.identity.device_id, "net_session_history")

    def phone_reads():
        phone = TestClient(
            build_app(MobileDaemon(port=0, password="fixture")), follow_redirects=False
        )
        try:
            path = f"/api/notifications/{item['id']}"
            history = f"{path}/history"
            assert phone.get(path).status_code == phone.get(history).status_code == 401
            assert phone.post("/login", data={"password": "fixture"}).status_code in (200, 303)
            with monkeypatch.context() as desktop_env:
                desktop_env.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", SYNTHETIC_TOKEN)
                desktop_env.setattr(
                    desktop_app.state, "config_manager", ConfigManager(head.root), raising=False
                )
                desktop = TestClient(desktop_app, headers={"Host": "127.0.0.1:1111"})
                try:
                    desktop_path = f"/v1/desktop/notifications/{item['id']}"
                    assert desktop.get(desktop_path).status_code == 401
                    for warm in (True, False):
                        if not warm:
                            peer_rows.clear_cache()
                        requests.clear()
                        control_calls.clear()
                        for client, endpoint, headers in (
                            (phone, path, {}),
                            (desktop, desktop_path, AUTH),
                        ):
                            detail = client.get(endpoint, headers=headers)
                            assert detail.status_code == 200, detail.text
                            payload = detail.json().get("result", detail.json())
                            assert payload["item"]["receipt_open_available"] is warm
                            assert payload["anchor"] is None and not payload["asks"]
                            assert "Read-only peer history evidence" not in detail.text
                        assert not control_calls and not requests
                finally:
                    desktop.close()
            peer_rows.read_listing(head.root, ttl_s=0)  # Existing background-poll path.
            row = phone.get(path).json()["item"]
            assert row["runtime_live"] is False and row["durable"] is False
            assert row["receipt_open_available"] is True
            requests.clear()
            answer = phone.get(history, params={"limit": 1, "peer": head.identity.device_id})
            assert answer.status_code == 200 and "Read-only peer history evidence" in answer.text
            assert answer.headers["Cache-Control"] == "no-store"
            [entry] = answer.json()["entries"]
            assert answer.json()["has_more"] is True
            answer = phone.get(history, params={"before": entry["id"], "limit": 1})
            assert answer.status_code == 200 and "Earlier issuer row" in answer.text
            assert requests == [exact_read, exact_read]
            _set_owner_view(owner, network.network_id, head.identity.device_id, allowed=False)
            # Loss after the last poll: the explicit read reaches only the
            # issuer and re-authorizes VIEW; the resulting refusal vetoes detail.
            assert phone.get(path).json()["item"]["receipt_open_available"] is True
            answer = phone.get(history, params={"before": entry["id"]})
            assert answer.status_code == 403 and answer.json()["code"] == "remote_forbidden"
            assert phone.get(path).json()["item"]["receipt_open_available"] is False
            assert requests == [exact_read] * 3
        finally:
            phone.close()

    await asyncio.to_thread(phone_reads)
    app = _app()
    async with app.run_test(size=(80, 24)) as pilot:
        await _settle(pilot)
        app._cmd_notifications_page("", app._system_notice)
        await _page_idle(app, pilot)
        view = _page(app)
        assert view.current["id"] == item["id"]
        _set_owner_view(owner, network.network_id, head.identity.device_id, allowed=True)
        await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
        requests.clear()
        control_calls.clear()
        await pilot.press("enter")
        await _page_idle(app, pilot)
        assert view.view_mode == "detail" and view._open_hint(view.detail_row)
        await pilot.press("escape", "f")  # The first Enter moved the row off Unread.
        await _page_idle(app, pilot)
        assert view.current["id"] == item["id"]
        peer_rows.clear_cache()
        await pilot.press("enter")
        await _page_idle(app, pilot)
        assert view.view_mode == "detail" and not view._open_hint(view.detail_row)
        assert not control_calls and not requests
        await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
        requests.clear()
        _set_owner_view(owner, network.network_id, head.identity.device_id, allowed=False)
        await pilot.press("o")
        await _page_idle(app, pilot)
        assert app._notifications_view is view and "unavailable" in view.notice
        assert app._session is not None and app._session.session_id != SID
        assert requests == [exact_read]
        _set_owner_view(owner, network.network_id, head.identity.device_id, allowed=True)
        await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
        stale = owner.root / "held-for-test"
        directory.rename(stale)
        try:
            await pilot.press("o")
            await _page_idle(app, pilot)
            assert app._notifications_view is view and "unavailable" in view.notice
            assert app._session is not None and app._session.session_id != SID
        finally:
            stale.rename(directory)
        await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
        requests.clear()
        await pilot.press("o")
        async with asyncio.timeout(12):
            while app._session is None or app._session.session_id != SID:
                await pilot.pause()
        assert app._notifications_view is None
        assert app._session is not None and app._session.runtime_locality == "another-machine"
        assert [peer for peer, op in requests if op == "net_session_history"] == [exact_read[0]]
        assert not (head.root / "sessions" / SID).exists()
        # A read-only open is a viewer adoption, not a request to start or drive.
        from local_operator.session.runtime import registry

        assert all(rec.session_id != SID for rec, _ in registry.scan(owner.root, reap=False))


@pytest.mark.asyncio
async def test_network_team_restore_phone_checks_cold_and_expired_receipts_once(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Authenticated ASGI over real loopback relays, including the actual 20 s TTL."""
    from starlette.testclient import TestClient

    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.session.transcript import Transcript

    owner, head, host, port = pair
    # The fixture owns the disconnect and reconnect. Outside scheduled redials,
    # the owner's post-pair contact sweep can cross-dial while _live_link dials
    # the owner. Keep its membership refresh, but not the dial that masks the drop.
    monkeypatch.setattr(owner.redial, "due", lambda: [])
    monkeypatch.setattr(head.redial, "due", lambda: [])
    monkeypatch.setattr(owner, "contact_peers", owner.refresh_membership)
    network, link = await asyncio.to_thread(_live_link, pair, monkeypatch)
    await asyncio.to_thread(_bind_team_restore_head, pair, link, monkeypatch)
    _set_owner_view(owner, network.network_id, head.identity.device_id, allowed=True)
    thread = Transcript(_restore_case(owner, SID))
    await thread.append_message(Message.user("Receipt earliest"))
    await thread.append_message(Message.user("Receipt tail"))
    assert _post_restore(owner, SID)
    rows, _ = await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    [original] = [row for row in rows if row.id == SID]
    await asyncio.to_thread(ra.RemoteAttentionWatcher(head.root).observe, rows)
    inbox = NotificationStore(head.root)
    [item] = _typed_items(inbox)
    ordinary = inbox.notify(SID, title="Ordinary", key="ordinary").item_id
    request.addfinalizer(lambda: _close_inbox_project_reader(head.root))
    request.addfinalizer(peer_rows.clear_cache)
    peer_rows.clear_cache()

    control_calls: list[str] = []
    peer_calls: list[tuple[str, str, str]] = []
    revoke_on_listing = drop_on_history = False
    drop_code = None
    owner_id = owner.identity.device_id
    head_id = head.identity.device_id
    control, send = relay.control_request, relay.PeerLink.request

    def observe(self, frame, **kwargs):
        # The live relays continue membership maintenance during the 22 s wait.
        # These are the request-caused ops; the adjacent S-7 test counts all ops.
        if self.server is head and frame.get("op") in {"net_catalog", "net_session_history"}:
            peer_calls.append((self.device_id, self.network_id, frame["op"]))
            assert TEAM_NOT_ATTACHED_SOURCE_FIELD not in frame  # The carrier is local-only.
        return send(self, frame, **kwargs)

    def no_history_fallback(peer: str) -> None:
        pytest.fail(f"typed history attempted generic name resolution or dialing for {peer}")

    def observe_control(record, op, **kwargs):
        nonlocal drop_code, drop_on_history, revoke_on_listing
        if record.device_id == head_id:
            control_calls.append(op)
            if revoke_on_listing and op == "peer_session_rows":
                revoke_on_listing = False
                _set_owner_view(owner, network.network_id, head_id, allowed=False)
            if op == "peer_session_history":
                dropping = drop_on_history
                if dropping:
                    # The actual catalogue ACK already qualified the receipt;
                    # no history request has left the head relay yet.
                    drop_on_history = False
                    assert peer_calls == [(owner_id, network.network_id, "net_catalog")]
                    held = peer_rows.held_team_restore_view(head.root, SID, owner_id)
                    assert held.view is not None and kwargs["peer"] == owner_id
                    assert kwargs[TEAM_NOT_ATTACHED_SOURCE_FIELD] == vars(held.view.source)
                    assert head._link_for(owner_id, network_id=network.network_id) is link
                    link.close("fixture dropped the qualified issuer link", flush_s=0)
                    assert head._link_for(owner_id, network_id=network.network_id) is None
                with monkeypatch.context() as pinned:
                    pinned.setattr(head, "_resolve_peer", no_history_fallback)
                    pinned.setattr(head, "_ensure_link", no_history_fallback)
                    reply = control(record, op, **kwargs)
                if dropping:
                    assert reply is not None and reply.get("op") == "error", reply
                    drop_code = reply.get("code")
                return reply
        return control(record, op, **kwargs)

    monkeypatch.setattr(relay.PeerLink, "request", observe)
    monkeypatch.setattr(relay, "control_request", observe_control)

    def expect_calls(*ops: str, wire_ops: tuple[str, ...] = ()) -> None:
        assert control_calls == list(ops)
        assert peer_calls == [(owner_id, network.network_id, op) for op in wire_ops]
        control_calls.clear()
        peer_calls.clear()

    def phone_reads() -> None:
        nonlocal drop_on_history, revoke_on_listing
        path = f"/api/notifications/{item['id']}"
        history = f"{path}/history"
        with closing(TestClient(build_app(MobileDaemon(port=0, password="fixture")))) as phone:
            assert phone.get(path).status_code == phone.get(history).status_code == 401
            expect_calls()
            assert (
                phone.post(
                    "/login", data={"password": "fixture"}, follow_redirects=False
                ).status_code
                == 303
            )
            assert (
                phone.get("/api/sessions").status_code == 200
            )  # Normal phone list opts out of peers.
            assert phone.head(history).status_code == 405  # Not a reader action.
            ordinary_path = f"/api/notifications/{ordinary}"
            assert "receipt_open_status" not in phone.get(ordinary_path).json()["item"]
            assert phone.get(f"{ordinary_path}/history").status_code == 403

            def availability(expected: str) -> None:
                detail = phone.get(path)
                assert detail.status_code == 200
                assert detail.json()["item"]["receipt_open_status"] == expected
                assert "Receipt tail" not in detail.text and "Receipt earliest" not in detail.text
                expect_calls()

            availability("unverified")
            assert peer_rows.cached_listing(head.root) is None
            tail = phone.get(history, params={"limit": 1})
            assert tail.status_code == 200, tail.text
            assert tail.headers["Cache-Control"] == "no-store"
            assert tail.json()["has_more"] is True
            [entry] = tail.json()["entries"]
            assert entry["text"] == "Receipt tail"
            expect_calls(
                "peer_session_rows",
                "peer_session_history",
                wire_ops=("net_catalog", "net_session_history"),
            )
            availability("available")
            malformed = phone.get(history, params={"journal": "1", "before": ""})
            assert malformed.status_code == 400
            expect_calls()

            cursor = {"before": entry["id"], "limit": 1}
            peer_rows.clear_cache()
            availability("unverified")
            reverse = owner._link_for(head_id, network_id=network.network_id)
            assert reverse is not None and reverse._reader is not None
            reader = reverse._reader
            drop_on_history = True
            lost = phone.get(history, params=cursor)
            assert not drop_on_history  # Open reached the real courier boundary.
            expect_calls("peer_session_rows", "peer_session_history", wire_ops=("net_catalog",))
            detail = phone.get(path)
            assert detail.status_code == 200
            assert "Receipt tail" not in detail.text and "Receipt earliest" not in detail.text
            expect_calls()  # Passive detail never refreshes, redials, or reads history.

            # Wait for EOF teardown at the other end of the same socket before
            # authenticating a fresh link with the original issuer and grants.
            reader.join(timeout=10)
            assert not reader.is_alive()
            restored, reason = head.dial(
                network.network_id,
                host=f"{host}:{port}",
                epoch=network.epoch,
                expected_device=owner_id,
            )
            assert restored is not None and restored.link_id != link.link_id, reason
            retry = phone.get(history, params=cursor)
            assert (
                drop_code,
                lost.status_code,
                lost.json().get("code"),
                detail.json()["item"]["receipt_open_status"],
                retry.status_code,
            ) == ("peer_unreachable", 503, "remote_unreachable", "available", 200), (
                retry.text,
                control_calls,
                peer_calls,
            )
            assert lost.headers["Cache-Control"] == "no-store"
            assert retry.json()["has_more"] is False
            [older] = retry.json()["entries"]
            assert older["id"] != entry["id"] and older["text"] == "Receipt earliest"
            expect_calls("peer_session_history", wire_ops=("net_session_history",))

            time.sleep(22)  # No list poll or test clock in the user's reading pause.
            age = peer_rows.listing_age_s(head.root)
            assert age is not None and age >= peer_rows.LISTING_TTL_S
            availability("unverified")
            earlier = phone.get(history, params=cursor)
            assert earlier.status_code == 200, earlier.text
            [older] = earlier.json()["entries"]
            assert older["id"] != entry["id"] and older["text"] == "Receipt earliest"
            assert earlier.json()["has_more"] is False
            expect_calls(
                "peer_session_rows",
                "peer_session_history",
                wire_ops=("net_catalog", "net_session_history"),
            )

            # The head's eligibility was valid on tap; the owner revoked VIEW
            # before its metadata reply. Never send a history read on this answer.
            peer_rows.clear_cache()
            availability("unverified")
            revoke_on_listing = True
            refused = phone.get(history)
            assert refused.status_code == 403 and refused.json()["code"] == "remote_forbidden"
            expect_calls("peer_session_rows", wire_ops=("net_catalog",))
            availability("denied")
            _set_owner_view(owner, network.network_id, head_id, allowed=True)
            peer_rows.seed_peer_row(head.root, original)
            availability("denied")
            assert phone.get(history).status_code == 403
            expect_calls()
            # A later successful real pull, unlike the seed, can restore proof.
            peer_rows.read_listing(head.root, ttl_s=0)
            expect_calls("peer_session_rows", wire_ops=("net_catalog",))
            availability("available")

            # A revocation on the receiving disk is already known, even cold.
            peer_rows.clear_cache()
            with net_store.mutate(network.network_id, head.root) as membership:
                own = membership.member(head_id)
                assert own is not None and "view" in own.capabilities
                prior = own.capabilities
                own.capabilities = [cap for cap in prior if cap != "view"]
                net_store.save(membership, head.root)
            try:
                availability("denied")
                denied = phone.get(history)
                assert denied.status_code == 403 and denied.json()["code"] == "remote_forbidden"
                expect_calls()
            finally:
                with net_store.mutate(network.network_id, head.root) as membership:
                    own = membership.member(head_id)
                    assert own is not None
                    own.capabilities = prior
                    net_store.save(membership, head.root)

            owner.stop()
            restored.close("fixture issuer stopped")
            peer_rows.clear_cache()  # Cold head process; the receipt and grants persist.
            for _ in range(2):
                availability("unverified")
                lost = phone.get(history, params=cursor)
                assert lost.status_code == 503 and lost.json()["code"] == "remote_unreachable"
                expect_calls("peer_session_rows")

            # Even over authenticated local control, an invalid typed frame must
            # not become a retriable read just because its exact link is absent.
            assert original.remote_team_restore is not None
            source = original.remote_team_restore.source
            assert team_restore.receives_team_restore_from(head.root, source, head_id)
            local_fields: dict[str, Any] = {TEAM_NOT_ATTACHED_SOURCE_FIELD: vars(source)}
            malformed_frame = relay.control_request(
                head.peer_record(),
                "peer_session_history",
                peer=owner_id,
                session_id=SID,
                mobile_session_read="journal_history",
                before_id="",
                **local_fields,
            )
            assert malformed_frame is not None and malformed_frame.get("op") == "error"
            assert malformed_frame.get("code") == "not_authorised"
            expect_calls("peer_session_history")

    await asyncio.to_thread(phone_reads)


@pytest.mark.asyncio
async def test_network_team_restore_open_refuses_same_id_on_another_holder(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from starlette.testclient import TestClient

    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.session.transcript import Transcript
    from tests.unit.tui.test_notifications_page import _app, _page, _page_idle, _settle

    issuer, head, _, _ = pair
    first, link = await asyncio.to_thread(_live_link, pair, monkeypatch)
    await asyncio.to_thread(_bind_team_restore_head, pair, link, monkeypatch)
    directory = _restore_case(issuer, SID)
    await Transcript(directory).append_message(Message.user("Issuer A transcript"))
    assert _post_restore(issuer, SID)
    rows, _ = await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    await asyncio.to_thread(ra.RemoteAttentionWatcher(head.root).observe, rows)
    [item] = _typed_items(NotificationStore(head.root))
    assert item["key"].startswith(f"remote-notice:{issuer.identity.device_id}:")
    request.addfinalizer(lambda: _close_inbox_project_reader(head.root))

    other = serve_shaped_relay(head.root.parent / "other", monkeypatch)
    request.addfinalizer(other.stop)
    second, _, _ = await asyncio.to_thread(
        _pair_settled, (head, other, "127.0.0.1", head.settings.port), monkeypatch, role="read"
    )
    other.start()
    second_link, reason = await asyncio.to_thread(
        other.dial,
        second.network_id,
        host=f"127.0.0.1:{head.settings.port}",
        epoch=second.epoch,
        expected_device=head.identity.device_id,
    )
    assert second_link is not None, reason
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(head.root))
    unrelated = _restore_case(
        other,
        SID,
        network=second.network_id,
        origin={
            "kind": "moved",
            "source_device": issuer.identity.device_id,
            "source_session_id": SID,
        },
    )
    await Transcript(unrelated).append_message(Message.user("Unrelated B transcript"))
    _set_owner_view(issuer, first.network_id, head.identity.device_id, allowed=False)
    rows, _ = await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    assert {row.owner_device for row in rows if row.id == SID} == {
        issuer.identity.device_id,
        other.identity.device_id,
    }
    assert all(row.remote_team_restore is None for row in rows if row.id == SID)
    requests, refreshes = [], []
    send, send_control = relay.PeerLink.request, relay.control_request

    def observe(self, frame, **kwargs):
        if self.server is head and frame.get("op") == "net_session_history":
            requests.append(self.device_id)
        return send(self, frame, **kwargs)

    def observe_listing(record, op, **kwargs):
        if record.device_id == head.identity.device_id and op == "peer_session_rows":
            refreshes.append(op)
        return send_control(record, op, **kwargs)

    monkeypatch.setattr(relay.PeerLink, "request", observe)
    monkeypatch.setattr(relay, "control_request", observe_listing)

    def refused_phone(*, status_at_detail: str = "denied") -> None:
        with closing(
            TestClient(build_app(MobileDaemon(port=0, password="fixture")), follow_redirects=False)
        ) as phone:
            assert phone.post("/login", data={"password": "fixture"}).status_code == 303
            path = f"/api/notifications/{item['id']}"
            detail = phone.get(path)
            assert detail.status_code == 200
            assert detail.json()["item"]["receipt_open_status"] == status_at_detail
            answer = phone.get(f"{path}/history", params={"peer": other.identity.device_id})
            assert answer.status_code == 403 and answer.json()["code"] == "remote_forbidden"
            assert "Unrelated B transcript" not in answer.text

    await asyncio.to_thread(refused_phone)
    assert not refreshes and not requests  # Known conflict is not a freshness miss.
    peer_rows.clear_cache()
    await asyncio.to_thread(refused_phone, status_at_detail="unverified")
    assert refreshes == ["peer_session_rows"] and not requests
    app = _app()
    async with app.run_test(size=(80, 24)) as pilot:
        await _settle(pilot)
        app._cmd_notifications_page("", app._system_notice)
        await _page_idle(app, pilot)
        await pilot.press("enter")
        await _page_idle(app, pilot)
        view = _page(app)
        row = view.detail_row
        assert row is not None and row["id"] == item["id"] and not view._open_hint(row)
        await pilot.press("o")
        await _page_idle(app, pilot)
        assert app._notifications_view is view and "unavailable" in view.notice
        assert getattr(app._session, "session_id", "") != SID
    assert not requests

    # Even without a competing LIST row from A, B's declared move is not a
    # locally witnessed transition and cannot become the receipt's new target.
    withdrawn = issuer.root / "withdrawn"
    directory.rename(withdrawn)
    rows, _ = await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    assert {row.owner_device for row in rows if row.id == SID} == {other.identity.device_id}
    await asyncio.to_thread(refused_phone)
    assert not requests

    # A full device ID is also a valid display name to the generic resolver.
    # Revoke A after the HTTP target check but before the actual local courier
    # call, with B available only by that name. The typed carrier must not dial B.
    unlisted = other.root / "unlisted"
    unrelated.rename(unlisted)
    withdrawn.rename(directory)
    _set_owner_view(issuer, first.network_id, head.identity.device_id, allowed=True)
    await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    control = relay.control_request
    issuer_id = issuer.identity.device_id

    def revoke_at_control(record, op, **fields):
        if record.device_id == head.identity.device_id and op == "peer_session_history":
            unlisted.rename(unrelated)
            with net_store.mutate(second.network_id, head.root) as membership:
                member = membership.member(other.identity.device_id)
                assert member is not None
                member.name = issuer_id
                net_store.save(membership, head.root)
            with net_store.mutate(first.network_id, head.root) as membership:
                membership.members = [m for m in membership.members if m.device_id != issuer_id]
                membership.removed_ids.append(issuer_id)
                net_store.save(membership, head.root)
            assert head._resolve_peer(issuer_id) == other.identity.device_id
        return control(record, op, **fields)

    monkeypatch.setattr(relay, "control_request", revoke_at_control)
    await asyncio.to_thread(refused_phone, status_at_detail="available")
    assert not requests


@pytest.mark.asyncio
async def test_network_team_restore_open_follows_a_real_committed_move_to_head(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from starlette.testclient import TestClient

    from local_operator.analytics.recorder import reset_recorder_for_test
    from local_operator.harness.types import Message
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.session.cleanup import mark_store
    from local_operator.session.placement import handoff_journal_path, read_stamp
    from local_operator.session.runtime import registry
    from local_operator.session.transcript import Transcript
    from tests.unit.network.test_mobility import _move
    from tests.unit.tui.test_notifications_page import _app, _page, _page_idle, _settle

    request.addfinalizer(reset_recorder_for_test)
    issuer, head, host, port = pair
    network, _, _ = await asyncio.to_thread(_pair_settled, pair, monkeypatch, role="admin")
    head.start()
    link, reason = await asyncio.to_thread(
        head.dial,
        network.network_id,
        host=f"{host}:{port}",
        epoch=network.epoch,
        expected_device=issuer.identity.device_id,
    )
    assert link is not None, reason
    await asyncio.to_thread(_bind_team_restore_head, pair, link, monkeypatch)
    directory = _restore_case(issuer, SID)
    mark_store(issuer.root / "sessions")
    await Transcript(directory).append_message(Message.user("The committed destination transcript"))
    assert _post_restore(issuer, SID)
    rows, _ = await asyncio.to_thread(peer_rows.read_listing, head.root, ttl_s=0)
    await asyncio.to_thread(ra.RemoteAttentionWatcher(head.root).observe, rows)
    [item] = _typed_items(NotificationStore(head.root))
    request.addfinalizer(lambda: _close_inbox_project_reader(head.root))
    path = f"/api/notifications/{item['id']}"

    def read_phone(*, moved: bool) -> None:
        with closing(
            TestClient(build_app(MobileDaemon(port=0, password="fixture")), follow_redirects=False)
        ) as phone:
            assert phone.post("/login", data={"password": "fixture"}).status_code == 303
            detail = phone.get(path).json()
            assert detail["item"]["receipt_open_available"] is moved
            assert not detail["item"]["runtime_live"] and not detail["item"]["durable"]
            assert "The committed destination transcript" not in str(detail)
            answer = phone.get(f"{path}/history")
            if moved:
                assert (
                    answer.status_code == 200
                    and "The committed destination transcript" in answer.text
                )
            else:
                assert answer.status_code == 403 and answer.json()["code"] == "remote_forbidden"
            assert "A different local history" not in answer.text

    collision = _restore_case(head, SID)
    await Transcript(collision).append_message(Message.user("A different local history"))
    await asyncio.to_thread(read_phone, moved=False)
    collision.rename(head.root / "unrelated")
    result = await asyncio.to_thread(_move, head, SID, monkeypatch=monkeypatch)
    assert result["ok"] and result["phase"] == "done", result
    assert not directory.exists() and result["to_device"]["device_id"] == head.identity.device_id
    stamp = read_stamp(head.root, SID)
    assert stamp is not None and stamp.origin["source_device"] == issuer.identity.device_id
    handoff = handoff_journal_path(head.root)
    assert not handoff.exists() or SID not in handoff.read_text()
    # No new listing is needed: the destination's own commit supersedes the
    # pre-move row still held in this process, without talking to the issuer.
    requests = []
    send = relay.PeerLink.request

    def observe(self, frame, **kwargs):
        if self.server is head and frame.get("op") in ("net_catalog", "net_session_history"):
            requests.append(frame["op"])
        return send(self, frame, **kwargs)

    monkeypatch.setattr(relay.PeerLink, "request", observe)
    await asyncio.to_thread(read_phone, moved=True)
    app = _app()
    async with app.run_test(size=(80, 24)) as pilot:
        await _settle(pilot)
        app._cmd_notifications_page("", app._system_notice)
        await _page_idle(app, pilot)
        await pilot.press("enter")
        await _page_idle(app, pilot)
        view = _page(app)
        row = view.detail_row
        assert row is not None and row["id"] == item["id"] and view._open_hint(row)
        await pilot.press("o")
        async with asyncio.timeout(12):
            while getattr(app._session, "session_id", "") != SID:
                await pilot.pause()
        assert app._session is not None and app._session.runtime_locality != "another-machine"
        assert app._notifications_view is None
        await pilot.pause()
        frame = app.export_screenshot().replace("&#160;", " ")
        assert "The committed destination transcript" in frame
        assert not requests
        for root in (issuer.root, head.root):
            assert all(rec.session_id != SID for rec, _ in registry.scan(root, reap=False))


#: The owner-side key of the forwarded ask, spelled literally so this cell fails
#: on BEHAVIOUR (no such notice) against a build without the forwarder.
ASK_KEY = "remote-ask:q7"


def _ask_event(owner: relay.RelayServer, kind: str, ask_id: str, **extra: Any) -> None:
    from local_operator.asks import store as ask_store

    now = ask_store.now_ms()
    ask_store.append_event(
        ask_store.session_dir(owner.root, SID),
        {"v": ask_store.EVENT_SCHEMA, "kind": kind, "at": now, "ask_id": ask_id, **extra},
    )


def test_an_open_queued_ask_crosses_and_its_answer_retires_the_origin_row(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """node-ask-forward (2026-11-13): a node session's queued ask over the wire.

    The ask is NOT a NotificationStore row on the owner, so before this nothing
    carried it: the origin never learned an agent on the node was waiting.
    """
    from local_operator.asks import store as ask_store

    server_a, server_b, _host, _port = pair
    owner = server_a.identity.device_id
    head = tmp_path / "head-inbox"
    # The head first watched the owner BEFORE the ask was queued there, so the
    # no-backfill rule lets it through (the notice test's own setup).
    ra.origin_baseline_ms(head, owner)
    _record, link = _live_link(pair, monkeypatch)
    _own_session(server_a, server_b.identity.device_id)
    _ask_event(
        server_a,
        ask_store.EVENT_QUEUED,
        "q7",
        expires_at=ask_store.now_ms() + 3_600_000,
        questions=[{"id": "q0", "question": "Install Chromium here?", "options": []}],
    )

    class _Peer:
        device_id = owner
        name = "lop-remote-node-2"
        network_id = "n_test"
        reachable = True
        reason = ""

    def _origin_rows(row: dict[str, Any]) -> Any:
        class _Catalog:
            def peers(self) -> list[Any]:
                return [_Peer()]

            def rows(self) -> list[Any]:
                return [PeerRow.from_json(row, device_id=owner)]

        return peer_rows.peer_session_rows(None, ttl_s=0, catalog=_Catalog())

    monkeypatch.setattr(ra, "_deliver_async", lambda *_a, **_k: None)
    watcher = ra.RemoteAttentionWatcher(head)
    try:
        row = _catalog_row(link)
        block = row["notices"][0]
        assert {k: v for k, v in block.items() if k != "at"} == {
            "key": ASK_KEY,
            "revision": 1,
            "priority": "high",
            "title": "Install Chromium here?",
        }
        # The ask's own queue time rides the block (the no-backfill rule).
        assert block["at"] > 0
        watcher.observe(_origin_rows(row), listed_at_ms=ra_now())
        key = ra.notice_key(owner, SID, ASK_KEY)
        item = NotificationStore(head).get_by_key(SID, key)
        assert item is not None and item["priority"] == "high" and not item["dismissed_at"]

        # Answered on the node (any settle; dismissal is the simplest to write).
        _ask_event(server_a, ask_store.EVENT_DISMISSED, "q7", reason="answered_in_chat")
        row = _catalog_row(link)
    finally:
        link.close("test")
    assert all(b["key"] != ASK_KEY for b in row.get("notices", []))
    watcher.observe(_origin_rows(row), listed_at_ms=ra_now() + 1)
    item = NotificationStore(head).get_by_key(SID, key)
    assert item is not None and item["dismissed_at"], "the answered ask still asks on the origin"


def test_a_queued_ask_claim_crosses_as_queued_and_never_parks_a_member(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #3934 Q1: a member that did not start the session is not paged.

    The owner's live record says ``pending="ask"`` for an open QUEUED ask; that
    reaches every member's listing (the "needs" badge), and before the
    ``pending_queued`` fact every member's TUI also turned it into a high park
    row. Over the wire, through the production parse and row builder.
    """
    import subprocess
    import sys

    from local_operator.asks import store as ask_store
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    server_a, server_b, _host, _port = pair
    owner = server_a.identity.device_id
    _record, link = _live_link(pair, monkeypatch)
    # Started by a THIRD device: this viewer (B) is not its origin.
    _own_session(server_a, "d_someone_else")
    _ask_event(
        server_a,
        ask_store.EVENT_QUEUED,
        "q-third",
        expires_at=ask_store.now_ms() + 3_600_000,
        questions=[{"id": "q0", "question": "A third device's question?", "options": []}],
    )
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])

    class _Peer:
        device_id = owner
        name = "lop-remote-node-2"
        network_id = "n_test"
        reachable = True
        reason = ""

    def _parks(row: dict[str, Any]) -> list[str]:
        class _Catalog:
            def peers(self) -> list[Any]:
                return [_Peer()]

            def rows(self) -> list[Any]:
                return [PeerRow.from_json(row, device_id=owner)]

        rows = peer_rows.peer_session_rows(None, ttl_s=0, catalog=_Catalog())
        edges, _ = peer_rows.park_edges({}, rows)
        return [edge.kind for edge in edges]

    def _publish(**fields: Any) -> None:
        registry.publish(
            SessionRecord(
                pid=child.pid,
                kind="tui",
                session_id=SID,
                conversation_name="node work",
                cwd=str(server_a.root),
                model_label="test/model",
                control_port=0,
                control_key="",
                **fields,
            ),
            server_a.root,
        )

    try:
        _publish(pending="ask", pending_queued=True)
        row = _catalog_row(link)
        assert row["pending"] == "ask" and row.get("pending_queued") is True
        assert not row.get("notices"), "this viewer must not see the question"
        assert _parks(row) == [], "a queued ask paged a member that did not start it"
        # A BLOCKING gate on the same session is still a park everywhere.
        _publish(pending="ask")
        row = _catalog_row(link)
        assert "pending_queued" not in row
        assert _parks(row) == ["ask"]
        _publish(pending="approval")
        row = _catalog_row(link)
        assert row["pending"] == "approval" and "pending_queued" not in row
        assert _parks(row) == ["approval"]
    finally:
        link.close("test")
        child.kill()
        child.wait()


@pytest.mark.parametrize(
    "settle",
    [
        "answer",
        "withdraw",
        "expire",
        "missing",
        "empty",
        "torn",
        "unterminated",
        "bad-json",
        "bad-record",
        "unknown-kind",
        "orphan",
        "bad-deadline",
        "missing-deadline",
        "deadline-at-creation",
        "deadline-before-creation",
    ],
)
def test_catalogue_checks_a_queued_claim_against_the_owner_journal(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, settle: str
) -> None:
    """A heartbeat can keep its open claim after the ask stops waiting."""
    import os

    from local_operator.asks import store as ask_store
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    owner, viewer, _host, _port = pair
    _record, link = _live_link(pair, monkeypatch)
    _own_session(owner, viewer.identity.device_id)
    clock = ask_store.now_ms()
    deadline = clock + 1000
    monkeypatch.setattr(ask_store, "now_ms", lambda: clock)
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=SID,
            conversation_name="synthetic queued ask",
            cwd=str(owner.root),
            model_label="test/model",
            control_port=0,
            control_key="",
            pending="ask",
            pending_queued=True,
        ),
        owner.root,
    )

    def queue(ask_id: str, expires_at: int) -> None:
        _ask_event(
            owner,
            ask_store.EVENT_QUEUED,
            ask_id,
            expires_at=expires_at,
            questions=[{"id": "q0", "question": "Keep waiting?", "options": []}],
        )

    def assert_claim(ask_id: str | None) -> None:
        row = _catalog_row(link)
        assert row["state"] == "live"
        assert row["pending"] == ("ask" if ask_id else None)
        assert row.get("pending_queued") is (True if ask_id else None)
        ask_notices = [
            notice["key"]
            for notice in row.get("notices", [])
            if notice["key"].startswith(ra.ASK_NOTICE_PREFIX)
        ]
        assert ask_notices == ([f"{ra.ASK_NOTICE_PREFIX}{ask_id}"] if ask_id else [])

    try:
        queue("q-first", deadline)
        assert_claim("q-first")
        if settle == "answer":
            _ask_event(owner, ask_store.EVENT_ANSWERED, "q-first", answers={"q0": "yes"})
        elif settle == "withdraw":
            _ask_event(owner, ask_store.EVENT_WITHDRAWN, "q-first", by="fixture")
        else:
            clock = deadline + 1
        if settle not in {"answer", "withdraw", "expire"}:
            # A settled historical ask must not mask corrupt evidence of a newer one.
            _ask_event(owner, ask_store.EVENT_WITHDRAWN, "q-first", by="fixture")
            assert_claim(None)
            journal = ask_store.asks_log_path(ask_store.session_dir(owner.root, SID))
            history = journal.read_bytes()
            queue("q-new", clock + 1000)
            assert_claim("q-new")
            newest = journal.read_bytes()[len(history) :]
            if settle == "missing":
                journal.unlink()
            else:
                journal.write_bytes(
                    {
                        "empty": b"",
                        "torn": history + newest[:30],
                        "unterminated": history.rstrip(b"\n"),
                        "bad-json": history + b"{broken}\n",
                        "bad-record": history + b'{"v":1,"kind":"queued"}\n',
                        "unknown-kind": history + newest.replace(b'"queued"', b'"future"'),
                        "orphan": history + newest.replace(b'"queued"', b'"withdrawn"'),
                        "bad-deadline": history
                        + newest.replace(str(clock + 1000).encode(), b"true"),
                        "missing-deadline": history
                        + newest.replace(b'"expires_at":' + str(clock + 1000).encode() + b",", b""),
                        "deadline-at-creation": history
                        + newest.replace(str(clock + 1000).encode(), str(clock).encode()),
                        "deadline-before-creation": history
                        + newest.replace(str(clock + 1000).encode(), str(clock - 1).encode()),
                    }[settle]
                )
            row = _catalog_row(link)
            assert row["state"] == "live"
            assert row["pending"] == "ask" and row.get("pending_queued") is True
            return
        assert_claim(None)
        if settle == "expire":
            _ask_event(owner, ask_store.EVENT_ANSWERED, "q-first", answers={"q0": "late"})
            assert_claim(None)
        queue("q-new", clock + 1000)
        assert_claim("q-new")

        journal = ask_store.asks_log_path(ask_store.session_dir(owner.root, SID))
        journal.unlink()
        journal.mkdir()  # A real read error for both the verifier and notice reader.
        row = _catalog_row(link)
        assert row["pending"] == "ask" and row.get("pending_queued") is True
        assert row["asks_unknown"] is True
    finally:
        link.close("test")


def ra_now() -> int:
    from local_operator.notifications.store import now_ms

    return now_ms()


def test_a_non_origin_viewer_gets_neither_field(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, _server_b, _host, _port = pair
    _record, link = _live_link(pair, monkeypatch)
    try:
        # Started by SOME OTHER device: B is a co-member, not the operator's origin.
        _own_session(server_a, "d_someone_else")
        row = _catalog_row(link)
    finally:
        link.close("test")
    assert "attention" not in row and "notices" not in row


def test_an_old_viewer_gets_the_row_shape_it_always_did(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        wire,
        "LINK_CAPABILITIES",
        tuple(c for c in wire.LINK_CAPABILITIES if c != wire.REMOTE_ATTENTION_V1),
    )
    server_a, server_b, _host, _port = pair
    _record, link = _live_link(pair, monkeypatch)
    try:
        _own_session(server_a, server_b.identity.device_id)
        assert wire.REMOTE_ATTENTION_V1 not in link.capabilities
        row = _catalog_row(link)
    finally:
        link.close("test")
    assert "attention" not in row and "notices" not in row


def test_types_module_is_untouched_by_the_capability() -> None:
    """The capability is a LINK advertisement, never a role grant."""
    assert wire.REMOTE_ATTENTION_V1 in wire.LINK_CAPABILITIES
    assert wire.REMOTE_ATTENTION_V1 not in types.GRANTABLE_CAPABILITIES


def test_a_node_started_ask_and_notify_reach_the_operator_bound_by_its_signature(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The operator binding over REAL relays (``network/operator_binding``).

    B plays the operator's Mac: it files and SIGNS a real onboarding card for
    the network (file-only key), and A — the node — has that key's anchor
    installed root-owned (the one seam). B's link-up hook presents the signed
    decision on its own; A verifies and stores it, and then a session STARTED on
    A (no stamp, no origin) lists its open ask and its ``notify`` to B. Without a
    verified proof the same row carries neither (the pre-binding control).
    """
    from local_operator.asks import store as ask_store
    from local_operator.network import operator_binding as ob

    ask_key_q9 = ra.ASK_NOTICE_PREFIX + "q9"
    from local_operator.network.approvals import approve
    from local_operator.network.onboard_approvals import request_device
    from local_operator.network.store import list_networks
    from local_operator.operator import trust
    from tests.unit.network.test_approvals_store import _make_key, _sign_decision

    server_a, server_b, _host, _port = pair
    head = tmp_path / "operator-inbox"
    # The operator's inbox first watched the node BEFORE anything was posted.
    ra.origin_baseline_ms(head, server_a.identity.device_id)
    time.sleep(0.002)
    # The node-started session on A: no stamp at all, an open ask and a notify.
    directory = server_a.root / "sessions" / SID
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("", encoding="utf-8")
    NotificationStore(server_a.root).notify(SID, title="Build done", priority="high", key="build")
    _ask_event(
        server_a,
        ask_store.EVENT_QUEUED,
        "q9",
        expires_at=ask_store.now_ms() + 3_600_000,
        questions=[{"id": "q0", "question": "Allow example.com?", "options": []}],
    )

    # CONTROL: before any binding, B's listing of A's node-started row is bare.
    _record, link = _live_link(pair, monkeypatch)
    try:
        bare = _catalog_row(link)
    finally:
        link.close("test")
    assert "notices" not in bare and "attention" not in bare

    # The operator signs one onboarding card on B, and A has that key installed
    # (patched BEFORE the approval: the approve path reads the installed anchor
    # first, and this host may carry a real one).
    anchor = _make_key(server_b.root)

    def installed(uid: Any = None) -> Any:
        return trust.AnchorLoad(
            anchor=anchor, path=trust.anchor_path(uid), root_owned=True, reason="", exists=True
        )

    monkeypatch.setattr(trust, "load_anchor", installed)
    ob._reset_caches()
    [network] = list_networks(server_b.root)
    card = request_device(
        host="node.test",
        user="ec2-user",
        host_key_fp="SHA256:fixture",
        network=network.network_id,
        credential_ref="ssh-node-ref",
        root=server_b.root,
    )
    assert card["requested_by"]["device_id"] == server_b.identity.device_id
    decided_at = time.time()
    approve(
        card["approval_id"],
        signature_hex=_sign_decision(server_b.root, card, "approve", decided_at),
        decided_at=decided_at,
        root=server_b.root,
    )

    # The onboarding RUNNER on B records the mesh id that run admitted (S1):
    # only that node is ever presented this proof.
    assert ob.record_onboarded(
        server_b.root,
        approval_id=card["approval_id"],
        network_id=network.network_id,
        device_id=server_a.identity.device_id,
    )
    # A fresh link: B's link-up hook presents the proof by itself.
    link = server_b.dial(
        network.network_id,
        host=f"{_host}:{_port}",
        epoch=network.epoch,
        expected_device=server_a.identity.device_id,
    )[0]
    assert link is not None
    try:
        stored = None
        deadline = time.time() + 10.0
        while time.time() < deadline and stored is None:
            stored = ob.load_stored(server_a.root, network.network_id, server_b.identity.device_id)
            time.sleep(0.05)
        assert stored is not None, "the link-up presentation never reached the node"
        assert wire.OPERATOR_BINDING_V1 in link.capabilities
        row = _catalog_row(link)
    finally:
        link.close("test")
    keys = [notice["key"] for notice in row["notices"]]
    assert keys[0] == ra.ASK_NOTICE_PREFIX + "q9" and "build" in keys
    # Notices only: a node-started session's completions are not forwarded.
    assert "attention" not in row and "attention_unknown" not in row
    # The node's notify result now says where it goes.
    assert ra.notice_forwarding(server_a.root, SID) == (
        ra.FORWARDED,
        server_b.identity.device_id,
    )
    assert "the operator's device" in ra.forwarded_notice_sentence(server_a.root, SID)

    # THE OPERATOR'S HALF, from the bytes that crossed: the production parse and
    # watcher raise the ask and the notice in the bound device's own inbox.
    owner = server_a.identity.device_id

    class _Peer:
        device_id = owner
        name = "node"
        network_id = network.network_id
        reachable = True
        reason = ""

    class _Catalog:
        def peers(self) -> list[Any]:
            return [_Peer()]

        def rows(self) -> list[Any]:
            return [PeerRow.from_json(row, device_id=owner)]

    monkeypatch.setattr(ra, "_deliver_async", lambda *_a, **_k: None)
    # B's own root: the Mac raises a started-on-owner ``notify`` only from a node
    # its records say it onboarded (``peer_rows._bound_nodes``).
    ra.RemoteAttentionWatcher(head).observe(
        peer_rows.peer_session_rows(server_b.root, ttl_s=0, catalog=_Catalog())
    )
    items, _ = NotificationStore(head).list_items(state="all", limit=10)
    assert sorted(item["key"] for item in items) == sorted(
        [ra.notice_key(owner, SID, "build"), ra.notice_key(owner, SID, ask_key_q9)]
    )
    built = next(item for item in items if item["key"] == ra.notice_key(owner, SID, "build"))
    assert built["title"] == "Build done", "the forwarded row carries the node's own text"


def test_s1_a_peer_the_mac_did_not_onboard_gets_no_proof_bytes_on_the_wire(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PR #4030 security review S1, over REAL relays and the real link-up hook.

    B (the operator's Mac) holds a signed onboarding decision for the network,
    filed the way ``request_device`` files it (``device.device_id`` empty), but
    its records show no onboarding that admitted A: to B, A is a co-member. Every
    frame B's links SEAL for the wire is captured (``PeerLink._write``, the last
    step before the codec): no ``net_operator_binding`` frame and none of the
    preimage's bytes (SSH host, credential-ref name) may appear. Before the fix
    the "newest proof for the network" fallback put them on A's link. The same
    holds when the onboarding runner's already-active path was handed A's id by
    the SSH node's own ``identity show``: that report alone records nothing.
    """
    import json
    import threading

    from local_operator.network import operator_binding as ob
    from local_operator.network.approvals import approve
    from local_operator.network.onboard_approvals import request_device
    from local_operator.network.store import list_networks
    from local_operator.operator import trust
    from tests.unit.network.test_approvals_store import _make_key, _sign_decision

    server_a, server_b, _host, _port = pair
    _record, warm = _live_link(pair, monkeypatch)
    warm.close("test")
    anchor = _make_key(server_b.root)

    def installed(uid: Any = None) -> Any:
        return trust.AnchorLoad(
            anchor=anchor, path=trust.anchor_path(uid), root_owned=True, reason="", exists=True
        )

    monkeypatch.setattr(trust, "load_anchor", installed)
    ob._reset_caches()
    [network] = list_networks(server_b.root)
    card = request_device(
        host="secret-node.test",
        user="ec2-user",
        host_key_fp="SHA256:fixture",
        network=network.network_id,
        credential_ref="ssh-secret-ref",
        root=server_b.root,
    )
    assert card["device"]["device_id"] == ""
    decided_at = time.time()
    approve(
        card["approval_id"],
        signature_hex=_sign_decision(server_b.root, card, "approve", decided_at),
        decided_at=decided_at,
        root=server_b.root,
    )
    # The already-active path of B's onboarding runner, for a node that reports
    # A's id in ``identity show`` (A IS an active member, so the step is
    # satisfied) while no invite this approval minted was admitted for A. Before
    # the fix that self-report alone was recorded, and the link-up hook below then
    # presented the proof to A. Run through the runner's own recording method.
    from types import SimpleNamespace

    from local_operator.network.onboard import OnboardRun

    runner: Any = SimpleNamespace(
        root=server_b.root,
        approval_id=card["approval_id"],
        view=SimpleNamespace(what={"network_id": network.network_id}, receipts=[]),
    )
    OnboardRun._record_operator_binding_target(runner, member_id=server_a.identity.device_id)
    assert ob.onboarded_devices(server_b.root) == {}
    # R2-M1 ruling (b)/(g): B also holds a signed credential card for ANOTHER
    # active member. Its signed recipient is not A, so A's link carries none of it.
    from local_operator.network import store as net_store
    from local_operator.network.types import MemberRecord
    from tests.unit.network.test_operator_binding import CARD_SECRETS, file_card

    third = "d_third_member"
    record_b = net_store.load(network.network_id, server_b.root)
    record_b.members.append(MemberRecord(device_id=third, name="third"))
    net_store.save(record_b, server_b.root)
    file_card(
        server_b.root,
        owner=server_b.identity.device_id,
        recipient=third,
        network=network.network_id,
    )
    assert len(ob.own_proofs(server_b.root, network.network_id, for_device=third)) == 1
    assert (
        ob.own_proofs(server_b.root, network.network_id, for_device=server_a.identity.device_id)
        == []
    )

    sealed: list[dict[str, Any]] = []
    real_write = relay.PeerLink._write

    def capture(self: relay.PeerLink, frame: dict[str, Any]) -> None:
        sealed.append(frame)
        real_write(self, frame)

    monkeypatch.setattr(relay.PeerLink, "_write", capture)
    presented = threading.Event()
    real_present = ob.present

    def watched(server: Any, link: Any) -> Any:
        try:
            return real_present(server, link)
        finally:
            if server is server_b:
                presented.set()

    monkeypatch.setattr(ob, "present", watched)
    link = server_b.dial(
        network.network_id,
        host=f"{_host}:{_port}",
        epoch=network.epoch,
        expected_device=server_a.identity.device_id,
    )[0]
    assert link is not None
    try:
        assert wire.OPERATOR_BINDING_V1 in link.capabilities
        # B's link-up hook ran its presentation decision (off-thread).
        assert presented.wait(10.0), "the link-up presenter never ran"
        reply = link.request({"op": "net_catalog", "req": 41, "locality": "remote"})
        assert reply is not None
    finally:
        link.close("test")
    wire_text = json.dumps(sealed, default=str)
    assert not [f for f in sealed if f.get("op") == ob.OP]
    for secret in ("secret-node.test", "ssh-secret-ref", "SHA256:fixture", *CARD_SECRETS):
        assert secret not in wire_text
    assert ob.load_stored(server_a.root, network.network_id, server_b.identity.device_id) is None


def test_a_head_relay_of_a_forwarded_node_site_card_resurfaces_it_and_the_node_answer_retires_it(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E 44ab2361d833 (lop-remote-node-2, cards a-1f70/a-4452, 2026-11-15).

    A head-node coordinator's ``ask(relay='<node session>/<ask>')`` was refused
    with "names no ask in the original session's log" although the card's
    ``remote-notice:`` row sat in the head's inbox. Over two real relays: the
    node's SITE card (``site_approval``'s own builder) crosses the catalogue, the
    head's watcher raises it, the relay re-surfaces that one row (unread, one new
    revision, no relay row in the coordinator's log), the node's own answer —
    the record ``Session.site_decide`` writes once the signed decision applied —
    settles the ask there, and the next listing retires the head's row; a relay
    after that is refused as expired/answered. The head's root is device B's
    real one, so its network record (A an active member) is the attestation.
    """
    from local_operator.asks import render
    from local_operator.asks import store as ask_store
    from local_operator.asks.queue import AskQueue
    from local_operator.browser_bridge.site_approval import site_ask_question

    server_a, server_b, _host, _port = pair
    owner = server_a.identity.device_id
    head = server_b.root
    ask_id = "a-4452"
    key = ra.notice_key(owner, SID, f"{ra.ASK_NOTICE_PREFIX}{ask_id}")
    ra.origin_baseline_ms(head, owner)
    _record, link = _live_link(pair, monkeypatch)
    _own_session(server_a, server_b.identity.device_id)
    question = site_ask_question(
        origin="https://example.com",
        node_name="lop-remote-node-2",
        node_device_id=owner,
        entry_id="entry-1",
    )
    _ask_event(
        server_a,
        ask_store.EVENT_QUEUED,
        ask_id,
        expires_at=ask_store.now_ms() + 3_600_000,
        questions=[question],
    )

    class _Peer:
        device_id = owner
        name = "lop-remote-node-2"
        network_id = "n_test"
        reachable = True
        reason = ""

    def _origin_rows(row: dict[str, Any]) -> Any:
        class _Catalog:
            def peers(self) -> list[Any]:
                return [_Peer()]

            def rows(self) -> list[Any]:
                return [PeerRow.from_json(row, device_id=owner)]

        return peer_rows.peer_session_rows(None, ttl_s=0, catalog=_Catalog())

    banners: list[int] = []
    monkeypatch.setattr(
        ra, "_deliver_async", lambda _r, outcome, **_k: banners.append(outcome.revision)
    )
    coordinator = AskQueue(None, config_dir=head, session_id="c0decafe0001")
    watcher = ra.RemoteAttentionWatcher(head)
    try:
        # BEFORE the forward: nothing in the head's inbox, so the old sentence.
        assert coordinator.enqueue_relay(f"{SID}/{ask_id}") == {
            "ok": False,
            "error": render.RELAY_ORIGIN_UNKNOWN,
        }
        watcher.observe(_origin_rows(_catalog_row(link)), listed_at_ms=ra_now())
        raised = NotificationStore(head).get_by_key(SID, key)
        assert raised is not None and not raised["dismissed_at"]
        # The operator glanced at it; a relay of a still-unread row writes
        # nothing (R1-2), so read it first to exercise the re-surface.
        NotificationStore(head).apply("read", ids=[(raised["id"], raised["revision"])], via="test")

        relayed = coordinator.enqueue_relay(f"{SID}/{ask_id}")
        assert relayed["ok"], relayed
        assert "ORIGINAL session" in relayed["text"]
        resurfaced = NotificationStore(head).get_by_key(SID, key)
        assert resurfaced is not None and not resurfaced["read"]
        assert resurfaced["id"] == raised["id"]
        assert resurfaced["revision"] == raised["revision"] + 1
        assert resurfaced["title"] == raised["title"]
        assert banners[-1] == resurfaced["revision"]
        assert ask_store.read_events(ask_store.session_dir(head, "c0decafe0001")) == []

        # The node's answer, recorded where ``Session.site_decide`` records it.
        node_queue = AskQueue(None, config_dir=server_a.root, session_id=SID)
        answered = node_queue.respond(ask_id, {"site-access": ["deny"]}, by="operator")
        assert answered.get("ok"), answered
        found = node_queue.find(ask_id)
        assert found is not None
        assert found["status"] == ask_store.STATUS_ANSWERED
        row = _catalog_row(link)
    finally:
        link.close("test")
    assert all(b["key"] != f"{ra.ASK_NOTICE_PREFIX}{ask_id}" for b in row.get("notices", []))
    watcher.observe(_origin_rows(row), listed_at_ms=ra_now() + 1)
    retired = NotificationStore(head).get_by_key(SID, key)
    assert retired is not None and retired["dismissed_via"] == "remote-attention"
    after = coordinator.enqueue_relay(f"{SID}/{ask_id}")
    assert after["ok"] is False and "expired or was already answered" in after["error"]
