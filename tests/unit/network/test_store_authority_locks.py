"""Authority reads must fail closed under transient locks — never serve stale state.

Covers GH #6216 Round 1 review blockers B1/B2, majors M1/M2, and deletion safety:
- B1: ``ServerPolicy`` (handshake) and ``Authorizer`` never pair a last-known-good
  ``NetworkRecord`` with fresh secrets (or stale ``trust='active'``) during a lock.
- B2: ``load_raw``/``StoreView.raw_network``/``RelayServer._egress_admitted`` never
  return last-known-good on ``OSError`` and never pin a stale ``view`` grant under a
  new file's ``record_signature``.
- M1: cold persistent locks produce clean ``busy`` ``Refusal``/``MeshRefusal``
  refusals (never raw ``OSError`` out of ``Authorizer.check``/``ServerPolicy``,
  never ``not_a_member``, never local paths), and a live ``PeerLink`` over a real
  ``socket.socketpair()`` survives the lock and succeeds once it clears.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, cast

import pytest

from local_operator.network import audit as net_audit
from local_operator.network import authorizer as az
from local_operator.network import handshake as hs_mod
from local_operator.network import identity, relay, store, types, wire

NET = "n_0123456789abcdef01234567"
KEYS = wire.LinkKeys(b"l" * 16, b"k" * 32, b"j" * 32, b"i" * 4, b"h" * 4)


@dataclass
class _Mesh:
    root: Path
    owner: Any
    member: Any
    member2: Any
    server: relay.RelayServer
    log: Any
    s1: str


@pytest.fixture()
def rig(root: Path) -> Iterator[_Mesh]:
    owner = identity.mint(root, name="owner")
    member = identity.mint(root / "member_m", name="member-m")
    member2 = identity.mint(root / "member_m2", name="member-m2")
    record = types.NetworkRecord(
        network_id=NET,
        name="hausnetz",
        epoch=1,
        created_by=owner.device_id,
        self_device_id=owner.device_id,
        self_role="admin",
    )
    record.members.append(
        types.MemberRecord(
            device_id=owner.device_id,
            public_key=owner.public_key,
            name="owner",
            role="admin",
            lifecycle="active",
            capabilities=sorted(types.capabilities_for_role("admin")),
        )
    )
    for ident in (member, member2):
        record.members.append(
            types.MemberRecord(
                device_id=ident.device_id,
                public_key=ident.public_key,
                name=ident.name if hasattr(ident, "name") else "m",
                role="drive",
                lifecycle="active",
                capabilities=["list", "view"],
            )
        )
    store.save(record, root)
    s1 = wire.b64u(b"1" * 32)
    store.save_secrets(types.SecretState(network_id=NET, epoch=1, secret=s1), root)
    log = net_audit.AuditLog(root)
    server = relay.RelayServer(root=root, identity=owner, audit=log)
    mesh = _Mesh(
        root=root,
        owner=owner,
        member=member,
        member2=member2,
        server=server,
        log=log,
        s1=s1,
    )
    try:
        yield mesh
    finally:
        for link in list(server.links.values()):
            link.close(flush_s=0)
        log.close()


@pytest.fixture(autouse=True)
def _clean_store_caches() -> Iterator[None]:
    store._JSON_FILE_CACHE.clear()
    pools = [getattr(store, name, None) for name in ("_LAST_GOOD_JSON", "_LAST_GOOD_LISTINGS")]
    for pool in pools:
        if pool is not None:
            pool.clear()
    yield
    store._JSON_FILE_CACHE.clear()
    for pool in pools:
        if pool is not None:
            pool.clear()


def _deny_target(monkeypatch: pytest.MonkeyPatch, target: Path) -> dict[str, bool]:
    """Raise ``PermissionError`` on ``target`` ``read_text`` while ``ctl['locked']``."""
    ctl = {"locked": True}
    real_read_text = Path.read_text

    def fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == target and ctl["locked"]:
            raise PermissionError(13, "Permission denied", os.fspath(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    return ctl


def _corrupt_files(root: Path) -> list[Path]:
    d = store.networks_dir(root)
    # Literal "*.corrupt" (store.CORRUPT_SUFFIX) keeps the glob suffix explicit.
    return sorted(d.glob("*.corrupt")) if d.is_dir() else []


def _run_policy_handshake(
    mesh: _Mesh, *, identity_obj: Any, epoch: int, secret: str
) -> dict[str, Any]:
    """Run a REAL listener ``Handshake`` with real ``ServerPolicy`` on a socketpair."""
    c_sock, s_sock = socket.socketpair()
    deadline_s = 5.0
    out: dict[str, Any] = {}

    def listener_side() -> None:
        try:
            policy = relay.ServerPolicy(mesh.server, NET)
            listener = hs_mod.Handshake.new(
                role="listener",
                identity=mesh.owner,
                network_id=NET,
                epoch=epoch,
                instance_id="i_listener",
                session_protocol=relay._session_protocol(),
                mode="member",
                capabilities=list(wire.LINK_CAPABILITIES),
                build={"version": "test"},
            )
            reader = wire.FrameReader(s_sock)
            listener.read_hello(reader, wire.deadline_in(deadline_s))
            listener.send_challenge(s_sock, policy)
            listener.verify_auth(reader, wire.deadline_in(deadline_s), policy)
            result = listener.establish()
            out["listener"] = result
            listener.send_welcome(
                s_sock, listener.welcome_frame(phase=result.phase, epoch=result.epoch)
            )
        except Exception as exc:  # noqa: BLE001 — asserted below
            out["listener_error"] = exc
        finally:
            try:
                s_sock.close()
            except OSError:
                pass

    def dialer_side() -> None:
        try:
            dialer = hs_mod.Handshake.new(
                role="dialer",
                identity=identity_obj,
                network_id=NET,
                epoch=epoch,
                instance_id="i_dialer",
                session_protocol=relay._session_protocol(),
                mode="member",
                capabilities=list(wire.LINK_CAPABILITIES),
                build={"version": "test"},
            )
            reader = wire.FrameReader(c_sock)
            dialer.send_hello(c_sock)
            dialer.read_challenge(reader, wire.deadline_in(deadline_s))
            key = wire.epoch_key(secret, NET, epoch)
            dialer.send_auth(c_sock, hs_mod.Credential("epoch", epoch, key))
            dialer.read_welcome(
                reader,
                wire.deadline_in(deadline_s),
                hs_mod.DialerExpectation(
                    device_id=mesh.owner.device_id,
                    public_key_for={mesh.owner.device_id: mesh.owner.public_key}.get,
                ),
            )
            out["dialer"] = dialer.establish()
        except Exception as exc:  # noqa: BLE001 — asserted below
            out["dialer_error"] = exc
        finally:
            try:
                c_sock.close()
            except OSError:
                pass

    t_listener = threading.Thread(target=listener_side, name="b1-listener", daemon=True)
    t_dialer = threading.Thread(target=dialer_side, name="b1-dialer", daemon=True)
    t_listener.start()
    t_dialer.start()
    t_listener.join(timeout=10)
    t_dialer.join(timeout=10)
    try:
        c_sock.close()
        s_sock.close()
    except OSError:
        pass
    assert not t_listener.is_alive() and not t_dialer.is_alive(), "handshake thread hung"
    return out


def _link_context(mesh: _Mesh, device_id: str, *, epoch: int = 1) -> types.LinkContext:
    return types.LinkContext(
        link_id="l_ctx",
        device_id=device_id,
        instance_id="i_ctx",
        network_id=NET,
        epoch=epoch,
        capabilities=frozenset({"list", "view", "prompt"}),
        phase="member",
        peer_addr="127.0.0.1:1",
    )


class _MemAudit:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def record(self, event: Any) -> None:
        self.events.append(event)


# ---------------------------------------------------------------------------
# B1: panic/untrust kill switch and epoch rotation / removal
# ---------------------------------------------------------------------------


def test_b1_untrust_during_lock_refuses_handshake_and_never_authorizes_stale_trust(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Baseline healthy handshake at epoch 1 succeeds as phase='member'.
    base = _run_policy_handshake(rig, identity_obj=rig.member, epoch=1, secret=rig.s1)
    assert base.get("listener_error") is None, f"baseline failed: {base.get('listener_error')}"
    assert base["listener"].phase == "member"

    # 2. Prime last-known-good BEFORE untrust (holds trust='active' in memory).
    assert len(store.list_networks(rig.root)) == 1
    assert store.load(NET, rig.root).trust == "active"

    # 3. Save trust='untrusted' on disk with UNCHANGED epoch.
    rec = store.load(NET, rig.root)
    rec.trust = "untrusted"
    store.save(rec, rig.root)
    assert rec.epoch == 1
    store._JSON_FILE_CACHE.clear()
    assert store.load(NET, rig.root).trust == "untrusted"

    target = store.record_path(NET, rig.root)
    ctl = _deny_target(monkeypatch, target)
    try:
        # 4. Direct ServerPolicy either raises a clean MeshRefusal (cold read lock)
        #    or returns the fresh post-untrust cached record with trust_active False.
        #    Either way trust='active' is NEVER served during the lock.
        try:
            pol = relay.ServerPolicy(rig.server, NET)
        except types.MeshRefusal as pol_exc:
            assert pol_exc.code == "busy"
            assert str(rig.root) not in str(pol_exc)
        else:
            assert pol.trust_active(NET) is False

        # 5. Real socketpair Handshake: listener NEVER admits a link during the lock.
        during = _run_policy_handshake(rig, identity_obj=rig.member, epoch=1, secret=rig.s1)
        assert during.get("listener") is None, "handshake admitted link during untrust lock"
        assert isinstance(during.get("listener_error"), types.MeshRefusal)
        assert during["listener_error"].code in ("busy", "untrusted")
        assert str(rig.root) not in str(during["listener_error"])

        # 6. Existing-link Authorizer.check fails closed busy — never grants, never
        #    says not_a_member, never raises raw OSError.
        mem_audit = _MemAudit()
        auth = az.Authorizer(relay.StoreView(rig.root), mem_audit)
        ctx = _link_context(rig, rig.member.device_id, epoch=1)
        # Force reads past the stat cache so locked read_text is exercised (the
        # stat cache holds only the exact post-untrust inode, never stale trust).
        store._JSON_FILE_CACHE.clear()
        for op in ("net_member_list", "net_session_peek"):
            with pytest.raises(az.Refusal) as refusal:
                auth.check(ctx, {"op": op, "epoch": 1})
            assert refusal.value.code == "busy"
            assert refusal.value.code != "not_a_member"
        assert [e.cause for e in mem_audit.events] == ["busy", "busy"]
        assert all(e.cause in net_audit.CAUSES for e in mem_audit.events)
        assert target.exists() and _corrupt_files(rig.root) == []
    finally:
        ctl["locked"] = False

    # 7. After unlock, disk trust='untrusted' is honoured everywhere.
    fresh_policy = relay.ServerPolicy(rig.server, NET)
    assert fresh_policy.trust_active(NET) is False
    after = _run_policy_handshake(rig, identity_obj=rig.member, epoch=1, secret=rig.s1)
    assert after.get("listener") is None
    assert isinstance(after.get("listener_error"), hs_mod.HandshakeRefusal)
    assert after["listener_error"].code == hs_mod.REASON_UNTRUSTED
    assert rig.server._refusal_reason(NET) == "untrusted"
    assert _corrupt_files(rig.root) == []


def test_b1_rotation_removed_member_never_authenticates_from_cross_generation_cache(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Baseline: M active at epoch 1 with S1 authenticates as member.
    base = _run_policy_handshake(rig, identity_obj=rig.member, epoch=1, secret=rig.s1)
    assert base.get("listener_error") is None and base["listener"].phase == "member"

    # Prime caches/last-good at epoch 1 before rotation.
    assert store.load(NET, rig.root).epoch == 1
    assert store.load_secrets(NET, rig.root).epoch == 1
    assert len(store.list_networks(rig.root)) == 1

    # Rotate on disk to epoch 2 removing M (previous_secret = S1).
    rec = store.load(NET, rig.root)
    mrow = rec.member(rig.member.device_id)
    assert mrow is not None
    mrow.removed_at = time.time()
    mrow.lifecycle = "expired"
    mrow.removed_by = rig.owner.device_id
    rec.removed_ids.append(rig.member.device_id)
    rec.epoch = 2
    store.save(rec, rig.root)
    s2 = wire.b64u(b"2" * 32)
    store.save_secrets(
        types.SecretState(
            network_id=NET, epoch=2, secret=s2, previous_epoch=1, previous_secret=rig.s1
        ),
        rig.root,
    )
    store._JSON_FILE_CACHE.clear()

    target = store.record_path(NET, rig.root)
    ctl = _deny_target(monkeypatch, target)
    try:
        # Lock ONLY <id>.json (secrets file unlocked, fresh epoch-2 secrets on disk):
        # cross-pairing stale record epoch 1 + fresh secrets would yield key S1 at epoch 1.
        during = _run_policy_handshake(rig, identity_obj=rig.member, epoch=1, secret=rig.s1)
        assert during.get("listener") is None, "removed M authenticated during record lock"
        assert isinstance(during.get("listener_error"), types.MeshRefusal)
        assert during["listener_error"].code in ("busy", "io")
        assert target.exists() and _corrupt_files(rig.root) == []
    finally:
        ctl["locked"] = False

    # After unlock: fresh epoch-2 record + epoch-2 secrets — removed M still cannot auth.
    policy = relay.ServerPolicy(rig.server, NET)
    assert policy.current_epoch == 2 and policy.previous_epoch == 1
    assert policy.active_member_public_key(NET, rig.member.device_id) is None
    after = _run_policy_handshake(rig, identity_obj=rig.member, epoch=1, secret=rig.s1)
    assert after.get("listener") is None
    assert isinstance(after.get("listener_error"), hs_mod.HandshakeRefusal)
    assert after["listener_error"].code == hs_mod.REASON_MEMBER
    assert getattr(after.get("listener"), "phase", None) != "member"

    # Normal previous-epoch rule preserved: a STILL-ACTIVE member at epoch 1 gets ONLY
    # phase='reconcile', never 'member'.
    m2_out = _run_policy_handshake(rig, identity_obj=rig.member2, epoch=1, secret=rig.s1)
    assert (
        m2_out.get("listener_error") is None
    ), f"m2 reconcile failed: {m2_out.get('listener_error')}"
    assert m2_out["listener"].phase == "reconcile"


# ---------------------------------------------------------------------------
# B2: _egress_admitted never pins stale view under a new revoked file signature
# ---------------------------------------------------------------------------


def _make_real_peer_link(
    server: relay.RelayServer, sock: socket.socket, device_id: str, link_id: str
) -> relay.PeerLink:
    return relay.PeerLink(
        server=server,
        sock=sock,
        result=types.HandshakeResult(
            role="listener",
            peer_device_id=device_id,
            peer_instance_id="i_peer",
            peer_public_key="",
            network_id=NET,
            epoch=1,
            phase="member",
            link_id=link_id,
            keys=KEYS,
            sas="",
            transcript_hash="",
            peer_verified=True,
        ),
        codec=wire.LinkCrypto(KEYS, role="listener"),
        settings=server.settings,
        peer_verified=True,
    )


def test_b2_egress_admitted_never_pins_stale_view_across_revocation_lock(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    c_sock, s_sock = socket.socketpair()
    link = _make_real_peer_link(rig.server, s_sock, rig.member.device_id, "l_b2_view")
    target = store.record_path(NET, rig.root)
    try:
        assert link.alive and link.peer_verified and link.phase == "member"
        assert rig.server._egress_admitted(link) is True
        old_sig = link._view_admission  # noqa: SLF001
        assert old_sig is not None

        # Revoke view on disk (new record signature).
        rec = store.load(NET, rig.root)
        member = rec.member(rig.member.device_id)
        assert member is not None
        member.capabilities = []
        store.save(rec, rig.root)
        new_sig = store.record_signature(NET, rig.root)
        assert new_sig is not None and new_sig != old_sig
        store._JSON_FILE_CACHE.clear()

        ctl = _deny_target(monkeypatch, target)
        try:
            # os.stat succeeds and presents the NEW signature while read_text locks.
            assert store.record_signature(NET, rig.root) == new_sig
            assert relay.StoreView(rig.root).raw_network(NET) is None
            assert rig.server._egress_admitted(link) is False
            assert link._view_admission is None  # noqa: SLF001 — never pin new_sig on lock
        finally:
            ctl["locked"] = False

        # After unlock: view is STILL revoked on disk — no stale pin from during lock!
        assert store.load_raw(NET, rig.root) is not None
        assert rig.server._egress_admitted(link) is False
        assert member.capabilities == []  # in-memory local copy sanity
        fresh_member = store.load(NET, rig.root).member(rig.member.device_id)
        assert fresh_member is not None and fresh_member.capabilities == []

        # Positive control: restoring view recovers _egress_admitted to True after lock.
        rec2 = store.load(NET, rig.root)
        m2 = rec2.member(rig.member.device_id)
        assert m2 is not None
        m2.capabilities = ["list", "view"]
        store.save(rec2, rig.root)
        store._JSON_FILE_CACHE.clear()
        link._view_admission = None  # noqa: SLF001

        ctl2 = _deny_target(monkeypatch, target)
        try:
            assert rig.server._egress_admitted(link) is False
        finally:
            ctl2["locked"] = False
        assert rig.server._egress_admitted(link) is True
        assert link._view_admission == store.record_signature(NET, rig.root)  # noqa: SLF001
    finally:
        c_sock.close()
        s_sock.close()


# ---------------------------------------------------------------------------
# M1: cold OSError never escapes as OSError or not_a_member; live link survives
# ---------------------------------------------------------------------------


def test_m1_cold_lock_authorizer_busy_refusal_and_serverpolicy_clean_meshrefusal(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = store.record_path(NET, rig.root)
    store._JSON_FILE_CACHE.clear()
    for name in ("_LAST_GOOD_JSON", "_LAST_GOOD_LISTINGS"):
        pool = getattr(store, name, None)
        if pool is not None:
            pool.clear()

    ctl = _deny_target(monkeypatch, target)
    try:
        mem_audit = _MemAudit()
        auth = az.Authorizer(relay.StoreView(rig.root), mem_audit)
        ctx = _link_context(rig, rig.member.device_id)
        # Must raise Refusal (NOT PermissionError/OSError) with non-membership cause.
        with pytest.raises(az.Refusal) as raised:
            auth.check(ctx, {"op": "net_member_list", "epoch": 1})
        assert raised.value.code in ("busy", "io")
        assert raised.value.code != "not_a_member"
        assert len(mem_audit.events) == 1
        assert mem_audit.events[0].cause in net_audit.CAUSES
        assert mem_audit.events[0].cause == raised.value.code

        # ServerPolicy cold persistent PermissionError: clean MeshRefusal, zero paths.
        with pytest.raises(types.MeshRefusal) as pol_err:
            relay.ServerPolicy(rig.server, NET)
        assert pol_err.value.code in ("busy", "io")
        message = f"{pol_err.value.sentence} {pol_err.value.code}"
        assert str(rig.root) not in message and str(target) not in message
        assert ".json" not in message

        # Real relay handshake audit of this refusal carries busy cause and no paths.
        rig.server._audit_handshake_refusal(
            pol_err.value, NET, "127.0.0.1:55555", "member", declared_device=""
        )
        rig.log.flush()
        import json

        lines = [
            line
            for line in store.audit_path(rig.root).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows = [json.loads(line) for line in lines]
        busy_rows = [
            r
            for r in rows
            if r.get("event") == "handshake_refused" and r.get("detail", {}).get("cause") == "busy"
        ]
        assert busy_rows, f"expected a busy handshake_refused row, got {rows}"
        assert busy_rows[-1]["cause"] in net_audit.CAUSES
        assert str(rig.root) not in json.dumps(busy_rows[-1])
    finally:
        ctl["locked"] = False

    # Recovers cleanly once unlocked.
    auth2 = az.Authorizer(relay.StoreView(rig.root), _MemAudit())
    assert (
        auth2.check(
            _link_context(rig, rig.member.device_id), {"op": "net_member_list", "epoch": 1}
        ).action
        == "net_member_list"
    )


def test_m1_live_peerlink_survives_persistent_lock_and_succeeds_after_unlock(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real PeerLink _read_loop + _write_loop + dispatch + Authorizer over socketpair.

    A persistent PermissionError on <id>.json must NOT close the link and must NOT
    produce not_a_member; once the lock clears, the SAME link answers normally.
    """
    c_sock, s_sock = socket.socketpair()
    link = _make_real_peer_link(rig.server, s_sock, rig.member.device_id, "l_m1_live_survival")
    target = store.record_path(NET, rig.root)
    peer_codec = wire.LinkCrypto(KEYS, role="dialer")
    reader = wire.FrameReader(c_sock)

    def exchange(req: str) -> dict[str, Any]:
        c_sock.sendall(peer_codec.seal({"op": "net_member_list", "req": req, "epoch": 1}))
        payload = reader.read_record_payload(wire.deadline_in(5.0))
        reply = peer_codec.open(payload)
        assert isinstance(reply, dict)
        return reply

    try:
        assert rig.server._admit_link(link) == ""
        assert link.alive

        before = exchange("r_before")
        assert before.get("op") == "ack", f"baseline frame failed: {before}"

        # Cold lock: bypass both caches so store.load really hits locked read_text.
        store._JSON_FILE_CACHE.clear()
        for name in ("_LAST_GOOD_JSON",):
            pool = getattr(store, name, None)
            if pool is not None:
                pool.clear()

        ctl = _deny_target(monkeypatch, target)
        try:
            during1 = exchange("r_during_1")
            assert (
                during1.get("op") == "error"
            ), f"lock must refuse cleanly with error frame, got {during1}"
            assert during1.get("req") == "r_during_1"
            assert link.alive, "link closed during lock frame 1"
            assert not link.closing

            during2 = exchange("r_during_2")
            assert during2.get("op") == "error"
            assert link.alive and not link.closing, "link closed during lock frame 2"
        finally:
            ctl["locked"] = False

        # Refusals on the wire are transient/busy, never not_a_member, and carry
        # no local file paths. (Authorizer direct check + busy audit cause is
        # asserted directly in test_m1_cold_lock_authorizer_* above.)
        for refused in (during1, during2):
            text = str(refused)
            assert "not_a_member" not in text
            assert str(rig.root) not in text
            assert "busy" in text.lower()

        # Post-unlock fresh state served immediately on the SAME link.
        store._JSON_FILE_CACHE.clear()
        after = exchange("r_after_unlock")
        assert after.get("op") == "ack", f"post-unlock frame failed: {after}"
        assert after.get("req") == "r_after_unlock"
        assert link.alive and not link.closing
        assert rig.server.links.get(link.link_id) is link
        assert _corrupt_files(rig.root) == []
    finally:
        link.close(flush_s=0)
        c_sock.close()
        s_sock.close()
        for t in (getattr(link, "_reader", None), getattr(link, "_writer", None)):
            if t is not None and t.is_alive():
                t.join(timeout=5)


# ---------------------------------------------------------------------------
# N-M1 / N-m1: non-dispatch paths must never see raw OSError from link.context
# ---------------------------------------------------------------------------


def test_nm1_settle_source_waiters_answers_every_waiter_busy_under_store_lock(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    c_sock, s_sock = socket.socketpair()
    link = _make_real_peer_link(rig.server, s_sock, rig.member.device_id, "l_nm1_waiters")
    sent_frames: list[dict[str, Any]] = []

    def capture_send(frame: dict[str, Any], **kw: Any) -> bool:
        sent_frames.append(frame)
        return True

    monkeypatch.setattr(link, "send", capture_send)
    session_id = "sess_nm1_waiters"
    n_waiters = 3
    req_ids = {f"req_wait_{i}" for i in range(n_waiters)}
    with rig.server._source_wait_lock:  # noqa: SLF001
        waiters = rig.server._source_waiters.setdefault(session_id, [])  # noqa: SLF001
        for req_id in sorted(req_ids):
            frame = {"op": "net_session_history", "req": req_id, "session_id": session_id}
            waiters.append((link, dict(frame)))
            rig.server._source_wait_keys.add((link.link_id, req_id))  # noqa: SLF001
            rig.server._source_wait_total += 1  # noqa: SLF001

    target = store.record_path(NET, rig.root)
    store._JSON_FILE_CACHE.clear()
    ctl = _deny_target(monkeypatch, target)
    try:
        # Must NOT raise PermissionError and must answer EVERY coalesced waiter.
        rig.server._settle_source_waiters(session_id, ready=True)  # noqa: SLF001

        assert (
            len(sent_frames) == n_waiters
        ), f"every waiter must get one reply, got {len(sent_frames)} for {n_waiters}"
        assert {f.get("req") for f in sent_frames} == req_ids
        for reply in sent_frames:
            assert reply.get("op") == "error", f"expected refusal not grant: {reply}"
            assert "busy" in str(reply.get("message", "")).lower()
            assert "source_available" not in str(reply)
            assert str(rig.root) not in str(reply)

        with rig.server._source_wait_lock:  # noqa: SLF001
            assert session_id not in rig.server._source_waiters  # noqa: SLF001
            assert rig.server._source_wait_total == 0  # noqa: SLF001
            assert all(k[0] != link.link_id for k in rig.server._source_wait_keys)  # noqa: SLF001
        assert _corrupt_files(rig.root) == [] and target.exists()
    finally:
        ctl["locked"] = False
        link._closed.set()  # noqa: SLF001
        c_sock.close()
        s_sock.close()


def test_nm1_stream_pump_survives_store_lock_on_notice_and_streams_after_unlock(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.errors import TEAM_RESTORE_NOTICE_CODES

    notice_code = TEAM_RESTORE_NOTICE_CODES[0]
    c_sock, s_sock = socket.socketpair()
    link = _make_real_peer_link(rig.server, s_sock, rig.member.device_id, "l_nm1_pump")

    class _ScriptedDial:
        def __init__(self) -> None:
            self.q: queue.Queue[dict[str, Any]] = queue.Queue()
            self.eof = False

        def recv(self, timeout: float) -> dict[str, Any] | None:
            try:
                return self.q.get(timeout=timeout)
            except queue.Empty:
                return None

        def close(self) -> None:
            self.eof = True

    dial = _ScriptedDial()
    sent_frames: list[dict[str, Any]] = []
    sentinel1_seen = threading.Event()
    sentinel2_seen = threading.Event()
    sentinel1 = {"op": "event", "data": {"type": "custom", "marker": "sentinel-1"}}
    sentinel2 = {"op": "event", "data": {"type": "custom", "marker": "sentinel-2"}}

    def capture_send(frame: dict[str, Any], **kw: Any) -> bool:
        sent_frames.append(frame)
        inner = frame.get("frame") if isinstance(frame.get("frame"), dict) else {}
        if inner == sentinel1:
            sentinel1_seen.set()
        if inner == sentinel2:
            sentinel2_seen.set()
        return True

    monkeypatch.setattr(link, "send", capture_send)

    # Spy delegates to real authorizer.check and records Refusal codes.
    real_check = rig.server.authorizer.check
    refusal_codes: list[str] = []

    def spy_check(ctx: Any, frame: dict[str, Any]) -> Any:
        try:
            return real_check(ctx, frame)
        except az.Refusal as exc:
            refusal_codes.append(exc.code)
            raise

    monkeypatch.setattr(rig.server.authorizer, "check", spy_check)

    stream = relay._Stream(  # noqa: SLF001
        stream_id="st_nm1",
        session_id="sess_stream_nm1",
        peer_device_id=rig.member.device_id,
        link=link,
        dial=cast(Any, dial),
    )
    rig.server._streams[stream.stream_id] = stream  # noqa: SLF001
    # Session scope requires a session owned by this device so post-unlock notice passes.
    (rig.root / "sessions" / "sess_stream_nm1").mkdir(parents=True, exist_ok=True)

    def make_notice(tag: str) -> dict[str, Any]:
        return {"op": "event", "data": {"type": "notice", "code": notice_code, "tag": tag}}

    locked_notices = [make_notice(f"locked-{i}") for i in range(3)]
    for f in (*locked_notices, sentinel1):
        dial.q.put(f)

    target = store.record_path(NET, rig.root)
    store._JSON_FILE_CACHE.clear()
    ctl = _deny_target(monkeypatch, target)
    pump = threading.Thread(
        target=rig.server._stream_pump, args=(stream,), daemon=True
    )  # noqa: SLF001
    stream.pump = pump
    try:
        pump.start()
        # Reaching sentinel-1 proves all 3 locked notices were consumed past the
        # authorizer recheck without killing the pump thread.
        assert sentinel1_seen.wait(2.0), "pump never reached post-notice sentinel (thread died?)"
        assert pump.is_alive(), "pump thread died during store lock"
        assert not stream.closed, "stream leaked closed prematurely during lock"

        pushed_inner = [
            f["frame"]
            for f in sent_frames
            if f.get("op") == "net_stream" and f.get("action") == "push"
        ]
        assert pushed_inner == [sentinel1], f"locked notices must be skipped, got {pushed_inner}"
        assert refusal_codes[:3] == ["busy", "busy", "busy"], f"got refusal codes {refusal_codes}"

        # After unlock: normal notice flows (and ordinary frames) are unaffected.
        ctl["locked"] = False
        post_notice = make_notice("after-unlock")
        dial.q.put(post_notice)
        dial.q.put(sentinel2)
        assert sentinel2_seen.wait(2.0), "pump did not stream after lock release"
        assert pump.is_alive() and not stream.closed
        pushed_inner = [
            f["frame"]
            for f in sent_frames
            if f.get("op") == "net_stream" and f.get("action") == "push"
        ]
        assert post_notice in pushed_inner and sentinel2 in pushed_inner
    finally:
        ctl["locked"] = False
        stream.closed = True
        pump.join(timeout=5)
        link._closed.set()  # noqa: SLF001
        c_sock.close()
        s_sock.close()


def test_nm1_peerlink_context_and_authorizer_audit_busy_under_cold_lock(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = store.record_path(NET, rig.root)
    # Cold caches BEFORE PeerLink(...) construction: PeerLink.__init__ calls role_capabilities().
    store._JSON_FILE_CACHE.clear()
    for name in ("_LAST_GOOD_JSON", "_LAST_GOOD_LISTINGS"):
        pool = getattr(store, name, None)
        if pool is not None:
            pool.clear()

    ctl = _deny_target(monkeypatch, target)
    c_sock, s_sock = socket.socketpair()
    link: relay.PeerLink | None = None
    try:
        try:
            # N-M1 #3: PeerLink(...) construction under lock must not raise OSError.
            link = _make_real_peer_link(rig.server, s_sock, rig.member.device_id, "l_nm1_ctor")
            assert link.role_capabilities() == set()
            assert set(link.context.capabilities) == set()

            # Authorizer.check runs fresh _network_for/_check_epoch first -> audited busy Refusal.
            with pytest.raises(az.Refusal) as refusal:
                rig.server.authorizer.check(link.context, {"op": "net_member_list", "epoch": 1})
            assert refusal.value.code == "busy"

            # N-m1: locked link.context frames produce real authorisation_refused audit cause=busy.
            rig.log.flush()
            audit_lines = [
                line
                for line in store.audit_path(rig.root).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rows = [json.loads(line) for line in audit_lines]
            busy_rows = [
                r
                for r in rows
                if r.get("event") == "authorisation_refused" and r.get("cause") == "busy"
            ]
            assert busy_rows, f"expected audited busy authorisation_refused row, got {rows}"
            assert str(rig.root) not in json.dumps(busy_rows[-1])
            assert "not_a_member" not in [r.get("cause") for r in rows]
            assert rig.server._refusal_reason(NET) == "busy"
            assert target.exists() and _corrupt_files(rig.root) == []
        finally:
            ctl["locked"] = False

        # Fresh context after unlock recomputes real role capabilities and authorizes normally.
        assert link is not None
        assert "list" in link.role_capabilities()
        assert "list" in link.context.capabilities
        granted = rig.server.authorizer.check(link.context, {"op": "net_member_list", "epoch": 1})
        assert granted.action == "net_member_list"
    finally:
        if link is not None:
            link._closed.set()  # noqa: SLF001
        c_sock.close()
        s_sock.close()


# ---------------------------------------------------------------------------
# Store OSError for I/O locks vs closed MeshRefusal vocabulary (R11-6 / resume)
# ---------------------------------------------------------------------------


def test_io_lock_secrets_store_raises_path_free_oserror_and_keeps_closed_codes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect
    import re

    raise_ = inspect.getsource(store.require_secrets) + inspect.getsource(store.load_secrets)
    codes = set(re.findall(r'raise MeshRefusal\(\s*\n?\s*"([a-z_]+)"', raise_))
    assert codes == {"secrets_missing", "no_network_secret"}, codes

    secret_hex = wire.b64u(b"z" * 32)
    store.save_secrets(types.SecretState(network_id=NET, epoch=1, secret=secret_hex), root)
    sfile = store.secrets_path(NET, root)
    assert store.load_secrets(NET, root).secret == secret_hex
    store._JSON_FILE_CACHE.clear()

    ctl = _deny_target(monkeypatch, sfile)
    try:
        for fn in (store.load_secrets, store.require_secrets):
            with pytest.raises(OSError) as err:
                fn(NET, root)
            assert isinstance(err.value, store.NetworkStoreBusyError)
            assert isinstance(err.value, OSError)
            assert err.value.errno is None and err.value.filename is None
            assert not isinstance(err.value, (types.MeshRefusal, FileNotFoundError))
            assert str(sfile) not in str(err.value) and str(root) not in str(err.value)
            assert "unreadable" in str(err.value)
    finally:
        ctl["locked"] = False

    # ENOENT keeps origin/main semantics: require_secrets -> no_network_secret,
    # load_secrets -> FileNotFoundError; both clear and immediate (no lock retry).
    sfile.unlink()
    store._JSON_FILE_CACHE.clear()
    with pytest.raises(types.MeshRefusal) as gone:
        store.require_secrets(NET, root)
    assert gone.value.code == "no_network_secret"
    with pytest.raises(FileNotFoundError):
        store.load_secrets(NET, root)


def test_io_lock_serverpolicy_translates_secrets_oserror_to_busy_meshrefusal(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    sfile = store.secrets_path(NET, rig.root)
    store._JSON_FILE_CACHE.clear()
    ctl = _deny_target(monkeypatch, sfile)
    try:
        with pytest.raises(types.MeshRefusal) as pol_err:
            relay.ServerPolicy(rig.server, NET)
        assert pol_err.value.code == "busy"
        assert str(rig.root) not in str(pol_err.value)
        assert sfile.exists()
    finally:
        ctl["locked"] = False
    pol = relay.ServerPolicy(rig.server, NET)
    assert pol.trust_active(NET) is True


def test_io_lock_dial_returns_connect_failed_reason_and_never_peer_refusal(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import resume

    target_rec = store.record_path(NET, rig.root)
    target_sec = store.secrets_path(NET, rig.root)

    for label, locked_path in (("secrets", target_sec), ("record", target_rec)):
        store._JSON_FILE_CACHE.clear()
        ctl = _deny_target(monkeypatch, locked_path)
        p_sock, c_sock = socket.socketpair()
        try:
            link, reason = rig.server.dial(
                NET, host="127.0.0.1:9", epoch=1, timeout_s=1.0, connected=p_sock
            )
            assert link is None
            assert reason != "busy"
            assert reason.startswith(relay.CONNECT_FAILED_PREFIX)
            assert relay.is_probe_detail(reason) is True
            assert p_sock.fileno() == -1, f"{label}: connected probe socket must be closed"
            words = resume.peer_reason_words(reason)
            dwords = resume.doctor_detail_words(reason)
            assert words != resume._BARE_CODE_WORDS, (label, words)  # noqa: SLF001
            assert dwords != resume._BARE_CODE_WORDS, (label, dwords)  # noqa: SLF001
            assert "refused" not in words and "refused" not in dwords
            assert str(rig.root) not in words and str(rig.root) not in dwords
            assert reason == "connect_failed:OSError"
        finally:
            ctl["locked"] = False
            p_sock.close()
            c_sock.close()

    # Documents why dial never returns bare 'busy': resume renders it as peer refusal.
    assert resume.peer_reason_words("busy") == resume._BARE_CODE_WORDS  # noqa: SLF001
    assert resume.doctor_detail_words("busy") == resume._BARE_CODE_WORDS  # noqa: SLF001


def test_io_lock_control_dispatch_and_network_cli_main_return_clean_busy(
    rig: _Mesh, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse

    from local_operator.network import cli as net_cli

    target = store.secrets_path(NET, rig.root)
    store._JSON_FILE_CACHE.clear()
    ctl = _deny_target(monkeypatch, target)
    try:
        reply = rig.server.control_dispatch(
            "net_panic_local", {"network": NET, "req": "r_ctl_busy"}
        )
        assert reply["op"] == "error" and reply["code"] == "busy", reply
        assert str(rig.root) not in json.dumps(reply)
    finally:
        ctl["locked"] = False

    # network/cli.py main converts a real store read-lock NetworkStoreBusyError
    # into a clean busy refusal (exit 1 + --json body). Lock a store record read
    # via Path.read_text so the real store retry loop produces NetworkStoreBusyError.
    rec_target = store.record_path(NET, rig.root)
    store._JSON_FILE_CACHE.clear()

    def locked_ls(args: Any) -> int:
        store.load(NET, rig.root)
        return 0

    real_handler = net_cli._HANDLERS.get("ls")  # noqa: SLF001
    assert real_handler is not None
    monkeypatch.setitem(net_cli._HANDLERS, "ls", locked_ls)  # noqa: SLF001
    ctl2 = _deny_target(monkeypatch, rec_target)
    try:
        rc = net_cli.main(argparse.Namespace(network_command="ls", json=True))
    finally:
        ctl2["locked"] = False
        store._JSON_FILE_CACHE.clear()
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["code"] == "busy"
    assert str(rig.root) not in json.dumps(out)

    # Negative pin (credential-inherit replay contract): an unrelated persistence
    # OSError('disk went away') must propagate, never convert to busy/exit 1.
    def disk_went_away(args: Any) -> int:
        raise OSError("disk went away")

    monkeypatch.setitem(net_cli._HANDLERS, "ls", disk_went_away)  # noqa: SLF001
    with pytest.raises(OSError) as disk_err:
        net_cli.main(argparse.Namespace(network_command="ls", json=True))
    assert type(disk_err.value) is OSError
    assert "network state is temporarily unreadable" not in capsys.readouterr().err
