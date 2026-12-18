"""The member half of convergence: pull one key now, and schedule pulls on the tick.

WHY THESE CELLS. ``pull_now`` is the primitive the member's ``--repair`` calls and
the cadence's ``enqueue_placement_pull`` schedules; between them they are the
answer to "a share landed, why is the session blind to it". The properties pinned:

* a holder's copy is applied through the SAME ``_pull_blocking`` the tick uses —
  no second implementation, and the durable evidence says ``synced``;
* a device that is not a holder is refused WITHOUT a dial (the refusal is a
  placement fact, not something to ask the owner about);
* the cadence schedules ONE pull per owner and returns ``in_sync`` when the
  device holds nothing of that owner's, so a member with no share costs no dial;
* a member never grants anything: the repair surface can pull and validate, and
  every write it makes is local.

The link is a scripted fake: a real two-relay rig would measure the same branches
and this is the cheap half of the design's test matrix.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import store, types, wire
from local_operator.network.credentials import mcp_state
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials import sync
from local_operator.providers.auth_store import AuthStore

SELF = "d_" + "1" * 32
PEER = "d_" + "2" * 32
NETWORK = "n_" + "a" * 24
KEY = "stub-member-copy"
VALUE = "member-copy-value"


def _payload(value: str) -> dict[str, Any]:
    return {"type": "api_key", "source": "login", "key": value}


class FakeLink:
    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.copy_value = _payload(VALUE)
        self.gen = 1

    def request(self, frame: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        self.frames.append(dict(frame))
        if frame.get("kind") == "copy":
            return {
                "detail": {
                    "kind": "copy",
                    "key": frame.get("key"),
                    "gen": self.gen,
                    "value": self.copy_value,
                    "digest": sync.fingerprint(self.copy_value),
                    "value_state": sync.VALUE_STATE_PRESENT,
                }
            }
        return {"detail": {"kind": "ack"}}


class FakeServer:
    def __init__(self, link: FakeLink) -> None:
        self.link = link
        self.reqs = 0

    def _ensure_link(self, device: str) -> FakeLink:
        return self.link

    def _ensure_link_with_reason(self, device: str) -> tuple[FakeLink, str]:
        return self.link, ""

    def _next_relay_req(self) -> int:
        self.reqs += 1
        return self.reqs


def _record(*, self_active: bool = True) -> types.NetworkRecord:
    record = types.NetworkRecord(
        network_id=NETWORK,
        name="home-net",
        self_device_id=SELF,
        self_role="drive",
        self_capabilities=sorted(types.capabilities_for_role("drive")),
        epoch=1,
    )
    record.members.append(
        types.MemberRecord(
            device_id=SELF,
            public_key=wire.b64u(b"a" * 32),
            role="drive",
            capabilities=sorted(types.capabilities_for_role("drive")),
            added_via="invite",
            lifecycle="active" if self_active else "expired",
            removed_at=None if self_active else 1.0,
        )
    )
    record.members.append(
        types.MemberRecord(
            device_id=PEER,
            public_key=wire.b64u(b"b" * 32),
            role="admin",
            capabilities=sorted(types.capabilities_for_role("admin")),
            added_via="invite",
        )
    )
    return record


def _place(
    root: Path, key: str = KEY, *, kind: str = "api-key-static", holder: bool = True
) -> None:
    with placement_mod.mutate(NETWORK, root=root, self_device=PEER) as document:
        document.declare(
            key,
            owner_device=PEER,
            owner_device_name="macbook",
            provider="stub-provider",
            kind=kind,
            by=PEER,
        )
        if holder:
            document.grant(key, SELF, by=PEER)


def _engine(root: Path, link: FakeLink) -> sync.SyncEngine:
    return sync.SyncEngine(
        FakeServer(link),
        root=root,
        self_device=SELF,
        self_device_name="laptop",
        auth_store_factory=lambda: AuthStore(db_path=root / "auth.db", config_dir=root),
    )


def test_pull_now_applies_a_holders_copy_and_records_synced(root: Path) -> None:
    store.save(_record(), root)
    _place(root)
    link = FakeLink()
    engine = _engine(root, link)

    outcome = engine.pull_now(KEY)

    assert outcome == {"ok": True, "state": "synced", "code": ""}
    assert any(frame.get("kind") == "copy" for frame in link.frames)
    assert any(frame.get("kind") == "ack" for frame in link.frames)
    rows = AuthStore(db_path=root / "auth.db", config_dir=root).list_credentials("stub-provider")
    assert [row.data["key"] for row in rows] == [VALUE]
    evidence = mcp_state.load(NETWORK, root)[KEY]
    assert evidence["state"] == "synced"
    assert evidence["owner_device"] == PEER


def test_pull_now_without_a_holder_row_refuses_without_dialling(root: Path) -> None:
    store.save(_record(), root)
    _place(root, holder=False)
    link = FakeLink()
    engine = _engine(root, link)

    outcome = engine.pull_now(KEY)

    assert outcome["ok"] is False
    assert (outcome["state"], outcome["code"]) == ("revoked", "not_a_holder")
    assert link.frames == [], "a placement refusal must not become a dial"


def test_pull_now_of_a_key_this_device_owns_is_a_local_no_op(root: Path) -> None:
    store.save(_record(), root)
    with placement_mod.mutate(NETWORK, root=root, self_device=SELF) as document:
        document.declare(
            KEY,
            owner_device=SELF,
            owner_device_name="laptop",
            provider="stub-provider",
            kind="api-key-static",
            by=SELF,
        )
    link = FakeLink()
    engine = _engine(root, link)

    outcome = engine.pull_now(KEY)

    assert (outcome["ok"], outcome["code"]) == (False, "local_owner")
    assert link.frames == []


def test_placement_pull_is_scheduled_once_per_owner_and_is_inert_when_empty(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.save(_record(), root)
    engine = _engine(root, FakeLink())

    # Nothing of the peer's is held here: the cadence step must not dial.
    assert engine.enqueue_placement_pull(PEER) == "in_sync"

    _place(root)
    blocked = threading.Event()
    monkeypatch.setattr(engine, "_pull_placement_blocking", lambda owner, keys: blocked.wait(5))

    assert engine.enqueue_placement_pull(PEER) == "scheduled"
    assert engine.enqueue_placement_pull(PEER) == "in_flight"
    blocked.set()


def test_a_member_repair_grants_nothing(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI's member path may pull and validate; every write stays local."""
    from local_operator.network import cli as net_cli

    calls: list[tuple[str, dict[str, Any]]] = []

    def relay_answer(op: str, *, timeout: float = 5.0, **fields: Any) -> dict[str, Any]:
        calls.append((op, fields))
        return {"ok": True, "state": "synced", "code": ""}

    monkeypatch.setattr(net_cli, "_relay_answer", relay_answer)
    servers = [{"name": "slack", "url": "https://slack.test/mcp", "refs": [{"id": "SLACK_TOKEN"}]}]
    net_cli._member_repair_receipt(root, servers)

    assert [op for op, _ in calls] == ["credential_placement"]
    assert all(op != "credential_grant" for op, _ in calls)


def test_pull_copy_sync_applies_through_the_shared_apply_path(root: Path) -> None:
    """The CLI's direct dialect, end to end: ask the owner, apply, record.

    This is the fallback's real work, so it is driven through the shipped
    ``MeshCredentialClient`` with a scripted link — the same fake the relay-side
    pull uses — and the store/evidence assertions are the ones that prove the
    value landed rather than the sentence being right.
    """
    from local_operator.network.credentials import client as client_mod
    from local_operator.network.credentials.placement import PlacementDocument

    store.save(_record(), root)
    _place(root)
    link = FakeLink()
    client = client_mod.MeshCredentialClient(
        root=root,
        self_device=SELF,
        network_id=NETWORK,
        placement=PlacementDocument.load(NETWORK, root, self_device=SELF),
        relay=FakeServer(link),
    )

    outcome = client.pull_copy_sync(KEY)

    assert outcome == {"ok": True, "state": "synced", "code": ""}
    assert any(frame.get("kind") == "copy" for frame in link.frames)
    rows = AuthStore(db_path=root / "auth.db", config_dir=root).list_credentials("stub-provider")
    assert [row.data["key"] for row in rows] == [VALUE]
    assert mcp_state.load(NETWORK, root)[KEY]["state"] == "synced"


def test_pull_copy_sync_never_dials_for_an_owned_or_unshared_key(root: Path) -> None:
    from local_operator.network.credentials import client as client_mod
    from local_operator.network.credentials.placement import PlacementDocument

    store.save(_record(), root)
    with placement_mod.mutate(NETWORK, root=root, self_device=SELF) as document:
        document.declare(
            KEY,
            owner_device=SELF,
            owner_device_name="laptop",
            provider="stub-provider",
            kind="api-key-static",
            by=SELF,
        )
    link = FakeLink()
    client = client_mod.MeshCredentialClient(
        root=root,
        self_device=SELF,
        network_id=NETWORK,
        placement=PlacementDocument.load(NETWORK, root, self_device=SELF),
        relay=FakeServer(link),
    )

    outcome = client.pull_copy_sync(KEY)

    assert (outcome["ok"], outcome["code"]) == (False, "local_owner")
    assert link.frames == []
    # A cold, never-shared key is not a revocation and writes no evidence.
    other = "stub-never-shared"
    assert (client.pull_copy_sync(other)["ok"], client.pull_copy_sync(other)["code"]) == (
        False,
        "not_a_holder",
    )
    assert mcp_state.load(NETWORK, root) == {}


def test_the_cli_falls_back_when_the_relay_lacks_the_pull_op(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old relay is not a dead end: the direct dialect runs instead."""
    from local_operator.network import cli as net_cli
    from local_operator.network.credentials.types import credential_key_for_secret
    from local_operator.network.types import MeshRefusal

    store.save(_record(), root)
    _place(root, credential_key_for_secret("SLACK_TOKEN"), kind="store-secret")
    from local_operator.network import identity as identity_mod

    monkeypatch.setattr(
        identity_mod,
        "load",
        lambda *args, **kwargs: SimpleNamespace(device_id=SELF, name="laptop"),
    )

    def no_op(op: str, *, timeout: float = 5.0, **fields: Any) -> dict[str, Any]:
        if op == "credential_sync_pull":
            raise MeshRefusal("unknown_op", "this relay does not know that action")
        return {"kind": "ack", "changed": [], "owners": 0}

    called: list[str] = []
    monkeypatch.setattr(net_cli, "_relay_answer", no_op)
    monkeypatch.setattr(
        net_cli,
        "_direct_copy_pull",
        lambda root_arg, key: (called.append(key) or {"ok": True, "state": "synced", "code": ""}),
    )

    receipt = net_cli._member_repair_receipt(
        root, [{"name": "slack", "url": "", "refs": [{"id": "SLACK_TOKEN"}]}]
    )

    assert receipt["slack"]["fallback"] is True
    assert [row["ok"] for row in receipt["slack"]["pulled"]] == [True]
    assert called == [credential_key_for_secret("SLACK_TOKEN")]


def test_the_cli_prefers_the_relay_when_it_answers(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import cli as net_cli
    from local_operator.network.credentials.types import credential_key_for_secret

    store.save(_record(), root)
    _place(root, credential_key_for_secret("SLACK_TOKEN"), kind="store-secret")
    from local_operator.network import identity as identity_mod

    monkeypatch.setattr(
        identity_mod,
        "load",
        lambda *args, **kwargs: SimpleNamespace(device_id=SELF, name="laptop"),
    )

    calls: list[str] = []

    def answers(op: str, *, timeout: float = 5.0, **fields: Any) -> dict[str, Any]:
        calls.append(op)
        if op == "credential_sync_pull":
            return {"ok": True, "state": "synced", "code": ""}
        return {"kind": "ack"}

    monkeypatch.setattr(net_cli, "_relay_answer", answers)
    monkeypatch.setattr(
        net_cli,
        "_direct_copy_pull",
        lambda *args, **kwargs: pytest.fail("the fallback dialled over a working relay"),
    )

    receipt = net_cli._member_repair_receipt(
        root, [{"name": "slack", "url": "", "refs": [{"id": "SLACK_TOKEN"}]}]
    )

    assert "fallback" not in receipt["slack"]
    assert calls == ["credential_placement", "credential_sync_pull"]


def test_a_successful_member_validation_records_synced_with_the_owner(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The positive is recorded, not merely "not refused".

    The status row then says "synced — borrows from macbook" instead of falling
    back to a bare placement answer, and a later owner-side expiry overwrites it.
    """
    from types import SimpleNamespace

    from local_operator.network import cli as net_cli
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.types import credential_key_for_mcp

    url = "https://linear.test/mcp"
    key = credential_key_for_mcp(url)
    store.save(_record(), root)
    monkeypatch.setattr(
        "local_operator.network.identity.load",
        lambda *a, **k: SimpleNamespace(device_id=SELF, name="laptop"),
    )
    _place(root, key, kind="mcp-rotating")

    def relay_answer(op: str, *, timeout: float = 5.0, **fields: Any) -> dict[str, Any]:
        if op == "credential_grant":
            # A REAL grant carries the token it just minted; a shape-only reply
            # is the failed validation the gitlab test pins.
            return {"kind": "grant", "access_token": "granted-bearer"}
        return {"ok": True, "state": "synced", "code": ""}

    monkeypatch.setattr(net_cli, "_relay_answer", relay_answer)
    servers = [{"name": "linear", "url": url, "refs": [], "shape": "oauth"}]
    receipt = net_cli._member_repair_receipt(root, servers)
    grant = receipt["linear"]["grant"]
    assert grant["ok"] is True and grant["code"] == ""
    assert grant["owner_name"] == "macbook"

    entry = mcp_state.load(NETWORK, root)[key]
    assert entry["state"] == "synced"
    assert entry["owner_name"] == "macbook"


def test_a_refused_member_validation_persists_the_verdict_for_every_surface(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI row is not enough: ``/mcp`` reads ``server_states``.

    A refused borrow must be written to the evidence document, or the very next
    status pass says "synced — borrows from macbook" again even though nothing
    was proved to work (measured on cloud-node-1).
    """
    from types import SimpleNamespace

    from local_operator.mcp.config import MCPAuthConfig, MCPHttpServerConfig
    from local_operator.mcp.credential_status import server_states
    from local_operator.network import cli as net_cli
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.types import credential_key_for_mcp

    url = "https://cloudflare.test/mcp"
    key = credential_key_for_mcp(url)
    store.save(_record(), root)
    _place(root, key, kind="mcp-rotating")
    monkeypatch.setattr(
        "local_operator.network.identity.load",
        lambda *a, **k: SimpleNamespace(device_id=SELF, name="laptop"),
    )
    monkeypatch.setattr(
        net_cli,
        "_relay_answer",
        lambda op, **fields: {"kind": "refusal", "code": "interactive_required"},
    )

    receipt = net_cli._member_repair_receipt(
        root, [{"name": "cloudflare", "url": url, "refs": [], "shape": "oauth"}]
    )
    assert receipt["cloudflare"]["grant"]["ok"] is False
    assert receipt["cloudflare"]["grant"]["owner_name"] == "macbook"

    evidence = mcp_state.load(NETWORK, root)[key]
    assert evidence["state"] == "expired"
    assert evidence["code"] == "interactive_required"

    rows = server_states(
        str(root),
        base=root,
        configs={
            "cloudflare": MCPHttpServerConfig(url=url, auth=MCPAuthConfig(type="oauth")),
        },
    )
    assert rows["cloudflare"]["state"] == "expired", rows
    assert "macbook" in rows["cloudflare"]["reason"]


@pytest.mark.parametrize(
    "reply",
    [
        {"kind": "grant", "access_token": ""},
        {"kind": "grant"},
    ],
)
def test_a_grant_with_no_token_is_a_failed_validation(
    root: Path, monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any]
) -> None:
    """gitlab: ``kind: grant`` with nothing to serve must never be ``synced``."""
    from types import SimpleNamespace

    from local_operator.network import cli as net_cli
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.types import credential_key_for_mcp

    url = "https://gitlab.test/mcp"
    key = credential_key_for_mcp(url)
    store.save(_record(), root)
    _place(root, key, kind="mcp-rotating")
    monkeypatch.setattr(
        "local_operator.network.identity.load",
        lambda *a, **k: SimpleNamespace(device_id=SELF, name="laptop"),
    )
    monkeypatch.setattr(net_cli, "_relay_answer", lambda op, **fields: dict(reply))

    receipt = net_cli._member_repair_receipt(
        root, [{"name": "gitlab", "url": url, "refs": [], "shape": "oauth"}]
    )
    grant = receipt["gitlab"]["grant"]
    assert grant["ok"] is False
    assert grant["code"] == "no_token"
    # No durable verdict is invented: there is nothing a person can act on.
    assert key not in mcp_state.load(NETWORK, root)


# ---------------------------------------------------------------------------
# Review round 1, R1-M1: the member ``--repair`` re-pulls a PRESENT ref whose
# recorded evidence is an owner refusal — the retry readiness names for it.
# ---------------------------------------------------------------------------

REF = "NOTES_TOKEN"
REF_VALUE = "ref-copy-value-never-printed"
OTHER_KEY = "secret:OTHER_TOKEN"


def _ref_root(root: Path, monkeypatch: pytest.MonkeyPatch, *, present: bool) -> str:
    """A holder of ``secret:NOTES_TOKEN`` owned by PEER, with a notes server."""
    import json

    from local_operator.network import identity as identity_mod
    from local_operator.network.credentials.types import credential_key_for_secret

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(
        identity_mod,
        "load",
        lambda *args, **kwargs: SimpleNamespace(device_id=SELF, name="laptop"),
    )
    store.save(_record(), root)
    key = credential_key_for_secret(REF)
    _place(root, key, kind="store-secret")
    (root / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"notes": {"command": "/bin/echo", "env": {"T": "${" + REF + "}"}}}}
        ),
        encoding="utf-8",
    )
    if present:
        from local_operator.secrets import access

        secret_store = access.open_store(root, create=True)
        secret_store.initialize()
        secret_store.set(REF, b"stale-local-copy")
    # An unrelated key's evidence: the repair must leave it byte-for-byte alone.
    mcp_state.record(
        NETWORK, OTHER_KEY, state="synced", owner_device=PEER, owner_name="macbook", root=root
    )
    return key


def _servers() -> list[dict[str, Any]]:
    return [{"name": "notes", "url": "", "refs": [{"id": REF}]}]


def _recording_relay(monkeypatch: pytest.MonkeyPatch, answer: Any = None) -> list[tuple[str, str]]:
    from local_operator.network import cli as net_cli

    calls: list[tuple[str, str]] = []

    def relay(op: str, *, timeout: float = 5.0, **fields: Any) -> dict[str, Any]:
        calls.append((op, str(fields.get("credential_key") or "")))
        if op == "credential_sync_pull":
            if answer is not None:
                return answer(str(fields["credential_key"]))
            return {"ok": True, "state": "synced", "code": ""}
        return {"kind": "ack", "changed": [], "owners": 0}

    monkeypatch.setattr(net_cli, "_relay_answer", relay)
    monkeypatch.setattr(
        net_cli,
        "_direct_copy_pull",
        lambda *args, **kwargs: pytest.fail("the fallback dialled over a working relay"),
    )
    return calls


@pytest.mark.parametrize(
    ("state", "code"),
    [
        ("revoked", "not_a_holder"),
        ("expired", "no_local_credential"),
        ("unauthorized", "grant_invalid"),
        ("unavailable", "not_copyable"),
    ],
)
def test_member_repair_re_pulls_a_present_ref_the_owner_refused(
    state: str, code: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED on f443f560: a present ref was skipped, so the remedy was a no-op."""
    from local_operator.network import cli as net_cli

    key = _ref_root(root, monkeypatch, present=True)
    mcp_state.record(
        NETWORK, key, state=state, code=code, owner_device=PEER, owner_name="macbook", root=root
    )
    calls = _recording_relay(monkeypatch)

    receipt = net_cli._member_repair_receipt(root, _servers())

    assert [call for call in calls if call[0] == "credential_sync_pull"] == [
        ("credential_sync_pull", key)
    ]
    assert receipt["notes"]["pulled"] == [{"key": key, "ok": True, "state": "synced", "code": ""}]


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        {"state": "synced"},
        {"state": "held", "until": 9e12},
        {"state": "unavailable", "code": "owner_offline"},
        {"state": "unavailable", "code": "owner_unreachable"},
        # A refusal recorded against an EARLIER owner says nothing about this share.
        {"state": "revoked", "code": "not_a_holder", "owner_device": "d_" + "9" * 32},
    ],
)
def test_member_repair_leaves_a_present_ref_without_a_current_refusal_alone(
    evidence: dict[str, Any] | None, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import cli as net_cli

    key = _ref_root(root, monkeypatch, present=True)
    if evidence is not None:
        fields = {"owner_device": PEER, "owner_name": "macbook", **evidence}
        mcp_state.record(NETWORK, key, root=root, **fields)
    calls = _recording_relay(monkeypatch)

    receipt = net_cli._member_repair_receipt(root, _servers())

    assert [op for op, _key in calls] == ["credential_placement"]
    assert receipt["notes"]["pulled"] == []


def test_member_repair_still_pulls_a_missing_ref_once(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import cli as net_cli

    key = _ref_root(root, monkeypatch, present=False)
    calls = _recording_relay(monkeypatch)

    net_cli._member_repair_receipt(root, _servers())

    assert calls == [("credential_placement", ""), ("credential_sync_pull", key)]


def test_member_repair_pull_records_synced_and_readiness_clears_the_refusal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The remedy end to end: refusal → repair → real ``pull_now`` → green row.

    The relay op is routed to a real ``SyncEngine.pull_now`` over the scripted
    link, so the ``synced`` record is written by the production path, then the
    readiness fact and row are recomputed from the same root.
    """
    import json

    from local_operator.network import cli as net_cli
    from local_operator.network import readiness
    from tests.unit.network.test_readiness import _FakeViewer

    key = _ref_root(root, monkeypatch, present=True)
    mcp_state.record(
        NETWORK,
        key,
        state="revoked",
        code="not_a_holder",
        owner_device=PEER,
        owner_name="macbook",
        root=root,
    )
    other_before = mcp_state.load(NETWORK, root)[OTHER_KEY]

    def _rows() -> dict[str, Any]:
        (server,) = readiness.mcp_servers_fact(root, read_only=True)["servers"]
        member = SimpleNamespace(device_id=SELF)
        (row,) = readiness.mcp_credential_rows(
            member,
            {"mcp": {"servers": [server]}},
            viewer=_FakeViewer(),
            peer_label="laptop",
        )
        return row

    before = _rows()
    assert before["ok"] is False and before["code"] == readiness.CODE_OBSERVED_FAILURE

    link = FakeLink()
    link.copy_value = {"name": REF, "value": REF_VALUE.encode().hex(), "description": ""}
    engine = _engine(root, link)
    calls = _recording_relay(monkeypatch, answer=engine.pull_now)

    receipt = net_cli._member_repair_receipt(root, _servers())

    assert [call for call in calls if call[0] == "credential_sync_pull"] == [
        ("credential_sync_pull", key)
    ]
    assert receipt["notes"]["pulled"] == [{"key": key, "ok": True, "state": "synced", "code": ""}]
    evidence = mcp_state.load(NETWORK, root)
    assert evidence[key]["state"] == "synced" and evidence[key]["owner_device"] == PEER
    # No state change to an unrelated key, and no value in the receipt.
    assert evidence[OTHER_KEY] == other_before
    assert REF_VALUE not in json.dumps(receipt)

    after = _rows()
    assert after["ok"] is True and not after.get("code"), after
    assert "last accepted" in after["detail"]
    assert REF_VALUE not in json.dumps(after)


# ---------------------------------------------------------------------------
# Review round 2, R2-M1 / D6: with several networks the repair pulls a refused
# PRESENT ref only when the refusal's network, the holder's placement and the
# network the pull acts in are ONE network; otherwise it does not dial and says
# so (``other_network``). The relay op is routed to a real ``pull_now``.
# ---------------------------------------------------------------------------

LOW = NETWORK  # "n_aaa…": the document ``PlacementDocument.resolve`` picks first
HIGH = "n_" + "b" * 24
OTHER_PEER = "d_" + "5" * 32


class _DialRecordingServer(FakeServer):
    """Records which owner each pull dials, so a wrong-owner pull cannot hide."""

    def __init__(self, link: FakeLink) -> None:
        super().__init__(link)
        self.dialled: list[str] = []

    def _ensure_link(self, device: str) -> FakeLink:
        self.dialled.append(device)
        return self.link

    def _ensure_link_with_reason(self, device: str) -> tuple[FakeLink, str]:
        self.dialled.append(device)
        return self.link, ""


def _network(root: Path, network_id: str, name: str) -> None:
    record = _record()
    record.network_id = network_id
    record.name = name
    record.members.append(
        types.MemberRecord(
            device_id=OTHER_PEER,
            public_key=wire.b64u(b"c" * 32),
            role="admin",
            capabilities=sorted(types.capabilities_for_role("admin")),
            added_via="invite",
        )
    )
    store.save(record, root)


def _share(
    root: Path, network_id: str, key: str, *, owner: str = PEER, holder: bool = True
) -> None:
    with placement_mod.mutate(network_id, root=root, self_device=owner) as document:
        document.declare(
            key,
            owner_device=owner,
            owner_device_name="macbook" if owner == PEER else "desktop",
            provider="secret",
            kind="store-secret",
            by=owner,
        )
        if holder:
            document.grant(key, SELF, by=owner)


def _verdict(
    root: Path, network_id: str, key: str, state: str, *, at: float, owner: str = PEER
) -> None:
    import json

    code = "" if state == "synced" else "revoked"
    mcp_state.record(
        network_id,
        key,
        state=state,
        code=code,
        owner_device=owner,
        owner_name="macbook" if owner == PEER else "desktop",
        root=root,
    )
    path = mcp_state.mcp_auth_path(network_id, root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["entries"][key]["at"] = at
    path.write_text(json.dumps(payload), encoding="utf-8")


def _multi_root(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, high_name: str
) -> tuple[str, dict[str, Any]]:
    """Two networks: LOW is "home-net"; HIGH sorts before ("a-net") or after it."""
    import json

    from local_operator.network import identity as identity_mod
    from local_operator.network.credentials.types import credential_key_for_secret
    from local_operator.secrets import access

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setattr(
        identity_mod,
        "load",
        lambda *args, **kwargs: SimpleNamespace(device_id=SELF, name="laptop"),
    )
    _network(root, LOW, "home-net")
    _network(root, HIGH, high_name)
    assert [r.name for r in store.list_networks(root)][0] == min("home-net", high_name)
    (root / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"notes": {"command": "/bin/echo", "env": {"T": "${" + REF + "}"}}}}
        ),
        encoding="utf-8",
    )
    secret_store = access.open_store(root, create=True)
    secret_store.initialize()
    secret_store.set(REF, b"stale-local-copy")
    # An unrelated key in BOTH networks: never touched by the repair.
    _share(root, LOW, OTHER_KEY)
    _share(root, HIGH, OTHER_KEY)
    _verdict(root, LOW, OTHER_KEY, "synced", at=time.time() - 50)
    _verdict(root, HIGH, OTHER_KEY, "revoked", at=time.time() - 50)
    return credential_key_for_secret(REF), {
        net: mcp_state.load(net, root)[OTHER_KEY] for net in (LOW, HIGH)
    }


def _readiness_row(root: Path) -> dict[str, Any]:
    from local_operator.network import readiness
    from tests.unit.network.test_readiness import _FakeViewer

    (server,) = readiness.mcp_servers_fact(root, read_only=True)["servers"]
    (row,) = readiness.mcp_credential_rows(
        SimpleNamespace(device_id=SELF),
        {"mcp": {"servers": [server]}},
        viewer=_FakeViewer(),
        peer_label="laptop",
    )
    return row


def _run_repair(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], list[tuple[str, str]], list[str]]:
    from local_operator.network import cli as net_cli
    from local_operator.secrets.store import SecretStore

    def no_value_read(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the repair decision must not read a secret value")

    link = FakeLink()
    link.copy_value = {"name": REF, "value": REF_VALUE.encode().hex(), "description": ""}
    server = _DialRecordingServer(link)
    engine = sync.SyncEngine(
        server,
        root=root,
        self_device=SELF,
        self_device_name="laptop",
        auth_store_factory=lambda: AuthStore(db_path=root / "auth.db", config_dir=root),
    )
    calls = _recording_relay(monkeypatch, answer=engine.pull_now)
    monkeypatch.setattr(SecretStore, "get", no_value_read)
    receipt = net_cli._member_repair_receipt(root, _servers())
    return receipt, [call for call in calls if call[0] == "credential_sync_pull"], server.dialled


def _assert_untouched(root: Path, before: dict[str, Any]) -> None:
    for net, row in before.items():
        assert mcp_state.load(net, root)[OTHER_KEY] == row


HIGH_NAMES = pytest.mark.parametrize("high_name", ["a-net", "z-net"])


@HIGH_NAMES
@pytest.mark.parametrize("lister", ["self-owned", "not-held"])
@pytest.mark.parametrize("holder_net", [LOW, HIGH], ids=["holder-low", "holder-high"])
def test_shape_a_pulls_only_through_the_refusals_own_network(
    high_name: str, lister: str, holder_net: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shape A: one network lists K (self-owned / not held), the other holds it
    from PEER with a fresh refusal. RED on 46ccf6e for ``a-net``: zero pulls and a
    silent ``pulled: []`` (placement checked in the lister network)."""
    import json

    key, before = _multi_root(root, monkeypatch, high_name=high_name)
    lister_net = HIGH if holder_net == LOW else LOW
    if lister == "self-owned":
        _share(root, lister_net, key, owner=SELF, holder=False)
    else:
        _share(root, lister_net, key, holder=False)
    _share(root, holder_net, key)
    _verdict(root, holder_net, key, "revoked", at=time.time() - 30)
    assert _readiness_row(root)["ok"] is False

    receipt, pulls, dialled = _run_repair(root, monkeypatch)

    if holder_net == LOW:
        # BY CONSTRUCTION the pull resolves LOW (the lowest-id document with
        # entries), the refusal's own network: one pull, from the refusing owner,
        # recorded in THAT network, and readiness clears.
        assert pulls == [("credential_sync_pull", key)]
        assert dialled and set(dialled) == {PEER}
        assert receipt["notes"]["pulled"] == [
            {"key": key, "ok": True, "state": "synced", "code": ""}
        ]
        assert mcp_state.load(LOW, root)[key]["state"] == "synced"
        assert mcp_state.load(LOW, root)[key]["owner_device"] == PEER
        assert key not in mcp_state.load(HIGH, root)
        assert _readiness_row(root)["ok"] is True
    else:
        # The pull would act in LOW, where K is not this device's share from
        # PEER: no dial, an honest row, the refusal left as recorded.
        assert pulls == [] and dialled == []
        assert receipt["notes"]["pulled"] == [
            {
                "key": key,
                "ok": False,
                "state": "revoked",
                "code": "other_network",
                "network_id": HIGH,
                "pull_network_id": LOW,
            }
        ]
        assert mcp_state.load(HIGH, root)[key]["state"] == "revoked"
        assert key not in mcp_state.load(LOW, root)
        assert _readiness_row(root)["ok"] is False
    _assert_untouched(root, before)
    assert REF_VALUE not in json.dumps(receipt)


@HIGH_NAMES
@pytest.mark.parametrize("refused_net", [LOW, HIGH], ids=["refused-low", "refused-high"])
def test_shape_b_both_networks_hold_the_key(
    high_name: str, refused_net: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shape B: both networks hold K from PEER; the newer verdict is a refusal.
    RED on 46ccf6e for ``refused-high``: the pull wrote ``synced`` into LOW and the
    receipt said synced while the row stayed red."""
    key, before = _multi_root(root, monkeypatch, high_name=high_name)
    other_net = HIGH if refused_net == LOW else LOW
    _share(root, LOW, key)
    _share(root, HIGH, key)
    _verdict(root, other_net, key, "synced", at=time.time() - 600)
    _verdict(root, refused_net, key, "revoked", at=time.time() - 30)
    assert _readiness_row(root)["ok"] is False
    other_before = mcp_state.load(other_net, root)[key]

    receipt, pulls, dialled = _run_repair(root, monkeypatch)

    if refused_net == LOW:
        assert pulls == [("credential_sync_pull", key)]
        assert set(dialled) == {PEER}
        assert mcp_state.load(LOW, root)[key]["state"] == "synced"
        assert _readiness_row(root)["ok"] is True
    else:
        assert pulls == [] and dialled == []
        (row,) = receipt["notes"]["pulled"]
        assert row["code"] == "other_network" and row["ok"] is False
        assert (row["network_id"], row["pull_network_id"]) == (HIGH, LOW)
        assert mcp_state.load(HIGH, root)[key]["state"] == "revoked"
        assert _readiness_row(root)["ok"] is False
    # The network the refusal is NOT in is never rewritten.
    assert mcp_state.load(other_net, root)[key] == other_before
    _assert_untouched(root, before)


@HIGH_NAMES
@pytest.mark.parametrize("refused_net", [LOW, HIGH], ids=["refused-low", "refused-high"])
def test_a_pull_never_dials_an_owner_other_than_the_one_that_refused(
    high_name: str, refused_net: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Different owners per network: the refusing owner is the only one dialled,
    and only through its own network. RED on 46ccf6e for ``refused-high``: the
    pull dialled LOW's owner while HIGH's owner had refused."""
    key, before = _multi_root(root, monkeypatch, high_name=high_name)
    refusing = PEER if refused_net == LOW else OTHER_PEER
    accepting = OTHER_PEER if refused_net == LOW else PEER
    other_net = HIGH if refused_net == LOW else LOW
    _share(root, refused_net, key, owner=refusing)
    _share(root, other_net, key, owner=accepting)
    _verdict(root, refused_net, key, "revoked", at=time.time() - 600, owner=refusing)
    # Newer, but another owner's: does not clear the refusal (round-2 rule).
    _verdict(root, other_net, key, "synced", at=time.time() - 5, owner=accepting)
    assert _readiness_row(root)["ok"] is False

    receipt, pulls, dialled = _run_repair(root, monkeypatch)

    assert accepting not in dialled
    if refused_net == LOW:
        assert pulls == [("credential_sync_pull", key)] and set(dialled) == {refusing}
        assert mcp_state.load(LOW, root)[key]["state"] == "synced"
        assert mcp_state.load(LOW, root)[key]["owner_device"] == refusing
        assert _readiness_row(root)["ok"] is True
    else:
        assert pulls == [] and dialled == []
        assert receipt["notes"]["pulled"][0]["code"] == "other_network"
        assert _readiness_row(root)["ok"] is False
    _assert_untouched(root, before)


@HIGH_NAMES
def test_a_key_held_only_in_the_later_network_gets_an_honest_receipt(
    high_name: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RED on 46ccf6e: one pull, the engine read LOW and answered the misleading
    ``revoked/not_a_holder`` for a share this device does hold (in HIGH)."""
    key, before = _multi_root(root, monkeypatch, high_name=high_name)
    _share(root, HIGH, key)
    _verdict(root, HIGH, key, "revoked", at=time.time() - 30)

    receipt, pulls, dialled = _run_repair(root, monkeypatch)

    assert pulls == [] and dialled == []
    assert receipt["notes"]["pulled"] == [
        {
            "key": key,
            "ok": False,
            "state": "revoked",
            "code": "other_network",
            "network_id": HIGH,
            "pull_network_id": LOW,
        }
    ]
    _assert_untouched(root, before)


def test_one_evidence_reader_serves_the_whole_repair(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-n1: the network list is read once per repair, not once per ref; and a
    second server naming the same refused ref does not pull it twice."""
    import json

    from local_operator.network import cli as net_cli
    from local_operator.network import store as net_store

    key = _ref_root(root, monkeypatch, present=True)
    mcp_state.record(NETWORK, key, state="revoked", code="revoked", owner_device=PEER, root=root)
    (root / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "notes": {"command": "/bin/echo", "env": {"T": "${" + REF + "}"}},
                    "wiki": {"command": "/bin/echo", "env": {"W": "${" + REF + "}"}},
                }
            }
        ),
        encoding="utf-8",
    )
    calls: list[int] = []
    real = net_store.list_networks

    def counting(*args: Any, **kwargs: Any) -> Any:
        import traceback

        if any(frame.name == "networks" for frame in traceback.extract_stack()):
            calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(net_store, "list_networks", counting)

    def answer(credential_key: str) -> dict[str, Any]:
        mcp_state.record(NETWORK, credential_key, state="synced", owner_device=PEER, root=root)
        return {"ok": True, "state": "synced", "code": ""}

    relay_calls = _recording_relay(monkeypatch, answer=answer)
    servers = [{"name": name, "url": "", "refs": [{"id": REF}]} for name in ("notes", "wiki")]

    receipt = net_cli._member_repair_receipt(root, servers)

    assert [c for c in relay_calls if c[0] == "credential_sync_pull"] == [
        ("credential_sync_pull", key)
    ]
    assert receipt["wiki"]["pulled"] == []
    # One reader per call: the pull invalidates its evidence, not the list.
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Review round 3, R3-M1 / D7: a refusal recorded OUTSIDE the pull network. The
# repair still does not dial (strict rule kept); what changes is honesty — the
# human output says it was not retried and why, and readiness stops naming a
# member retry or an owner re-share as the remedy. The command runs end to end
# (``_cmd_mcp_credentials``, human mode) with the relay op routed to a real
# ``pull_now``; each mismatch has a pull-network twin that must still clear.
# ---------------------------------------------------------------------------

OTHER_NETWORK_REMEDY = (
    "laptop syncs NOTES_TOKEN through a different network than the one where macbook "
    "refused it, so neither `lop network mcp credentials --repair` on laptop nor a "
    "re-share on macbook can retry it in this version; a network-targeted sync is required"
)


def _refuse(root: Path, network_id: str, key: str, *, age: float | None) -> None:
    """A PEER refusal in ``network_id``: fresh/stale when dated, else undated."""
    import json

    mcp_state.record(
        network_id,
        key,
        state="revoked",
        code="not_a_holder",
        owner_device=PEER,
        owner_name="macbook",
        root=root,
    )
    path = mcp_state.mcp_auth_path(network_id, root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if age is None:
        payload["entries"][key].pop("at", None)
    else:
        payload["entries"][key]["at"] = time.time() - age
    path.write_text(json.dumps(payload), encoding="utf-8")


def _run_human_repair(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, list[tuple[str, str]], list[str]]:
    from argparse import Namespace

    from local_operator.network import cli as net_cli
    from local_operator.secrets.store import SecretStore

    def no_value_read(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the repair decision must not read a secret value")

    link = FakeLink()
    link.copy_value = {"name": REF, "value": REF_VALUE.encode().hex(), "description": ""}
    server = _DialRecordingServer(link)
    engine = sync.SyncEngine(
        server,
        root=root,
        self_device=SELF,
        self_device_name="laptop",
        auth_store_factory=lambda: AuthStore(db_path=root / "auth.db", config_dir=root),
    )
    calls = _recording_relay(monkeypatch, answer=engine.pull_now)
    capsys.readouterr()
    with monkeypatch.context() as scoped:
        scoped.setattr(SecretStore, "get", no_value_read)
        rc = net_cli._cmd_mcp_credentials(Namespace(json=False, adopt=False, repair=True), root)
    out = capsys.readouterr().out
    pulls = [call for call in calls if call[0] == "credential_sync_pull"]
    return rc, out, pulls, server.dialled


@HIGH_NAMES
@pytest.mark.parametrize("shape", ["a-self-owned", "a-not-held", "b"])
@pytest.mark.parametrize("age", [120.0, 3 * 3600.0, None], ids=["fresh", "stale", "undated"])
@pytest.mark.parametrize("refused_net", [LOW, HIGH], ids=["twin-pull-net", "mismatch"])
def test_mismatched_refusal_is_reported_honestly_and_its_twin_clears(
    high_name: str,
    shape: str,
    age: float | None,
    refused_net: str,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RED on fc5338c (mismatch): readiness named the member retry (stale/undated)
    or the owner re-share (fresh), and the human ``--repair`` line was
    byte-identical to the twin whose pull worked."""
    import json

    key, before = _multi_root(root, monkeypatch, high_name=high_name)
    other_net = HIGH if refused_net == LOW else LOW
    if shape == "b":
        # Both networks hold K from PEER; the refusal is the only verdict.
        _share(root, LOW, key)
        _share(root, HIGH, key)
    else:
        _share(root, refused_net, key)
        if shape == "a-self-owned":
            _share(root, other_net, key, owner=SELF, holder=False)
        else:
            _share(root, other_net, key, holder=False)
    _refuse(root, refused_net, key, age=age)
    row_before = _readiness_row(root)
    assert row_before["ok"] is False

    rc, out, pulls, dialled = _run_human_repair(root, monkeypatch, capsys)

    # rc follows the command's convention: a member item that did not succeed
    # (like a failed pull) never fails the command; the row stays the verdict.
    assert rc == 0
    honest = (
        f"notes: {REF} not retried — its refusal was recorded in network {high_name} but "
        "this device syncs through home-net; a network-targeted pull is required (not "
        "supported in this version)"
    )
    row_after = _readiness_row(root)
    if refused_net == LOW:
        # The twin: the old remedy, one pull from the refusing owner, and clear.
        if age == 120.0:
            assert row_before["remedies"][0].startswith("on macbook, check that NOTES_TOKEN")
        else:
            assert row_before["remedies"] == [
                "on laptop, run `lop network mcp credentials --repair` to try again"
            ]
        assert pulls == [("credential_sync_pull", key)] and set(dialled) == {PEER}
        assert "not retried" not in out
        assert row_after["ok"] is True, row_after
    else:
        # Shape A and B alike: no dial, an honest line, and NO implied convergence —
        # the row is still red after the repair, with the same honest remedy.
        assert pulls == [] and dialled == []
        assert honest in out.splitlines(), out
        for row in (row_before, row_after):
            assert row["ok"] is False and row["remedies"] == [OTHER_NETWORK_REMEDY], row
            assert "try the sync again" not in row["detail"]
        assert mcp_state.load(HIGH, root)[key]["state"] == "revoked"
        assert key not in mcp_state.load(LOW, root)
    _assert_untouched(root, before)
    for document in (out, json.dumps(row_before), json.dumps(row_after)):
        assert REF_VALUE not in document and "stale-local-copy" not in document
    for row in (row_before, row_after):
        assert LOW not in json.dumps(row) and HIGH not in json.dumps(row)


def test_other_network_line_falls_back_to_the_id_without_a_record_name() -> None:
    from local_operator.network import cli as net_cli

    row = {
        "server": "notes",
        "member": {
            "pulled": [
                {"key": "secret:NOTES_TOKEN", "ok": True, "state": "synced", "code": ""},
                {
                    "key": "secret:B_TOKEN",
                    "ok": False,
                    "code": "other_network",
                    "network_id": HIGH,
                    "pull_network_id": LOW,
                },
            ]
        },
    }
    records = [SimpleNamespace(network_id=LOW, name="home-net")]
    assert net_cli._render_other_network_pulls(row, records) == [
        f"notes: B_TOKEN not retried — its refusal was recorded in network {HIGH} but this "
        "device syncs through home-net; a network-targeted pull is required (not supported "
        "in this version)"
    ]
    assert net_cli._render_other_network_pulls({"server": "notes"}, records) == []
