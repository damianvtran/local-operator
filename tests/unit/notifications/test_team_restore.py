"""The closed team-restore variant uses only the existing scoped notice route."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.i18n.keys import session_attachment as copy
from local_operator.i18n.messages import render
from local_operator.network import wire
from local_operator.network.projection import PeerRow
from local_operator.network.relay import NetworkSettings, PeerLink, RelayServer
from local_operator.network.types import MeshRefusal
from local_operator.notification_claims import (
    TEAM_NOT_ATTACHED_KEY_PREFIX,
    TEAM_NOT_ATTACHED_STORAGE_PREFIX,
    TeamNotAttached,
)
from local_operator.notifications import remote_attention as ra
from local_operator.notifications.delivery import PARK_ITEM_PREFIXES
from local_operator.notifications.items import is_remote_key
from local_operator.notifications.store import NotificationStore, NotifyOutcome, now_ms
from local_operator.resume import SessionRow
from local_operator.session.peer_rows import _attested_notices
from local_operator.session.placement import SessionPlacement
from local_operator.teams import Team, TeamRegistry

SID = "a1b2c3d4e5f6"
SOURCE, OWNER, OTHER = ("d_" + digit * 32 for digit in "abc")
TEAM_ID = "cafefeed-7b84-4599-a371-f32f0e34ec79"
OPAQUE_KEY = TEAM_NOT_ATTACHED_KEY_PREFIX + "n_abcdefghijklmnop"


def _row(notices: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "session_id": SID,
        "origin": {
            "kind": "user",
            "started_by": "operator",
            "source_device": SOURCE,
            "source_session_id": "",
        },
        "placement": SessionPlacement(mode="peer", home_device=OWNER).to_json(),
    }
    if notices is not None:
        row["notices"] = notices
    return row


def _typed(**overrides: Any) -> dict[str, Any]:
    return {
        "kind": "team_not_attached",
        "code": "changed",
        "team_id": TEAM_ID,
        "key": OPAQUE_KEY,
        "revision": 1,
        "priority": "normal",
        "at": now_ms() + 1_000,
        **overrides,
    }


def _ordinary(**overrides: Any) -> dict[str, Any]:
    return {
        "key": "ordinary",
        "title": "Build passed",
        "revision": 1,
        "at": 42,
        "priority": "normal",
        **overrides,
    }


def _record(store: NotificationStore, **overrides: Any) -> NotifyOutcome | None:
    return store.record_team_restore_refusal(
        SID,
        **{
            "cause": "tested-cause",
            "code": "changed",
            "team_id": TEAM_ID,
            "title": "Owner-only copy",
            "body_md": "Owner-only repair text",
            **overrides,
        },
    )


def test_compatibility_gate_does_not_displace_a_legacy_notices_page(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "_NOTICE_SCAN", 1)  # Make displacement observable.
    monkeypatch.setattr(
        "local_operator.network.operator_binding.is_operator_link", lambda *_: False
    )
    server = cast(
        RelayServer, SimpleNamespace(root=tmp_path, identity=SimpleNamespace(device_id=OWNER))
    )
    old = cast(PeerLink, SimpleNamespace(device_id=SOURCE, capabilities={wire.REMOTE_ATTENTION_V1}))
    new = cast(
        PeerLink,
        SimpleNamespace(
            device_id=SOURCE,
            capabilities={
                wire.REMOTE_ATTENTION_V1,
                wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V1,
            },
        ),
    )
    store = NotificationStore(tmp_path)
    store.notify(SID, key="ordinary", title="Build passed", now=now_ms() - 1_000)
    baseline = RelayServer._rows_for_viewer(server, old, rows=[_row()])
    assert len(baseline[0]["notices"]) == 1
    # This old generic writer used the exact new namespace, with no metadata.
    store.notify(SID, key=OPAQUE_KEY, title="Not a system item", now=now_ms() - 500)
    assert _record(store) is not None
    assert RelayServer._rows_for_viewer(server, old, rows=[_row()]) == baseline
    [row] = RelayServer._rows_for_viewer(server, new, rows=[_row()])
    typed, ordinary = row["notices"]
    assert ordinary == baseline[0]["notices"][0]
    assert set(typed) == {"key", "revision", "priority", "at", "kind", "code", "team_id"}
    assert (typed["kind"], typed["code"], typed["team_id"]) == (
        "team_not_attached",
        "changed",
        TEAM_ID,
    )
    claims = PeerRow.from_json(row, device_id=OWNER).notices
    assert claims is not None and claims[0][3] == TeamNotAttached("changed", TEAM_ID)
    assert wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V1 in wire.LINK_CAPABILITIES


def test_v011836_generic_exporter_keeps_owner_restore_prose_local(tmp_path: Path) -> None:
    # Pinned v0.118.36 (38bdfde) _newest_notices scan and exclusion, not the
    # current exporter or its constants. This is what a rolled-back owner sees.
    old_exclusions = (
        "gate:",
        "remote-gate:",
        "remote-done:",
        "remote-notice:",
        "team-bridge-",
        "remote-ask:",
    )
    store = NotificationStore(tmp_path)
    store.notify(SID, key="ordinary", title="Build passed")
    episode = _record(store)
    assert episode is not None
    item = store.get(episode.item_id)
    assert item is not None and item["title"] == "Owner-only copy"
    assert item["key"].startswith(TEAM_NOT_ATTACHED_STORAGE_PREFIX)
    assert not item["key"].startswith(PARK_ITEM_PREFIXES) and not is_remote_key(item["key"])
    old_page, _ = store.list_items(state="unread", session_id=SID, limit=32)
    legacy_export = [
        (row["key"] or row["id"], row["title"])
        for row in old_page
        if not row["key"].startswith(old_exclusions)
    ][:8]
    assert legacy_export == [("ordinary", "Build passed")]


@pytest.mark.parametrize(
    "patch",
    [
        {"kind": "future", "title": "must not downgrade"},
        {"code": "unknown"},
        {"title": "even a valid typed record has no title"},
        {"team_id": "../unsafe"},
        {"team_id": "a" * 129},
        {"team_id": True},
        {"revision": 2**63},
        {"revision": True},
        {"priority": "other"},
        {"at": 0},
        {"at": 2**63},
        {"key": OPAQUE_KEY + "not-a-token"},
    ],
)
def test_decoder_drops_only_malformed_claim(tmp_path, patch):
    parsed = PeerRow.from_json(_row([_typed(**patch), _ordinary()]), device_id=OWNER)
    assert parsed.notices == (("ordinary", 1, "normal", "Build passed", 42),)


def test_plain_notice_cannot_use_typed_namespace(tmp_path):
    claim = _ordinary(key="  " + OPAQUE_KEY)
    assert PeerRow.from_json(_row([claim]), device_id=OWNER).notices is None
    assert (
        ra.raise_notice_item(
            tmp_path,
            session_id=SID,
            device_id=OWNER,
            key=OPAQUE_KEY,
            revision=1,
            priority="normal",
            title="Not a system item",
        )
        is None
    )
    assert not NotificationStore(tmp_path).path.exists()


@pytest.mark.parametrize(
    "case",
    [
        "allowed",
        "read",
        "legacy",
        "agent",
        "moved",
        "other-source",
        "other-owner",
        "missing-proof",
        "unknown-session",
        "wrong-proof-owner",
        "unreadable-proof",
        "local-id",
        "replica-owned-elsewhere",
        "moved-away",
    ],
)
def test_receiver_relay_checks_live_grant_and_owner(tmp_path: Path, case: str) -> None:
    server = cast(
        RelayServer,
        SimpleNamespace(
            root=tmp_path,
            identity=SimpleNamespace(device_id=SOURCE),
            store_view=SimpleNamespace(
                local_session_ids=lambda: {SID} if case == "local-id" else set(),
                session_tombstones=lambda: {SID: {}} if case == "moved-away" else {},
                replica_owner=lambda _: OTHER if case == "replica-owned-elsewhere" else "",
            ),
        ),
    )
    peer = cast(
        PeerLink,
        SimpleNamespace(
            device_id=OWNER,
            capabilities={wire.REMOTE_ATTENTION_V1, wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V1},
            role_capabilities=lambda: {"list", "view"} if case == "read" else {"prompt"},
        ),
    )
    store = NotificationStore(tmp_path)
    if case == "unreadable-proof":
        store.path.write_bytes(b"not a SQLite database")
    elif case != "missing-proof":
        store.record_team_restore_create(SID, OTHER if case == "wrong-proof-owner" else OWNER)
    typed, ordinary = _typed(), _ordinary()
    row = _row([typed, ordinary])
    if case == "legacy":
        row["origin"].pop("started_by")
    if case in {"agent", "moved"}:
        row["origin"]["kind"] = case
    if case == "other-source":
        row["origin"]["source_device"] = OTHER
    if case == "other-owner":
        row["placement"]["home_device"] = OTHER
    if case == "unknown-session":
        row["session_id"] = "0123456789ab"
    RelayServer._filter_team_restore_claims(server, peer, [row])
    assert row["notices"] == ([typed, ordinary] if case == "allowed" else [ordinary])
    if case == "missing-proof":
        assert not store.path.exists()  # The listing cannot mint its own evidence.


@pytest.mark.parametrize(
    "case",
    [
        "new",
        "prompted",
        "agent",
        "replayed",
        "unconfirmed",
        "lookup",
        "unscoped",
        "invalid-id",
        "legacy",
        "wrong-request",
        "wrong-link",
        "error",
        "store-failure",
    ],
)
def test_create_receipt_requires_a_fresh_scoped_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    server = RelayServer(
        root=tmp_path, settings=NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    store = NotificationStore(tmp_path)
    resolved = OWNER
    record = _row()
    record["origin"]["source_device"] = server.identity.device_id
    detail: dict[str, Any] = {
        "session_id": SID,
        "admitted": case == "prompted",
        "duplicate": False,
        "detail": "",
        "record": record,
    }
    if case == "prompted":
        detail["turn"] = {"state": "running", "detail": ""}
    if case == "replayed":
        detail["replayed"] = True
    if case == "unconfirmed":
        detail["create_unconfirmed"] = True
    if case == "unscoped":
        record["session_id"] = "0123456789ab"
    if case == "invalid-id":
        detail["session_id"] = record["session_id"] = "not-a-session-id"
    if case == "legacy":
        record["origin"].pop("started_by")
    if case == "store-failure":
        store.path.mkdir()  # A real SQLite open fails without changing the create reply.

    def request(frame: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        nonlocal resolved
        resolved = OTHER  # A display name can change by the time an ACK arrives.
        req = frame["req"]
        if case == "error":
            return wire.refusal_frame(req, "Test refusal", "bad_request")
        return wire.peer_ack(req + 1 if case == "wrong-request" else req, detail)

    link = SimpleNamespace(device_id=OTHER if case == "wrong-link" else OWNER, request=request)
    monkeypatch.setattr(server, "_resolve_peer", lambda _: resolved)
    monkeypatch.setattr(server, "_ensure_link", lambda _: link)
    origin = "agent" if case == "agent" else "user"

    def call() -> dict[str, Any]:
        return server._local_peer_call(
            "net_session_create_lookup" if case == "lookup" else "net_session_create",
            "peer-name",
            origin=origin,
            started_by=ra.started_by_for_origin(origin),
            prompt="first turn" if case == "prompted" else "",
        )

    if case == "error":
        with pytest.raises(MeshRefusal, match="Test refusal"):
            call()
    else:
        assert call() == detail  # Includes malformed and storage-failure cases.
    if case in {"new", "prompted"}:
        assert store.team_restore_create_owner(SID) == OWNER
    elif case != "store-failure":
        assert not store.path.exists()  # No proof for this ID or any other.


def _observed_row(block: dict[str, Any], *, viewer: str = SOURCE) -> SessionRow:
    peer = PeerRow.from_json(_row([block]), device_id=OWNER)
    claims = _attested_notices(peer, OWNER, viewer_device=viewer)
    return SessionRow(SID, 0, "remote session", owner_device=OWNER, remote_notices=claims)


@pytest.mark.parametrize(
    ("code", "installed_name"),
    [("changed", "sparrow"), ("changed", ""), ("changed", "clear"), ("unverified", "sparrow")],
)
def test_origin_renders_in_its_own_language_and_blocks_replay(tmp_path, code, installed_name):
    (tmp_path / "config.yml").write_text("values:\n  language: fr\n", encoding="utf-8")
    if installed_name:
        TeamRegistry(tmp_path).save_team(
            Team(
                id=TEAM_ID,
                name=installed_name,
                created_date=datetime.now(timezone.utc),
                manager="manager",
            )
        )
    block = _typed(code=code)
    store = NotificationStore(tmp_path)
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block, viewer="d_elsewhere")])
    assert store.list_items()[0] == []  # Even an attested row must name THIS origin.
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block)])
    [item] = store.list_items()[0]
    expected = (
        copy.team_definition_changed(team=installed_name)
        if code == "changed" and installed_name == "sparrow"
        else copy.team_restore_unverified()
    )
    assert (item["body_md"] or item["title"]) == render(expected.code, expected.params, locale="fr")
    assert TEAM_ID not in (item["title"] + item["body_md"])
    assert item["key"] == ra.notice_key(OWNER, SID, OPAQUE_KEY)

    store.apply("read", ids=[(item["id"], 1)], via="explicit")
    # Another poller or a cold restart cannot flip the receipt back to unread.
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block)])
    persisted = store.get(item["id"])
    assert persisted is not None and persisted["read"] and store.list_items()[0] == []
    store.delete_session(SID)  # A receipt outlives retention/removal of the item.
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block)])
    assert store.list_items(state="all")[0] == []


def test_origin_does_not_adopt_preexisting_ordinary_collision(tmp_path):
    store = NotificationStore(tmp_path)
    old = store.notify(SID, key=ra.notice_key(OWNER, SID, OPAQUE_KEY), title="Plain old row")
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(_typed())])
    item = store.get(old.item_id)
    assert item is not None and (item["title"], item["revision"]) == ("Plain old row", 1)


def test_origin_dedupes_per_owner_and_refuses_stale_revisions(tmp_path):
    watcher = ra.RemoteAttentionWatcher(tmp_path)
    store = NotificationStore(tmp_path)
    block = _typed()
    watcher.observe([_observed_row(block)])
    [first] = store.list_items()[0]
    watcher.observe([_observed_row({**block, "revision": 2})])
    persisted = store.get(first["id"])
    assert persisted is not None and persisted["anchor_id"] == "rev:2"
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block)])
    persisted = store.get(first["id"])
    assert persisted is not None and persisted["anchor_id"] == "rev:2"

    # A different authenticated owner cannot collide with the first owner,
    # even if it happens to use the same session and opaque item IDs.
    other_owner = OTHER
    other = _row([block])
    other["placement"]["home_device"] = other_owner
    peer = PeerRow.from_json(other, device_id=other_owner)
    claims = _attested_notices(peer, other_owner, viewer_device=SOURCE)
    watcher.observe(
        [SessionRow(SID, 0, "other session", owner_device=other_owner, remote_notices=claims)]
    )
    assert {item["key"] for item in store.list_items()[0]} == {
        ra.notice_key(OWNER, SID, OPAQUE_KEY),
        ra.notice_key(other_owner, SID, OPAQUE_KEY),
    }


def test_owner_episode_check_and_item_commit_share_a_transaction(tmp_path):
    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = [pool.submit(_record, NotificationStore(tmp_path)) for _ in range(2)]
        assert sum(job.result() is not None for job in (left, right)) == 1
    assert len(NotificationStore(tmp_path).list_items()[0]) == 1


def test_projection_excludes_superseded_read_and_reattached_episodes(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    assert _record(store) is not None
    assert _record(store, cause="new-cause", code="unverified") is not None

    def projected_codes() -> list[str]:
        blocks = ra._newest_notices(NotificationStore(tmp_path), SID, include_team_restore=True)
        return [block["code"] for block in blocks]

    assert projected_codes() == ["unverified"]  # The previous unread item is still on disk.
    assert len(store.list_items()[0]) == 2
    store.clear_team_restore_refusal(SID)
    assert len(store.list_items()[0]) == 2 and projected_codes() == []
    episode = _record(store, cause="new-cause", code="unverified")
    assert episode is not None and projected_codes() == ["unverified"]
    store.apply("read", ids=[(episode.item_id, 1)], via="explicit")
    assert len(store.list_items()[0]) == 2 and projected_codes() == []
    assert _record(store, cause="new-cause", code="unverified") is None
