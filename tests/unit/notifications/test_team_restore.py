"""The closed team-restore variant uses only the existing scoped notice route."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from local_operator.i18n.keys import session_attachment as copy
from local_operator.i18n.messages import render
from local_operator.network import wire
from local_operator.network.projection import PeerRow
from local_operator.network.relay import RelayServer
from local_operator.notification_claims import (
    TEAM_NOT_ATTACHED_KEY_PREFIX,
    TeamNotAttached,
)
from local_operator.notifications import remote_attention as ra
from local_operator.notifications.store import NotificationStore, now_ms
from local_operator.resume import SessionRow
from local_operator.session.peer_rows import _attested_notices
from local_operator.session.placement import SessionPlacement
from local_operator.teams import Team, TeamRegistry

SID = "a1b2c3d4e5f6"
SOURCE, OWNER = "d_origin", "d_owner"
TEAM_ID = "cafefeed-7b84-4599-a371-f32f0e34ec79"
OPAQUE_KEY = TEAM_NOT_ATTACHED_KEY_PREFIX + "n_abcdefghijklmnop"


def _row(notices=None):
    row = {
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


def _typed(**overrides):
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


def _ordinary(**overrides):
    return {
        "key": "ordinary",
        "title": "Build passed",
        "revision": 1,
        "at": 42,
        "priority": "normal",
        **overrides,
    }


def _record(store, **overrides):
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
    server = SimpleNamespace(root=tmp_path, identity=SimpleNamespace(device_id=OWNER))
    old = SimpleNamespace(device_id=SOURCE, capabilities={wire.REMOTE_ATTENTION_V1})
    new = SimpleNamespace(
        device_id=SOURCE,
        capabilities={
            wire.REMOTE_ATTENTION_V1,
            wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V1,
        },
    )
    store = NotificationStore(tmp_path)
    store.notify(SID, key="ordinary", title="Build passed", now=now_ms() - 1_000)
    baseline = RelayServer._rows_for_viewer(server, old, rows=[_row()])
    assert len(baseline[0]["notices"]) == 1
    # This old generic writer used the exact new namespace, with no metadata.
    store.notify(SID, key=OPAQUE_KEY, title="Not a system item", now=now_ms() - 500)
    assert _record(store) is not None
    assert RelayServer._rows_for_viewer(server, old, rows=[_row()]) == baseline
    monkeypatch.setattr(ra, "_NOTICE_SCAN", 3)
    [row] = RelayServer._rows_for_viewer(server, new, rows=[_row()])
    typed, ordinary = row["notices"]
    assert ordinary == baseline[0]["notices"][0]
    assert set(typed) == {"key", "revision", "priority", "at", "kind", "code", "team_id"}
    assert (typed["kind"], typed["code"], typed["team_id"]) == (
        "team_not_attached",
        "changed",
        TEAM_ID,
    )
    assert PeerRow.from_json(row, device_id=OWNER).notices[0][3] == TeamNotAttached(
        "changed", TEAM_ID
    )
    assert wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V1 in wire.LINK_CAPABILITIES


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
        "local-id",
        "replica-owned-elsewhere",
        "moved-away",
    ],
)
def test_receiver_relay_checks_live_grant_and_owner(case):
    server = SimpleNamespace(
        identity=SimpleNamespace(device_id=SOURCE),
        store_view=SimpleNamespace(
            local_session_ids=lambda: {SID} if case == "local-id" else set(),
            session_tombstones=lambda: {SID: {}} if case == "moved-away" else {},
            replica_owner=lambda _: "d_elsewhere" if case == "replica-owned-elsewhere" else "",
        ),
    )
    peer = SimpleNamespace(
        device_id=OWNER,
        capabilities={wire.REMOTE_ATTENTION_V1, wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V1},
        role_capabilities=lambda: {"list", "view"} if case == "read" else {"prompt"},
    )
    typed, ordinary = _typed(), _ordinary()
    row = _row([typed, ordinary])
    if case == "legacy":
        row["origin"].pop("started_by")
    if case in {"agent", "moved"}:
        row["origin"]["kind"] = case
    if case == "other-source":
        row["origin"]["source_device"] = "d_elsewhere"
    if case == "other-owner":
        row["placement"]["home_device"] = "d_elsewhere"
    RelayServer._filter_team_restore_claims(server, peer, [row])
    assert row["notices"] == ([typed, ordinary] if case == "allowed" else [ordinary])


def _observed_row(block, *, viewer=SOURCE):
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
    assert store.get(item["id"])["read"] and store.list_items()[0] == []
    store.delete_session(SID)  # A receipt outlives retention/removal of the item.
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block)])
    assert store.list_items(state="all")[0] == []


def test_origin_does_not_adopt_preexisting_ordinary_collision(tmp_path):
    store = NotificationStore(tmp_path)
    old = store.notify(SID, key=ra.notice_key(OWNER, SID, OPAQUE_KEY), title="Plain old row")
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(_typed())])
    item = store.get(old.item_id)
    assert (item["title"], item["revision"]) == ("Plain old row", 1)


def test_origin_dedupes_per_owner_and_refuses_stale_revisions(tmp_path):
    watcher = ra.RemoteAttentionWatcher(tmp_path)
    store = NotificationStore(tmp_path)
    block = _typed()
    watcher.observe([_observed_row(block)])
    [first] = store.list_items()[0]
    watcher.observe([_observed_row({**block, "revision": 2})])
    assert store.get(first["id"])["anchor_id"] == "rev:2"
    ra.RemoteAttentionWatcher(tmp_path).observe([_observed_row(block)])
    assert store.get(first["id"])["anchor_id"] == "rev:2"

    # A different authenticated owner cannot collide with the first owner,
    # even if it happens to use the same session and opaque item IDs.
    other_owner = "d_other"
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
