"""The closed team-restore catalogue slot and atomic inbox admission."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.i18n.keys import session_attachment as copy
from local_operator.i18n.messages import render
from local_operator.network import identity
from local_operator.network import store as net_store
from local_operator.network import types, wire
from local_operator.network.projection import PeerRow, tombstones_path, write_tombstone
from local_operator.network.relay import NetworkSettings, PeerLink, RelayServer
from local_operator.network.sync import (
    REPLICA_CURSOR_NAME,
    replica_dir,
    write_replica_cursor,
)
from local_operator.notification_claims import (
    TEAM_NOT_ATTACHED_FIELD,
    TEAM_NOT_ATTACHED_KEY_PREFIX,
    TEAM_NOT_ATTACHED_SOURCE_FIELD,
    TEAM_NOT_ATTACHED_STORAGE_PREFIX,
    TeamNotAttached,
    TeamRestoreSource,
)
from local_operator.notifications import remote_attention as ra
from local_operator.notifications import team_restore
from local_operator.notifications.delivery import PARK_ITEM_PREFIXES
from local_operator.notifications.items import is_remote_key
from local_operator.notifications.store import NotificationStore, NotifyOutcome
from local_operator.resume import SessionRow
from local_operator.session import peer_rows, placement
from local_operator.teams import Team, TeamRegistry

SID = "a1b2c3d4e5f6"
SOURCE, OWNER, OTHER = ("d_" + digit * 32 for digit in "abc")
NETWORK = "n_" + "1" * 24
TEAM_ID = "cafefeed-7b84-4599-a371-f32f0e34ec79"
OPAQUE_KEY = TEAM_NOT_ATTACHED_KEY_PREFIX + "n_abcdefghijklmnop"


def _source(device=OWNER, *, network=NETWORK, epoch=1) -> dict[str, Any]:
    return {"device_id": device, "network_id": network, "epoch": epoch}


def _row(notices: list[dict[str, Any]] | None = None, **fields: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"session_id": SID, **fields}
    if notices is not None:
        row["notices"] = notices
    return row


def _typed(**overrides: Any) -> dict[str, Any]:
    return {"kind": "team_not_attached", "code": "changed", "team_id": TEAM_ID, **overrides}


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
        {"body": "or body"},
        {"team_id": "../unsafe"},
        {"team_id": "a" * 129},
        {"team_id": True},
        {"revision": 2**63},
        {"priority": "high"},
        {"at": 1},
        {"key": OPAQUE_KEY},
    ],
)
def test_decoder_drops_only_malformed_claim(patch):
    row = _row([_ordinary()], team_restore_notice=_typed(**patch), _team_restore_source=_source())
    parsed = PeerRow.from_json(row, device_id=OWNER, local_catalogue=True)
    assert parsed.team_restore is None
    assert parsed.notices == (("ordinary", 1, "normal", "Build passed", 42),)


@pytest.mark.parametrize("bad_id", ["a" * 11, "a" * 13, "A1b2c3d4e5f6", "../outside", True])
def test_decoder_rejects_noncanonical_session_ids(bad_id):
    row = _row(session_id=bad_id, team_restore_notice=_typed(), _team_restore_source=_source())
    assert PeerRow.from_json(row, device_id=OWNER, local_catalogue=True).team_restore is None


def test_only_local_catalogue_can_attest_the_source():
    row = _row(team_restore_notice=_typed(), _team_restore_source=_source())
    assert PeerRow.from_json(row, device_id=OWNER).team_restore is None
    assert PeerRow.from_json(row, device_id=OTHER, local_catalogue=True).team_restore is None
    parsed = PeerRow.from_json(row, device_id=OWNER, local_catalogue=True)
    assert parsed.team_restore is not None
    assert parsed.team_restore.source == TeamRestoreSource(OWNER, NETWORK, 1)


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
    "case", ["valid", "legacy", "unverified", "stale", "no-proof", "different-holder"]
)
def test_relay_overwrites_remote_provenance_without_creating_state(tmp_path, monkeypatch, case):
    server = RelayServer(
        root=tmp_path, settings=NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    caps = {
        wire.OPERATOR_BINDING_V1,
        wire.REMOTE_ATTENTION_V1,
        wire.REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V2,
    }
    peer = cast(
        PeerLink,
        SimpleNamespace(
            **_source(),
            capabilities=caps if case != "legacy" else {wire.REMOTE_ATTENTION_V1},
            local_capabilities=caps,
            peer_verified=case != "unverified",
            phase="reconcile" if case == "stale" else "member",
            alive=True,
            closing=False,
        ),
    )
    monkeypatch.setattr(team_restore, "receives_team_restore_from", lambda *_: case != "no-proof")
    ordinary = _ordinary()
    v1 = _typed(key=OPAQUE_KEY, revision=1, priority="normal", at=1)
    row = _row([v1, ordinary], team_restore_notice=_typed(), _team_restore_source=_source(OTHER))
    if case == "different-holder":
        row["placement"] = {"home_device": OTHER}
    server._filter_team_restore_claims(peer, [row])
    assert row["notices"] == [ordinary]
    if case == "valid":
        assert row[TEAM_NOT_ATTACHED_FIELD] == _typed()
        assert row[TEAM_NOT_ATTACHED_SOURCE_FIELD] == _source()
    else:
        assert TEAM_NOT_ATTACHED_FIELD not in row and TEAM_NOT_ATTACHED_SOURCE_FIELD not in row
    assert not NotificationStore(tmp_path).path.exists()


@pytest.mark.parametrize(
    "case", ["valid", "stale", "stale-record", "untrusted", "burned", "removed", "wrong-net"]
)
def test_exact_current_member_does_not_accept_an_alias(tmp_path, case):
    record = types.NetworkRecord(
        network_id=NETWORK,
        name="Fixture",
        self_device_id=SOURCE,
        epoch=2 if case == "stale" else 1,
        trust="untrusted" if case == "untrusted" else "active",
        stale="not_a_member" if case == "stale-record" else "",
        members=[types.MemberRecord(device_id=SOURCE)],
        removed_ids=[OWNER] if case == "burned" else [],
    )
    if case == "removed":
        record.members.append(types.MemberRecord(device_id=OTHER, previous_ids=[OWNER]))
    else:
        record.members.append(types.MemberRecord(device_id=OWNER))
    net_store.save(record, tmp_path)
    source = TeamRestoreSource(OWNER, "n_" + "2" * 24 if case == "wrong-net" else NETWORK, 1)
    assert team_restore.current_team_restore_member(tmp_path, source, SOURCE) is (case == "valid")


@pytest.mark.parametrize(
    "case",
    [
        "local",
        "replica-conflict",
        "move-conflict",
        "moved-to-holder",
        "corrupt-stamp",
        "corrupt-tombstones",
        "corrupt-replica",
        "corrupt-handoff",
        "material-null-tombstone",
        "material-null-handoff",
        "pending",
        "lineage-conflict",
        "unknown-stamp",
        "missing-replica-cursor",
        "unreadable-tombstones",
    ],
)
def test_inbox_write_rechecks_current_custody(tmp_path, monkeypatch, case):
    head = identity.mint(tmp_path, name="fixture-head")

    def has_proof(_root, source, self_id):
        return self_id == head.device_id and source == TeamRestoreSource(OWNER, NETWORK, 1)

    monkeypatch.setattr(team_restore, "receives_team_restore_from", has_proof)
    if case == "local":
        (tmp_path / "sessions" / SID).mkdir(parents=True)
    elif case == "replica-conflict":
        write_replica_cursor(tmp_path, SID, {"owner_device": OTHER})
    elif case in {"move-conflict", "moved-to-holder"}:
        write_tombstone(
            SID, device_id=OWNER if case == "moved-to-holder" else OTHER, config_dir=tmp_path
        )
    elif case == "pending":
        placement.write_handoff_entry(tmp_path, SID, {"phase": placement.HANDOFF_PHASE_PREPARED})
    elif case == "missing-replica-cursor":
        replica_dir(tmp_path, SID).mkdir(parents=True)
    elif case == "lineage-conflict":
        from local_operator.guardrails.provenance import record_lineage

        record_lineage(SID, origin="subagent", state_root=tmp_path)
    else:
        path, content = {
            "corrupt-stamp": (placement.stamp_path(tmp_path, SID), "{"),
            "unknown-stamp": (placement.stamp_path(tmp_path, SID), '{"version":500}'),
            "corrupt-tombstones": (tombstones_path(tmp_path), "{"),
            "unreadable-tombstones": (tombstones_path(tmp_path), "{}"),
            "corrupt-replica": (replica_dir(tmp_path, SID) / REPLICA_CURSOR_NAME, "{"),
            "corrupt-handoff": (placement.handoff_journal_path(tmp_path), "{"),
            "material-null-tombstone": (tombstones_path(tmp_path), f'{{"{SID}":null}}'),
            "material-null-handoff": (
                placement.handoff_journal_path(tmp_path),
                f'{{"version":1,"entries":{{"{SID}":null}}}}',
            ),
        }[case]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        if case == "unreadable-tombstones":
            path.chmod(0)
    source = TeamRestoreSource(OWNER, NETWORK, 1)
    assert team_restore.may_admit_team_restore(tmp_path, SID, source) is (case == "moved-to-holder")


def _observed_row(block: dict[str, Any], *, owner: str = OWNER) -> SessionRow:
    row = _row(team_restore_notice=block, _team_restore_source=_source(owner))
    peer = PeerRow.from_json(row, device_id=owner, local_catalogue=True)
    return SessionRow(
        SID,
        0,
        "remote session",
        locality="remote",
        owner_device=owner,
        remote_team_restore=peer.team_restore,
    )


@pytest.mark.parametrize(
    ("code", "installed_name"),
    [("changed", "sparrow"), ("changed", ""), ("changed", "clear"), ("unverified", "sparrow")],
)
def test_origin_renders_in_its_own_language_and_blocks_replay(
    tmp_path, monkeypatch, code, installed_name
):
    monkeypatch.setattr(team_restore, "may_admit_team_restore", lambda *_: True)
    monkeypatch.setattr(team_restore, "team_restore_reporter", lambda *_: "Laptop")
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

    def mirror(owner=OWNER):
        typed = _observed_row(block, owner=owner).remote_team_restore
        assert typed is not None
        return ra._raise_team_restore_notice(
            tmp_path,
            session_id=SID,
            remote=typed,
            pull_is_current=lambda: True,
        )

    # Local rows or synthetic iterables are not a fresh authenticated pull.
    row = _observed_row(block)
    peer_rows.seed_peer_row(tmp_path, row)
    cached = peer_rows.cached_listing(tmp_path)
    assert cached is not None
    ra.RemoteAttentionWatcher(tmp_path).observe(cached[0])
    assert not store.path.exists()
    assert mirror() is not None
    [item] = store.list_items()[0]
    expected = (
        copy.team_definition_changed(team=installed_name)
        if code == "changed" and installed_name == "sparrow"
        else copy.team_restore_unverified()
    )
    message = render(expected.code, expected.params, locale="fr")
    assert message == item["title"] or item["body_md"].startswith(message + "\n\n")
    from local_operator.i18n.keys.tui_chrome_remote_park import ask_hint_floor

    location = ask_hint_floor(device="Laptop")
    assert item["body_md"].endswith(render(location.code, location.params, locale="fr"))
    assert TEAM_ID not in (item["title"] + item["body_md"])
    assert item["key"].startswith(ra.notice_key(OWNER, SID, TEAM_NOT_ATTACHED_KEY_PREFIX))
    assert item["session_title"] == ""

    store.apply("read", ids=[(item["id"], 1)], via="explicit")
    # Another poller or a cold restart cannot flip the receipt back to unread.
    assert mirror() == "unchanged"
    persisted = store.get(item["id"])
    assert persisted is not None and persisted["read"] and store.list_items()[0] == []
    store.delete_session(SID)  # A receipt outlives retention/removal of the item.
    assert mirror(OTHER) == "unchanged"
    assert store.list_items(state="all")[0] == []  # Same cause after a move.


def test_admission_races_share_one_receipt_and_window_slot(tmp_path):
    def admit():
        return NotificationStore(tmp_path).mirror_team_restore_notice(
            SID,
            source=TeamRestoreSource(OWNER, NETWORK, 1),
            claim=TeamNotAttached("changed", TEAM_ID),
            title="Localized test title",
            body_md="",
            is_current=lambda: True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [job.result() for job in [pool.submit(admit), pool.submit(admit)]]
    assert sum(isinstance(result, NotifyOutcome) for result in results) == 1
    assert results.count("unchanged") == 1
    store = NotificationStore(tmp_path)
    assert len(store.list_items()[0]) == 1
    with closing(sqlite3.connect(store.path)) as conn:
        [(window,)] = conn.execute("SELECT v FROM meta WHERE k LIKE 'team-restore-window:%'")
    assert window.count(",") == 0


def test_issuer_budget_is_per_device_across_networks(tmp_path):
    store = NotificationStore(tmp_path)

    def admit(sid, device, net_id):
        return store.mirror_team_restore_notice(
            sid,
            source=TeamRestoreSource(device, net_id, 1),
            claim=TeamNotAttached("changed", TEAM_ID),
            title="Localized test title",
            body_md="",
            is_current=lambda: True,
        )

    for i in range(8):
        assert isinstance(admit(f"{i:012x}", OWNER, NETWORK), NotifyOutcome)
    assert admit(SID, OWNER, "n_" + "2" * 24) is None
    assert isinstance(admit(SID, OTHER, NETWORK), NotifyOutcome)


def test_owner_episode_check_and_item_commit_share_a_transaction(tmp_path):
    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = [pool.submit(_record, NotificationStore(tmp_path)) for _ in range(2)]
        assert sum(job.result() is not None for job in (left, right)) == 1
    assert len(NotificationStore(tmp_path).list_items()[0]) == 1


def test_projection_only_relays_the_current_unresolved_episode(tmp_path: Path) -> None:
    store = NotificationStore(tmp_path)
    assert _record(store) is not None
    assert _record(store, cause="new-cause", code="unverified") is not None

    def projected_codes() -> list[str]:
        return [claim.code for claim in store.current_team_restore_claims([SID]).values()]

    assert projected_codes() == ["unverified"]  # The previous unread item is still on disk.
    assert len(store.list_items()[0]) == 2
    store.clear_team_restore_refusal(SID)
    assert len(store.list_items()[0]) == 2 and projected_codes() == []
    episode = _record(store, cause="new-cause", code="unverified")
    assert episode is not None and projected_codes() == ["unverified"]
    store.apply("read", ids=[(episode.item_id, 1)], via="explicit")
    assert len(store.list_items()[0]) == 2 and projected_codes() == ["unverified"]
    store.delete_session(SID)
    assert store.list_items(state="all")[0] == [] and projected_codes() == ["unverified"]
    assert _record(store, cause="new-cause", code="unverified") is None


def test_current_legacy_episode_is_read_without_a_new_write(tmp_path):
    store = NotificationStore(tmp_path)
    assert _record(store) is not None
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("DELETE FROM meta WHERE k LIKE 'team-restore-current-claim:%'")
    assert store.current_team_restore_claims([SID]) == {SID: TeamNotAttached("changed", TEAM_ID)}
    with closing(sqlite3.connect(store.path)) as conn:
        assert not conn.execute(
            "SELECT k FROM meta WHERE k LIKE 'team-restore-current-claim:%'"
        ).fetchall()
    store.delete_session(SID)
    assert store.current_team_restore_claims([SID]) == {}
    assert _record(store) is None  # Re-observation repairs only the claim, not the item.
    assert store.current_team_restore_claims([SID]) == {SID: TeamNotAttached("changed", TEAM_ID)}
    assert store.list_items(state="all")[0] == []
