"""A detached team is reported from the owner's live refusal receipt when no record speaks.

Remote team-follow lane (operator, 2026-12-07: "This must be automatic, make
sure it doesn't require manual reclick at all, and should automatically
reattach"). #5040 stamps ``binding.team_attached`` from ``team-state.json``,
which only a session PROCESS on a #5040+ build writes. A session detached by a
team edit before that release, and not resumed since, has no record and listed
as a plain ``team: lopdev``. The owner's refusal receipt
(``NotificationStore.current_team_restore_claims``) is the fallback, under the
coordinator's rules: a record about the team always wins; only a current
receipt for the SAME team says ``false``; nothing ever derives ``true``; and a
listing pays ONE store read, never one per row.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import relay
from local_operator.network.move_team import KEY, LOCAL_BINDING_NAME
from local_operator.notifications.store import NotificationStore
from local_operator.resume import write_session_attachment, write_team_state

TEAM_ID = "cafefeed-7b84-4599-a371-f32f0e34ec79"
OTHER_TEAM_ID = "0ddba11e-7b84-4599-a371-f32f0e34ec79"


def _recorded_binding(team_id: str, name: str) -> dict[str, Any]:
    """The smallest restore record ``recorded_team_restore_id`` accepts as evidence."""
    return {
        "id": team_id,
        "name": name,
        "digest": "a" * 64,
        "manager": {
            "name": "manager",
            "id": "manager",
            "kind": "role",
            "digest": "b" * 64,
            "pins": [],
            "readonly_shell": False,
            "unrestricted_tools": False,
            "may_delegate": True,
        },
        "delegation": {"max_depth": 1, "roles": {}, "teams": {}},
    }


def _stored(
    root: Path, session_id: str, team: str = "lopdev", *, bound: tuple[str, str] | None = None
) -> Path:
    """A stored (not live) session carrying ``team`` in its attachment sidecar.

    ``bound`` is the ``(team_id, name)`` the session recorded when it last
    attached; ``None`` is a legacy sidecar with no recorded binding.
    """
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    write_session_attachment(directory, team=team, agent="", goal="")
    if bound is not None:
        (directory / LOCAL_BINDING_NAME).write_text(
            json.dumps({KEY: _recorded_binding(*bound)}), encoding="utf-8"
        )
    return directory


def _refuse(root: Path, session_id: str, team_id: str = TEAM_ID) -> None:
    """The owner's refusal receipt, written by the real store writer."""
    outcome = NotificationStore(root).record_team_restore_refusal(
        session_id,
        cause=f"tested-cause-{team_id}",
        code="changed",
        team_id=team_id,
        title="Team not attached",
        body_md="The team definition changed.",
    )
    assert outcome is not None, "the receipt must exist for the cell to mean anything"


def _server(root: Path) -> relay.RelayServer:
    return relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )


@pytest.fixture(autouse=True)
def _no_catalog_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every listing below must be built, not served from the 2 s cache.
    monkeypatch.setattr(relay, "CATALOG_CACHE_S", 0)


RECEIPT_NO_RECORD = "0ec0e1700001"
RECORD_TRUE_STALE_RECEIPT = "0ec0e1700002"
RECORD_FALSE = "0ec0e1700003"
RECEIPT_OTHER_TEAM = "0ec0e1700004"
CLEARED_RECEIPT = "0ec0e1700005"
NOTHING = "0ec0e1700006"
RECEIPT_BINDING_NAMES_OTHER = "0ec0e1700007"
RECEIPT_LEGACY_SIDECAR = "0ec0e1700008"
RECEIPT_RECORD_OTHER_NAME = "0ec0e1700009"
TEAMLESS_RECEIPT = "0ec0e170000a"


def _population(root: Path) -> None:
    bound = (TEAM_ID, "lopdev")
    # Detached before #5040 and never resumed: the very population of the fix.
    _stored(root, RECEIPT_NO_RECORD, bound=bound)
    _refuse(root, RECEIPT_NO_RECORD)
    # A record about the team always wins, even over a stale receipt.
    write_team_state(_stored(root, RECORD_TRUE_STALE_RECEIPT, bound=bound), "lopdev", attached=True)
    _refuse(root, RECORD_TRUE_STALE_RECEIPT)
    write_team_state(_stored(root, RECORD_FALSE, bound=bound), "lopdev", attached=False)
    # A receipt about a different team says nothing about this one.
    _stored(root, RECEIPT_OTHER_TEAM, bound=bound)
    _refuse(root, RECEIPT_OTHER_TEAM, OTHER_TEAM_ID)
    # A successful reattach clears the receipt: no longer current.
    _stored(root, CLEARED_RECEIPT, bound=bound)
    _refuse(root, CLEARED_RECEIPT)
    NotificationStore(root).clear_team_restore_refusal(CLEARED_RECEIPT)
    _stored(root, NOTHING, bound=bound)
    # The receipt's id is joined to the row's NAME through the session's own
    # recorded binding; one naming another team cannot vouch for this name.
    _stored(root, RECEIPT_BINDING_NAMES_OTHER, bound=(TEAM_ID, "other"))
    _refuse(root, RECEIPT_BINDING_NAMES_OTHER)
    # A legacy sidecar with no recorded binding has no id to match.
    _stored(root, RECEIPT_LEGACY_SIDECAR)
    _refuse(root, RECEIPT_LEGACY_SIDECAR)
    # A record about ANOTHER name is no record about this team: fall back.
    write_team_state(_stored(root, RECEIPT_RECORD_OTHER_NAME, bound=bound), "other", attached=True)
    _refuse(root, RECEIPT_RECORD_OTHER_NAME)
    # No team on the row: nothing to report about, whatever the receipt says.
    _stored(root, TEAMLESS_RECEIPT, team="", bound=bound)
    _refuse(root, TEAMLESS_RECEIPT)


EXPECTED: dict[str, dict[str, Any]] = {
    RECEIPT_NO_RECORD: {"agent": None, "team": "lopdev", "team_attached": False},
    RECORD_TRUE_STALE_RECEIPT: {"agent": None, "team": "lopdev", "team_attached": True},
    RECORD_FALSE: {"agent": None, "team": "lopdev", "team_attached": False},
    RECEIPT_OTHER_TEAM: {"agent": None, "team": "lopdev"},
    CLEARED_RECEIPT: {"agent": None, "team": "lopdev"},
    NOTHING: {"agent": None, "team": "lopdev"},
    RECEIPT_BINDING_NAMES_OTHER: {"agent": None, "team": "lopdev"},
    RECEIPT_LEGACY_SIDECAR: {"agent": None, "team": "lopdev"},
    RECEIPT_RECORD_OTHER_NAME: {"agent": None, "team": "lopdev", "team_attached": False},
    TEAMLESS_RECEIPT: {"agent": None, "team": None},
}


def test_the_full_listing_reports_a_receipt_only_where_no_record_speaks(root: Path) -> None:
    _population(root)
    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert {sid: rows[sid]["binding"] for sid in EXPECTED} == EXPECTED


def test_a_receipt_without_a_record_lists_the_team_as_detached(root: Path) -> None:
    """The node2 case (8ec69213ea62): ``team_restore_notice`` but no ``team_attached``."""
    _population(root)
    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert rows[RECEIPT_NO_RECORD]["binding"]["team_attached"] is False


@pytest.mark.parametrize(
    "session_id",
    [RECEIPT_OTHER_TEAM, CLEARED_RECEIPT, NOTHING, RECEIPT_BINDING_NAMES_OTHER],
)
def test_without_a_current_receipt_for_the_same_team_there_is_no_claim(
    root: Path, session_id: str
) -> None:
    _population(root)
    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert "team_attached" not in rows[session_id]["binding"], "never derived, never true"


def test_a_record_about_the_team_wins_over_any_receipt(root: Path) -> None:
    _population(root)
    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert rows[RECORD_TRUE_STALE_RECEIPT]["binding"]["team_attached"] is True
    assert rows[RECORD_FALSE]["binding"]["team_attached"] is False


def test_the_paged_and_single_row_reads_agree_with_the_listing(root: Path) -> None:
    _population(root)
    server = _server(root)
    page, _start, _total = server._bounded_catalog_page(None, 100)
    paged = {row["session_id"]: row["binding"] for row in page}
    assert {sid: paged[sid] for sid in EXPECTED} == EXPECTED
    for session_id, binding in EXPECTED.items():
        row = server._single_local_session_row(session_id)
        assert row is not None and row["binding"] == binding, session_id


def test_a_listing_pays_one_receipt_read_not_one_per_row(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """node2 lists ~266 rows: the receipt is read once per listing, for all of them."""
    _population(root)
    for index in range(40):
        _stored(root, f"0ec0e17f{index:04x}", bound=(TEAM_ID, "lopdev"))
    calls: list[list[str]] = []
    original = NotificationStore.current_team_restore_claims

    def spy(self: NotificationStore, session_ids: Any) -> Any:
        calls.append(list(session_ids))
        return original(self, session_ids)

    monkeypatch.setattr(NotificationStore, "current_team_restore_claims", spy)
    server = _server(root)

    rows = server.local_session_rows()
    assert len(rows) >= 50
    assert len(calls) == 1, calls
    # Only rows no record speaks for are asked about.
    assert RECEIPT_NO_RECORD in calls[0]
    assert RECORD_TRUE_STALE_RECEIPT not in calls[0] and RECORD_FALSE not in calls[0]
    assert TEAMLESS_RECEIPT not in calls[0]

    calls.clear()
    server._bounded_catalog_page(None, 100)
    assert len(calls) == 1, calls

    calls.clear()
    server._single_local_session_row(RECEIPT_NO_RECORD)
    assert len(calls) == 1, calls


def test_no_row_needing_a_fallback_reads_no_store(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_team_state(
        _stored(root, RECORD_FALSE, bound=(TEAM_ID, "lopdev")), "lopdev", attached=False
    )
    _stored(root, TEAMLESS_RECEIPT, team="")

    def forbidden(self: NotificationStore, session_ids: Any) -> Any:
        raise AssertionError("no candidate row, so no receipt read")

    monkeypatch.setattr(NotificationStore, "current_team_restore_claims", forbidden)
    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert rows[RECORD_FALSE]["binding"]["team_attached"] is False
    assert rows[TEAMLESS_RECEIPT]["binding"] == {"agent": None, "team": None}


def test_an_unreadable_receipt_store_is_no_claim(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stored(root, RECEIPT_NO_RECORD, bound=(TEAM_ID, "lopdev"))

    def broken(self: NotificationStore, session_ids: Any) -> Any:
        raise OSError("disk gone")

    monkeypatch.setattr(NotificationStore, "current_team_restore_claims", broken)
    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert rows[RECEIPT_NO_RECORD]["binding"] == {"agent": None, "team": "lopdev"}


def test_a_deeply_nested_record_is_no_claim_not_a_failed_listing(root: Path) -> None:
    """Code+QA review of #5063, MINOR-1: one crafted sidecar must not fail the listing.

    200,000 nested ``[`` made ``json`` raise ``RecursionError`` out of
    ``_row_binding``'s readers, so the owner relay served no rows at all. A
    bad ``team-state.json`` is now no record (the name stays, no
    ``team_attached``); a bad ``attachment.json`` is no attachment; the
    healthy detached row beside them still says ``false``.
    """
    from local_operator.resume import ATTACHMENT_SIDECAR_NAME, TEAM_STATE_SIDECAR_NAME

    nested = "[" * 200_000
    bad_state, bad_attachment = "dee9dee90001", "dee9dee90002"
    bound = (TEAM_ID, "lopdev")
    write_team_state(_stored(root, RECORD_FALSE, bound=bound), "lopdev", attached=False)
    (_stored(root, bad_state, bound=bound) / TEAM_STATE_SIDECAR_NAME).write_text(
        nested, encoding="utf-8"
    )
    (_stored(root, bad_attachment, bound=bound) / ATTACHMENT_SIDECAR_NAME).write_text(
        nested, encoding="utf-8"
    )

    rows = {row["session_id"]: row for row in _server(root).local_session_rows()}
    assert rows[RECORD_FALSE]["binding"]["team_attached"] is False
    assert rows[bad_state]["binding"] == {"agent": None, "team": "lopdev"}
    assert rows[bad_attachment]["binding"] == {"agent": None, "team": None}
