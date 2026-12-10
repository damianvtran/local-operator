"""A LOCAL session's own ``sessions`` row shows its team detachment.

Operator, 2026-12-07: "This must be automatic, make sure it doesn't require
manual reclick at all, and should automatically reattach". Measured live: a
session whose ``team-state.json`` said ``{"team": "lopdev", "attached": false}``
listed itself as a plain ``team: lopdev`` while the Mac, reading the same
session through the relay, printed ``team: lopdev (detached)``; the session
then told its coordinator it had no attachment blocker.

The tool's local rows now apply the relay's own rules
(``resume.team_attachment_verdicts``, shared with ``relay._row_binding`` /
``_apply_team_refusal_receipts``): a record about the team always wins; only
with no record does a CURRENT refusal receipt for the same team id say
detached; nothing ever derives attached without a record; a listing pays ONE
receipt read. No verdict keeps today's text byte-for-byte.

ISOLATION: ``HOME`` and ``LOCAL_OPERATOR_CONFIG_DIR`` point into ``tmp_path``;
every id is synthetic. A live row is a real registry record naming this test
process's pid inside that isolated store.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import ToolContext
from local_operator.network.move_team import KEY, LOCAL_BINDING_NAME
from local_operator.notifications.store import NotificationStore
from local_operator.resume import (
    write_session_attachment,
    write_session_title,
    write_team_state,
)
from local_operator.session.runtime import registry
from local_operator.session.runtime.types import SessionRecord
from local_operator.tools.builtin import execute_sessions

TEAM_ID = "cafefeed-7b84-4599-a371-f32f0e34ec79"
OTHER_TEAM_ID = "0ddba11e-7b84-4599-a371-f32f0e34ec79"
CALLER = "ca11e4000001"


@pytest.fixture(autouse=True)
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(store))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name, raising=False)
    return store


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


def _session(root: Path, session_id: str, name: str, team: str = "lopdev") -> Path:
    """A real stored conversation, attached to ``team`` with a recorded binding."""
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    (directory / "transcript.jsonl").write_text(
        '{"id":"e1","ts":1,"type":"message",'
        '"payload":{"kind":"message","role":"user","content":[{"text":"go"}]}}\n',
        encoding="utf-8",
    )
    write_session_title(directory, name, user_set=False, past_names=[])
    write_session_attachment(directory, team=team, agent="", goal="")
    (directory / LOCAL_BINDING_NAME).write_text(
        json.dumps({KEY: _recorded_binding(TEAM_ID, team)}), encoding="utf-8"
    )
    return directory


def _live(root: Path, session_id: str, name: str) -> None:
    """A real discovery record naming this process, so the row lists as ``live``."""
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=session_id,
            conversation_name=name,
            cwd=str(root),
            model_label="test/mock",
            control_port=1,
            control_key="k" * 32,
            started=True,
        ),
        root,
    )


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
    assert outcome is not None, "the receipt must exist for the case to mean anything"


def _context(root: Path) -> ToolContext:
    return ToolContext(
        cwd=str(root),
        session_id=CALLER,
        subagent_launcher=lambda *args, **kwargs: "job-x",
        may_delegate=True,
    )


async def _list(root: Path, **extra: Any) -> tuple[str, dict[str, Any]]:
    params = {"op": "list", "include_stored": True, "scope": "local", "limit": 50, **extra}
    result = await execute_sessions("t", params, None, None, _context(root))
    assert not result.is_error, result.text
    return result.text, result.details or {}


async def _info(root: Path, session_id: str) -> tuple[str, dict[str, Any]]:
    result = await execute_sessions(
        "t", {"op": "info", "session": session_id}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    return result.text, result.details or {}


def _line(text: str, session_id: str) -> str:
    return next(line for line in text.splitlines() if f"session {session_id}" in line)


def _team_bit(line: str) -> str:
    """The ``team: …`` segment of a listing line or an info facts line."""
    segment = line.split("team: ", 1)[1]
    for separator in (", ", "; "):
        segment = segment.split(separator, 1)[0]
    return "team: " + segment


@pytest.mark.asyncio
async def test_recorded_detached_live_row_says_detached(root: Path) -> None:
    sid = "d5188ee17401"
    write_team_state(_session(root, sid, "live worker"), "lopdev", attached=False)
    _live(root, sid, "live worker")
    text, details = await _list(root)
    line = _line(text, sid)
    assert line.startswith("- [live] "), text
    assert _team_bit(line) == "team: lopdev (detached)", text
    assert details["team_attachment"] == {sid: "detached"}


@pytest.mark.asyncio
async def test_recorded_detached_stored_row_says_at_last_run(root: Path) -> None:
    sid = "d5188ee17402"
    write_team_state(_session(root, sid, "stored worker"), "lopdev", attached=False)
    text, details = await _list(root)
    line = _line(text, sid)
    assert line.startswith("- [stored] "), text
    assert _team_bit(line) == "team: lopdev (detached at last run)", text
    assert details["team_attachment"] == {sid: "detached"}


@pytest.mark.asyncio
async def test_recorded_attached_says_attached(root: Path) -> None:
    live, cold = "a77ac4ed0001", "a77ac4ed0002"
    write_team_state(_session(root, live, "live worker"), "lopdev", attached=True)
    _live(root, live, "live worker")
    write_team_state(_session(root, cold, "cold worker"), "lopdev", attached=True)
    text, details = await _list(root)
    assert _team_bit(_line(text, live)) == "team: lopdev (attached)", text
    assert _team_bit(_line(text, cold)) == "team: lopdev (attached at last run)", text
    assert details["team_attachment"] == {live: "attached", cold: "attached"}


@pytest.mark.asyncio
async def test_current_receipt_without_a_record_says_detached(root: Path) -> None:
    sid = "4ec0e1700001"
    _session(root, sid, "pre-5040 worker")
    _refuse(root, sid)
    text, details = await _list(root)
    assert _team_bit(_line(text, sid)) == "team: lopdev (detached at last run)", text
    assert details["team_attachment"] == {sid: "detached"}


@pytest.mark.asyncio
async def test_record_attached_wins_over_a_stale_receipt(root: Path) -> None:
    sid = "4ec0e1700002"
    write_team_state(_session(root, sid, "reattached"), "lopdev", attached=True)
    _refuse(root, sid)
    text, details = await _list(root)
    assert _team_bit(_line(text, sid)) == "team: lopdev (attached at last run)", text
    assert details["team_attachment"] == {sid: "attached"}


@pytest.mark.asyncio
async def test_receipt_for_another_team_id_makes_no_mark(root: Path) -> None:
    sid = "4ec0e1700003"
    _session(root, sid, "other receipt")
    _refuse(root, sid, OTHER_TEAM_ID)
    text, details = await _list(root)
    assert _team_bit(_line(text, sid)) == "team: lopdev", text
    assert "team_attachment" not in details


@pytest.mark.asyncio
async def test_cleared_receipt_makes_no_mark(root: Path) -> None:
    sid = "4ec0e1700004"
    _session(root, sid, "cleared")
    _refuse(root, sid)
    NotificationStore(root).clear_team_restore_refusal(sid)
    text, details = await _list(root)
    assert _team_bit(_line(text, sid)) == "team: lopdev", text
    assert "team_attachment" not in details


@pytest.mark.asyncio
async def test_no_record_no_receipt_keeps_todays_text_byte_for_byte(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No verdict renders exactly what the tool rendered before local verdicts existed.

    The comparison text is produced with the verdict source answering nothing,
    the pre-change behaviour of every local row; the rows' own clocks are
    pinned so the two renders are comparable byte-for-byte.
    """
    from local_operator.tools import builtin

    sid = "0e0e0e000005"
    _session(root, sid, "plain")
    monkeypatch.setattr(builtin, "format_duration", lambda ms: "1s")
    text, details = await _list(root)
    info_text, info_details = await _info(root, sid)
    query = await execute_sessions(
        "t", {"op": "list", "query": "plain", "scope": "local"}, None, None, _context(root)
    )
    assert _line(text, sid) == f"- [stored] plain, session {sid}, team: lopdev, last active 1s ago"
    assert "team_attachment" not in details and "team_attachment" not in info_details
    assert "team_attachment" not in (query.details or {})

    monkeypatch.setattr(builtin, "_sessions_local_team_verdicts", lambda rows, teams: {})
    before_text, before_details = await _list(root)
    before_info, _ = await _info(root, sid)
    before_query = await execute_sessions(
        "t", {"op": "list", "query": "plain", "scope": "local"}, None, None, _context(root)
    )
    assert text == before_text
    assert details == before_details
    assert info_text == before_info
    assert query.text == before_query.text


@pytest.mark.asyncio
async def test_details_and_info_and_query_agree_with_the_list(root: Path) -> None:
    detached_live, receipt_cold, plain = "d5188ee17403", "4ec0e1700006", "0e0e0e000007"
    write_team_state(_session(root, detached_live, "live worker"), "lopdev", attached=False)
    _live(root, detached_live, "live worker")
    _session(root, receipt_cold, "cold worker")
    _refuse(root, receipt_cold)
    _session(root, plain, "plain worker")

    text, details = await _list(root)
    query = await execute_sessions(
        "t", {"op": "list", "query": "worker", "scope": "local"}, None, None, _context(root)
    )
    assert not query.is_error, query.text
    expected = {detached_live: "detached", receipt_cold: "detached"}
    assert details["team_attachment"] == expected
    assert (query.details or {})["team_attachment"] == expected
    for sid in (detached_live, receipt_cold, plain):
        info_text, info_details = await _info(root, sid)
        listed = _team_bit(_line(text, sid))
        facts = next(line for line in info_text.splitlines() if "team: " in line)
        assert _team_bit(facts) == listed, (info_text, text)
        assert _team_bit(_line(query.text, sid)) == listed, query.text
        assert info_details.get("team_attachment") == details["team_attachment"].get(sid)


@pytest.mark.asyncio
async def test_a_listing_of_many_local_rows_reads_the_receipts_once(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ONE receipt read per listing, over every teamed row that has no record."""
    unrecorded = [f"b0b0b0{index:06x}" for index in range(22)]
    recorded = [f"c0c0c0{index:06x}" for index in range(3)]
    for sid in unrecorded:
        _session(root, sid, f"worker {sid}")
    for sid in recorded:
        write_team_state(_session(root, sid, f"worker {sid}"), "lopdev", attached=True)
    _refuse(root, unrecorded[0])

    calls: list[list[str]] = []
    real = NotificationStore.current_team_restore_claims

    def spy(self: NotificationStore, session_ids: list[str]) -> Any:
        calls.append(list(session_ids))
        return real(self, session_ids)

    monkeypatch.setattr(NotificationStore, "current_team_restore_claims", spy)
    text, details = await _list(root)
    assert len(calls) == 1, calls
    # Only rows without a record are asked about: a record already decided the rest.
    assert sorted(calls[0]) == sorted(unrecorded)
    assert details["team_attachment"][unrecorded[0]] == "detached"
    assert sum(1 for line in text.splitlines() if "(detached" in line) == 1, text


@pytest.mark.asyncio
async def test_a_deeply_nested_record_costs_its_row_not_the_listing(root: Path) -> None:
    """Code+QA review of #5063, MINOR-1: a crafted sidecar is no claim, not a crash.

    200,000 nested ``[`` made ``json`` raise ``RecursionError`` out of the
    team-state and attachment readers and took down the whole local listing
    and ``info``. Each bad row now reads as an invalid file does: the
    team-state row keeps its name with no verdict, the attachment row has no
    team, and the healthy detached row beside them is untouched.
    """
    from local_operator.resume import ATTACHMENT_SIDECAR_NAME, TEAM_STATE_SIDECAR_NAME

    nested = "[" * 200_000
    detached, bad_state, bad_attachment = "d5188ee17409", "dee9dee90001", "dee9dee90002"
    write_team_state(_session(root, detached, "detached worker"), "lopdev", attached=False)
    (_session(root, bad_state, "crafted state") / TEAM_STATE_SIDECAR_NAME).write_text(
        nested, encoding="utf-8"
    )
    (_session(root, bad_attachment, "crafted attachment") / ATTACHMENT_SIDECAR_NAME).write_text(
        nested, encoding="utf-8"
    )

    text, details = await _list(root)
    assert _team_bit(_line(text, detached)) == "team: lopdev (detached at last run)", text
    assert _team_bit(_line(text, bad_state)) == "team: lopdev", text
    assert "team: " not in _line(text, bad_attachment), text
    assert details["team_attachment"] == {detached: "detached"}
    for sid in (bad_state, bad_attachment):
        _, info_details = await _info(root, sid)
        assert "team_attachment" not in info_details
