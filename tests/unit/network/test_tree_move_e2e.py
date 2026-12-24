"""A session tree over BOTH real halves: nothing about the tree is injected here.

``test_tree_move_source`` and ``test_tree_move_destination`` each stub the other side's
tree fields. These cells run the whole offload (``mobility.request_move`` → invite →
prepare → stage → ready → commit → promote) between two real relays, so a field one half
writes and the other never reads fails here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.harness.comms import SubagentComms
from local_operator.network import mobility, sync, tree_move, wire
from local_operator.network.projection import read_tombstones
from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin, session_origin
from local_operator.session.placement import read_handoff_journal
from local_operator.session.roster_sidecar import (
    SUBAGENT_ROSTER_SIDECAR,
    read_roster_sidecar,
)
from tests.unit.network.test_mobility import (  # noqa: F401 — `devices` is a fixture
    SESSION,
    Devices,
    _move,
    _owned_session,
    devices,
)
from tests.unit.network.test_relay_e2e import _pair_settled

KIDS = ("aaaa00000001", "bbbb00000002", "cccc00000003")  # the last is nested under the first


@pytest.fixture()
def pair(request: pytest.FixtureRequest) -> Devices:
    value: Devices = request.getfixturevalue("devices")
    value[1].bind_control()
    value[1].start()
    return value


def _child(server: Any, child: str) -> Path:
    directory = _owned_session(server, child)
    mark_session_origin(directory, ORIGIN_SUBAGENT, parent=SESSION)
    return directory


def _write_roster(parent: Path, children: list[str], *, record_pad: int = 0, job_pad: int = 0):
    records = [
        {
            "job_id": f"j{i}",
            "label": f"lane {i}",
            "parent_job_id": "j0" if child == KIDS[2] else None,
            "session_dir": str(parent.parent / child),
            "outcome": "completed",
            "result_text": "r" * record_pad,
        }
        for i, child in enumerate(children)
    ]
    jobs = [
        {"id": f"j{i}", "type": "task", "status": "completed", "result": "x" * job_pad}
        for i in range(len(children))
    ]
    parent.joinpath(SUBAGENT_ROSTER_SIDECAR).write_text(
        json.dumps(
            {"version": 1, "generation": 3, "jobs": jobs, "records": records, "accounting": []}
        ),
        "utf-8",
    )


def _tree(server: Any) -> Path:
    parent = _owned_session(server)
    for child in KIDS:
        _child(server, child)
    (parent.parent / KIDS[1] / "scratchpad").mkdir()
    (parent.parent / KIDS[1] / "scratchpad" / "big.bin").write_bytes(b"x" * (3 * 1024 * 1024))
    _write_roster(parent, list(KIDS))
    return parent


def _digests(root: Path, ids: tuple[str, ...]) -> dict[str, str]:
    return {
        i: sync.copy_content_digest(root / "sessions" / i, i, root / "attachments") for i in ids
    }


def _offload(pair: Devices, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    server_a, server_b = pair[0], pair[1]
    _pair_settled(pair, monkeypatch, role="admin", settings=server_b.settings)
    return _move(server_a, SESSION, to=server_b.identity.device_id, monkeypatch=monkeypatch)


def test_the_whole_tree_moves_and_hub_can_resume_it(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    ids = (SESSION, *KIDS)
    before = _digests(server_a.root, ids)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True and result["state"] == "completed", result
    assert _digests(server_b.root, ids) == before
    tombstones = read_tombstones(config_dir=server_a.root)
    for sid in ids:
        assert not (server_a.root / "sessions" / sid).exists(), sid
        # The destination's per-child recovery trusts a tombstone naming IT.
        assert tombstones[sid]["device_id"] == server_b.identity.device_id
    assert read_handoff_journal(server_a.root) == {} == read_handoff_journal(server_b.root)
    assert "3 subagents moved" in result["carry"]["subagents_notice"]

    # hub list / peek / resume read the roster through this exact restore path.
    sessions = server_b.root / "sessions"
    roster = read_roster_sidecar(sessions / SESSION / SUBAGENT_ROSTER_SIDECAR)
    assert roster is not None
    comms = SubagentComms(cast(Any, object()))
    comms.restore(roster["records"])
    for index, child in enumerate(KIDS):
        assert comms.session_dir_of(f"j{index}") == sessions / child
        assert (sessions / child / "transcript.jsonl").is_file()
        assert session_origin(sessions / child) == ORIGIN_SUBAGENT
    rows = {row.job_id: row for row in comms.roster()}
    assert set(rows) == {"j0", "j1", "j2"}
    assert all(row.resumable for row in rows.values()), rows


def test_a_child_that_fails_half_way_leaves_the_source_untouched(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    ids = (SESSION, *KIDS)
    before = _digests(server_a.root, ids)
    real = sync.sync_from

    def failing(root: Path, session_id: str, **kwargs: Any) -> Any:
        out = real(root, session_id, **kwargs)
        if session_id == KIDS[1]:  # parent and first child are already staged
            raise sync.SyncRefused("digest_mismatch", "injected")
        return out

    monkeypatch.setattr(sync, "sync_from", failing)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False, result
    assert _digests(server_a.root, ids) == before
    assert not set(ids) & set(read_tombstones(config_dir=server_a.root))
    assert read_handoff_journal(server_a.root) == {} == read_handoff_journal(server_b.root)
    staging = server_b.root / "network" / "staging"
    assert not staging.exists() or list(staging.iterdir()) == []
    assert not any((server_b.root / "sessions" / sid).exists() for sid in ids)


def test_a_child_id_the_destination_holds_is_named_in_the_receipt(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    _owned_session(server_b, KIDS[1], rows=1)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    notice = result["carry"]["subagents_notice"]
    assert "2 subagents moved" in notice and KIDS[1] in notice, notice
    assert (server_a.root / "sessions" / KIDS[1]).is_dir()  # still on the source
    assert KIDS[1] not in read_tombstones(config_dir=server_a.root)


def test_the_destination_enforces_the_size_cap_itself(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source's filter is bypassed (it measures 0 bytes); B still refuses and sweeps."""
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    before = _digests(server_a.root, (SESSION, *KIDS))
    monkeypatch.setattr(tree_move, "SUBAGENT_MOVE_MAX_BYTES", 1024 * 1024)
    monkeypatch.setattr(tree_move, "_dir_bytes", lambda directory, cap: 0)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False and KIDS[1] in result["message"], result
    assert _digests(server_a.root, (SESSION, *KIDS)) == before
    assert not (server_b.root / "sessions" / SESSION).exists()
    assert read_handoff_journal(server_b.root) == {}


def test_the_largest_real_tree_moves_in_one_record(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """67 children / 65 roster records, every row as large as the largest one measured."""
    server_a, server_b = pair[0], pair[1]
    parent = _owned_session(server_a)
    kids = [f"{i:012x}" for i in range(1, 68)]
    for child in kids:
        _child(server_a, child)
    _write_roster(parent, kids[:65], record_pad=27_679, job_pad=61_975)
    for index, child in enumerate(kids[65:]):  # known by receipt only
        (parent / f"subagent-lane-x{index}.v1.json").write_text(
            json.dumps({"child_session_id": child}), "utf-8"
        )
    size = (parent / SUBAGENT_ROSTER_SIDECAR).stat().st_size
    assert 5_500_000 < size < wire.MAX_RECORD_BYTES - tree_move.ANSWER_RESERVE_BYTES
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, {k: str(v)[:300] for k, v in result.items()}
    assert all((server_b.root / "sessions" / child).is_dir() for child in kids)
    assert not any((server_a.root / "sessions" / child).exists() for child in kids)


def test_a_roster_over_the_record_limit_refuses_before_anything_changes(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    parent = _tree(server_a)
    _write_roster(parent, list(KIDS), job_pad=wire.MAX_RECORD_BYTES // 3)
    before = _digests(server_a.root, (SESSION, *KIDS))
    asked: list[str] = []
    monkeypatch.setattr(mobility, "_retire_local_runtime", lambda root, sid, **_: asked.append(sid))
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False and result["code"] == "too_large", result
    assert "8.0 MiB" in result["message"] and "7.0 MiB" in result["message"], result
    assert asked == [] and read_handoff_journal(server_a.root) == {}
    assert _digests(server_a.root, (SESSION, *KIDS)) == before


def test_a_replica_recovery_says_subagents_are_not_included(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.cli import _sessions_move_words

    monkeypatch.setattr(
        sync, "promote_replica", lambda root, sid: {"session_id": "new1", "owner_device": "d_x"}
    )
    result = dict(mobility._recover_from_replica(pair[0], SESSION))  # noqa: SLF001
    lines = _sessions_move_words(result, session_id=SESSION, to="local")
    assert "This recovers only the conversation. Any subagents it had are not included." in lines
