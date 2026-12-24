"""The SOURCE half of moving a session tree (``network/tree_move.py``).

Driven over the real relay rig of ``test_mobility`` and the real
``_source_prepare`` / ``_source_commit`` / ``reconcile`` entry points, with the
destination's half reduced to the one fact the source checks: the per-member
digest map a destination derives from its own staged bytes (here, the source's
own ``copy_content_digest`` — equal bytes, equal digest). The two-relay end to
end lives with the destination half.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.network import mobility, move_queue, sync, tree_move
from local_operator.network.projection import read_tombstones
from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
from local_operator.session.placement import (
    HANDOFF_PHASE_HANDING_OFF,
    read_handoff_journal,
    write_handoff_entry,
)
from tests.unit.network.test_mobility import (  # noqa: F401 — `devices` is a fixture
    SESSION,
    Devices,
    _owned_session,
    devices,
)
from tests.unit.network.test_relay_e2e import _pair_settled

KID_A = "aaaa00000001"
KID_B = "bbbb00000002"
GRANDKID = "cccc00000003"
GONE = "dddd00000004"


@pytest.fixture()
def pair(request: pytest.FixtureRequest) -> Devices:
    """The two-relay rig of ``test_mobility`` (as ``test_mobility_copy_refusal``)."""
    value: Devices = request.getfixturevalue("devices")
    return value


class _Link:
    """What the source half reads from a peer link (as ``test_mobility_copy_refusal``)."""

    def __init__(self, device_id: str, *, tree: bool = True) -> None:
        self.device_id = device_id
        self.link_id = "l_tree"
        self.network_id = "n_test"
        self.capabilities = (tree_move.TREE_MOVE_CAPABILITY,) if tree else ()


def _roster(parent: Path, children: list[Path | str]) -> None:
    records = []
    jobs = []
    for index, child in enumerate(children):
        job = f"job{index}{parent.name[:4]}"
        records.append(
            {
                "job_id": job,
                "label": f"lane {index}",
                "session_dir": str(child),
                "outcome": "completed",
            }
        )
        jobs.append({"id": job, "type": "task", "status": "completed"})
    parent.joinpath("subagent-roster.v1.json").write_text(
        json.dumps({"version": 1, "generation": 1, "jobs": jobs, "records": records}), "utf-8"
    )


def _tree(server: Any) -> dict[str, Path]:
    """Parent, 2 children (one with a 3 MB scratchpad), a grandchild, a child with no transcript."""
    parent = _owned_session(server)
    kid_a = _owned_session(server, KID_A)
    kid_b = _owned_session(server, KID_B)
    grandkid = _owned_session(server, GRANDKID)
    for kid, owner in ((kid_a, SESSION), (kid_b, SESSION), (grandkid, KID_A)):
        mark_session_origin(kid, ORIGIN_SUBAGENT, parent=owner)
    (kid_b / "scratchpad").mkdir()
    (kid_b / "scratchpad" / "big.bin").write_bytes(b"x" * (3 * 1024 * 1024))
    sessions = server.root / "sessions"
    (sessions / GONE).mkdir()  # its folder is there, its transcript is not
    mark_session_origin(sessions / GONE, ORIGIN_SUBAGENT, parent=SESSION)
    _roster(parent, [kid_a, kid_b, sessions / GONE, sessions / "ffff00000006"])
    _roster(kid_a, [grandkid])  # nested: the child's own roster names the grandchild
    return {"parent": parent, KID_A: kid_a, KID_B: kid_b, GRANDKID: grandkid}


def _frame(to_device: str, **extra: Any) -> dict[str, Any]:
    return {
        "op": "net_session_move",
        "phase": "prepare",
        "session_id": SESSION,
        "to_device": to_device,
        "mode": "move",
        "have": {},
        **extra,
    }


def _prepare(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, **kw: Any
) -> tuple[Any, dict[str, Any]]:
    server_a, server_b, _h, _p = pair
    _pair_settled(pair, monkeypatch, role="admin")
    link = _Link(server_b.identity.device_id, tree=kw.pop("tree", True))
    return link, mobility._source_prepare(  # noqa: SLF001
        server_a, cast(Any, link), _frame(server_b.identity.device_id, **kw)
    )


def _digests(root: Path, ids: list[str]) -> dict[str, str]:
    return {
        sid: sync.copy_content_digest(root / "sessions" / sid, sid, root / "attachments")
        for sid in ids
    }


def _commit(server: Any, link: Any, digests: dict[str, str], **extra: Any) -> dict[str, Any]:
    frame = {
        "op": "net_session_move",
        "phase": "ready",
        "session_id": SESSION,
        "content_digest": digests[SESSION],
        tree_move.DIGESTS_KEY: digests,
        **extra,
    }
    return mobility._source_commit(server, link, frame)  # noqa: SLF001


# ---------------------------------------------------------------------- enumerate


def test_the_childs_own_records_decide_the_tree_not_receipts_or_rosters(pair: Devices) -> None:
    """Real lane receipts live in the CHILD's dir, and a deleted child keeps its roster row."""
    server_a = pair[0]
    _tree(server_a)
    tree = tree_move.read_tree(server_a.root, SESSION)
    # The fourth roster row's folder was deleted long ago: ordinary, so ignored.
    assert tree.members == [SESSION, KID_A, KID_B, GONE, GRANDKID]
    assert tree.unlisted == [] == tree.unproven


def test_a_roster_path_with_syntax_is_never_a_member(pair: Devices) -> None:
    server_a = pair[0]
    parent = _owned_session(server_a)
    _owned_session(server_a, "ok_id-1")
    _roster(parent, ["/x/../..", "/x/a b", "/x/ok_id-1"])
    tree = tree_move.read_tree(server_a.root, SESSION)
    assert tree.members == [SESSION] and tree.unproven == ["ok_id-1"]


# ---------------------------------------------------------------------- prepare


def test_prepare_offers_the_whole_tree_and_journals_every_member(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    _tree(server_a)
    _link, answer = _prepare(pair, monkeypatch)
    assert answer["result"] == "prepared", answer
    rows = answer[tree_move.MEMBERS_KEY]
    assert [r["session_id"] for r in rows] == [SESSION, KID_A, KID_B, GRANDKID]
    assert rows[0]["plan_id"] == answer["manifest"]["plan_id"]
    assert all(r["plan_id"] for r in rows)
    assert answer[tree_move.LEFT_KEY] == [
        {"session_id": GONE, "reason": tree_move.REASON_MISSING_TRANSCRIPT}
    ]
    roster = answer[tree_move.ROSTER_KEY]
    assert [Path(r["session_dir"]).name for r in roster["records"]] == [KID_A, KID_B]
    assert len(roster["jobs"]) == 2
    entry = read_handoff_journal(server_a.root)[SESSION]
    assert sorted(entry[tree_move.JOURNAL_MEMBERS_KEY]) == sorted([KID_A, KID_B, GRANDKID])


def test_prepare_names_oversize_and_not_owned_children(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    _tree(server_a)
    monkeypatch.setattr(tree_move, "SUBAGENT_MOVE_MAX_BYTES", 1024 * 1024)
    write_handoff_entry(
        server_a.root,
        GRANDKID,
        {"role": "source", "phase": "prepared", "to_device": "elsewhere", "instance_id": "other"},
    )
    _link, answer = _prepare(pair, monkeypatch)
    assert answer["result"] == "prepared", answer
    assert [r["session_id"] for r in answer[tree_move.MEMBERS_KEY]] == [SESSION, KID_A]
    reasons = {r["session_id"]: r["reason"] for r in answer[tree_move.LEFT_KEY]}
    assert reasons == {
        KID_B: tree_move.REASON_TOO_LARGE,
        GRANDKID: tree_move.REASON_NOT_OWNED,
        GONE: tree_move.REASON_MISSING_TRANSCRIPT,
    }
    lines = tree_move.left_lines(answer[tree_move.LEFT_KEY], device="node-a")
    assert len(lines) == 3 and all(any(k in line for k in reasons) for line in lines)


@pytest.mark.parametrize(
    ("extra", "tree", "code"),
    [
        ({"mode": "keep"}, True, tree_move.REASON_KEEP_UNSUPPORTED),
        ({tree_move.RECALL_KEY: True}, True, tree_move.REASON_RECALL_UNSUPPORTED),
        ({}, False, tree_move.REASON_DESTINATION_TOO_OLD),
    ],
)
def test_paths_that_cannot_carry_children_refuse_before_anything_moves(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, extra: dict[str, Any], tree: bool, code: str
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    retired: list[str] = []
    monkeypatch.setattr(
        mobility, "_retire_local_runtime", lambda root, sid, **_k: retired.append(sid)
    )
    _link, answer = _prepare(pair, monkeypatch, tree=tree, **extra)
    assert answer["result"] == "refused" and answer["code"] == code, answer
    assert "4 subagents" in answer["message"]
    assert retired == []  # nothing quiesced
    assert read_handoff_journal(server_a.root) == {}
    assert all(path.is_dir() for path in nodes.values())


@pytest.mark.parametrize(("extra", "tree"), [({"mode": "keep"}, True), ({}, False)])
def test_a_childless_session_moves_exactly_as_before(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, extra: dict[str, Any], tree: bool
) -> None:
    _owned_session(pair[0])
    _link, answer = _prepare(pair, monkeypatch, tree=tree, **extra)
    assert answer["result"] == "prepared", answer
    assert tree_move.MEMBERS_KEY not in answer and tree_move.LEFT_KEY not in answer


def test_a_running_child_refuses_and_mutates_nothing(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    before = {p.name: sorted(x.name for x in p.iterdir()) for p in nodes.values()}

    def retire(root: Path, sid: str, **_k: Any) -> dict[str, Any]:
        if sid == KID_B:
            return {"result": "busy", "sentence": "a turn is running"}
        return {"result": "cold", "sentence": ""}

    monkeypatch.setattr(mobility, "_retire_local_runtime", retire)
    _link, answer = _prepare(pair, monkeypatch)
    assert answer["result"] == "refused" and answer["code"] == "busy", answer
    assert KID_B in answer["message"] and "--queue" in answer["message"]
    assert read_handoff_journal(server_a.root) == {}
    after = {p.name: sorted(x.name for x in p.iterdir()) for p in nodes.values()}
    assert after == before  # no stop receipt, no roster edit, nothing written


def test_a_running_child_with_queue_is_queued_not_failed(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    _tree(server_a)
    monkeypatch.setattr(
        mobility,
        "_retire_local_runtime",
        lambda root, sid, **_k: (
            {"result": "busy", "sentence": "a turn is running"}
            if sid == KID_A
            else {"result": "cold", "sentence": ""}
        ),
    )
    monkeypatch.setattr(move_queue, "start_driver", lambda server, sid: True)
    _link, answer = _prepare(pair, monkeypatch, queue=True, request_id="r-tree")
    assert answer["result"] == "queued", answer
    assert read_handoff_journal(server_a.root) == {}


def test_the_queue_driver_waits_on_a_child_holding_its_lease(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    _tree(server_a)
    held = {KID_B}
    monkeypatch.setattr(
        mobility,
        "_lease_refusal",
        lambda root, sid, pid: "held" if sid in held else "",
    )
    assert tree_move.writer_present(server_a.root, SESSION) is True
    held.clear()
    assert tree_move.writer_present(server_a.root, SESSION) is False


# ---------------------------------------------------------------------- commit


def test_the_tree_commits_together_and_leaves_tombstones_for_every_member(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [r["session_id"] for r in answer[tree_move.MEMBERS_KEY]]
    result = _commit(server_a, link, _digests(server_a.root, ids))
    assert result["result"] == "committed", result
    for sid in ids:
        assert not (server_a.root / "sessions" / sid).exists(), sid
    tombstones = read_tombstones(config_dir=server_a.root)
    assert set(ids) <= set(tombstones)
    assert read_handoff_journal(server_a.root) == {}
    assert not nodes[SESSION if False else "parent"].exists()


def test_one_child_digest_mismatch_refuses_and_leaves_the_source_intact(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [r["session_id"] for r in answer[tree_move.MEMBERS_KEY]]
    digests = _digests(server_a.root, ids)
    digests[GRANDKID] = "sha256:" + "0" * 64
    result = _commit(server_a, link, digests)
    assert result["result"] == "refused" and result["code"] == "digest_mismatch", result
    assert GRANDKID in result["message"]
    assert all(path.is_dir() for path in nodes.values())
    assert not set(ids) & set(read_tombstones(config_dir=server_a.root))
    assert read_handoff_journal(server_a.root) == {}


def test_a_ready_without_the_member_map_refuses(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    link, _answer = _prepare(pair, monkeypatch)
    frame = {
        "session_id": SESSION,
        "content_digest": _digests(server_a.root, [SESSION])[SESSION],
    }
    result = mobility._source_commit(server_a, link, frame)  # noqa: SLF001
    assert result["result"] == "refused" and result["code"] == "digest_mismatch", result
    assert all(path.is_dir() for path in nodes.values())


def test_a_member_the_prepare_never_offered_refuses(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    other = _owned_session(server_a, "eeee00000005")
    link, answer = _prepare(pair, monkeypatch)
    ids = [r["session_id"] for r in answer[tree_move.MEMBERS_KEY]]
    digests = _digests(server_a.root, [*ids, other.name])
    result = _commit(server_a, link, digests)
    assert result["result"] == "refused", result
    assert other.is_dir() and all(path.is_dir() for path in nodes.values())


def test_a_child_the_destination_declined_stays_on_the_source(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An id that already exists on the destination is absent from the map: it stays."""
    server_a = pair[0]
    nodes = _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [r["session_id"] for r in answer[tree_move.MEMBERS_KEY] if r["session_id"] != KID_B]
    result = _commit(server_a, link, _digests(server_a.root, ids))
    assert result["result"] == "committed", result
    assert nodes[KID_B].is_dir()
    assert KID_B not in read_tombstones(config_dir=server_a.root)
    assert not nodes[KID_A].exists() and not nodes[GRANDKID].exists()


def test_a_child_opened_after_prepare_refuses_the_commit(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [r["session_id"] for r in answer[tree_move.MEMBERS_KEY]]
    digests = _digests(server_a.root, ids)
    monkeypatch.setattr(
        mobility, "_lease_refusal", lambda root, sid, pid: "held" if sid == KID_A else ""
    )
    result = _commit(server_a, link, digests)
    assert result["result"] == "refused" and result["code"] == "busy", result
    assert all(path.is_dir() for path in nodes.values())


# ---------------------------------------------------------------------- crash recovery


def test_a_crash_after_the_parent_left_finishes_every_child_on_reconcile(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parent journaled handing-off + carried, parent dir gone, children never removed."""
    server_a = pair[0]
    nodes = _tree(server_a)
    _link, answer = _prepare(pair, monkeypatch)
    entry = dict(read_handoff_journal(server_a.root)[SESSION])
    entry.update(
        {
            "phase": HANDOFF_PHASE_HANDING_OFF,
            tree_move.CARRIED_KEY: [KID_A, KID_B, GRANDKID],
            "instance_id": "a-dead-relay",
        }
    )
    write_handoff_entry(server_a.root, SESSION, entry)
    import shutil

    shutil.rmtree(nodes["parent"])
    report = mobility.reconcile(server_a.root, only=SESSION)
    assert report and report[0]["phase"] == "committed", report
    for sid in (KID_A, KID_B, GRANDKID):
        assert not nodes[sid].exists(), sid
    assert {SESSION, KID_A, KID_B, GRANDKID} <= set(read_tombstones(config_dir=server_a.root))
    assert read_handoff_journal(server_a.root) == {}


def test_a_child_entry_whose_parent_rolled_back_rolls_back_too(pair: Devices) -> None:
    server_a = pair[0]
    nodes = _tree(server_a)
    write_handoff_entry(
        server_a.root,
        KID_A,
        {
            "role": "source",
            "phase": HANDOFF_PHASE_HANDING_OFF,
            "to_device": "d_dest",
            tree_move.TREE_ROOT_KEY: SESSION,
            "instance_id": "a-dead-relay",
        },
    )
    report = mobility.reconcile(server_a.root, only=KID_A)
    assert report[0]["action"] == "rolled_back", report
    assert nodes[KID_A].is_dir() and read_handoff_journal(server_a.root) == {}


# ---------------------------------------------------------------------- preview / queue


def test_the_preview_counts_travellers_and_names_every_child_that_stays(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    _tree(server_a)
    monkeypatch.setattr(tree_move, "SUBAGENT_MOVE_MAX_BYTES", 1024 * 1024)
    block = tree_move.preview_block(server_a, SESSION, to="node-b")
    assert block is not None
    assert block["travelling"] == [KID_A, GRANDKID]
    text = "\n".join(block["lines"])
    assert "2 subagents will move" in text and "node-b" in text
    assert KID_B in text and "1 MiB" in text  # too large, with the cap named
    assert GONE in text and "transcript is missing" in text
    assert tree_move.preview_block(server_a, KID_B, to="node-b") is None  # childless


def test_the_queue_driver_waits_for_a_running_child(
    pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a = pair[0]
    _tree(server_a)
    assert move_queue._subagent_writer_present(server_a.root, SESSION) is False  # noqa: SLF001
    monkeypatch.setattr(
        mobility, "_lease_refusal", lambda root, sid, pid: "held" if sid == GRANDKID else ""
    )
    assert move_queue._subagent_writer_present(server_a.root, SESSION) is True  # noqa: SLF001
