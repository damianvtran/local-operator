"""What a tree move must never do: orphan a child in silence, take one that is not its
own, delete one under a writer, or leave either device locked after a failure.

Both real halves run wherever a cell needs both; ids are synthetic throughout.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.guardrails.provenance import lineage_path, record_lineage
from local_operator.harness.jobs import AsyncJob, AsyncJobManager
from local_operator.network import mobility, move_queue, tree_move
from local_operator.resume import ORIGIN_FORK, ORIGIN_SUBAGENT, mark_session_origin
from local_operator.session.placement import read_handoff_journal
from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR
from tests.unit.network.test_mobility import (  # noqa: F401 — `devices` is a fixture
    SESSION,
    Devices,
    _owned_session,
    devices,
)
from tests.unit.network.test_tree_move_e2e import (  # noqa: F401 — `pair` is a fixture
    KIDS,
    _child,
    _digests,
    _offload,
    _tree,
    _write_roster,
    pair,
)
from tests.unit.network.test_tree_move_source import _commit
from tests.unit.network.test_tree_move_source import _digests as _source_digests
from tests.unit.network.test_tree_move_source import _prepare

STRANGER = "dddd00000004"


def _sessions(server: Any) -> Path:
    return Path(server.root) / "sessions"


def _staged(server: Any) -> list[str]:
    staging = Path(server.root) / "network" / "staging"
    return sorted(p.name for p in staging.iterdir()) if staging.is_dir() else []


def _untouched(server_a: Any, server_b: Any, ids: tuple[str, ...]) -> None:
    assert all((_sessions(server_a) / sid).is_dir() for sid in ids)
    # A refusal reaches the asker a moment before the destination has finished tidying.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and (
        read_handoff_journal(server_b.root) or _staged(server_b)
    ):
        time.sleep(0.02)
    assert read_handoff_journal(server_a.root) == {} == read_handoff_journal(server_b.root)
    assert _staged(server_b) == []
    assert not any((_sessions(server_b) / sid).exists() for sid in ids)


# ---------------------------------------------------------------- B1: nobody is orphaned


@pytest.mark.parametrize("damage", ["truncated", "unreadable", "not-a-roster", "bad-row"])
def test_a_roster_that_cannot_be_read_refuses_and_changes_nothing(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, damage: str  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    roster = _tree(server_a) / SUBAGENT_ROSTER_SIDECAR
    if damage == "truncated":
        roster.write_text(roster.read_text()[:40])
    elif damage == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads every file")
        roster.chmod(0)
    elif damage == "not-a-roster":
        roster.write_text('{"version": 1}')
    else:
        doc = json.loads(roster.read_text())
        doc["records"][0]["attempt_aliases"] = 5
        roster.write_text(json.dumps(doc))
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False and result["code"] == "roster_unreadable", result
    assert SESSION in result["message"]
    _untouched(server_a, server_b, (SESSION, *KIDS))


def test_a_short_roster_moves_every_child_and_counts_the_unlisted_ones(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """3 records, 68 direct children on disk: normal, not damage."""
    server_a, server_b = pair[0], pair[1]
    parent = _owned_session(server_a)
    kids = tuple(f"kid{i:09d}" for i in range(68))
    for kid in kids:
        _child(server_a, kid)
    _write_roster(parent, list(kids[:3]))
    scans: list[str] = []
    real = tree_move._read_records  # noqa: SLF001
    monkeypatch.setattr(
        tree_move, "_read_records", lambda root: scans.append(str(root)) or real(root)
    )
    records: list[int] = []
    encode = tree_move.answer_refusal

    def measured(count: int, rows: Any, manifest: Any = None) -> str:
        records.append(len(json.dumps(rows)))
        return encode(count, rows, manifest)

    monkeypatch.setattr(tree_move, "answer_refusal", measured)
    before = _digests(server_a.root, (SESSION, *kids))
    checked: list[str] = []
    verify = tree_move.verify_digest_map
    monkeypatch.setattr(
        tree_move,
        "verify_digest_map",
        lambda server, entry, reported: checked.extend(reported) or verify(server, entry, reported),
    )
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert _digests(server_b.root, (SESSION, *kids)) == before
    assert sorted(checked) == sorted(kids)
    block = result["subagents"]
    assert sorted(block["carried"]) == sorted(kids) and block["left"] == []
    assert sorted(block["unlisted"]) == sorted(kids[3:])
    notice = result["carry"]["subagents_notice"]
    assert "65 of these subagents aren't in the subagent list. They move too" in notice
    assert not any(kid in notice for kid in kids)  # the count, never 65 ids
    # The store is scanned a fixed number of times, not once per child.
    assert len(scans) <= 4, len(scans)
    assert max(records) < 200_000
    # An unlisted child opens by its id: nothing about the move refuses it on B.
    from local_operator.session.placement import handoff_guard_refusal
    from local_operator.session_lease import acquire_session_lease

    assert handoff_guard_refusal(Path(server_b.root), kids[-1]) == ""
    acquire_session_lease(_sessions(server_b) / kids[-1]).release()
    # No row was invented for it.
    landed = json.loads((_sessions(server_b) / SESSION / SUBAGENT_ROSTER_SIDECAR).read_text())
    assert len(landed["records"]) == 3


def test_a_roster_at_its_record_cap_still_moves_the_children_it_evicted(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    parent = _tree(server_a)
    _write_roster(parent, [f"gone{i:08d}" for i in range(256)])  # full, all long deleted
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert sorted(result["subagents"]["unlisted"]) == sorted(KIDS)
    assert all((_sessions(server_b) / kid).is_dir() for kid in KIDS)


def test_a_child_born_while_the_parent_was_retiring_is_caught(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    retire = mobility._retire_local_runtime  # noqa: SLF001

    def late(root: Any, sid: str, **kw: Any) -> Any:
        if sid == SESSION:
            _child(server_a, STRANGER)
        return retire(root, sid, **kw)

    monkeypatch.setattr(mobility, "_retire_local_runtime", late)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False and result["code"] == "tree_changed", result
    _untouched(server_a, server_b, (SESSION, *KIDS, STRANGER))


def test_an_unrelated_damaged_marker_blocks_nothing(pair: Devices) -> None:  # noqa: F811
    server_a = pair[0]
    _tree(server_a)
    (_owned_session(server_a, STRANGER) / "origin.json").write_text("{")
    assert len(tree_move.read_tree(server_a.root, SESSION).members) == 4


# ----------------------------------------------------------- B2: nobody else's is taken


def test_a_roster_cannot_pull_in_a_users_own_conversation(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    parent = _tree(server_a)
    _owned_session(server_a, STRANGER)  # no origin.json: the user opened it
    _write_roster(parent, [*KIDS, STRANGER])
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert (_sessions(server_a) / STRANGER).is_dir()
    assert not (_sessions(server_b) / STRANGER).exists()
    assert {"session_id": STRANGER, "reason": "unproven"} in result["subagents"]["left"]
    assert STRANGER in result["carry"]["subagents_notice"]


def test_a_nested_child_listed_by_the_root_is_an_ordinary_member(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The root's roster lists nested subagents, while their own record names the lead."""
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    nested = _owned_session(server_a, STRANGER)
    mark_session_origin(nested, ORIGIN_SUBAGENT, parent=KIDS[0])
    _write_roster(_sessions(server_a) / SESSION, [*KIDS, STRANGER])
    tree = tree_move.read_tree(Path(server_a.root), SESSION)
    assert tree.members == [SESSION, *KIDS, STRANGER] and tree.unlisted == [] == tree.unproven
    assert _offload(pair, monkeypatch)["ok"] is True
    assert (_sessions(server_b) / STRANGER).is_dir()


def test_another_parents_child_in_the_roster_refuses_by_name(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    parent = _tree(server_a)
    other = _owned_session(server_a, STRANGER)
    _owned_session(server_a, "eeee00000005")  # a real conversation outside this tree
    mark_session_origin(other, ORIGIN_SUBAGENT, parent="eeee00000005")
    _write_roster(parent, [*KIDS, STRANGER])
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False and result["code"] == "parent_conflict", result
    assert STRANGER in result["message"]
    _untouched(server_a, server_b, (SESSION, *KIDS, STRANGER))


def test_both_records_are_combined_and_a_disagreement_refuses(
    pair: Devices,  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    root = Path(server_a.root)
    # Registry only (its marker was lost): still a child.
    _owned_session(server_a, STRANGER)
    record_lineage(STRANGER, origin=ORIGIN_SUBAGENT, parent=SESSION, state_root=root)
    assert STRANGER in tree_move.read_tree(root, SESSION).members
    # It now says it is a conversation of its own: named as staying, not taken.
    mark_session_origin(_sessions(server_a) / STRANGER, ORIGIN_FORK)
    tree = tree_move.read_tree(root, SESSION)
    assert STRANGER not in tree.members and tree.unproven == [STRANGER]
    # The two name different parents, and one is a real conversation outside the tree.
    _owned_session(server_a, "eeee00000005")
    mark_session_origin(_sessions(server_a) / KIDS[1], ORIGIN_SUBAGENT, parent="eeee00000005")
    with pytest.raises(tree_move.TreeRefused) as refused:
        tree_move.read_tree(root, SESSION)
    assert refused.value.code == "parent_conflict" and KIDS[1] in refused.value.sentence


def test_an_unreadable_registry_is_not_an_empty_one(pair: Devices) -> None:  # noqa: F811
    root = Path(pair[0].root)
    _tree(pair[0])
    path = lineage_path(root)
    path.unlink()
    path.mkdir()
    with pytest.raises(tree_move.TreeRefused) as refused:
        tree_move.read_tree(root, SESSION)
    assert refused.value.code == "records_unreadable"
    assert str(path) in refused.value.sentence and "Make sure lop can read it" in str(refused.value)


@pytest.mark.parametrize("bad", [b'{"child": "aaaa0000', b"\xff\xfe", b"", b'{"child": "x"}'])
def test_a_damaged_registry_line_is_named_and_deleting_it_unblocks_the_move(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, bad: bytes  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    path = lineage_path(server_a.root)
    first, *rest = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(first + bad + b"\n" + b"".join(rest))
    refused = _offload(pair, monkeypatch)
    assert refused["code"] == "records_unreadable", refused
    assert f"Line 2 of {path} is damaged" in refused["message"]
    # Exactly the advice in the sentence.
    path.write_bytes(first + b"".join(rest))
    assert _offload(pair, monkeypatch)["ok"] is True


def test_the_destination_rolls_back_a_child_whose_marker_names_nobody_here(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A source without the rule (buggy or hostile) offers an unrelated session."""
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    _owned_session(server_a, STRANGER)
    honest = tree_move.read_tree

    def lying(root: Any, sid: str) -> tree_move.Tree:
        tree = honest(root, sid)
        return tree_move.Tree(
            [*tree.members, STRANGER], [], [], {**tree.lineage, STRANGER: [SESSION]}
        )

    monkeypatch.setattr(tree_move, "read_tree", lying)
    monkeypatch.setattr(tree_move, "_repair_marker", lambda root, child: None)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False, result
    _untouched(server_a, server_b, (SESSION, *KIDS, STRANGER))


def test_a_second_hop_carries_the_tree_without_a_registry_there(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The child known only to A's registry must still be a child when B hands it on."""
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    _owned_session(server_a, STRANGER)
    record_lineage(STRANGER, origin=ORIGIN_SUBAGENT, parent=SESSION, state_root=server_a.root)
    assert _offload(pair, monkeypatch)["ok"] is True
    assert not lineage_path(server_b.root).exists()  # never written from wire data
    tree = tree_move.read_tree(Path(server_b.root), SESSION)
    assert sorted(tree.members) == sorted([SESSION, *KIDS, STRANGER])


# ------------------------------------------------------------- M1: never under a writer


def test_a_child_opened_during_the_commit_is_never_deleted(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    digests = _source_digests(server_a.root, ids)
    victim = _sessions(server_a) / KIDS[1]
    holders: list[subprocess.Popen[str]] = []
    verify = tree_move.verify_digest_map

    def opened_after_the_check(*args: Any) -> Any:
        verdict = verify(*args)
        script = (
            "import sys;from pathlib import Path;"
            "from local_operator.session_lease import acquire_session_lease as take;"
            "d=Path(sys.argv[1]);take(d);"
            "open(d/'transcript.jsonl','a').write('{\"id\":\"late\"}\\n');"
            "print('held',flush=True);sys.stdin.read()"
        )
        holder = subprocess.Popen(
            [sys.executable, "-c", script, str(victim)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        holders.append(holder)
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        return verdict

    monkeypatch.setattr(tree_move, "verify_digest_map", opened_after_the_check)
    try:
        result = _commit(server_a, link, digests)
        assert result["result"] == "refused" and result["code"] == "busy", result
        assert KIDS[1] in result["message"]
        assert "late" in (victim / "transcript.jsonl").read_text()
        assert all((_sessions(server_a) / sid).is_dir() for sid in ids)
        assert read_handoff_journal(server_a.root) == {}
        # The claims taken before the held one were given back.
        assert not (_sessions(server_a) / KIDS[0] / ".execution-lease").exists()
    finally:
        for holder in holders:
            holder.communicate("")


def test_an_opener_already_past_the_guard_cannot_take_a_child_being_removed(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Every re-check has passed; only a HELD claim still stops this opener."""
    from local_operator.session import cleanup
    from local_operator.session_lease import (
        SessionLeaseHeldError,
        acquire_session_lease,
    )

    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    digests = _source_digests(server_a.root, ids)
    hand_off = cleanup.hand_off_session_dir
    refused: list[str] = []

    def opener_arrives_first(target: Path, **kw: Any) -> Any:
        if Path(target).name in KIDS:
            with pytest.raises(SessionLeaseHeldError):
                acquire_session_lease(Path(target))
            refused.append(Path(target).name)
            # Holding the lease, the relay has added nothing to the conversation.
            kid = Path(target).name
            assert _source_digests(server_a.root, [kid])[kid] == digests[kid]
        return hand_off(target, **kw)

    monkeypatch.setattr(cleanup, "hand_off_session_dir", opener_arrives_first)
    result = _commit(server_a, link, digests)
    assert result["result"] == "committed", result
    assert sorted(refused) == sorted(KIDS)
    assert not any((_sessions(server_a) / kid).exists() for kid in KIDS)


def test_a_child_that_changed_and_closed_after_the_check_refuses(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    digests = _source_digests(server_a.root, ids)
    verify = tree_move.verify_digest_map

    def then_written(*args: Any) -> Any:
        verdict = verify(*args)
        with open(_sessions(server_a) / KIDS[2] / "transcript.jsonl", "a") as handle:
            handle.write('{"id":"late"}\n')
        return verdict

    monkeypatch.setattr(tree_move, "verify_digest_map", then_written)
    assert _commit(server_a, link, digests)["result"] == "refused"
    assert all((_sessions(server_a) / sid).is_dir() for sid in ids)


# ------------------------------------------------------- M2 / m4: nobody is left locked


@pytest.mark.parametrize("report_lost", [False, True])
def test_a_failure_before_ready_frees_both_devices(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, report_lost: bool  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    write = tree_move.write_roster
    ask = mobility.LinkTransport.ask

    def full_disk(*_a: Any, **_k: Any) -> None:
        raise OSError(28, "No space left on device")

    def lossy(self: Any, frame: dict[str, Any], **kw: Any) -> Any:
        if report_lost and frame.get("phase") == "rollback":
            raise mobility.Moved("unreachable", "lost")
        return ask(self, frame, **kw)

    monkeypatch.setattr(tree_move, "write_roster", full_disk)
    monkeypatch.setattr(mobility.LinkTransport, "ask", lossy)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False, result
    assert _staged(server_b) == [] and read_handoff_journal(server_b.root) == {}
    monkeypatch.setattr(mobility.LinkTransport, "ask", ask)
    if report_lost:
        # The link may have stayed up, so nothing but the next tick can tell A.
        mobility.rollback_tick_step(server_b, server_a.identity.device_id)
    assert mobility.progress_for(server_b).owed_rollbacks(server_a.identity.device_id) == []
    _untouched(server_a, server_b, (SESSION, *KIDS))
    # No relay restart: the same move now works.
    monkeypatch.setattr(tree_move, "write_roster", write)
    assert _offload_again(server_a, server_b, monkeypatch)["ok"] is True


def _offload_again(server_a: Any, server_b: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    from tests.unit.network.test_mobility import _move

    return _move(server_a, SESSION, to=server_b.identity.device_id, monkeypatch=monkeypatch)


def test_the_retry_is_really_scheduled(pair: Devices) -> None:  # noqa: F811
    from local_operator.network import definitions

    assert mobility.rollback_tick_step in definitions._tick_steps()  # noqa: SLF001


@pytest.mark.parametrize("pending", [False, True])
def test_staged_children_go_once_the_owner_says_it_kept_them(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, pending: bool  # noqa: F811
) -> None:
    server_b = pair[1]
    staging = Path(server_b.root) / "network" / "staging"
    for sid in (SESSION, *KIDS):
        (staging / sid).mkdir(parents=True)
        (staging / sid / "ready.json").write_text("{}")
    (staging / SESSION / "ready.json").write_text(
        json.dumps({"members": {kid: "sha256:x" for kid in KIDS}})
    )
    answer = {"result": "state", "pending": {"phase": "prepared"} if pending else None}
    monkeypatch.setattr(server_b, "_ensure_link", lambda owner: object())
    monkeypatch.setattr(mobility.LinkTransport, "ask", lambda self, frame, **kw: answer)
    mobility._reconcile_destination(  # noqa: SLF001
        Path(server_b.root), SESSION, {"from_device": "d_owner"}, server=server_b
    )
    assert _staged(server_b) == (sorted([SESSION, *KIDS]) if pending else [SESSION])


# ------------------------------------------------------------- M3: one child, one job


def test_a_resumed_child_continues_its_old_job(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    roster_path = _tree(server_a) / SUBAGENT_ROSTER_SIDECAR
    doc = json.loads(roster_path.read_text())
    for job, record in zip(doc["jobs"], doc["records"]):
        job["logical_id"] = record["session_dir"]  # what the session writes
    roster_path.write_text(json.dumps(doc))
    assert _offload(pair, monkeypatch)["ok"] is True
    landed = json.loads((_sessions(server_b) / SESSION / SUBAGENT_ROSTER_SIDECAR).read_text())
    folder = str(_sessions(server_b) / KIDS[0])
    old = next(job for job in landed["jobs"] if job["id"] == "j0")
    assert old["logical_id"] == folder
    jobs = AsyncJobManager()
    jobs.restore([_job("j0", old["logical_id"], "completed")])
    jobs._jobs["new"] = _job("new", None, "running")  # noqa: SLF001
    jobs.bind_logical_identity("new", folder)  # what ``comms.attach`` does on resume
    assert [row for row in jobs._jobs if row != "new"] == []  # noqa: SLF001
    assert "j0" in jobs._jobs["new"].attempt_aliases  # noqa: SLF001


def _job(job_id: str, logical_id: str | None, status: str) -> AsyncJob:
    return AsyncJob(
        id=job_id,
        type="task",
        label="lane",
        status=cast(Any, status),
        logical_id=logical_id,
        start_time=1.0,
    )


# ------------------------------------------------------------- M4 / m1: said out loud


def test_a_queued_move_names_who_stays_before_and_after(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    (_sessions(server_a) / KIDS[1] / "transcript.jsonl").unlink()
    monkeypatch.setattr(
        mobility,
        "_retire_local_runtime",
        lambda root, sid, **_k: {"result": "busy", "sentence": "a turn is running"},
    )
    monkeypatch.setattr(move_queue, "start_driver", lambda server, sid: True)
    _link, answer = _prepare(pair, monkeypatch, queue=True, request_id="r-tree")
    assert answer["result"] == "queued", answer
    queue = answer["queue"]
    assert KIDS[1] in queue["subagents_notice"] and "transcript" in queue["subagents_notice"]
    assert queue["subagents"]["left"] == [{"session_id": KIDS[1], "reason": "missing_transcript"}]
    receipt = mobility._queued_receipt(  # noqa: SLF001
        SESSION, queue=queue, from_block=cast(Any, {}), to_block=cast(Any, {}), keep=False
    )
    assert KIDS[1] in cast(Any, receipt)["carry"]["subagents_notice"]
    # The destination's final word replaces the promise, even on a finished record.
    move_queue.note_committed(server_a.root, SESSION)
    move_queue.note_subagents(server_a.root, SESSION, "final", {"carried": [], "left": []})
    record = move_queue.read_record(server_a.root, SESSION)
    assert record is not None and record["phase"] == "resumed"
    shown = move_queue.payload(record)
    assert shown is not None and shown["subagents_notice"] == "final"


# ------------------------------------------------- m2 / m3: recovery and commit guards


def test_a_child_whose_rename_fails_in_recovery_is_still_finished_later(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from local_operator.session import cleanup

    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    hand_off = cleanup.hand_off_session_dir

    def sticky(target: Path, **kw: Any) -> Any:
        if Path(target).name == KIDS[0]:
            return cleanup.HandOffOutcome(False, "busy")
        return hand_off(target, **kw)

    monkeypatch.setattr(cleanup, "hand_off_session_dir", sticky)
    assert _commit(server_a, link, _source_digests(server_a.root, ids))["result"] == "committed"
    entry = read_handoff_journal(server_a.root)[KIDS[0]]
    # A reconcile that fails the same way keeps the entry ...
    from local_operator.network.projection import forget_tombstone

    forget_tombstone(KIDS[0], config_dir=server_a.root)
    tree_move.resolve_member_entry(Path(server_a.root), KIDS[0], entry)
    assert KIDS[0] in read_handoff_journal(server_a.root)
    # ... so the next one, once it can, removes the folder.
    monkeypatch.setattr(cleanup, "hand_off_session_dir", hand_off)
    mobility.reconcile(Path(server_a.root), only=KIDS[0])
    assert not (_sessions(server_a) / KIDS[0]).exists()


def test_a_child_that_changed_owner_before_the_commit_refuses(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    digests = _source_digests(server_a.root, ids)
    owned = mobility._owned_here  # noqa: SLF001
    monkeypatch.setattr(
        mobility, "_owned_here", lambda server, sid: sid != KIDS[1] and owned(server, sid)
    )
    result = _commit(server_a, link, digests)
    assert result["result"] == "refused" and result["code"] == "not_owner", result
    assert all((_sessions(server_a) / sid).is_dir() for sid in ids)


def test_a_failed_parent_hand_off_releases_every_child(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from local_operator.session import cleanup

    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    monkeypatch.setattr(
        cleanup, "hand_off_session_dir", lambda *a, **k: cleanup.HandOffOutcome(False, "refused")
    )
    result = _commit(server_a, link, _source_digests(server_a.root, ids))
    assert result["result"] == "refused", result
    assert read_handoff_journal(server_a.root) == {}
    assert not list(_sessions(server_a).glob("*/.execution-lease"))


def test_an_interrupt_while_claiming_releases_every_child(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    digests = _source_digests(server_a.root, ids)
    claim, plan_id = tree_move.claim_members, tree_move._plan_id  # noqa: SLF001
    held: list[int] = []

    def interrupted(root: Path, child: str) -> str:
        if child == KIDS[1]:
            held.append(len(list(_sessions(server_a).glob("*/.execution-lease"))))
            raise KeyboardInterrupt
        return plan_id(root, child)

    def claiming(*args: Any) -> str:
        monkeypatch.setattr(tree_move, "_plan_id", interrupted)
        return claim(*args)

    monkeypatch.setattr(tree_move, "claim_members", claiming)
    with pytest.raises(KeyboardInterrupt):
        _commit(server_a, link, digests)
    assert held == [2]  # the first child's lease, and the interrupted one's own
    assert not list(_sessions(server_a).glob("*/.execution-lease"))
    assert all((_sessions(server_a) / sid).is_dir() for sid in ids)


@pytest.mark.parametrize("committed", [False, True])
def test_one_failed_release_neither_holds_the_others_nor_changes_the_answer(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, committed: bool  # noqa: F811
) -> None:
    from local_operator.session import cleanup
    from local_operator.session_lease import SessionLease

    server_a = pair[0]
    _tree(server_a)
    link, answer = _prepare(pair, monkeypatch)
    ids = [row["session_id"] for row in answer[tree_move.MEMBERS_KEY]]
    release = SessionLease.release
    asked: list[str] = []

    def first_fails(self: SessionLease) -> None:
        asked.append(self.session_dir.name)
        if self.session_dir.name == KIDS[0]:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "damaged pid mirror")
        release(self)

    monkeypatch.setattr(SessionLease, "release", first_fails)
    if not committed:
        monkeypatch.setattr(
            cleanup,
            "hand_off_session_dir",
            lambda *a, **k: cleanup.HandOffOutcome(False, "refused"),
        )
    result = _commit(server_a, link, _source_digests(server_a.root, ids))
    assert result["result"] == ("committed" if committed else "refused"), result
    assert asked == sorted(KIDS)  # each once, the failing one first
    left = [path.parent.name for path in _sessions(server_a).glob("*/.execution-lease")]
    assert left == ([] if committed else [KIDS[0]])


def test_the_parents_team_verdict_is_a_ceiling_on_its_children(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A parent that arrives without managed work cannot leave its children with it."""
    from local_operator.network import move_team

    _tree(pair[0])
    marked: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        move_team,
        "mark_arrival_detached",
        lambda staging, team: marked.append((staging.name, team)),
    )
    verdict = {"name": "crew", "rebind": True}
    stage = tree_move.stage_members
    monkeypatch.setattr(
        tree_move,
        "stage_members",
        lambda *args, **context: stage(*args, **{**context, "parent_team": verdict}),
    )
    assert _offload(pair, monkeypatch)["ok"] is True
    for kid in KIDS:
        assert (kid, verdict) in marked, marked


def test_a_malformed_roster_from_a_peer_is_a_rollback_not_a_lock(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _tree(server_a)
    honest = tree_move.source_roster

    def malformed(parent_dir: Path, travelling: list[str]) -> Any:
        roster = honest(parent_dir, travelling)
        if roster:
            roster["records"][0]["attempt_aliases"] = 5
        return roster

    monkeypatch.setattr(tree_move, "source_roster", malformed)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False, result
    _untouched(server_a, server_b, (SESSION, *KIDS))
