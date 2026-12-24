"""The DESTINATION half of a tree move (``network/tree_move.py``): stage, verify, promote.

Real relays, a real link and the real ``net_sync`` copy for every member: only the
SOURCE's tree-specific answer is injected (its ``prepare`` gains ``members`` and the
filtered roster), because the source half lands on its own branch. Everything the
destination does with that answer — validate ids, stage each child under its own
contained dir, digest the bytes it holds, stamp with the parent's ceiling, promote the
children before the parent, rewrite the roster, and sweep everything on failure — runs
for real against B's store.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.network import mobility, sync, tree_move
from local_operator.resume import (
    ORIGIN_FORK,
    ORIGIN_SUBAGENT,
    mark_session_origin,
    session_origin,
)
from local_operator.session.placement import (
    MeshStamp,
    SessionPlacement,
    read_handoff_journal,
    read_stamp,
    write_stamp,
)
from local_operator.session.roster_sidecar import SUBAGENT_ROSTER_SIDECAR
from tests.unit.network.test_mobility import (  # noqa: F401 — fixtures reach for these
    Devices,
    _owned_session,
    pair,
    transfer_only_pair,
)
from tests.unit.network.test_relay_e2e import _pair_settled, devices  # noqa: F401

PARENT = "7a1c0de5e55e"
KIDS = ("c0ffee000001", "c0ffee000002", "c0ffee000003")  # the third is a grandchild
NOT_CARRIED = "c0ffee0000ff"  # in the source's roster, not offered (left on the source)
BIG = 6 * 1024 * 1024  # a "large scratchpad": several fetch chunks


def _child(server: Any, child_id: str, *, unattended: bool = False, scratch: int = 0) -> Path:
    directory = _owned_session(server, child_id)
    mark_session_origin(directory, ORIGIN_SUBAGENT, parent=PARENT)
    if unattended:
        write_stamp(
            server.root,
            MeshStamp(
                session_id=child_id,
                network_id="n_test",
                home_device=server.identity.device_id,
                placement=SessionPlacement(
                    mode="local", home_device=server.identity.device_id, stamp_revision=1
                ),
                unattended=True,
            ),
        )
    if scratch:
        pad = directory / "scratchpad"
        pad.mkdir()
        (pad / "big.bin").write_bytes(bytes(range(256)) * (scratch // 256))
    return directory


def _roster(source_root: Path, ids: list[str]) -> dict[str, Any]:
    """A source roster: absolute SOURCE paths, a jobless record, a non-carried child."""
    records: list[dict[str, Any]] = [
        {"job_id": f"j{index}", "session_dir": str(source_root / "sessions" / cid), "label": cid}
        for index, cid in enumerate(ids)
    ]
    records.append({"job_id": "jnone", "session_dir": None, "outcome": "failed"})
    return {
        "version": 1,
        "generation": 7,
        "jobs": [{"id": row["job_id"], "status": "completed"} for row in records],
        "records": records,
        "accounting": [{"job_id": "j0", "cost": 1}],
    }


class _TreeSource:
    """The real link to A, with the source's tree answer injected into ``prepare``."""

    def __init__(
        self, server_b: Any, owner: str, members: list[Any], roster: dict[str, Any]
    ) -> None:
        link = server_b._ensure_link(owner)  # noqa: SLF001 — the one dial seam
        assert link is not None
        self.real = mobility.LinkTransport(server_b, link, PARENT)
        self.link = self.real.link
        self.members = members
        self.roster = roster
        self.frames: list[dict[str, Any]] = []

    def ask(self, frame: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        self.frames.append(frame)
        reply = self.real.ask(frame) if timeout is None else self.real.ask(frame, timeout=timeout)
        if frame.get("op") == "net_session_move" and frame.get("phase") == "prepare":
            plan = str((reply.get("manifest") or {}).get("plan_id") or "")
            reply = dict(reply)
            rows = [dict(row) for row in self.members]
            if rows and rows[0].get("session_id") == PARENT:
                rows[0]["plan_id"] = plan
            reply[tree_move.MEMBERS_KEY] = rows
            reply[tree_move.ROSTER_KEY] = self.roster
        return reply

    def phase(self, name: str) -> list[dict[str, Any]]:
        return [f for f in self.frames if f.get("phase") == name]


def _setup(pair_: Devices, monkeypatch: pytest.MonkeyPatch, *, scratch: int = BIG) -> Any:
    server_a, server_b, _host, _port = pair_
    _pair_settled(pair_, monkeypatch, role="admin", settings=server_b.settings)
    _owned_session(server_a, PARENT)
    _child(server_a, KIDS[0])
    _child(server_a, KIDS[1], scratch=scratch)
    _child(server_a, KIDS[2], unattended=True)
    # ``_TreeSource`` injects the tree fields itself, so the real source prepares a plain
    # parent here (it would otherwise find these children and offer its own rows).
    monkeypatch.setattr(tree_move, "read_tree", lambda root, sid: tree_move.Tree([sid], [], []))
    return server_a, server_b


def _members(ids: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    return [{"session_id": PARENT, "plan_id": ""}] + [
        {"session_id": cid, "plan_id": f"plan-{cid}", "team": None, "lineage": [PARENT]}
        for cid in ids
    ]


def _pull(server_a: Any, server_b: Any, source: _TreeSource, *, unattended: bool = False):
    return mobility._destination_move(  # noqa: SLF001 — the pull route under test
        server_b,
        PARENT,
        transport=cast(Any, source),
        keep=False,
        wait_s=0.0,
        owner_device=server_a.identity.device_id,
        owner_name="device-a",
        unattended=unattended,
    )


def _staged_names(root: Path) -> list[str]:
    staging = root / "network" / "staging"
    return sorted(p.name for p in staging.iterdir()) if staging.is_dir() else []


# ---------------------------------------------------------------------------- happy path


def test_three_children_stage_digest_and_promote_before_the_parent(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_a, server_b = _setup(transfer_only_pair, monkeypatch)
    roster = _roster(server_a.root, [*KIDS, NOT_CARRIED])
    source = _TreeSource(server_b, server_a.identity.device_id, _members(KIDS), roster)
    # The source's own digests, taken BEFORE its commit: the ready frame must carry
    # digests of B's staged bytes that equal these (same function, both ends).
    expected = {
        cid: sync.copy_content_digest(
            server_a.root / "sessions" / cid, cid, server_a.root / "attachments"
        )
        for cid in KIDS
    }
    order: list[str] = []
    real_promote = mobility._promote  # noqa: SLF001

    def recording(server: Any, staging: Path, target_id: str) -> Any:
        order.append(target_id)
        return real_promote(server, staging, target_id)

    monkeypatch.setattr(mobility, "_promote", recording)

    result, refusal, new_id = _pull(server_a, server_b, source)

    assert refusal is None, refusal
    assert result is not None and result["ok"] is True and new_id == PARENT
    assert order == [*KIDS, PARENT], "children must land before the parent"
    ready = source.phase("ready")
    assert len(ready) == 1
    digests = ready[0][tree_move.DIGESTS_KEY]
    assert set(digests) == {PARENT, *KIDS}
    assert {cid: digests[cid] for cid in KIDS} == expected
    assert ready[0][tree_move.LEFT_KEY] == []
    sessions = server_b.root / "sessions"
    for cid in KIDS:
        assert (sessions / cid / "transcript.jsonl").is_file()
        assert not (sessions / cid / "ready.json").exists()
        # The child stays a delegated run: only the parent becomes the user's fork.
        assert session_origin(sessions / cid) == ORIGIN_SUBAGENT
        stamp = read_stamp(server_b.root, cid)
        assert stamp is not None and stamp.home_device == server_b.identity.device_id
    assert session_origin(sessions / PARENT) == ORIGIN_FORK
    assert (sessions / KIDS[1] / "scratchpad" / "big.bin").stat().st_size == BIG
    # The roster names only carried children, each at THIS store's path.
    carried = json.loads((sessions / PARENT / SUBAGENT_ROSTER_SIDECAR).read_text("utf-8"))
    assert [r["session_dir"] for r in carried["records"]] == [str(sessions / c) for c in KIDS]
    assert [j["id"] for j in carried["jobs"]] == ["j0", "j1", "j2"]
    assert carried["generation"] == 7 and carried["accounting"] == roster["accounting"]
    assert result.get("subagents", {}) == {"carried": list(KIDS), "left": [], "unlisted": []}
    # Nothing left in flight on the destination.
    assert _staged_names(server_b.root) == []
    assert read_handoff_journal(server_b.root) == {}


def test_a_childs_authority_never_exceeds_the_parents(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KIDS[2] is ``unattended`` on the source; the parent arrives without it."""
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=0)
    source = _TreeSource(
        server_b, server_a.identity.device_id, _members(KIDS), _roster(server_a.root, list(KIDS))
    )

    result, refusal, _ = _pull(server_a, server_b, source, unattended=False)

    assert refusal is None, refusal
    assert result is not None
    for cid in (PARENT, *KIDS):
        stamp = read_stamp(server_b.root, cid)
        assert stamp is not None and stamp.unattended is False, cid


def test_a_child_id_that_exists_here_is_left_behind_not_a_failure(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=0)
    occupied = server_b.root / "sessions" / KIDS[1]
    occupied.mkdir(parents=True)
    (occupied / "transcript.jsonl").write_text('{"id": "mine"}\n', "utf-8")
    source = _TreeSource(
        server_b, server_a.identity.device_id, _members(KIDS), _roster(server_a.root, list(KIDS))
    )

    result, refusal, _ = _pull(server_a, server_b, source)

    assert refusal is None, refusal
    assert result is not None
    ready = source.phase("ready")[0]
    assert ready[tree_move.LEFT_KEY] == [
        {"session_id": KIDS[1], "reason": tree_move.REASON_ID_EXISTS}
    ]
    assert set(ready[tree_move.DIGESTS_KEY]) == {PARENT, KIDS[0], KIDS[2]}
    assert (occupied / "transcript.jsonl").read_text("utf-8") == '{"id": "mine"}\n'
    roster = json.loads(
        (server_b.root / "sessions" / PARENT / SUBAGENT_ROSTER_SIDECAR).read_text("utf-8")
    )
    assert KIDS[1] not in json.dumps(roster["records"])
    assert result.get("subagents", {}).get("left") == ready[tree_move.LEFT_KEY]


# ------------------------------------------------------------------------------ failures


@pytest.mark.parametrize("bad_id", ["../x", "/abs/olute", "a" * 300, PARENT])
def test_a_malicious_member_id_refuses_before_anything_lands(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    bad_id: str,
) -> None:
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=0)
    source = _TreeSource(
        server_b,
        server_a.identity.device_id,
        _members([KIDS[0], bad_id]),
        _roster(server_a.root, [KIDS[0]]),
    )

    result, refusal, _ = _pull(server_a, server_b, source)

    assert result is None
    assert refusal is not None and refusal["code"] == "bad_request", refusal
    assert source.phase("ready") == []
    assert source.phase("rollback"), "the source must be told so its journal does not park"
    assert _staged_names(server_b.root) == []
    assert not (server_b.root / "sessions" / PARENT).exists()
    assert not (server_b.root / "x").exists() and not Path("/abs/olute").exists()
    assert (server_a.root / "sessions" / PARENT / "transcript.jsonl").is_file()


def test_a_failure_after_two_of_three_children_sweeps_every_staging_dir(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=0)
    source = _TreeSource(
        server_b, server_a.identity.device_id, _members(KIDS), _roster(server_a.root, list(KIDS))
    )
    real_sync_from = sync.sync_from
    seen: list[str] = []

    def dies_on_the_third(root: Path, session_id: str, **kwargs: Any) -> dict[str, Any]:
        if session_id == KIDS[2]:
            # Partial bytes, then the failure: the sweep must take these too.
            kwargs["into"].mkdir(parents=True, exist_ok=True)
            (kwargs["into"] / "transcript.jsonl").write_text("{}\n", "utf-8")
            seen.append(", ".join(_staged_names(server_b.root)))
            raise sync.SyncRefused("stale_plan", "injected after child 2 of 3")
        return real_sync_from(root, session_id, **kwargs)

    monkeypatch.setattr(sync, "sync_from", dies_on_the_third)

    result, refusal, _ = _pull(server_a, server_b, source)

    assert result is None
    assert refusal is not None and refusal["code"] == "stale_plan", refusal
    # Children 1 and 2 (and the parent) WERE staged when the failure hit...
    assert seen == [", ".join(sorted([PARENT, *KIDS]))]
    # ...and none of it survives, nor any handoff entry.
    assert _staged_names(server_b.root) == []
    assert read_handoff_journal(server_b.root) == {}
    assert not (server_b.root / "sessions" / PARENT).exists()
    assert not any((server_b.root / "sessions" / cid).exists() for cid in KIDS)
    rollback = source.phase("rollback")
    assert rollback and rollback[0]["code"] == "stale_plan"
    # The source keeps everything and its journal does not park on this move.
    assert all((server_a.root / "sessions" / c).is_dir() for c in (PARENT, *KIDS))
    assert PARENT not in read_handoff_journal(server_a.root)


def test_a_damaged_child_after_commit_refuses_and_keeps_every_copy(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the owner's commit nothing may be swept: verification refuses, bytes stay."""
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=0)
    source = _TreeSource(
        server_b, server_a.identity.device_id, _members(KIDS), _roster(server_a.root, list(KIDS))
    )
    real_ask = source.ask

    def corrupt_after_ready(frame: dict[str, Any], **kw: Any) -> dict[str, Any]:
        reply = real_ask(frame, **kw)
        if frame.get("phase") == "ready":
            path = sync.staging_dir(server_b.root, KIDS[1]) / "transcript.jsonl"
            path.write_text(path.read_text("utf-8") + '{"id": "tampered"}\n', "utf-8")
        return reply

    monkeypatch.setattr(source, "ask", corrupt_after_ready)

    result, refusal, _ = _pull(server_a, server_b, source)

    assert result is None
    assert refusal is not None and refusal["code"] == "digest_mismatch", refusal
    assert KIDS[1] in refusal["message"]
    # No child and no parent promoted; every staged copy is kept.
    assert not any((server_b.root / "sessions" / c).exists() for c in (PARENT, *KIDS))
    assert set(_staged_names(server_b.root)) == {PARENT, *KIDS}


# --------------------------------------------------------------------------- recovery


def test_recovery_from_the_tombstone_promotes_children_first(
    transfer_only_pair: Devices,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The crash window: ready answered, nothing promoted. The tombstone finishes the tree."""
    server_a, server_b = _setup(transfer_only_pair, monkeypatch, scratch=0)
    source = _TreeSource(
        server_b, server_a.identity.device_id, _members(KIDS), _roster(server_a.root, list(KIDS))
    )
    real_verify = mobility._verify_staging  # noqa: SLF001
    crashed: list[bool] = []

    def crash_once(*args: Any, **kwargs: Any) -> Any:
        if not crashed:
            crashed.append(True)
            raise RuntimeError("relay died after the commit")
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(mobility, "_verify_staging", crash_once)
    with pytest.raises(RuntimeError):
        _pull(server_a, server_b, source)
    assert set(_staged_names(server_b.root)) == {PARENT, *KIDS}
    order: list[str] = []
    real_promote = mobility._promote  # noqa: SLF001

    def recording(server: Any, staging: Path, target_id: str) -> Any:
        order.append(target_id)
        return real_promote(server, staging, target_id)

    monkeypatch.setattr(mobility, "_promote", recording)
    monkeypatch.setattr(mobility, "_owner_still_lists", lambda *a, **k: False)

    result, refusal, _ = mobility._finish_from_tombstone(  # noqa: SLF001
        server_b, PARENT, owner_device=server_a.identity.device_id
    )

    assert refusal is None, refusal
    assert result is not None
    assert order == [*KIDS, PARENT]
    assert _staged_names(server_b.root) == []
    assert all(
        (server_b.root / "sessions" / c / "transcript.jsonl").is_file() for c in (PARENT, *KIDS)
    )
    assert not set(read_handoff_journal(server_b.root)) & set(KIDS)


# ------------------------------------------------------------------------- pure helpers


def test_filter_roster_keeps_only_carried_children_at_this_store(tmp_path: Path) -> None:
    roster = _roster(Path("C:\\Users\\x\\.config\\local-operator"), ["aa", "bb"])
    roster["records"][0]["session_dir"] = "C:\\Users\\x\\sessions\\aa"
    roster["records"][0]["attempt_aliases"] = ["jold"]
    roster["jobs"].append({"id": "jold", "status": "completed"})
    roster["records"].append({"job_id": "evil", "session_dir": "/x/sessions/.."})

    out = tree_move.filter_roster(roster, ["aa"], tmp_path / "sessions")

    assert out is not None
    assert out["records"] == [
        {
            "job_id": "j0",
            "session_dir": str(tmp_path / "sessions" / "aa"),
            "label": "aa",
            "attempt_aliases": ["jold"],
        }
    ]
    assert [job["id"] for job in out["jobs"]] == ["j0", "jold"]
    assert tree_move.filter_roster(out, ["aa"], tmp_path / "sessions") == out  # idempotent
    assert tree_move.filter_roster(roster, [], tmp_path / "sessions") is None
    assert tree_move.filter_roster(None, ["aa"], tmp_path) is None


def test_the_roster_is_outside_the_content_digest(tmp_path: Path) -> None:
    """Writing the roster into staging must not move the digest the source committed on."""
    directory = tmp_path / "sessions" / "aa"
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text('{"id": "e0"}\n', "utf-8")
    before = sync.copy_content_digest(directory, "aa", tmp_path / "attachments")
    tree_move.write_roster(directory, {"version": 1, "jobs": [], "records": [], "t": time.time()})
    assert (directory / SUBAGENT_ROSTER_SIDECAR).is_file()
    assert sync.copy_content_digest(directory, "aa", tmp_path / "attachments") == before
