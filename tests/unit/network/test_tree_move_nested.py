"""Nested subagents: relaunched by the root, outliving their lead, and moved on again.

A lead settles, retention removes it, the root relaunches what it started: all ordinary,
and none may make the conversation unmovable or leave a subagent behind unnamed.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.agent_profiles import load_seed
from local_operator.guardrails.provenance import lineage_path
from local_operator.harness import subagent as subagent_mod
from local_operator.network import audit as audit_mod
from local_operator.network import identity, tree_move
from local_operator.network.projection import read_tombstones
from local_operator.resume import ORIGIN_FORK, ORIGIN_SUBAGENT, mark_session_origin
from local_operator.session.placement import read_handoff_journal, read_stamp
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.harness.test_nested_hub import MODEL, NoStream
from tests.unit.network.test_mobility import (  # noqa: F401 — `devices` is a fixture
    SESSION,
    Devices,
    _move,
    _owned_session,
    devices,
)
from tests.unit.network.test_relay_e2e import _pair_settled, serve_shaped_relay
from tests.unit.network.test_tree_move_e2e import (  # noqa: F401 — `pair` is a fixture
    _offload,
    _write_roster,
    pair,
)

LEAD, MIDDLE, NESTED, STRANGER = "1ead00000001", "1ead00000002", "aced00000003", "bead00000004"


def _dir(server: Any, session_id: str) -> Path:
    return Path(server.root) / "sessions" / session_id


def _nest(server: Any, *chain: str, roster: tuple[str, ...] | None = None) -> None:
    """The root, then each id started by the one before it."""
    parent = _owned_session(server)
    above = SESSION
    for child in chain:
        mark_session_origin(_owned_session(server, child), ORIGIN_SUBAGENT, parent=above)
        above = child
    if roster is None or roster:
        _write_roster(parent, list(chain if roster is None else roster))


def _tree_ids(server: Any) -> set[str]:
    return set(tree_move.read_tree(Path(server.root), SESSION).members)


def _torn(server: Any) -> None:
    path = lineage_path(server.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write('{"child": "aaaa\n')


# ------------------------------------------------------------- N1: relaunched by the root


def test_a_nested_subagent_the_root_relaunched_still_moves(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Through ``_build_child_session``, which is where every launch and resume ends."""
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED)

    async def relaunch() -> None:
        root = Session(
            model=MODEL,
            stream_fn=NoStream(),
            tools=[],
            transcript=Transcript(_dir(server_a, SESSION)),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        root.subagent_comms.record_launch("job-n", "nested", agent_role="coder")
        child = await subagent_mod._build_child_session(  # noqa: SLF001
            label="nested",
            prompt="carry on",
            parent_session=root,
            model_spec=None,
            job_id="job-n",
            agent="coder",
            profile=load_seed("coder"),
            resume_dir=_dir(server_a, NESTED),
        )
        await child.dispose()
        await root.dispose()

    with monkeypatch.context() as patch:
        patch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
        asyncio.run(relaunch())
    marker = json.loads((_dir(server_a, NESTED) / "origin.json").read_text())
    assert marker["parent"] == SESSION  # the registry's first row still names the lead
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert _dir(server_b, NESTED).is_dir() and _dir(server_b, LEAD).is_dir()


# --------------------------------------------------------------- N2: the lead is gone


@pytest.mark.parametrize("rostered", [True, False])
def test_a_nested_subagent_outlives_the_lead_retention_removed(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, rostered: bool  # noqa: F811
) -> None:
    from local_operator.session import delegated_retention
    from tests.unit.session.test_delegated_retention import _provider

    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED, roster=(LEAD, NESTED) if rostered else ())
    if rostered:  # settled, as the harness records it: retention keeps an unsettled one
        path = _dir(server_a, SESSION) / "subagent-roster.v1.json"
        roster = json.loads(path.read_text())
        for record in roster["records"]:
            record["settled_at"] = time.time() - 40 * 86400
        path.write_text(json.dumps(roster))
    old = time.time() - 40 * 86400
    for path in [*_dir(server_a, LEAD).iterdir(), _dir(server_a, LEAD)]:
        os.utime(path, (old, old))
    delegated_retention.run_delegated_pass(Path(server_a.root), _provider())
    assert not _dir(server_a, LEAD).exists() and _dir(server_a, NESTED).is_dir()

    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    # The lead is a link, never a member: nothing anywhere speaks of it as moved.
    assert result["subagents"]["carried"] == [NESTED] and result["subagents"]["left"] == []
    assert result["subagents"]["unlisted"] == ([] if rostered else [NESTED])
    assert _dir(server_b, NESTED).is_dir() and not _dir(server_b, LEAD).exists()
    assert LEAD not in read_tombstones(config_dir=server_a.root)
    assert read_handoff_journal(server_a.root) == {} == read_handoff_journal(server_b.root)


def test_a_chain_of_three_with_the_middle_one_gone(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, MIDDLE, NESTED)
    shutil.rmtree(_dir(server_a, MIDDLE))
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert _tree_ids(server_b) == {SESSION, LEAD, NESTED}
    stamp = read_stamp(Path(server_b.root), NESTED)
    assert stamp is not None and stamp.origin["parent_session_id"] == LEAD
    # And when the lead goes too, over there, the root still leads to it.
    shutil.rmtree(_dir(server_b, LEAD))
    assert _tree_ids(server_b) == {SESSION, NESTED}


# ------------------------------------------------------------------ the next hop


def _first_hop(pair: Devices, monkeypatch: pytest.MonkeyPatch, lead: str) -> None:  # noqa: F811
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED, roster=(LEAD,))
    if lead == "deleted-before":
        shutil.rmtree(_dir(server_a, LEAD))
    elif lead == "stayed":
        (_dir(server_a, LEAD) / "scratchpad").mkdir(exist_ok=True)
        (_dir(server_a, LEAD) / "scratchpad" / "big.bin").write_bytes(b"x" * 2_000_000)
    with monkeypatch.context() as patch:
        if lead == "stayed":
            patch.setattr(tree_move, "SUBAGENT_MOVE_MAX_BYTES", 1_000_000)
        assert _offload(pair, monkeypatch)["ok"] is True
    if lead == "deleted-there":
        shutil.rmtree(_dir(server_b, LEAD))
    assert _dir(server_a, LEAD).exists() == (lead == "stayed")
    assert not lineage_path(server_b.root).exists()  # never written from wire data
    assert _tree_ids(server_b) == {SESSION, NESTED}


LEADS = ["deleted-before", "deleted-there", "stayed"]


@pytest.mark.parametrize("lead", LEADS)
def test_there_and_back(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, lead: str  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _first_hop(pair, monkeypatch, lead)
    back = _move(server_b, SESSION, to=server_a.identity.device_id, monkeypatch=monkeypatch)
    assert back["ok"] is True and back["subagents"]["carried"] == [NESTED], back
    # A lead that stayed is this device's own record of the same lead, so it re-joins.
    assert _tree_ids(server_a) == {SESSION, NESTED} | ({LEAD} if lead == "stayed" else set())


@pytest.mark.parametrize("lead", LEADS)
def test_on_to_a_third_device(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lead: str  # noqa: F811
) -> None:
    server_b = pair[1]
    _first_hop(pair, monkeypatch, lead)
    root_c = tmp_path / "third"
    server_c = serve_shaped_relay(
        root_c,
        monkeypatch,
        identity=identity.mint(root_c, name="device-c"),
        audit=audit_mod.AuditLog(root_c),
    )
    host, port = server_c.bind()
    server_c.bind_control()
    server_c.start()
    try:
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
        _pair_settled((server_c, server_b, host, port), monkeypatch, role="admin")
        on = _move(server_b, SESSION, to=server_c.identity.device_id, monkeypatch=monkeypatch)
        assert on["ok"] is True and on["subagents"]["carried"] == [NESTED], on
        assert _tree_ids(server_c) == {SESSION, NESTED}
        assert not _dir(server_b, NESTED).exists()
    finally:
        server_c.stop()


# ------------------------------------------------------------ what a peer may not claim


def _claiming(monkeypatch: pytest.MonkeyPatch, chain: list[str]) -> None:
    honest = tree_move.source_rows

    def lying(*args: Any, **kw: Any) -> dict[str, Any]:
        rows = honest(*args, **kw)
        for row in rows[tree_move.MEMBERS_KEY]:
            if row["session_id"] == NESTED:
                row[tree_move.LINEAGE_KEY] = chain
        return rows

    monkeypatch.setattr(tree_move, "source_rows", lying)


@pytest.mark.parametrize(
    "chain",
    [
        [STRANGER, SESSION],  # not the parent its own marker names
        [LEAD],  # leads nowhere
        [LEAD, STRANGER],  # leads to something that is not moving
        [LEAD, "../x", SESSION],
        [],
        cast(Any, None),
    ],
)
def test_a_false_missing_parent_rolls_the_move_back(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, chain: list[str]  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED)
    shutil.rmtree(_dir(server_a, LEAD))
    _claiming(monkeypatch, chain)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is False and result["code"] == "parent_conflict", result
    assert _dir(server_a, NESTED).is_dir() and not _dir(server_b, NESTED).exists()


@pytest.mark.parametrize("local", ["users-own", "another-roots", "torn-registry"])
def test_a_missing_parent_that_is_a_session_here_is_never_adopted_under_it(
    pair: Devices, monkeypatch: pytest.MonkeyPatch, local: str  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED)
    shutil.rmtree(_dir(server_a, LEAD))
    here = _owned_session(server_b, LEAD)
    if local == "another-roots":
        mark_session_origin(here, ORIGIN_SUBAGENT, parent=STRANGER)
    elif local == "torn-registry":
        mark_session_origin(here, ORIGIN_SUBAGENT, parent=SESSION)
        _torn(server_b)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert result["subagents"]["carried"] == []
    assert result["subagents"]["left"] == [{"session_id": NESTED, "reason": "unproven"}]
    assert NESTED in result["carry"]["subagents_notice"]
    assert _dir(server_a, NESTED).is_dir() and not _dir(server_b, NESTED).exists()
    assert not (Path(server_b.root) / "network" / "staging" / NESTED).exists()


def test_a_stamp_speaks_only_for_its_own_child(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The missing lead a peer names was also the deleted lead of a subagent here."""
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED)
    shutil.rmtree(_dir(server_a, LEAD))
    mark_session_origin(_owned_session(server_b, STRANGER), ORIGIN_SUBAGENT, parent=LEAD)
    assert _offload(pair, monkeypatch)["ok"] is True
    assert _tree_ids(server_b) == {SESSION, NESTED}


def test_a_stayed_lead_that_follows_later_is_not_mistaken_for_an_arrived_one(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """root -> lead (stayed) -> middle -> nested; there the middle one goes, the lead comes."""
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, MIDDLE, NESTED)
    (_dir(server_a, LEAD) / "scratchpad").mkdir(exist_ok=True)
    (_dir(server_a, LEAD) / "scratchpad" / "big.bin").write_bytes(b"x" * 2_000_000)
    with monkeypatch.context() as patch:
        patch.setattr(tree_move, "SUBAGENT_MOVE_MAX_BYTES", 1_000_000)
        assert _offload(pair, monkeypatch)["ok"] is True
    shutil.rmtree(_dir(server_b, MIDDLE))
    _owned_session(server_b, LEAD)  # now a conversation of its own
    assert _tree_ids(server_b) == {SESSION, NESTED}


# ------------------------------------------------------------ no proof, and no sign


def test_a_parent_nothing_here_has_heard_of_is_no_proof_either_way(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a = pair[0]
    _nest(server_a, NESTED)
    mark_session_origin(_dir(server_a, NESTED), ORIGIN_SUBAGENT, parent=STRANGER)
    lineage_path(server_a.root).unlink()
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert result["subagents"]["left"] == [{"session_id": NESTED, "reason": "unproven"}]


def test_a_childless_session_ignores_a_damaged_registry_line(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _owned_session(server_a)
    mark_session_origin(_owned_session(server_a, NESTED), ORIGIN_SUBAGENT, parent=STRANGER)
    _torn(server_a)
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True and "subagents" not in result, result
    assert _dir(server_b, SESSION).is_dir() and _dir(server_a, NESTED).is_dir()


@pytest.mark.parametrize("sign", ["marker", "registry", "roster", "receipt", "disowned"])
def test_any_sign_of_a_subagent_still_refuses_over_a_damaged_line(
    pair: Devices, sign: str  # noqa: F811
) -> None:
    server_a = pair[0]
    parent, child = _owned_session(server_a), _owned_session(server_a, NESTED)
    if sign in ("marker", "registry", "disowned"):
        mark_session_origin(child, ORIGIN_SUBAGENT, parent=SESSION)
    if sign == "marker":
        lineage_path(server_a.root).unlink()
    elif sign == "registry":
        shutil.rmtree(child)
    elif sign == "roster":
        _write_roster(parent, [STRANGER])
    elif sign == "receipt":
        (parent / "subagent-lane-j.v1.json").write_text(json.dumps({"child_session_id": NESTED}))
    else:
        mark_session_origin(child, ORIGIN_FORK)
    _torn(server_a)
    with pytest.raises(tree_move.TreeRefused) as refused:
        tree_move.read_tree(Path(server_a.root), SESSION)
    assert refused.value.code == "records_unreadable"


# ------------------------------------------------- other ordinary changes to a subagent


def test_a_lead_moved_away_by_itself_and_back_does_not_block_the_root(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """It comes back as a conversation of its own, with its nested subagent still under it."""
    server_a, server_b = pair[0], pair[1]
    _nest(server_a, LEAD, NESTED)
    _pair_settled(pair, monkeypatch, role="admin", settings=server_b.settings)
    to_a, to_b = server_a.identity.device_id, server_b.identity.device_id
    assert _move(server_a, LEAD, to=to_b, monkeypatch=monkeypatch)["ok"] is True
    assert _move(server_b, LEAD, to=to_a, monkeypatch=monkeypatch)["ok"] is True
    result = _move(server_a, SESSION, to=to_b, monkeypatch=monkeypatch)
    assert result["ok"] is True, result
    assert {row["session_id"] for row in result["subagents"]["left"]} == {LEAD, NESTED}
    assert _dir(server_a, LEAD).is_dir() and _dir(server_a, NESTED).is_dir()


def test_a_lead_that_follows_later_by_itself_does_not_block_the_root(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    server_a, server_b = pair[0], pair[1]
    _first_hop(pair, monkeypatch, "stayed")
    to_b = server_b.identity.device_id
    followed = _move(server_a, LEAD, to=to_b, monkeypatch=monkeypatch)
    assert followed["ok"] is True, followed
    assert _tree_ids(server_b) == {SESSION, NESTED}


def test_everyday_changes_to_a_subagents_folder_keep_it_in_the_tree(
    pair: Devices, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from local_operator.divergence import ORIGIN_DETACHED_TEAM_KEY
    from local_operator.session import compression

    server_a, server_b = pair[0], pair[1]
    # The roster also keeps the row of a subagent that was deleted.
    _nest(server_a, LEAD, MIDDLE, NESTED, roster=(LEAD, MIDDLE, NESTED, STRANGER))
    # Rename, and a team detach that rewrites the marker.
    (_dir(server_a, LEAD) / "title.json").write_text(json.dumps({"title": "renamed"}))
    mark_session_origin(
        _dir(server_a, LEAD),
        ORIGIN_SUBAGENT,
        parent=SESSION,
        **{ORIGIN_DETACHED_TEAM_KEY: "crew"},
    )
    # The title sweep's backfill: "subagent", without saying whose.
    mark_session_origin(_dir(server_a, MIDDLE), ORIGIN_SUBAGENT, backfilled=True)
    # Compaction appends rows; storage compression replaces the transcript file.
    old = time.time() - 40 * 86400
    transcript = _dir(server_a, NESTED) / "transcript.jsonl"
    with transcript.open("a") as handle:
        for index in range(400):
            handle.write(json.dumps({"id": f"m{index}", "type": "message"}) + "\n")
        handle.write(json.dumps({"id": "c1", "type": "compaction", "summary": "s"}) + "\n")
    os.utime(transcript, (old, old))
    assert compression.compress_session(_dir(server_a, NESTED)).status == "compressed"
    assert not transcript.exists()
    result = _offload(pair, monkeypatch)
    assert result["ok"] is True, result
    assert sorted(result["subagents"]["carried"]) == sorted([LEAD, MIDDLE, NESTED])
    assert _tree_ids(server_b) == {SESSION, LEAD, MIDDLE, NESTED}
