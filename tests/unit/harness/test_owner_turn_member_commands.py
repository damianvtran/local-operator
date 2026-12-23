"""The operator-typed grammar for room membership (``add``/``remove`` a member).

``owner_turn._command`` is the binding between what the operator typed and what
the bridge tool's owner-acting ``channel_member_add``/``_remove`` may do. Only
exact ids parse in the member slot, so a name, an email or a different room
can never stand in for the call's own target.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.harness import owner_turn

CID = "bcv_room00001"
UUID = "3f2b8c1a-9d4e-4f7a-8b6c-1e2d3f4a5b6c"


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        (f"add acc_ben to {CID}", ("channel_member_add", "acc_ben", CID)),
        (f"please add bep_ben1 to {CID}", ("channel_member_add", "bep_ben1", CID)),
        (f"Please ADD {UUID} TO {CID}", ("channel_member_add", UUID, CID)),
        (f"  add   acc_ben\tto {CID} ", ("channel_member_add", "acc_ben", CID)),
        (f"remove acc_ben from {CID}", ("channel_member_remove", "acc_ben", CID)),
        (f"please remove bep_ben1 from {CID}", ("channel_member_remove", "bep_ben1", CID)),
    ],
)
def test_exact_membership_commands_parse(text: str, parsed: tuple[str, ...]) -> None:
    assert owner_turn._command(text) == parsed


@pytest.mark.parametrize(
    "text",
    [
        f"add Ben to {CID}",  # a name is never an id
        f"add ben@example.com to {CID}",
        "add acc_ben to #launch",  # a room name is never a room id
        f"add acc_ben to {CID} please",
        f"add acc_ben and acc_ana to {CID}",  # one member per command
        f"can you add acc_ben to {CID}?",
        f"don't add acc_ben to {CID}",
        f"remove acc_ben to {CID}",  # wrong preposition
        f"add acc_ben from {CID}",
        f"add BEP_BEN1 to {CID}",  # endpoint ids are lower-case
        f"add acc_ben to {CID.upper()}",
    ],
)
def test_anything_else_does_not_parse(text: str) -> None:
    assert owner_turn._command(text) is None


def _decide(rows: list[str], required: str, **facts: object) -> owner_turn.OwnerTurnWitness:
    base = dict(
        owner_host=True,
        is_subagent=False,
        operator_opened=True,
        owner_rows=[(f"e{i}", row) for i, row in enumerate(rows)],
        untrusted_input=False,
        last_trigger_typed=True,
        required_text=required,
    )
    return owner_turn.decide(**{**base, **facts})


def test_the_witness_binds_the_exact_member_and_room() -> None:
    required = f"add bep_ben1 to {CID}"
    assert _decide([required], required) == owner_turn.OwnerTurnWitness(True, entry_id="e0")
    # Case of an id is part of the id: a different spelling is a different member.
    assert not _decide([f"add bep_ben1 to {CID}"], f"add bep_ben2 to {CID}").ok
    # An add does not authorize a remove of the same member, nor the reverse.
    assert not _decide([required], f"remove bep_ben1 from {CID}").ok
    # Newer typed steering supersedes an older matching command.
    assert not _decide([required, "wait, not yet"], required).ok


@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        ({"untrusted_input": True}, owner_turn.REASON_UNTRUSTED_INPUT),
        ({"is_subagent": True}, owner_turn.REASON_SUBAGENT),
        ({"operator_opened": False}, owner_turn.REASON_AGENT_OPENED),
        ({"last_trigger_typed": False}, owner_turn.REASON_LATER_TRIGGER),
        ({"external_read_taint": True}, owner_turn.REASON_EXTERNAL_READ_TAINT),
    ],
)
def test_provenance_refusals_win_over_a_matching_command(
    facts: dict[str, Any], reason: str
) -> None:
    required = f"remove acc_ben from {CID}"
    verdict = _decide([required], required, **facts)
    assert not verdict.ok and verdict.reason == reason
