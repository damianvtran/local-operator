"""S3 of mesh file transfer: the ``sessions`` tool's ``pull``/``push`` — the params half.

docs/design/mesh-file-transfer.md, slice S3. The transfer itself is pinned over a REAL
two-relay link in ``tests/unit/network/test_mesh_file_agent_tool.py``; this file holds the
cells that need no relay: which inputs each op accepts, what is refused before anything
is spawned, the approval tier and wording, and the footprint of the schema every request
carries.

Every refusal below is a GUARD the product added, so each has a negative control run
against it (the PR body records them): delete the guard and its cell goes red.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from local_operator.tools import builtin
from local_operator.tools.builtin import (
    _SESSIONS_OP_FIELDS,
    SessionsParams,
    _describe_sessions_approval,
    _sessions_tier,
    _sessions_validation_error,
    render_sessions_reference,
)

SESSION = "9f3ac1e0b7d2"
PULL = {"op": "pull", "peer": "laptop", "session": SESSION, "path": "scratchpad://shots/a.png"}
PUSH = {"op": "push", "peer": "laptop", "session": SESSION, "path": "./design.png"}


def _verdict(args: dict[str, Any], *, controls: bool = True) -> str | None:
    return _sessions_validation_error(SessionsParams(**args), controls=controls)


def test_pull_and_push_are_ops_that_take_exactly_peer_session_and_path() -> None:
    for op in ("pull", "push"):
        assert _SESSIONS_OP_FIELDS[op] == frozenset({"op", "session", "peer", "path"}), op
    assert _verdict(PULL) is None
    assert _verdict(PUSH) is None


#: One valid call per OTHER op, with ``path`` added: each must be refused, and the refusal
#: must name the two ops that DO take it (a caller that guessed wrong learns the right one).
_OTHER_OPS: list[dict[str, Any]] = [
    {"op": "list"},
    {"op": "info", "session": SESSION},
    {"op": "spawn", "prompt": "audit the release"},
    {"op": "resume", "session": SESSION, "prompt": "continue"},
    {"op": "stop", "session": SESSION},
    {"op": "park", "session": SESSION},
    {"op": "peek", "session": SESSION},
    {"op": "move", "cwd": "."},
    {"op": "help"},
    {"op": "goal"},
    {"op": "loop", "iterations": 2},
]


@pytest.mark.parametrize("base", _OTHER_OPS, ids=lambda base: base["op"])
def test_path_is_refused_on_every_other_op(base: dict[str, Any]) -> None:
    assert _verdict(base) is None, "the control call is valid without `path`"
    refusal = _verdict({**base, "path": "scratchpad://x.png"})
    assert refusal is not None, base["op"]
    assert "path" in refusal, refusal
    if base["op"] not in ("goal", "loop"):
        # The control ops answer "for THIS session only"; the rest name where `path` belongs.
        assert "pull" in refusal and "push" in refusal, refusal


def test_path_on_a_peer_op_is_refused_even_with_a_peer() -> None:
    refusal = _verdict({"op": "peek", "peer": "laptop", "session": SESSION, "path": "a.png"})
    assert refusal is not None and "pull" in refusal and "push" in refusal, refusal


@pytest.mark.parametrize("op", ["pull", "push"])
def test_a_file_op_needs_the_device_the_session_lives_on(op: str) -> None:
    args = {k: v for k, v in {**PULL, "op": op}.items() if k != "peer"}
    refusal = _verdict(args)
    assert refusal is not None and "`peer`" in refusal, refusal
    blank = _verdict({**PULL, "op": op, "peer": "  "})
    assert blank is not None and "peer" in blank, blank


@pytest.mark.parametrize("op", ["pull", "push"])
def test_a_file_op_needs_the_exact_session_id_and_refuses_the_other_addresses(op: str) -> None:
    missing = _verdict({k: v for k, v in {**PULL, "op": op}.items() if k != "session"})
    assert missing is not None and "`session`" in missing, missing
    # The owner authorises by exact id (``authorizer._session_scope``): a name or a pid
    # could only ever be refused over the wire, so the tool says so before it dials.
    for field, value in (("target", "design chat"), ("pid", 4242)):
        base = {k: v for k, v in {**PULL, "op": op}.items() if k != "session"}
        refusal = _verdict({**base, field: value})
        assert refusal is not None and f"`{field}`" in refusal and "`session`" in refusal, refusal
    both = _verdict({**PULL, "op": op, "target": "x"})
    assert both is not None and "`target`" in both, both


@pytest.mark.parametrize("op", ["pull", "push"])
def test_a_file_op_needs_a_non_blank_path(op: str) -> None:
    for path in ("", "   "):
        refusal = _verdict({**PULL, "op": op, "path": path})
        assert refusal is not None and "`path`" in refusal, (path, refusal)
    absent = _verdict({k: v for k, v in {**PULL, "op": op}.items() if k != "path"})
    assert absent is not None and "`path`" in absent, absent


def test_a_file_op_takes_no_window_and_no_prompt() -> None:
    for stray, value in (("prompt", "hello"), ("steps", 3), ("force", True), ("query", "x")):
        refusal = _verdict({**PULL, stray: value})
        assert refusal is not None and stray in refusal, (stray, refusal)


def test_pull_and_push_are_write_tier_never_a_read() -> None:
    # A pull files bytes into this device's store and pad; a push sends a local file to
    # another device. Neither is a read, so neither may skip the approval a write asks.
    assert _sessions_tier(PULL) == "write"
    assert _sessions_tier(PUSH) == "write"
    # The reads stay reads, and an unknown op still fails closed to exec.
    assert _sessions_tier({"op": "peek"}) == "read"
    assert _sessions_tier({"op": "teleport"}) == "exec"


def test_the_approval_names_the_device_the_session_and_the_file() -> None:
    pull = _describe_sessions_approval(PULL, ".")
    assert "scratchpad://shots/a.png" in pull and "laptop" in pull and SESSION in pull, pull
    push = _describe_sessions_approval(PUSH, ".")
    assert "./design.png" in push and "laptop" in push and SESSION in push, push
    # What the card promises is what the op does: bytes land HERE on a pull, go THERE on a push.
    assert "pull" in pull and "push" in push, (pull, push)
    assert pull != push


def test_the_reference_and_the_description_carry_both_ops() -> None:
    reference = render_sessions_reference(controls=True)
    for op in ("pull", "push"):
        assert f"`{op}` —" in reference, op
        assert f"sessions(op='{op}'" in reference, op
    assert "inputs: session (str), peer (str), path (str)" in reference
    description = builtin._SESSIONS_TOOL_DESCRIPTION
    assert "pull: session, peer, path" in description
    assert "push: session, peer, path" in description
    # The base surface (no goal/loop controls) carries them too.
    assert "pull: session, peer, path" in builtin._SESSIONS_BASE_DESCRIPTION
    enum = builtin._sessions_schema(controls=False)["properties"]["op"]["enum"]
    assert "pull" in enum and "push" in enum


def test_the_new_field_costs_the_always_loaded_schema_one_short_clause() -> None:
    """The schema rides EVERY request (AGENTS.md: the tool-surface footprint ladder)."""
    schema = SessionsParams.model_json_schema()
    description = schema["properties"]["path"]["description"]
    assert len(description) <= 90, (len(description), description)
    assert "pull" in description and "push" in description
    # No example, no prose: the `help` reference carries the contract.
    assert len(json.dumps(schema["properties"]["path"])) <= 200


def test_a_push_never_reads_the_sessions_own_pad_and_says_why() -> None:
    refusal = _verdict({**PUSH, "path": "scratchpad://frame.png"})
    assert refusal is not None and "scratchpad://" in refusal and "working directory" in refusal
    # A pull's `path` IS a scratchpad:// URL (on the peer), so only the push refuses it.
    assert _verdict(PULL) is None


@pytest.mark.parametrize("field", ["peer", "session", "path"])
@pytest.mark.parametrize("op", ["pull", "push"])
def test_a_control_character_in_an_operand_is_refused_before_a_child_is_spawned(
    op: str, field: str
) -> None:
    # A NUL cannot even be exec'd, and a newline would forge a second line in the receipt.
    for bad in ("a\x00b", "a\nb"):
        refusal = _verdict({**PULL, "op": op, field: bad})
        assert refusal is not None and f"`{field}`" in refusal and "control" in refusal, refusal


def test_a_pad_warning_keeps_what_it_found_and_drops_the_remedy_for_its_own_agent() -> None:
    from local_operator.scratchpad import SCRATCHPAD_ELSEWHERE_SHORT

    warning = (
        "[scratch] The pad is 91% full (3.0 MiB left) \u2014 remove the biggest file first; "
        f"{SCRATCHPAD_ELSEWHERE_SHORT}."
    )
    fact = builtin._sessions_pad_fact(warning)
    assert fact == "The pad is 91% full (3.0 MiB left)", fact
    for advice in ("git worktree", "mktemp", "remove the biggest"):
        assert advice not in fact


def test_the_argv_ends_option_parsing_before_the_model_written_operands() -> None:
    argv = builtin._mesh_file_argv("pull", "laptop", SESSION, "--out=/tmp/x")
    assert argv == ["network", "files", "pull", "--json", "--", "laptop", SESSION, "--out=/tmp/x"]
    assert argv.index("--") < argv.index("--out=/tmp/x")
