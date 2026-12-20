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

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import AttachmentContent, ToolContext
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
    assert pull.startswith(f"pull from laptop · a.png · session {SESSION}"), pull
    assert "skip the scratchpad copy on conflict" in pull
    push = _describe_sessions_approval(PUSH, ".")
    assert push.startswith(f"push to laptop · design.png · session {SESSION}"), push
    assert "rename the copy" in push
    # What the card promises is what the op does: bytes land HERE on a pull, go THERE on a push.
    assert "pull" in pull and "push" in push, (pull, push)
    assert pull != push
    handle = _describe_sessions_approval({**PULL, "path": "attachment:" + "a" * 32}, ".")
    assert "attachment:aaaa" in handle and SESSION in handle


@pytest.mark.parametrize("args", [PULL, PUSH])
def test_long_approval_paths_keep_direction_device_filename_and_session(
    args: dict[str, str],
) -> None:
    prefix = "scratchpad://" if args["op"] == "pull" else "/"
    for name in ("final.png", "report-" + "長" * 50 + "-final.png"):
        path = prefix + "nightly/" * 20 + name
        card = _describe_sessions_approval({**args, "path": path}, ".")
        assert card.startswith(args["op"]) and card.index("laptop") < card.index(".png")
        assert card.index(".png") < card.index(SESSION)
        assert "nightly/" not in card
        assert "final.png" in card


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


@pytest.fixture()
def pull_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, dict[str, Any]]:
    """Real store and session tree; only the transfer itself is out of scope here."""
    from local_operator.session.attachments import AttachmentStore

    root = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    pad = root / "sessions" / "000000000001" / "scratchpad"
    pad.mkdir(parents=True)
    data = b"from the peer"
    sha = hashlib.sha256(data).hexdigest()
    store = AttachmentStore().path_for(sha[:32])
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes(data)
    return (
        pad,
        store,
        {
            "peer": "laptop",
            "name": "run.log",
            "bytes": len(data),
            "attachment": sha[:32],
            "sha256": f"sha256:{sha}",
            "verified": True,
        },
    )


@pytest.mark.parametrize("name", ["..", ".hidden", "a/b", r"a\b", "x\x00y", "長" * 86, "x" * 256])
def test_unsafe_pull_names_never_land(
    pull_files: tuple[Path, Path, dict[str, Any]], name: str
) -> None:
    pad, store, receipt = pull_files
    landing = builtin._sessions_pull_landing({**receipt, "name": name}, pad, None)
    assert landing and not landing["url"] and landing["reason"]
    assert list(pad.iterdir()) == [] and store.read_bytes() == b"from the peer"


@pytest.mark.parametrize("peer", ["..", "../other", r"a\b", "\x00"])
def test_unsafe_device_cannot_select_a_pad_path(
    pull_files: tuple[Path, Path, dict[str, Any]], peer: str
) -> None:
    pad, _, receipt = pull_files
    landing = builtin._sessions_pull_landing({**receipt, "peer": peer}, pad, None)
    assert landing and not landing["url"] and landing["reason"]
    assert list(pad.iterdir()) == []


@pytest.mark.parametrize("obstacle", ["directory", "pulled", "peer", "leaf", "pad"])
def test_pull_never_follows_a_link_or_displaces_a_directory(
    pull_files: tuple[Path, Path, dict[str, Any]], obstacle: str
) -> None:
    pad, store, receipt = pull_files
    sibling = pad.parent.parent / "000000000002"
    sibling.mkdir()
    transcript = sibling / "transcript.jsonl"
    transcript.write_bytes(b"old transcript")
    authored = pad / "edited.log"
    authored.write_bytes(store.read_bytes())  # Even a matching link must not be called a landing.
    target = pad / "pulled" / "laptop" / "run.log"
    if obstacle == "directory":
        target.mkdir(parents=True)
        (target / "note").write_bytes(b"mine")
    elif obstacle == "pulled":
        (pad / "pulled").symlink_to(sibling, target_is_directory=True)
    elif obstacle == "peer":
        target.parent.parent.mkdir()
        target.parent.symlink_to(sibling, target_is_directory=True)
        receipt["name"] = transcript.name
    elif obstacle == "leaf":
        target.parent.mkdir(parents=True)
        target.symlink_to(authored)
    else:
        pad = pad.parent / "linked-pad"
        pad.symlink_to(sibling, target_is_directory=True)
    landing = builtin._sessions_pull_landing(receipt, pad, None)
    assert landing and not landing["url"] and landing["reason"]
    assert list(sibling.iterdir()) == [transcript] and transcript.read_bytes() == b"old transcript"
    assert authored.read_bytes() == store.read_bytes()
    if obstacle == "directory":
        assert (target / "note").read_bytes() == b"mine"
    if obstacle == "leaf":
        assert target.is_symlink()


def test_different_devices_normalized_to_one_dir_do_not_clobber_an_edited_file(
    pull_files: tuple[Path, Path, dict[str, Any]],
) -> None:
    pad, _, receipt = pull_files
    first = builtin._sessions_pull_landing({**receipt, "peer": "laptop 1"}, pad, None)
    assert first and first["url"] == "scratchpad://pulled/laptop-1/run.log"
    saved = pad / "pulled" / "laptop-1" / "run.log"
    saved.write_bytes(b"my annotations")
    for peer in ("laptop 1", "laptop-1"):
        landing = builtin._sessions_pull_landing({**receipt, "peer": peer}, pad, None)
        assert landing and not landing["url"] and "already exists" in landing["reason"]
        assert saved.read_bytes() == b"my annotations"
        assert list(saved.parent.iterdir()) == [saved]


def test_a_competing_writer_owns_the_name_even_after_the_pull_has_staged(
    pull_files: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pad, _, receipt = pull_files
    target = pad / "pulled" / "laptop" / "run.log"
    link = os.link

    def race(*args: Any, **kwargs: Any) -> None:
        target.write_bytes(b"won the race")
        link(*args, **kwargs)

    monkeypatch.setattr(os, "link", race)
    result = builtin._sessions_pull_landing(receipt, pad, None)
    assert result and not result["url"] and "already exists" in result["reason"]
    assert target.read_bytes() == b"won the race"
    assert list(target.parent.iterdir()) == [target]


def test_pull_obeys_pad_budget_and_confinement(
    pull_files: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import scratchpad

    pad, _, receipt = pull_files
    context = ToolContext(confinement_root=str(pad / "elsewhere"))
    denied = builtin._sessions_pull_landing(receipt, pad, context)
    assert denied and not denied["url"] and "confined" in denied["reason"]
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: receipt["bytes"] - 1)
    full = builtin._sessions_pull_landing(receipt, pad, None)
    assert full and not full["url"] and "ceiling" in full["reason"]
    assert list(pad.iterdir()) == []


@pytest.mark.asyncio
async def test_store_only_pull_explains_the_local_pad_refusal_not_the_peer_reason(
    pull_files: tuple[Path, Path, dict[str, Any]],
) -> None:
    pad, store, receipt = pull_files
    saved = pad / "pulled" / "laptop" / "run.log"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"my annotations")
    foreign_reason = "FOREIGN_REASON_SENTINEL"
    receipt["reason"] = foreign_reason
    # An existing pad is not the caller's unless the context supplies it.
    # This refusal precedes the platform-specific checks on safe writes.
    params = SessionsParams.model_validate({**PULL, "path": "scratchpad://run.log"})
    result = await builtin._sessions_pull_result("t", params, receipt, ToolContext())

    assert not result.is_error
    assert result.details and result.details["ok"] is True and result.details["verified"] is True
    attachment = f"attachment:{receipt['attachment']}"
    assert result.details["landed"] == {"store": attachment, "scratchpad": None}
    assert "(this session has no scratchpad)" in result.text
    assert attachment in result.text
    assert foreign_reason not in result.model_dump_json()
    assert store.read_bytes() == b"from the peer"
    assert saved.read_bytes() == b"my annotations"


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "changed", "size"])
async def test_a_lost_or_changed_store_is_not_a_success_even_with_a_matching_pad_file(
    pull_files: tuple[Path, Path, dict[str, Any]], problem: str
) -> None:
    pad, store, receipt = pull_files
    saved = pad / "pulled" / "laptop" / "run.log"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(store.read_bytes())
    if problem == "missing":
        store.rename(store.with_suffix(".moved"))
    elif problem == "changed":
        store.write_bytes(b"x" * receipt["bytes"])
    else:
        receipt["bytes"] += 1
    result = await builtin._sessions_pull_result(
        "t", SessionsParams.model_validate(PULL), receipt, ToolContext(scratchpad_dir=str(pad))
    )
    assert result.is_error and "verified" not in result.text and "kept" not in result.text
    assert "attachment:" not in result.text and str(store.parent) not in result.text
    assert not (result.details or {}).get("verified")
    assert not any(isinstance(block, AttachmentContent) for block in result.content)
    assert saved.read_bytes() == b"from the peer"


def test_lossy_alias_must_match_the_requested_id_and_raw_store_descriptor(
    pull_files: tuple[Path, Path, dict[str, Any]],
) -> None:
    pad, store, receipt = pull_files
    logical = "1" * 32
    alias = store.with_name(logical + ".bin")
    alias.write_bytes(store.read_bytes())
    receipt["attachment"] = logical
    sha = receipt["sha256"].removeprefix("sha256:")
    meta = {"tier": "lossy", "encoding": "raw", "stored_sha256": sha}
    for change in ({"tier": "raw"}, {"encoding": "zstd"}, {"stored_sha256": "0" * 64}):
        alias.with_suffix(".json").write_text(json.dumps({**meta, **change}))
        assert builtin._sessions_pull_landing(receipt, pad, None, requested=logical) is None
    alias.with_suffix(".json").write_text(json.dumps(meta))
    for wrong in ("scratchpad://run.log", "attachment:" + "2" * 32):
        assert builtin._sessions_pull_landing(receipt, pad, None, requested=wrong) is None
    assert list(pad.iterdir()) == []
    landing = builtin._sessions_pull_landing(receipt, pad, None, requested=logical)
    assert landing and landing["url"] == "scratchpad://pulled/laptop/run.log"


def test_without_a_safe_pad_directory_handle_only_the_confirmed_store_is_reported(
    pull_files: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pad, _, receipt = pull_files
    monkeypatch.setattr(builtin, "_PLATFORM", "win32")
    landing = builtin._sessions_pull_landing(receipt, pad, None)
    assert landing and not landing["url"] and landing["reason"]
    assert list(pad.iterdir()) == []


def test_push_confines_the_canonical_operand_and_checks_both_sensitive_spellings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    jail = tmp_path / "work"
    jail.mkdir()
    inside = jail / "safe.txt"
    inside.write_bytes(b"synthetic")
    context = ToolContext(cwd=str(jail), confinement_root=str(jail))
    (jail / "alias").symlink_to(jail, target_is_directory=True)
    (jail / "exit").symlink_to(tmp_path, target_is_directory=True)
    (jail / "latest").symlink_to(inside)
    (jail / ".ssh").symlink_to(jail, target_is_directory=True)
    assert builtin._sessions_push_source("t", "alias/safe.txt", context) == str(inside.resolve())
    for path in ("exit/outside.txt", ".ssh/safe.txt", "latest"):
        refused = builtin._sessions_push_source("t", path, context)
        assert not isinstance(refused, str) and refused.is_error, path


@pytest.mark.asyncio
async def test_real_files_cli_children_refuse_before_dial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This boundary is intentionally NOT the two-relay test's in-process argv double.
    # Both requests are invalid before relay lookup; no paired devices or ports needed.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[3]))
    context = ToolContext(cwd=str(tmp_path))
    for args, code in (({**PULL, "path": "--force"}, "bad_request"), (PUSH, "source_missing")):
        result = await builtin.execute_sessions("t", args, context=context)
        assert result.is_error and result.details, result.text
        assert result.details["mesh"]["code"] == code, result.text


@pytest.mark.asyncio
async def test_missing_receipt_and_timeout_make_no_claim_about_saved_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    partial = {"ok": True, "verified": True, "path": "/private/store/attachment.bin"}
    child = AsyncMock(side_effect=[(0, json.dumps(partial), ""), TimeoutError()])
    monkeypatch.setattr(builtin, "_mesh_cli_call", child)
    incomplete = await builtin.execute_sessions("t", PULL)
    assert incomplete.is_error and "/private/store" not in incomplete.model_dump_json()
    assert not (incomplete.details or {}).get("verified")
    timeout = await builtin.execute_sessions("t", PULL)
    assert timeout.is_error and "could not be confirmed" in timeout.text
    assert "nothing on this device was changed" not in timeout.text


@pytest.mark.asyncio
async def test_cancelled_file_child_is_killed_and_reaped(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, Mock

    child = Mock(communicate=AsyncMock(side_effect=asyncio.CancelledError), wait=AsyncMock())
    kill = Mock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=child))
    monkeypatch.setattr(builtin, "_sessions_kill_group", kill)
    with pytest.raises(asyncio.CancelledError):
        await builtin._mesh_cli_call(builtin._mesh_file_argv("pull", "laptop", SESSION, "x"), 60)
    kill.assert_called_once_with(child)
    child.wait.assert_awaited_once()
