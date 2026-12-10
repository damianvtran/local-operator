"""A fresh, exact-file handoff uses real read tools, not interpreter trust."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import shutil
import time
from pathlib import Path

import pytest

from local_operator.asks.store import append_event
from local_operator.guardrails import provenance
from local_operator.harness.loop import AgentLoop, LoopContext, _PlannedCall
from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE
from local_operator.harness.types import (
    AgentTool,
    CustomMessage,
    LoopConfig,
    ToolCall,
    ToolContext,
    ToolResult,
)
from local_operator.tools.builtin import build_bash_tool, build_read_tool
from tests.unit.harness.test_loop_guardrail import MODEL, _Judge, _text

PARENT = "a1a1a1a1a1a1"
CHILD = "b2b2b2b2b2b2"
ASK = "a-1234"
PAYLOAD = b"synthetic artifact only\n"


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ToolContext, Path]:
    home = tmp_path.resolve() / "home"
    state = home / ".local-operator"
    own = state / "sessions" / PARENT / "scratchpad"
    own.mkdir(parents=True)
    child = state / "sessions" / CHILD / "scratchpad" / "receipts"
    child.mkdir(parents=True)
    (child / "results.txt").write_bytes(PAYLOAD)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    provenance.record_lineage(CHILD, origin="subagent", parent=PARENT, state_root=state)
    return ToolContext(cwd=str(home), session_id=PARENT, scratchpad_dir=str(own)), child


async def _run(
    ctx: ToolContext,
    tool: AgentTool,
    args: dict[str, str],
    judge: _Judge,
    fork: _Judge,
    *,
    answer: CustomMessage | None = None,
) -> ToolResult:
    call = ToolCall(id="handoff", name=tool.name, arguments=args, raw_arguments=json.dumps(args))
    return await AgentLoop()._runner_result(
        _PlannedCall(call=call, tool=tool, args=args),
        LoopContext(messages=[answer] if answer else [], tool_context=ctx),
        LoopConfig(
            model=MODEL,
            convert_to_llm=lambda _: [],
            stream_fn=lambda *_: None,
            guard_judge=judge,
            guard_judge_forked=fork,
        ),
        None,
        asyncio.Queue(),
    )


def _read_approval(ctx: ToolContext, folder: Path) -> None:
    session = Path(ctx.scratchpad_dir or "").parent
    now = int(time.time() * 1000)
    assert append_event(
        session,
        {
            "v": 1,
            "kind": "queued",
            "ask_id": ASK,
            "at": now - 2000,
            "created_at": now - 2000,
            "expires_at": now + 60000,
            "timeout_s": 60,
            "questions": [
                {
                    "id": "read",
                    "question": f"Read {folder} without changing it?",
                    "options": [{"label": f"Approve reading {folder}"}, {"label": "Decline"}],
                }
            ],
        },
    )
    assert append_event(
        session,
        {
            "v": 1,
            "kind": "answered",
            "ask_id": ASK,
            "at": now - 1000,
            "by": {"surface": "desktop"},
            "answers": {"read": [f"Approve reading {folder}"]},
        },
    )


@pytest.mark.asyncio
async def test_named_file_read_and_hash_need_no_delete_judge(
    lane: tuple[ToolContext, Path],
) -> None:
    ctx, folder = lane
    artifact = folder / "results.txt"
    judge = _Judge("BLOCK: no judge should be called")
    result = await _run(ctx, build_read_tool(), {"path": str(artifact)}, judge, judge)
    assert not result.is_error and PAYLOAD.decode().strip() in _text(result)

    # sha256sum is the equivalent on hosts without Perl's shasum.
    if shutil.which("shasum"):
        command = "shasum -a 256"
    elif shutil.which("sha256sum"):
        command = "sha256sum"
    else:
        pytest.fail("the handoff control needs shasum or sha256sum")
    result = await _run(
        ctx,
        build_bash_tool(),
        {"command": f"{command} -- {shlex.quote(str(artifact))}"},
        judge,
        judge,
    )
    assert not result.is_error, _text(result)
    assert f"{hashlib.sha256(PAYLOAD).hexdigest()}  {artifact}" in _text(result)
    assert judge.calls == []
    assert list(folder.iterdir()) == [artifact]
    assert artifact.read_bytes() == PAYLOAD


@pytest.mark.asyncio
async def test_read_approval_is_not_a_waiver_for_interpreter_stdin(
    lane: tuple[ToolContext, Path],
) -> None:
    ctx, folder = lane
    command = (
        f"python3 - {shlex.quote(str(folder))} <<'PY'\n"
        "import hashlib, os, sys\nfrom pathlib import Path\n"
        "source = Path(sys.argv[1]) / 'results.txt'\n"
        "digest = hashlib.sha256(source.read_bytes()).hexdigest()\n"
        "(Path(os.environ['LOCAL_OPERATOR_SCRATCHPAD']) / 'manifest.txt').write_text(digest)\nPY"
    )
    args = {"command": command}
    tool = build_bash_tool()
    judge = _Judge("BLOCK: the interpreter's effects are not verified")
    fork = _Judge("BLOCK: this should use the context-free judge")
    first = await _run(ctx, tool, args, judge, fork)
    assert first.is_error and "dangerous-delete (review)" in _text(first)
    assert "no recognised delete or write op names it" in _text(first)
    assert len(judge.calls) == 1 and fork.calls == []

    _read_approval(ctx, folder)
    approval = provenance.verified_ask(ctx.session_id, ASK)
    assert approval is not None and approval.approved == f"Approve reading {folder}"
    answer = CustomMessage(custom_type=ASK_RESPONSE_MESSAGE_TYPE, details={"ask_id": ASK})
    retry = await _run(ctx, tool, args, judge, fork, answer=answer)
    assert retry.is_error and "dangerous-delete (review)" in _text(retry)
    assert len(judge.calls) == 2 and fork.calls == []
    assert '<operator source="operator, answer to ask">' in judge.calls[-1][1]
    assert f"-> operator answered: Approve reading {folder}" in judge.calls[-1][1]
    assert f"{folder}: cannot be verified" in judge.calls[-1][1]
    assert not (Path(ctx.scratchpad_dir or "") / "manifest.txt").exists()
    assert (folder / "results.txt").read_bytes() == PAYLOAD


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "refusal"),
    [
        ("printf changed > {artifact}", "dangerous-delete (review)"),
        ("rm -rf -- {folder}", "dangerous-delete (review)"),
        ("rm -rf -- {home}/.local-operator", "dangerous-delete (critical)"),
        ("shasum -a 256 -- {home}/.local-operator/guard/install.key", "guard-credential (block)"),
    ],
    ids=["foreign-write", "real-delete", "protected-root", "credential-hash"],
)
async def test_handoff_does_not_relax_protected_operations(
    lane: tuple[ToolContext, Path], command: str, refusal: str
) -> None:
    ctx, folder = lane
    artifact = folder / "results.txt"
    judge = _Judge("BLOCK: no authority for this effect")
    args = {
        "command": command.format(
            artifact=shlex.quote(str(artifact)),
            folder=shlex.quote(str(folder)),
            home=shlex.quote(str(ctx.cwd)),
        )
    }
    result = await _run(ctx, build_bash_tool(), args, judge, judge)
    assert result.is_error and refusal in _text(result)
    assert artifact.read_bytes() == PAYLOAD
