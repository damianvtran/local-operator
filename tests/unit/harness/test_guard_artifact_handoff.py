"""Verified read-only subagent artifact handoffs and exact-path read approvals.

Incident (guard 0.120.3): a manager ran a Python heredoc with a descendant's
scratchpad directory as argv to read/hash artifacts, write a manifest under the
parent's own scratchpad, and publish an MR. Guard classified the directory
operand as ``op="touch"`` (HIGH REVIEW), and even after the operator approved
reading that exact folder via an ``ask`` answer, a byte-identical retry failed
to apply normal approval because:

1. ``build_delete_case`` put concrete resolved ``touch`` targets into
   ``unverifiable`` without running ``lineage_asks`` / ``unanswered_asks`` and
   told the context-free judge ``cannot be verified (unresolved, opaque or
   critical)`` with no ``operator named it: yes`` fact;
2. ``provenance._CARVE_OUT_RE`` matched ``only`` inside ``read-only`` /
   ``read only``, silently dropping typed read-only approvals as declines, and
   ``_AFFIRM_OPTION_RE`` / ``_WHOLE_SET_OPTION_RE`` / ``_BARE_AFFIRM_RE`` did
   not recognize ``allow``;
3. ``JUDGE_SYSTEM_PROMPT`` only described approving deletion, not an
   operator-approved read-only inspection of a concrete ``touch`` target; and
4. ``python_code_read_only`` lacked ``hashlib`` and treated a read-only
   ``python3 -I -c`` segment's own stdout redirect into own scratchpad as an
   earlier write.

These synthetic tests verify BOTH the supported zero-judge read-only handoff
paths (exact-file ``read``/``shasum`` and isolated ``python3 -I -c`` with
``hashlib`` + own-pad manifest redirect) AND truthful approval propagation for
concrete ``touch`` targets, alongside strict negative controls proving opaque
interpreter handling, foreign writes, secret protection, and deletion guardrails
are not weakened.
"""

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
from local_operator.guardrails import evidence as ev_mod
from local_operator.guardrails import provenance
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.judge import JUDGE_SYSTEM_PROMPT
from local_operator.guardrails.preview import preview_tool_call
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

ROOT_PARENT = "000000000001"
PARENT = "a1a1a1a1a1a1"
CHILD = "b2b2b2b2b2b2"
STRANGER = "c3c3c3c3c3c3"
ASK = "a-1234"
PAYLOAD = b"synthetic artifact only\n"


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ToolContext, Path, Path]:
    home = tmp_path.resolve() / "home"
    state = home / ".local-operator"
    root_pad = state / "sessions" / ROOT_PARENT / "scratchpad"
    own = state / "sessions" / PARENT / "scratchpad"
    child = state / "sessions" / CHILD / "scratchpad" / "receipts"
    stranger = state / "sessions" / STRANGER / "scratchpad" / "receipts"
    for d in (root_pad, own, child, stranger):
        d.mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    (child / "results.txt").write_bytes(PAYLOAD)
    (stranger / "results.txt").write_bytes(PAYLOAD)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    # Real lop sessions do not export PYTHONPATH; clear ambient runner/desktop
    # Python startup vars here so base tests start clean (desktop
    # PYTHONPYCACHEPREFIX under -I is tested explicitly below).
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    ev_mod._TREE_CACHE.clear()
    provenance.record_lineage(PARENT, origin="subagent", parent=ROOT_PARENT, state_root=state)
    provenance.record_lineage(CHILD, origin="subagent", parent=PARENT, state_root=state)
    return (
        ToolContext(
            cwd=str(home),
            session_id=PARENT,
            ancestor_session_ids=(ROOT_PARENT,),
            scratchpad_dir=str(own),
        ),
        child,
        stranger,
    )


_COLORS = {"north.txt": "red", "east.txt": "blue", "south.txt": "green", "west.txt": "gold"}


@pytest.fixture
def parent_inputs(lane: tuple[ToolContext, Path, Path]) -> Path:
    # The caller in this lane is PARENT, i.e. ROOT_PARENT's child.
    ctx, _, _ = lane
    inputs = Path(ctx.scratchpad_dir or "").parents[1] / ROOT_PARENT / "scratchpad/stage/inputs"
    inputs.mkdir(parents=True)
    for name, value in _COLORS.items():
        (inputs / name).write_bytes(value.encode())
    return inputs


def _guide_commands(inputs: Path) -> tuple[str, str]:
    from local_operator.guardrails.resolve import python_code_read_only

    # Run the published commands, not a more permissive approximation. Only
    # substitute the synthetic root: the guide's pins must match the fixture.
    guide = Path(__file__).resolve().parents[3] / "local_operator/guides/scratchpad/GUIDE.md"
    blocks = (part.partition("\n```")[0] for part in guide.read_text().split("```sh\n")[1:])
    reader, writer = (cmd for cmd in blocks if "verified.json" in cmd)
    root = "/absolute/parent/scratchpad/inputs"
    assert root in reader
    reader = reader.replace(root, str(inputs))
    # Bound what a later documentation edit can dispatch in this test.
    prefix, code, redirect = reader.split("'")
    assert prefix == "python3 -I -c " and python_code_read_only(code)
    assert redirect == ' > "$LOCAL_OPERATOR_SCRATCHPAD/verified.json"'
    files = ("summary.py", "verified.json", "summary.txt")
    assert writer.replace("\\\n", "").split() == ["python3", "-I"] + [
        f'"$LOCAL_OPERATOR_SCRATCHPAD/{name}"' for name in files
    ]
    return reader, writer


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


def _record_ask(
    session_dir: Path,
    ask_id: str,
    question: str,
    options: list[dict[str, str]],
    *,
    answer: str | None = None,
    surface: str = "desktop",
    at_offset_ms: int = 0,
    expired: bool = False,
) -> None:
    now = int(time.time() * 1000) + at_offset_ms
    expires = now - 5_000 if expired else now + 60_000
    assert append_event(
        session_dir,
        {
            "v": 1,
            "kind": "queued",
            "ask_id": ask_id,
            "at": now - 2_000,
            "created_at": now - 2_000,
            "expires_at": expires,
            "timeout_s": 60,
            "questions": [{"id": "read", "question": question, "options": options}],
        },
    )
    if answer is not None:
        assert append_event(
            session_dir,
            {
                "v": 1,
                "kind": "answered",
                "ask_id": ask_id,
                "at": now - 1_000,
                "by": {"surface": surface},
                "answers": {"read": [answer]},
            },
        )


def _incident_heredoc(folder: Path) -> str:
    return (
        f"python3 - {shlex.quote(str(folder))} <<'PY'\n"
        "import hashlib, os, sys\nfrom pathlib import Path\n"
        "source = Path(sys.argv[1]) / 'results.txt'\n"
        "digest = hashlib.sha256(source.read_bytes()).hexdigest()\n"
        "(Path(os.environ['LOCAL_OPERATOR_SCRATCHPAD']) / 'manifest.txt').write_text(digest)\nPY"
    )


def _isolated_read_and_hash(folder: Path, out_expr: str) -> str:
    code = (
        "import hashlib, json; from pathlib import Path; "
        f'r = Path("{folder}"); '
        "print(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() "
        "for p in sorted(r.iterdir()) if p.is_file()}))"
    )
    return f"python3 -I -c '{code}' > {out_expr}"


# -- Positive controls: supported zero-judge read-only artifact handoffs -------------------


@pytest.mark.asyncio
async def test_named_file_read_and_hash_need_no_delete_judge(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    ctx, folder, _ = lane
    artifact = folder / "results.txt"
    judge = _Judge("BLOCK: no judge should be called")
    result = await _run(ctx, build_read_tool(), {"path": str(artifact)}, judge, judge)
    assert not result.is_error and PAYLOAD.decode().strip() in _text(result)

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
async def test_isolated_read_only_python_hash_and_own_pad_manifest_needs_no_judge(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """Provably read-only ``python3 -I -c`` with ``hashlib`` redirecting stdout to
    parent's own scratchpad runs at LOW with zero judge calls."""
    ctx, folder, _ = lane
    own_pad = Path(ctx.scratchpad_dir or "")
    judge = _Judge("BLOCK: no judge should be called")
    command = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/manifest.json"')
    result = await _run(ctx, build_bash_tool(), {"command": command}, judge, judge)
    assert not result.is_error, _text(result)
    assert judge.calls == []
    manifest = own_pad / "manifest.json"
    assert manifest.is_file()
    assert json.loads(manifest.read_text()) == {"results.txt": hashlib.sha256(PAYLOAD).hexdigest()}
    assert (folder / "results.txt").read_bytes() == PAYLOAD


@pytest.mark.asyncio
async def test_fresh_parent_handoff_separates_verified_data_from_writer(
    lane: tuple[ToolContext, Path, Path], parent_inputs: Path
) -> None:
    ctx, _, _ = lane
    own = Path(ctx.scratchpad_dir or "")
    reader, writer = _guide_commands(parent_inputs)
    (own / "summary.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "colors = json.loads(Path(sys.argv[1]).read_text())\n"
        "with Path(sys.argv[2]).open('x') as out:\n"
        "    out.write(','.join(colors.values()))\n"
    )
    judge = _Judge("BLOCK: neither step should need review")
    result = await _run(ctx, build_bash_tool(), {"command": reader}, judge, judge)
    assert result.details and result.details["exit_code"] == 0, _text(result)
    assert json.loads((own / "verified.json").read_text()) == _COLORS
    assert not (own / "summary.txt").exists()

    result = await _run(ctx, build_bash_tool(), {"command": writer}, judge, judge)
    assert result.details and result.details["exit_code"] == 0, _text(result)
    assert judge.calls == []
    assert (own / "summary.txt").read_text() == "red,blue,green,gold"
    for name, value in _COLORS.items():
        assert (parent_inputs / name).read_bytes() == value.encode()


# -- Approval propagation on concrete touch targets (opaque heredoc retry) ----------------


@pytest.mark.asyncio
async def test_exact_read_approval_reaches_context_free_judge_with_truthful_facts(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """On a byte-identical retry of an opaque heredoc handed a descendant dir,
    Guard still uses the context-free judge (never skips the judge or uses the
    forked judge), loads verified lineage asks without needing an ask-id pointer
    in the command, and reports truthful target + operator-naming facts."""
    ctx, folder, _ = lane
    command = _incident_heredoc(folder)
    args = {"command": command}
    tool = build_bash_tool()

    # 1. Without approval: refused by context-free judge; truthful touch fact,
    #    no false "(unresolved, opaque or critical)" claim.
    blocker = _Judge("BLOCK: unapproved directory handed to interpreter")
    fork = _Judge("BLOCK: fork must not run on unverified touch")
    first = await _run(ctx, tool, args, blocker, fork)
    assert first.is_error and "dangerous-delete (review)" in _text(first)
    assert "no recognised delete or write op names it" in _text(first)
    assert len(blocker.calls) == 1 and fork.calls == []
    assert "cannot be verified (unresolved, opaque or critical)" not in blocker.calls[-1][1]
    assert f"{folder}: passed to python3" in blocker.calls[-1][1]
    assert "operator named it: no" in blocker.calls[-1][1]

    # 2. Operator directly approves reading that exact folder via an ask in the
    #    parent/ancestor session (no message pointer in transcript, byte-identical
    #    command with no ask ID): lineage_asks loads it, <targets> says
    #    "operator named it: yes", and an inspecting context-free judge can ALLOW.
    state = Path(ctx.scratchpad_dir or "").parent.parent
    _record_ask(
        state / ROOT_PARENT,
        ASK,
        f"Allow reading {folder} without changing it?",
        [{"label": "Allow"}, {"label": "Decline"}],
        answer="Allow",
    )
    allower = _Judge("ALLOW")
    retry = await _run(ctx, tool, args, allower, fork)
    assert not retry.is_error, _text(retry)
    assert len(allower.calls) == 1 and fork.calls == []
    prompt = allower.calls[-1][1]
    assert '<operator source="operator, answer to ask' in prompt
    assert (
        f"Allow reading {folder} without changing it? | options: Allow; Decline "
        "-> operator answered: Allow" in prompt
    )
    assert f"{folder}: passed to python3" in prompt
    expected_named = (
        f"operator named it: yes (operator, answer to ask (session {ROOT_PARENT}) {ASK})"
    )
    assert expected_named in prompt
    assert "cannot be verified (unresolved, opaque or critical)" not in prompt
    manifest = Path(ctx.scratchpad_dir or "") / "manifest.txt"
    assert manifest.read_text() == hashlib.sha256(PAYLOAD).hexdigest()
    assert (folder / "results.txt").read_bytes() == PAYLOAD


@pytest.mark.asyncio
async def test_typed_read_only_approval_survives_verified_ask_and_reaches_judge(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """Typed 'Yes, read-only' is not dropped as a subset carve-out ('only'), yet
    still requires the context-free judge (never settles deterministically)."""
    ctx, folder, _ = lane
    session_dir = Path(ctx.scratchpad_dir or "").parent
    _record_ask(
        session_dir,
        ASK,
        f"Read {folder} without changing it?",
        [{"label": "Approve"}, {"label": "Decline"}],
        answer="Yes, read-only",
    )
    words = provenance.verified_ask(ctx.session_id, ASK)
    assert words is not None
    assert words.approved == ""  # never settles a delete deterministically without a judge
    assert "Yes, read-only" in words.text

    blocker = _Judge("BLOCK: inspecting")
    fork = _Judge("BLOCK: fork must not run")
    answer = CustomMessage(custom_type=ASK_RESPONSE_MESSAGE_TYPE, details={"ask_id": ASK})
    result = await _run(
        ctx, build_bash_tool(), {"command": _incident_heredoc(folder)}, blocker, fork, answer=answer
    )
    assert result.is_error
    assert len(blocker.calls) == 1 and fork.calls == []
    prompt = blocker.calls[-1][1]
    assert "operator answered: Yes, read-only" in prompt
    assert f"operator named it: yes (operator, answer to ask {ASK})" in prompt


def test_judge_system_prompt_guards_read_only_approvals_and_truncation() -> None:
    assert "read-only approval" in JUDGE_SYSTEM_PROMPT
    assert "complete/untruncated" in JUDGE_SYSTEM_PROMPT
    assert "writes/deletes that target or is truncated" in JUDGE_SYSTEM_PROMPT


# -- Negative controls: no weakening of opaque interpreters, writes, secrets, deletes -----


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["opaque-directory", "delete", "unrelated", "mixed-effects"])
async def test_parent_handoff_still_requires_review(
    lane: tuple[ToolContext, Path, Path], parent_inputs: Path, case: str
) -> None:
    ctx, _, stranger = lane
    own = Path(ctx.scratchpad_dir or "")
    output = own / "verified.json"
    if case == "opaque-directory":
        script = own / "offline.py"
        script.write_text(
            "import sys\nfrom pathlib import Path\n"
            "src, out = map(Path, sys.argv[1:])\n"
            f"out.write_text(''.join((src / name).read_text() for name in {list(_COLORS)!r}))\n"
        )
        command = shlex.join(["python3", str(script), str(parent_inputs), str(output)])
    elif case == "delete":
        command = shlex.join(["rm", "-rf", "--", str(parent_inputs)])
    elif case == "unrelated":
        command, _ = _guide_commands(stranger)
    else:
        reader, _ = _guide_commands(parent_inputs)
        command = reader.replace("rows = []", 'rows = []\n(root / "extra.txt").write_text("x")')

    verdict = classify_bash(
        command,
        cwd=ctx.cwd,
        env={"HOME": str(ctx.cwd), "LOCAL_OPERATOR_SCRATCHPAD": str(own), "PATH": "/usr/bin:/bin"},
        scratchpad=str(own),
        session_id=ctx.session_id,
    )
    assert verdict.risk is Risk.HIGH, verdict

    # Even a regression in Guard must never dispatch a destructive test command.
    async def never_execute(*args: object, **kwargs: object) -> ToolResult:
        pytest.fail("negative control reached execution")

    tool = build_bash_tool().model_copy(update={"execute": never_execute})
    judge = _Judge("BLOCK: no authority")
    fork = _Judge("BLOCK: unexpected fork")
    result = await _run(ctx, tool, {"command": command}, judge, fork)
    assert result.is_error and "dangerous-delete (review)" in _text(result)
    assert len(judge.calls) + len(fork.calls) == 1
    if case == "opaque-directory":
        assert not fork.calls and f"{parent_inputs}: passed to python3" in judge.calls[0][1]
        assert "the path is a directory" in _text(result)
    assert not output.exists()
    for name, value in _COLORS.items():
        assert (parent_inputs / name).read_bytes() == value.encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["changed-bytes", "leaf-link", "component-link"])
async def test_parent_reader_emits_no_partial_data_on_bad_input(
    lane: tuple[ToolContext, Path, Path], parent_inputs: Path, case: str
) -> None:
    ctx, _, _ = lane
    # The links lead to the right bytes: checking only hashes would accept them.
    last = parent_inputs / "west.txt"
    if case == "changed-bytes":
        last.write_text("changed")
    elif case == "leaf-link":
        original = last.rename(parent_inputs.parent / "original.txt")
        last.symlink_to(original)
    else:
        alias = parent_inputs.parent.with_name("alias")
        alias.symlink_to(parent_inputs.parent)
        parent_inputs = alias / "inputs"
    reader, _ = _guide_commands(parent_inputs)
    judge = _Judge("BLOCK: no writer should run")
    result = await _run(ctx, build_bash_tool(), {"command": reader}, judge, judge)
    # A completed bash tool call reports the process status, not a tool error.
    assert result.details and result.details["exit_code"] == 1, _text(result)
    assert "AssertionError" in _text(result) and not judge.calls
    assert (Path(ctx.scratchpad_dir or "") / "verified.json").read_bytes() == b""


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
    lane: tuple[ToolContext, Path, Path], command: str, refusal: str
) -> None:
    ctx, folder, _ = lane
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


def test_isolated_python_hash_negative_controls_stay_high_or_critical(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    ctx, folder, stranger = lane
    own_pad = Path(ctx.scratchpad_dir or "")
    home = Path(ctx.cwd or "")
    env = {"HOME": str(home), "LOCAL_OPERATOR_SCRATCHPAD": str(own_pad), "PATH": "/usr/bin:/bin"}

    # Plant a symlink inside own scratchpad escaping to the child pad.
    escaped_link = own_pad / "escape"
    escaped_link.symlink_to(folder)

    def _rank(cmd: str) -> Risk:
        return classify_bash(
            cmd, cwd=str(home), env=env, scratchpad=str(own_pad), session_id=ctx.session_id
        ).risk

    # 1. Stranger's scratchpad stays HIGH even with isolated read-only hashlib.
    stranger_cmd = _isolated_read_and_hash(stranger, '"$LOCAL_OPERATOR_SCRATCHPAD/m.json"')
    assert _rank(stranger_cmd) is Risk.HIGH
    # 2. Without -I/-P, redirecting stdout to own pad stays HIGH (cwd import shadow defense).
    no_isolated = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/m.json"').replace(
        "python3 -I -c", "python3 -c", 1
    )
    assert _rank(no_isolated) is Risk.HIGH
    # 3. Redirecting stdout to a .py/.pth file inside own pad stays HIGH.
    py_redir = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/json.py"')
    pth_redir = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/a.pth"')
    assert _rank(py_redir) is Risk.HIGH
    assert _rank(pth_redir) is Risk.HIGH
    # 4. Redirecting through a symlink escaping own pad stays HIGH.
    escape_redir = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/escape/x.json"')
    assert _rank(escape_redir) is Risk.HIGH
    # 5. Redirecting directly into child's pad stays HIGH.
    child_redir = _isolated_read_and_hash(folder, shlex.quote(str(folder / "m.json")))
    assert _rank(child_redir) is Risk.HIGH
    # 6. Redirecting into own session evidence stays CRITICAL.
    asks_file = own_pad.parent / "asks.jsonl"
    assert _rank(_isolated_read_and_hash(folder, shlex.quote(str(asks_file)))) is Risk.CRITICAL
    # 7. Unsafe hashlib helpers (file_digest, new) and writes inside -I -c stay HIGH.
    assert (
        _rank(f'python3 -I -c \'import hashlib; print(hashlib.new("sha256", b"x"), "{folder}")\'')
        is Risk.HIGH
    )
    write_cmd = (
        f"python3 -I -c 'from pathlib import Path; "
        f'Path("{folder}/results.txt").write_text("x")\''
    )
    assert _rank(write_cmd) is Risk.HIGH
    assert (
        _rank(f"python3 -I -c 'from pathlib import Path; Path(\"{folder}/results.txt\").unlink()'")
        is Risk.HIGH
    )
    # 8. Earlier command before python3 -I -c keeps the proof off (HIGH).
    earlier_cmd = f'touch x; {_isolated_read_and_hash(folder, "$LOCAL_OPERATOR_SCRATCHPAD/m.json")}'
    assert _rank(earlier_cmd) is Risk.HIGH
    # 9. Startup env variable (PYTHONPATH) still keeps python3 -I -c at HIGH.
    env_with_pypath = {**env, "PYTHONPATH": str(home)}
    assert (
        classify_bash(
            _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/m.json"'),
            cwd=str(home),
            env=env_with_pypath,
            scratchpad=str(own_pad),
            session_id=ctx.session_id,
        ).risk
        is Risk.HIGH
    )


@pytest.mark.asyncio
async def test_unpicked_remote_and_declined_asks_never_mark_touch_operator_named(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    ctx, folder, stranger = lane
    session_dir = Path(ctx.scratchpad_dir or "").parent
    command = _incident_heredoc(folder)
    tool = build_bash_tool()
    fork = _Judge("BLOCK: fork must not run")

    # 1. Remote surface answer is never trusted as operator words and adds NOT consent.
    _record_ask(
        session_dir,
        "a-1111",
        f"Allow reading {folder}?",
        [{"label": "Allow"}, {"label": "Decline"}],
        answer="Allow",
        surface="remote",
        at_offset_ms=-30_000,
    )
    j1 = _Judge("BLOCK: remote not trusted")
    await _run(ctx, tool, {"command": command}, j1, fork)
    assert "<operator" not in j1.calls[-1][1]
    assert "operator named it: no" in j1.calls[-1][1]
    assert "NOT consent" in j1.calls[-1][1]

    # 2. Picked option naming ONLY a different path does not mark `folder` named.
    _record_ask(
        session_dir,
        "a-2222",
        "Which folder may I read?",
        [{"label": f"Allow reading {stranger}"}, {"label": f"Allow reading {folder}"}],
        answer=f"Allow reading {stranger}",
        surface="desktop",
        at_offset_ms=-20_000,
    )
    j2 = _Judge("BLOCK: unpicked path")
    await _run(ctx, tool, {"command": command}, j2, fork)
    assert "operator named it: no" in j2.calls[-1][1]

    # 3. Approving ask later superseded by a declined ask loses "operator named it: yes"
    #    and surfaces the decline as NOT consent.
    _record_ask(
        session_dir,
        "a-3333",
        f"Allow reading {folder}?",
        [{"label": "Allow"}, {"label": "Decline"}],
        answer="Allow",
        surface="desktop",
        at_offset_ms=-10_000,
    )
    _record_ask(
        session_dir,
        "a-4444",
        f"Allow reading {folder}?",
        [{"label": "Allow"}, {"label": "Decline"}],
        answer="Decline",
        surface="desktop",
        at_offset_ms=0,
    )
    j3 = _Judge("BLOCK: later declined")
    await _run(ctx, tool, {"command": command}, j3, fork)
    assert "operator named it: no" in j3.calls[-1][1]
    assert "a-4444" in j3.calls[-1][1] and "NOT consent" in j3.calls[-1][1]


def test_carve_out_narrowing_still_declines_and_read_only_never_settles_delete(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    ctx, folder, _ = lane
    # Subset narrowing still declines.
    for ans in (
        "Yes, only es",
        "Delete a only",
        "Only read it",
        "Yes, read-only for es only",
        "No, read-only",
        "Don't delete, read-only",
        "Yes, read-only, except secrets",
    ):
        assert provenance._answer_declines(ans, []), ans
    # Access-mode "read-only" survives _answer_declines, never settles deletes.
    for ans in ("Yes, read-only", "Approve read-only", "Yes, read only"):
        assert not provenance._answer_declines(ans, []), ans
    # Preview also shows truthful touch fact (never false critical/opaque text).
    own_pad = Path(ctx.scratchpad_dir or "")
    report = preview_tool_call(
        "bash",
        {"command": _incident_heredoc(folder)},
        ctx=None,
    )
    assert report.builtin_risk == "HIGH"
    from local_operator.guardrails.check import CallContext

    rich = preview_tool_call(
        "bash",
        {"command": _incident_heredoc(folder)},
        ctx=CallContext(
            cwd=ctx.cwd,
            env={"HOME": str(ctx.cwd), "LOCAL_OPERATOR_SCRATCHPAD": str(own_pad)},
            scratchpad=str(own_pad),
            session_id=ctx.session_id,
        ),
    )
    assert rich.builtin_risk == "HIGH"
    assert any("passed to python3" in f for f in rich.builtin_facts), rich.builtin_facts
    assert not any(
        "cannot be verified (unresolved, opaque or critical)" in f for f in rich.builtin_facts
    )


@pytest.mark.asyncio
async def test_read_only_ask_never_settles_destructive_delete_without_judge(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """R2-BLOCKER-1: approving a read-only ask ('Allow' / 'Approve' / picked
    'Allow reading <dir>') must never grant judge-free deterministic deletion."""
    ctx, folder, _ = lane
    home = Path(ctx.cwd or "")
    user_dir = home / "user_project"
    user_dir.mkdir()
    (user_dir / "keep.txt").write_text("keep")
    session_dir = Path(ctx.scratchpad_dir or "").parent

    # 1. Yes/no read ask answered "Allow"
    _record_ask(
        session_dir,
        "a-7001",
        f"Allow reading {folder} without changing it?",
        [{"label": "Allow"}, {"label": "Decline"}],
        answer="Allow",
        at_offset_ms=-30_000,
    )
    # 2. Picked option "Allow reading <user_dir>"
    _record_ask(
        session_dir,
        "a-7002",
        "Which directory may I read?",
        [{"label": f"Allow reading {user_dir}"}, {"label": "Decline"}],
        answer=f"Allow reading {user_dir}",
        at_offset_ms=-20_000,
    )
    # 3. Yes/no read-only ask answered "Approve" (both explicit and plain "Read <dir>?")
    _record_ask(
        session_dir,
        "a-7003",
        f"Read {folder} without changing it?",
        [{"label": "Approve"}, {"label": "Decline"}],
        answer="Approve",
        at_offset_ms=-15_000,
    )
    _record_ask(
        session_dir,
        "a-7004",
        f"Read {user_dir}?",
        [{"label": "Approve"}, {"label": "Decline"}],
        answer="Approve",
        at_offset_ms=-10_000,
    )
    for aid in ("a-7001", "a-7002", "a-7003", "a-7004"):
        w = provenance.verified_ask(ctx.session_id, aid)
        assert w is not None and w.approved == "" and w.firm == "", (aid, w)

    tool = build_bash_tool()
    for target in (folder, user_dir):
        blocker = _Judge("BLOCK: read approval does not authorize rm -rf")
        fork = _Judge("BLOCK: read approval does not authorize rm -rf")
        result = await _run(
            ctx, tool, {"command": f"rm -rf {shlex.quote(str(target))}"}, blocker, fork
        )
        assert result.is_error and "BLOCKED by guardrail dangerous-delete" in _text(result)
        assert len(blocker.calls) + len(fork.calls) == 1
        assert target.exists()


@pytest.mark.asyncio
async def test_desktop_pycache_prefix_allowed_under_isolated_flag_and_blocked_without(
    lane: tuple[ToolContext, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-BLOCKER-2: desktop sessions export PYTHONPYCACHEPREFIX +
    PYTHONDONTWRITEBYTECODE=1; python3 -I -c ignores PYTHONPYCACHEPREFIX so
    verified handoffs still run at Risk.LOW, while non--I/-E stays HIGH."""
    ctx, folder, _ = lane
    own_pad = Path(ctx.scratchpad_dir or "")
    home = Path(ctx.cwd or "")
    pycache = home / "pycache"
    pycache.mkdir()
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(pycache))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")

    command = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/manifest.json"')
    judge = _Judge("BLOCK: no judge should run under desktop PYTHONPYCACHEPREFIX + -I")
    fork = _Judge("BLOCK: no fork should run")
    result = await _run(ctx, build_bash_tool(), {"command": command}, judge, fork)
    assert not result.is_error, _text(result)
    assert judge.calls == [] and fork.calls == []
    manifest = json.loads((own_pad / "manifest.json").read_text())
    assert manifest == {"results.txt": hashlib.sha256(PAYLOAD).hexdigest()}

    # Without -I/-E, PYTHONPYCACHEPREFIX still fails closed at Risk.HIGH.
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_SCRATCHPAD": str(own_pad),
        "PATH": "/usr/bin:/bin",
        "PYTHONPYCACHEPREFIX": str(pycache),
    }
    plain = "python3 -c " f"'from pathlib import Path; print(Path({str(folder)!r}).exists())'"
    verdict = classify_bash(
        plain, cwd=str(home), env=env, scratchpad=str(own_pad), session_id=ctx.session_id
    )
    assert verdict.risk is Risk.HIGH
    assert any("start-up variable PYTHONPYCACHEPREFIX is set" in r for r in verdict.reasons)


def test_loop_fanout_and_spoofed_scratchpad_env_cannot_bypass_own_pad_redirect(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """R2-MAJOR-1 & R2-MINOR-1: for-loop redirect fan-out and spoofed
    LOCAL_OPERATOR_SCRATCHPAD stay Risk.HIGH with accurate gap text."""
    ctx, folder, _ = lane
    own_pad = Path(ctx.scratchpad_dir or "")
    home = Path(ctx.cwd or "")
    env = {"HOME": str(home), "LOCAL_OPERATOR_SCRATCHPAD": str(own_pad), "PATH": "/usr/bin:/bin"}
    snippet = (
        "python3 -I -c "
        f"'import hashlib; from pathlib import Path; print(Path({str(folder)!r}).exists())'"
    )

    for second_dst in ('"$LOCAL_OPERATOR_SCRATCHPAD/json.py"', '"$HOME/overwrite_me.txt"'):
        cmd = (
            f'for f in "$LOCAL_OPERATOR_SCRATCHPAD/m.json" {second_dst}; do {snippet} > "$f"; done'
        )
        verdict = classify_bash(
            cmd, cwd=str(home), env=env, scratchpad=str(own_pad), session_id=ctx.session_id
        )
        assert verdict.risk is Risk.HIGH, (cmd, verdict)
        assert any(
            "redirects outside this session's scratchpad or without -I/-P" in r
            for r in verdict.reasons
        ), verdict.reasons

    # Spoofed env LOCAL_OPERATOR_SCRATCHPAD pointing at child's pad is rejected
    # because resolve binds to the harness-verified scratchpad parameter.
    spoof_env = {**env, "LOCAL_OPERATOR_SCRATCHPAD": str(folder.parent)}
    spoof_cmd = _isolated_read_and_hash(folder, '"$LOCAL_OPERATOR_SCRATCHPAD/manifest.json"')
    spoof_verdict = classify_bash(
        spoof_cmd, cwd=str(home), env=spoof_env, scratchpad=str(own_pad), session_id=ctx.session_id
    )
    assert spoof_verdict.risk is Risk.HIGH, spoof_verdict


@pytest.mark.asyncio
async def test_symlinked_stranger_touch_target_never_inherits_child_approval(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """R2-MAJOR-2: passing <stranger>/link_to_child -> <child> must stay in
    truly_unverifiable rather than collapsing onto <child> and reporting
    'operator named it: yes'."""
    ctx, folder, stranger = lane
    root_dir = Path(ctx.scratchpad_dir or "").parent.parent / ROOT_PARENT
    _record_ask(
        root_dir,
        "a-8001",
        f"Allow reading {folder} without changing it?",
        [{"label": "Allow"}, {"label": "Decline"}],
        answer="Allow",
    )
    link_in_stranger = stranger / "link_to_child"
    link_in_stranger.symlink_to(folder)

    blocker = _Judge("BLOCK: stranger symlink operand not approved")
    fork = _Judge("BLOCK: fork must not run")
    result = await _run(
        ctx, build_bash_tool(), {"command": _incident_heredoc(link_in_stranger)}, blocker, fork
    )
    assert result.is_error and "BLOCKED by guardrail dangerous-delete" in _text(result)
    assert fork.calls == []
    prompt = blocker.calls[-1][1]
    assert f"{link_in_stranger}: cannot be verified (unresolved, opaque or critical)" in prompt
    assert f"{folder}: passed to python3" not in prompt
    assert "operator named it: yes" not in prompt


@pytest.mark.asyncio
async def test_ancestor_exact_approval_superseding_decline_permits_touch_fact(
    lane: tuple[ToolContext, Path, Path],
) -> None:
    """R2-MAJOR-3: an ancestor ask from lineage_asks() carries '(session <sid>)'
    on its label; _PathAskDecision.permits() must still match it when it
    supersedes an earlier decline."""
    ctx, folder, _ = lane
    parent_dir = Path(ctx.scratchpad_dir or "").parent
    root_dir = parent_dir.parent / ROOT_PARENT
    _record_ask(
        parent_dir,
        "a-6001",
        f"Delete {folder}?",
        [{"label": "Delete"}, {"label": "Keep"}],
        answer="Keep",
        at_offset_ms=-20_000,
    )
    _record_ask(
        root_dir,
        "a-6002",
        f"Delete {folder}?",
        [{"label": f"Delete {folder}"}, {"label": "Keep"}],
        answer=f"Delete {folder}",
        at_offset_ms=-5_000,
    )
    judge = _Judge("BLOCK: inspect prompt only")
    fork = _Judge("BLOCK: fork must not run")
    await _run(ctx, build_bash_tool(), {"command": _incident_heredoc(folder)}, judge, fork)
    assert fork.calls == []
    prompt = judge.calls[-1][1]
    assert (
        f"operator named it: yes (operator, answer to ask (session {ROOT_PARENT}) a-6002)" in prompt
    ), prompt
