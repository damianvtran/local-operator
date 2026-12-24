"""The in-session ``sessions`` tool against real substrates.

Modeled on ``test_send_tool.py``: the tool's own logic is never mocked. The
resolver, the registry, the session store and — for the spawn/resume tests —
the REAL nested CLI are exercised, because the tool's whole job is to hand the
CLI the right argv/environment and to report what the world then says. The few
doubles that exist are at process boundaries the product cannot be asked to
provide in a unit test (a launcher subprocess that must be timed, a stop ladder
whose waits are seconds long), and each one is named where it is used.

ISOLATION: every test monkeypatches ``HOME`` and ``LOCAL_OPERATOR_CONFIG_DIR``
to a ``tmp_path`` root, so nothing here can read or touch the operator's live
store. The spawn tests additionally unset every inherited ``CMUX_*``/``LOP_*``
name (the gate brief's rule: an inherited ``CMUX_WORKSPACE_ID`` once let a
headless test rename real cmux workspaces) and reap any worker they started,
scoped to the pid the run itself published — never a bare ``pgrep``.

Where a test says "real CLI", it means ``python -P -m local_operator.cli exec
…`` resolved from this worktree's interpreter, configured with
``hosting: test`` / ``model_name: mock`` so the run needs no network and ends
by itself.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from local_operator import session_lease
from local_operator.agent_shell import AGENT_SHELL_ENV, MAY_DELEGATE_ENV
from local_operator.harness.types import FAULT_INVALID_ARGUMENTS, FAULT_KEY, ToolContext
from local_operator.resume import (
    ORIGIN_AGENT_SHELL,
    ORIGIN_AGENT_WORKSTREAM,
    ORIGIN_SUBAGENT,
    is_user_session,
    mark_session_origin,
    write_session_title,
)
from local_operator.scratchpad import SCRATCHPAD_PATH_ENV
from local_operator.session import bulk_resume
from local_operator.session.archived import set_archived
from local_operator.session.attention import AttentionStore
from local_operator.session.bulk_resume import ResumeOutcome, ResumeSelection
from local_operator.session.runtime import control, registry
from local_operator.session.runtime.types import SessionRecord
from local_operator.tools import builtin
from local_operator.tools.builtin import (
    _SESSIONS_OP_FIELDS,
    _SESSIONS_TOOL_DESCRIPTION,
    SessionsParams,
    _describe_sessions_approval,
    _sessions_marker_extras,
    _sessions_open_argv,
    _sessions_open_body,
    _sessions_open_env,
    _sessions_published_pid,
    _sessions_tier,
    _sessions_validation_error,
    build_sessions_tool,
    execute_sessions,
    render_sessions_reference,
)
from local_operator.tools.registry import create_tools

REQUESTER_ID = "req000000001"
REQUESTER_NAME = "requester"


@pytest.fixture(autouse=True)
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A root of this test's own, and none of the harness's runtime identity.

    ``HOME`` moves too: the child CLI derives its cache and agent home from the
    real home when only the config override is set, and a test run must not
    leave either behind. The ``CMUX_*``/``LOP_*`` strip is the fleet rule for
    anything that boots product code — exec boots no TUI, but the rule is
    cheap and an inherited workspace id has cost this fleet before.
    """
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.delenv(SCRATCHPAD_PATH_ENV, raising=False)
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name, raising=False)
    return root


def _write_config(root: Path) -> None:
    """The mock hosting, so a spawned run needs no provider and ends by itself."""
    (root / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  hosting: test\n  model_name: mock\n", encoding="utf-8"
    )


def _session(root: Path, session_id: str, name: str) -> Path:
    """A real conversation directory: transcript, birth stamp and stored title.

    Written through the readers the listings use (``write_session_title`` rather
    than a hand-rolled sidecar) — the same rule ``test_agent_workstream.py``
    sets: a row that appears here appears because the product can name it.
    """
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    (directory / "transcript.jsonl").write_text(
        '{"id":"e1","ts":1,"type":"message",'
        '"payload":{"kind":"message","role":"user","content":[{"text":"go"}]}}\n',
        encoding="utf-8",
    )
    write_session_title(directory, name, user_set=False, past_names=[])
    return directory


def _requester(root: Path) -> Path:
    """The requesting session as a fan-out presents itself: a delegated child.

    Its own marker carries ``label``/``agent`` (what ``harness.subagent``
    writes) and its scratchpad path is what the spawned child reads to name
    the opener — the only source the stamp has for that identity.
    """
    requester = _session(root, REQUESTER_ID, REQUESTER_NAME)
    mark_session_origin(requester, ORIGIN_SUBAGENT, label="1428 review", agent="coder")
    (requester / "scratchpad").mkdir()
    return requester


def _context(root: Path, *, may_delegate: bool = True, **overrides: Any) -> ToolContext:
    fields: dict[str, Any] = {
        "cwd": str(root),
        "session_id": REQUESTER_ID,
        "scratchpad_dir": str(root / "sessions" / REQUESTER_ID / "scratchpad"),
        "subagent_launcher": lambda label, prompt, *, agent="task", **kwargs: "job-x",
        "may_delegate": may_delegate,
    }
    fields.update(overrides)
    return ToolContext(**fields)


def _publish_record(
    root: Path, session_id: str, name: str, *, pid: int | None = None, **overrides: Any
) -> SessionRecord:
    """Publish a real discovery record for the running test process.

    The test process's own pid is used so the record classifies as ``live`` —
    the same trick ``test_send_tool.py`` uses, and the reason its store is a
    ``tmp_path``: a record naming this pid must never be visible to anything
    outside the test's isolated root. ``pid`` overrides it for the one test
    that needs TWO live records at once (one pid, one record file — a second
    publish at the same pid would overwrite the first, not add to it).
    """
    record = SessionRecord(
        pid=os.getpid() if pid is None else pid,
        kind="tui",
        session_id=session_id,
        conversation_name=name,
        cwd=str(root),
        model_label="test/mock",
        control_port=1,
        control_key="k" * 32,
        started=True,
        **overrides,
    )
    registry.publish(record, root)
    return record


def _live_pid() -> "subprocess.Popen[bytes]":
    """A separate real process, so a record can name a live pid that is not
    this process's — two of these make two live records for one scan."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


async def _reap_worker(root: Path, session_id: str) -> None:
    """Stop a spawned worker this test started, if it is still alive.

    Scoped to the pid the run itself published for THIS session id in THIS
    root — the fleet rule that only pids we created may be signalled. A run
    that already finished has no record and needs nothing.
    """
    for rec, state in registry.scan(root):
        if rec.session_id != session_id or state not in ("live", "wedged"):
            continue
        try:
            os.kill(rec.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        for _ in range(50):
            try:
                os.kill(rec.pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.1)
        try:
            os.kill(rec.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return


# --- 1. the createIf gate, observed on the array the provider receives ------


def test_builder_returns_none_without_the_delegation_surface() -> None:
    assert build_sessions_tool(ToolContext(cwd=".")) is None


def test_a_launcher_context_builds_it() -> None:
    tool = build_sessions_tool(_context(Path(".")))
    assert tool is not None
    assert tool.name == "sessions"
    assert tool.approval_tier == "exec"
    assert tool.call_approval_tier is _sessions_tier
    assert tool.describe_approval is _describe_sessions_approval
    assert tool.concurrency == "exclusive"
    assert tool.interruptible is False
    assert tool.call_interruptible is builtin._sessions_interruptible


@pytest.mark.asyncio
async def test_session_controls_are_only_offered_and_callable_when_held(root: Path) -> None:
    control = AsyncMock()
    assert build_sessions_tool(ToolContext(session_control=control)) is None
    held = _context(root, session_control=control)
    plain = _context(root)
    # Alternate builds: pruning the schema for one context must not mutate another.
    for context, enabled in ((plain, False), (held, True), (plain, False)):
        (tool,) = create_tools(context, ["sessions"])
        fields = tool.parameters["properties"]
        result = await tool.execute("h", {"op": "help"}, None, None, context)
        assert not result.is_error and result.text == render_sessions_reference(tool)
        # 8 -> 9 KiB for pull/push (mesh file transfer S3): see the arithmetic in
        # ``test_the_reference_is_deterministic_bounded_and_never_raises``.
        assert len(result.text.encode()) <= 9 * 1024
        for op in ("goal", "loop"):
            assert (op in fields["op"]["enum"]) is enabled
            assert (op in fields["prompt"]["description"]) is enabled
            assert (op in tool.description) is enabled
            assert (f"`{op}` —" in result.text) is enabled
            if not enabled:
                denied = await tool.execute("x", {"op": op, "prompt": "go"}, None, None, context)
                assert denied.is_error and "The ops are" in denied.text
        for name in ("iterations", "stop"):
            assert (name in fields) is enabled
    control.assert_not_awaited()


@pytest.mark.parametrize(
    ("args", "action", "summary"),
    [
        ({"op": "goal"}, "status", "goal · status"),
        ({"op": "goal", "prompt": "Fix\n export ✓"}, "set", "goal · set · Fix export ✓"),
        ({"op": "loop"}, "status", "loop · status"),
        ({"op": "loop", "prompt": "--stop"}, "start", "loop · start · --stop"),
        ({"op": "loop", "prompt": "123"}, "start", "loop · start · 123"),
        ({"op": "loop", "iterations": 3}, "start", "loop · start · ×3"),
        ({"op": "loop", "stop": True}, "stop", "loop · stop"),
    ],
)
@pytest.mark.asyncio
async def test_session_control_dispatch_preserves_literal_intent_and_receipt(
    root: Path, args: dict[str, Any], action: str, summary: str
) -> None:
    receipt = {"status": "accepted", "revision": 7}
    control = AsyncMock(return_value=receipt)
    context = _context(root, session_control=control)
    (tool,) = create_tools(context, ["sessions"])
    assert _sessions_tier(args) == ("read" if action == "status" else "write")
    assert builtin._sessions_interruptible(args) is (action == "status")
    assert _describe_sessions_approval(args, ".") == summary
    result = await tool.execute("self", args, None, None, context)
    control.assert_awaited_once_with(
        args["op"], action, prompt=args.get("prompt"), iterations=args.get("iterations")
    )
    assert not result.is_error and result.details == receipt and json.loads(result.text) == receipt


@pytest.mark.asyncio
async def test_session_controls_refuse_mixed_empty_and_cross_session_inputs(root: Path) -> None:
    control = AsyncMock(side_effect=ValueError("Set a standing goal first"))
    context = _context(root, session_control=control)
    for op in ("goal", "loop"):
        for extra in (
            {"target": "other"},
            {"session": None},
            {"pid": 12},
            {"peer": "device"},
            {"prompt": " \n"},
            {"prompt": None},
            {"force": False},
            {"unknown": True},
            {"prompt": "draft", "iterations": 3},
            {"prompt": "draft", "stop": True},
        ):
            args = {"op": op, **extra}
            assert (await execute_sessions("x", args, context=context)).is_error, args
    for extra in (
        {"stop": False},
        {"stop": 1},
        {"stop": "true"},
        {"stop": True, "iterations": 2},
        *(
            {"iterations": value}
            for value in (None, 0, -1, True, 1.0, "3", builtin.MAX_LOOP_ITERATIONS + 1)
        ),
    ):
        args = {"op": "loop", **extra}
        assert (await execute_sessions("x", args, context=context)).is_error, args
    for op in ("goal", "list", "stop"):
        for field in ({"iterations": 1}, {"stop": True}):
            assert (await execute_sessions("x", {"op": op, **field}, context=context)).is_error
    control.assert_not_awaited()
    refused = await execute_sessions("x", {"op": "loop", "iterations": 1}, context=context)
    assert refused.is_error and refused.text == "Set a standing goal first"
    control.assert_awaited_once()


def test_default_set_drops_sessions_without_a_launcher_and_appends_it_with_one() -> None:
    without = [tool.name for tool in create_tools(ToolContext(cwd="."))]
    assert "sessions" not in without

    with_launcher = [
        tool.name
        for tool in create_tools(
            ToolContext(
                cwd=".",
                subagent_launcher=lambda label, prompt, *, agent="task", **kwargs: "j",
            )
        )
    ]
    # Appended after everything that existed when it landed: appending never
    # shifts the provider-visible array prefix the prompt cache keys on. Newer
    # appends may follow, and the unconditional tail since is wave 4 slice A's
    # `setting`, V2-4's `tags`, and `overview` (the current last; the
    # host-gated entries between them are absent in this environment).
    # `computer` is now always on (v2) and sits between `tags` and `overview`.
    assert with_launcher[-5:] == [
        "sessions",
        "setting",
        "tags",
        "computer",
        "overview",
    ]


# --- 2/3. spawn: argv + environment, asserted at the executor seam ----------


def _spawn_params(**overrides: Any) -> SessionsParams:
    fields: dict[str, Any] = {"op": "spawn", "prompt": "say hello", "name": "night-audit"}
    fields.update(overrides)
    return SessionsParams(**fields)


def test_spawn_argv_passes_workstream_by_default() -> None:
    argv = _sessions_open_argv(_spawn_params())
    assert argv[0] == "exec"
    assert "--background" in argv
    assert "--workstream" in argv
    assert argv[-2] == "--"
    assert argv[-1] == "say hello"


@pytest.mark.parametrize(
    ("selector", "provider", "model_id"),
    [
        ("openrouter/openai/gpt-6.1-sol", "openrouter", "openai/gpt-6.1-sol"),
        ("anthropic/claude-sonnet-5-5", "anthropic", "claude-sonnet-5-5"),
    ],
)
def test_spawn_argv_partitions_qualified_model_once(selector, provider, model_id) -> None:
    from local_operator.cli import build_cli_parser

    argv = _sessions_open_argv(_spawn_params(model=selector))
    assert "--hosting" in argv
    assert argv[argv.index("--hosting") + 1] == provider
    assert argv[argv.index("--model") + 1] == model_id
    parsed = build_cli_parser().parse_args(argv)
    assert parsed.hosting == provider and parsed.model == model_id


def test_spawn_argv_bare_model_preserves_configured_hosting() -> None:
    argv = _sessions_open_argv(_spawn_params(model="gpt-6.1-sol"))
    assert "--hosting" not in argv
    assert argv[argv.index("--model") + 1] == "gpt-6.1-sol"


def test_spawn_argv_ephemeral_is_the_explicit_opt_out() -> None:
    argv = _sessions_open_argv(_spawn_params(visibility="ephemeral"))
    assert "--workstream" not in argv


def test_spawn_argv_maps_the_optional_fields_and_shields_a_dash_prompt() -> None:
    argv = _sessions_open_argv(
        _spawn_params(
            prompt="-- verify everything",
            name="audit",
            team="release",
            profile="reviewer",
            model="anthropic/claude-sonnet-5",
        )
    )
    assert "--name" in argv and argv[argv.index("--name") + 1] == "audit"
    assert argv[argv.index("--team") + 1] == "release"
    assert argv[argv.index("--profile") + 1] == "reviewer"
    assert argv[argv.index("--hosting") + 1] == "anthropic"
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
    # The separator is what keeps a leading-dash prompt a prompt (argparse would
    # otherwise read it as the next option); checked against the real parser.
    assert argv[-2:] == ["--", "-- verify everything"]


def test_resume_argv_never_passes_workstream() -> None:
    argv = _sessions_open_argv(
        SessionsParams(op="resume", session="abcdef123456", prompt="continue"),
        resume_id="abcdef123456",
    )
    assert "--workstream" not in argv
    assert argv[argv.index("--resume") + 1] == "abcdef123456"
    assert argv[-2:] == ["--", "continue"]


def test_child_env_signs_the_marker_the_guard_reads(root: Path, monkeypatch: Any) -> None:
    ctx = _context(root)
    env = _sessions_open_env(ctx)
    assert env[AGENT_SHELL_ENV] == "1"
    assert env[MAY_DELEGATE_ENV] == "1"
    assert env[SCRATCHPAD_PATH_ENV] == str(root / "sessions" / REQUESTER_ID / "scratchpad")


def test_child_env_strips_inherited_caller_prefixes_but_keeps_injections(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller's session markers must never steer the spawned CLI.

    A live desktop-engaged runtime carries ``LOP_RUNTIME_ADOPT_SESSION``,
    ``LOP_RUNTIME_DEFER_MATERIALISE`` and ``LOP_MOBILE_CHILD_RESUME=<its own
    id>`` (measured on this host); inherited, they relax the child's resume
    rules and make it claim the CALLER's session to anything reading a
    process's environment. ``sdk._scoped_process_env`` strips the same two
    prefixes for its children and ``standby.CONTRACT_KEYS`` pins the warm-pool
    half of the rule — this test pins the third child-spawn path to it.
    """
    monkeypatch.setenv("LOP_RUNTIME_ADOPT_SESSION", "1")
    monkeypatch.setenv("LOP_RUNTIME_DEFER_MATERIALISE", "1")
    monkeypatch.setenv("LOP_MOBILE_CHILD_RESUME", REQUESTER_ID)
    monkeypatch.setenv("LOP_MOBILE_CHILD_PROVIDER", "deepseek")
    monkeypatch.setenv("CMUX_WORKSPACE_ID", "ws-caller")

    env = _sessions_open_env(_context(root))

    assert [name for name in env if name.startswith(("CMUX_", "LOP_"))] == []
    # The deliberate grants are untouched — including the names the child
    # contract is built from (LOCAL_OPERATOR_* is a different prefix).
    assert env[AGENT_SHELL_ENV] == "1"
    assert env[MAY_DELEGATE_ENV] == "1"
    assert env[SCRATCHPAD_PATH_ENV] == str(root / "sessions" / REQUESTER_ID / "scratchpad")
    assert "PATH" in env


def test_the_allowance_is_three_armed(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # may_delegate False, name NOT inherited -> not written at all: the name is
    # the mechanism, and a session that never had the allowance is not handed
    # its spelling (test_agent_shell_guard.py pins the same arms for bash).
    monkeypatch.delenv(MAY_DELEGATE_ENV, raising=False)
    env = _sessions_open_env(_context(root, may_delegate=False))
    assert MAY_DELEGATE_ENV not in env

    # may_delegate False, name inherited -> cleared, or the child would be
    # admitted on an allowance nobody granted it.
    monkeypatch.setenv(MAY_DELEGATE_ENV, "1")
    env = _sessions_open_env(_context(root, may_delegate=False))
    assert env[MAY_DELEGATE_ENV] == ""

    # A context that cannot answer (the loop with no host) fails closed —
    # and takes the same two arms as a False context, because the test
    # process's OWN environment decides which one applies (a run under a
    # delegating shell inherits the name; the runner must not smuggle it in).
    monkeypatch.delenv(MAY_DELEGATE_ENV, raising=False)
    env = _sessions_open_env(None)
    assert MAY_DELEGATE_ENV not in env


# --- the real nested CLI: spawn visible-by-default, ephemeral opt-out --------


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "mock", "test/mock"])
async def test_spawn_default_opens_a_listed_workstream(root: Path, model: str | None) -> None:
    """The incident fix, end to end: default spawn is listed with its opener.

    Real CLI, real store, test hosting. The receipt's job id and session id
    must round-trip against the durable ledger, and the run must be listed the
    moment it exists — that is the property the raw-CLI incident broke.
    """
    from local_operator.exec_mode import job_status

    _write_config(root)
    _requester(root)
    ctx = _context(root)

    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "say hello", "name": "visible-by-default", "model": model},
        None,
        None,
        ctx,
    )
    try:
        assert not result.is_error, result.text
        details = result.details or {}
        assert details["op"] == "spawn"
        assert details["origin"] == ORIGIN_AGENT_WORKSTREAM
        assert details["sidebar_visibility"] == "listed"
        session_id = str(details["session_id"])
        assert session_id
        assert details["job_id"]

        directory = root / "sessions" / session_id
        assert directory.is_dir()
        origin = json.loads((directory / "origin.json").read_text(encoding="utf-8"))
        assert origin["origin"] == ORIGIN_AGENT_WORKSTREAM
        assert origin["opened_by"]["session"] == REQUESTER_ID
        assert origin["opened_by"]["agent"] == "coder"
        assert is_user_session(directory)

        # The receipt is the ledger's own answer, not a second composition.
        ledger = job_status(str(details["job_id"]))
        assert ledger["session_id"] == session_id
    finally:
        await _reap_worker(root, str((result.details or {}).get("session_id") or ""))


@pytest.mark.asyncio
async def test_spawn_ephemeral_is_hidden_and_says_how_to_reach_it(root: Path) -> None:
    _write_config(root)
    _requester(root)
    ctx = _context(root)

    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "quick", "name": "throwaway", "visibility": "ephemeral"},
        None,
        None,
        ctx,
    )
    try:
        assert not result.is_error, result.text
        details = result.details or {}
        assert details["origin"] == ORIGIN_AGENT_SHELL
        assert details["sidebar_visibility"] == "hidden"
        directory = root / "sessions" / str(details["session_id"])
        assert json.loads((directory / "origin.json").read_text(encoding="utf-8"))["origin"] == (
            ORIGIN_AGENT_SHELL
        )
        assert not is_user_session(directory)
        # The receipt carries the way back for both sides.
        assert "lop exec --resume" in result.text
        assert "lop sessions" in result.text
    finally:
        await _reap_worker(root, str((result.details or {}).get("session_id") or ""))


@pytest.mark.asyncio
async def test_spawn_refused_without_the_allowance_creates_nothing(root: Path) -> None:
    """Guard passthrough: a session that may not delegate gets the CLI's own
    refusal, and the store is untouched — nothing was half-created."""
    _write_config(root)
    _requester(root)
    ctx = _context(root, may_delegate=False)
    # ``.``-filtered: a fresh store's config migration writes its
    # ``sessions/.local-operator-store`` marker before any guard runs, and the
    # claim under test is that no SESSION directory appears.
    before = sorted(p.name for p in (root / "sessions").iterdir() if not p.name.startswith("."))

    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "denied", "name": "never"}, None, None, ctx
    )

    assert result.is_error
    # The refusal arrives with the child's own logging in front of it (stderr
    # carries warnings), so it is contained in the text rather than leading it —
    # and it is the CLI's sentence, verbatim: the tool adds no predicate and
    # rewrites nothing.
    assert "exec failed:" in result.text
    assert "cannot open one" in result.text
    after = sorted(p.name for p in (root / "sessions").iterdir() if not p.name.startswith("."))
    assert after == before


# --- list / info ------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_reports_live_rows_and_details_carry_the_published_row(root: Path) -> None:
    from local_operator.info.collect import session_rows

    _session(root, "aaaa11112222", "stored-one")
    record = _publish_record(root, "bbbb33334444", "live-one")
    try:
        result = await execute_sessions("t", {"op": "list"}, None, None, _context(root))
        assert not result.is_error, result.text
        details = result.details or {}
        assert details["op"] == "list"
        assert details["count"] == 1 and details["total"] == 1
        assert "[live] live-one" in result.text
        assert "stored-one" not in result.text  # include_stored defaults off

        published = session_rows(root)
        mine = next(row for row in published if row["session_id"] == record.session_id)
        # Live-measurement fields (RSS, uptime, heartbeat age) move between two
        # scans of the SAME process; the listing's contract is the row SHAPE and
        # every stable field, so the volatile four are compared by presence and
        # everything else by value.
        volatile = {"rss_bytes", "footprint_bytes", "uptime_s", "heartbeat_age_s"}
        assert list(details["rows"][0]) == list(mine)  # pinned key order
        stable = {k: v for k, v in details["rows"][0].items() if k not in volatile}
        expected = {k: v for k, v in mine.items() if k not in volatile}
        assert stable == expected
    finally:
        registry.unpublish(record.pid, root)


@pytest.mark.asyncio
async def test_list_marks_the_callers_own_row_and_only_that_row(root: Path) -> None:
    """Self-identity: the caller's own row says ``(this session)``, in text.

    The incident: an agent read its own live row as a DIFFERENT session working
    the same topic, then spawned a duplicate. The marker is a text addend —
    ``details['rows']`` hands back the published dicts untouched (an existing
    test pins their key order, and no consumer should have to strip a display
    word out of machine data).
    """
    from local_operator.info.collect import session_rows

    _session(root, "aaaa11112222", "other-work")
    record = _publish_record(root, REQUESTER_ID, "the caller")
    try:
        result = await execute_sessions(
            "t", {"op": "list", "include_stored": True}, None, None, _context(root)
        )
        assert not result.is_error, result.text
        lines = result.text.splitlines()
        own_line = next(line for line in lines if REQUESTER_ID in line)
        other_line = next(line for line in lines if "aaaa11112222" in line)
        assert "(this session)" in own_line, result.text
        assert "(this session)" not in other_line, result.text

        rows = (result.details or {})["rows"]
        assert all("(this session)" not in str(row) for row in rows), rows
        published = {row["session_id"]: row for row in session_rows(root, include_stored=True)}
        assert [list(row) for row in rows] == [list(published[row["session_id"]]) for row in rows]
    finally:
        registry.unpublish(record.pid, root)


@pytest.mark.asyncio
async def test_list_include_stored_appends_stored_rows_as_stored(root: Path) -> None:
    _session(root, "aaaa11112222", "stored-one")
    result = await execute_sessions(
        "t", {"op": "list", "include_stored": True}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "[stored] stored-one" in result.text
    row = (result.details or {})["rows"][0]
    assert row["state"] == "stored"
    assert row["session_id"] == "aaaa11112222"
    # A stored row must not be dressed as a running one.
    assert "up " not in result.text


@pytest.mark.asyncio
async def test_a_legacy_stored_claim_never_reaches_the_machine_payload(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agent review round 1, F2: pin the rule at ASSEMBLY, not only in paint.

    ``details["rows"]`` carries the raw dicts the list op merged, so the three
    text renderers calling ``row_needs_claim`` was the only thing dropping a
    pre-correction peer's claim — a consumer reading the details saw it
    verbatim. This feeds a stored row with the legacy ``"ask"`` through the
    tool (its mesh answer stubbed at ``_mesh_op``) and asserts both halves:
    the text has no claim, and the machine payload says ``None``.
    """
    import local_operator.tools.builtin as builtin_module

    async def _fake_mesh_op(*_args: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
        return None, {
            "sessions": [
                {
                    "session_id": "cccc11112222",
                    "conversation_name": "legacy stored row",
                    "state": "stored",
                    "pending": "ask",
                    "locality": "remote",
                }
            ],
            "peers": {},
        }

    monkeypatch.setattr(builtin_module, "_mesh_op", _fake_mesh_op)
    result = await execute_sessions(
        "t", {"op": "list", "scope": "remote"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    rows = (result.details or {}).get("rows") or []
    assert rows and rows[0]["pending"] is None, rows
    assert "pending" not in result.text, result.text


@pytest.mark.asyncio
async def test_info_reports_origin_visibility_and_opener(root: Path) -> None:
    directory = _session(root, "cccc55556666", "stated")
    mark_session_origin(
        directory,
        ORIGIN_AGENT_WORKSTREAM,
        opened_by={"agent": "coder", "label": "1428 review", "session": REQUESTER_ID},
    )
    result = await execute_sessions(
        "t", {"op": "info", "target": "stated"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["session_id"] == "cccc55556666"
    assert details["session_origin"] == ORIGIN_AGENT_WORKSTREAM
    assert details["sidebar_visibility"] == "listed"
    assert details["opened_by"] == {
        "agent": "coder",
        "label": "1428 review",
        "session": REQUESTER_ID,
    }
    assert details["session_dir"] == str(directory)
    assert details["transcript_path"] == str(directory / "transcript.jsonl")
    assert "origin: agent-workstream" in result.text


@pytest.mark.asyncio
async def test_info_says_plainly_when_the_target_is_the_callers_own_session(root: Path) -> None:
    """``info`` on the caller's own id says so in words, and says nothing on a peer.

    A matching id and a matching title are still inferable as two facts rather
    than one identity, which is how the incident happened; the sentence removes
    the inference. The negative arm is load-bearing: `sessions` is a tool for
    OTHER sessions, so a self sentence on every row would be noise that trains
    the model to ignore it.
    """
    _session(root, REQUESTER_ID, "my own run")
    record = _publish_record(root, REQUESTER_ID, "my own run")
    other_id = "ffff00001111"
    _session(root, other_id, "someone else")
    try:
        own = await execute_sessions(
            "t", {"op": "info", "target": REQUESTER_ID}, None, None, _context(root)
        )
        assert not own.is_error, own.text
        assert (
            "This is YOUR session — the one you are running in. It is not a duplicate." in own.text
        ), own.text

        other = await execute_sessions(
            "t", {"op": "info", "target": other_id}, None, None, _context(root)
        )
        assert not other.is_error, other.text
        assert "This is YOUR session" not in other.text, other.text
    finally:
        registry.unpublish(record.pid, root)


@pytest.mark.asyncio
async def test_info_says_plainly_its_your_own_hidden_session(root: Path) -> None:
    """QA round 1, Q1: the disk-only arm carries the self sentence too.

    An ``agent-shell`` session is dropped from every listing scan at any limit,
    so ``info`` composes its answer from disk and never reaches the row-backed
    body where the sentence landed first. That is the shape an exec-shell agent
    runs as — and it is the one caller with no other surface identifying it.
    """
    directory = _session(root, REQUESTER_ID, "hidden own session")
    mark_session_origin(directory, ORIGIN_AGENT_SHELL)
    own = await execute_sessions(
        "t", {"op": "info", "session": REQUESTER_ID}, None, None, _context(root)
    )
    assert not own.is_error, own.text
    assert "origin: agent-shell" in own.text, own.text
    assert (
        "This is YOUR session — the one you are running in. It is not a duplicate." in own.text
    ), own.text

    other_id = "feedface0002"
    other_dir = _session(root, other_id, "hidden, not mine")
    mark_session_origin(other_dir, ORIGIN_AGENT_SHELL)
    other = await execute_sessions(
        "t", {"op": "info", "session": other_id}, None, None, _context(root)
    )
    assert not other.is_error, other.text
    assert "This is YOUR session" not in other.text, other.text


@pytest.mark.asyncio
async def test_info_describes_a_stored_hidden_session_from_disk(root: Path) -> None:
    """QA round 1, Q1: an ``agent-shell`` session is excluded from every
    listing scan at ANY limit, so ``info`` must compose from disk (marker
    extras + dir/transcript) instead of claiming a newest-first window it
    was never in. Addressed by exact id, the only address a hidden session
    has."""
    directory = _session(root, "hidden000001", "sneaky")
    mark_session_origin(directory, ORIGIN_AGENT_SHELL)
    result = await execute_sessions(
        "t", {"op": "info", "session": "hidden000001"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "hidden from every listing scan by its origin marker" in result.text
    assert "window" not in result.text
    details = result.details or {}
    assert details["sidebar_visibility"] == "hidden"
    assert details["session_origin"] == ORIGIN_AGENT_SHELL
    assert details["session_dir"] == str(directory)
    assert details["transcript_path"] == str(directory / "transcript.jsonl")
    assert details["listed"] is False


@pytest.mark.asyncio
async def test_info_names_the_archived_arm_instead_of_a_window(root: Path) -> None:
    """R-5: an archived id is dropped before the activity read, at ANY
    limit, so "past the newest-first window" is false for it. The sentence
    must name the archive arm — and keep the resume-by-id hint, which the
    archive docstring guarantees (an archived session still resolves by
    explicit id)."""
    _session(root, "archived0001", "filed away")
    assert set_archived(root, "archived0001", True)
    result = await execute_sessions(
        "t", {"op": "info", "session": "archived0001"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "archived — not offered in listings" in result.text
    assert "window" not in result.text
    assert "resumed by its exact session id" in result.text


@pytest.mark.asyncio
async def test_info_names_the_no_activity_arm_instead_of_a_window(root: Path) -> None:
    """R-5: a directory holding only created_at.json has no activity clock
    (the clock is the transcript and the mail spool), is never a listing row,
    and is not a resumable session — the sentence says that, and offers no
    resume hint, because there is nothing to reopen."""
    directory = root / "sessions" / "noactiv00001"
    directory.mkdir(parents=True)
    (directory / "created_at.json").write_text("{}\n", encoding="utf-8")
    result = await execute_sessions(
        "t", {"op": "info", "session": "noactiv00001"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "no recorded activity to list or resume it by" in result.text
    assert "window" not in result.text
    assert "resumed by its exact session id" not in result.text


@pytest.mark.asyncio
async def test_ambiguous_address_returns_the_shared_candidate_lines(root: Path) -> None:
    sleeper_a = _live_pid()
    sleeper_b = _live_pid()
    record_a = _publish_record(root, "dddd77778888", "twin one", pid=sleeper_a.pid)
    record_b = _publish_record(root, "eeee99990000", "twin two", pid=sleeper_b.pid)
    try:
        result = await execute_sessions(
            "t", {"op": "info", "target": "twin"}, None, None, _context(root)
        )
        assert result.is_error
        assert "2 sessions match; drop `target` and retry with pid=<n> instead" in result.text
        assert f"pid={record_a.pid}" in result.text and f"pid={record_b.pid}" in result.text
    finally:
        registry.unpublish(record_a.pid, root)
        registry.unpublish(record_b.pid, root)
        for sleeper in (sleeper_a, sleeper_b):
            sleeper.terminate()
            sleeper.wait(timeout=10)

    # The stored half disambiguates in its own grammar, with session ids.
    _session(root, "ffff11112222", "store twin A")
    _session(root, "ffff33334444", "store twin B")
    result = await execute_sessions(
        "t", {"op": "info", "target": "store twin"}, None, None, _context(root)
    )
    assert result.is_error
    assert "2 stored sessions match" in result.text
    assert "session=ffff11112222" in result.text and "session=ffff33334444" in result.text


@pytest.mark.asyncio
async def test_a_miss_names_both_searches(root: Path) -> None:
    result = await execute_sessions(
        "t", {"op": "info", "target": "nothing-here"}, None, None, _context(root)
    )
    assert result.is_error
    assert result.text == "no session matches 'nothing-here' (searched live and stored sessions)"


@pytest.mark.asyncio
async def test_list_query_uses_the_store_search(root: Path) -> None:
    _session(root, "aaaa11112222", "the shard report")
    result = await execute_sessions(
        "t", {"op": "list", "query": "shard"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "the shard report" in result.text
    assert "session aaaa11112222" in result.text
    assert "locates sessions, not positions" in result.text


@pytest.mark.asyncio
async def test_list_query_marks_the_callers_own_row(root: Path) -> None:
    """The ``query=`` view marks the same way as the plain listing.

    ``query`` is the other way an agent finds a session by name; leaving it
    unmarked would make it the one view where its own session is again
    indistinguishable from a peer whose title matches the same topic.
    """
    _session(root, REQUESTER_ID, "the caller's shard work")
    _session(root, "eeee99990000", "shard work elsewhere")
    result = await execute_sessions(
        "t", {"op": "list", "query": "shard"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    lines = result.text.splitlines()
    own_line = next(line for line in lines if REQUESTER_ID in line)
    other_line = next(line for line in lines if "eeee99990000" in line)
    assert "(this session)" in own_line, result.text
    assert "(this session)" not in other_line, result.text


# --- stop -------------------------------------------------------------------


def test_tier_table_is_per_op() -> None:
    assert _sessions_tier({"op": "list"}) == "read"
    assert _sessions_tier({"op": "info"}) == "read"
    assert _sessions_tier({"op": "peek"}) == "read"
    # ``help`` renders a fixed string and touches nothing; it must not prompt.
    assert _sessions_tier({"op": "help"}) == "read"
    assert _sessions_tier({"op": "spawn"}) == "write"
    assert _sessions_tier({"op": "resume"}) == "write"
    assert _sessions_tier({"op": "stop"}) == "exec"
    # An unknown op must never fold to a read.
    assert _sessions_tier({}) == "exec"


def test_describe_approval_sentences_are_pinned() -> None:
    assert _describe_sessions_approval(
        {"op": "spawn", "name": "night-audit", "prompt": "go"}, "."
    ) == ('open "night-audit" as a listed workstream: go')
    assert (
        _describe_sessions_approval(
            {"op": "spawn", "name": "x", "prompt": "go", "visibility": "ephemeral"}, "."
        )
        == 'open "x" as an ephemeral session: go'
    )
    assert (
        _describe_sessions_approval(
            {"op": "spawn", "prompt": "go", "team": "release", "profile": "coder"}, "."
        )
        == "open as a listed workstream (team release, profile coder): go"
    )
    # The stop prompt now states the idle-only precondition and the no-signal
    # promise, and the remote form states its own refusal instead of describing
    # an act that never happens (design round 1 D5, UX round 1 U3/U5).
    assert _describe_sessions_approval({"op": "stop", "pid": 48213}, ".") == (
        "stop pid 48213 if it is idle: releases the session lease and never signals; "
        "refused while it is working"
    )
    assert _describe_sessions_approval(
        {"op": "stop", "session": "s1", "peer": "cloud-node-1"}, "."
    ) == (
        "stop session s1 on cloud-node-1 if it is idle there: its device ends it only when "
        "it confirms it idle, and never signals; refused while it is working"
    )
    # Force with a peer is refused before anything is sent, so its prompt must not
    # promise the idle-only stop (UX round 1 U3 / QA QF2); the tier is unchanged.
    forced_peer = {"op": "stop", "session": "s1", "peer": "cloud-node-1", "force": True}
    assert _describe_sessions_approval(forced_peer, ".") == (
        "stop session s1 on cloud-node-1 with force: always refused — force is never "
        "sent to another device, so nothing will be sent"
    )
    assert _sessions_tier(forced_peer) == _sessions_tier({"op": "stop", "session": "s1"})
    assert _describe_sessions_approval({"op": "resume", "session": "abcdef123456"}, ".") == (
        "resume session abcdef123456: reopens its transcript headlessly"
    )
    assert _describe_sessions_approval({"op": "list"}, ".") == "list"
    # A MOVE IS DECIDED BY ITS TWO DIRECTORIES (agent review round 1, M1; UX round
    # 1, U2). Both are named, and a RELATIVE destination is resolved against the
    # session's own directory — the reading the op itself will use — because
    # "../dest" cannot be judged otherwise. The destination LEADS so a narrow card
    # cuts the source, not the decision (UX round 2, U12). These ``~/work`` paths
    # do not exist, and ``realpath`` leaves a missing path's spelling alone.
    # Round 3: the path starts within the first nine cells (U15, the 80x24 clamp),
    # no ``: `` precedes it so the receipt keeps it (U16), and the wording says the
    # move is pending (U16/U17).
    # Round 4 (design D9): the card promises the RESTART, not when it happens —
    # "after this turn" implied a schedule the idle predicate can defer, and with
    # nothing attached the session stops first.
    moved = (
        "move to ~/work/dest (now in ~/work/src) — the session restarts there; "
        "with nothing attached, it stops and resumes there on the next engage"
    )
    assert _describe_sessions_approval({"op": "move", "cwd": "~/work/dest"}, "~/work/src") == moved
    assert _describe_sessions_approval({"op": "move", "cwd": "../dest"}, "~/work/src") == moved
    assert ": " not in moved, "the receipt keeps what follows the first ': '"
    # U17: naming the current directory CANCELS; the card must not promise a restart.
    assert _describe_sessions_approval({"op": "move", "cwd": "."}, "~/work/src") == (
        "stay in ~/work/src — cancels any queued move; nothing restarts"
    )
    assert _describe_sessions_approval({"op": "move"}, "~/work/src") == (
        "move this session (now in ~/work/src): no destination was given"
    )


@pytest.mark.asyncio
async def test_stop_runs_the_graceful_ladder_only(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The target's pid must NOT be this process's: the tool runs inside the
    # caller's runtime, and a target naming our own pid is a self-stop, which
    # the tool refuses before the ladder (review round 1, R-2). A real live
    # subprocess makes the record "live" without being self.
    worker = _live_pid()
    record = _publish_record(root, "abcdabcdabcd", "stoppable", pid=worker.pid)
    captured: dict[str, Any] = {}

    class _Outcome:
        pid = record.pid
        session_id = record.session_id
        name = record.conversation_name
        method = "socket"
        wakes_dormant = 1
        monitors_dormant = 0
        # StopOutcome's own field, defaulted on the real class: a fake that omits
        # it makes the tool's receipt renderer the only caller that can see the
        # difference between a real outcome and this one.
        reason = ""
        line = 'stopped "stoppable" — 1 wake dormant until you reopen it'

    async def _fake_stop(target: Any, **kwargs: Any) -> Any:
        captured["target"] = target
        captured.update(kwargs)
        return _Outcome()

    monkeypatch.setattr(control, "stop_session", _fake_stop)
    try:
        result = await execute_sessions(
            "t", {"op": "stop", "session": record.session_id}, None, None, _context(root)
        )
        assert not result.is_error, result.text
        # The receipt leads; the second line names the cost and offers park
        # (2026-11-12 field gap: stops silently made wakes dormant).
        head, hint = result.text.split("\n", 1)
        assert head == _Outcome.line
        assert "DORMANT" in hint and "op='park'" in hint
        assert captured["target"] == record
        # v1 is the graceful ladder only: no SIGKILL from the tool, and the
        # marker records which front end asked.
        assert captured["force"] is False
        assert captured["graceful_only"] is True
        assert captured["timeout_s"] == control.DEFAULT_TIMEOUT_S
        assert captured["_command"] == "sessions tool"
        assert (result.details or {})["method"] == "socket"
    finally:
        registry.unpublish(record.pid, root)
        worker.terminate()
        worker.wait(timeout=10)


@pytest.mark.asyncio
async def test_stop_refuses_a_self_target_and_never_reaches_the_ladder(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-2: a stop resolving to THIS process is refused before the ladder.

    ``_publish_record`` defaults to this process's pid, so the record is
    exactly the shape a session's own registration takes — and the stop would
    socket-op, then signal, the very run making the call. "Nothing killed" is
    asserted as the ladder never being entered.
    """
    record = _publish_record(root, "self00000000", "self target")
    reached: list[Any] = []

    async def _must_not_run(target: Any, **kwargs: Any) -> Any:  # pragma: no cover
        reached.append(target)
        raise AssertionError("the stop ladder must not be reached for a self target")

    monkeypatch.setattr(control, "stop_session", _must_not_run)
    try:
        result = await execute_sessions(
            "t", {"op": "stop", "session": record.session_id}, None, None, _context(root)
        )
        assert result.is_error
        assert "cannot stop itself" in result.text
        assert reached == []
    finally:
        registry.unpublish(record.pid, root)


@pytest.mark.asyncio
async def test_stop_refuses_a_stored_session(root: Path) -> None:
    _session(root, "aaaa11112222", "sleeping")
    result = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa11112222"}, None, None, _context(root)
    )
    assert result.is_error
    assert "is not running" in result.text


# --- resume -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_of_a_hidden_session_keeps_its_stamp_and_says_so(root: Path) -> None:
    """``origin.json`` is immutable: a resume reports, never re-stamps."""
    _write_config(root)
    _requester(root)
    directory = _session(root, "aaaa11112222", "was hidden")
    mark_session_origin(directory, ORIGIN_AGENT_SHELL)
    before = (directory / "origin.json").read_bytes()

    result = await execute_sessions(
        "t",
        {"op": "resume", "session": "aaaa11112222", "prompt": "continue"},
        None,
        None,
        _context(root),
    )
    try:
        assert not result.is_error, result.text
        details = result.details or {}
        assert details["origin"] == ORIGIN_AGENT_SHELL
        assert details["sidebar_visibility"] == "hidden"
        assert details["visibility_changed"] is False
        assert "stays hidden" in result.text
        assert (directory / "origin.json").read_bytes() == before
    finally:
        await _reap_worker(root, str((result.details or {}).get("session_id") or "aaaa11112222"))


@pytest.mark.asyncio
async def test_resume_refuses_a_live_runtime_with_the_cli_sentence(root: Path) -> None:
    _write_config(root)
    _requester(root)
    directory = _session(root, "aaaa11112222", "held")
    lease = session_lease.acquire_session_lease(directory)
    before = sorted(p.name for p in (root / "sessions").iterdir() if not p.name.startswith("."))
    try:
        result = await execute_sessions(
            "t",
            {"op": "resume", "session": "aaaa11112222", "prompt": "continue"},
            None,
            None,
            _context(root),
        )
        assert result.is_error
        assert "is already open in another process" in result.text
        assert f"(pid {os.getpid()})" in result.text
        after = sorted(p.name for p in (root / "sessions").iterdir() if not p.name.startswith("."))
        assert after == before
    finally:
        lease.release()


@pytest.mark.asyncio
async def test_resume_refuses_a_self_target(root: Path) -> None:
    """R-2's resume arm: a live record naming this process is this session.

    ``resume`` reopens a stored/stopped conversation; one that is already
    live here has nothing to reopen, and the CLI never gets the dial.
    """
    record = _publish_record(root, "self11111111", "self target")
    try:
        result = await execute_sessions(
            "t",
            {"op": "resume", "session": record.session_id, "prompt": "continue"},
            None,
            None,
            _context(root),
        )
        assert result.is_error
        assert "cannot resume itself" in result.text
    finally:
        registry.unpublish(record.pid, root)


# --- receipts and schema budget ---------------------------------------------


def test_marker_extras_say_unknown_when_the_directory_is_missing(root: Path) -> None:
    """R-4: the unreadable arm must not assert a visibility it could not read."""
    extras = _sessions_marker_extras("000000000000")
    assert extras["session_dir"] is None
    assert extras["sidebar_visibility"] == "unknown"


def test_resume_receipt_spaces_the_id_once() -> None:
    """Q2: ``{label}`` ended with a space and ``{where}`` began with one, so
    the resume receipt shipped a double space ('reopened "held"  (session …)').

    Both branches are pinned — the fix shares one ``named``/``lead`` pair, and
    a regression in either spelling shows up here.
    """
    resume_text = _sessions_open_body(
        SessionsParams(op="resume", session="a1", prompt="go"),
        {
            "op": "resume",
            "name": "held",
            "session_id": "a1b2c3d4e5f6",
            "job_id": "j1",
            "origin": ORIGIN_AGENT_SHELL,
            "sidebar_visibility": "hidden",
        },
    )
    assert 'reopened "held" (session a1b2c3d4e5f6, job j1)' in resume_text
    assert '"held"  (' not in resume_text
    assert "  " not in resume_text
    unnamed_resume = _sessions_open_body(
        SessionsParams(op="resume", session="a1", prompt="go"),
        {
            "op": "resume",
            "session_id": "a1b2c3d4e5f6",
            "origin": ORIGIN_AGENT_SHELL,
            "sidebar_visibility": "hidden",
        },
    )
    assert "reopened (session a1b2c3d4e5f6)" in unnamed_resume
    assert "reopened  (" not in unnamed_resume
    assert "  " not in unnamed_resume
    spawn_text = _sessions_open_body(
        SessionsParams(op="spawn", prompt="go"),
        {
            "op": "spawn",
            "name": "w",
            "session_id": "s1",
            "sidebar_visibility": "listed",
            "origin": ORIGIN_AGENT_WORKSTREAM,
        },
    )
    assert 'opened "w" as a listed workstream (session s1, team: none)' in spawn_text
    unnamed = _sessions_open_body(
        SessionsParams(op="spawn", prompt="go"),
        {"op": "spawn", "session_id": "s1", "sidebar_visibility": "listed"},
    )
    assert "opened as a listed workstream" in unnamed
    assert "opened  as" not in unnamed


def test_published_pid_requires_the_record_to_name_our_session(root: Path) -> None:
    record = _publish_record(root, "abcdabcdabcd", "pidful")
    path = registry.record_path(record.pid, root)
    assert (
        _sessions_published_pid({"runtime_path": str(path), "session_id": record.session_id})
        == record.pid
    )
    # A recycled pid's leftover file must not be reported as this run's.
    assert (
        _sessions_published_pid({"runtime_path": str(path), "session_id": "othereid00000"}) is None
    )
    assert _sessions_published_pid({"session_id": record.session_id}) is None
    registry.unpublish(record.pid, root)


def test_validation_refusals_are_legible_and_per_op() -> None:
    assert _sessions_validation_error(SessionsParams(op="spawn")) == (
        "spawn needs `prompt`: the message the opened run executes. A headless exec "
        "refuses a prompt-less run the same way."
    )
    refusal = _sessions_validation_error(SessionsParams(op="spawn", prompt="go", background=False))
    assert refusal is not None and "not supported in v1" in refusal
    refusal = _sessions_validation_error(
        SessionsParams(op="resume", session="a", prompt="p", visibility="workstream")
    )
    assert refusal is not None and "never re-stamped" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="stop", prompt="p"))
    assert refusal is not None
    assert refusal.startswith("`prompt` applies to spawn/resume only. ")
    assert "`stop` takes: session|target|pid, peer, force." in refusal
    assert refusal.endswith("Call op='help' for the full per-op reference.")
    refusal = _sessions_validation_error(SessionsParams(op="list", session="a"))
    assert refusal is not None
    assert refusal.startswith("`session` does not apply to op='list' — it takes no address. ")
    assert "`list` takes: peer, scope, include_stored, limit, query, cursor." in refusal
    refusal = _sessions_validation_error(SessionsParams(op="spawn", prompt="go", target="x"))
    assert refusal is not None and "creates a new session" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="info"))
    assert refusal is not None and "exactly one of" in refusal


def test_schema_budget_is_measured_with_the_repos_own_ruler() -> None:
    """The design's §3.4 budget, re-measured for the peek surface (PR B).

    Ruler: ``compaction/tokens.count_text_tokens`` (cl100k_base via tiktoken,
    the repo's estimator and the one §3.4 was measured with); subject: the
    exact JSON the provider sees as the tool's ``parameters``.

    §14.6 locked the lifecycle tool at ≤700 tokens (shipped at 699 in PR A).
    The six peek window fields cannot fit under it: with their descriptions
    written lean the tool measures 945, and the 21-field floor with EVERY
    field description stripped is still 644 — holding 700 would mean shipping
    an undocumented schema. The ceiling below pins the measured figure with
    the same knife-edge headroom the 700 had; tighten it when the schema is
    trimmed, never widen it to admit a verbose field. (The CI-side cost of the
    same growth is the ratchet entry for PR B in
    ``scripts/bench_context_budget.py``.)

    RAISED 950 -> 1085 and 200 -> 231 for the bulk-resume SET form
    (``feat/sessions-bulk-resume-1001``), stated with the arithmetic because
    this guard exists to make copy growth an explicit decision. The change
    adds four boolean fields to the schema — ``paused``/``failed``/``all``
    (the selectors) and ``dry_run`` — plus the ``limit`` description's
    resume clause; measured on the merged tree with this test's own ruler:
    schema 949 -> 1,084 (+135: the five fields' names, titles, types,
    defaults and lean one-clause descriptions; a first draft with fuller
    descriptions measured 1,112 and was trimmed, which is the "never widen
    for verbosity" rule working), description 200 -> 230 (+30: the four new
    accepted inputs in the derived per-op summary, ~18, and the one prose
    clause naming the set form, ~12). The ceilings are the measured figures
    + 1, the knife-edge headroom the prior pin kept. The full vocabulary
    (what `paused` covers, the default cap, the dry-run preview) lives in
    the on-demand ``op='help'`` reference and the CLI's `--help`, which is
    where the budget wants it.

    RAISED 1085 -> 1099 for the role-word fix (``fix/role-word-recipient``).
    ``SessionsParams.target`` now states the two new rules the resolver applies
    — an exact name/id beats a substring, and a team role word is refused —
    which grew the derived ``parameters`` JSON by 14 tokens (1,084 -> 1,098
    measured with this test's own ruler; the ceiling is +1 over the measurement,
    as before). The tool DESCRIPTION is unchanged (230), because the statement
    belongs on the field it governs, not in the per-op summary. The full
    vocabulary stays in ``op='help'``.

    RAISED 1099 -> 1213 and 231 -> 273 for the mesh fields
    (``feat/sessions-remote-tools-b``): ``peer`` and ``scope`` add two
    properties to the schema (1,212 measured with this test's own ruler; their
    descriptions are the design §4 strings verbatim, drafted lean there), and
    the description gains §4's one mesh clause (272 measured — the derived
    per-op summary grows across five ops and the clause itself is one
    sentence). The ceilings are the measured figures + 1, the same knife-edge
    headroom as every pin above.
    """
    from local_operator.compaction.tokens import count_text_tokens
    from local_operator.tools.builtin import _SESSIONS_TOOL_DESCRIPTION

    params = json.dumps(SessionsParams.model_json_schema(), ensure_ascii=False)
    # LOH-11 adds one optional existing-category name list: 1267 measured
    # (54 tokens above 1213), with the same one-token headroom. No new tool.
    # RE-MEASURED for the own-cwd `move` op: one property (`cwd`) and one enum
    # word, 1313 measured with this test's own ruler after the field's prose was
    # trimmed to the start-context budget — pinned at 1314, the same one-token
    # headroom as every pin above rather than the cushion the untrimmed field
    # would have left.
    # RE-MEASURED for `park` (2026-11-12): one enum word plus the one clause
    # that tells it apart from `stop` ("keeps wakes/monitors armed") — 1326
    # measured with this test's own ruler, pinned at 1327 (one-token headroom).
    # The rest of park's contract lives in op='help', not the schema.
    # RE-MEASURED for `stop`'s `force` (runtime memory-runaway incident,
    # 2026-11-24): one boolean whose description was trimmed to its safety
    # clause ("operator-safety escalation (signals; cuts work)") — 1364 measured
    # with this test's own ruler, pinned at 1365 (one-token headroom). When it
    # is legitimate, and what the ladder does, live in op='help' and in every
    # refusal that names it.
    # RE-MEASURED for remote list paging (``fix/remote-session-list-paging``,
    # 2026-11-25): one optional ``cursor`` string ("list: footer's next-page
    # token.") — 1354 on origin/main, 1398 with it (+44: name, title,
    # anyOf/null/default plumbing and the one clause). Round-1 remediation (CI
    # ``context-budget`` red by 32) tightened other ``sessions`` clauses with no
    # change of meaning: 1379 measured with this test's own ruler, pinned at
    # 1380, one-token headroom. What a cursor is and when it is refused lives
    # in op='help' and in the footer that mints it.
    # RE-MEASURED for the peek search continuation (``scan_before``, #5064
    # review F3): one optional string whose clause is the five words naming the
    # value to paste ("peek: query's next_scan_before (search older).") — 1379
    # -> 1428 measured with this test's own ruler (+49, almost all the
    # name/title/anyOf/null/default plumbing every optional string pays; a
    # longer first clause measured 1429). Pinned at 1429, one-token headroom.
    # Its rules (needs `query`, a verbatim cursor) live in the validator's
    # refusals and the miss sentence that mints the value.
    # RE-MEASURED for ``pull``/``push`` (mesh file transfer S3): two enum words and ONE
    # optional string, ``path`` ("pull: file on `peer`; push: local file." — the first draft,
    # naming both pull forms, measured 1,480) — 1428 -> 1469 with this test's own ruler (+41,
    # the field's name/title/anyOf/null/default plumbing and its clause). Pinned at 1470,
    # one-token headroom. What each op accepts and the forms `path` takes live in op='help'
    # and in the refusals; the CI-side cost is the ratchet entry in
    # ``scripts/bench_context_budget.py``.
    assert count_text_tokens(params) <= 1470
    assert count_text_tokens(_SESSIONS_TOOL_DESCRIPTION) <= 273


# --- peek (PR B): bounded transcript inspection ------------------------------


def _synth_row(
    i: int,
    *,
    role: str | None = None,
    text: str | None = None,
    pad: int = 0,
) -> str:
    """One message row shaped like a real journal's, ~``pad`` bytes of filler."""
    role = role or ("user", "assistant", "tool")[i % 3]
    payload: dict[str, Any] = {
        "kind": "message",
        "role": role,
        "content": [{"text": text if text is not None else f"row {i} " + "x" * pad}],
    }
    if role == "assistant":
        payload["tool_calls"] = [{"name": "bash", "arguments": {"command": f"cmd {i}"}}]
    if role == "tool":
        payload["tool_name"] = "bash"
    return json.dumps({"id": f"{i:032x}", "ts": i, "type": "message", "payload": payload})


def _write_journal(root: Path, session_id: str, lines: list[str], *, title: str = "") -> Path:
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    (directory / "transcript.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if title:
        # A stored title keeps ``session_name`` off the transcript, so the
        # byte-counting instrument below sees only the peek read it measures.
        write_session_title(directory, title, user_set=False, past_names=[])
    return directory


def _big_journal(
    root: Path,
    session_id: str,
    *,
    rows: int,
    pad: int,
    custom_every: int = 0,
    needle: str = "",
    needle_row: int = -1,
) -> tuple[Path, list[str], list[str]]:
    """A large synthetic journal: (directory, row ids, raw lines).

    Rows are ~``pad`` bytes of filler so a whole-file parse is a byte count
    away from being detectable, and every ``custom_every``-th row appends a
    bookkeeping row — the shape that renders as NO step, which is what the
    step walks exist to tolerate. ``needle`` lands in row ``needle_row``.
    """
    lines: list[str] = []
    ids: list[str] = []
    for i in range(1, rows + 1):
        text = f"row {i} {needle} " + "x" * pad if needle and i == needle_row else None
        lines.append(_synth_row(i, text=text, pad=pad))
        ids.append(f"{i:032x}")
        if custom_every and i % custom_every == 0:
            lines.append(
                json.dumps(
                    {
                        "id": f"c{i:031x}",
                        "ts": i,
                        "type": "custom",
                        "payload": {
                            "kind": "custom",
                            "custom_type": "todo_snapshot",
                            "details": {"text": "t"},
                        },
                    }
                )
            )
    directory = _write_journal(root, session_id, lines, title=f"journal {session_id[:4]}")
    return directory, ids, lines


async def _peek(root: Path, case: dict[str, Any]) -> Any:
    return await execute_sessions("t", case, None, None, _context(root))


def _rows_in(text: str) -> set[int]:
    """The ``row N`` markers a rendered window actually shows.

    Bodies arrive through ``_clip``, which STRIPS, so "row 148 " loses its
    trailing space and a substring check on that space would be quietly wrong;
    the word-boundary digit run is the spelling that survives the strip.
    """
    return {int(match) for match in re.findall(r"row (\d+)\b", text)}


@pytest.mark.asyncio
async def test_peek_tail_read_cost_is_the_window_not_the_journal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§11.8's structural byte bound, pointed at the default peek read.

    The instrument is ``test_transcript.py``'s own ``_counted_reads`` — bytes
    handed OUT of ``Path.open`` for this one file, which no machine load can
    move — reused rather than re-written so the peek and the reader it rides
    are held to one ruler. A whole-file parse on this fixture reads ~7.7 MB;
    the bound below is the page plus two chunks. Can fail: make
    ``_peek_page_rows`` return ``10**9`` (the reader then walks the journal
    back to its start) and this test goes red on the byte count.
    """
    from local_operator.session import transcript as transcript_module
    from local_operator.tools.builtin import _peek_page_rows
    from tests.unit.session.test_transcript import _counted_reads

    directory, ids, lines = _big_journal(root, "aaaa11112222", rows=8000, pad=900, custom_every=10)
    path = directory / "transcript.jsonl"
    size = path.stat().st_size

    with _counted_reads(monkeypatch, path) as counted:
        result = await _peek(root, {"op": "peek", "session": "aaaa11112222"})
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["mode"] == "tail" and details["steps_shown"] == 12
    assert 8000 in _rows_in(result.text)  # the newest message row is the newest step
    assert details["has_older"] is True

    page_bytes = sum(len(line.encode("utf-8")) + 1 for line in lines[-_peek_page_rows(12) :])
    assert counted[0] <= page_bytes + 2 * transcript_module._BACKWARD_CHUNK_BYTES
    # ... and never anything like the journal, however long the journal is.
    assert counted[0] * 4 < size


@pytest.mark.asyncio
async def test_peek_head_read_cost_is_the_window_not_the_journal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The head read's bound, same instrument, bounded the other direction.

    The forward walker exists as a generator precisely so the caller's stop is
    the bound: this consumes the first rows and never walks the journal. Can
    fail: drop the stop condition in ``_peek_head`` (let the walker run to
    EOF) and the byte count grows to the journal's size.
    """
    from local_operator.session import transcript as transcript_module
    from tests.unit.session.test_transcript import _counted_reads

    directory, ids, lines = _big_journal(root, "bbbb22223333", rows=8000, pad=900, custom_every=10)
    path = directory / "transcript.jsonl"
    size = path.stat().st_size

    with _counted_reads(monkeypatch, path) as counted:
        result = await _peek(root, {"op": "peek", "session": "bbbb22223333", "head": 3})
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["mode"] == "head" and details["steps_shown"] == 3
    # The window is rows 1..3, oldest first. Asserting on "row 4" would be
    # WRONG to expect absent: it is the one-row lookahead consumed to answer
    # ``has_newer`` — consumed, but never rendered, so the shown rows are 1-3.
    assert _rows_in(result.text) == {1, 2, 3}

    head_bytes = sum(len(line.encode("utf-8")) + 1 for line in lines[:6])
    assert counted[0] <= head_bytes + 2 * transcript_module._BACKWARD_CHUNK_BYTES
    assert counted[0] * 4 < size


@pytest.mark.asyncio
async def test_peek_cursor_pages_round_trip_without_gaps_or_repeats(root: Path) -> None:
    """Two ``before_id`` pages chained through the footer's own cursor.

    The cursor must be the oldest SHOWN step, never the oldest row the walk
    read past while hunting for steps: a cursor into a row the caller never
    saw would make the next page skip everything between (the first draft did
    exactly that and skipped 36 rows on a dense page). The assertions below
    are the rows themselves, so a regression is named, not inferred.
    """
    directory, ids, _ = _big_journal(root, "cccc33334444", rows=200, pad=40)
    first = await _peek(root, {"op": "peek", "session": "cccc33334444", "before_id": ids[159]})
    assert not first.is_error, first.text
    # The 12 steps immediately before row 160, oldest→newest: rows 148..159.
    assert _rows_in(first.text) == set(range(148, 160))
    cursor = re.search(r"before_id=([0-9a-f]{32}) for earlier", first.text)
    assert cursor is not None, first.text
    assert cursor.group(1) == ids[147]  # the OLDEST SHOWN step, not ~ids[111]

    second = await _peek(
        root, {"op": "peek", "session": "cccc33334444", "before_id": cursor.group(1)}
    )
    assert not second.is_error, second.text
    assert _rows_in(second.text) == set(range(136, 148))


@pytest.mark.asyncio
async def test_sessions_peek_hides_the_account_notice_and_keeps_cursors_aligned(
    root: Path,
) -> None:
    """``sessions peek`` is model context too, and its cursors must not shift.

    Round 1, R1. The account-change notice names the account, and this surface
    rendered it as a ``system`` step — a sentence carrying an email, inside a tool
    result. It is not a step now, and because the window arithmetic counts with the
    SAME predicate (``_peek_message_entries``), the pages either side of a hidden
    row still meet exactly: no gap, no repeat, and the footer's cursor is the
    oldest SHOWN row rather than the oldest row the walk read past.

    The journal is 20 message rows with the notice between rows 8 and 9, and the
    page is anchored so the 12-step window STRADDLES it. Were the notice still a
    step, that window would begin at row 2 and carry the label — so the shown rows,
    the cursor and the absence of the label all discriminate.
    """
    from local_operator.harness.message_types import SESSION_BINDING_NOTICE_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.session.transcript import Transcript

    label = "bound-account@example.test"
    session_id = "eeee55556666"
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    # Seeded through the real writer: the hidden row must be the shape the
    # transcript actually persists, or the cell would prove nothing about it.
    journal = Transcript(directory)
    for i in range(1, 21):
        await journal.append_message(Message.user(f"row {i}"))
        if i == 8:
            await journal.append_message(
                CustomMessage(
                    custom_type=SESSION_BINDING_NOTICE_MESSAGE_TYPE,
                    attribution="system",
                    details={
                        "text": (
                            "[session credential] This session is now using " f"{label} on my-mac."
                        ),
                        "provider": "stub",
                        "owner_device": "d_local",
                        "credential_id": 125,
                    },
                ),
                preserve_mtime=True,
            )
    # A stored title keeps ``session_name`` (derived from the first message) out
    # of the header, exactly as ``_write_journal`` does for the other peek cells.
    write_session_title(directory, "journal eeee", user_set=False, past_names=[])
    ids = [
        entry.id
        for entry in journal.entries()
        if (entry.payload or {}).get("custom_type") != SESSION_BINDING_NOTICE_MESSAGE_TYPE
    ]
    assert len(ids) == 20

    tail = await _peek(root, {"op": "peek", "session": session_id, "steps": 3})
    assert not tail.is_error, tail.text
    assert label not in tail.text
    assert label not in json.dumps(tail.details or {})
    assert _rows_in(tail.text) == {18, 19, 20}
    assert (tail.details or {}).get("steps_shown") == 3

    # A 12-step window anchored at row 15 is rows 3..14 — the notice sits inside
    # it. Were it still a step, the window would begin at row 2 and carry the
    # label, which is what makes this page the discriminating one.
    first = await _peek(root, {"op": "peek", "session": session_id, "before_id": ids[14]})
    assert not first.is_error, first.text
    assert label not in first.text
    assert _rows_in(first.text) == set(range(3, 15))
    cursor = re.search(r"before_id=([0-9a-f]{32}) for earlier", first.text)
    assert cursor is not None, first.text
    assert cursor.group(1) == ids[2], "the cursor is the oldest SHOWN step, row 3"

    second = await _peek(root, {"op": "peek", "session": session_id, "before_id": cursor.group(1)})
    assert not second.is_error, second.text
    assert _rows_in(second.text) == {1, 2}

    # The digest counts the rows a reader can SEE: the hidden one is not a step.
    digest = await _peek(root, {"op": "peek", "session": session_id, "digest": True})
    assert not digest.is_error, digest.text
    assert label not in digest.text
    assert "20 steps seen" in digest.text


@pytest.mark.asyncio
async def test_peek_around_window_reports_both_edges(root: Path) -> None:
    directory, ids, _ = _big_journal(root, "dddd77778888", rows=100, pad=40)
    result = await _peek(root, {"op": "peek", "session": "dddd77778888", "around_id": ids[49]})
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["mode"] == "around" and details["steps_shown"] == 12
    assert details["has_older"] is True and details["has_newer"] is True
    assert 50 in _rows_in(result.text)  # the anchor itself is a step
    assert "before_id=" in result.text and "around_id=" in result.text


@pytest.mark.asyncio
async def test_peek_search_finds_a_deep_needle_within_the_budget(root: Path) -> None:
    """A needle ~3 MB deep is found, windowed, and its depth reported."""
    from local_operator.tools.builtin import _PEEK_SCAN_BYTES

    directory, ids, _ = _big_journal(
        root, "eeee44445555", rows=12000, pad=300, needle="needle-alpha", needle_row=6000
    )
    result = await _peek(root, {"op": "peek", "session": "eeee44445555", "query": "needle-alpha"})
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["mode"] == "search" and details["match_id"] == ids[5999]
    assert "needle-alpha" in result.text and "← match" in result.text
    # The depth is the point: a scan that stopped near EOF would report a few
    # KB; this one had to walk the ~2.8 MB above the needle.
    assert 2_000_000 <= details["scanned_bytes"] <= _PEEK_SCAN_BYTES


@pytest.mark.asyncio
async def test_peek_search_budget_is_a_depth_and_moves_with_the_needle(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prove-can-fail pair for the search budget (§11.9): same 64 KiB
    budget, needle at ~5 KB depth (hit, ``scanned_bytes`` under the cap) and
    the SAME fixture shape with the needle at ~330 KB depth (honest miss) —
    the miss message names the bound and a pointer to widen."""
    # The search lives in ``session/peek.py`` (shared with a mesh owner's
    # ``net_session_peek``), so the budget is patched where the walk reads it.
    from local_operator.session import peek as peek_module

    monkeypatch.setattr(peek_module, "_PEEK_SCAN_BYTES", 64 * 1024)

    _, shallow_ids, _ = _big_journal(
        root, "ffff66667777", rows=400, pad=900, needle="needle-shallow", needle_row=395
    )
    hit = await _peek(root, {"op": "peek", "session": "ffff66667777", "query": "needle-shallow"})
    assert not hit.is_error, hit.text
    assert (hit.details or {})["match_id"] == shallow_ids[394]
    assert (hit.details or {})["scanned_bytes"] < 64 * 1024

    _big_journal(root, "aaaa66667777", rows=400, pad=900, needle="needle-deep", needle_row=50)
    miss = await _peek(root, {"op": "peek", "session": "aaaa66667777", "query": "needle-deep"})
    assert not miss.is_error  # an honest miss is an ANSWER, not an error
    assert miss.text.startswith("no match for 'needle-deep'")
    assert "bounded" in miss.text and "around_id" in miss.text
    details = miss.details or {}
    assert details["steps_shown"] == 0
    assert 64 * 1024 <= details["scanned_bytes"] <= 64 * 1024 + 2000


@pytest.mark.asyncio
async def test_peek_search_cannot_use_a_refused_row_as_an_oracle(root: Path) -> None:
    """A query can neither print nor MATCH a row the peek refuses (QA r1, Q1).

    The step filter is what keeps the account label out of a peek. Testing the
    raw JSON of every row BEFORE that filter made the filter itself observable:
    a query for a substring of a label this surface never prints still answered
    yes/no, and QA rebuilt a whole email in 513 of them on `b6759d3be`. So a
    refused row may neither match nor become an anchor — and the second half of
    this cell proves the walk still finds a row it is allowed to show, which is
    what stops the fix from being "search nothing".
    """
    from local_operator.harness.message_types import SESSION_BINDING_NOTICE_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.session.transcript import Transcript

    label = "qa.alpha.operator@example.test"
    session_id = "eeee77778888"
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "created_at.json").write_text("1700000000.0", encoding="utf-8")
    journal = Transcript(directory)
    await journal.append_message(Message.user("an ordinary row about widgets"))
    await journal.append_message(
        CustomMessage(
            custom_type=SESSION_BINDING_NOTICE_MESSAGE_TYPE,
            attribution="system",
            details={
                "text": f"[session credential] This session is now using {label} on qa-node.",
                "provider": "stub",
                "owner_device": "d_local",
                "credential_id": 125,
            },
        ),
        preserve_mtime=True,
    )
    await journal.append_message(Message.user("another ordinary row"))
    write_session_title(directory, "oracle case", user_set=False, past_names=[])

    # A substring of the label the peek refuses to print: this must be a MISS.
    oracle = await _peek(root, {"op": "peek", "session": session_id, "query": "qa.alpha.operator"})
    assert not oracle.is_error, oracle.text
    assert oracle.text.startswith("no match for 'qa.alpha.operator'"), oracle.text
    assert (oracle.details or {})["steps_shown"] == 0
    assert label not in oracle.text and label not in json.dumps(oracle.details or {})
    # ...and it is not an anchor either, so the refusal cannot be walked around
    # one id at a time: the id the row really has finds no window of its own.
    refused_ids = [
        entry.id
        for entry in journal.entries()
        if (entry.payload or {}).get("custom_type") == SESSION_BINDING_NOTICE_MESSAGE_TYPE
    ]
    assert len(refused_ids) == 1
    around = await _peek(root, {"op": "peek", "session": session_id, "around_id": refused_ids[0]})
    assert not around.is_error, around.text
    assert label not in around.text and label not in json.dumps(around.details or {})

    # The control half: a row the peek MAY show is still found, and named.
    hit = await _peek(root, {"op": "peek", "session": session_id, "query": "about widgets"})
    assert not hit.is_error, hit.text
    assert (hit.details or {})["mode"] == "search"
    assert "about widgets" in hit.text and "← match" in hit.text


@pytest.mark.asyncio
async def test_peek_digest_shape_and_counts(root: Path) -> None:
    """§8.3: counts per kind, the newest ask/reply, the tool tail, ≤10 lines."""
    rows = [
        ("user", "add a retry budget to the flaky shard test"),
        ("assistant", "reading the shard report first"),
        ("tool", "exit code: 0"),
        ("assistant", "three retries in; the shard is green"),
        ("tool", "ran pytest -q"),
        ("user", "ship it"),
        ("tool", "wrote the file"),
        ("tool", "no output"),
    ]
    lines = [_synth_row(i, role=role, text=text) for i, (role, text) in enumerate(rows, 1)]
    _write_journal(root, "aaaa99990000", lines, title="digest case")

    result = await _peek(root, {"op": "peek", "session": "aaaa99990000", "digest": True})
    assert not result.is_error, result.text
    fold = result.text.splitlines()
    assert fold[0] == (
        "digest: 8 steps seen (user 2, assistant 2, tool 4) — stored; whole transcript"
    )
    assert fold[1] == "ask: ship it"
    assert fold[2] == "assistant: three retries in; the shard is green"
    assert fold[3:] == [
        "tool: bash · exit code: 0",
        "tool: bash · ran pytest -q",
        "tool: bash · wrote the file",
        "tool: bash · no output",
    ]
    assert len(fold) <= 10
    assert result.details == {
        "op": "peek",
        "mode": "digest",
        "session_id": "aaaa99990000",
        "steps_seen": 8,
        "tool_calls": 4,
        "has_older": False,
    }


@pytest.mark.asyncio
async def test_peek_digest_empty_and_one_turn_cases(root: Path) -> None:
    _write_journal(root, "bbbb99990000", [], title="empty")
    result = await _peek(root, {"op": "peek", "session": "bbbb99990000", "digest": True})
    assert not result.is_error, result.text
    assert result.text.startswith("digest: 0 steps seen")
    assert (result.details or {})["steps_seen"] == 0

    _write_journal(root, "cccc99990000", [_synth_row(1, role="user", text="hello")], title="one")
    result = await _peek(root, {"op": "peek", "session": "cccc99990000", "digest": True})
    assert not result.is_error, result.text
    assert result.text.splitlines() == [
        "digest: 1 steps seen (user 1, assistant 0, tool 0) — stored; whole transcript",
        "ask: hello",
    ]


@pytest.mark.asyncio
async def test_peek_output_budgets_are_guarded_by_char_proxy_and_tokens(root: Path) -> None:
    """§8.4's per-op output budgets, measured on each op's DEFAULT invocation.

    Ruler: the repo's own ``count_text_tokens`` (cl100k_base when tiktoken is
    installed, the chars/4 proxy otherwise — the fallback discipline
    ``compaction/tokens.py`` documents) plus the character proxy (4 chars per
    token). The peek fixture is the WORST default case — every step body at
    the 600-char clip cap — so the ceilings pin the maximum the default
    invocation can emit, not a friendly average. §8.4's figures are
    bodies-only approximations ("12 steps × ≤600 chars" is 7,200 chars ≈ 1,800
    tokens at the proxy, with no room for headings or the footer); the numbers
    below are this implementation's measured worst case (peek 8,385 chars /
    2,153 cl100k tokens; digest 817 / 241) with a small margin, and a
    regression that stops clipping or drops the digest's line cap goes red.
    ``stop`` is not measured: its body is the kill-switch ladder's own
    receipt painted verbatim, and the tool adds only a bounded ``waited`` list.
    """
    from local_operator.compaction.tokens import count_text_tokens
    from local_operator.tools.builtin import _sessions_open_body

    long_body = (
        "The frobnicator test failed on shard 3. Running pytest -q tests/unit/tools "
        "-x gave an exit code of 1 after 42 seconds.\n"
    ) * 30
    long_body = (long_body * 4)[:2000]
    rows = [_synth_row(i, text=long_body) for i in range(1, 31)]
    _write_journal(root, "dddd99990000", rows, title="budget")

    result = await _peek(root, {"op": "peek", "session": "dddd99990000"})
    assert not result.is_error, result.text
    assert "chars elided" in result.text  # the clip is real, not assumed
    assert len(result.text) <= 8_600
    assert count_text_tokens(result.text) <= 2_400

    result = await _peek(root, {"op": "peek", "session": "dddd99990000", "digest": True})
    assert not result.is_error, result.text
    assert len(result.text.splitlines()) <= 10
    assert len(result.text) <= 900
    assert count_text_tokens(result.text) <= 300

    # The lifecycle ops' rows of the same table, measured the same way: a real
    # list over one live + one stored row, one info read, and the two receipts
    # through their own body builder.
    _publish_record(root, "dddd99990000", "budget", pid=os.getpid())
    _write_journal(
        root, "eeee99990000", [_synth_row(1, role="user", text="stored row")], title="stored"
    )
    result = await _peek(root, {"op": "list", "include_stored": True, "limit": 5})
    assert not result.is_error, result.text
    assert len(result.text) <= 2_400 and count_text_tokens(result.text) <= 600

    result = await _peek(root, {"op": "info", "session": "dddd99990000"})
    assert not result.is_error, result.text
    assert len(result.text) <= 800 and count_text_tokens(result.text) <= 200

    receipt = _sessions_open_body(
        _spawn_params(),
        {
            "session_id": "a1b2c3d4e5f6",
            "job_id": "3f9c2b17",
            "name": "night-audit",
            "state": "starting",
            "origin": "agent-workstream",
            "sidebar_visibility": "listed",
            "opener": {"agent": "coder", "label": "sessions-PR-B", "session": "0b39"},
        },
    )
    assert len(receipt) <= 480 and count_text_tokens(receipt) <= 120


@pytest.mark.asyncio
async def test_peek_spill_fit_on_an_oversize_window(root: Path) -> None:
    """§14.7, verified: spill_truncate applies cleanly to peek bodies at these
    sizes. UNCLAMPED bodies (≤600 chars — no clamp marker) fit inline for the
    default 12-step window; the moment any body needs the marker, the max-fill
    default can cross the 8 KiB tool limit and then spills — the DESIGNED
    handling (§8.4's budget vs the tool limit), not a bug, and both directions
    are pinned below. A 50-step window is over the limit by construction; its
    handle's byte count is the FULL body, never the raw ~32 KB."""
    rows = [_synth_row(i, text="s" * 600) for i in range(1, 61)]
    _write_journal(root, "ffff99990011", rows, title="spill case")

    small = await _peek(root, {"op": "peek", "session": "ffff99990011"})
    assert not small.is_error, small.text
    assert "spill" not in (small.details or {})
    assert len(small.text) < 8 * 1024

    # The same default window over bodies that need the clamp marker — the
    # budget test's own multiline fixture (its line structure is what pushes
    # the raw body past 8 KiB: clipped head + marker + tail, indented per
    # line). The result arrives elided around a handle: the claim above, locked.
    long_body = (
        "The frobnicator test failed on shard 3. Running pytest -q tests/unit/tools "
        "-x gave an exit code of 1 after 42 seconds.\n"
    ) * 30
    long_body = (long_body * 4)[:2000]
    clipped_rows = [_synth_row(i, text=long_body) for i in range(1, 61)]
    _write_journal(root, "ffff99990012", clipped_rows, title="spill clip case")
    clipped = await _peek(root, {"op": "peek", "session": "ffff99990012"})
    assert not clipped.is_error, clipped.text
    assert "spill" in (clipped.details or {})
    assert len(clipped.text) < 9_000

    big = await _peek(root, {"op": "peek", "session": "ffff99990011", "steps": 50})
    assert not big.is_error, big.text
    spill = (big.details or {}).get("spill")
    assert spill is not None and spill["handle"].startswith("spill://")
    assert spill["bytes"] > 20_000  # the body it replaced is the raw 50-step window
    assert len(big.text) < 9_000  # the elided body, never the raw ~32k


@pytest.mark.asyncio
async def test_peek_empty_transcript_reports_no_steps(root: Path) -> None:
    _write_journal(root, "ffff99990000", [], title="empty")
    result = await _peek(root, {"op": "peek", "session": "ffff99990000"})
    assert not result.is_error, result.text
    assert "no steps yet" in result.text
    assert (result.details or {})["steps_shown"] == 0


@pytest.mark.asyncio
async def test_peek_refuses_unknown_ids_and_a_missing_transcript(root: Path) -> None:
    _write_journal(root, "aaaa77778888", [_synth_row(1, role="user", text="hi")], title="t")

    result = await _peek(root, {"op": "peek", "session": "aaaa77778888", "before_id": "f" * 32})
    assert result.is_error and "no transcript entry with id" in result.text

    result = await _peek(root, {"op": "peek", "session": "aaaa77778888", "around_id": "f" * 32})
    assert result.is_error and "no transcript entry with id" in result.text

    result = await _peek(
        root, {"op": "peek", "session": "aaaa77778888", "query": "([", "regex": True}
    )
    # R-5: malformed arguments carry the fault marker, the shape `read`'s
    # spill-search and `grep` use for the same class ("invalid regex '<p>': …").
    from local_operator.harness.types import FAULT_INVALID_ARGUMENTS, FAULT_KEY

    assert result.is_error is True
    assert result.text.startswith("invalid regex '([':")
    assert (result.details or {})[FAULT_KEY] == FAULT_INVALID_ARGUMENTS

    (root / "sessions" / "bbbb77778888").mkdir(parents=True)
    result = await _peek(root, {"op": "peek", "session": "bbbb77778888"})
    assert result.is_error and "has no transcript to peek at" in result.text


@pytest.mark.asyncio
async def test_peek_regex_query_is_compiled_stripped_like_the_needle(root: Path) -> None:
    """R-6: the executor's pre-compiled pattern is the SAME stripped spelling
    the needle path (and validation, and the footer) uses. Pre-R-5 the search
    compiled the stripped needle itself, so a padded regex query used to match
    what literal mode matches; the move to an executor-side compile must not
    change that. Padded and unpadded regex stay in agreement, and literal mode
    is the control they both answer to."""
    rows = [_synth_row(i, text=f"row {i} " + "x" * 30) for i in range(1, 61)]
    rows[29] = _synth_row(30, text="row 30 the flaky shard needs a retry budget")
    _write_journal(root, "aaaa88889999", rows, title="padded regex")

    padded = await _peek(
        root,
        {
            "op": "peek",
            "session": "aaaa88889999",
            "query": "  flaky .*budget  ",
            "regex": True,
        },
    )
    assert not padded.is_error, padded.text
    assert (padded.details or {})["match_id"] == f"{30:032x}"

    control = await _peek(
        root, {"op": "peek", "session": "aaaa88889999", "query": "flaky .*budget", "regex": True}
    )
    assert not control.is_error, control.text
    assert (control.details or {})["match_id"] == f"{30:032x}"

    literal = await _peek(
        root, {"op": "peek", "session": "aaaa88889999", "query": "  flaky shard needs  "}
    )
    assert not literal.is_error, literal.text
    assert (literal.details or {})["match_id"] == f"{30:032x}"


def test_peek_scan_budget_matches_the_readers_cursor_window() -> None:
    """§8.1's "the same budget": the search's cap and the reader's own
    16 MiB cursor window are one number, pinned so they cannot drift apart."""
    from local_operator.session import transcript as transcript_module
    from local_operator.tools.builtin import _PEEK_SCAN_BYTES

    assert _PEEK_SCAN_BYTES == transcript_module._PAGE_LOCATE_WINDOW_BYTES


def test_peek_validation_refusals_are_legible() -> None:
    refusal = _sessions_validation_error(SessionsParams(op="peek", target="x", steps=5, head=3))
    assert refusal is not None and "one window at a time" in refusal
    refusal = _sessions_validation_error(
        SessionsParams(op="peek", target="x", steps=5, before_id="a")
    )
    assert refusal is not None and "one window at a time" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="peek", target="x", regex=True))
    assert refusal == "`regex` needs `query`: it selects how the query matches."
    # R-1: the regex-without-query refusal is hoisted above the digest branch,
    # so the one shape that used to slip through — a digest folds no query —
    # is refused like every other regex-without-query call.
    refusal = _sessions_validation_error(
        SessionsParams(op="peek", target="x", digest=True, regex=True)
    )
    assert refusal == "`regex` needs `query`: it selects how the query matches."
    refusal = _sessions_validation_error(
        SessionsParams(op="peek", target="x", digest=True, steps=4)
    )
    assert refusal is not None and "drop `steps`" in refusal
    refusal = _sessions_validation_error(
        SessionsParams(op="peek", target="x", digest=True, query="q")
    )
    assert refusal is not None and "different reads" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="peek", target="x", query="q", head=3))
    assert refusal is not None and "`steps=N` around the match" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="peek", target="x", steps=0))
    assert refusal == "`steps` needs a count of at least 1."
    refusal = _sessions_validation_error(SessionsParams(op="peek", target="x", head=51))
    assert refusal is not None and "too many for one peek (max 50)" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="peek", target="x", before_id="  "))
    assert refusal == "`before_id` needs the entry id an earlier peek returned."
    # The window fields are peek-only, and the refusal says so rather than
    # misdirecting the caller at another op.
    refusal = _sessions_validation_error(SessionsParams(op="info", target="x", steps=4))
    assert refusal is not None
    assert refusal.startswith("`steps` applies to op='peek' only. ")
    assert "`info` takes: session|target|pid, peer." in refusal


# ---------------------------------------------------------------------------
# The incident's contracts: the advertisement, the refusals, the receipt
# ---------------------------------------------------------------------------


def test_the_description_advertises_every_ops_accepted_set() -> None:
    """Text-vs-table drift guard, in BOTH directions.

    The per-op summary is DERIVED from ``_SESSIONS_OP_FIELDS``; this test
    re-derives the advertised set from the rendered text and demands it EQUAL
    the table's — a field added to one without the other, a name in the text
    no op takes, or an op missing from either, fails here instead of in a
    caller's retry loop (the incident was thirteen of those).
    """
    from typing import get_args

    literal_ops = tuple(get_args(SessionsParams.model_fields["op"].annotation))
    assert set(literal_ops) == set(_SESSIONS_OP_FIELDS)
    for op, fields in _SESSIONS_OP_FIELDS.items():
        match = re.search(
            rf"(?:^|; |— ){re.escape(op)}: ([^;.]+?)(?:;|\.)", _SESSIONS_TOOL_DESCRIPTION
        )
        assert match is not None, f"{op} is missing from the description's per-op summary"
        listed = {part for part in re.split(r"[|, ]+", match.group(1)) if part}
        expected = fields - {"op"}
        assert listed == expected or (not expected and listed == {"none"})


def _spawn_section(body: str) -> str:
    """The guide's ``### Spawn inputs`` section, or ``""`` when it is gone."""
    section = re.search(r"^### Spawn inputs$", body, re.M)
    if section is None:
        return ""
    rest = body[section.end() :]
    end = re.search(r"^#{2,3} ", rest, re.M)
    return rest[: end.start()] if end else rest


def _undocumented_spawn_fields(body: str) -> list[str]:
    """Spawn fields with no ``| `field` |`` ROW in the guide's spawn table.

    ROW-anchored, not a substring of the section: the ``profile`` row's prose
    names ``team`` (they share the one agent slot), so a substring test stayed
    green while the ``team`` row itself was deleted — the one field this change
    exists to document (agent review round 1, R1).
    """
    section = _spawn_section(body)
    return [
        field
        for field in sorted(_SESSIONS_OP_FIELDS["spawn"] - {"op"})
        if not re.search(rf"^\| `{field}` \|", section, re.M)
    ]


def test_the_sessions_guide_spawn_section_documents_every_accepted_field() -> None:
    """The guide is hand-written; the accepted set is derived — so pin them together.

    `sessions` `op='spawn'` accepts a field the description advertises, and the
    guide's `### Spawn inputs` section is what a model reads before passing one.
    A field added to `SessionsParams` (and therefore to
    ``_SESSIONS_OP_FIELDS['spawn']``) that nobody wrote into the guide is a
    silent documentation drop — the same class of drift the description test
    above pins for the advertisement, one surface further out.
    """
    from local_operator.guides.discovery import discover_guides

    guide = next(item for item in discover_guides() if item.name == "sessions")
    body = guide.file_path.read_text(encoding="utf-8", errors="replace")
    assert _spawn_section(body), "the sessions guide has no '### Spawn inputs' section"
    missing = _undocumented_spawn_fields(body)
    assert (
        not missing
    ), f"spawn accepts these fields but the guide's spawn table has no row for them: {missing}"


def test_the_spawn_field_guard_fails_for_every_deleted_row() -> None:
    """The MUTATION CONTROL for the guard above (agent review round 1, R1).

    Deleting one field's row must be DETECTED — for EVERY field. A scratch copy
    of the guide's text is mutated per field and the guard re-run, which is the
    promise the substring version could not keep. The real guide is never
    touched, and ``== [field]`` also proves one deletion names exactly the one
    field (a guard that reported everything would be useless in a failure).
    """
    from local_operator.guides.discovery import discover_guides

    guide = next(item for item in discover_guides() if item.name == "sessions")
    body = guide.file_path.read_text(encoding="utf-8", errors="replace")
    section = _spawn_section(body)
    assert section and not _undocumented_spawn_fields(body)
    start = body.index(section)
    for field in sorted(_SESSIONS_OP_FIELDS["spawn"] - {"op"}):
        mutated_section = re.sub(rf"^\| `{field}` \|.*\n", "", section, count=1, flags=re.M)
        assert mutated_section != section, f"the row pattern missed {field!r}"
        mutated = body[:start] + mutated_section + body[start + len(section) :]
        assert _undocumented_spawn_fields(mutated) == [field], field


def test_the_reference_is_deterministic_bounded_and_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The renderer contract the audit lane's ``read tool://sessions`` serves:
    same bytes on every call, bounded, and a fallback instead of a raise."""

    first = render_sessions_reference(controls=True)
    assert first == render_sessions_reference(controls=True)
    # RAISED 8 -> 9 KiB for ``pull``/``push`` (mesh file transfer S3), with the arithmetic:
    # the reference measured 7,671 bytes on main (controls held; 6,926 without) against the
    # 8,192 cap, which left 521 bytes for two ops. The initial 1,442-byte addition
    # shrank by 79 bytes when help clarified conflict handling and link refusals:
    # 9,034 bytes (8,289 without controls), 182 bytes below the 9 KiB cap. This is
    # ON-DEMAND ``op='help'`` text, not the always-loaded schema (pinned above).
    assert len(first.encode()) <= 9 * 1024, "the shared reference must stay under its 9 KiB cap"
    for op in _SESSIONS_OP_FIELDS:
        assert f"`{op}` —" in first

    import local_operator.tools.builtin as builtin

    def boom(*, controls: bool) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(builtin, "_sessions_reference_body", boom)
    fallback = render_sessions_reference()
    assert "reference unavailable" in fallback
    assert "sessions" in fallback


def test_the_reference_derives_the_peek_bound_from_the_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3 (agent review round 1): the one enumerable bound is generated.

    The renderer reads ``comms.PEEK_MAX_STEPS`` at call time, so a changed
    constant changes the help text — the drift this replaces was a hand copy
    that would have kept saying 50.
    """
    import local_operator.harness.comms as comms

    assert f"max {comms.PEEK_MAX_STEPS} steps" in render_sessions_reference()
    monkeypatch.setattr(comms, "PEEK_MAX_STEPS", 41)
    assert "max 41 steps" in render_sessions_reference()


@pytest.mark.asyncio
async def test_help_returns_the_reference_and_refuses_an_address() -> None:
    """``help``: read-tier, no address, and the same bytes as the renderer."""
    result = await execute_sessions("t", {"op": "help"}, None, None, None)
    assert not result.is_error, result.text
    assert result.text == render_sessions_reference()
    # Local-only fields must not be silently ignored by an addressed peer.
    assert (
        "`include_stored` widens only the local half and is refused beside `peer`/`scope='remote'`."
        in result.text
    )

    refusal = await execute_sessions("t", {"op": "help", "session": "a1"}, None, None, None)
    assert refusal.is_error
    assert refusal.text.startswith("`session` does not apply to op='help' — it takes no address. ")
    assert "`help` takes no extra params." in refusal.text
    assert refusal.text.endswith("Call op='help' for the full per-op reference.")


@pytest.mark.asyncio
async def test_a_stray_parameter_refusal_names_the_ops_accepted_set() -> None:
    """The incident's exact call: ``timeout_ms`` on ``resume``.

    The refusal must name the op's accepted set and the help route, in the
    message the model reads — not only the field that was wrong.
    """
    result = await execute_sessions(
        "t",
        {"op": "resume", "session": "x", "prompt": "y", "timeout_ms": 1},
        None,
        None,
        None,
    )
    assert result.is_error
    assert result.text == (
        "`timeout_ms` is not a sessions parameter. `resume` takes: "
        "session|target|pid, peer, prompt, background, paused, failed, all, dry_run, limit. "
        "Call op='help' for the full per-op reference."
    )
    assert (result.details or {}).get(FAULT_KEY) == FAULT_INVALID_ARGUMENTS

    # When the op itself is unusable the clause degrades to the op list rather
    # than guessing one op's set, and the other errors keep the generic lines.
    mixed = await execute_sessions("t", {"op": "bogus", "timeout_ms": 1}, None, None, None)
    assert mixed.is_error
    assert mixed.text.startswith("invalid arguments:")
    assert (
        "The ops are list, info, spawn, resume, stop, park, peek, pull, push, move, help."
        in mixed.text
    )


@pytest.mark.asyncio
async def test_resume_receipt_claims_live_only_when_the_job_went_live(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running ledger means the reopen receipt; the id alone does not."""
    _requester(root)
    _session(root, "aaaa11112222", "stopped once")

    async def fake_launch(argv: list[str], env: dict[str, str], cwd: str | None):
        return 0, "Background job cafebabe0001: running (execution receipt)\n"

    def fake_status(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
        return {
            "id": job_id,
            "status": "running",
            "session_id": "aaaa11112222",
            "log": str(root / "logs" / "exec-live.log"),
        }

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", fake_launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", fake_status)
    monkeypatch.setattr("local_operator.tools.builtin.SESSIONS_READY_GRACE_S", 0.05)

    result = await execute_sessions(
        "t",
        {"op": "resume", "session": "aaaa11112222", "prompt": "continue"},
        None,
        None,
        _context(root),
    )

    assert not result.is_error, result.text
    assert result.text.startswith("reopened")
    assert (result.details or {}).get("readiness") == "live"


@pytest.mark.asyncio
async def test_a_resume_job_that_died_before_going_live_is_a_loud_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The silent no-op class, refused loudly: job dead, session never live.

    The answer must carry the worker's own last log line, the log path, and
    the CLI fallback for the exact session — not a "reopened" receipt.
    """
    _requester(root)
    _session(root, "aaaa11112222", "stopped once")
    log = root / "logs" / "exec-dead.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "# local-operator exec background job\nRuntimeError: provider exploded\n",
        encoding="utf-8",
    )

    async def fake_launch(argv: list[str], env: dict[str, str], cwd: str | None):
        return 0, "Background job deadbeef0001: failed (execution receipt)\n"

    def fake_status(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
        return {"id": job_id, "status": "failed", "log": str(log)}

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", fake_launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", fake_status)
    monkeypatch.setattr("local_operator.tools.builtin.SESSIONS_READY_GRACE_S", 0.05)

    result = await execute_sessions(
        "t",
        {"op": "resume", "session": "aaaa11112222", "prompt": "continue"},
        None,
        None,
        _context(root),
    )

    assert result.is_error
    assert "did not become a live session (failed)" in result.text
    assert "RuntimeError: provider exploded" in result.text
    assert str(log) in result.text
    assert "`lop exec --resume aaaa11112222 --background`" in result.text


@pytest.mark.asyncio
async def test_a_still_starting_resume_reports_starting_not_reopened(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No published session within the grace: the honest starting receipt."""
    _requester(root)
    _session(root, "aaaa11112222", "stopped once")

    async def fake_launch(argv: list[str], env: dict[str, str], cwd: str | None):
        return 0, "Background job feedface0001: starting (execution receipt)\n"

    def fake_status(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
        return {"id": job_id, "status": "starting"}

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", fake_launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", fake_status)
    monkeypatch.setattr("local_operator.tools.builtin.SESSIONS_READY_GRACE_S", 0.05)

    result = await execute_sessions(
        "t",
        {"op": "resume", "session": "aaaa11112222", "prompt": "continue"},
        None,
        None,
        _context(root),
    )

    assert not result.is_error, result.text
    assert result.text.startswith("reopen requested")
    assert "still starting" in result.text
    assert "`lop exec --status feedface0001`" in result.text
    # The owner's acceptance: a resume that did not start says NOT STARTED,
    # and names no model, because no run exists yet to have used one.
    assert "NOT STARTED" in result.text
    assert " model" not in result.text
    assert (result.details or {}).get("readiness") == "starting"


@pytest.mark.parametrize(
    ("status", "op", "expected_route"),
    [
        ("cancelled", "resume", "Retry with `lop exec --resume aaaa11112222 --background`"),
        ("interrupted", "resume", "Retry with `lop exec --resume aaaa11112222 --background`"),
        ("", "resume", "Retry with `lop exec --resume aaaa11112222 --background`"),
        ("failed", "spawn", "Follow up with `lop exec --status feedface0001`"),
        ("cancelled", "spawn", "Follow up with `lop exec --status feedface0001`"),
        ("", "spawn", "Follow up with `lop exec --status feedface0001`"),
    ],
)
@pytest.mark.asyncio
async def test_every_dead_or_missing_ledger_arm_is_loud_with_its_own_route(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    op: str,
    expected_route: str,
) -> None:
    """M2 (agent review round 1): every terminal/missing arm, both ops, pinned.

    ``failed``, live and starting have their own tests above; this table covers
    what they did NOT pin: ``cancelled``/``interrupted`` and the
    no-ledger-record wording, plus the spawn path's route — a status read is
    not a retry, so its verb differs (N1).
    """
    _requester(root)
    if op == "resume":
        _session(root, "aaaa11112222", "stopped once")
    log = root / "logs" / "exec-dead.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("ValueError: worker exploded\n", encoding="utf-8")

    async def fake_launch(argv: list[str], env: dict[str, str], cwd: str | None):
        return 0, "Background job feedface0001: starting (execution receipt)\n"

    def fake_status(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
        return {"id": job_id, "status": status, "log": str(log)}

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", fake_launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", fake_status)
    monkeypatch.setattr("local_operator.tools.builtin.SESSIONS_READY_GRACE_S", 0.05)

    params: dict[str, Any] = {"op": op, "prompt": "continue"}
    if op == "resume":
        params["session"] = "aaaa11112222"
    result = await execute_sessions("t", params, None, None, _context(root))

    expected_outcome = status or "no ledger record"
    assert result.is_error
    assert f"did not become a live session ({expected_outcome})" in result.text
    assert "ValueError: worker exploded" in result.text
    assert expected_route in result.text
    assert "`lop sessions`" in result.text


@pytest.mark.asyncio
async def test_resume_of_a_stopped_session_really_relaunches(root: Path) -> None:
    """The before/after proof against the REAL CLI and ledger, in-process.

    "Stopped" maps onto this codebase's own vocabulary (no runtime record; the
    stored row's ``state: "stored"``): the run must go live on the ledger and
    the transcript must GROW — a receipt alone is not a relaunch.
    """
    from local_operator.exec_mode import job_status

    _write_config(root)
    _requester(root)
    directory = _session(root, "resumed00001", "stopped once")
    before = (directory / "transcript.jsonl").read_text(encoding="utf-8").count("\n")
    try:
        result = await execute_sessions(
            "t",
            {"op": "resume", "session": "resumed00001", "prompt": "continue"},
            None,
            None,
            _context(root),
        )
        assert not result.is_error, result.text
        job = str((result.details or {})["job_id"])

        deadline = time.monotonic() + 120.0
        grew = False
        state: dict[str, Any] = {}
        while time.monotonic() < deadline:
            state = job_status(job)
            after = (directory / "transcript.jsonl").read_text(encoding="utf-8").count("\n")
            grew = grew or after > before
            status = str(state.get("status") or "")
            if status in ("failed", "cancelled", "interrupted"):
                break
            if grew and status in ("running", "succeeded", "completed"):
                break
            await asyncio.sleep(0.5)

        assert grew, "the resumed run wrote nothing to the transcript; ledger: " + repr(state)
        assert str(state.get("status")) in ("running", "succeeded", "completed"), state
    finally:
        await _reap_worker(root, "resumed00001")


@pytest.mark.asyncio
async def test_resume_resolves_an_archived_session_by_exact_id(root: Path) -> None:
    """Archive is the nearest real state to the operator's "disposed": hidden
    from LISTINGS, and the archive contract keeps exact-id resolution — resume
    through the tool must honor that, and the receipt must not claim more."""
    _write_config(root)
    _requester(root)
    _session(root, "archived0009", "filed away")
    assert set_archived(root, "archived0009", True)
    try:
        result = await execute_sessions(
            "t",
            {"op": "resume", "session": "archived0009", "prompt": "continue"},
            None,
            None,
            _context(root),
        )
        assert not result.is_error, result.text
        assert "reopen" in result.text
    finally:
        await _reap_worker(root, "archived0009")


# --- bulk resume: the SET form of `resume` (2026-10-01) ----------------------


@pytest.mark.asyncio
async def test_a_set_selection_refuses_an_address(root: Path) -> None:
    """A set and an address are two different requests; composing is a typo."""
    result = await execute_sessions(
        "t",
        {"op": "resume", "paused": True, "session": "aaaa11112222"},
        None,
        None,
        _context(root),
    )
    assert result.is_error
    assert "a set selection takes no `session`" in result.text


@pytest.mark.asyncio
async def test_set_fields_are_refused_on_other_ops(root: Path) -> None:
    result = await execute_sessions("t", {"op": "list", "paused": True}, None, None, _context(root))
    assert result.is_error
    assert "`paused` applies to op='resume' only." in result.text


@pytest.mark.asyncio
async def test_dry_run_needs_a_set_selection(root: Path) -> None:
    result = await execute_sessions(
        "t",
        {"op": "resume", "session": "aaaa11112222", "prompt": "go", "dry_run": True},
        None,
        None,
        _context(root),
    )
    assert result.is_error
    assert "`dry_run` needs a set selection" in result.text


@pytest.mark.asyncio
async def test_a_set_selection_needs_no_prompt_but_rejects_a_blank_one(root: Path) -> None:
    # A blank prompt IS refused — an explicit empty message is a misspelled
    # intent, not "use the default".
    blank = await execute_sessions(
        "t",
        {"op": "resume", "paused": True, "prompt": "   "},
        None,
        None,
        _context(root),
    )
    assert blank.is_error
    assert "must be a non-empty message when given" in blank.text
    # With no prompt at all it reaches execution; an empty store answers
    # "nothing started" (not an error) — the mock-free half of the contract.
    empty = await execute_sessions(
        "t", {"op": "resume", "paused": True}, None, None, _context(root)
    )
    assert not empty.is_error
    assert "no stored sessions match" in empty.text


def test_the_batch_approval_description_names_the_sets_and_the_commitment(
    root: Path,
) -> None:
    described = _describe_sessions_approval(
        {"op": "resume", "paused": True, "failed": True, "limit": 10}, str(root)
    )
    assert described == (
        "resume the paused + failed session set, cap 10: starts one headless "
        "run per selected session"
    )
    dry = _describe_sessions_approval({"op": "resume", "all": True, "dry_run": True}, str(root))
    assert dry == "review the all stored session set: resumes nothing (dry run)"
    # All wins (review round 1, m3): the approval names the selection the
    # selector actually makes, not the combination that was passed.
    combined = _describe_sessions_approval({"op": "resume", "paused": True, "all": True}, str(root))
    assert combined == (
        "resume the all stored session set: starts one headless run per selected session"
    )
    # The single form's sentence is untouched.
    single = _describe_sessions_approval(
        {"op": "resume", "session": "aaaa11112222", "prompt": "go"}, str(root)
    )
    assert single == "resume session aaaa11112222: reopens its transcript headlessly"


@pytest.mark.asyncio
async def test_the_batch_summary_renders_per_session_outcomes(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The set form renders one line per session plus the counts and details."""

    def fake_select(*args: Any, **kwargs: Any) -> ResumeSelection:
        return ResumeSelection(
            sessions=(("sess-ok", 1.0), ("sess-bad", 2.0)), matched=5, kinds=frozenset()
        )

    async def fake_run(rows: Any, **kwargs: Any) -> list[ResumeOutcome]:
        assert [r[0] for r in rows] == ["sess-ok", "sess-bad"]
        return [
            ResumeOutcome(
                session_id="sess-ok", name="ok one", ok=True, status="running", job_id="j1"
            ),
            ResumeOutcome(
                session_id="sess-bad",
                name="bad one",
                ok=False,
                status="failed",
                job_id="j2",
                detail="worker died: model exploded",
            ),
        ]

    monkeypatch.setattr(bulk_resume, "select_resume_candidates", fake_select)
    monkeypatch.setattr(bulk_resume, "live_session_ids", lambda root: set())
    monkeypatch.setattr(bulk_resume, "resume_sessions", fake_run)

    result = await execute_sessions(
        "t", {"op": "resume", "paused": True, "limit": 3}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "2 session(s) — 1 ok, 1 failed, 0 unresolved" in result.text
    assert '- ok    sess-ok  "ok one"  (running, job j1)' in result.text
    assert '- FAIL  sess-bad  "bad one"  — worker died: model exploded' in result.text
    assert "newest 2 of 5 matched" in result.text
    details = result.details or {}
    assert details["batch"] is True and details["count"] == 2
    assert details["sessions"][1]["session_id"] == "sess-bad"


@pytest.mark.asyncio
async def test_a_dry_run_beside_all_names_the_all_selection(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3 (review round 1): the tool's dry-run text follows the selection."""

    def fake_select(*args: Any, **kwargs: Any) -> ResumeSelection:
        return ResumeSelection(sessions=(("sess-x", 1.0),), matched=1, kinds=frozenset())

    monkeypatch.setattr(bulk_resume, "select_resume_candidates", fake_select)
    monkeypatch.setattr(bulk_resume, "live_session_ids", lambda root: set())

    result = await execute_sessions(
        "t",
        {"op": "resume", "failed": True, "all": True, "dry_run": True},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    assert "resume set (all)" in result.text
    assert "failed+all" not in result.text


@pytest.mark.asyncio
async def test_resume_set_form_really_reopens_each_session(root: Path) -> None:
    """The REAL path: two paused sessions, one `resume(paused=True)` call.

    Real nested CLI children on mock hosting, like the single-resume tests:
    the tool's job is to hand each child the right argv and environment, and
    only a real run proves the whole batch wiring.
    """
    _write_config(root)
    _requester(root)
    for session_id, name in (("bulk00000001", "bulk one"), ("bulk00000002", "bulk two")):
        _session(root, session_id, name)
    store = AttentionStore(root / "attention.db")
    for session_id in ("bulk00000001", "bulk00000002"):
        store.publish(
            f"session/{session_id}",
            str(uuid.uuid4()),
            f"e-{session_id}",
            "interrupted",
            reason="seed",
        )
    try:
        result = await execute_sessions(
            "t", {"op": "resume", "paused": True}, None, None, _context(root)
        )
        assert not result.is_error, result.text
        details = result.details or {}
        assert details.get("batch") is True
        assert details.get("count") == 2, result.text
        assert details.get("ok") == 2, result.text
    finally:
        for session_id in ("bulk00000001", "bulk00000002"):
            await _reap_worker(root, session_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["info", "resume", "stop", "peek"])
async def test_a_role_word_address_is_refused_for_every_target_op(
    op: str, root: Path, tmp_path: Path
) -> None:
    """All four address-bearing ops inherit the guard.

    ``stop`` is the one that makes this a SAFETY pin rather than a nicety: the
    substring tier would have ended the unrelated session whose title merely
    contains the word. ``info``/``peek`` would have described it as the target;
    ``resume`` would have reopened it.
    """
    from local_operator.teams import TeamEditFields, TeamRegistry

    teams = TeamRegistry(tmp_path)
    teams.create_team(TeamEditFields(name="lopdev", manager="manager"))
    record = _publish_record(root, "dddd77778888", "Article-search campaigns: manager")
    try:
        args: dict[str, Any] = {"op": op, "target": "manager"}
        if op == "resume":
            args["prompt"] = "go"
        result = await execute_sessions("t", args, None, None, _context(root, team_registry=teams))
        assert result.is_error
        assert "is a team role (roles on: lopdev), not a session address" in result.text
        # Not the no-match form: that phrasing would send the caller to the
        # stored half, where a namesake could be acted on instead.
        assert "no live session matches" not in result.text
        assert "no session matches" not in result.text
    finally:
        registry.unpublish(record.pid, root)


# ---------------------------------------------------------------------------
# PR-B: the mesh — another device's sessions (design §3C, §5, §9)
# ---------------------------------------------------------------------------

PEER = "cloud-node-1"


def _fed_doc(**overrides: Any) -> dict[str, Any]:
    """A family ``--json`` catalogue document, in the CLI's own shape.

    The local-locality row is the half the tool MUST drop (it is this device's
    own catalogue, already in hand); the remote rows carry the ``locality`` and
    ``peer`` markers the federated listing pins.
    """
    block = {"device_id": "d_b", "name": PEER, "reachable": True, "reason": ""}
    doc: dict[str, Any] = {
        "ok": True,
        "sessions": [
            {
                "session_id": "dddd77778888",
                "conversation_name": "fed-local",
                "state": "live",
                "locality": "local",
                "peer": None,
            },
            {
                "session_id": "aaaa11112222",
                "conversation_name": "shared-one",
                "state": "live",
                "started": 10.0,
                "locality": "remote",
                "peer": block,
            },
            {
                "session_id": "bbbb33334444",
                "conversation_name": "second",
                "state": "stored",
                "started": 5.0,
                "locality": "remote",
                "peer": block,
            },
        ],
        "peers": {"d_b": block},
        "device_name": "this-device",
    }
    doc.update(overrides)
    return doc


def _fake_mesh(
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
    *,
    rc: int = 0,
    calls: list[tuple[list[str], float]] | None = None,
) -> None:
    """Replace the ONE process boundary a mesh op has: the child call.

    ``_mesh_cli_json`` is where the subprocess ends and the parsed document
    begins, so a double here exercises every line of the tool's own logic —
    argv construction included, since the fake receives what the tool spelled.
    """

    async def fake(argv: list[str], timeout: float, context: object | None = None):
        if calls is not None:
            calls.append((argv, timeout))
        return rc, payload, ""

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)


@pytest.mark.asyncio
async def test_list_is_a_union_of_local_and_remote_rows_with_the_device_on_each(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design §3C: `list` defaults to local+remote, drops the federated
    document's own-locality rows, and marks every remote row with the device
    that holds it."""
    _session(root, "cccc55556666", "local-stored")
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _fed_doc(), calls=calls)
    result = await execute_sessions(
        "t", {"op": "list", "include_stored": True, "limit": 10}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "[stored] local-stored" in result.text
    assert "[Open] shared-one" in result.text and "on cloud-node-1" in result.text
    # The document's own-locality row is this device's catalogue, already in
    # hand — merging it would list local sessions twice.
    assert "fed-local" not in result.text
    details = result.details or {}
    assert details["scope"] == "all"
    assert [row["session_id"] for row in details["rows"]] == [
        "cccc55556666",
        "aaaa11112222",
        "bbbb33334444",
    ]
    assert calls == [(["network", "sessions", "--json", "--all-peers"], 30.0)]


@pytest.mark.asyncio
async def test_list_scope_remote_and_peer_narrow_the_fetch(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(root, "cccc55556666", "local-stored")
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _fed_doc(), calls=calls)
    result = await execute_sessions(
        "t",
        {"op": "list", "scope": "remote", "peer": PEER, "limit": 10},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    assert "local-stored" not in result.text
    assert "shared-one" in result.text
    assert calls == [(["network", "sessions", "--json", "--peer", PEER, "--limit=10"], 30.0)]


def _paged_doc(
    rows: int, *, total: int, cursor: str | None, paging: str = "paged", **overrides: Any
) -> dict[str, Any]:
    """The CLI's ``--json`` answer to a PAGED listing (``relay_paging`` set)."""
    block: dict[str, Any] = {
        "device_id": "d_b",
        "name": PEER,
        "reachable": True,
        "reason": "",
        "paging": paging,
    }
    if paging == "paged":
        block.update(next_cursor=cursor, total=total)
    doc: dict[str, Any] = {
        "ok": True,
        "sessions": [
            {
                "session_id": f"r{index:011x}",
                "conversation_name": f"remote chat {index}",
                "state": "stored",
                "locality": "remote",
                "peer": block,
            }
            for index in range(rows)
        ],
        "peers": {"d_b": block},
        "relay_paging": True,
    }
    doc.update(overrides)
    return doc


@pytest.mark.asyncio
async def test_a_remote_list_footer_names_the_next_page_and_the_cursor_reaches_it(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operator report 2026-11-25: 417 rows on a node, at most 100 reachable.

    The footer names the exact ``peer`` + ``cursor``; that cursor rides the
    next call to the owner; ``total`` is the owner's whole count."""
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _paged_doc(100, total=417, cursor="tok-1"), calls=calls)
    first = await execute_sessions(
        "t", {"op": "list", "peer": PEER, "limit": 100}, None, None, _context(root)
    )
    assert not first.is_error, first.text
    assert calls[-1][0] == ["network", "sessions", "--json", "--peer", PEER, "--limit=100"]
    assert f"({PEER}: 100 of 417 shown — next page: peer='{PEER}' cursor='tok-1')" in first.text
    assert "raise `limit`" not in first.text
    details = first.details or {}
    assert details["count"] == 100 and details["total"] == 417
    assert details["next_cursors"] == {"d_b": "tok-1"}

    _fake_mesh(monkeypatch, _paged_doc(17, total=417, cursor=None), calls=calls)
    last = await execute_sessions(
        "t",
        {"op": "list", "peer": PEER, "limit": 100, "cursor": "tok-1"},
        None,
        None,
        _context(root),
    )
    assert not last.is_error, last.text
    assert calls[-1][0] == [
        "network",
        "sessions",
        "--json",
        "--peer",
        PEER,
        "--limit=100",
        "--cursor=tok-1",
    ]
    assert "next page" not in last.text and "next_cursors" not in (last.details or {})


def test_a_cursor_without_a_peer_is_refused_naming_peer() -> None:
    refusal = _sessions_validation_error(SessionsParams(op="list", cursor="tok"))
    assert refusal is not None and "pass the `peer`" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="list", scope="remote", cursor="t"))
    assert refusal is not None and "pass the `peer`" in refusal
    assert _sessions_validation_error(SessionsParams(op="list", peer="p", cursor="t")) is None
    # ``cursor`` belongs to list alone: any other op refuses it with THAT
    # sentence, not the spawn default it used to fall through to (Q2).
    stray = _sessions_validation_error(SessionsParams(op="info", session="s", cursor="t"))
    assert stray is not None and "`cursor` applies to op='list' only." in stray
    assert "op='spawn'" not in stray


@pytest.mark.asyncio
async def test_a_remote_query_is_forwarded_to_the_owner_not_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``query`` beside ``scope='remote'``/``peer`` runs on the owner's store."""
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _paged_doc(2, total=2, cursor=None), calls=calls)
    result = await execute_sessions(
        "t", {"op": "list", "scope": "remote", "query": "chat"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert calls[-1][0] == [
        "network",
        "sessions",
        "--json",
        "--all-peers",
        "--limit=20",
        "--query=chat",
    ]
    assert "remote chat 0" in result.text and "remote chat 1" in result.text


@pytest.mark.asyncio
async def test_a_scope_all_query_adds_each_peers_own_search_local_winning(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(root, "aaaa11112222", "the shard report")
    doc = _paged_doc(2, total=2, cursor=None)
    # The same id on the peer: the local match wins, as on the plain listing.
    doc["sessions"][0]["session_id"] = "aaaa11112222"
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, doc, calls=calls)
    result = await execute_sessions(
        "t", {"op": "list", "query": "shard"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert calls[-1][0][-1] == "--query=shard"
    ids = [row["session_id"] for row in (result.details or {})["rows"]]
    assert ids == ["aaaa11112222", "r00000000001"]
    assert "the shard report" in result.text and f"on {PEER}" in result.text


@pytest.mark.asyncio
async def test_a_scope_local_query_asks_no_peer(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(root, "aaaa11112222", "the shard report")
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _paged_doc(1, total=1, cursor=None), calls=calls)
    result = await execute_sessions(
        "t", {"op": "list", "scope": "local", "query": "shard"}, None, None, _context(root)
    )
    assert not result.is_error and calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [{"query": "chat"}, {"cursor": "tok"}, {}])
async def test_an_older_owner_is_never_presented_as_complete(
    root: Path, monkeypatch: pytest.MonkeyPatch, asked: dict[str, Any]
) -> None:
    rows = 0 if asked else 3
    _fake_mesh(monkeypatch, _paged_doc(rows, total=0, cursor=None, paging="unsupported"))
    result = await execute_sessions(
        "t", {"op": "list", "peer": PEER, **asked}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert f"{PEER}: its build predates remote paging/search" in result.text
    assert ("no rows from it" in result.text) == bool(asked)


@pytest.mark.asyncio
async def test_an_older_local_relay_says_nothing_was_paged(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_mesh(
        monkeypatch, _paged_doc(0, total=0, cursor=None, paging="unsupported", relay_paging=False)
    )
    result = await execute_sessions(
        "t", {"op": "list", "peer": PEER, "cursor": "tok"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "this device's relay predates remote paging/search" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [None, "all", "remote"])
async def test_list_explicit_peer_never_reads_local_rows(
    root: Path, monkeypatch: pytest.MonkeyPatch, scope: str | None
) -> None:
    """An address selects its device before the shared result limit is applied."""

    def forbidden_local(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("an explicitly addressed peer must not read the local catalogue")

    monkeypatch.setattr("local_operator.info.collect.session_rows", forbidden_local)
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _fed_doc(), calls=calls)
    params: dict[str, Any] = {"op": "list", "peer": PEER, "limit": 1}
    if scope is not None:
        params["scope"] = scope
    context = _context(root)
    tool = build_sessions_tool(context)
    assert tool is not None
    result = await tool.execute("t", params, None, None, context)
    assert not result.is_error, result.text
    assert (result.details or {})["scope"] == "remote"
    assert [row["session_id"] for row in (result.details or {})["rows"]] == ["aaaa11112222"]
    assert (result.details or {})["total"] == 2
    assert "shared-one" in result.text and "second" not in result.text
    assert calls == [(["network", "sessions", "--json", "--peer", PEER, "--limit=1"], 30.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["relay_unavailable", "peer_not_found", "no_json", "timeout", "unreachable"]
)
async def test_list_explicit_peer_failure_never_falls_back_local(
    root: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def forbidden_local(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("a peer failure must never fall back to local sessions")

    monkeypatch.setattr("local_operator.info.collect.session_rows", forbidden_local)
    calls: list[list[str]] = []

    async def fake(argv: list[str], timeout: float, context: object | None = None):
        calls.append(argv)
        if failure == "timeout":
            raise TimeoutError
        if failure == "no_json":
            return 1, None, "synthetic peer transport failed"
        if failure == "unreachable":
            return (
                0,
                _fed_doc(
                    sessions=[],
                    peers={
                        "d_b": {
                            "name": PEER,
                            "reachable": False,
                            "reason": "connect_failed:ConnectionRefusedError",
                        }
                    },
                ),
                "",
            )
        return 1, {"ok": False, "code": failure, "message": f"synthetic {failure}"}, ""

    monkeypatch.setattr(builtin, "_mesh_cli_json", fake)
    context = _context(root)
    tool = build_sessions_tool(context)
    assert tool is not None
    result = await tool.execute("t", {"op": "list", "peer": PEER, "limit": 1}, None, None, context)
    assert calls == [["network", "sessions", "--json", "--peer", PEER, "--limit=1"]]
    assert not (result.details or {}).get("rows")
    if failure == "unreachable":
        assert not result.is_error
        assert f"{PEER}: unreachable" in result.text
        assert (result.details or {})["scope"] == "remote"
    else:
        assert result.is_error, result.text
        assert "synthetic" in result.text or "did not finish" in result.text


def test_list_peer_conflicts_refuse_instead_of_ignoring_local_fields() -> None:
    for scope in ("all", "remote"):
        refusal = _sessions_validation_error(
            SessionsParams(op="list", peer=PEER, scope=scope, include_stored=True)
        )
        assert refusal is not None and "include_stored" in refusal and "drop" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="list", peer=PEER, scope="local"))
    assert refusal is not None and "drop one" in refusal


@pytest.mark.asyncio
async def test_list_with_no_mesh_degrades_to_local_rows_and_one_note(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design §3C: a relay that cannot be asked is ONE note on what WAS
    readable, never an empty answer dressed as a complete one — and never an
    error, because the local half is a real result."""
    _session(root, "cccc55556666", "local-stored")
    _fake_mesh(
        monkeypatch,
        {
            "ok": False,
            "code": "relay_unavailable",
            "message": "the relay is not running; start it with `lop network start`",
        },
        rc=1,
    )
    result = await execute_sessions(
        "t", {"op": "list", "include_stored": True}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "local-stored" in result.text
    assert result.text.count("no remote rows") == 1
    assert "lop network start" in result.text
    # scope='remote' has no local half, so the note IS the answer — still one.
    result = await execute_sessions(
        "t", {"op": "list", "scope": "remote"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "no remote rows" in result.text
    assert "shared-one" not in result.text


@pytest.mark.asyncio
async def test_list_names_unreachable_peers_and_caps_the_merged_union(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mesh half may not unbounded-grow the listing (the cap applies
    POST-merge), and a device that did not answer is named rather than
    silently dropped."""
    doc = _fed_doc()
    doc["peers"]["d_c"] = {
        "device_id": "d_c",
        "name": "old-box",
        "reachable": False,
        "reason": "connect_failed:ConnectionRefusedError",
    }
    _fake_mesh(monkeypatch, doc)
    result = await execute_sessions(
        "t", {"op": "list", "scope": "remote", "limit": 1}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "old-box: unreachable" in result.text
    assert "2 rows available; 1 shown" in result.text
    assert len((result.details or {})["rows"]) == 1


@pytest.mark.asyncio
async def test_remote_info_resolves_a_name_or_id_and_refuses_ambiguity(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3C: info selects via the shared resolver; an ambiguous name lists the
    candidate rows rather than guessing, and a miss says what IS held."""
    _fake_mesh(monkeypatch, _fed_doc())
    result = await execute_sessions(
        "t", {"op": "info", "peer": PEER, "target": "shared"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "shared-one" in result.text and "held by cloud-node-1" in result.text
    assert (result.details or {})["session_id"] == "aaaa11112222"

    result = await execute_sessions(
        "t", {"op": "info", "peer": PEER, "session": "bbbb33334444"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "second" in result.text

    doc = _fed_doc()
    doc["sessions"].append(
        {
            "session_id": "eeee99990000",
            "conversation_name": "shared-two",
            "state": "live",
            "started": 1.0,
            "locality": "remote",
            "peer": {"device_id": "d_b", "name": PEER, "reachable": True, "reason": ""},
        }
    )
    _fake_mesh(monkeypatch, doc)
    result = await execute_sessions(
        "t", {"op": "info", "peer": PEER, "target": "shared"}, None, None, _context(root)
    )
    assert result.is_error
    assert "2 sessions matching" in result.text
    assert "aaaa11112222" in result.text and "eeee99990000" in result.text

    result = await execute_sessions(
        "t", {"op": "info", "peer": PEER, "target": "nope"}, None, None, _context(root)
    )
    assert result.is_error and "does not hold" in result.text


@pytest.mark.asyncio
async def test_remote_peek_reads_a_tail_and_relays_the_stored_gate(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§3C with §8.3: the tail window where the session LIVES; a stored
    session's refusal (raised by the CLI BEFORE any bind) arrives verbatim,
    already naming the warm-up."""
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(
        monkeypatch,
        {
            "ok": True,
            "session_id": "aaaa11112222",
            "peer": PEER,
            "verb": "peek",
            "steps": 2,
            "rows": [
                {"role": "user", "text": "hi"},
                {"role": "assistant", "text": "there"},
            ],
            "has_older": True,
        },
        calls=calls,
    )
    result = await execute_sessions(
        "t",
        {"op": "peek", "peer": PEER, "session": "aaaa11112222", "steps": 2},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    assert "1. user: hi" in result.text and "2. assistant: there" in result.text
    assert calls == [
        (
            [
                "network",
                "sessions",
                "--json",
                "--peer",
                PEER,
                "--peek",
                "aaaa11112222",
                "--steps=2",
            ],
            net_pilot_bound(),
        )
    ]

    _fake_mesh(
        monkeypatch,
        {
            "ok": False,
            "code": "session_stored",
            "message": (
                "aaaa11112222 is stored on cloud-node-1, so there is nothing running "
                "to read — a peek never starts a runtime there. Warm it first: `lop "
                "network sessions --peer cloud-node-1 --engage aaaa11112222` (an "
                "agent resumes with `sessions` op='resume'), then peek."
            ),
        },
        rc=1,
    )
    result = await execute_sessions(
        "t", {"op": "peek", "peer": PEER, "session": "aaaa11112222"}, None, None, _context(root)
    )
    assert result.is_error
    assert "--engage" in result.text and "op='resume'" in result.text


def net_pilot_bound() -> float:
    """The pilot act's bound, read from the surface under test (one home)."""
    from local_operator.tools import builtin

    return builtin._mesh_pilot_timeout_s()


@pytest.mark.asyncio
async def test_remote_ops_map_to_the_pilot_argv_and_bounds(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """send/engage/stop/create — each op's exact spelling and §3A bound,
    captured at the process boundary the tool owns."""
    calls: list[tuple[list[str], float]] = []

    async def fake(argv: list[str], timeout: float, context: object | None = None):
        calls.append((argv, timeout))
        if "--send" in argv:
            return (
                0,
                {
                    "session_id": "s1",
                    "peer": PEER,
                    "verb": "send",
                    "ok": True,
                    "outcome": "finished",
                    "reply": "r",
                },
                "",
            )
        if "--engage" in argv:
            return 0, {"ok": True, "engaged": True, "detail": "runtime joining"}, ""
        if "--stop-if-idle" in argv:
            return (
                0,
                {
                    "ok": True,
                    "intent": "stop_if_idle",
                    "outcome": "stopped",
                    "method": "socket",
                    "detail": "stopped (pid 4)",
                },
                "",
            )
        return 0, {"ok": True, "session_id": "s_new", "admitted": True}, ""

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)
    await execute_sessions(
        "t",
        {"op": "resume", "peer": PEER, "session": "s1", "prompt": "go"},
        None,
        None,
        _context(root),
    )
    await execute_sessions(
        "t", {"op": "resume", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    await execute_sessions(
        "t",
        {"op": "spawn", "peer": PEER, "prompt": "go", "model": "anthropic/claude-sonnet-5-5"},
        None,
        None,
        _context(root),
    )
    assert calls == [
        (["network", "sessions", "--json", "--peer", PEER, "--send", "s1", "--", "go"], 600.0),
        (["network", "sessions", "--json", "--peer", PEER, "--engage", "s1"], 180.0),
        # The idle-only stop, never ``--stop`` (the owner's signalling ladder).
        (["network", "sessions", "--json", "--peer", PEER, "--stop-if-idle", "s1"], 300.0),
        (
            [
                "network",
                "sessions",
                "--json",
                "--peer",
                PEER,
                "--create",
                "--origin",
                "agent",
                "--prompt",
                "go",
                "--hosting",
                "anthropic",
                "--model",
                "claude-sonnet-5-5",
            ],
            180.0,
        ),
    ]
    # A bare model id cannot be split; refused BEFORE any child exists.
    result = await execute_sessions(
        "t",
        {"op": "spawn", "peer": PEER, "prompt": "go", "model": "bare"},
        None,
        None,
        _context(root),
    )
    assert result.is_error and "<provider>/<model-id>" in result.text
    assert len(calls) == 4


def _remote_stop_capture(
    monkeypatch: pytest.MonkeyPatch, answer: object
) -> list[tuple[list[str], float]]:
    """Fake the mesh child for a remote stop; ``answer`` is the document, or an
    exception class the child raises. Records every argv so a test can prove
    exactly what was (or was not) sent, and that it was sent once."""
    calls: list[tuple[list[str], float]] = []

    async def fake(argv: list[str], timeout: float, context: object | None = None):
        calls.append((argv, timeout))
        if isinstance(answer, type) and issubclass(answer, BaseException):
            raise answer()
        return answer

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)
    return calls


@pytest.mark.asyncio
async def test_remote_stop_force_is_refused_with_nothing_sent(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No remote force: ``force=true`` with ``peer`` never reaches the transport."""

    async def forbidden(*args, **kwargs):
        raise AssertionError("a forced remote stop must refuse before transport")

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", forbidden)
    result = await execute_sessions(
        "t",
        {"op": "stop", "peer": PEER, "session": "s1", "force": True},
        None,
        None,
        _context(root),
    )
    assert result.is_error
    assert "nothing was sent" in result.text


@pytest.mark.asyncio
async def test_remote_stop_sends_only_the_idle_only_argv_once(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The remote stop drives ``--stop-if-idle`` and never ``--stop``."""
    calls = _remote_stop_capture(
        monkeypatch,
        (
            0,
            {
                "ok": True,
                "intent": "stop_if_idle",
                "outcome": "stopped",
                "method": "socket",
                "name": "s1",
                "session_id": "s1",
                "detail": 'stopped "s1" (pid 4) via its socket',
                "wakes_dormant": 0,
                "monitors_dormant": 0,
            },
            "",
        ),
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert not result.is_error
    assert [argv for argv, _ in calls] == [
        ["network", "sessions", "--json", "--peer", PEER, "--stop-if-idle", "s1"]
    ]
    assert "--stop" not in calls[0][0]
    assert result.details is not None
    assert result.details["method"] == "socket" and result.details["intent"] == "stop_if_idle"


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", [asyncio.TimeoutError, TimeoutError])
async def test_remote_stop_timeout_is_unconfirmed_and_never_retried(
    root: Path, monkeypatch: pytest.MonkeyPatch, raised: type[BaseException]
) -> None:
    """A fired bound after the request may have left is UNCONFIRMED — never
    "nothing changed" — and the tool makes no second attempt."""
    calls = _remote_stop_capture(monkeypatch, raised)
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert result.is_error
    assert result.text.startswith("Unconfirmed")
    assert f"sessions op=list peer={PEER}" in result.text
    assert "nothing on this device was changed" not in result.text
    assert len(calls) == 1
    assert result.details is not None
    assert result.details["outcome"] == "unconfirmed"


@pytest.mark.asyncio
async def test_remote_stop_unreadable_child_is_unconfirmed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that printed no document may have died after sending."""
    calls = _remote_stop_capture(monkeypatch, (1, None, "boom"))
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert result.is_error and result.text.startswith("Unconfirmed") and "boom" in result.text
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("stop_idle_unsupported", "runs a build without the idle-only stop"),
        ("relay_restart_required", "`lop network restart`"),
        ("stop_idle_unconfirmed", "Unconfirmed"),
        ("stop_idle_not_served", "did not run the idle-only stop it was sent"),
    ],
)
async def test_remote_stop_refusals_render_their_own_receipt(
    root: Path, monkeypatch: pytest.MonkeyPatch, code: str, expected: str
) -> None:
    """Old peer / old local relay say nothing was sent; a lost reply says
    unconfirmed. Each is one call, never retried, never a ``--stop``."""
    calls = _remote_stop_capture(
        monkeypatch, (1, {"ok": False, "code": code, "message": "relay sentence"}, "")
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert result.is_error and expected in result.text
    assert len(calls) == 1 and "--stop" not in calls[0][0]
    if code in ("stop_idle_unsupported", "relay_restart_required"):
        assert "nothing was sent" in result.text and "nothing was stopped" in result.text
    if code == "stop_idle_not_served":
        # SENT but not served: nothing stopped, and never "nothing was sent" (R2).
        assert "nothing was stopped" in result.text and "nothing was sent" not in result.text
    if code == "stop_idle_unconfirmed":
        # The unknown is the EFFECT, not delivery (UX round 1 U4).
        assert "may or may not have been stopped" in result.text
    if code == "relay_restart_required":
        assert "older than this lop" in result.text  # the CLI's wording (U8)


@pytest.mark.asyncio
async def test_remote_stop_view_only_refusal_is_the_owner_sentence(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unauthorised caller reads the refusing party's own sentence."""
    sentence = "your grant on cloud-node-1 is view-only, so it does not include stop"
    _remote_stop_capture(
        monkeypatch, (1, {"ok": False, "code": "not_authorised", "message": sentence}, "")
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert result.is_error and result.text == sentence
    assert result.details is not None
    assert result.details["code"] == "not_authorised"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("busy", "is working right now"),
        ("wake", "a scheduled wake is due"),
        ("old_owner", "runs an older build"),
        ("unanswered", "did not answer"),
    ],
)
async def test_remote_stop_owner_refusal_uses_the_keyed_local_receipt(
    root: Path, monkeypatch: pytest.MonkeyPatch, reason: str, expected: str
) -> None:
    """The owner's ``refused`` + closed ``reason`` picks the same receipt a
    local idle-only stop would; no force hint (no remote force exists)."""
    _remote_stop_capture(
        monkeypatch,
        (
            1,
            {
                "ok": False,
                "intent": "stop_if_idle",
                "outcome": "refused",
                "method": "refused",
                "reason": reason,
                "name": "worker",
                "session_id": "s1",
                "detail": "refused (English fallback)",
            },
            "",
        ),
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert result.is_error and expected in result.text
    assert "force" not in result.text
    assert result.details is not None
    assert result.details["reason"] == reason
    if reason == "unanswered":
        # A local listing cannot show the owner's state (UX round 1 U2).
        assert f"`sessions op=list peer={PEER}`" in result.text


@pytest.mark.asyncio
async def test_remote_stop_pending_points_to_the_peer_listing(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accepted but not yet exited: the check is the PEER's listing (UX U2)."""
    _remote_stop_capture(
        monkeypatch,
        (
            1,
            {
                "ok": False,
                "intent": "stop_if_idle",
                "outcome": "unknown",
                "method": "pending",
                "name": "worker",
                "session_id": "s1",
                "detail": "pending (English fallback)",
            },
            "",
        ),
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert not result.is_error
    assert 'stop accepted by "worker" on ' + PEER in result.text
    assert f"`sessions op=list peer={PEER}`" in result.text


@pytest.mark.asyncio
async def test_remote_stop_dormant_note_names_reopen_not_park(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``park`` with a peer is refused, so the remote dormant note never suggests
    it; it names the reopen that rearms them there (UX round 1 U1)."""
    _remote_stop_capture(
        monkeypatch,
        (
            0,
            {
                "ok": True,
                "intent": "stop_if_idle",
                "outcome": "stopped",
                "method": "socket",
                "name": "worker",
                "session_id": "s1",
                "detail": 'stopped "worker" — 2 wakes dormant until you reopen it',
                "wakes_dormant": 2,
                "monitors_dormant": 1,
            },
            "",
        ),
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert not result.is_error
    assert "park" not in result.text
    assert f"`sessions op=resume session=s1 peer={PEER}`" in result.text
    assert "DORMANT" in result.text


@pytest.mark.asyncio
async def test_remote_stop_not_running_is_an_outcome(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _remote_stop_capture(
        monkeypatch,
        (
            0,
            {
                "ok": True,
                "intent": "stop_if_idle",
                "outcome": "not_running",
                "rung": "none",
                "session_id": "s1",
                "detail": "s1 is not running on cloud-node-1.",
            },
            "",
        ),
    )
    result = await execute_sessions(
        "t", {"op": "stop", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert not result.is_error
    assert "is not running on" in result.text and "nothing to stop" in result.text


@pytest.mark.asyncio
async def test_remote_park_is_still_refused_with_nothing_sent(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Park with ``peer`` is out of this change's scope and stays refused."""

    async def forbidden(*args, **kwargs):
        raise AssertionError("remote park must refuse before transport")

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", forbidden)
    result = await execute_sessions(
        "t", {"op": "park", "peer": PEER, "session": "s1"}, None, None, _context(root)
    )
    assert result.is_error and "nothing was sent" in result.text


def test_mesh_field_refusals_name_the_local_route() -> None:
    """The remote/local composition refusals: each names the field that does
    not apply and the route that does, rather than dropping it silently."""
    # A remote peek takes every local window now (the owner reads its journal
    # with the same readers), so `query` beside `peer` validates clean — and an
    # over-budget remote window refuses with the LOCAL sentence.
    assert (
        _sessions_validation_error(SessionsParams(op="peek", peer="p", session="s", query="q"))
        is None
    )
    assert _sessions_validation_error(
        SessionsParams(op="peek", peer="p", session="s", head=51)
    ) == _sessions_validation_error(SessionsParams(op="peek", session="s", head=51))
    refusal = _sessions_validation_error(SessionsParams(op="list", peer="p", scope="local"))
    assert refusal is not None and "drop one" in refusal
    # A remote ``query`` is forwarded to the owner now (no longer refused).
    assert _sessions_validation_error(SessionsParams(op="list", scope="remote", query="q")) is None
    refusal = _sessions_validation_error(SessionsParams(op="resume", peer="p", all=True))
    assert refusal is not None and "set form" in refusal
    refusal = _sessions_validation_error(
        SessionsParams(op="spawn", peer="p", prompt="go", visibility="workstream")
    )
    assert refusal is not None and "minted on that device" in refusal
    refusal = _sessions_validation_error(SessionsParams(op="info", peer="p", session="s", pid=3))
    assert refusal is not None and "`pid` names a process on THIS machine" in refusal


# ---------------------------------------------------------------------------
# the peer hint — a bare remote id names the peer that holds it
# ---------------------------------------------------------------------------
#
# The same fix-forward as the send tool's (see tests/unit/tools/test_send_tool.py
# for the full arm matrix — warm/cold reads, no mesh, unreadable relay, unknown
# id). info/peek/stop/resume resolve through the ONE `_sessions_target`, so all
# four inherit the hint at one call site; these cells pin the inheritance and
# the guards the ops side owns: the warm cache answers with no read, a NAME
# miss stays a local question, and the local success path pays nothing.


def _hint_peer_row(session_id: str = "ffff12345678", *, device_name: str = "cloud-node-1"):
    from local_operator.resume import SessionRow

    return SessionRow(
        session_id,
        1.0,
        "remote work",
        locality="remote",
        owner_device="d_cloud_node_1",
        owner_device_name=device_name,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["info", "peek", "stop", "resume"])
async def test_a_bare_remote_id_names_the_peer_on_every_addressed_op(
    root: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """The four ops that take an address and an optional `peer` all refuse
    through `_sessions_target`; the exact-id miss now names the device that
    holds the id, on every one of them. The warm cache must answer — the read
    is poisoned, matching the send tool's zero-read guard."""
    from local_operator.paths import config_dir
    from local_operator.session import peer_rows as peer_rows_mod
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _hint_peer_row())

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a warm cache hit paid a listing read")

    monkeypatch.setattr(peer_rows_mod, "peer_session_rows", _forbidden)

    args: dict[str, Any] = {"op": op, "session": "ffff12345678"}
    if op == "resume":
        # A local resume requires a prompt by validation; the miss must still be
        # resolved (and named) BEFORE anything would be launched.
        args["prompt"] = "go"
    result = await execute_sessions("t", args, None, None, _context(root))
    assert result.is_error
    assert result.text == "`ffff12345678` is held by cloud-node-1 — pass `peer=cloud-node-1`"


@pytest.mark.asyncio
async def test_an_unknown_exact_id_keeps_the_resolver_sentence(root: Path) -> None:
    """No relay on this device, so no catalogue is asked and nothing moves: the
    resolver's own sentence stands — the exact sentence the defect reported."""
    from local_operator.session.peer_rows import clear_cache

    clear_cache()
    result = await execute_sessions(
        "t", {"op": "info", "session": "ffff99998888"}, None, None, _context(root)
    )
    assert result.is_error
    assert result.text == "no session found with session id 'ffff99998888'"


@pytest.mark.asyncio
async def test_a_locally_resolved_info_pays_no_peer_read(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ops half of the zero-read guard: a session THIS device holds resolves
    from the registry with both peer-catalogue entry points poisoned."""
    from local_operator.session import peer_rows as peer_rows_mod

    _publish_record(root, "aaaa11112222", "local work")

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a local resolution paid a peer read")

    monkeypatch.setattr(peer_rows_mod, "peer_session_row", _forbidden)
    monkeypatch.setattr(peer_rows_mod, "peer_session_rows", _forbidden)
    result = await execute_sessions(
        "t", {"op": "info", "session": "aaaa11112222"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "local work" in result.text


@pytest.mark.asyncio
async def test_a_name_miss_stays_a_local_question(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact FULL-ID matching only: a name that matches nothing locally is not
    searched against the peer catalogue — a name can match sessions on two
    devices, and a diagnostic sentence must not pick between them. Both
    catalogue entry points are poisoned, so any lookup fails the cell."""
    from local_operator.paths import config_dir
    from local_operator.session import peer_rows as peer_rows_mod
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _hint_peer_row(session_id="aaaa11112222"))

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a name miss asked the peer catalogue")

    monkeypatch.setattr(peer_rows_mod, "peer_session_row", _forbidden)
    monkeypatch.setattr(peer_rows_mod, "peer_session_rows", _forbidden)

    result = await execute_sessions(
        "t", {"op": "info", "target": "remote work"}, None, None, _context(root)
    )
    assert result.is_error
    assert result.text == "no session matches 'remote work' (searched live and stored sessions)"


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["info", "peek", "stop", "resume"])
async def test_a_full_id_target_names_the_peer_on_every_addressed_op(
    root: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """ROUND-1 EXTEND: the `target=<full id>` spelling fires on all four ops
    exactly as `session=` does — the same shared resolver, the same warm-cache
    zero-read property (the read is poisoned)."""
    from local_operator.paths import config_dir
    from local_operator.session import peer_rows as peer_rows_mod
    from local_operator.session.peer_rows import clear_cache, seed_peer_row

    clear_cache()
    seed_peer_row(config_dir(), _hint_peer_row())

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a warm cache hit paid a listing read")

    monkeypatch.setattr(peer_rows_mod, "peer_session_rows", _forbidden)

    args: dict[str, Any] = {"op": op, "target": "ffff12345678"}
    if op == "resume":
        # A local resume requires a prompt by validation; the miss must still
        # be resolved (and named) BEFORE anything would be launched.
        args["prompt"] = "go"
    result = await execute_sessions("t", args, None, None, _context(root))
    assert result.is_error
    assert result.text == "`ffff12345678` is held by cloud-node-1 — pass `peer=cloud-node-1`"


@pytest.mark.asyncio
async def test_spawn_unknown_tags_refuses_before_any_session(root: Path, monkeypatch) -> None:
    from local_operator.session.session_tags import read_categories, write_categories

    before_categories = write_categories(root, [(None, "Review")])
    before = set((root / "sessions").glob("*"))

    async def never_launch(*args):
        pytest.fail("unknown tags must be refused before launch")

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", never_launch)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go", "tags": ["Reviev"]}, None, None, _context(root)
    )
    assert result.is_error and "Known categories: Review" in result.text
    assert set((root / "sessions").glob("*")) == before
    assert read_categories(root) == before_categories


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["resume", "list"])
async def test_tags_only_allowed_on_spawn(root: Path, op: str) -> None:
    args = {"op": op, "tags": ["Review"]}
    if op == "resume":
        args.update(prompt="go", session="abcdef123456")
    result = await execute_sessions("t", args, None, None, _context(root))
    assert result.is_error and "tags" in result.text


@pytest.mark.asyncio
async def test_mesh_tags_are_explicitly_local_only(root: Path) -> None:
    result = await execute_sessions(
        "t",
        {"op": "spawn", "peer": "another-device", "prompt": "go", "tags": ["Review"]},
        None,
        None,
        _context(root),
    )
    assert result.is_error and "local sessions only" in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["workstream", "ephemeral"])
async def test_spawn_known_tags_written_after_publication(
    root: Path, monkeypatch, visibility: str
) -> None:
    """Real tool/store; only the costly nested CLI+ledger boundary is doubled."""
    from local_operator.session.session_tags import read_entity_tags, write_categories

    a, b = write_categories(root, [(None, "Review"), (None, "Fix")])
    sid = "abcdef123456"
    store = root / "tags" / "session" / f"{sid}.json"

    async def launch(argv, env, cwd):
        assert not store.exists()
        _session(root, sid, "tagged")
        return 0, "Background job cafebabe0001: running (execution receipt)\n"

    def status(job_id, *, reconcile=True):
        assert not store.exists()
        return {"status": "running", "session_id": sid}

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", status)
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "go", "tags": [" review ", "FIX"], "visibility": visibility},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    assert read_entity_tags(root, "session", sid) == {
        "tags": [a["id"], b["id"]],
        "primary": a["id"],
        "revision": 1,
    }
    assert (result.details or {})["tags_applied"] is True
    assert (result.details or {})["tags"] == ["Review", "Fix"]
    assert "tags: Review, Fix" in result.text
    extras = _sessions_marker_extras(sid)
    assert extras["tags"] == ["Review", "Fix"]


@pytest.mark.asyncio
async def test_spawn_tag_write_failure_reports_admitted_session(root: Path, monkeypatch) -> None:
    from local_operator.session.session_tags import write_categories

    write_categories(root, [(None, "Review")])
    sid = "abcdef123456"

    async def launch(argv, env, cwd):
        _session(root, sid, "tagged")
        return 0, "Background job cafebabe0001: running (execution receipt)\n"

    def status(job_id, *, reconcile=True):
        return {"status": "running", "session_id": sid}

    def fail(*args):
        raise OSError("synthetic write refusal")

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", status)
    monkeypatch.setattr("local_operator.session.session_tags.set_entity_tags", fail)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go", "tags": ["Review"]}, None, None, _context(root)
    )
    assert not result.is_error and "synthetic write refusal" in result.text
    assert "tags" not in (result.details or {})
    assert "Review" not in result.text
    assert "sidebar Tags… picker" in result.text
    assert "do not repeat the spawn" in result.text
    assert (result.details or {})["session_id"] == sid
    assert (result.details or {})["tags_applied"] is False


@pytest.mark.asyncio
async def test_real_spawn_applies_existing_tags(root: Path) -> None:
    """Actual nested CLI and publication ledger, using the local test provider."""
    from local_operator.session.session_tags import read_entity_tags, write_categories

    _write_config(root)
    _requester(root)
    category = write_categories(root, [(None, "Review")])[0]
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "say hello", "tags": ["review"]},
        None,
        None,
        _context(root),
    )
    sid = str((result.details or {}).get("session_id") or "")
    try:
        assert not result.is_error, result.text
        assert sid and (root / "sessions" / sid).is_dir()
        assert read_entity_tags(root, "session", sid) == {
            "tags": [category["id"]],
            "primary": category["id"],
            "revision": 1,
        }
        assert (result.details or {})["tags_applied"] is True
        assert "tags: Review" in result.text
        info = await execute_sessions(
            "t", {"op": "info", "session": sid}, None, None, _context(root)
        )
        assert not info.is_error, info.text
        assert (info.details or {})["tags"] == ["Review"]
        assert "tags: Review" in info.text
    finally:
        await _reap_worker(root, sid)


@pytest.mark.asyncio
async def test_omitting_tags_leaves_spawn_receipt_unchanged(root: Path, monkeypatch) -> None:
    sid = "abcdef123456"

    async def launch(argv, env, cwd):
        _session(root, sid, "untagged")
        return 0, "Background job cafebabe0001: running (execution receipt)\n"

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", launch)
    monkeypatch.setattr(
        "local_operator.exec_mode.job_status",
        lambda *args, **kwargs: {"status": "running", "session_id": sid},
    )
    params = SessionsParams(op="spawn", prompt="go")
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "tags" not in (result.details or {}) and "tags_applied" not in (result.details or {})
    assert not (root / "tags").exists()
    assert result.text == _sessions_open_body(params, result.details or {})
    # The receipt carries the applied binding on EVERY spawn (this slice's
    # `team: none`), so "unchanged" here means unchanged by TAGS -- no `tags`
    # segment, no tag write, and the one binding field still present.
    assert (
        result.text
        == 'opened "untagged" as a listed workstream (session abcdef123456, job cafebabe0001'
        ", team: none) — visible in the operator's sidebar, /resume and the phone list."
        " origin: agent-workstream."
    )


def test_info_tag_names_share_the_assignment_registry_snapshot(root: Path, monkeypatch) -> None:
    from local_operator.session import session_tags

    sid = "abcdef123456"
    _session(root, sid, "tagged")
    category = session_tags.write_categories(root, [(None, "Review")])[0]
    session_tags.set_entity_tags(root, "session", sid, [category["id"]], category["id"])
    original = session_tags.read_categories
    reads = 0

    def registry_snapshot(root):
        nonlocal reads
        reads += 1
        return original(root) if reads == 1 else []

    monkeypatch.setattr(session_tags, "read_categories", registry_snapshot)
    extras = _sessions_marker_extras(sid)
    assert extras["tags"] == ["Review"]
    assert extras["primary"] == category["id"]
    assert reads == 1


@pytest.mark.asyncio
async def test_spawn_starting_without_published_id_reports_tag_partial_success(
    root: Path, monkeypatch
) -> None:
    """A grace-expired job may already own a session: do not invite a duplicate spawn."""
    from local_operator.session.session_tags import write_categories

    write_categories(root, [(None, "Review")])
    sid = "abcdef123456"

    async def launch(argv, env, cwd):
        # Publication can lag directory creation: the tool cannot infer this id.
        _session(root, sid, "still publishing")
        return 0, "Background job cafebabe0001: starting (execution receipt)\n"

    def no_write(*args):
        raise AssertionError("No assignment may be written without a published id")

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", launch)
    monkeypatch.setattr(
        "local_operator.exec_mode.job_status", lambda *args, **kwargs: {"status": "starting"}
    )
    monkeypatch.setattr("local_operator.tools.builtin.SESSIONS_READY_GRACE_S", 0)
    monkeypatch.setattr("local_operator.session.session_tags.set_entity_tags", no_write)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go", "tags": ["Review"]}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["session_id"] is None
    assert details["job_id"] == "cafebabe0001"
    assert details["readiness"] == "starting"
    assert details["tags_applied"] is False
    assert "tags" not in details
    assert "not published" in details["tags_error"]
    assert "lop exec --status cafebabe0001" in result.text
    assert "do not repeat the spawn" in result.text
    assert "sidebar Tags… picker" in result.text
    assert (root / "sessions" / sid).is_dir()
    assert not (root / "tags" / "session").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["rename_before_write", "delete_after_write"])
async def test_spawn_receipt_uses_prelaunch_category_names(
    root: Path, monkeypatch, change: str
) -> None:
    from local_operator.session import session_tags

    category = session_tags.write_categories(root, [(None, "Review")])[0]
    sid = "abcdef123456"
    real_write = session_tags.set_entity_tags

    async def launch(argv, env, cwd):
        _session(root, sid, "tagged")
        if change == "rename_before_write":
            session_tags.write_categories(root, [(category["id"], "Renamed")])
        return 0, "Background job cafebabe0001: running (execution receipt)\n"

    def write_then_delete(*args):
        written = real_write(*args)
        session_tags.write_categories(root, [])
        return written

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", launch)
    monkeypatch.setattr(
        "local_operator.exec_mode.job_status",
        lambda *args, **kwargs: {"status": "running", "session_id": sid},
    )
    if change == "delete_after_write":
        monkeypatch.setattr(session_tags, "set_entity_tags", write_then_delete)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go", "tags": ["review"]}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert (result.details or {})["tags_applied"] is True
    assert (result.details or {})["tags"] == ["Review"]
    assert "tags: Review" in result.text
    assert "Renamed" not in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("reachable", [False, True])
async def test_mesh_presence_info_and_list_do_not_promote_cached_live_claims(
    root: Path, monkeypatch: pytest.MonkeyPatch, reachable: bool
) -> None:
    """The relay may retain row identity after a link drops, not live authority."""
    payload = _fed_doc()
    row = payload["sessions"][1]
    row.update(waiting_on=2, busy=True, subagents_running=1)
    row["peer"]["reachable"] = reachable
    _fake_mesh(monkeypatch, payload)
    for args in (
        {"op": "info", "peer": "synthetic-peer", "session": row["session_id"]},
        {"op": "list", "scope": "remote"},
    ):
        result = await execute_sessions("synthetic", args, None, None, _context(root))
        assert not result.is_error, result.text
        if reachable:
            assert "Waiting on 2 jobs · 1 subagent running" in result.text
            if args["op"] == "info":
                assert "waiting on 2 jobs" in result.text
        else:
            assert "link down; status unknown" in result.text
            assert "[live]" not in result.text
            assert "waiting on 2 jobs" not in result.text


def test_move_is_advertised_as_its_own_session_only_and_cannot_be_addressed() -> None:
    """HONEST COPY (UX round 1, U6).

    The always-loaded description began "Manage OTHER local sessions" while
    `move` acts on your own, and listed `target`/`peer` among its inputs — two
    addresses the op always refuses. The reference now names the one input a move
    can act on, and says when the move takes effect and how to withdraw it.
    """
    from local_operator.tools.builtin import (
        _SESSIONS_TOOL_DESCRIPTION,
        _sessions_reference_body,
    )

    assert "; `move` acts on THIS one." in _SESSIONS_TOOL_DESCRIPTION
    assert "; move: cwd;" in _SESSIONS_TOOL_DESCRIPTION, "the only input a move takes"
    assert "move: session|target|pid" not in _SESSIONS_TOOL_DESCRIPTION
    reference = _sessions_reference_body()
    move_entry = reference[reference.index("`move`") :]
    assert "next idle point" in move_entry, "when the move takes effect"
    assert "cancels a queued move" in move_entry, "and how to withdraw it"


def test_the_viewer_declares_that_it_adopts_a_move_destination() -> None:
    """The runtime will not retire toward a move nobody can follow (B2).

    The guarantee is the viewer's declaration, so this pins the two halves that
    make it more than a comment: the facade sends it, and the client carries it
    into its auth frame.
    """
    import inspect

    from local_operator.mobile.attach_client import AttachClient
    from local_operator.session.attached import AttachedSession

    # The client is dialled by ``_dial`` (the one place a viewer is built), so
    # that is where the capability is asserted on.
    assert "cwd_adoption=True" in inspect.getsource(AttachedSession._dial)
    assert "pending_move_cwd" in dir(AttachedSession)
    source = inspect.getsource(AttachClient)
    assert 'auth["cwd_adoption"] = True' in source
    assert "self._cwd_adoption = cwd_adoption" in source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, reason, expected, is_error",
    [
        ("refused", "busy", "is working right now", True),
        ("refused", "wake", "a scheduled wake is due", True),
        ("refused", "old_owner", "runs an older build", True),
        ("refused", "unanswered", "did not answer", True),
        ("pending", "", "stop accepted by", False),
        # An update window must remain an error/refusal at the tool boundary,
        # using the ladder's conservative fallback rather than invented busy copy.
        ("refused", "updating", "the ladder's own English line", True),
    ],
)
async def test_stop_receipt_sentence_is_chosen_by_outcome(
    root: Path, monkeypatch: pytest.MonkeyPatch, method, reason, expected, is_error
) -> None:
    """One receipt per cause, resolved through the catalogue, machine token kept.

    Agent review round 1 R2 keys these sentences; UX round 1 U2 and design round
    1 D2 give each cause its own next step. ``method``/``reason`` in ``details``
    stay the stable machine account so a client never parses the sentence.
    """

    class _Outcome:
        pid = 4242
        session_id = "aaaa00000001"
        name = "stoppable"
        wakes_dormant = 0
        monitors_dormant = 0
        line = "the ladder's own English line"

        def __init__(self) -> None:
            self.method = method
            self.reason = reason

    class _Record:
        pid = 4242
        session_id = "aaaa00000001"
        conversation_name = "stoppable"

    monkeypatch.setattr(
        builtin,
        "_sessions_target",
        AsyncMock(
            return_value=builtin._SessionsTarget(
                record=_Record(), session_id="", candidates=[], candidates_stored=False, error=""
            )
        ),
    )
    monkeypatch.setattr(control, "stop_session", AsyncMock(return_value=_Outcome()))
    result = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000001"}, None, None, _context(root)
    )
    assert result.is_error is is_error
    assert expected in result.text
    # The headline is the outcome, not a wait line (design round 1 D4).
    assert result.text.splitlines()[0] == result.text.splitlines()[0].strip()
    details = result.details or {}
    assert details["method"] == method
    assert details.get("reason", "") == reason


@pytest.mark.asyncio
async def test_stop_puts_the_outcome_above_the_wait_lines(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The collapsed card headline must be the result, not the attempt.

    Design round 1 D4: the TUI paints ``mark_failed(_first_line(text), text)``, so
    a wait line first hid the outcome behind an expand.
    """

    class _Outcome:
        pid = 4243
        session_id = "aaaa00000002"
        name = "stoppable"
        method = "socket"
        reason = ""
        wakes_dormant = 0
        monitors_dormant = 0
        line = 'stopped "stoppable"'

    class _Record:
        pid = 4243
        session_id = "aaaa00000002"
        conversation_name = "stoppable"

    async def _stop(target: Any, **kwargs: Any) -> Any:
        kwargs["on_wait"]("waiting up to 2 min for it to answer")
        return _Outcome()

    monkeypatch.setattr(
        builtin,
        "_sessions_target",
        AsyncMock(
            return_value=builtin._SessionsTarget(
                record=_Record(), session_id="", candidates=[], candidates_stored=False, error=""
            )
        ),
    )
    monkeypatch.setattr(control, "stop_session", _stop)
    result = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000002"}, None, None, _context(root)
    )
    lines = result.text.splitlines()
    assert lines[0] == 'stopped "stoppable"'
    assert "waiting up to" in lines[1]


@pytest.mark.asyncio
async def test_a_forced_stop_receipt_does_not_reprint_the_pre_signal_wait(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UX round 1 on #4519, U7: the tool result is rendered once, AFTER the
    outcome, so the SIGTERM rung's "waiting up to … before SIGKILL" announcement
    under "killed" read as still pending. A forced receipt drops it and keeps the
    ladder's other explanation lines.

    Negative control: ``test_stop_puts_the_outcome_above_the_wait_lines`` — the
    plain stop keeps its announcement lines unchanged.
    """

    class _Outcome:
        pid = 4243
        session_id = "aaaa00000002"
        name = "runaway"
        method = "sigkill"
        reason = ""
        wakes_dormant = 0
        monitors_dormant = 0
        line = 'killed "runaway"'

    class _Record:
        pid = 4243
        session_id = "aaaa00000002"
        conversation_name = "runaway"

    seen: dict[str, Any] = {}

    async def _stop(target: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        kwargs["on_wait"]('"runaway" (pid 4243) is leaving, but stalled; trying the ordinary stop')
        kwargs["on_wait"]('waiting up to 2.5 min for "runaway" (pid 4243) to drain before SIGKILL')
        return _Outcome()

    monkeypatch.setattr(
        builtin,
        "_sessions_target",
        AsyncMock(
            return_value=builtin._SessionsTarget(
                record=_Record(), session_id="", candidates=[], candidates_stored=False, error=""
            )
        ),
    )
    monkeypatch.setattr(control, "stop_session", _stop)
    result = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000002", "force": True}, None, None, _context(root)
    )
    assert seen["force"] is True and seen["graceful_only"] is False
    lines = result.text.splitlines()
    assert lines[0] == 'killed "runaway"'
    assert not any(line.startswith("waiting up to") for line in lines), lines
    assert any("trying the ordinary stop" in line for line in lines), lines


# ---------------------------------------------------------------------------
# park — free a session's memory, keep its wakes and monitors armed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_without_dormant_schedules_has_no_park_hint(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hint is about what the stop COST; a stop that parked nothing says nothing."""
    worker = _live_pid()
    record = _publish_record(root, "abcdabcdab01", "plain", pid=worker.pid)

    async def _fake_stop(target: Any, **kwargs: Any) -> Any:
        return control.StopOutcome(
            pid=record.pid,
            session_id=record.session_id,
            name="plain",
            method="socket",
            line='stopped "plain"',
        )

    monkeypatch.setattr(control, "stop_session", _fake_stop)
    try:
        result = await execute_sessions(
            "t", {"op": "stop", "session": record.session_id}, None, None, _context(root)
        )
        assert result.text == 'stopped "plain"'
    finally:
        registry.unpublish(record.pid, root)
        worker.terminate()
        worker.wait(timeout=10)


@pytest.mark.asyncio
async def test_park_another_session_uses_the_park_ladder_and_says_what_stays_armed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _live_pid()
    record = _publish_record(root, "abcdabcdab02", "parkable", pid=worker.pid)
    captured: dict[str, Any] = {}

    async def _fake_park(target: Any, **kwargs: Any) -> Any:
        captured["target"] = target
        captured.update(kwargs)
        return control.StopOutcome(
            pid=record.pid,
            session_id=record.session_id,
            name="parkable",
            method="socket",
            line="parked",
            parked=True,
            wakes_armed=2,
            monitors_armed=1,
        )

    async def _no_stop(*_a: Any, **_k: Any) -> Any:  # pragma: no cover — must not run
        raise AssertionError("park must not take the stop path")

    monkeypatch.setattr(control, "park_session", _fake_park)
    monkeypatch.setattr(control, "stop_session", _no_stop)
    try:
        result = await execute_sessions(
            "t", {"op": "park", "session": record.session_id}, None, None, _context(root)
        )
        assert not result.is_error, result.text
        assert result.text == (
            'parked "parkable" — 2 wakes and 1 monitor stay armed; the supervisor '
            "reopens it when one fires"
        )
        assert captured["target"] == record
        details = result.details or {}
        assert details["op"] == "park" and details["parked"] is True
        assert (details["wakes_armed"], details["monitors_armed"]) == (2, 1)
    finally:
        registry.unpublish(record.pid, root)
        worker.terminate()
        worker.wait(timeout=10)


@pytest.mark.asyncio
async def test_park_refusal_is_the_stops_refusal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _live_pid()
    record = _publish_record(root, "abcdabcdab03", "busy-one", pid=worker.pid)

    async def _fake_park(target: Any, **kwargs: Any) -> Any:
        return control.StopOutcome(
            pid=record.pid,
            session_id=record.session_id,
            name="busy-one",
            method="refused",
            reason=control.REASON_BUSY,
            line="refused",
        )

    monkeypatch.setattr(control, "park_session", _fake_park)
    try:
        result = await execute_sessions(
            "t", {"op": "park", "session": record.session_id}, None, None, _context(root)
        )
        assert result.is_error
        assert "is working right now" in result.text
    finally:
        registry.unpublish(record.pid, root)
        worker.terminate()
        worker.wait(timeout=10)


@pytest.mark.asyncio
async def test_park_with_peer_is_refused_without_contacting_anything(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        control, "park_session", AsyncMock(side_effect=AssertionError("must not park"))
    )
    result = await execute_sessions(
        "t", {"op": "park", "session": "abcdabcdab04", "peer": "laptop"}, None, None, _context(root)
    )
    assert result.is_error
    assert "another device" in result.text


class _Jobs:
    """A ``JobManagerProtocol`` with fixed rows (only ``status`` is read)."""

    def __init__(self, statuses: list[str]) -> None:
        self._rows = [type("Job", (), {"status": status})() for status in statuses]

    def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
        return None

    def list(self, *, registrant_id: str | None = None) -> list[Any]:
        return list(self._rows)

    async def cancel(self, job_id: str, *, registrant_id: str | None = None) -> bool:
        return False


@pytest.mark.asyncio
async def test_self_park_is_deferred_to_a_detached_helper_when_idle(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No address = THIS session, after this turn: the tool spawns the helper and
    returns; it never runs the ladder itself (that would cut its own turn)."""
    from local_operator.session.runtime import park_after_turn

    spawned: list[tuple[int, str]] = []
    monkeypatch.setattr(
        park_after_turn, "spawn", lambda pid, sid: spawned.append((pid, sid)) or 4242
    )
    monkeypatch.setattr(
        control, "park_session", AsyncMock(side_effect=AssertionError("not synchronously"))
    )
    result = await execute_sessions(
        "t", {"op": "park"}, None, None, _context(root, jobs=_Jobs(["completed"]))
    )
    assert not result.is_error, result.text
    assert spawned == [(os.getpid(), REQUESTER_ID)]
    assert "parks as soon as this turn ends" in result.text
    assert (result.details or {})["helper_pid"] == 4242


@pytest.mark.asyncio
async def test_self_park_is_refused_while_a_job_or_subagent_runs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.runtime import park_after_turn

    monkeypatch.setattr(
        park_after_turn, "spawn", lambda *_a: (_ for _ in ()).throw(AssertionError("no spawn"))
    )
    result = await execute_sessions(
        "t", {"op": "park"}, None, None, _context(root, jobs=_Jobs(["running"]))
    )
    assert result.is_error
    assert "cannot park itself" in result.text


@pytest.mark.asyncio
async def test_self_park_is_refused_while_an_ask_is_open(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session.runtime import park_after_turn

    monkeypatch.setattr(builtin, "_self_park_busy", lambda _ctx: True)
    monkeypatch.setattr(
        park_after_turn, "spawn", lambda *_a: (_ for _ in ()).throw(AssertionError("no spawn"))
    )
    result = await execute_sessions("t", {"op": "park"}, None, None, _context(root))
    assert result.is_error


def test_self_park_busy_reads_open_asks_from_the_store(root: Path) -> None:
    """The ask half of the predicate, against the real ask log."""
    from local_operator.asks import store as ask_store

    ctx = _context(root, jobs=_Jobs([]))
    assert builtin._self_park_busy(ctx) is False
    directory = ask_store.session_dir(root, REQUESTER_ID)
    directory.mkdir(parents=True, exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ask_store, "fold", lambda *_a, **_k: [{"status": ask_store.STATUS_OPEN}])
        assert builtin._self_park_busy(ctx) is True


def test_park_approval_copy_names_what_stays_armed() -> None:
    assert "wakes and monitors armed" in _describe_sessions_approval(
        {"op": "park", "session": "abc"}, "."
    )
    assert "after this turn" in _describe_sessions_approval({"op": "park"}, ".")


# --- remote peek parity: the owner's journal read renders like a local peek --


def _owner_mesh(monkeypatch: pytest.MonkeyPatch, owner_root: Path) -> list[list[str]]:
    """A ``_mesh_cli_json`` double that runs the REAL chain minus the sockets.

    argv → the real ``lop network`` parser → the CLI's own flag reading
    (``_peek_journal_fields``) → the OWNER's ``net_session_peek`` handler body
    (``network.peek.serve``) on ``owner_root`` → the CLI's receipt. What the tool
    receives is the payload ``lop network sessions --json --peek`` prints, so a
    parity claim here covers argv spelling, wire fields, the owner's readers and
    the viewer-side render — everything but the relay hop itself, which the
    pilot CLI tests cover over a real pair.
    """
    import argparse

    from local_operator.network import cli as net_cli
    from local_operator.network import peek as net_peek
    from local_operator.network.types import MeshRefusal

    parser = argparse.ArgumentParser()
    net_cli.add_parser(parser.add_subparsers(dest="command"))
    seen: list[list[str]] = []

    async def fake(argv: list[str], timeout: float, context: object | None = None):
        seen.append(argv)
        args = parser.parse_args(argv)
        request = net_cli._peek_journal_fields(args)
        if args.steps is not None:
            request["steps"] = args.steps
        frame = {"session_id": args.peek, **request}
        try:
            answer = net_peek.serve(owner_root, frame, own_label="owner-box")
        except MeshRefusal as exc:
            return 1, {"ok": False, "code": exc.code, "message": exc.sentence}, ""
        payload, _lines = net_cli._peek_journal_receipt(answer, args.peek, "owner-box")
        return 0, payload, ""

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)
    return seen


@pytest.mark.asyncio
async def test_remote_peek_windows_match_the_owners_local_peek(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stored remote journals keep window parity and report peer-only search/fold scope."""
    _, ids, _ = _big_journal(
        root, "abab12121212", rows=120, pad=40, custom_every=7, needle="needle-x", needle_row=30
    )
    seen = _owner_mesh(monkeypatch, root)
    cases: list[dict[str, Any]] = [
        {},
        {"steps": 5},
        {"head": 4},
        {"before_id": ids[60]},
        {"around_id": ids[40]},
        {"query": "needle-x", "steps": 3},
        {"query": "needle-[x]", "regex": True, "steps": 3},
        {"query": "no-such-needle"},
        {"digest": True},
    ]
    for case in cases:
        local = await _peek(root, {"op": "peek", "session": "abab12121212", **case})
        remote = await _peek(root, {"op": "peek", "session": "abab12121212", "peer": PEER, **case})
        assert not local.is_error, (case, local.text)
        assert not remote.is_error, (case, remote.text)
        if case.get("query"):
            found = case["query"] != "no-such-needle"
            assert remote.details["match_count"] == int(found)
            assert remote.details["match_count_complete"] is True
            assert f"match count: {int(found)} (whole transcript)" in remote.text
            assert remote.details.get("match_id") == local.details.get("match_id")
        elif case.get("digest"):
            assert "digest fold (not the full transcript)" in remote.text
            assert remote.details["steps_seen"] == local.details["steps_seen"]
        else:
            assert remote.text == local.text, case
            skip = {"peer", "bridge_taint"}
            local_details = {k: v for k, v in local.details.items() if k not in skip}
            remote_details = {k: v for k, v in remote.details.items() if k not in skip}
            assert remote_details == local_details, case
        # The owner doesn't report its Team Bridge latch on the mesh, so
        # any step it returns still latches fail closed (#3796, S-60).
        assert remote.details["peer"] == PEER
        assert "bridge_taint" not in local.details, case
        shown = remote.details.get("steps_shown") or remote.details.get("steps_seen")
        assert remote.details.get("bridge_taint") is (True if shown else None), case
    # The head read really is the ORIGINAL request end of the journal.
    head = await _peek(root, {"op": "peek", "session": "abab12121212", "peer": PEER, "head": 2})
    assert _rows_in(head.text) == {1, 2}, head.text
    # Only the named windows rode the argv, in one-token `--flag=value` form.
    assert seen[1][-1] == "--steps=5" and "--head=4" in seen[2]
    assert "--regex" in seen[6] and "--query=needle-[x]" in seen[6]


@pytest.mark.asyncio
async def test_remote_peek_refuses_over_budget_with_the_local_sentence(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over-budget and malformed windows refuse with the SAME words as local —
    and refuse at validation, before any hop (nothing reaches the owner)."""
    _big_journal(root, "cdcd34343434", rows=10, pad=10)
    seen = _owner_mesh(monkeypatch, root)
    for case in (
        {"head": 51},
        {"steps": 51},
        {"steps": 3, "head": 3},
        {"digest": True, "query": "x"},
        {"regex": True},
    ):
        local = await _peek(root, {"op": "peek", "session": "cdcd34343434", **case})
        remote = await _peek(root, {"op": "peek", "session": "cdcd34343434", "peer": PEER, **case})
        assert local.is_error and remote.is_error, case
        assert remote.text == local.text, case
    assert seen == []


@pytest.mark.asyncio
async def test_remote_peek_bounds_a_peer_regex_before_the_hop(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A peer-side regex runs on the OWNER's CPU: over-long and nested-quantifier
    patterns are refused here (and by the owner), a malformed one in the local
    argument class; a plain one is served."""
    _big_journal(root, "efef56565656", rows=10, pad=10)
    seen = _owner_mesh(monkeypatch, root)
    base = {"op": "peek", "session": "efef56565656", "peer": PEER, "regex": True}
    too_long = await _peek(root, {**base, "query": "a" * 257})
    assert too_long.is_error and "capped at 256" in too_long.text
    nested = await _peek(root, {**base, "query": "(a+)+$"})
    assert nested.is_error and "nest quantifiers" in nested.text
    broken = await _peek(root, {**base, "query": "(unclosed"})
    assert broken.is_error and "invalid regex" in broken.text
    assert seen == []
    ok = await _peek(root, {**base, "query": r"row \d+"})
    assert not ok.is_error, ok.text
    # The OWNER enforces the same caps for a frame no tool validated.
    from local_operator.network import peek as net_peek
    from local_operator.network.types import MeshRefusal

    with pytest.raises(MeshRefusal, match="nest quantifiers"):
        net_peek.serve(
            root,
            {"session_id": "efef56565656", "query": "(a+)+", "regex": True},
            own_label="owner-box",
        )


@pytest.mark.asyncio
async def test_remote_peek_on_an_old_owner_degrades_to_the_tail_and_says_why(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An owner without ``session-peek-v1`` answers the live-display tail; the
    note naming the reason and the dropped window LEADS the text."""
    _fake_mesh(
        monkeypatch,
        {
            "ok": True,
            "session_id": "aaaa11112222",
            "peer": PEER,
            "verb": "peek",
            "steps": 1,
            "rows": [{"role": "user", "text": "hi"}],
            "has_older": False,
            "fallback": "cloud-node-1 runs a build without the remote peek (session-peek-v1)",
            "note": "showing the newest steps instead of --head: cloud-node-1 runs a build "
            "without the remote peek (session-peek-v1)",
        },
    )
    result = await _peek(root, {"op": "peek", "peer": PEER, "session": "aaaa11112222", "head": 3})
    assert not result.is_error, result.text
    first = result.text.splitlines()[0]
    assert first.startswith("note: showing the newest steps instead of --head")
    assert "session-peek-v1" in first
    assert result.details["fallback"].endswith("(session-peek-v1)")
    assert "1. user: hi" in result.text


@pytest.mark.asyncio
async def test_a_remote_resume_still_running_is_delivered_and_a_lost_create_names_its_id(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two remote-control honesty rules (2026-11-11, lop-remote-node-2).

    * ``resume peer= prompt=`` whose turn the owner ADMITTED and is still running
      is a delivery, not an error — the same rule as ``send peer=``.
    * ``spawn peer=`` whose create reply was lost but whose session the owner
      confirmed by key reports the id and says the first prompt's admission is
      unknown, never "the prompt was not admitted".
    """

    async def fake(
        argv: list[str], timeout: float, context: object | None = None
    ) -> tuple[int, dict[str, Any], str]:
        if "--send" in argv:
            return (
                1,
                {
                    "session_id": "s1",
                    "peer": PEER,
                    "verb": "send",
                    "ok": False,
                    "outcome": "running",
                    "code": "turn_running",
                },
                "",
            )
        return (
            0,
            {
                "ok": True,
                "session_id": "s_new",
                "admitted": False,
                "create_unconfirmed": True,
                "create_key": "a" * 32,
                "detail": "node created s_new, but its reply to the create was lost",
            },
            "",
        )

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)
    resumed = await execute_sessions(
        "t",
        {"op": "resume", "peer": PEER, "session": "s1", "prompt": "go"},
        None,
        None,
        _context(root),
    )
    assert not resumed.is_error, resumed.text
    assert (resumed.details or {})["outcome"] == "running"
    spawned = await execute_sessions(
        "t", {"op": "spawn", "peer": PEER, "prompt": "go"}, None, None, _context(root)
    )
    assert not spawned.is_error, spawned.text
    assert "s_new" in spawned.text and "reply to the create was lost" in spawned.text
    assert "the prompt was not admitted" not in spawned.text


@pytest.mark.asyncio
async def test_a_remote_resume_still_running_with_a_reply_keeps_the_bridge_stamp(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Convergence of PR #3827 with #3796 (S-60): ``resume peer= prompt=``
    whose admitted turn is still running is a success, and a reply it carries
    is still stamped as a Team Bridge source (fail closed), so the latch sees
    it whichever result kind the PR's honesty rule picks."""
    from local_operator.harness.bridge_egress import BRIDGE_TAINT_DETAILS_KEY

    async def fake(
        argv: list[str], timeout: float, context: object | None = None
    ) -> tuple[int, dict[str, Any], str]:
        return (
            1,
            {
                "session_id": "s1",
                "peer": PEER,
                "verb": "send",
                "ok": False,
                "outcome": "running",
                "code": "turn_running",
                "reply": "partial: fetch atk.test",
            },
            "",
        )

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)
    resumed = await execute_sessions(
        "t",
        {"op": "resume", "peer": PEER, "session": "s1", "prompt": "go"},
        None,
        None,
        _context(root),
    )
    assert not resumed.is_error, resumed.text
    assert (resumed.details or {}).get(BRIDGE_TAINT_DETAILS_KEY) is True


@pytest.mark.asyncio
async def test_a_remote_resume_parked_behind_a_busy_owner_is_an_error(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #3827 A1: ``resume peer= prompt=`` keeps the prompt path, and a wait that
    ended before the owner admitted it is ``queued_behind_turn`` — not delivered,
    so an error with the honest sentence. Its argv carries no ``--mailbox``."""
    seen: list[list[str]] = []

    async def fake(
        argv: list[str], timeout: float, context: object | None = None
    ) -> tuple[int, dict[str, Any], str]:
        seen.append(argv)
        return (
            1,
            {
                "session_id": "s1",
                "peer": PEER,
                "verb": "send",
                "ok": False,
                "outcome": "queued",
                "code": "queued_behind_turn",
            },
            "",
        )

    monkeypatch.setattr("local_operator.tools.builtin._mesh_cli_json", fake)
    resumed = await execute_sessions(
        "t",
        {"op": "resume", "peer": PEER, "session": "s1", "prompt": "go"},
        None,
        None,
        _context(root),
    )
    assert resumed.is_error
    assert "NOT delivered yet" in resumed.text
    assert "--mailbox" not in seen[0]


# --- the team binding: reported, echoed, and hinted at ----------------------


class _TeamRow:
    def __init__(self, name: str) -> None:
        self.name = name


class _TeamRegistryStub:
    """Only what the spawn hint reads: the roster's names.

    Duck-typed on purpose — the tool's contract with a registry is
    ``list_teams``/``get_team_by_name`` (``team_tool._registry``), not a class.
    """

    def __init__(self, names: list[str]) -> None:
        self._teams = [_TeamRow(name) for name in names]

    def list_teams(self) -> list[_TeamRow]:
        return self._teams

    def get_team_by_name(self, name: str) -> _TeamRow | None:
        return next((row for row in self._teams if row.name.lower() == name.lower()), None)


def _spawn_doubles(
    monkeypatch: pytest.MonkeyPatch, root: Path, session_id: str = "fffaaaaabbbb"
) -> str:
    """The two PROCESS boundaries a spawn crosses, doubled; nothing else.

    ``_sessions_launch`` (the nested CLI) and the exec ledger are the boundaries
    the product cannot provide in a unit test — every line between them
    (validation, argv, the readiness gate, the receipt) runs for real.
    """

    async def launch(argv: list[str], env: dict[str, str], cwd: str | None) -> tuple[int, str]:
        _session(root, session_id, "spawned")
        return 0, "Background job cafebabe0001: running (execution receipt)\n"

    def status(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
        return {"status": "running", "session_id": session_id}

    monkeypatch.setattr("local_operator.tools.builtin._sessions_launch", launch)
    monkeypatch.setattr("local_operator.exec_mode.job_status", status)
    return session_id


@pytest.mark.asyncio
async def test_spawn_receipt_echoes_the_team_it_applied(root: Path, monkeypatch) -> None:
    """A spawn applies exactly `team=` and nothing by inheritance — say which."""
    sid = _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go", "team": "lopdev"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    details = result.details or {}
    assert details["team"] == "lopdev"
    assert details["session_id"] == sid
    assert "team: lopdev" in result.text


@pytest.mark.asyncio
async def test_spawn_receipt_echoes_the_profile_it_applied(root: Path, monkeypatch) -> None:
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go", "profile": "coder"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert (result.details or {})["profile"] == "coder"
    assert "profile: coder" in result.text


@pytest.mark.asyncio
async def test_spawn_receipt_says_team_none_when_nothing_is_attached(
    root: Path, monkeypatch
) -> None:
    """The absence is the point: a session asked to apply a team's standards
    without one cannot, so `team: none` is a fact rather than an omission."""
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "go"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert (result.details or {})["team"] is None
    assert "team: none" in result.text


@pytest.mark.asyncio
async def test_spawn_warns_when_the_name_names_a_team_and_none_is_attached(
    root: Path, monkeypatch
) -> None:
    """The incident: a spawn for "the lopdev work" came up with no team."""
    sid = _spawn_doubles(monkeypatch, root)
    context = _context(root, team_registry=_TeamRegistryStub(["lopdev", "platform"]))
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "go", "name": "lopdev review pass"},
        None,
        None,
        context,
    )
    assert not result.is_error, result.text
    assert "the name names the team lopdev" in result.text, result.text
    assert (result.details or {})["team_hint"]
    # ADVISORY: the spawn still launched and published.
    assert (result.details or {})["session_id"] == sid


@pytest.mark.asyncio
async def test_spawn_warns_when_the_prompt_names_a_team_and_none_is_attached(
    root: Path, monkeypatch
) -> None:
    _spawn_doubles(monkeypatch, root)
    context = _context(root, team_registry=_TeamRegistryStub(["lopdev"]))
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "apply the lopdev standards to this diff", "name": "audit"},
        None,
        None,
        context,
    )
    assert not result.is_error, result.text
    assert "the prompt names the team lopdev" in result.text, result.text
    assert "`team=lopdev`" in result.text


@pytest.mark.asyncio
async def test_spawn_is_silent_about_a_team_it_was_given(root: Path, monkeypatch) -> None:
    _spawn_doubles(monkeypatch, root)
    context = _context(root, team_registry=_TeamRegistryStub(["lopdev"]))
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "go", "name": "lopdev review", "team": "lopdev"},
        None,
        None,
        context,
    )
    assert not result.is_error, result.text
    assert "team_hint" not in (result.details or {})
    assert "names the team" not in result.text


@pytest.mark.asyncio
async def test_spawn_is_silent_when_no_team_name_appears(root: Path, monkeypatch) -> None:
    _spawn_doubles(monkeypatch, root)
    context = _context(root, team_registry=_TeamRegistryStub(["lopdev"]))
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "check the shard ledger", "name": "audit"},
        None,
        None,
        context,
    )
    assert not result.is_error, result.text
    assert "team_hint" not in (result.details or {})
    assert "names the team" not in result.text


@pytest.mark.asyncio
async def test_spawn_ignores_a_team_name_too_short_to_be_specific(root: Path, monkeypatch) -> None:
    """Whole words alone are not enough: "ops"/"dev"/"ai" live in ordinary prose."""
    _spawn_doubles(monkeypatch, root)
    context = _context(root, team_registry=_TeamRegistryStub(["ops"]))
    result = await execute_sessions(
        "t", {"op": "spawn", "prompt": "start the ops run"}, None, None, context
    )
    assert not result.is_error, result.text
    assert "team_hint" not in (result.details or {})


@pytest.mark.asyncio
async def test_spawn_is_silent_without_a_registry_to_ask(root: Path, monkeypatch) -> None:
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "do the lopdev work", "name": "lopdev audit"},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    assert "team_hint" not in (result.details or {})
    assert "team: none" in result.text


@pytest.mark.asyncio
async def test_info_reports_the_team_binding_and_says_none_when_absent(root: Path) -> None:
    from local_operator.resume import write_session_attachment

    bound = _session(root, "aaaa11112222", "bound")
    write_session_attachment(bound, team="lopdev", agent="", goal="")
    _session(root, "bbbb33334444", "unbound")

    attached = await execute_sessions(
        "t", {"op": "info", "target": "bound"}, None, None, _context(root)
    )
    assert not attached.is_error, attached.text
    assert (attached.details or {})["team"] == "lopdev"
    assert "team: lopdev" in attached.text

    plain = await execute_sessions(
        "t", {"op": "info", "target": "unbound"}, None, None, _context(root)
    )
    assert not plain.is_error, plain.text
    assert (plain.details or {})["team"] == ""
    assert "team: none" in plain.text


@pytest.mark.asyncio
async def test_list_reports_each_rows_team_and_says_none_when_absent(root: Path) -> None:
    from local_operator.resume import write_session_attachment

    bound = _session(root, "aaaa11112222", "bound")
    write_session_attachment(bound, team="lopdev", agent="", goal="")
    _session(root, "bbbb33334444", "unbound")

    result = await execute_sessions(
        "t", {"op": "list", "include_stored": True}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    rows = {row["conversation_name"]: row for row in (result.details or {}).get("rows") or []}
    lines = result.text.splitlines()
    # By ID, not by name: "bound" is a substring of "unbound".
    bound_line = next(line for line in lines if "aaaa11112222" in line)
    unbound_line = next(line for line in lines if "bbbb33334444" in line)
    assert "team: lopdev" in bound_line, result.text
    assert "team: none" in unbound_line, result.text
    # The published rows are the collector's shape, untouched by the text addend.
    assert "team" not in rows["bound"]


@pytest.mark.asyncio
async def test_list_query_reports_the_rows_team(root: Path) -> None:
    from local_operator.resume import write_session_attachment

    bound = _session(root, "aaaa11112222", "shard bound")
    write_session_attachment(bound, team="lopdev", agent="", goal="")

    result = await execute_sessions(
        "t", {"op": "list", "query": "shard"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "team: lopdev" in result.text, result.text


class _RaisingRegistry:
    """A registry whose reads fail: the advisory paths must stay silent."""

    def list_teams(self) -> list[Any]:
        raise RuntimeError("registry locked")

    def get_team_by_name(self, name: str) -> Any:
        raise RuntimeError("registry locked")


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        # A peer whose build predates the ``binding`` key has made NO claim.
        ({"locality": "remote", "session_id": "x"}, None),
        # A peer carrying it with a null team SAYS there is no team.
        ({"locality": "remote", "session_id": "x", "binding": {"team": None}}, ""),
        # A bound peer names its team.
        (
            {"locality": "remote", "session_id": "x", "binding": {"team": "lopdev", "agent": "m"}},
            "lopdev",
        ),
        # A non-string value is no claim rather than a printed repr.
        ({"locality": "remote", "session_id": "x", "binding": {"team": 7}}, ""),
        # A remote row whose binding block is not a mapping at all.
        ({"locality": "remote", "session_id": "x", "binding": ["lopdev"]}, None),
    ],
)
def test_a_remote_rows_binding_answers_are_three_not_two(
    row: dict[str, Any], expected: str | None
) -> None:
    """``None`` (no claim), ``""`` (none), a name — the distinction is the design."""
    assert builtin._sessions_row_team(row) == expected


def test_a_local_row_whose_session_dir_is_gone_makes_no_claim(root: Path) -> None:
    """R2: a row we could not read must not print ``team: none``."""
    assert builtin._sessions_row_team({"session_id": "missingdir01"}) is None


@pytest.mark.parametrize(
    ("binding", "expected_fragment"),
    [
        ({"team": "lopdev", "agent": "manager"}, "team: lopdev"),
        ({"team": None, "agent": None}, "team: none"),
        (None, None),
    ],
)
@pytest.mark.asyncio
async def test_mesh_info_prints_the_peers_binding_claim(
    root: Path, monkeypatch, binding: Any, expected_fragment: str | None
) -> None:
    """The ``info`` mesh body reports the peer's own claim, on the same rule."""
    row: dict[str, Any] = {
        "session_id": "cccc11112222",
        "conversation_name": "remote one",
        "state": "running",
        "locality": "remote",
    }
    if binding is not None:
        row["binding"] = binding

    async def fake_mesh_op(*_args: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
        return None, {"sessions": [row], "peers": {}}

    monkeypatch.setattr(builtin, "_mesh_op", fake_mesh_op)
    result = await execute_sessions(
        "t",
        {"op": "info", "peer": "node-2", "session": "cccc11112222"},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    if expected_fragment is None:
        assert "team:" not in result.text, result.text
    else:
        assert expected_fragment in result.text, result.text


#: Three node2 rows as owners on each build would send them (remote team-follow
#: lane, 2026-12-07): a worker whose restore was refused, one whose team is in
#: force, and an owner whose build predates ``binding.team_attached``.
_TEAM_STATE_PEER = {"device_id": "dev_node2", "name": "node2", "reachable": True}
_TEAM_STATE_ROWS: list[dict[str, Any]] = [
    {
        "session_id": "d5188ee17401",
        "conversation_name": "detached worker",
        "state": "running",
        "locality": "remote",
        "peer": _TEAM_STATE_PEER,
        "binding": {"agent": None, "team": "lopdev", "team_attached": False},
    },
    {
        "session_id": "a77ac4ed0002",
        "conversation_name": "attached worker",
        "state": "running",
        "locality": "remote",
        "peer": _TEAM_STATE_PEER,
        "binding": {"agent": None, "team": "lopdev", "team_attached": True},
    },
    {
        "session_id": "01d0e4e40003",
        "conversation_name": "older owner",
        "state": "running",
        "locality": "remote",
        "peer": _TEAM_STATE_PEER,
        "binding": {"agent": None, "team": "lopdev"},
    },
]


def _team_state_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_mesh_op(*_args: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
        return None, {
            "sessions": [dict(row) for row in _TEAM_STATE_ROWS],
            "peers": {"dev_node2": dict(_TEAM_STATE_PEER)},
        }

    monkeypatch.setattr(builtin, "_mesh_op", fake_mesh_op)


@pytest.mark.asyncio
async def test_list_reports_the_owners_team_attachment_state(root: Path, monkeypatch) -> None:
    """A detached remote worker reads detached; an older owner reads as today."""
    _team_state_mesh(monkeypatch)
    result = await execute_sessions(
        "t", {"op": "list", "scope": "remote"}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    lines = {
        sid: next(x for x in result.text.splitlines() if sid in x)
        for sid in ("d5188ee17401", "a77ac4ed0002", "01d0e4e40003")
    }
    assert "team: lopdev (detached)" in lines["d5188ee17401"], result.text
    assert "team: lopdev (attached)" in lines["a77ac4ed0002"], result.text
    # The older owner made no claim: today's text, neither word.
    older = lines["01d0e4e40003"]
    assert "team: lopdev" in older and "attached" not in older, result.text
    details = result.details or {}
    assert details["team_attachment"] == {
        "d5188ee17401": "detached",
        "a77ac4ed0002": "attached",
        "01d0e4e40003": "unreported",
    }
    # The published rows stay byte-for-byte what the owners sent.
    assert [row["binding"] for row in details["rows"]] == [
        row["binding"] for row in _TEAM_STATE_ROWS
    ]


@pytest.mark.parametrize(
    ("session_id", "fragment", "state"),
    [
        ("d5188ee17401", "team: lopdev (detached)", "detached"),
        ("a77ac4ed0002", "team: lopdev (attached)", "attached"),
        (
            "01d0e4e40003",
            "team: lopdev (node2 did not report whether it is attached)",
            "unreported",
        ),
    ],
)
@pytest.mark.asyncio
async def test_mesh_info_reports_the_owners_team_attachment_state(
    root: Path, monkeypatch, session_id: str, fragment: str, state: str
) -> None:
    """``info`` has room to SAY an older owner did not report its state."""
    _team_state_mesh(monkeypatch)
    result = await execute_sessions(
        "t", {"op": "info", "peer": "node2", "session": session_id}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert fragment in result.text, result.text
    assert (result.details or {})["team_attachment"] == state


@pytest.mark.parametrize(
    ("attached", "word"), [(True, "attached at last run"), (False, "detached at last run")]
)
@pytest.mark.asyncio
async def test_a_stored_remote_rows_team_state_reads_as_the_last_run(
    root: Path, monkeypatch, attached: bool, word: str
) -> None:
    """PR #5040 review R1 MINOR 1: a cold row's state is the LAST run's observation.

    The owner re-verifies its team on the next resume, so ``(attached)`` on a
    stored row read as a current fact it is not. Running rows keep the plain
    words (the tests above); a stored one says ``at last run`` in list and info.
    """
    stored = {
        "session_id": "5704ed000001",
        "conversation_name": "stored worker",
        "state": "stored",
        "detached": True,
        "locality": "remote",
        "peer": _TEAM_STATE_PEER,
        "binding": {"agent": None, "team": "lopdev", "team_attached": attached},
    }

    async def fake_mesh_op(*_args: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
        return None, {"sessions": [dict(stored)], "peers": {"dev_node2": dict(_TEAM_STATE_PEER)}}

    monkeypatch.setattr(builtin, "_mesh_op", fake_mesh_op)
    listed = await execute_sessions(
        "t", {"op": "list", "scope": "remote"}, None, None, _context(root)
    )
    assert not listed.is_error, listed.text
    line = next(x for x in listed.text.splitlines() if "5704ed000001" in x)
    assert f"team: lopdev ({word})" in line, listed.text
    info = await execute_sessions(
        "t", {"op": "info", "peer": "node2", "session": "5704ed000001"}, None, None, _context(root)
    )
    assert not info.is_error, info.text
    assert f"team: lopdev ({word})" in info.text, info.text
    # The machine-readable half is unchanged: the row's own state carries liveness.
    assert (info.details or {})["team_attachment"] == ("attached" if attached else "detached")


@pytest.mark.asyncio
async def test_a_local_rows_team_text_reports_its_own_team_state_record(root: Path) -> None:
    """A local row reads its own runtime's record, as the relay does for a peer.

    Until the local-row fix this pinned the opposite (local rows ignored the
    record), which let a detached session list itself as plain ``team: lopdev``
    while the Mac showed ``(detached)``. The full rule matrix lives in
    ``test_sessions_local_team_attachment.py``.
    """
    from local_operator.resume import write_session_attachment, write_team_state

    directory = _session(root, "aaaa33334444", "local detached")
    write_session_attachment(directory, team="lopdev", agent="", goal="")
    write_team_state(directory, "lopdev", attached=False)
    listed = await execute_sessions(
        "t", {"op": "list", "include_stored": True}, None, None, _context(root)
    )
    assert not listed.is_error, listed.text
    line = next(line for line in listed.text.splitlines() if "aaaa33334444" in line)
    assert "team: lopdev (detached at last run)" in line, listed.text
    assert (listed.details or {})["team_attachment"] == {"aaaa33334444": "detached"}


@pytest.mark.asyncio
async def test_an_unreadable_sidecar_makes_no_team_claim_in_info_or_list(root: Path) -> None:
    """Q-2: a read that failed must not be printed as ``team: none``.

    ``read_session_attachment`` deliberately collapses OSError and absence (a
    resume must always open), so the display decides on a stat first: an
    unreadable sidecar is "no claim" in BOTH surfaces, while an absent one is a
    successful read of an unbound session and still prints ``team: none``.
    """
    from local_operator.resume import write_session_attachment

    directory = _session(root, "aaaa11112222", "locked")
    write_session_attachment(directory, team="lopdev", agent="", goal="")
    sidecar = directory / "attachment.json"
    sidecar.chmod(0)
    try:
        info = await execute_sessions(
            "t", {"op": "info", "target": "locked"}, None, None, _context(root)
        )
        assert not info.is_error, info.text
        assert "team:" not in info.text, info.text
        assert (info.details or {})["team"] is None

        listed = await execute_sessions(
            "t", {"op": "list", "include_stored": True}, None, None, _context(root)
        )
        assert not listed.is_error, listed.text
        line = next(line for line in listed.text.splitlines() if "aaaa11112222" in line)
        assert "team:" not in line, listed.text
    finally:
        sidecar.chmod(0o644)


@pytest.mark.asyncio
async def test_spawn_proceeds_when_the_team_registry_cannot_be_read(
    root: Path, monkeypatch
) -> None:
    """R4: the advisory path's ``except`` arm — silent, and the spawn still runs."""
    sid = _spawn_doubles(monkeypatch, root)
    context = _context(root, team_registry=_RaisingRegistry())
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "do the lopdev work", "name": "lopdev audit"},
        None,
        None,
        context,
    )
    assert not result.is_error, result.text
    assert "team_hint" not in (result.details or {})
    assert "names the team" not in result.text
    assert (result.details or {})["session_id"] == sid


@pytest.mark.asyncio
async def test_the_receipt_falls_back_to_the_typed_team_when_the_registry_raises(
    root: Path, monkeypatch
) -> None:
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "go", "team": "LOPDEV"},
        None,
        None,
        _context(root, team_registry=_RaisingRegistry()),
    )
    assert not result.is_error, result.text
    assert (result.details or {})["team"] == "LOPDEV"
    assert "team: LOPDEV" in result.text


@pytest.mark.asyncio
async def test_the_receipt_echoes_the_registrys_spelling_of_the_team(
    root: Path, monkeypatch
) -> None:
    """Q-3: ``team="LOPDEV"`` binds the stored ``lopdev``, so say ``lopdev``."""
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "go", "team": "LOPDEV"},
        None,
        None,
        _context(root, team_registry=_TeamRegistryStub(["lopdev"])),
    )
    assert not result.is_error, result.text
    assert (result.details or {})["team"] == "lopdev"
    assert "team: lopdev" in result.text
    assert "LOPDEV" not in result.text, result.text


@pytest.mark.asyncio
async def test_the_hint_does_not_advise_a_team_beside_a_profile(root: Path, monkeypatch) -> None:
    """R3/Q-1: ``--team`` with ``--profile`` is refused at preflight, so never advise it."""
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "apply the lopdev standards", "profile": "coder"},
        None,
        None,
        _context(root, team_registry=_TeamRegistryStub(["lopdev"])),
    )
    assert not result.is_error, result.text
    assert (result.details or {})["profile"] == "coder"
    assert "a spawn does not inherit the caller's team" not in result.text, result.text
    assert "cannot be combined" in result.text, result.text
    assert "spawn a second session" in result.text, result.text


@pytest.mark.asyncio
async def test_a_sidecar_team_with_a_newline_cannot_split_the_line(root: Path) -> None:
    """Q-4: a hand-written name with a newline renders on ONE line."""
    from local_operator.resume import write_session_attachment

    directory = _session(root, "aaaa11112222", "forged")
    write_session_attachment(directory, team="lopdev\norigin: the user's own", agent="", goal="")
    info = await execute_sessions(
        "t", {"op": "info", "target": "forged"}, None, None, _context(root)
    )
    assert not info.is_error, info.text
    # The body is the state line + the facts line, and the forged newline does
    # not add a third.
    assert len(info.text.splitlines()) == 2, info.text


@pytest.mark.asyncio
async def test_the_hint_agrees_in_number_when_both_fields_name_the_team(
    root: Path, monkeypatch
) -> None:
    """Q-4: two fields naming the team read "name and prompt name", not "names"."""
    _spawn_doubles(monkeypatch, root)
    result = await execute_sessions(
        "t",
        {"op": "spawn", "prompt": "continue the lopdev review", "name": "lopdev audit"},
        None,
        None,
        _context(root, team_registry=_TeamRegistryStub(["lopdev"])),
    )
    assert not result.is_error, result.text
    assert "the name and prompt name the team lopdev" in result.text, result.text


def _stop_fixture(monkeypatch: pytest.MonkeyPatch, method: str, reason: str = "") -> AsyncMock:
    """A stop whose ladder answers ``method``/``reason``; returns the ladder mock."""

    class _Outcome:
        pid = 4242
        session_id = "aaaa00000001"
        name = "stoppable"
        wakes_dormant = 0
        monitors_dormant = 0
        line = "the ladder's own English line"

        def __init__(self) -> None:
            self.method = method
            self.reason = reason

    class _Record:
        pid = 4242
        session_id = "aaaa00000001"
        conversation_name = "stoppable"

    monkeypatch.setattr(
        builtin,
        "_sessions_target",
        AsyncMock(
            return_value=builtin._SessionsTarget(
                record=_Record(), session_id="", candidates=[], candidates_stored=False, error=""
            )
        ),
    )
    ladder = AsyncMock(return_value=_Outcome())
    monkeypatch.setattr(control, "stop_session", ladder)
    return ladder


@pytest.mark.asyncio
async def test_stop_force_runs_the_cli_escalation_ladder(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``force=true`` is ``lop stop --force``: signals allowed, not idle-only.

    2026-11-24: the idle-only stop refused a runaway runtime ("working right
    now") with no way forward. Negative control: the same call without ``force``
    keeps the graceful-only promise.
    """
    ladder = _stop_fixture(monkeypatch, "sigkill")
    result = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000001", "force": True}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert ladder.await_args is not None
    kwargs = ladder.await_args.kwargs
    assert (kwargs["force"], kwargs["graceful_only"]) == (True, False)
    assert kwargs["_command"] == "sessions tool --force"
    assert (result.details or {})["force"] is True

    ladder = _stop_fixture(monkeypatch, "socket")
    await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000001"}, None, None, _context(root)
    )
    assert ladder.await_args is not None
    kwargs = ladder.await_args.kwargs
    assert (kwargs["force"], kwargs["graceful_only"]) == (False, True)
    assert kwargs["_command"] == "sessions tool"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "reason"),
    [("refused", "busy"), ("refused", "unanswered"), ("busy", ""), ("draining", "")],
)
async def test_a_stop_refusal_names_the_escalation(
    root: Path, monkeypatch: pytest.MonkeyPatch, method: str, reason: str
) -> None:
    """A refusal is never a dead end: it names ``force=true`` and when it is legitimate.

    Negative control: a SUCCESSFUL stop carries no such line, and a forced call that
    is still refused (identity unproven) does not offer the flag it already used.
    """
    _stop_fixture(monkeypatch, method, reason)
    result = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000001"}, None, None, _context(root)
    )
    assert result.is_error
    assert "force=true" in result.text
    assert "memory runaway" in result.text

    _stop_fixture(monkeypatch, "socket")
    ok = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000001"}, None, None, _context(root)
    )
    assert "force=true" not in ok.text

    _stop_fixture(monkeypatch, "refused", "")
    forced = await execute_sessions(
        "t", {"op": "stop", "session": "aaaa00000001", "force": True}, None, None, _context(root)
    )
    assert forced.is_error
    assert "force=true" not in forced.text


def test_force_is_a_stop_only_input_and_is_documented() -> None:
    """The schema and the ``help`` reference expose ``force`` on ``stop`` only."""
    assert "force" in builtin._SESSIONS_OP_FIELDS["stop"]
    assert all(
        "force" not in fields for op, fields in builtin._SESSIONS_OP_FIELDS.items() if op != "stop"
    )
    reference = builtin.render_sessions_reference()
    stop_block = reference.split("`stop` —", 1)[1].split("\n`", 1)[0]
    assert "force (" in stop_block and "force=true" in stop_block


def test_the_forced_stop_approval_does_not_promise_idle_only() -> None:
    plain = _describe_sessions_approval({"op": "stop", "session": "aaaa00000001"}, "~/x")
    forced = _describe_sessions_approval(
        {"op": "stop", "session": "aaaa00000001", "force": True}, "~/x"
    )
    assert "never signals" in plain
    assert "never signals" not in forced
    assert "SIGKILL" in forced and "aaaa00000001" in forced


@pytest.mark.asyncio
async def test_an_owner_refusal_is_the_tool_error_not_unreachable(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 1, Q1 on #4592: an owner that ANSWERED with a refusal (bad
    cursor) is the tool's error with the owner's sentence when ``peer`` was
    named — never ``<peer>: unreachable`` beside zero rows."""
    doc = _paged_doc(0, total=0, cursor=None)
    block = doc["peers"]["d_b"]
    block.update(refused="that cursor is not one this listing minted", refused_code="bad_cursor")
    _fake_mesh(monkeypatch, doc)
    result = await execute_sessions(
        "t", {"op": "list", "peer": PEER, "cursor": "bad!!"}, None, None, _context(root)
    )
    assert result.is_error
    assert "that cursor is not one this listing minted" in result.text
    assert "unreachable" not in result.text


@pytest.mark.asyncio
async def test_an_over_long_remote_query_is_refused_before_the_hop(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 1, Q1: the owner's 512-char bound is checked tool-side first."""
    calls: list[tuple[list[str], float]] = []
    _fake_mesh(monkeypatch, _paged_doc(0, total=0, cursor=None), calls=calls)
    result = await execute_sessions(
        "t", {"op": "list", "peer": PEER, "query": "q" * 600}, None, None, _context(root)
    )
    assert result.is_error and "at most 512 characters" in result.text
    assert calls == []


@pytest.mark.asyncio
async def test_a_names_only_remote_search_says_so_in_the_footer(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agent review round 1, R1: an owner that searched names/ids only (the
    asking link lacks ``view``) is labelled, so no reader takes it as a body search."""
    doc = _paged_doc(2, total=5, cursor="tok-n")
    doc["peers"]["d_b"]["search"] = "names"
    _fake_mesh(monkeypatch, doc)
    result = await execute_sessions(
        "t", {"op": "list", "peer": PEER, "query": "chat", "limit": 2}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert f"2 of 5 matching 'chat' (names only) shown — next page: peer={PEER!r}" in result.text


@pytest.mark.asyncio
async def test_an_older_local_relay_drops_the_raise_limit_hint(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA round 1, Q3: beside the relay-too-old note, "raise `limit`" cannot help."""
    _fake_mesh(
        monkeypatch, _paged_doc(5, total=0, cursor=None, paging="unsupported", relay_paging=False)
    )
    result = await execute_sessions(
        "t", {"op": "list", "peer": PEER, "limit": 2}, None, None, _context(root)
    )
    assert not result.is_error, result.text
    assert "this device's relay predates remote paging/search" in result.text
    assert "raise `limit`" not in result.text


def test_sessions_interruptible_table_is_per_op() -> None:
    """Read-only ``sessions`` ops yield to steering; mutating/unknown ops stay protected."""
    fn = builtin._sessions_interruptible
    for op in ("list", "info", "peek", "help"):
        assert fn({"op": op}) is True, op
    assert fn({"op": "resume", "dry_run": True}) is True
    assert fn({"op": "resume", "dry_run": False}) is False
    for op in ("spawn", "resume", "stop", "park", "move"):
        assert fn({"op": op}) is False, op
    assert fn({}) is False


@pytest.mark.asyncio
async def test_loop_interrupts_readonly_sessions_op_but_not_mutating_op() -> None:
    """Steering interrupts read-only ``sessions`` calls mid-flight while mutating ops finish."""
    from local_operator.harness.loop import (
        AgentLoop,
        LoopContext,
        _is_call_interruptible,
    )
    from local_operator.harness.types import (
        AgentTool,
        LoopConfig,
        Message,
        ModelSpec,
        StreamEndEvent,
        StreamTextDelta,
        StreamToolCallDelta,
        TextContent,
        ToolResult,
    )

    # Fail-closed check when a custom call_interruptible raises.
    def _boom(_args: dict[str, Any]) -> bool:
        raise RuntimeError("broken predicate")

    failing_tool = AgentTool(
        name="custom",
        interruptible=False,
        call_interruptible=_boom,
        execute=lambda *_a, **_k: asyncio.sleep(0),  # type: ignore[arg-type]
    )
    assert _is_call_interruptible(failing_tool, {}) is False

    async def _run_single_call(op: str) -> tuple[bool, bool, str]:
        started = asyncio.Event()
        completed = False

        async def _slow_sessions(
            tool_call_id: str,
            args: dict[str, Any],
            signal: Any = None,
            on_update: Any = None,
            context: Any = None,
        ) -> ToolResult:
            nonlocal completed
            started.set()
            await asyncio.sleep(0.5)
            completed = True
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="sessions",
                content=[TextContent(text=f"finished:{args['op']}")],
            )

        tool = AgentTool(
            name="sessions",
            parameters={
                "type": "object",
                "properties": {"op": {"type": "string"}},
                "required": ["op"],
            },
            approval_tier="read",
            concurrency="exclusive",
            interruptible=False,
            call_interruptible=builtin._sessions_interruptible,
            execute=_slow_sessions,
        )
        turn_count = 0
        steering_queued = False
        steering_delivered = False

        def _stream(_req: Any, _sig: Any = None) -> Any:
            nonlocal turn_count
            turn_count += 1
            current = turn_count

            async def _gen() -> Any:
                if current == 1:
                    yield StreamToolCallDelta(
                        index=0,
                        id="call-1",
                        name="sessions",
                        argument_delta=json.dumps({"op": op}),
                    )
                    yield StreamEndEvent(stop_reason="tool_use")
                else:
                    yield StreamTextDelta(delta="done")
                    yield StreamEndEvent(stop_reason="stop")

            return _gen()

        def _peek_steering() -> bool:
            return steering_queued

        async def _get_steering() -> list[Any]:
            nonlocal steering_queued, steering_delivered
            if not steering_queued:
                return []
            steering_queued = False
            steering_delivered = True
            return [Message.user("steer now")]

        async def _inject_steer() -> None:
            nonlocal steering_queued
            await started.wait()
            steering_queued = True

        ctx = LoopContext(
            messages=[],
            tools=[tool],
            tool_context=ToolContext(cwd="."),
        )
        cfg = LoopConfig(
            model=ModelSpec(provider="test", model_id="m"),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            stream_fn=_stream,
            interrupt_mode="immediate",
            has_steering_messages=_peek_steering,
            get_steering_messages=_get_steering,
        )
        injector = asyncio.create_task(_inject_steer())
        try:
            produced = await AgentLoop().run_to_end([Message.user("check sessions")], ctx, cfg)
        finally:
            await injector

        tool_msgs = [m for m in produced if isinstance(m, Message) and m.role == "tool"]
        assert len(tool_msgs) == 1
        return completed, steering_delivered, tool_msgs[0].text

    read_completed, read_steered, read_text = await _run_single_call("info")
    assert read_completed is False
    assert read_steered is True
    assert "skipped" in read_text.lower() or "redirected" in read_text.lower()

    mut_completed, mut_steered, mut_text = await _run_single_call("stop")
    assert mut_completed is True
    assert mut_steered is True
    assert mut_text == "finished:stop"


@pytest.mark.asyncio
async def test_a_mesh_peek_served_from_the_journal_after_a_display_size_verdict_says_so(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI's note (live tail read from the owner's journal because the
    display page was too large) leads the tool's text, as the tail's note does,
    and the machine reason rides in details."""
    note = "The live display page was too large to send, so these steps come from the journal."

    async def fake_mesh_op(*_args: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
        return None, {
            "ok": True,
            "verb": "peek",
            "source": "journal",
            "session_id": "cccc11112222",
            "peer": "node-2",
            "mode": "tail",
            "name": "remote one",
            "request": {"steps": 2},
            "window": {
                "steps": [
                    {"index": 1, "kind": "user", "heading": "user", "body": "row 5"},
                    {
                        "index": 2,
                        "kind": "tool",
                        "heading": "bash result",
                        "body": "BEGIN\n[… 1572288 chars elided …]\nEND",
                    },
                ],
                "has_older": True,
                "before_cursor": "5" * 32,
            },
            "note": note,
            "display_fallback": "display_too_large",
        }

    monkeypatch.setattr(builtin, "_mesh_op", fake_mesh_op)
    result = await execute_sessions(
        "t",
        {"op": "peek", "peer": "node-2", "session": "cccc11112222", "steps": 2},
        None,
        None,
        _context(root),
    )
    assert not result.is_error, result.text
    assert result.text.startswith(f"note: {note}\n"), result.text
    assert "2 step(s) from the tail" in result.text and "chars elided" in result.text
    details = result.details or {}
    assert details["display_fallback"] == "display_too_large"
    assert details["steps_shown"] == 2 and details["mode"] == "tail"


@pytest.mark.asyncio
async def test_peek_search_budget_miss_says_older_rows_exist_and_continues(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#5064 review: the LOCAL search's budget miss sent ``has_older: false``
    though it stopped on its byte budget. It now says older rows exist and
    returns the cursor that continues the same query further back."""
    from local_operator.session import peek as peek_module

    monkeypatch.setattr(peek_module, "_PEEK_SCAN_BYTES", 64 * 1024)
    _, ids, _ = _big_journal(
        root, "abab12121212", rows=400, pad=900, needle="needle-old", needle_row=3
    )
    case: dict[str, Any] = {"op": "peek", "session": "abab12121212", "query": "needle-old"}
    calls = 0
    while True:
        calls += 1
        result = await _peek(root, case)
        assert not result.is_error, result.text
        details = result.details or {}
        if details.get("match_id"):
            break
        assert details["has_older"] is True
        cursor = details["next_scan_before"]
        assert f"scan_before={cursor}" in result.text
        case = {**case, "scan_before": cursor}
        assert calls < 20, "the walk never reached the needle"
    assert details["match_id"] == ids[2]
    # ~360 KB at 64 KiB per call: six continued calls, no rescans.
    assert 5 <= calls <= 7

    # The whole transcript searched: a miss there has nothing older.
    monkeypatch.setattr(peek_module, "_PEEK_SCAN_BYTES", 16 << 20)
    whole = await _peek(root, {"op": "peek", "session": "abab12121212", "query": "absent"})
    assert (whole.details or {})["has_older"] is False
    assert "next_scan_before" not in (whole.details or {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "words"),
    [
        ({"scan_before": "10:0123456789ab"}, "needs `query`"),
        ({"scan_before": "10:0123456789ab", "head": 2}, "needs `query`"),
        ({"scan_before": "ten", "query": "x"}, "cursor"),
    ],
)
async def test_peek_scan_before_is_valid_only_with_a_query(
    root: Path, extra: dict[str, Any], words: str
) -> None:
    _big_journal(root, "cdcd12121212", rows=5, pad=10)
    result = await _peek(root, {"op": "peek", "session": "cdcd12121212", **extra})
    assert result.is_error and words in result.text, result.text
