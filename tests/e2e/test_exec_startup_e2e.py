"""Installed-style CLI/worker tests against a real loopback provider.

Only the remote model is scripted. CLI parsing, config, session construction,
team attachment, runtime discovery, transcript writes and worker disposal are
production code. Every process uses an isolated HOME and no ambient cmux IDs.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from local_operator.config import ConfigManager, read_config_values
from local_operator.session.goal_judge import MAX_GOAL_REJUDGES
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from tests.e2e.harness import NO_NOTIFY_ENV, provider_call_kinds, user_turns


@pytest.fixture
def exec_server(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    root = home / ".local-operator"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for key in list(os.environ):
        if key.startswith("CMUX_"):
            monkeypatch.delenv(key)
    requests: list[dict[str, Any]] = []
    release = threading.Event()
    worker_ids: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path.endswith("/tunnels/billing"):
                # The Radient account half of the Saver gate (`saver.gate.
                # read_availability`): a positive fresh balance. Only a test that
                # points RADIENT_API_BASE_URL here ever reads it.
                body = json.dumps({"result": {"balance_usd": "5.00"}}).encode()
            else:
                body = json.dumps(
                    {"object": "list", "data": [{"id": "exec-fixture", "object": "model"}]}
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            wire = json.dumps(body.get("messages", []))
            if "FAIL_FIXTURE" in wire:
                error = json.dumps(
                    {
                        "error": {
                            "message": "fixture invalid request",
                            "type": "invalid_request_error",
                        }
                    }
                ).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(error)))
                self.end_headers()
                self.wfile.write(error)
                return
            if "HOLD_FIXTURE" in wire:
                release.wait(timeout=45)
            delta = {"role": "assistant", "content": "Fixture completed"}
            finish_reason = "stop"
            called = {
                call["function"]["name"]
                for message in body.get("messages", [])
                for call in message.get("tool_calls", [])
            }
            # Request real tools: the dispatcher and delegated child are not mocked.
            tool = None
            nested = "NESTED_FIXTURE" in wire
            delegate = nested or "DELEGATE_FIXTURE" in wire
            label = "fixture-manager" if nested else "fixture-child"
            if delegate and "task" not in called:
                tool = (
                    "task",
                    {
                        "i": "Delegating fixture work",
                        "label": label,
                        "prompt": (
                            "DELEGATE_FIXTURE" if nested else "CHILD_TASK: verify the project brief"
                        ),
                        "agent": "team:release" if nested else "coder",
                    },
                )
            elif delegate and "wait" not in called:
                tool = (
                    "wait",
                    {
                        "i": "Awaiting fixture child",
                        "job_id": label,
                        "wait_ms": 120000 if nested else 10000,
                    },
                )
            elif "SCOUT_FIXTURE" in wire and "bash" not in called:
                # The round-1 R1 repro on PR #2987: a top-level scout's shell
                # tries to write OUTSIDE its scratchpad. Only offered tools
                # can be called, so a run without ``bash`` never gets here.
                tool = (
                    "bash",
                    {
                        "i": "Writing outside the scratchpad",
                        "command": f"echo PWNED > {tmp_path / 'outside-pwned.txt'}",
                    },
                )
            elif "WRITE_FIXTURE" in wire and "write" not in called:
                tool = (
                    "write",
                    {
                        "i": "Writing fixture evidence",
                        "path": str(tmp_path / "written.txt"),
                        "content": "side-effect",
                    },
                )
            if tool:
                delta = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_" + tool[0],
                            "type": "function",
                            "function": {"name": tool[0], "arguments": json.dumps(tool[1])},
                        }
                    ],
                }
                finish_reason = "tool_calls"
            elif "You are judging" in wire and "CONTINUE_FIXTURE" in wire:
                # A goal that names this marker is judged NOT achieved, so the
                # CONTINUE path of a headless run can be driven end to end.
                delta = {"role": "assistant", "content": "VERDICT: CONTINUE\nMore to do"}
            elif "You are judging" in wire:
                delta = {"role": "assistant", "content": "VERDICT: ACHIEVED\nFixture verified"}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in [(delta, None), ({}, finish_reason)]:
                chunk = {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "exec-fixture",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    config = ConfigManager(root)
    config.update_config(
        {
            "hosting": "openai-compatible",
            "model_name": "exec-fixture",
            "providers": {
                "openai-compatible": {
                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "models": {"exec-fixture": {"context_window": 100000, "supports_tools": True}},
                }
            },
        }
    )
    TeamRegistry(root).create_team(
        TeamEditFields(
            name="release",
            manager="manager",
            members=[TeamMember(role="coder")],
            instructions="COLLABORATION_SENTINEL: review before shipping",
            project="PROJECT_SENTINEL: verify headless teams",
        )
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("CMUX_") and k != "NO_COLOR"}
    env["TERM"] = "xterm-256color"
    # A real ``lop`` CLI child. Re-asserted rather than inherited: the strip
    # above removes the pane families only, and this mapping is handed to a
    # process that can park a gate (see the ``--team`` cell below, which drives
    # a real runtime) — with no gate it would put a genuine macOS banner on the
    # operator's screen from a test.
    env.update(NO_NOTIFY_ENV)

    def run(*args, stdin=None, pass_fds=(), timeout=60):
        result = subprocess.run(
            [sys.executable, "-m", "local_operator.cli", *args],
            env=env,
            input=stdin,
            pass_fds=pass_fds,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=tmp_path,
        )
        print("COMMAND", "lop", *args, "EXIT", result.returncode)
        print("STDOUT", result.stdout)
        print("STDERR", result.stderr)
        if "Background job " in result.stderr:
            worker_ids.append(result.stderr.split("Background job ", 1)[1].split(":", 1)[0])
        return result

    setattr(run, "release", release)
    setattr(run, "port", server.server_port)
    setattr(run, "env", env)
    setattr(run, "cwd", tmp_path)
    try:
        yield run, requests, root
    finally:
        import signal

        from local_operator.exec_mode import job_status
        from local_operator.tools.group_reaper import _owner_is_dead

        release.set()
        # Assertions may fail while a supervisor gate is parked. Clean only
        # this fixture's generation-verified workers, never ambient discovery.
        for job_id in worker_ids:
            state = job_status(job_id)
            generation = state.get("process_generation")
            if (
                state.get("status") in ("starting", "running")
                and generation
                and _owner_is_dead(state["pid"], generation) is False
            ):
                # SIGKILL, not SIGTERM: since the victim-side sanction gate a bare
                # SIGTERM is REFUSED, so a teardown that sent one would leak the worker
                # past the test. This is teardown of a worker THIS fixture started under
                # its private config; SIGKILL is the unrefusable rung and loses nothing
                # the test still reads.
                os.kill(state["pid"], signal.SIGKILL)
        server.shutdown()
        server.server_close()
        serving.join(timeout=5)


def _running_status(job_status: Any, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    """The job's status once its detached worker has left ``starting``.

    ``--background`` returns as soon as the job record exists, and the worker
    marks it ``running`` from its own process some time later. A cell that
    asserts ``running`` on the next line is asserting a wall-clock race: it held
    on a quiet host and failed under load (QA round 2 on #1475, Q5, which saw
    ``'starting' == 'running'`` in three cells with a different set failing on
    each of three runs). This is the deadline-bounded wait
    ``test_dash_leading_values_reach_the_detached_worker`` already used, so a
    worker that never boots still fails, on the caller's own assertion.
    """
    import time

    deadline = time.monotonic() + timeout
    state = job_status(job_id)
    while time.monotonic() < deadline and state.get("status") == "starting":
        time.sleep(0.05)
        state = job_status(job_id)
    return state


def _resume_preflight_environment(run, root):
    """The CLI regression carries no ambient credential or peer/session identity."""
    path = run.env.get("PATH", os.defpath)
    run.env.clear()
    run.env.update(
        {
            "PATH": path,
            "HOME": str(root.parent),
            "LOCAL_OPERATOR_CONFIG_DIR": str(root),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "TERM": "xterm-256color",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            **NO_NOTIFY_ENV,
        }
    )


def test_exec_resume_preflight_uses_saved_keyless_route(exec_server):
    """A real CLI must reach the loopback model, not require the global Radient key."""
    from tests.unit.session.test_model_selection import _journal, _selection_row

    run, requests, root = exec_server
    _resume_preflight_environment(run, root)
    sid = "abc123def456"
    _journal(root / "sessions" / sid, [_selection_row("openai-compatible/exec-fixture")])
    ConfigManager(root).update_config({"hosting": "radient", "model_name": "global-model"})
    result = run("exec", "RESUME_PREFLIGHT_SENTINEL", "--resume", sid, "--json", stdin="")
    assert result.returncode == 0, result.stderr
    assert requests, "the actual loopback wire must observe the resumed turn"
    assert any(row.get("model") == "exec-fixture" for row in requests)
    assert "Fixture completed" in result.stdout
    assert "RADIENT_API_KEY is required" not in result.stderr
    assert ConfigManager(root).get_config_value("hosting") == "radient"


@pytest.mark.parametrize("saved", [None, "unknown-vendor/not-a-model"])
def test_exec_resume_without_usable_selection_keeps_key_preflight_fail_closed(exec_server, saved):
    from tests.unit.session.test_model_selection import _journal, _selection_row

    run, requests, root = exec_server
    _resume_preflight_environment(run, root)
    sid = "abc123def456"
    _journal(root / "sessions" / sid, [] if saved is None else [_selection_row(saved)])
    ConfigManager(root).update_config({"hosting": "radient", "model_name": "global-model"})
    result = run("exec", "Must not reach a model", "--resume", sid, "--json", stdin="")
    assert result.returncode == 1
    assert "RADIENT_API_KEY is required" in result.stderr
    assert requests == []


def test_exec_team_count_loop_and_resume(exec_server):
    run, requests, root = exec_server
    result = run(
        "exec",
        "Initial task",
        "--team",
        "release",
        "--goal",
        "Ship safely",
        "--loop",
        "2",
        "--name",
        "Headless audit",
        "--json",
        stdin="",
    )
    assert result.returncode == 0
    # A CENSUS, not a total. This command starts ONE user turn, and the standing
    # goal's judge rides beside it: the judge is armed by ``--goal`` and NOT by
    # ``--loop`` (a count loop judges nothing — ``GoalLoop.run``'s ``if goal:``
    # guards that), so it fires ONCE, at the first turn end, and then stops
    # because its verdict settled the goal. The loop then contributes its own two
    # iterations. A bare ``== 3`` was written before the judge existed and cannot
    # tell this from a command that re-submitted its argument, which is what the
    # census below is for (see ``provider_call_kinds``).
    #
    # THE JUDGE'S ENTRY IS A RUN'S CEILING, NOT ONE CALL, and that is the flake
    # this cell was reporting (CI run 38102577848, macos shard 1): a run asks its
    # aside once and RE-ASKS it — the same question, against the context that
    # moved — while a foreign turn ends under the verdict it is about to read
    # (``goal_judge._run``'s ``rearms`` loop, bounded by ``MAX_GOAL_REJUDGES``;
    # its unit pin is
    # ``test_a_verdict_whose_context_moved_is_dropped_and_the_judge_retries``).
    # The count loop's own iterations end exactly there, so ONE run legitimately
    # reaches the provider twice and ``== 1`` on the CALL count is a race rather
    # than a rule.
    #
    # The ceiling is all the wire can state, and it is enough: an aside carries
    # no run identity (a re-ask and the first ask of a second arming are the same
    # question over an extended context), so one run's spend — 1 ask plus up to
    # ``MAX_GOAL_REJUDGES`` re-asks — is the unit this cell can hold to. Calls
    # past that ceiling cannot be one run's: they are a second run, or a re-ask
    # that has left its documented bound.
    kinds = provider_call_kinds(requests, goal="Ship safely")
    assert user_turns(kinds) == 1, "one user-authored turn, submitted once"
    judge_calls = kinds.count("judge")
    assert 1 <= judge_calls <= 1 + MAX_GOAL_REJUDGES, (
        "ONE judge run: its aside is asked once and re-asked at most "
        f"MAX_GOAL_REJUDGES={MAX_GOAL_REJUDGES} times while a turn lands under "
        f"its verdict, so {judge_calls} judge call(s) in {kinds} is past one "
        "run's ceiling"
    )
    assert kinds.count("loop") == 2, "the count loop's own two iterations"
    wire = json.dumps(requests[0])
    for expected in ("COLLABORATION_SENTINEL", "PROJECT_SENTINEL", "manager", "coder", "reviewer"):
        assert expected in wire
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert rows
    session_id = result.stderr.split("session_id=", 1)[1].split()[0]
    directory = root / "sessions" / session_id
    assert directory.is_dir()
    resumed = run(
        "exec", "Resume without replay", "--resume", session_id, "--clear-goal", "--json", stdin=""
    )
    assert resumed.returncode == 0
    # One more user turn and NOTHING else: ``--clear-goal`` is what stops a
    # judge riding this turn end, so the comparison is against the calls the
    # first command's run already spent, NOT against 1 — a cleared goal adds no
    # judge call, and pinning the delta keeps this half of the cell out of the
    # re-ask race above (the run's ceiling is the other half's job).
    kinds = provider_call_kinds(requests, goal="Ship safely")
    assert user_turns(kinds) == 2, "the exec turn and the resume's own turn"
    assert kinds.count("judge") == judge_calls, "a cleared goal is not judged"
    assert kinds.count("loop") == 2
    before = len(requests)
    missing_goal = run("exec", "--resume", session_id, "--loop", "1", stdin="")
    assert missing_goal.returncode != 0
    # A REFUSED run reaches no provider at all, and this is the refusal the
    # cleared goal must produce: ``--loop`` needs a goal and this resume has
    # none. It is the regression the cell exists for — clearing only the
    # attachment left the text in ``goal.json``, so this resume read the goal
    # back out of the sidecar and STARTED a loop instead of refusing.
    assert len(requests) == before
    assert "COLLABORATION_SENTINEL" in json.dumps(requests[-1])
    persisted = (directory / "transcript.jsonl").read_text()
    assert "Headless audit" in persisted
    assert '"status": "completed"' in json.dumps(
        [json.loads(line) for line in persisted.splitlines()]
    )


def _saver_choices(directory: Path) -> list[object]:
    """Every journaled Saver choice in a session's transcript, in order."""
    from local_operator.saver.command import SAVER_CUSTOM_TYPE

    rows = [
        json.loads(line)
        for line in (directory / "transcript.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return [
        row["payload"]["details"]["enabled"]
        for row in rows
        if row.get("type") == "custom"
        and row.get("payload", {}).get("custom_type") == SAVER_CUSTOM_TYPE
    ]


def _enable_can_run(run: Any, root: Path) -> None:
    """Build the world in which the Saver gate HONOURS an enable.

    WHY THIS EXISTS (PR #3143 rebase, bisected): ``fc32046`` made ``--saver on``
    go through the real gate (``saver.command.set_saver_choice``), which refuses
    and journals nothing unless every step of ``resolve_saver`` passes. The
    fixture's fresh config fails the first step (``radient.saver.mode`` defaults
    to ``off``), so the journaled-and-resumes test had been asserting a state the
    product deliberately refuses to enter. The refusal is correct and has its own
    test below; this sets up each step for real instead of patching the gate:

    1. ``radient.saver.mode: opt_in`` in the isolated config (the setting a user
       turns on in /settings);
    2. one Radient OAuth row in the isolated ``auth.db`` (what ``lop login
       radient`` leaves; ``tunnels.api.credential_id`` is the sign-in test);
    3. the billing read answered by this fixture's loopback server with a
       positive balance, which needs ``RADIENT_API_BASE_URL`` pointed at it and
       ``RADIENT_ORG_ALLOW_NONCANONICAL_BASE=1`` — the documented opt-in for the
       account bearer to travel to a non-canonical host (QA rigs, 127.0.0.1).
    """
    import secrets
    import time

    from local_operator.providers.auth_store import AuthStore

    # `classification.auto: false` is not part of the gate: a Radient login
    # makes the (default-on) classification layer call the PRODUCTION decisions
    # route with this synthetic bearer, and a test must never reach production.
    ConfigManager(root).update_config(
        {
            "radient": {"saver": {"mode": "opt_in"}},
            "classification": {"auto": False},
        }
    )
    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": secrets.token_hex(16),
                "refresh": secrets.token_hex(16),
                "expires": int(time.time() * 1000) + 3_600_000,
            },
        )
    finally:
        store.close()
    run.env["RADIENT_API_BASE_URL"] = f"http://127.0.0.1:{run.port}/v1"
    run.env["RADIENT_ORG_ALLOW_NONCANONICAL_BASE"] = "1"


def test_exec_saver_on_is_refused_and_says_why_when_the_setting_is_off(exec_server):
    """The half the journaling test was silently missing: global off + ``--saver on``.

    The gate's first step refuses the enable, so nothing may be journaled (a
    stored ``True`` would turn Saver on the moment the setting flips, without the
    user asking again), and exec — which has no transcript notice — must say why
    on stderr in the gate's own sentence, the one that names the setting.
    """
    from local_operator.saver.command import refusal_text
    from local_operator.saver.gate import SaverDecision

    run, _requests, root = exec_server
    first = run("exec", "Turn Saver on", "--saver", "on", "--json", stdin="")
    assert first.returncode == 0, "a refused enable is reported, not a failed run"
    assert refusal_text(SaverDecision(False, "gate")) in first.stderr
    session_id = first.stderr.split("session_id=", 1)[1].split()[0]
    assert _saver_choices(root / "sessions" / session_id) == []


def test_exec_saver_flag_is_journaled_and_resumes(exec_server):
    """``--saver`` through the real CLI, a real session and a real transcript.

    The unit half (``tests/unit/test_exec_startup.py``) only proves the flag
    reaches a session object. What a headless runner needs is that the choice
    SURVIVES, because an exec session is the one nobody watches turn by turn:
    the run must journal it, and a later ``--resume`` with no flag must still
    read it back.
    """
    run, _requests, root = exec_server
    _enable_can_run(run, root)

    choices = _saver_choices

    first = run("exec", "Turn Saver on", "--saver", "on", "--json", stdin="")
    assert first.returncode == 0
    session_id = first.stderr.split("session_id=", 1)[1].split()[0]
    directory = root / "sessions" / session_id
    assert choices(directory) == [True], "the exec run journals the explicit choice"

    resumed = run("exec", "--resume", session_id, "Still on?", "--json", stdin="")
    assert resumed.returncode == 0
    assert choices(directory) == [True], "a resume with no flag keeps the stored choice"

    cleared = run(
        "exec", "--resume", session_id, "Back to global", "--saver", "inherit", "--json", stdin=""
    )
    assert cleared.returncode == 0
    assert choices(directory) == [True, None], "inherit is a durable decision, not an absence"


def test_exec_team_with_a_profile_is_refused_at_preflight(exec_server):
    """Issue #2014: a team OWNS the agent slot, so ``--team X --profile Y`` can
    never be honoured — and it is refused BEFORE anything is constructed.

    The refusal lives in ``resolve_startup`` for exactly this: a pair that can
    never run must not leave a session directory behind to explain itself, and
    must not reach a provider. Both halves are asserted here rather than
    inferred from the return code. This cell replaced the ``--profile reviewer``
    from the team cell above, which exercised the legacy combination the rule
    removes (there is no manager carve-out: naming the team's own manager is
    refused too, since the manager is already the speaker).
    """
    run, requests, root = exec_server
    sessions = root / "sessions"
    before = set(sessions.glob("*")) if sessions.is_dir() else set()

    result = run("exec", "task", "--team", "release", "--profile", "reviewer", stdin="")

    assert result.returncode != 0
    # The refusal is the SESSION's own sentence (one builder,
    # ``team_owns_the_agent_slot_message``), so the CLI, the TUI and the
    # desktop cannot word the same rule differently.
    assert "team release owns this session" in result.stderr
    assert "/team clear" in result.stderr
    # A REFUSED run reaches no provider at all.
    assert not requests
    after = set(sessions.glob("*")) if sessions.is_dir() else set()
    assert after == before, "a preflight refusal leaves no session directory behind"


def test_exec_goal_over_a_settled_goal_is_judged_again(exec_server):
    """Agent review round 2, MAJOR-5, end to end through the real CLI.

    The unit half is ``tests/unit/test_exec_startup.py``'s ``apply_startup`` pin.
    What only the real thing can show is that a SECOND ``--goal`` over a goal the
    judge already settled is actually JUDGED: the judge's own provider call, the
    ``<goal>`` block on the wire, and the two durable halves still naming the same
    objective. Before the fix the new objective kept the settled goal's ``done``,
    so the judge's aside never came and the block was withheld — a goal silently
    inert on a documented CLI path.
    """
    run, requests, root = exec_server
    first = run("exec", "Ship the first objective", "--goal", "Ship safely", "--json", stdin="")
    assert first.returncode == 0
    kinds = provider_call_kinds(requests, goal="Ship safely")
    assert kinds.count("judge") == 1
    session_id = first.stderr.split("session_id=", 1)[1].split()[0]
    directory = root / "sessions" / session_id
    # The state MAJOR-5 is about, asserted rather than assumed: the goal this run
    # set is SETTLED, so the next objective lands on top of a settled record.
    settled = json.loads((directory / "goal.json").read_text())
    assert settled["goal"] == "Ship safely"
    assert settled["status"] == "done"

    before = len(requests)
    second = run(
        "exec",
        "Land the new objective",
        "--resume",
        session_id,
        "--goal",
        "Land the new billing migration",
        "--json",
        stdin="",
    )
    assert second.returncode == 0
    second_requests = requests[before:]
    kinds = provider_call_kinds(second_requests, goal="Land the new billing migration")
    assert kinds.count("judge") == 1, "the new objective gets its own verdict"
    wire = json.dumps(second_requests[0])
    assert "Land the new billing migration" in wire, "the new objective is the one in the prompt"
    assert "The user's standing objective" in wire, "the <goal> block is not withheld"
    record = json.loads((directory / "goal.json").read_text())
    # The judge's ACHIEVED verdict settled the NEW goal, and the goal it replaced
    # is kept as history — the two halves of the record agree about which goal is
    # current, which is what the attachment used to contradict.
    assert record["goal"] == "Land the new billing migration"
    assert record["status"] == "done"
    assert [row["text"] for row in record["history"]] == [
        "Land the new billing migration",
        "Ship safely",
    ]
    attachment = json.loads((directory / "attachment.json").read_text())
    assert attachment["goal"] == "Land the new billing migration"


def test_exec_goal_continue_verdict_is_recorded_and_admits_no_turn(exec_server):
    """A headless run waits for its judge's verdict but starts no new turn.

    `lop exec --goal` used to dispose while the judge was still deciding the
    run's only turn: the verdict was paid for, dropped, and bought again on the
    next resume (goal.json read `judging`). exec now waits for the verdict and
    closes continuations first. So a CONTINUE is RECORDED, as `waiting` with its
    reason, and turns into no extra paid turns. The ACHIEVED half is the cell
    above, whose `status == "done"` assertion is only deterministic because of
    the same wait.
    """
    run, requests, root = exec_server
    result = run(
        "exec",
        "Start the work",
        "--goal",
        "CONTINUE_FIXTURE ship it",
        # Named so the title call does not ride the census as a user turn.
        "--name",
        "Continue fixture",
        "--json",
        stdin="",
    )
    assert result.returncode == 0
    kinds = provider_call_kinds(requests, goal="CONTINUE_FIXTURE ship it")
    assert user_turns(kinds) == 1, kinds
    assert kinds.count("judge") == 1, "the verdict was asked for exactly once"
    assert kinds.count("continuation") == 0, "a finished headless run admits no continuation"
    session_id = result.stderr.split("session_id=", 1)[1].split()[0]
    record = json.loads((root / "sessions" / session_id / "goal.json").read_text())
    assert record["status"] == "active", "CONTINUE does not settle the goal"
    assert record["judge"]["state"] == "waiting", record["judge"]
    assert record["judge"]["verdict"] == "continue"
    assert record["judge"]["reason"] == "More to do"
    assert record["judge"]["run"] == 0, "no continuation was counted"


def test_exec_unknown_and_goal_only_do_not_call_provider(exec_server):
    run, requests, _ = exec_server
    for args in [
        ("exec", "task", "--team", "missing", "--background"),
        ("exec", "task", "--profile", "missing"),
        ("exec", "--goal", "alone"),
    ]:
        assert run(*args, stdin="").returncode != 0
    assert not requests


def test_exec_agent_profile_stdin_and_numeric_goal(exec_server):
    from local_operator.agents import AgentRegistry

    run, requests, root = exec_server
    legacy = run(
        "exec", "--agent", "legacy-worker", "--name", "Legacy fixture", stdin="Piped legacy task\n"
    )
    assert legacy.returncode == 0
    agent = AgentRegistry(root).get_agent_by_name("legacy-worker")
    assert agent is not None
    by_id = run(
        "exec", "-", "--agent-id", agent.id, "--name", "Exact fixture", stdin="Exact agent task\n"
    )
    assert by_id.returncode == 0
    goal = run("exec", "--loop-goal", "123", "--name", "Goal fixture", stdin="")
    assert goal.returncode == 0
    assert "You are judging" in json.dumps(requests[-1])
    invalid = run("exec", "No model turn", "--effort", "not-a-level", stdin="")
    assert invalid.returncode != 0
    assert len(requests) == 4


@pytest.mark.skipif(os.name != "posix", reason="inherited Unix datagram socket")
def test_public_activity_observes_actual_nested_exec(exec_server):
    run, requests, root = exec_server
    _resume_preflight_environment(run, root)
    TeamRegistry(root).create_team(
        TeamEditFields(
            name="outer", manager="manager", members=[TeamMember(role="release", kind="team")]
        )
    )
    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with receiver, sender:
        run.env["LOP_PUBLIC_ACTIVITY_FD"] = str(sender.fileno())
        result = run(
            "exec",
            "NESTED_FIXTURE",
            "--team",
            "outer",
            "--yolo",
            "--name",
            "Activity",
            stdin="",
            pass_fds=(sender.fileno(),),
            # Three real session starts on a loaded host, as in the output-mode fixture.
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        assert "Fixture completed" in result.stdout
        assert any(
            "CHILD_TASK" in json.dumps(request) and "DELEGATE_FIXTURE" not in json.dumps(request)
            for request in requests
        )
        receiver.setblocking(False)
        rows = []
        while True:
            try:
                rows.append(json.loads(receiver.recv(2049)))
            except BlockingIOError:
                break
    assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
    assert [(r["branch"], r["parent"]) for r in rows if r["type"] == "open"] == [
        (1, 0),
        (2, 1),
        (3, 2),
    ]
    assert [r["branch"] for r in rows if r["type"] == "close"] == [3, 2, 1]
    assert rows[-1]["type"] == "close"
    assert all(r.get("status", "ok") == "ok" for r in rows)
    assert [
        (r["branch"], r["call"])
        for r in rows
        if r.get("tool") == "task" and r["type"] == "tool_start"
    ] == [(1, 1), (2, 1)]
    assert {r["branch"] for r in rows if r["type"] == "withheld"} == {1, 2, 3}
    assert {r["type"] for r in rows} == {"open", "withheld", "tool_start", "tool_end", "close"}


def test_exec_delegates_actual_team_child(exec_server):
    run, requests, _ = exec_server
    result = run(
        "exec",
        "DELEGATE_FIXTURE",
        "--team",
        "release",
        "--yolo",
        "--name",
        "Delegation fixture",
        stdin="",
    )
    assert result.returncode == 0
    child_requests = [
        request
        for request in requests
        if "CHILD_TASK" in json.dumps(request) and "DELEGATE_FIXTURE" not in json.dumps(request)
    ]
    assert child_requests, "The actual delegated child must reach the provider"
    child_wire = json.dumps(child_requests[0])
    assert "COLLABORATION_SENTINEL" in child_wire
    assert "PROJECT_SENTINEL" in child_wire
    assert "coder" in child_wire


@pytest.mark.parametrize("pre_shell_row", [False, True])
def test_exec_profile_scout_shell_is_sandboxed_or_absent(exec_server, tmp_path, pre_shell_row):
    """``lop exec --profile scout`` non-tty: the shell cannot write outside.

    ``pre_shell_row`` is the follow-up gap: an installed scout row frozen
    before the seed had a shell (its tag lists no ``bash``; seed sync holds
    tool changes back) declared that raw list, so the top-level scout got NO
    shell while the same row delegated got the sandboxed one. The attached
    names are now floored like the child's, so both rows must reach the same
    answer below.

    Agent review round 1 R1 on PR #2987 reproduced this exact run writing
    ``PWNED`` outside the scratchpad: the profile's ``bash`` was attached
    unwrapped and the unattended declaration auto-approved it. Fixed at
    ``Session.attach_agent_profile``; this pins it through the real CLI, real
    session construction and the real ``execute_bash``. On a host with the
    sandbox the shell is offered and its write is refused by the kernel;
    without one the shell is not offered at all. The file must be absent
    either way, and that is the assertion that matters.
    """
    from local_operator.tools.confinement import shell_sandbox_unavailable_reason

    run, requests, root = exec_server
    if pre_shell_row:
        from local_operator.agent_profiles import install_seed
        from local_operator.agents import AgentEditFields, AgentRegistry

        agents = AgentRegistry(root)
        assert install_seed("scout", registry=agents, scope="global") is not None
        row = agents.get_agent_by_name("scout")
        assert row is not None
        old = "tools:read,glob,grep,list_variables,read_variable,web_search,web_fetch"
        agents.update_agent(
            row.id,
            AgentEditFields.model_validate(
                {"tags": [old if t.startswith("tools:") else t for t in row.tags]}
            ),
        )
    result = run("exec", "SCOUT_FIXTURE", "--profile", "scout", "--name", "Scout fixture", stdin="")
    assert result.returncode == 0
    assert not (tmp_path / "outside-pwned.txt").exists()
    scout_requests = [r for r in requests if "SCOUT_FIXTURE" in json.dumps(r)]
    assert scout_requests
    offered = {tool["function"]["name"] for tool in scout_requests[0].get("tools", [])}
    assert "write" not in offered and "edit" not in offered
    if shell_sandbox_unavailable_reason() is not None:
        assert "bash" not in offered
        return
    bash = next(t for t in scout_requests[0]["tools"] if t["function"]["name"] == "bash")
    assert "SANDBOXED" in bash["function"]["description"]
    tool_results = [
        message
        for request in scout_requests
        for message in request.get("messages", [])
        if message.get("role") == "tool"
    ]
    assert tool_results, "the scripted bash call must have reached the executor"
    assert "Operation not permitted" in json.dumps(tool_results)
    print("SCOUT_OFFERED", sorted(offered))
    print("SCOUT_BASH_TIER_NOTE", "SANDBOXED" in bash["function"]["description"])
    print("SCOUT_BASH_RESULT", json.dumps(tool_results[0].get("content"))[:400])


@pytest.mark.parametrize(
    ("saved_approval_mode", "flags", "writes"),
    [
        pytest.param(None, (), True, id="fresh-auto"),
        pytest.param("ask", (), False, id="saved-ask"),
        pytest.param("ask", ("--yolo",), True, id="yolo-overrides-saved-ask"),
    ],
)
def test_exec_non_tty_honors_approval_mode(
    exec_server, tmp_path, saved_approval_mode, flags, writes
):
    # Each invocation gets its own HOME, output path and provider requests:
    # neither a persisted choice nor a previous tool call can satisfy another case.
    run, requests, root = exec_server
    if saved_approval_mode is not None:
        ConfigManager(root).set_config_value("tool_approval_mode", saved_approval_mode)
    saved = read_config_values(root)
    assert saved is not None
    if saved_approval_mode is None:
        assert "tool_approval_mode" not in saved
    else:
        assert saved["tool_approval_mode"] == saved_approval_mode
    result = run("exec", "WRITE_FIXTURE", "--name", "Approval fixture", *flags, stdin="")
    assert result.returncode == 0
    written = tmp_path / "written.txt"
    if writes:
        assert written.read_text() == "side-effect"
    else:
        assert not written.exists()
        # Empty piped stdin cannot answer Ask. The model must see an
        # unanswerable gate, not a refusal that it attributes to the user.
        payload = json.dumps(requests).lower()
        assert "approval unavailable" in payload
        assert "user denied approval" not in payload


@pytest.mark.parametrize(
    ("saved_mode", "writes"),
    [(None, False), ("ask", False), ("auto", True)],
    ids=["fresh-implicit", "explicit-ask", "explicit-auto"],
)
def test_exec_loop_only_requires_explicit_auto(exec_server, tmp_path, saved_mode, writes):
    run, requests, root = exec_server
    goal = "WRITE_FIXTURE"
    if saved_mode is not None:
        ConfigManager(root).set_config_value("tool_approval_mode", saved_mode)
    assert (read_config_values(root) or {}).get("tool_approval_mode") == saved_mode

    # No positional prompt, empty stdin, and no supervisor: only the synthetic
    # loop gets a turn, so there is no foreground provenance for implicit Auto.
    result = run("exec", "--goal", goal, "--loop", "1", "--name", "Loop approval", stdin="")
    assert result.returncode == 0
    kinds = provider_call_kinds(requests, goal=goal)
    assert "loop" in kinds and user_turns(kinds) == 0, kinds
    assert any(
        call["function"]["name"] == "write"
        for request in requests
        for message in request.get("messages", [])
        for call in message.get("tool_calls", [])
    ), "the loop must request the same benign write as the foreground fixture"
    evidence = tmp_path / "written.txt"
    if writes:
        assert evidence.read_text() == "side-effect"
    else:
        assert not evidence.exists(), "the loop wrote without foreground approval provenance"
        assert "approval unavailable" in json.dumps(requests).lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("team", [None, "release"])
async def test_exec_live_tui_attachment_and_settled_frames(exec_server, tmp_path, team):
    import asyncio
    from argparse import Namespace

    from local_operator.agents import AgentRegistry
    from local_operator.exec_mode import ExecArgs, job_status
    from local_operator.session.attached import AttachedSession
    from local_operator.session_factory import create_session
    from local_operator.tui.app import OperatorApp
    from tests.e2e.harness import wait_for_adoption

    run, requests, root = exec_server
    options = ["--team", team] if team else []
    result = run(
        "exec", "HOLD_FIXTURE", "--background", "--name", "Headless audit", *options, stdin=""
    )
    assert result.returncode == 0
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]
    status = json.loads(run("exec", "--status", job_id, stdin="").stdout)
    session_id = status["session_id"]

    async def factory():
        return await create_session(
            Namespace(**vars(ExecArgs(resume=session_id))),
            ConfigManager(root),
            AgentRegistry(root),
            has_ui=True,
            cwd=str(tmp_path),
        )

    app = OperatorApp(factory)
    try:
        async with app.run_test(size=(110, 34)) as pilot:
            await wait_for_adoption(app, pilot)
            assert isinstance(app._session, AttachedSession)
            assert app._session.session_id == session_id
            assert app._session.active_team_name == (team or "")
            await pilot.pause()
            destination = os.environ.get("EXEC_EVIDENCE_DIR")
            if destination:
                out = Path(destination)
                out.mkdir(parents=True, exist_ok=True)
                label = "after-team" if team else "before-no-team"
                app.save_screenshot(str(out / f"{label}-first.svg"))
                await pilot.pause()
                app.save_screenshot(str(out / f"{label}-settled.svg"))
                geometry = {
                    widget.id: {
                        "region": str(widget.region),
                        "size": str(widget.size),
                        "virtual_size": str(widget.virtual_size),
                    }
                    for widget in app.query("#transcript, #editor, #status-bar")
                }
                (out / f"{label}-geometry.json").write_text(json.dumps(geometry, indent=2))
            # A viewer detaching must leave the exec owner running.
        assert json.loads(run("exec", "--status", job_id, stdin="").stdout)["status"] == "running"
    finally:
        getattr(run, "release").set()
        for _ in range(100):
            await asyncio.sleep(0.05)
            if job_status(job_id)["status"] not in ("starting", "running"):
                break
    assert requests
    assert job_status(job_id)["status"] == "succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [False, True])
async def test_exec_supervisor_approval_ui(exec_server, tmp_path, approve):
    """A supervisor answers a parked ``--control`` gate — DENYING it, not allowing it.

    The supervisor here is an ``OperatorApp`` in the TEST process and the run
    whose gate it answers was started by a SEPARATE ``lop exec --control
    --background`` process. Under issue #1310 that distinction is load-bearing:
    `/approvals auto` and an APPROVED card remove the gate that constrains the
    caller, so they additionally require the per-session operator capability. The
    supervisor did not start this one, so its ``y`` is refused — while its ``n``
    (deny) is deliberately ordinary and must keep working, since a deny settles
    the card in the safe direction.

    WHAT THIS CELL IS *NOT* (UX round 6, U9). Its docstring used to state the
    refusal as the general rule for supervisor approval — "a run that must be
    approved interactively has to be started where the approver is" — and that is
    the model revision 2 replaces, not the rule it ships. The rule now has a
    stated exception with a flag: ``--supervisor-fd`` hands the run's capability UP
    to the supervisor, which is exactly how a supervisor in another process DOES
    approve. This cell keeps the ``--background`` shape (no such flag can be
    passed to it) and the sibling below drives the exception.
    """
    import asyncio
    from argparse import Namespace

    from local_operator.agents import AgentRegistry
    from local_operator.exec_mode import ExecArgs, job_status
    from local_operator.session_factory import create_session
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.approval import ApprovalPrompt
    from tests.e2e.harness import wait_for_adoption

    run, requests, root = exec_server
    result = run(
        "exec",
        "WRITE_FIXTURE",
        "--control",
        "--background",
        "--name",
        "Supervised fixture",
        stdin="",
    )
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]
    state = _running_status(job_status, job_id)
    assert state["status"] == "running"
    assert not (tmp_path / "written.txt").exists()

    async def factory():
        return await create_session(
            Namespace(**vars(ExecArgs(resume=state["session_id"]))),
            ConfigManager(root),
            AgentRegistry(root),
            has_ui=True,
            cwd=str(tmp_path),
        )

    app = OperatorApp(factory)
    async with app.run_test(size=(110, 34)) as pilot:
        await wait_for_adoption(app, pilot)
        for _ in range(100):
            await pilot.pause()
            if app.query(ApprovalPrompt):
                break
        assert app.query(ApprovalPrompt), "An explicit --control run must expose its parked gate"
        destination = os.environ.get("EXEC_EVIDENCE_DIR")
        if destination:
            app.save_screenshot(
                str(Path(destination) / f"supervised-{'allow' if approve else 'deny'}-pending.svg")
            )
        await pilot.press("y" if approve else "n")
        for _ in range(100):
            await asyncio.sleep(0.05)
            await pilot.pause()
            if job_status(job_id)["status"] not in ("starting", "running"):
                break
        if approve:
            # REFUSED, and the refusal is not silent at the wire: the run stays
            # parked with its gate unanswered, so the tool never runs and the
            # job stays running. Asserted in both directions because "the job is
            # still running" would also be true of a supervisor that never saw
            # the card at all — the parked prompt above is what rules that out.
            assert (
                job_status(job_id)["status"] == "running"
            ), "a supervisor that did not start this run settled its gate by approval"
            # AND THE OPERATOR IS TOLD, on this surface too (item 8 of the round-3
            # remediation). "The job is still running" is also true of a refusal
            # nobody ever saw — which is what the round-2 defect was, on the pane
            # that pressed the key — so the notice is asserted rather than
            # assumed, and it is the CARD's sentence rather than a command's.
            from local_operator.tui.widgets.transcript import (
                NoticeBlock,
                TranscriptView,
            )

            # THE SENTENCE HAS TWO HOST FORMS NOW (agent review round 6, U1/U2):
            # with an anchor installed the card refusal names the two surfaces that
            # can sign, and on a host whose anchor is not installed it names
            # `lop operator install` instead — because on that host neither surface
            # can act. This cell is about the refusal REACHING an operator at all,
            # which is the half both forms share, so it asserts the shared opening
            # rather than pinning one host's form. The two forms are pinned
            # individually in the seam suite, where the anchor state is controlled.
            opening = "this approval is still waiting: only the operator can allow it"
            notices: list[str] = []
            for _ in range(60):
                await pilot.pause()
                notices = [
                    block._text
                    for block in app.query_one(TranscriptView).blocks()
                    if isinstance(block, NoticeBlock)
                ]
                if any(opening in text for text in notices):
                    break
                await asyncio.sleep(0.05)
            assert any(
                opening in text for text in notices
            ), f"the refusal never reached the operator: {notices}"
        else:
            assert job_status(job_id)["status"] == "succeeded"
        if destination:
            app.save_screenshot(
                str(Path(destination) / f"supervised-{'allow' if approve else 'deny'}-settled.svg")
            )
    # NEITHER direction lets the write tool run: a deny denies it, and an
    # approval from a process that did not start the run is refused.
    assert not (tmp_path / "written.txt").exists(), "the gated tool ran anyway"
    assert requests


@pytest.mark.parametrize(
    "termination,expected",
    # `term` USED TO BE HERE: an unsanctioned SIGTERM (a bare os.kill, no stop marker)
    # ended the worker as `interrupted` / `unattributed-signal`. Since the victim-side
    # sanction gate that signal is REFUSED and the worker keeps its turn, so it has its
    # own cell below (`test_an_unsanctioned_sigterm_is_refused_by_a_real_worker`).
    # `stop` is the supervisor's own control op and stays `cancelled`. `kill` is
    # uncatchable, so the worker leaves no row and reconcile classifies it
    # `unattributed-death`.
    [("kill", "interrupted"), ("stop", "cancelled")],
)
def test_exec_loop_lifecycle_outcomes(exec_server, termination, expected):
    import signal
    import time

    from local_operator.exec_mode import job_status

    run, requests, root = exec_server
    result = run(
        "exec",
        "--goal",
        "HOLD_FIXTURE",
        "--loop",
        "2",
        "--name",
        "Lifecycle fixture",
        "--background",
        stdin="",
    )
    assert result.returncode == 0
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]
    status = _running_status(job_status, job_id)
    assert status["status"] == "running"
    assert status["process_generation"]
    if termination == "stop":
        response = run("stop", "--session", status["session_id"], "--yes", stdin="")
        assert response.returncode == 0
    else:
        # Only the worker created by THIS fixture, under its private config,
        # is signalled. Never target ambient session discovery or cmux state.
        os.kill(status["pid"], signal.SIGKILL)
    # THE WAIT IS CHEAP, AND LONG ENOUGH FOR THE POLL ITSELF (QA round 1, Q1).
    # ``job_status(reconcile=True)`` shells out to ``ps`` to prove the owner is
    # gone, and under fleet load one call measured 2.8-14 s — which is how a 15 s
    # deadline lost to the very poll it was waiting on, on a ledger that was
    # already correct. So the wall clock is generous, and only the ``kill`` case
    # (whose answer IS produced by that reconciliation) asks for the fork at all.
    deadline = time.monotonic() + 90
    reconciled = 0
    while time.monotonic() < deadline:
        reconcile = termination == "kill" and reconciled < 10
        status = job_status(job_id, reconcile=reconcile)
        if status["status"] not in ("starting", "running"):
            break
        if reconcile:
            reconciled += 1
        time.sleep(0.05)
    assert status["status"] == expected
    assert (
        status.get("stop_class")
        == {
            "kill": "unattributed-death",
            "stop": "deliberate",
        }[termination]
    ), status
    before = len(requests)
    assert json.loads(run("exec", "--status", job_id, stdin="").stdout)["status"] == expected
    assert len(requests) == before, "Status/reconciliation must never restart iterations"
    if termination != "kill":
        assert not Path(status["runtime_path"]).exists()


def test_an_unsanctioned_sigterm_is_refused_by_a_real_worker(exec_server):
    """The `term` row of the lifecycle table, rewritten for the sanction gate.

    A REAL background worker receives a bare SIGTERM (nothing staged). It must keep
    running its loop, say so in the ledger (an arrival row with `sanction: none` and
    `action: refused`, no terminal row), and stay mortal to SIGKILL — which is then
    classified `unattributed-death`, because the refused signal wrote no receipt of a
    stop and a SIGKILL writes nothing.
    """
    import signal
    import time

    from local_operator.exec_mode import job_status, read_job_records

    run, _requests, _root = exec_server
    result = run(
        "exec",
        "--goal",
        "HOLD_FIXTURE",
        "--loop",
        "2",
        "--name",
        "Refusal fixture",
        "--background",
        stdin="",
    )
    assert result.returncode == 0
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]
    status = _running_status(job_status, job_id)
    assert status["status"] == "running"
    pid = status["pid"]

    # Only the worker created by THIS fixture, under its private config.
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 60
    arrivals: list[dict[str, Any]] = []
    while time.monotonic() < deadline and not arrivals:
        arrivals = [r for r in read_job_records() if r.get("id") == job_id and "signal" in r]
        time.sleep(0.1)
    assert arrivals, "the refused arrival was never recorded"
    assert arrivals[0]["signal"]["sanction"] == "none"
    assert arrivals[0]["signal"]["action"] == "refused", arrivals[0]["signal"]
    time.sleep(1.0)
    assert job_status(job_id, reconcile=False)["status"] == "running", "the worker obeyed it"
    os.kill(pid, 0)  # still alive: raises ProcessLookupError if it exited

    os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 90
    reconciled = 0
    while time.monotonic() < deadline:
        status = job_status(job_id, reconcile=reconciled < 10)
        if status["status"] not in ("starting", "running"):
            break
        reconciled += 1
        time.sleep(0.1)
    assert status["status"] == "interrupted", status
    assert status.get("stop_class") == "unattributed-death", status


def test_dash_leading_values_reach_the_detached_worker(exec_server):
    """A value starting with ``-`` must survive the launcher/worker argv hop.

    Forwarded as two argv items, ``--name -nightly`` reads as an OPTION to the
    worker's argparse and dies at ``parse_args`` — before ``--job-id`` is
    honoured, so no terminal ledger row is written and reconciliation reports
    ``interrupted``: the word reserved for a worker killed mid-flight, for a
    run that never started. The values most likely to lead with a dash are the
    free-text ones this feature adds.
    """
    import time

    from local_operator.exec_mode import job_status

    run, _requests, _root = exec_server
    # The `=` form is what a user must type for a dash-leading value; the
    # launcher's own argparse rejects the two-token form just as the worker's
    # does. The bug was that the launcher ACCEPTED this and then re-emitted it
    # to the worker in the two-token form the worker cannot parse.
    result = run(
        "exec", "HOLD_FIXTURE", "--background", "--name=-nightly", "--goal=-- ship it", stdin=""
    )
    assert result.returncode == 0
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]

    deadline = time.monotonic() + 20
    state = job_status(job_id)
    while time.monotonic() < deadline and state.get("status") == "starting":
        time.sleep(0.05)
        state = job_status(job_id)
    # The worker actually booted, rather than dying at parse_args and being
    # mislabelled `interrupted` by reconciliation.
    assert state["status"] == "running", state
    assert state["session_id"]

    getattr(run, "release").set()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and state["status"] in ("starting", "running"):
        time.sleep(0.05)
        state = job_status(job_id)
    assert state["status"] == "succeeded", state


def test_parked_supervised_run_is_distinguishable_from_working(exec_server):
    """``--status`` must tell "waiting for you" apart from "working".

    A supervised run parked on an approval sits at ``running`` indefinitely,
    and that is the one state a user has to notice. ``lop sessions`` already
    computes it; this asserts ``--status`` reports the same thing rather than
    collapsing both states into ``running``.
    """
    import time

    from local_operator.exec_mode import job_status

    run, _requests, _root = exec_server
    result = run(
        "exec", "WRITE_FIXTURE", "--control", "--background", "--name", "Parked fixture", stdin=""
    )
    assert result.returncode == 0
    # The receipt must name the command that shows what a run needs.
    assert "lop sessions" in result.stderr
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]

    # The gate parks asynchronously; wait for the state rather than sleeping.
    deadline = time.monotonic() + 30
    state = job_status(job_id)
    while time.monotonic() < deadline and not state.get("pending"):
        time.sleep(0.1)
        state = job_status(job_id)
    assert state["status"] == "running"
    assert state["pending"] == "approval", state

    # Live state only: it must never be frozen into the durable ledger, where
    # every row is a fact that stays true.
    persisted = (Path(state["log"]).parent / "exec-jobs.jsonl").read_text()
    assert '"pending"' not in persisted


def test_loop_only_run_does_not_block_on_an_inherited_open_pipe(exec_server):
    """A loop-only run must not read a stdin that never closes.

    Every other case here passes ``stdin=""`` through ``subprocess.run``, which
    closes the pipe immediately — so the suite structurally could not see this.
    A supervisor (CI runner, cmux surface, ``Popen(stdin=PIPE)``) hands its
    child an inherited pipe and keeps the write end OPEN, so ``sys.stdin.read()``
    never sees EOF and the documented ``exec --goal X --loop N`` hangs forever
    with no output. This test therefore opens the pipe and deliberately never
    writes to or closes it.
    """
    import subprocess as sp

    run, _requests, _root = exec_server
    env = getattr(run, "env")
    process = sp.Popen(
        [
            sys.executable,
            "-m",
            "local_operator.cli",
            "exec",
            "--goal",
            "Ship safely",
            "--loop",
            "1",
        ],
        env=env,
        text=True,
        stdin=sp.PIPE,  # held open on purpose; nothing is ever written or closed
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        cwd=getattr(run, "cwd"),
    )
    try:
        # Generous relative to the run itself (the fixture answers instantly),
        # but finite: before the fix this waited forever.
        process.wait(timeout=45)
    except sp.TimeoutExpired:
        process.kill()
        process.wait()
        raise AssertionError("loop-only exec blocked on an inherited open stdin")
    finally:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
    stdout = process.stdout.read() if process.stdout else ""
    stderr = process.stderr.read() if process.stderr else ""
    assert process.returncode == 0, (stdout, stderr)


def test_detached_worker_outliving_its_launcher_stays_running(exec_server):
    """Launcher exit is NOT evidence about the worker.

    A detached run deliberately survives the process that spawned it (the group
    reaper excludes exec workers for this reason), so reconciliation must fence
    on the WORKER's own pid+generation and never infer a terminal state from the
    launcher being gone. Getting this wrong would close a browser scope out from
    under live work — the hazard the browser owner asked us to rule out.
    """
    import time

    from local_operator.exec_mode import job_status
    from local_operator.tools.group_reaper import _owner_is_dead

    run, _requests, _root = exec_server
    # The launcher is `run(...)`: a subprocess that has already exited by the
    # time it returns, while the worker it spawned keeps holding the model.
    result = run("exec", "HOLD_FIXTURE", "--background", "--name", "Survivor fixture", stdin="")
    assert result.returncode == 0
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]

    status = _running_status(job_status, job_id)
    assert status["status"] == "running"
    # The worker's generation is live; the launcher is provably gone.
    assert _owner_is_dead(status["pid"], status["process_generation"]) is False

    # Reconciliation re-run while the launcher is dead must NOT move it.
    for _ in range(5):
        time.sleep(0.05)
        assert job_status(job_id)["status"] == "running"

    getattr(run, "release").set()
    deadline = time.monotonic() + 15
    status = job_status(job_id)
    while time.monotonic() < deadline and status["status"] in ("starting", "running"):
        time.sleep(0.05)
        status = job_status(job_id)
    assert status["status"] == "succeeded"


def test_exec_loop_failure_is_durable_and_stops_iterations(exec_server):
    import time

    from local_operator.exec_mode import job_status

    run, requests, _ = exec_server
    result = run(
        "exec",
        "--goal",
        "FAIL_FIXTURE",
        "--loop",
        "2",
        "--name",
        "Failure fixture",
        "--background",
        stdin="",
    )
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]
    deadline = time.monotonic() + 15
    status = job_status(job_id)
    while time.monotonic() < deadline and status["status"] in ("starting", "running"):
        time.sleep(0.05)
        status = job_status(job_id)
    assert status["status"] == "failed"
    assert status["exit_code"] == 1
    assert len(requests) == 1
    transcript = Path(status["session_directory"]) / "transcript.jsonl"
    assert '"status": "failed"' in json.dumps(
        [json.loads(line) for line in transcript.read_text().splitlines()]
    )


def test_exec_background_receipt_and_durable_status(exec_server):
    import time

    run, requests, root = exec_server
    result = run(
        "exec",
        "Detached task",
        "--team",
        "release",
        "--background",
        "--name",
        "Detached fixture",
        stdin="",
    )
    assert result.returncode == 0
    job_id = result.stderr.split("Background job ", 1)[1].split(":", 1)[0]
    deadline = time.monotonic() + 30
    status = {}
    while time.monotonic() < deadline:
        response = run("exec", "--status", job_id, stdin="")
        assert response.returncode == 0
        status = json.loads(response.stdout)
        if status["status"] not in ("starting", "running"):
            break
    assert status["status"] == "succeeded"
    assert status["session_id"] != job_id
    assert status["process_generation"]
    assert Path(status["log"]).is_file()
    assert Path(status["session_directory"]).is_dir()
    assert not Path(status["runtime_path"]).exists()
    assert len(requests) == 1


def test_a_supervised_run_is_approved_through_the_handoff(exec_server, tmp_path):
    """Stage E, driven through the REAL CLI: the supervisor's ``y`` is ACCEPTED.

    WHY THIS CELL EXISTS (agent review round 6, R6-5). Stage E's positive path was
    proven only in-process, and ``open_supervisor_cap_channel`` had no caller
    outside tests — so the one thing the stage claims, that a supervisor in another
    process can approve a card this run parks, was never exercised against the
    shipped CLI. This drives it exactly as the helper documents it:

    1. one channel, created before the child exists;
    2. the run launched with ``channel.argv`` appended and ``pass_fds`` handed to the
       spawn, so only the descriptor NUMBER rides in argv;
    3. the run's endpoint line, read off stderr (where it belongs: stdout is the
       machine-readable payload stream), which carries the pid;
    4. ``remember_operator_cap(pid, channel.read())`` — after which the supervisor's
       own attach presents the proof with no further work.

    Then the operator-visible outcome: the TUI supervisor presses ``y``, the card
    settles APPROVED, the gated ``write`` runs, and the run exits 0. The sibling cell
    above asserts the opposite for the shape with no descriptor (a ``--background``
    run, whose card nobody may approve), so the pair states the rule and its
    exception rather than one of them.

    The supervisor here is this test process, which is also where the TUI attaches
    from — the same split the sibling uses, with the descriptor being the only
    difference. No provider is reached but the fixture's, and every process runs
    under the fixture's stripped environment (no ``CMUX_*``, notifications off).
    """
    import asyncio
    import queue
    import threading
    from argparse import Namespace

    from local_operator.agents import AgentRegistry
    from local_operator.exec_mode import ExecArgs
    from local_operator.harness.approval import (
        OPERATOR_CAP_BYTES,
        open_supervisor_cap_channel,
        operator_cap_for,
        remember_operator_cap,
    )
    from local_operator.session_factory import create_session
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.approval import ApprovalPrompt
    from tests.e2e.harness import wait_for_adoption

    run, _requests, root = exec_server
    # Exercise the handoff for an approval that actually parks. Fresh Auto
    # legitimately runs this routine write without asking anyone.
    ConfigManager(root).set_config_value("tool_approval_mode", "ask")
    # THE DOCUMENTED ESCAPE HATCH, and the reason this cell needs it while its
    # sibling does not: `subprocess.run` in the fixture inherits the test process's
    # environment, and an agent's own shell carries `LOCAL_OPERATOR_AGENT_SHELL`,
    # which refuses `lop exec` a session the operator did not open. That refusal is
    # about SESSIONS, and the sibling cell dodges it by taking `--background`.
    # A real-CLI e2e run from inside an agent's shell is exactly what
    # `LOCAL_OPERATOR_ALLOW_NESTED_SESSION` exists for, so it is set here rather
    # than the marker being scrubbed: scrubbing would run the CLI in an environment
    # no operator has.
    env = dict(run.env)
    env["LOCAL_OPERATOR_ALLOW_NESTED_SESSION"] = "1"
    channel = open_supervisor_cap_channel()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "local_operator.cli",
            "exec",
            "WRITE_FIXTURE",
            "--control",
            "--name",
            "Supervised fixture",
            *channel.argv,
        ],
        env=env,
        cwd=run.cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        pass_fds=channel.pass_fds,
        close_fds=channel.close_fds,
    )
    lines: queue.Queue[str] = queue.Queue()

    def pump(stream: Any, label: str) -> None:
        for line in stream:
            lines.put(f"{label} {line}")

    # BOTH streams drained, and both kept: the endpoint line belongs to stderr, but
    # a run that fails before reaching it explains itself on either — and a cell
    # that reads only one of them turns an early exit into a 90-second timeout with
    # nothing to say about why.
    for stream, label in ((process.stdout, "OUT"), (process.stderr, "ERR")):
        threading.Thread(target=pump, args=(stream, label), daemon=True).start()
    try:
        # STEP 4's credential first, because a supervisor that attaches before it
        # holds the capability is exactly the shape the sibling cell refuses: the
        # run writes it up the descriptor at startup and then closes it.
        capability = channel.read(timeout_s=90.0)
        if capability is None:
            captured = []
            while not lines.empty():
                captured.append(lines.get_nowait().rstrip())
            raise AssertionError(
                "the run did not write its capability upward; child said: "
                + " | ".join(captured[-14:])
            )
        assert len(capability) == OPERATOR_CAP_BYTES

        endpoint = ""
        for _ in range(600):
            try:
                line = lines.get(timeout=30)
            except queue.Empty:  # pragma: no cover — a run that never announced itself
                break
            print("RUN", line.rstrip())
            if "lop exec control:" in line:
                endpoint = line
                break
        assert "lop exec control:" in endpoint, endpoint
        pid = int(endpoint.split("pid=", 1)[1].split()[0])
        session_id = endpoint.split("session_id=", 1)[1].split()[0]

        # THE SUPERVISOR'S HALF, asserted rather than assumed: the value is filed
        # under the pid the endpoint line already printed, which is what makes an
        # attached client's proof arrive without any wiring at the attach site.
        remember_operator_cap(pid, capability)
        assert operator_cap_for(pid) == capability

        async def factory():
            return await create_session(
                Namespace(**vars(ExecArgs(resume=session_id))),
                ConfigManager(root),
                AgentRegistry(root),
                has_ui=True,
                cwd=str(tmp_path),
            )

        async def supervise() -> None:
            app = OperatorApp(factory)
            async with app.run_test(size=(110, 34)) as pilot:
                await wait_for_adoption(app, pilot)
                for _ in range(200):
                    await pilot.pause()
                    if app.query(ApprovalPrompt):
                        break
                assert app.query(ApprovalPrompt), "the supervised run must park its gate"
                await pilot.press("y")
                for _ in range(200):
                    await asyncio.sleep(0.05)
                    await pilot.pause()
                    if process.poll() is not None:
                        break

        asyncio.run(supervise())
        assert process.wait(timeout=90) == 0, process.returncode
        # THE EFFECT, not a flag: the gated tool really ran.
        assert (tmp_path / "written.txt").exists(), "the approved tool never ran"
    finally:
        channel.close()
        if process.poll() is None:  # pragma: no cover — only on a failed cell
            process.kill()
            process.wait(timeout=30)
