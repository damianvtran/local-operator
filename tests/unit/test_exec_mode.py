"""Tests for headless exec mode, the print renderer, and the background worker.

Engine-free by construction: a scripted ``FakeSession`` implements the
``SessionProtocol`` surface and is injected through the documented seams
(``exec_mode.default_session_factory`` and ``exec_worker.run``'s factory
parameter). Background spawning is verified by monkeypatching
``exec_mode.spawn_disclaimed`` — the one spawn seam — so no real detached
processes are created.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from local_operator import exec_mode, exec_worker
from local_operator.exec_mode import ExecArgs, build_worker_argv, slugify
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelSpec,
    NoticeEvent,
    OutputValidationEvent,
    ReasoningDeltaEvent,
    TextContent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolResult,
)
from local_operator.headless_print import PrintRenderer, printable_event, run_print_mode
from local_operator.interpreter import SAFE_PATH_FLAG
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.session.naming import ConversationName
from local_operator.session.protocol import CompactionOutcome, RuntimeLocality

# --- Fakes ---------------------------------------------------------------------


class FakeSession:
    """Scripted SessionProtocol: emits a fixed event list per prompt call."""

    # Runtime role (SessionProtocol). This fake stands in for an OWNER:
    # it carries no attached runtime, which is what the absent legacy
    # `is_remote` meant.
    owns_runtime = True
    outcome_is_synchronous = True
    runtime_locality: RuntimeLocality = "this-process"

    def __init__(self, scripts: list[list[AgentEvent]]) -> None:
        self.scripts = scripts
        self.prompts: list[str] = []
        self.handlers: list[Any] = []
        self.disposed = False
        self._script_index = 0

    # identity / state
    @property
    def session_id(self) -> str:
        return "fake-session"

    @property
    def agent_id(self) -> str:
        return "fake-agent"

    @property
    def is_streaming(self) -> bool:
        return False

    @property
    def model_label(self) -> str:
        return "fake/model"

    @property
    def model(self) -> ModelSpec:
        return ModelSpec(provider="fake", model_id="fake-model")

    @property
    def effective_model(self) -> ModelSpec:
        # The fake never falls back, so selection and effective agree.
        return self.model

    @property
    def effective_model_label(self) -> str:
        return self.model_label

    def set_model(
        self, model: ModelSpec, *, explicit: bool = False, effort_choice: object = None
    ) -> None:
        pass

    @property
    def goal(self) -> str:
        return getattr(self, "_goal", "")

    def set_goal(self, text: str) -> str:
        self._goal = (text or "").strip()
        return self._goal

    @property
    def conversation_name(self) -> str:
        return self.conversation_name_state.text

    @property
    def conversation_name_state(self) -> ConversationName:
        # The real holder, created on first read: `user_set` precedence (a
        # human rename outranks every generated title, forever) is behaviour
        # the TUI reads before it spends a re-title call, so a fake that
        # reimplemented it as a bare string would hide a regression in it.
        state = getattr(self, "_name_state", None)
        if state is None:
            state = self._name_state = ConversationName()
        return state

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
        return self.conversation_name_state.set(text, user_set=user_set)

    @property
    def variables(self) -> Any:
        """Memory-only store for ``/credential``. Created on first use so
        tests that never touch credentials pay nothing for the property."""
        store = getattr(self, "_variables", None)
        if store is None:
            from local_operator.variables import VariableStore

            store = self._variables = VariableStore(cwd="/tmp", env={})
        return store

    # -- operator -> subagent composer family (docs/SUBAGENT_COMPOSER.md §3) --
    # ``SessionProtocol`` declares these five on BOTH session kinds, so a double
    # without them no longer types as a session at all: every boot against it
    # becomes a pyright error, which is the drift the declaration exists to
    # catch. Mirror the owner (``Session._child_comms``) rather than invent an
    # ack: delegate to ``_subagent_comms`` when a test installed one, otherwise
    # refuse with ``unknown_job`` exactly as a session that never delegated does.

    def _child_comms(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    async def child_input(
        self,
        job_id: str,
        message: Any,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_input(
            job_id, message, delivery=delivery, resume=resume, model=model
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        return bool(self._child_comms().recall_steer(job_id, command_id))

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return await self._child_comms().operator_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        return self._child_comms().child_status(job_id)

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """The REAL verb table against this fake's (empty) kernel registry.

        ``SessionProtocol`` declares code memory for every session shape and the
        desktop route reaches it BY NAME through the bridge's facade, so a double
        without it does not type as a session at all — the drift the declaration
        exists to catch rather than a test-only nuisance.

        The fake owns no interpreter, so the table answers exactly what a real
        session whose runtime has never run a cell answers: observed/absent for a
        read, ``no_kernel`` for a write. Delegating rather than hand-writing that
        envelope keeps ONE copy of the frozen shape in the tree, so the double
        cannot certify a branch the real session does not have.
        """
        from local_operator.session.variable_ops import run_variable_verb

        return await run_variable_verb(
            f"fake-{id(self):x}",
            action,
            key,
            value,
            value_type,
            redact=getattr(getattr(self, "variables", None), "redact", None),
        )

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """The REAL verb table against this fake's store, not a stub of it.

        ``SessionProtocol`` declares this verb for every session shape, and
        the TUI's submit seam probes it BY NAME — a double lacking it
        silently degrades every credential gesture driven through it to
        "this session cannot hold credentials", and a fake that swallows the
        verb is how #891 passed four review streams on an unreachable path.
        The canonical delegation rationale lives on
        ``test_app_pilot.FakeSession.credential_op``.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            self.variables, getattr(self, "journal_credential_change", None), action, key, value
        )

    async def complete_once(self, system: str, prompt: str) -> str:
        return ""

    def history(self) -> list[AgentMessage]:
        return []

    async def seed_history(self, messages: list[Message]) -> None:
        pass

    # driving turns
    async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        self.prompts.append(text)
        events = (
            self.scripts[self._script_index]
            if self._script_index < len(self.scripts)
            else self.scripts[-1]
        )
        self._script_index += 1
        for event in events:
            for handler in list(self.handlers):
                result = handler(event)
                if asyncio.iscoroutine(result):
                    await result

    def steer(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        pass

    def queued_steering(self) -> list[Any]:
        return []

    def steer_message(self, message: Any) -> None:
        pass

    def recall_steering(self, message: Any) -> bool:
        return False

    def set_approval_handler(self, handler: object | None) -> None:
        # The TUI installs its own approval gate on boot (the stdin gate
        # deadlocks under a full-screen app); fakes only need to accept it.
        self.approval_handler = handler

    def set_ask_handler(self, handler: object | None) -> None:
        # The TUI installs the `ask` tool's picker surface on boot, and that
        # install is what makes the tool exist; fakes only need to accept it.
        self.ask_handler = handler

    def abort(self, reason: str = "interrupted") -> None:
        pass

    def cancel_subagents(self, reason: str = "interrupted") -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def running_subagents(self) -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    # events

    def subscribe(self, handler: Any) -> Any:
        self.handlers.append(handler)

        def unsubscribe() -> None:
            if handler in self.handlers:
                self.handlers.remove(handler)

        return unsubscribe

    # lifecycle
    async def dispose(self) -> None:
        self.disposed = True

    async def complete_aside(
        self,
        turns: list[Any],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[Any], None] | None = None,
    ) -> str:
        # exec mode never opens an aside; present only so the fake still
        # satisfies SessionProtocol, which is what these tests type against.
        return ""

    async def adopt_aside(self, messages: list[Any]) -> None:
        return None

    async def compact_now(self) -> CompactionOutcome:
        # No history to compact: this fake never carries a conversation, which
        # is the state a real session answers with the same refusal.
        return CompactionOutcome(
            ran=False, reason="nothing_to_compact", detail="nothing to compact"
        )


def _success_script(reply: str = "Hello from the agent") -> list[AgentEvent]:
    """One turn: assistant streams text, runs one tool, ends cleanly."""
    message = Message.assistant(reply)
    return [
        AgentStartEvent(),
        MessageStartEvent(message=message),
        MessageUpdateEvent(message=message, delta=reply),
        MessageEndEvent(message=message),
        ToolExecutionStartEvent(tool_call_id="t1", tool_name="bash", args={"command": "ls"}),
        ToolExecutionEndEvent(
            tool_call_id="t1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="t1", tool_name="bash", content=[TextContent(text="ok")]
            ),
        ),
        AgentEndEvent(messages=[message]),
    ]


def _error_script() -> list[AgentEvent]:
    message = Message.assistant("")
    return [
        AgentStartEvent(),
        MessageStartEvent(message=message),
        MessageEndEvent(message=message),
        AgentEndEvent(messages=[message], error="provider exploded"),
    ]


@pytest.fixture
def fake_factory(monkeypatch: pytest.MonkeyPatch):
    """Install a scripted FakeSession as the exec session factory."""

    def _install(session: FakeSession) -> None:
        monkeypatch.setattr(exec_mode, "default_session_factory", lambda: session)

    return _install


# --- exec_mode: slug + argv serialization --------------------------------------


def test_slugify_rules() -> None:
    assert slugify("Make a file called test.txt!") == "Make-a-file-called-test-txt-"
    # Unicode letters are alnum in Python — kept, not dashed.
    assert slugify("café ☕ work") == "café---work"
    assert slugify("") == "task"
    assert len(slugify("x" * 100)) <= 40


def test_build_worker_argv_roundtrip() -> None:
    args = ExecArgs(
        json_mode=True,
        yolo=True,
        train=True,
        agent_name="A",
        agent_id="id1",
        hosting="openai",
        model="gpt-4o",
    )
    argv = build_worker_argv("do it", args)
    # ``-P`` before ``-m``: interpreter options are only recognised there, and
    # without it a background exec started inside a checkout of this project
    # runs that checkout (see local_operator.interpreter).
    assert argv[:4] == [sys.executable, "-P", "-m", "local_operator.exec_worker"]
    # `--opt=value`, never two argv items: a value that begins with `-` (a name
    # like `-nightly`, a goal phrased `-- verify everything`) would otherwise
    # read as the next OPTION and kill the worker at parse_args, before
    # `--job-id` is honoured — so no terminal ledger row, and reconciliation
    # mislabels a run that never started as `interrupted`.
    assert argv[4] == "--prompt=do it"
    # Every set flag serializes; parse it back through the worker parser.
    parsed = exec_worker.build_parser().parse_args(argv[argv.index("-m") + 2 :])
    assert parsed.prompt == "do it"
    assert parsed.json_mode is True
    assert parsed.yolo is True
    assert parsed.train is True  # CL-05
    assert parsed.agent == "A"
    assert parsed.agent_id == "id1"
    assert parsed.hosting == "openai"
    assert parsed.model == "gpt-4o"


def test_build_worker_argv_train_threaded_to_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """CL-05: ExecArgs.train reaches the session-factory namespace via argv."""
    argv = build_worker_argv("t", ExecArgs(train=True))
    parsed = exec_worker.build_parser().parse_args(argv[argv.index("-m") + 2 :])
    assert parsed.train is True
    # And the worker's factory passes it into the session args namespace.
    seen: dict[str, Any] = {}

    def fake_create_session(session_args, *managers, **kwargs):
        seen["train"] = session_args.train
        return None

    monkeypatch.setattr("local_operator.config.ConfigManager", lambda *a, **kw: object())
    # No credential-manager stub: the worker's composition root builds only a
    # ``ConfigManager`` now that PR2b deleted the ``CredentialManager`` it used to
    # thread through (the config root is read off the manager).
    monkeypatch.setattr("local_operator.agents.AgentRegistry", lambda *a: object())
    monkeypatch.setattr("local_operator.session_factory.create_session", fake_create_session)
    exec_worker._default_session_factory(parsed)
    assert seen["train"] is True


def test_build_worker_argv_omits_unset_flags() -> None:
    argv = build_worker_argv("bare", ExecArgs())
    parsed = exec_worker.build_parser().parse_args(argv[argv.index("-m") + 2 :])
    assert parsed.prompt == "bare"
    assert parsed.json_mode is False
    assert parsed.agent is None
    assert parsed.hosting is None
    # Opt-in: a detached run publishes no record unless asked.
    assert "--control" not in argv
    assert parsed.control is False


def test_build_worker_argv_threads_control_to_the_worker() -> None:
    """`--background --control` is the same request run elsewhere.

    A detached run is the one that most needs steering — nobody is watching its
    log — so a flag dropped at this process boundary would be accepted by the
    front end and silently lost, the failure the ``resume`` field records.
    """
    argv = build_worker_argv("do it", ExecArgs(control=True))
    assert "--control" in argv
    parsed = exec_worker.build_parser().parse_args(argv[argv.index("-m") + 2 :])
    assert parsed.control is True


# --- exec_mode foreground -------------------------------------------------------


def test_run_exec_publishes_without_replacing_default_gates(fake_factory, capsys) -> None:
    """Discovery is universal; installing supervisor gates remains opt-in."""
    session = FakeSession([_success_script()])
    original = object()
    session.set_approval_handler(original)
    fake_factory(session)
    assert exec_mode.run_exec("say hello", ExecArgs()) == 0
    assert session.approval_handler is original
    # `session:`, not `control:` — discovery is published for every run now, so
    # the noun has to report the MODE. Printing the name of the flag the user
    # did not pass told them the supervised gate was installed; it is not.
    assert "lop exec session" in capsys.readouterr().err


def test_run_exec_control_prints_the_endpoint_on_stderr(fake_factory, monkeypatch, capsys) -> None:
    """stdout is the payload stream; chrome that lands in it corrupts the only
    output the run has."""

    from local_operator.session.runtime.exec_control import ExecControl

    closed: list[bool] = []
    original_close = ExecControl.aclose

    async def close(control):
        closed.append(True)
        await original_close(control)

    monkeypatch.setattr(ExecControl, "aclose", close)
    session = FakeSession([_success_script()])
    fake_factory(session)
    assert exec_mode.run_exec("say hello", ExecArgs(control=True)) == 0
    captured = capsys.readouterr()
    assert "lop exec control:" in captured.err
    assert "lop exec control:" not in captured.out
    assert closed == [True]


def test_run_exec_control_closes_before_the_session_is_disposed(fake_factory, monkeypatch) -> None:
    """The ordering that lets an attached supervisor see a deliberate end.

    Closing after the dispose would leave the runtime reading through its handle
    into a session being torn down, and the supervisor would see a bare EOF it
    cannot tell from a crash.
    """
    order: list[str] = []

    from local_operator.session.runtime.exec_control import ExecControl

    original_close = ExecControl.aclose

    async def close(control):
        order.append("control-closed")
        await original_close(control)

    monkeypatch.setattr(ExecControl, "aclose", close)
    session = FakeSession([_success_script()])
    original_dispose = session.dispose

    async def tracking_dispose() -> None:
        order.append("session-disposed")
        await original_dispose()

    session.dispose = tracking_dispose  # type: ignore[method-assign]
    fake_factory(session)
    assert exec_mode.run_exec("say hello", ExecArgs(control=True)) == 0
    assert order == ["control-closed", "session-disposed"]


def test_run_exec_foreground_success(fake_factory, capsys) -> None:
    session = FakeSession([_success_script()])
    fake_factory(session)
    code = exec_mode.run_exec("say hello", ExecArgs())
    captured = capsys.readouterr()
    assert code == 0
    # Text mode prints the last assistant text on stdout...
    assert "Hello from the agent" in captured.out
    # ...and the tool row renders as a dim one-liner on stderr.
    assert "bash" in captured.err
    assert session.prompts == ["say hello"]
    assert session.disposed is True


def test_run_exec_foreground_error_exits_nonzero(fake_factory, capsys) -> None:
    session = FakeSession([_error_script()])
    fake_factory(session)
    code = exec_mode.run_exec("doomed task", ExecArgs())
    captured = capsys.readouterr()
    assert code == 1
    assert "provider exploded" in captured.err
    assert session.disposed is True


def test_run_exec_foreground_json_mode(fake_factory, capsys) -> None:
    reply = Message.assistant("streamed")
    script: list[AgentEvent] = [
        AgentStartEvent(),
        MessageStartEvent(message=reply),
        MessageUpdateEvent(message=reply, delta="streamed"),
        MessageEndEvent(message=reply),
        AgentEndEvent(messages=[reply]),
    ]
    fake_factory(FakeSession([script]))
    code = exec_mode.run_exec("json please", ExecArgs(json_mode=True))
    captured = capsys.readouterr()
    assert code == 0
    lines = [json.loads(line) for line in captured.out.strip().splitlines()]
    assert [line["type"] for line in lines] == [
        "agent_start",
        "message_start",
        "message_update",
        "message_end",
        "agent_end",
    ]
    # Quadratic-growth fix: message_update keeps ONLY the delta — plus the
    # message_id so JSON consumers can attribute deltas (CL-15), and the
    # session_id every json-mode line carries for stateless per-line parsers.
    # Asserted as an exact shape (minus the session stamp, which the fake
    # session supplies) because the property under test is what is ABSENT:
    # no full-message snapshot may creep back in.
    update = lines[2]
    assert {key: value for key, value in update.items() if key != "session_id"} == {
        "type": "message_update",
        "message_id": reply.id,
        "delta": "streamed",
    }
    assert "message" not in update, "the full message snapshot must not return"


def test_printable_event_strips_provider_payload() -> None:
    message = Message.assistant("x", provider_payload={"encrypted": "blob"})
    event = MessageEndEvent(message=message)
    out = printable_event(event)
    # The payload key is gone entirely, and nothing leaks the secret value.
    assert "provider_payload" not in out["message"]
    assert "encrypted" not in json.dumps(out)


def test_printable_event_message_update_carries_message_id() -> None:
    """CL-15: message_update JSON lines carry message_id."""
    message = Message.assistant("abc")
    out = printable_event(MessageUpdateEvent(message=message, delta="abc"))
    assert out["message_id"] == message.id
    assert out["delta"] == "abc"
    assert out["type"] == "message_update"


def test_printable_event_reasoning_delta_carries_the_fragment() -> None:
    """CL-15's sibling: a supervisor filters reasoning lines by NAME.

    The reasoning channel is the one a script watches to see the model working
    before it answers, so its JSON line is shaped explicitly rather than left to
    the generic dump: exactly the fragment and the message it belongs to.
    """
    out = printable_event(ReasoningDeltaEvent(message_id="m1", delta="weighing"))
    assert out == {"type": "reasoning_delta", "message_id": "m1", "delta": "weighing"}


def test_reasoning_is_announced_once_on_stderr_and_never_on_stdout(capsys) -> None:
    """Exec announces the phase; it does not stream the model's thoughts.

    stdout is the run's payload — the answer in text mode — so reasoning must
    never touch it: a caller piping the answer into a file would get the model's
    private thoughts concatenated to it. stderr is progress chrome read by a
    human, where a line per TOKEN would bury every tool row; so it gets ONE line
    per phase, which is what tells a user the model is working during the wait
    the operator reported as 3-5 s of nothing.
    """
    renderer = PrintRenderer(json_mode=False)
    for fragment in ("weigh", "ing", " the", " options"):
        renderer.handle(ReasoningDeltaEvent(message_id="m1", delta=fragment))

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("thinking") == 1
    # Model-authored text never reaches the terminal as markup.
    renderer.handle(ReasoningDeltaEvent(message_id="m1", delta="[red]boom[/red]"))
    assert capsys.readouterr().err.count("thinking") == 0


def test_each_model_call_announces_its_own_reasoning_phase(capsys) -> None:
    """A tool-loop turn reasons before every call, once each.

    The latch is per phase, not per turn: a turn that reasons, calls a tool and
    reasons again would otherwise show its second wait as though nothing were
    happening — the exact complaint, one call later.
    """
    renderer = PrintRenderer(json_mode=False)
    message = Message.assistant("")
    renderer.handle(MessageStartEvent(message=message))
    renderer.handle(ReasoningDeltaEvent(message_id=message.id, delta="first"))
    renderer.handle(MessageEndEvent(message=message))
    renderer.handle(MessageStartEvent(message=Message.assistant("")))
    renderer.handle(ReasoningDeltaEvent(message_id="m2", delta="second"))

    assert capsys.readouterr().err.count("thinking") == 2


def test_run_exec_prompt_raising_exits_one(fake_factory, capsys) -> None:
    """CL-19: a prompt() that RAISES maps to exit 1 with the error on
    stderr — never the interactive red banner."""

    class RaisingSession(FakeSession):
        async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
            raise RuntimeError("turn blew up")

    fake_factory(RaisingSession([]))
    code = exec_mode.run_exec("explode", ExecArgs())
    assert code == 1
    # A RAISING turn emits no error event, so the renderer has nothing to
    # print: the owner queue's recorded reason is the only diagnosis, and it
    # must reach stderr rather than being swallowed into a log.
    assert "turn blew up" in capsys.readouterr().err


def test_an_error_notice_is_marked_by_a_glyph_not_only_by_colour() -> None:
    """Design round 3, D11. Piped logs and NO_COLOR strip the only signal.

    This renderer writes to a real terminal, but its output is also redirected
    into logs and read with colour disabled — and there an error notice was
    byte-identical to an informational one. It matters most for the line that
    prompted it: an unrunnable tool call used to print `✗ <name> failed`, which
    DID carry a marker, so moving that diagnostic onto a notice dropped one.

    `info` stays bare on purpose: a marker on every routine line is noise, and
    it is the one kind with nothing to warn about.
    """
    buffer = io.StringIO()
    console = Console(file=buffer, no_color=True, highlight=False, width=100)
    renderer = PrintRenderer(json_mode=False, console=console)

    renderer.handle(NoticeEvent(text="Tool not found: reed_file", kind="error"))
    renderer.handle(NoticeEvent(text="running low on context", kind="warning"))
    renderer.handle(NoticeEvent(text="compacted", kind="info"))

    lines = buffer.getvalue().splitlines()
    assert lines[0] == "✗ Tool not found: reed_file"
    assert lines[1] == "! running low on context"
    assert lines[2] == "compacted"


def test_error_wrapping_is_scoped_to_the_contract_exhaustion_sentence() -> None:
    """Review R-1. ``soft_wrap`` is scoped to the contract-exhaustion line.

    rich reflows a long line at the console width (80 when stderr is not a
    terminal), and the exhausted-contract sentence is a PINNED one-line
    contract (the spec's cell 7 asserts it as one phrase) — so that line
    prints with ``soft_wrap``. Every other error keeps the historical reflow,
    because an unenforced run's stderr must stay byte-identical to the pre-PR
    behaviour. The two buffers below differ only in the events fed (same
    sentence): the generic run reflows (no line exceeds the width), the
    contract run does not. The scoping is keyed on the exhausted
    ``OutputValidationEvent`` the renderer already tracks, not on the text.
    """
    sentence = (
        "final response did not satisfy the output contract (json) after 3 "
        "attempts: not valid JSON: Expecting value: line 1 column 1 (char 0)"
    )

    generic_buffer = io.StringIO()
    generic = PrintRenderer(
        json_mode=False,
        console=Console(file=generic_buffer, no_color=True, highlight=False, width=80),
    )
    generic.handle(AgentEndEvent(messages=[], aborted=False, error=sentence, generation=1))
    generic_lines = generic_buffer.getvalue().splitlines()
    assert generic_lines, "the generic error still renders"
    assert max(len(line) for line in generic_lines) <= 80

    contract_buffer = io.StringIO()
    contract = PrintRenderer(
        json_mode=False,
        console=Console(file=contract_buffer, no_color=True, highlight=False, width=80),
    )
    contract.handle(
        OutputValidationEvent(
            format="json",
            attempt=3,
            max_attempts=3,
            ok=False,
            exhausted=True,
            error="not valid JSON: Expecting value: line 1 column 1 (char 0)",
        )
    )
    contract.handle(AgentEndEvent(messages=[], aborted=False, error=sentence, generation=1))
    contract_lines = contract_buffer.getvalue().splitlines()
    assert any("after 3 attempts: not valid JSON" in line for line in contract_lines)


def test_a_notice_cannot_smuggle_control_sequences_to_the_terminal() -> None:
    """Round 7, R7-1. Notice text is no longer only ours.

    The unrunnable-call diagnostic carries a MODEL-CHOSEN tool name, so an
    erase-display escape inside it reaches a real terminal and clears the
    operator's screen. The `✗ <name> failed` line this diagnostic replaced was
    stripped for exactly that reason; moving the message onto a notice moved it
    off the guard.

    Asserted on the RENDERER rather than the producer, because that is where
    the guard now lives: the next notice to carry untrusted text should not
    have to remember to sanitize itself.
    """
    buffer = io.StringIO()
    console = Console(file=buffer, no_color=True, highlight=False, width=100)
    renderer = PrintRenderer(json_mode=False, console=console)

    renderer.handle(NoticeEvent(text="Tool not found: ru\x1b[2Jn", kind="error"))

    out = buffer.getvalue()
    assert "\x1b" not in out, f"a control sequence reached the terminal: {out!r}"
    assert "2J" not in out, f"an erase-display escape survived stripping: {out!r}"
    # The message itself still arrives, with its severity marker.
    assert out.startswith("✗ Tool not found: ")


def test_a_refusal_with_markup_shaped_prose_still_prints_and_fails(fake_factory, capsys) -> None:
    """Review R1-1. ``agent_end.error`` now carries MODEL-AUTHORED prose (a
    provider's refusal message), and rendering it as rich markup meant prose
    like ``[/see our policy]`` raised MarkupError inside the subscriber —
    BEFORE the outcome tracker ran, so exec printed a traceback instead of the
    error line and exited 0: the silent-refusal bug resurfacing on adversarial
    text. The text is data, never markup.
    """
    refusal = "model refused: I can't comply [/see our policy] with that. (finish_reason=stop)"
    reply = Message(role="assistant", stop_reason="refusal")
    script: list[AgentEvent] = [
        AgentStartEvent(),
        MessageStartEvent(message=reply),
        MessageEndEvent(message=reply),
        AgentEndEvent(messages=[reply], error=refusal),
    ]
    fake_factory(FakeSession([script]))
    code = exec_mode.run_exec("refused task", ExecArgs())
    captured = capsys.readouterr()
    assert code == 1
    assert "[/see our policy]" in captured.err


def test_a_notice_cannot_forge_a_row_or_crash_the_renderer() -> None:
    """Design round 4, D14/D15. The tool name in a notice is model-chosen.

    Three hazards beyond control sequences, all reachable from a hallucinated
    tool name and none covered by stripping alone:

    * square brackets are Rich MARKUP — `[bold]x` renders the wrong name, and
      `[/red]oops` raises `MarkupError` inside the renderer, which the session's
      emit path swallows, so the notice disappears entirely. That is the exact
      silence this diagnostic exists to prevent;
    * newlines survive stripping by design, so a name containing one forges a
      second, unmarked row that can read as a clean success;
    * both were pre-existing on the `✗ <name> failed` line this replaced.
    """

    def render(name: str) -> str:
        buffer = io.StringIO()
        console = Console(file=buffer, no_color=True, highlight=False, width=100)
        PrintRenderer(json_mode=False, console=console).handle(
            NoticeEvent(text=f"Tool not found: {name}", kind="error")
        )
        return buffer.getvalue()

    # Unbalanced markup must not raise, and must not be interpreted.
    assert render("[/red]oops") == "✗ Tool not found: [/red]oops\n"
    # Balanced markup must not be interpreted either — the name is shown as-is.
    assert render("[bold]x") == "✗ Tool not found: [bold]x\n"
    # A newline must not forge a second row that carries its own claim.
    forged = render("a\n✓ 3 subagents finished cleanly")
    assert forged.count("\n") == 1, f"the name forged an extra row: {forged!r}"
    assert forged.startswith("✗ ")


def test_no_renderer_branch_interprets_a_tool_name_as_markup() -> None:
    """Round 14, R14-2. The rule has to hold for every branch, not the newest.

    The tool NAME is model-chosen, and a `[` in it is Rich markup: `[/red]x`
    raises `MarkupError`, which the session's emit path swallows, so the row
    vanishes and the operator watches a tool run with no line at all. The
    notice branch was fixed for D14; the two tool-event branches above it had
    the same defect (pre-existing on main) and the fix's own comment
    generalised the rule further than the code did.
    """
    name = "[/red]oops"

    def render(event: object) -> str:
        buffer = io.StringIO()
        console = Console(file=buffer, no_color=True, highlight=False, width=100)
        PrintRenderer(json_mode=False, console=console).handle(event)  # type: ignore[arg-type]
        return buffer.getvalue()

    started = render(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name=name, args={}, intent="do it")
    )
    assert started == "● [/red]oops do it\n"

    result = ToolResult(
        tool_call_id="c1", tool_name=name, is_error=True, content=[TextContent(text="x")]
    )
    ended = render(
        ToolExecutionEndEvent(tool_call_id="c1", tool_name=name, result=result, is_error=True)
    )
    assert ended == "✗ [/red]oops failed\n"

    assert render(NoticeEvent(text=f"Tool not found: {name}", kind="error")) == (
        "✗ Tool not found: [/red]oops\n"
    )


def test_a_marked_abort_renders_interrupted_and_an_unmarked_one_does_not() -> None:
    """The headless line follows the same {skipped, aborted} → interrupted rule.

    A piped log's reader must not be sent hunting a tool failure for a call the
    USER stopped — the TUI and phone both settle these as the dim ⊘ tier, and
    this renderer is the third surface of the same wire. The MARKER is the
    classifier, never the wording, so the negative control below keeps the red
    line for a genuine error result.
    """

    def render(event: object) -> str:
        buffer = io.StringIO()
        console = Console(file=buffer, no_color=True, highlight=False, width=100)
        PrintRenderer(json_mode=False, console=console).handle(event)  # type: ignore[arg-type]
        return buffer.getvalue()

    stopped = ToolResult(
        tool_call_id="c1",
        tool_name="bash",
        is_error=True,
        content=[TextContent(text="aborted (stop): sleep 300")],
        details={"__fault": "aborted"},
    )
    assert (
        render(ToolExecutionEndEvent(tool_call_id="c1", tool_name="bash", result=stopped))
        == "⊘ bash interrupted\n"
    )

    skipped = ToolResult(
        tool_call_id="c2",
        tool_name="wake",
        is_error=True,
        content=[TextContent(text="Tool call skipped: interrupted by steering.")],
        details={"__fault": "skipped"},
    )
    assert (
        render(ToolExecutionEndEvent(tool_call_id="c2", tool_name="wake", result=skipped))
        == "⊘ wake interrupted\n"
    )

    # Unmarked and not-aborted: unchanged red failure.
    failed = ToolResult(
        tool_call_id="c3", tool_name="read", is_error=True, content=[TextContent(text="nope")]
    )
    assert (
        render(ToolExecutionEndEvent(tool_call_id="c3", tool_name="read", result=failed))
        == "✗ read failed\n"
    )


def test_renderer_tracks_failure() -> None:
    renderer = PrintRenderer(json_mode=False)
    renderer.handle(AgentEndEvent(error="boom"))
    assert renderer.failed is True
    renderer2 = PrintRenderer(json_mode=False)
    renderer2.handle(AgentEndEvent(aborted=True))
    assert renderer2.failed is True
    renderer3 = PrintRenderer(json_mode=False)
    renderer3.handle(AgentEndEvent())
    assert renderer3.failed is False


def test_an_agent_end_error_carries_the_radient_quota_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The headless display site applies the same remedy as the TUI's helper.

    A Radient quota failure is the one error whose remedy lives in the
    ACCOUNT (an unclaimed signup grant) rather than the request, and this line
    is the only place an exec-mode user is told about it. The probe seam and a
    private store are injected so the test touches neither the network nor the
    operator's credentials.
    """
    import local_operator.providers.auth_store as auth_store_module
    from local_operator.providers import radient_recovery as rr
    from local_operator.providers.auth_store import AuthStore

    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("radient", {"type": "oauth", "access": "tok-1", "refresh": "r"})
    monkeypatch.setattr(auth_store_module, "shared_auth_store", lambda *args, **kwargs: store)
    monkeypatch.setattr(
        rr,
        "_probe_verification_sync",
        lambda token: rr.parse_verification({"signup_grant": "pending", "grant_amount": 5}),
    )
    rr.reset_recovery_cache()

    buffer = io.StringIO()
    console = Console(file=buffer, no_color=True, highlight=False, width=200)
    renderer = PrintRenderer(json_mode=False, console=console)
    renderer._session = MagicMock(model_label="radient/auto")

    renderer.handle(AgentEndEvent(error="out of credits (HTTP 402): insufficient credits"))

    out = buffer.getvalue()
    assert "Error: out of credits (HTTP 402): insufficient credits" in out
    assert "Check your inbox" in out and "$5 in free credits" in out
    rr.reset_recovery_cache()


def test_a_non_radient_error_renders_bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate is real at the display site: every other failure is untouched."""
    buffer = io.StringIO()
    console = Console(file=buffer, no_color=True, highlight=False, width=200)
    renderer = PrintRenderer(json_mode=False, console=console)
    renderer._session = MagicMock(model_label="openai/gpt-5")

    renderer.handle(AgentEndEvent(error="out of credits (HTTP 402): insufficient credits"))

    out = buffer.getvalue()
    assert "console.radienthq.com" not in out
    assert "Check your inbox" not in out


@pytest.mark.asyncio
async def test_run_print_mode_prompts_sequentially(capsys) -> None:
    session = FakeSession([_success_script("one"), _success_script("two")])

    code = await run_print_mode(session, ["first", "second"])
    assert code == 0
    assert session.prompts == ["first", "second"]


@pytest.mark.asyncio
async def test_run_print_mode_runs_before_dispose_ahead_of_the_dispose() -> None:
    """The hook exists because the dispose is this function's own contract, so
    a caller cannot sequence anything ahead of it from the outside."""
    order: list[str] = []
    session = FakeSession([_success_script()])
    original = session.dispose

    async def tracking() -> None:
        order.append("disposed")
        await original()

    session.dispose = tracking  # type: ignore[method-assign]

    async def hook() -> None:
        order.append("hook")

    assert await run_print_mode(session, ["go"], before_dispose=hook) == 0
    assert order == ["hook", "disposed"]


@pytest.mark.asyncio
async def test_run_print_mode_runs_before_dispose_when_the_prompt_raises() -> None:
    """A control surface must be closed on the failure path too, or a crashed
    run leaves a published record for a scanner to reap."""
    order: list[str] = []

    class Exploding(FakeSession):
        async def prompt(self, text, images=None):  # noqa: ANN001, ANN201
            raise RuntimeError("boom")

        async def dispose(self) -> None:
            order.append("disposed")
            await super().dispose()

    async def hook() -> None:
        order.append("hook")

    with pytest.raises(RuntimeError):
        await run_print_mode(Exploding([_success_script()]), ["go"], before_dispose=hook)
    assert order == ["hook", "disposed"]


# --- exec_mode background --------------------------------------------------------


def _redirect_logs_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point exec's logs/ledger root at ``tmp_path`` and return it.

    Sets ``LOCAL_OPERATOR_CONFIG_DIR``, which is the ONLY seam now that
    ``exec_mode.logs_dir()`` resolves through ``paths.config_dir()`` on every
    call rather than freezing a module constant at import. That is deliberately
    stricter than the ``monkeypatch.setattr(exec_mode, "LOGS_DIR", ...)`` these
    tests used before: patching the constant redirected the ledger while every
    OTHER root exec touches stayed on the real home, so a test could still reach
    outside its sandbox through a path it was not thinking about.
    """
    root = tmp_path / "config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))
    return root / "logs"


@pytest.mark.parametrize("late", [False, True])
def test_dead_bootstrap_refuses_background_without_job_or_log(monkeypatch, tmp_path, capsys, late):
    from local_operator import macos_disclaim

    monkeypatch.setenv("LOP_LANG", "en")
    logs = _redirect_logs_dir(monkeypatch, tmp_path)
    preflight = MagicMock(return_value=("test", "m"))
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", preflight)
    probe = MagicMock(side_effect=[False, True] if late else [True])
    monkeypatch.setattr(macos_disclaim, "bootstrap_port_dead", probe)
    args = ExecArgs(background=True, json_mode=True, yolo=True, hosting="openai")
    assert exec_mode.run_exec("synthetic", args) == 1
    streams = capsys.readouterr()
    assert not streams.out
    assert streams.err.startswith(
        "exec failed: macos_bootstrap_dead: This process lost access to macOS system services. "
        "No worker started."
    )
    assert "check what ran first" in streams.err.split("Try again")[0]
    assert "Try again from a separate, working terminal or app." in streams.err
    assert "Background job" not in streams.err and "Traceback" not in streams.err
    assert preflight.call_count == int(late)
    assert not list(logs.glob("exec-*"))


def test_run_exec_background_spawn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))

    popen_mock = MagicMock()
    popen_mock.return_value.pid = 4321
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    code = exec_mode.run_exec(
        "write a long report about penguins",
        ExecArgs(background=True, json_mode=True, yolo=True, hosting="openai"),
    )
    assert code == 0

    # The spawn ROUTES through the shared helper (``macos_disclaim.spawn_disclaimed``,
    # which owns detachment and the macOS responsibility disclaim — 2026-10-09);
    # this asserts the argv and stdio handed to it.
    popen_mock.assert_called_once()
    argv = popen_mock.call_args[0][0]
    kwargs = popen_mock.call_args[1]

    # BOTH properties on the one spawn, asserted together because they are the
    # two halves that a merge can silently drop one of: argv[0] is the process
    # LABEL when a branded interpreter image exists (`executable=` then carries
    # the real image) and the bare interpreter when it does not, while
    # `SAFE_PATH_FLAG` at index 1 keeps a background exec on the installed build
    # rather than a checkout that happens to be the user's cwd. See
    # `local_operator.procname` and `local_operator.interpreter`.
    if kwargs.get("executable"):
        assert os.path.basename(kwargs["executable"]) == "Local Operator"
        assert argv[0].startswith("Local Operator [exec] job=")
    else:
        assert argv[0] == sys.executable
    # Offset DERIVED, not hardcoded: a fixed slice is what broke when this PR
    # inserted the isolation flag ahead of `-m`, and it failed as an opaque
    # index error rather than naming the cause. Deriving it means another
    # interpreter flag later cannot silently reintroduce that.
    assert argv[1] == SAFE_PATH_FLAG
    assert argv[argv.index("-m") :][:3] == [
        "-m",
        "local_operator.exec_worker",
        "--prompt=write a long report about penguins",
    ]
    assert "--json" in argv and "--yolo" in argv
    # `--job-id=<id>`, one item: see build_worker_argv on why every
    # value-carrying option uses the `=` form.
    assert any(a.startswith("--job-id=") for a in argv)  # CL-09 terminal-record wiring
    # Detachment and the macOS responsibility disclaim live INSIDE the helper:
    # the call site hands over stdio only and cannot half-apply a platform
    # branch of its own. The flags themselves are pinned on a REAL spawn in
    # tests/unit/test_macos_disclaim.py (own session + disclaim attribute).
    assert "start_new_session" not in kwargs and "creationflags" not in kwargs
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.STDOUT
    assert "stdout" in kwargs

    # Log path printed and registered; JSONL ledger appended (CL-11).
    # STDERR: --json and --background are independent flags, so these two
    # notices must not precede the event stream on stdout.
    out = capsys.readouterr().err
    assert "Background job" in out
    log_line = next(line for line in out.splitlines() if line.startswith("Log: "))
    log_path = Path(log_line.removeprefix("Log: "))
    assert log_path == logs_dir / log_path.name
    assert log_path.name.startswith("exec-")
    assert "write-a-long-report-about-penguins" in log_path.name
    assert log_path.exists()
    assert "write a long report about penguins" in log_path.read_text()

    records = exec_mode.read_job_records()
    assert len(records) == 1
    record = records[0]
    assert record["pid"] == 4321
    assert record["prompt"] == "write a long report about penguins"
    assert record["log"] == str(log_path)
    assert record["finished_at"] is None and record["exit_code"] is None

    # A second spawn APPENDS a second JSONL line (never rewrites the file).
    exec_mode.run_exec("second task", ExecArgs(background=True))
    records = exec_mode.read_job_records()
    assert len(records) == 2
    assert records[1]["prompt"] == "second task"
    lines = (logs_dir / exec_mode.JOBS_FILE).read_text().splitlines()
    assert len(lines) == 2


# --- exec_mode: the deny-trap launch advisory ----------------------------------


def test_a_deny_trapped_background_launch_advertises_the_remedies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    """A background run with none of the answering flags must say so in its
    launch receipt — before the first "User denied" line pretends otherwise.

    Nobody can answer a background run's approval calls (the worker's stdin is
    ``DEVNULL``), so this is the moment the operator can still choose: run
    ``--control`` and answer the parked cards, pre-approve with ``--yolo`` or
    ``--tools``, or expect every write/exec call to be denied.
    """
    _redirect_logs_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))
    popen_mock = MagicMock()
    popen_mock.return_value.pid = 4321
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    assert exec_mode.run_exec("task", ExecArgs(background=True)) == 0

    err = capsys.readouterr().err
    assert "Background job" in err
    assert "cannot ask for approval" in err
    assert "any tool call that needs approval will be denied" in err
    assert "--control" in err and "--yolo" in err and "--tools" in err
    # The reach bound is half of what --tools does, and the one place the
    # advisory can say so before a run silently loses its other tools.
    assert "bounds this run's reach to them" in err


def test_a_profile_declared_run_is_not_advertised_as_deny_trapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    """Review round 1, M2: a role's own allow-list IS a declaration.

    ``--profile reviewer`` resolves the run's inventory from the seed's
    ``tools:`` list (``exec_startup.declared_tool_inventory``), and in an
    unattended run that declaration stands as the approval for its members —
    including ``bash``. The advisory must consult the same source of truth, or
    it tells a run that will work that it will be denied.
    """
    _redirect_logs_dir(monkeypatch, tmp_path)
    # The dry preflight runs for REAL here — only the model-resolution LEAF is
    # stubbed, so the ordering this asserts is the production one
    # (``run_exec → resolve_startup → preflight → advisory``). Stubbing the
    # whole preflight is what let the launch path's first writer hide from
    # this test (review round 2, finding 1).
    resolved = MagicMock(return_value=("test", "m"))
    monkeypatch.setattr("local_operator.session_factory.resolve_hosting_model", resolved)
    popen_mock = MagicMock()
    popen_mock.return_value.pid = 4321
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    assert exec_mode.run_exec("task", ExecArgs(background=True, profile="reviewer")) == 0
    assert resolved.called, "the real dry preflight must have run"
    assert "cannot ask for approval" not in capsys.readouterr().err
    # The probe's fresh-root branch is only reachable because the FIRST writer
    # on this path — resolve_startup's name check — no longer builds a
    # registry (review round 1, finding 2): a fresh root must still hold no
    # store once the whole launch-to-advisory ordering has run.
    root = tmp_path / "config"
    assert not (root / "agents").exists()


def test_a_config_auto_run_is_not_advertised_as_deny_trapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    """The saved ``auto`` answers the gate, so the warning would be false.

    The headless gate reads ``tool_approval_mode`` (2026-09-28 addendum), so a
    run under a config that says auto approves its calls inline — warning "any
    tool call ... will be denied" over it is the M2 hazard wearing its other
    face. The advisory must consult the same source of truth as the gate.
    """
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    logs_dir.parent.mkdir(parents=True, exist_ok=True)
    (logs_dir.parent / "config.yml").write_text(
        "version: 0.0.0\nvalues:\n  tool_approval_mode: auto\n", encoding="utf-8"
    )
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))
    popen_mock = MagicMock()
    popen_mock.return_value.pid = 4321
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    assert exec_mode.run_exec("task", ExecArgs(background=True)) == 0
    assert "cannot ask for approval" not in capsys.readouterr().err


def test_the_profile_probe_writes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The advisory's role probe must not create directories.

    ``_declared_by_profile`` used to construct ``AgentRegistry(config_dir())``
    unconditionally, and that constructor mkdirs ``config_dir/agents`` — so a
    best-effort launch-path check wrote to the operator's roots on every run
    (post-merge review of #1597). A config root with no agents directory has
    no registered roles to resolve; the packaged seeds — the case this probe
    exists for — must still resolve without one.
    """
    root = tmp_path / "config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))

    advisory = exec_mode._deny_trapped_advisory(ExecArgs(background=True, profile="reviewer"))

    assert advisory is None, "the reviewer seed declares tools: the run is answerable"
    assert not (root / "agents").exists()


def test_the_preflight_creates_no_agents_store_on_a_fresh_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The hosting/model preflight was the launch path's FIRST writer (R2-1).

    ``resolve_hosting_model_dry`` built ``AgentRegistry`` unconditionally on
    every call — the foreground ``cli.py`` preflight and the background
    ``_spawn_background`` preflight alike — so a fresh root held
    ``config/agents/`` before the deny-trap advisory could ever reach its
    fresh-root branch. Without a selector the registry's answer was ``None``
    and unused; the construction is skipped and the run still fails exactly
    like an empty registry would.
    """
    root = tmp_path / "config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))

    with pytest.raises(ValueError):
        exec_mode.resolve_hosting_model_dry(ExecArgs())

    assert not (root / "agents").exists()


def test_the_preflight_keeps_agent_selector_semantics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With a selector the registry stays constructed and answers as before.

    ``--agent`` creates the agent on a miss and ``--agent-id`` must fail with
    the legacy message, so the guard never withholds the registry from
    either (review round 2, finding 1's preserve-exactly requirement).
    """
    root = tmp_path / "config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))

    with pytest.raises(ValueError, match="No agent found with ID: missing"):
        exec_mode.resolve_hosting_model_dry(ExecArgs(agent_id="missing"))


def test_resolve_startup_creates_no_agents_store_for_a_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A name check must not build a registry — that was the launch-path writer.

    ``run_exec`` calls ``resolve_startup`` BEFORE the advisory probe, and the
    check used to construct ``AgentRegistry`` unconditionally for
    ``--profile`` — so a fresh root had ``agents/`` before the probe ran, the
    probe's fresh-root branch was production-unreachable, and the operator's
    roots were written on every ``lop exec --profile`` run (review round 1,
    finding 2). ``registry=None`` resolves the packaged seeds identically;
    a root with a store present still constructs (see
    ``test_the_profile_probe_writes_nothing``'s sibling case).
    """
    from local_operator.exec_startup import resolve_startup

    root = tmp_path / "config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))

    assert resolve_startup(ExecArgs(profile="reviewer")) is None

    assert not (root / "agents").exists()
    assert not root.exists(), "a name check must not create the config root"


@pytest.mark.parametrize(
    "flags",
    [
        {"control": True},
        {"yolo": True},
        {"tools": "bash"},
        {"tools": "read,bash"},
    ],
)
def test_an_answerable_background_launch_stays_quiet(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys, flags: dict[str, Any]
) -> None:
    """Any of the three flags gives the run an answer, so the advisory must
    not fire: it describes the run's real state, it does not decorate every
    headless launch."""
    _redirect_logs_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))
    popen_mock = MagicMock()
    popen_mock.return_value.pid = 4321
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    assert exec_mode.run_exec("task", ExecArgs(background=True, **flags)) == 0
    assert "cannot ask for approval" not in capsys.readouterr().err


def test_a_foreground_non_tty_run_advertises_the_deny_trap(
    fake_factory, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    """Foreground without a tty is the same trap as ``--background`` (CL-04
    denies); the advisory is the half that was missing — before the first
    denial, not only inside it. Use a saved Ask, not a first-run root."""
    root = _redirect_logs_dir(monkeypatch, tmp_path).parent
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yml").write_text("values: {tool_approval_mode: ask}", encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    session = FakeSession([_success_script()])
    fake_factory(session)

    assert exec_mode.run_exec("say hello", ExecArgs()) == 0
    assert "cannot ask for approval" in capsys.readouterr().err


def test_a_foreground_tty_run_keeps_its_prompt_and_silence(
    fake_factory, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """On a terminal the y/N prompt IS the answer: no advisory, or the copy
    would describe a missing thing that is present."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    session = FakeSession([_success_script()])
    fake_factory(session)

    assert exec_mode.run_exec("say hello", ExecArgs()) == 0
    assert "cannot ask for approval" not in capsys.readouterr().err


def test_the_background_worker_detaches_through_the_shared_helper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A7: this spawn spelled its own ``os.name == \"posix\"`` branch.

    THE SPAWN NOW ROUTES THROUGH ``macos_disclaim.spawn_disclaimed``, which owns
    detachment on every platform — ``procstate.detached_popen_kwargs`` inside its
    fallback, plus the macOS responsibility disclaim the 2026-10-09 fix needs.
    What this pins is that routing, exercised for real: the fallback is forced,
    the platform seam is flipped to Windows, and the ``Popen`` the helper reaches
    carries Windows detachment and NO ``start_new_session`` at all.
    """
    from local_operator import macos_disclaim, procstate

    _redirect_logs_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))
    monkeypatch.setattr(procstate, "is_windows", lambda: True)
    # Force the helper's fallback path so the Windows branch is reachable on this
    # (macOS) host; the disclaimed path itself is pinned in
    # tests/unit/test_macos_disclaim.py.
    monkeypatch.setattr(macos_disclaim, "_fallback_reason", lambda: "forced for this test")
    popen_mock = MagicMock()
    popen_mock.return_value.pid = 4321
    monkeypatch.setattr("local_operator.exec_mode.subprocess.Popen", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    exec_mode.run_exec("go", ExecArgs(background=True, json_mode=True, yolo=True, hosting="openai"))

    kwargs = popen_mock.call_args[1]
    assert "start_new_session" not in kwargs, "the POSIX flag is a documented no-op on Windows"
    # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW (#5780: DETACHED_PROCESS popped a
    # visible console window on Windows 11 and cancels CREATE_NO_WINDOW).
    assert kwargs["creationflags"] == 0x00000200 | 0x08000000


def test_spawn_background_unconfigured_hosting_returns_one(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Item 18 contract: the ``exec --background`` preflight failure exits 1.

    Pins the exact regression that round-1 review MAJOR 1 caught — the sites
    returned ``-1``, which ``exit(main())`` maps to process exit 255, exactly
    the wrapped-negative outcome item 18 exists to eliminate. A dry-run that
    raises ``ValueError`` (nothing configured) must surface as a clean ``1`` and
    must NOT reach ``subprocess.Popen``: a preflight failure never spawns.
    """
    monkeypatch.setattr(
        exec_mode,
        "resolve_hosting_model_dry",
        lambda args: (_ for _ in ()).throw(ValueError("Hosting platform is not configured.")),
    )
    popen_mock = MagicMock()
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    code = exec_mode.run_exec("do a thing", ExecArgs(background=True))

    assert code == 1  # not -1 / 255
    popen_mock.assert_not_called()
    assert "Hosting platform is not configured." in capsys.readouterr().err


def test_ledger_reader_tolerates_partial_line(tmp_path: Path, monkeypatch) -> None:
    """CL-11: a truncated trailing line (crash mid-write) never breaks reads."""
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    logs_dir.mkdir(parents=True)
    good = json.dumps({"id": "abc", "prompt": "ok"})
    (logs_dir / exec_mode.JOBS_FILE).write_text(
        good + "\n" + '{"id": "de", "prom', encoding="utf-8"
    )
    records = exec_mode.read_job_records()
    assert len(records) == 1
    assert records[0]["id"] == "abc"


def test_logs_dir_and_log_file_permissions(monkeypatch, tmp_path: Path) -> None:
    """CL-10: the logs dir is 0700 and job logs are created 0600."""
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))
    popen_mock = MagicMock()
    popen_mock.return_value.pid = 1
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    assert exec_mode.run_exec("perm task", ExecArgs(background=True)) == 0
    assert (logs_dir.stat().st_mode & 0o777) == 0o700
    log_files = list(logs_dir.glob("exec-*.log"))
    assert len(log_files) == 1
    assert (log_files[0].stat().st_mode & 0o777) == 0o600


def test_background_preflight_blocks_spawn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    """CL-09: a failed hosting/model resolution returns non-zero WITHOUT
    spawning the worker or writing a log."""
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)

    def broken(args):
        raise ValueError("Model name is not configured.")

    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", broken)
    popen_mock = MagicMock()
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    code = exec_mode.run_exec("doomed", ExecArgs(background=True))
    assert code != 0
    popen_mock.assert_not_called()
    # stderr: a preflight failure on the --json path must stay off the data
    # channel, like every other diagnostic.
    out = capsys.readouterr().err
    assert "Model name is not configured." in out
    assert not logs_dir.exists() or not list(logs_dir.glob("exec-*.log"))


def test_worker_records_exit_in_ledger(monkeypatch, tmp_path: Path, capsys) -> None:
    """CL-09: main() with --job-id appends finished_at + exit_code."""
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    logs_dir.mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["exec_worker", "--prompt", "x", "--job-id", "job1"])
    monkeypatch.setattr(exec_worker, "run", lambda _p, session_factory=None, stop_facts=None: 0)

    assert exec_worker.main() == 0
    records = exec_mode.read_job_records()
    assert any(r["id"] == "job1" and r["exit_code"] == 0 and r["finished_at"] for r in records)


def test_headless_approval_denial_notice(fake_factory, monkeypatch, capsys) -> None:
    """CL-04: a non-tty approval denial prints the --yolo notice to stderr.

    And it refuses with ``ApprovalUnavailableError`` rather than ``False``:
    the call sites render a ``False`` as "User denied", which blamed a user
    for a call nobody had been asked about (see ``ApprovalUnavailableError``).
    """
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    import local_operator.session_factory as sf
    from local_operator.harness.approval import ApprovalUnavailableError

    gate = sf._make_request_approval(yolo=False)

    async def _gate() -> bool:
        return await gate("exec", "rm -rf /")

    with pytest.raises(ApprovalUnavailableError):
        asyncio.run(_gate())
    err = capsys.readouterr().err
    assert "approval required but no tty; run with --yolo to auto-approve" in err


def test_headless_approval_denial_notice_with_fd_0_closed(
    fake_factory, monkeypatch, capsys
) -> None:
    """CL-04 holds when fd 0 is CLOSED, where ``sys.stdin`` is ``None``.

    A launcher or daemoniser may start the process with fd 0 closed, and Python
    leaves ``sys.stdin`` as ``None`` for that shape rather than raising on it.
    The unconditional ``sys.stdin.isatty()`` therefore raised
    ``'NoneType' object has no attribute 'isatty'`` out of the gate, which the
    loop answers as an approval-gate FAULT: the call still did not run (fail
    closed), but the user was told "This is a harness fault, not a refusal by
    the user" instead of the actionable notice below. An absent stdin has to
    read the way a pipe does — nobody can be asked — so this asserts the same
    typed refusal and the same CL-04 line ``/dev/null`` already produces.
    """
    monkeypatch.setattr(sys, "stdin", None)
    import local_operator.session_factory as sf
    from local_operator.harness.approval import ApprovalUnavailableError

    gate = sf._make_request_approval(yolo=False)

    async def _gate() -> bool:
        return await gate("exec", "rm -rf /")

    with pytest.raises(ApprovalUnavailableError):
        asyncio.run(_gate())
    err = capsys.readouterr().err
    assert "approval required but no tty; run with --yolo to auto-approve" in err


def test_yolo_gate_approves_without_tty(monkeypatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    import local_operator.session_factory as sf

    gate = sf._make_request_approval(yolo=True)

    async def _gate() -> bool:
        return await gate("exec", "anything")

    assert asyncio.run(_gate()) is True


# --- exec_worker -----------------------------------------------------------------


def test_exec_worker_success(fake_factory, capsys) -> None:
    session = FakeSession([_success_script("worker says hi")])
    parsed = exec_worker.build_parser().parse_args(["--prompt", "greet me"])
    code = exec_worker.run(parsed, session_factory=lambda: session)
    captured = capsys.readouterr()
    assert code == 0
    assert "worker says hi" in captured.out
    assert session.disposed is True


def test_exec_worker_error_exit_code(fake_factory) -> None:
    session = FakeSession([_error_script()])
    parsed = exec_worker.build_parser().parse_args(["--prompt", "doomed"])
    assert exec_worker.run(parsed, session_factory=lambda: session) == 1


def test_exec_worker_main_wraps_errors(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """main() maps unexpected failures to exit 1 with the log-line on stderr."""
    monkeypatch.setattr(sys, "argv", ["exec_worker", "--prompt", "x"])

    def boom(_parsed: argparse.Namespace, session_factory=None, stop_facts=None) -> int:
        raise RuntimeError("worker exploded")

    monkeypatch.setattr(exec_worker, "run", boom)
    assert exec_worker.main() == 1
    assert "exec_worker error: worker exploded" in capsys.readouterr().err


def test_exec_worker_parser_requires_prompt() -> None:
    with pytest.raises(SystemExit):
        exec_worker.build_parser().parse_args([])


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_exec_worker_sigterm_yields_130(tmp_path: Path) -> None:
    """CL-03/CL-19: a real SIGTERM to a running worker exits 130 with a
    clean log (no traceback). Drives the worker through a subprocess with a
    stubbed session whose prompt parks until abort — exactly the shape a
    background turn has when SIGTERM arrives."""
    import os as _os
    import subprocess as sp
    import time

    repo_root = Path(exec_worker.__file__).resolve().parent.parent
    script = (
        "import asyncio\n"
        "import local_operator.exec_worker as ew\n"
        "from local_operator.exec_worker import EXIT_INTERRUPTED\n"
        "from tests.unit.test_exec_mode import FakeSession\n"
        "class Slow(FakeSession):\n"
        "    def __init__(self):\n"
        "        super().__init__([])\n"
        "        self._abort = asyncio.Event()\n"
        "    def subscribe(self, handler):\n"
        "        return lambda: None\n"
        "    def abort(self, reason):\n"
        "        self._abort.set()\n"
        "    async def prompt(self, text, images=None):\n"
        # READY is printed from inside the turn, which is the only point where
        # the signal handler is provably installed AND the turn has started.
        # A fixed sleep here raced under full-suite load: the child took SIGTERM
        # before installing the handler, died with rc=-15, and both streams came
        # back empty.
        "        print('READY', flush=True)\n"
        "        await self._abort.wait()\n"
        "    async def dispose(self):\n"
        "        self.disposed = True\n"
        "parsed = ew.build_parser().parse_args(['--prompt', 'sleepy'])\n"
        "code = ew.run(parsed, session_factory=Slow)\n"
        "print('EXIT', code)\n"
        "import sys\n"
        "sys.exit(code)\n"
    )
    env = {key: value for key, value in _os.environ.items() if not key.startswith("CMUX_")}
    env["HOME"] = str(tmp_path / "home")
    env["LOCAL_OPERATOR_CONFIG_DIR"] = str(tmp_path / "config")
    env["PYTHONPATH"] = str(repo_root) + _os.pathsep + env.get("PYTHONPATH", "")
    proc = sp.Popen(
        [sys.executable, "-c", script],
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    # Block until the child says the handler is installed and the turn is live.
    assert proc.stdout is not None
    deadline = time.monotonic() + 30.0
    ready = False
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break  # child exited early
        if line.strip() == "READY":
            ready = True
            break
    if not ready:
        proc.kill()
        remainder, stderr = proc.communicate(timeout=15)
        raise AssertionError(f"worker never signalled READY: {remainder!r} {stderr!r}")
    proc.terminate()
    stdout, stderr = proc.communicate(timeout=15)
    assert proc.returncode == 130, f"stdout={stdout!r} stderr={stderr!r}"
    assert "EXIT 130" in stdout
    assert "Traceback" not in stderr


def test_exec_worker_sighup_ignore_is_registered_with_a_posix_fallback(monkeypatch) -> None:
    """The HUP disposition is installed on the loop, with a SIG_IGN fallback.

    A background worker is spawned detached, so a HUP is not a reason to drop a
    run — and on the default disposition it would truncate the job log mid-write
    and skip the ledger's terminal record, the same hard-exit shape the SIGTERM
    handler exists to prevent.

    Both branches are pinned here because only one of them runs on this
    platform: a loop that refuses signal callbacks (Windows) must still end up
    ignoring the HUP, and ``signal.signal`` is stubbed so the assertion does not
    change THIS process's disposition.
    """
    calls: list[tuple[int, Any]] = []
    monkeypatch.setattr(
        exec_worker.signal, "signal", lambda sig, handler: calls.append((sig, handler))
    )

    class _Loop:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.registered: list[tuple[int, Any]] = []

        def add_signal_handler(self, sig: int, callback: Any) -> None:
            if self.fail:
                raise NotImplementedError
            self.registered.append((sig, callback))

    loop = _Loop(fail=False)
    exec_worker._install_sighup_ignore(loop)  # type: ignore[arg-type]
    assert [sig for sig, _ in loop.registered] == [exec_worker.signal.SIGHUP]
    assert calls == [], "the loop took the handler; the fallback must not also fire"

    # The handler itself must be inert: it is not a shutdown path.
    callback = loop.registered[0][1]
    callback()
    callback()

    fallback = _Loop(fail=True)
    exec_worker._install_sighup_ignore(fallback)  # type: ignore[arg-type]
    assert calls == [(exec_worker.signal.SIGHUP, exec_worker.signal.SIG_IGN)]


@pytest.mark.skipif(sys.platform == "win32", reason="SIGHUP semantics are POSIX")
def test_exec_worker_survives_sighup_then_still_exits_130_on_sigterm(tmp_path: Path) -> None:
    """A real HUP leaves the worker running; a real SIGTERM still ends it cleanly.

    The sibling ``test_exec_worker_sigterm_yields_130`` covers the kill switch.
    This covers the other half: an interface's teardown (the classic HUP) must
    not be able to truncate a detached run. The child prints ``READY`` from
    inside the parked turn, which is the only point where the handlers are
    provably installed — a fixed sleep here raced, per that test's comment.
    """
    import signal as signal_module
    import subprocess as sp
    import time

    repo_root = Path(exec_worker.__file__).resolve().parent.parent
    script = (
        "import asyncio\n"
        "import local_operator.exec_worker as ew\n"
        "from tests.unit.test_exec_mode import FakeSession\n"
        "class Slow(FakeSession):\n"
        "    def __init__(self):\n"
        "        super().__init__([])\n"
        "        self._abort = asyncio.Event()\n"
        "    def subscribe(self, handler):\n"
        "        return lambda: None\n"
        "    def abort(self, reason):\n"
        "        self._abort.set()\n"
        "    async def prompt(self, text, images=None):\n"
        "        print('READY', flush=True)\n"
        "        await self._abort.wait()\n"
        "    async def dispose(self):\n"
        "        self.disposed = True\n"
        "parsed = ew.build_parser().parse_args(['--prompt', 'sleepy'])\n"
        "code = ew.run(parsed, session_factory=Slow)\n"
        "print('EXIT', code)\n"
        "import sys\n"
        "sys.exit(code)\n"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("CMUX_")}
    env["HOME"] = str(tmp_path / "home")
    env["LOCAL_OPERATOR_CONFIG_DIR"] = str(tmp_path / "config")
    env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = sp.Popen(
        [sys.executable, "-c", script],
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 30.0
    ready = False
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if line.strip() == "READY":
            ready = True
            break
    if not ready:
        proc.kill()
        remainder, stderr = proc.communicate(timeout=15)
        raise AssertionError(f"worker never signalled READY: {remainder!r} {stderr!r}")

    os.kill(proc.pid, signal_module.SIGHUP)
    # Liveness over a bounded window, not a sleep standing in for an assertion:
    # the HUP is delivered and the child must still be there afterwards.
    window_end = time.monotonic() + 2.0
    while time.monotonic() < window_end:
        assert proc.poll() is None, (
            f"the worker died from a SIGHUP (rc={proc.returncode}); a detached run must "
            "not be truncatable by an interface going away"
        )
        time.sleep(0.1)

    proc.terminate()
    stdout, stderr = proc.communicate(timeout=15)
    assert proc.returncode == 130, f"stdout={stdout!r} stderr={stderr!r}"
    assert "EXIT 130" in stdout, stdout
    assert "Traceback" not in stderr, stderr


# --- exec config-root resolution (#737 regression guards) -------------------------
#
# Both sites below hardcoded ``Path.home() / ".local-operator"`` and were fixed in
# #737 to resolve through ``paths.config_dir()``. That fix shipped UNGUARDED: the
# whole exec suite passed with either site reverted, because the only test that
# reached ``_default_session_factory`` stubbed the managers with
# ``lambda *a: object()`` and threw the directory away. These tests assert on the
# ROOT THAT WAS ACTUALLY RESOLVED, so a revert to the hardcoded root fails them.
#
# ``LOCAL_OPERATOR_CONFIG_DIR`` is set with ``monkeypatch.setenv`` (the convention
# everywhere else in the suite), which unsets it at teardown; the autouse
# ``isolate_environment`` fixture in ``tests/conftest.py`` scrubs it and redirects
# ``HOME`` to a scratch dir, so the "home root" a mutant would resolve is that
# scratch dir and never the operator's real ``~/.local-operator``.


def test_worker_session_factory_resolves_the_config_dir_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``exec --background``'s worker builds its managers under the override.

    The BACKGROUND worker inherits the spawner's environment, so a hardcoded root
    here made ``exec --background`` ignore ``LOCAL_OPERATOR_CONFIG_DIR`` while the
    foreground run honoured it — one entry point resolving two different roots
    depending on a flag. It also feeds the analytics session-name backfill through
    ``create_session``'s store-maintenance pass, which writes to whatever root it
    is handed, so a wrong root here strands names in a ledger nothing reads.

    Asserted on the DIRECTORY EACH MANAGER RECEIVED, not on the fact that a call
    happened: the pre-existing ``test_build_worker_argv_train_threaded_to_worker``
    stubs the same three managers with ``lambda *a: object()`` and discards the
    argument, which is exactly why the revert of this site passed 36/36.
    """
    override = tmp_path / "override-config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(override))
    home_root = Path.home() / ".local-operator"

    seen: dict[str, Path] = {}

    def capture(name: str) -> Callable[..., object]:
        def factory(directory: Path, *_rest: object, **_kwargs: object) -> object:
            seen[name] = Path(directory)
            return object()

        return factory

    monkeypatch.setattr("local_operator.config.ConfigManager", capture("config"))
    monkeypatch.setattr("local_operator.agents.AgentRegistry", capture("agents"))
    monkeypatch.setattr(
        "local_operator.session_factory.create_session", lambda *a, **k: None  # noqa: ARG005
    )

    parsed = exec_worker.build_parser().parse_args(["--prompt", "x"])
    exec_worker._default_session_factory(parsed)

    assert seen == {
        "config": override,
        "agents": override,
    }, (
        f"the worker built its managers under {sorted(set(map(str, seen.values())))} "
        f"instead of the override {override}; the home root is {home_root}"
    )


def test_worker_session_factory_writes_nothing_outside_the_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The same site, asserted on the SIDE EFFECTS of the real managers.

    The stub test above pins the argument; this one pins where the bytes land,
    with the genuine ``ConfigManager``/``AgentRegistry`` constructed. That
    distinction is the whole lesson of #737's analytics half: a redirected read
    path is not automatically a redirected WRITE path, and only looking at the
    filesystem afterwards tells them apart. Constructing these managers creates
    ``agents/`` and the config dir, so a hardcoded root leaves that litter under
    ``HOME`` (the scratch ``HOME`` here — never the operator's real one, which is
    what makes this safe to assert on). No ``credentials.env`` is created: PR2a
    stopped every writer and PR2b deleted the class, so the file cannot come back,
    and the assertion is about the roots, which is unchanged.
    """
    override = tmp_path / "override-config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(override))
    home_root = Path.home() / ".local-operator"
    assert not home_root.exists(), "the scratch HOME must start clean for this assertion"

    monkeypatch.setattr(
        "local_operator.session_factory.create_session", lambda *a, **k: None  # noqa: ARG005
    )

    parsed = exec_worker.build_parser().parse_args(["--prompt", "x"])
    exec_worker._default_session_factory(parsed)

    # Asserted FIRST because it is the actual harm: an isolated exec run laying
    # down credentials and an agent registry in the operator's real home.
    assert not home_root.exists(), (
        f"the worker created {sorted(p.name for p in home_root.rglob('*'))} under the "
        f"home root {home_root} while LOCAL_OPERATOR_CONFIG_DIR pointed at {override}"
    )
    assert override.is_dir(), f"nothing was created under the override {override}"


def test_preflight_resolves_agents_and_config_from_the_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``resolve_hosting_model_dry`` reads the override's agents and config.

    Preflight exists to resolve hosting/model through the EXACT path the worker
    will use, so reading a different root than the worker defeats its purpose:
    with the override set, the hardcoded root validated against the developer's
    real agents and config and then spawned a worker that used the override's.

    Both roots are populated with DIFFERENT, individually valid answers, so the
    returned pair names which root was read — a test that only seeded the
    override would pass on a mutant by failing to find anything at either root
    for the wrong reason. The agent is seeded only in the override, so
    ``--agent-id`` resolving at all is itself evidence of the root used.
    """
    from local_operator.agents import AgentEditFields, AgentRegistry
    from local_operator.config import ConfigManager

    home_root = Path.home() / ".local-operator"
    ConfigManager(home_root).update_config({"hosting": "openai", "model_name": "home-model"})

    override = tmp_path / "override-config"
    ConfigManager(override).update_config({"hosting": "anthropic", "model_name": "override-model"})
    agent = AgentRegistry(override).create_agent(
        AgentEditFields(
            name="guarded",
            security_prompt=None,
            hosting="anthropic",
            model="agent-model",
            description=None,
            last_message=None,
            temperature=None,
            tags=[],
            categories=[],
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=None,
        )
    )
    monkeypatch.setenv(CONFIG_DIR_ENV, str(override))

    # No selector: the answer comes from the config file, so it names the root.
    assert exec_mode.resolve_hosting_model_dry(ExecArgs()) == (
        "anthropic",
        "override-model",
    ), "preflight read the config file at the home root instead of the override"

    # And the registry lookup: this id exists ONLY under the override, so a
    # preflight reading the home root raises "No agent found with ID".
    assert exec_mode.resolve_hosting_model_dry(ExecArgs(agent_id=agent.id)) == (
        "anthropic",
        "agent-model",
    ), "preflight read the agent registry at the home root instead of the override"


def test_preflight_resolves_the_team_suggestion_rung(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """QA round 1, Q1: `exec --team`'s dry preflight resolves the team rung.

    The worker's ladder is agent > flag > team > config, and the dry preflight
    feeds the KEY CHECK that runs before launch -- so a dry path that skipped
    the team rung validated the config default's provider while the run would
    launch on the team's stored suggestion: it refused a runnable suggestion
    when the config default was unkeyed, and let an unkeyed suggestion die
    mid-boot on the mirror. Both directions reduce to one assertion at this
    seam: the dry pair is the pair the run resolves, never the config default.
    """

    from local_operator.config import ConfigManager
    from local_operator.teams import ModelSuggestion, TeamEditFields, TeamRegistry

    override = tmp_path / "override-config"
    ConfigManager(override).update_config({"hosting": "anthropic", "model_name": "config-model"})
    TeamRegistry(override).create_team(
        TeamEditFields(
            name="qa-team",
            manager="manager",
            instructions="say hi",
            model_suggestion=ModelSuggestion(hosting="openrouter", model="team-model"),
        )
    )
    monkeypatch.setenv(CONFIG_DIR_ENV, str(override))

    # The team suggestion outranks the config default, exactly as it does in
    # the session ladder -- so the key check names openrouter, not anthropic.
    assert exec_mode.resolve_hosting_model_dry(ExecArgs(team="qa-team")) == (
        "openrouter",
        "team-model",
    )

    # And a deliberate flag still outranks the suggestion, same as the ladder.
    assert exec_mode.resolve_hosting_model_dry(
        ExecArgs(team="qa-team", hosting="openai", model="flag-model")
    ) == ("openai", "flag-model")

    # A team with no suggestion leaves the answer to the config default.
    TeamRegistry(override).create_team(
        TeamEditFields(name="plain-team", manager="manager", instructions="i")
    )
    assert exec_mode.resolve_hosting_model_dry(ExecArgs(team="plain-team")) == (
        "anthropic",
        "config-model",
    )


def test_background_logs_and_ledger_follow_the_config_dir_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The jobs ledger and the job log live under the override, not the home root.

    ``exec_mode.logs_dir()`` was a module constant hardcoding the home root — the
    fourth copy of the expression #737 fixed at the other three sites in this file.
    It split the jobs ledger away from the root the rest of exec mode honours: an
    isolated ``exec --background`` built its config and agents under the override
    and then wrote its log and its ledger into the operator's real home, which is
    both the isolation defect #737 exists to prevent and litter nothing cleans up.

    Asserted on the FILES THAT APPEAR, not on the resolver's return value: a
    resolver can be correct while a caller keeps a stale copy of the old root, and
    only looking at the filesystem afterwards tells those apart. The whole spawn
    runs for real (the spawn CALL alone is faked), so this covers the log path, the
    0700 directory and the ledger write in one pass.
    """
    override = tmp_path / "override-config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(override))
    home_logs = Path.home() / ".local-operator" / "logs"
    monkeypatch.setattr(exec_mode, "resolve_hosting_model_dry", lambda args: ("test", "m"))

    popen_mock = MagicMock()
    popen_mock.return_value.pid = 5150
    monkeypatch.setattr(exec_mode, "spawn_disclaimed", popen_mock)
    monkeypatch.setattr(exec_mode, "_process_generation", lambda pid: None)

    assert exec_mode.run_exec("isolated background task", ExecArgs(background=True)) == 0

    # Asserted FIRST because it is the actual harm: a sandboxed run leaving its
    # log and its job ledger in the operator's real home.
    assert not home_logs.exists(), (
        f"the spawn wrote {sorted(p.name for p in home_logs.rglob('*'))} into the home "
        f"root {home_logs} while LOCAL_OPERATOR_CONFIG_DIR pointed at {override}"
    )

    logs_root = override / "logs"
    assert [
        p.name for p in logs_root.glob("exec-*.log")
    ], f"no job log under the override's logs root {logs_root}"
    assert (
        logs_root / exec_mode.JOBS_FILE
    ).exists(), f"the jobs ledger did not land under the override's logs root {logs_root}"
    # The ledger is READ back through the same resolver, so a reader left on the
    # old root would find nothing even though the write succeeded.
    assert [r["pid"] for r in exec_mode.read_job_records()] == [5150]


def test_worker_exit_record_follows_the_config_dir_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``update_job_exit`` writes the terminal record under the override too.

    A separate entry point from the spawn: the detached worker calls this in its
    own process at exit, inheriting the spawner's environment. With the root
    hardcoded, the spawn record and the terminal record could land in two
    different ledgers — the job would look permanently unfinished to any reader.
    """
    override = tmp_path / "override-config"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(override))
    home_logs = Path.home() / ".local-operator" / "logs"

    monkeypatch.setattr(sys, "argv", ["exec_worker", "--prompt", "x", "--job-id", "jobx"])
    monkeypatch.setattr(exec_worker, "run", lambda _p, session_factory=None, stop_facts=None: 0)

    assert exec_worker.main() == 0

    assert not home_logs.exists(), (
        f"the worker wrote its terminal record into the home root {home_logs} "
        f"while LOCAL_OPERATOR_CONFIG_DIR pointed at {override}"
    )
    assert (override / "logs" / exec_mode.JOBS_FILE).exists()
    records = exec_mode.read_job_records()
    assert any(r["id"] == "jobx" and r["exit_code"] == 0 for r in records)


def test_build_worker_argv_threads_workstream_to_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--background --workstream` is the same request run elsewhere.

    The flag decides which ``origin.json`` the run gets, so a value lost at the
    process boundary is not a cosmetic loss: the workstream the operator asked
    for would come back hidden, and nothing in the worker's log would say why.
    Crossed twice on purpose — the worker's argv, and the worker's own
    session-factory namespace, which is the last hop before the stamp.
    """
    argv = build_worker_argv("w", ExecArgs(workstream=True))
    assert "--workstream" in argv
    parsed = exec_worker.build_parser().parse_args(argv[argv.index("-m") + 2 :])
    assert parsed.workstream is True
    # Opt-in: a run that did not ask is not published as one.
    assert "--workstream" not in build_worker_argv("bare", ExecArgs())

    seen: dict[str, Any] = {}

    def fake_create_session(session_args, *managers, **kwargs):
        seen["workstream"] = getattr(session_args, "workstream", "<field missing>")
        return None

    monkeypatch.setattr("local_operator.config.ConfigManager", lambda *a, **kw: object())
    monkeypatch.setattr("local_operator.agents.AgentRegistry", lambda *a: object())
    monkeypatch.setattr("local_operator.session_factory.create_session", fake_create_session)
    exec_worker._default_session_factory(parsed)
    assert seen["workstream"] is True


def test_build_worker_argv_threads_the_output_contract_flags() -> None:
    """`--background` is the same request run elsewhere, and the schema path
    is absolutised BEFORE this boundary: the worker resolves it from its own
    cwd, so a relative path would silently name a different file there."""
    args = ExecArgs(output_format="json", output_schema="/abs/report.schema.json", output_retries=3)
    argv = build_worker_argv("do it", args)
    assert "--output-format=json" in argv
    assert "--output-schema=/abs/report.schema.json" in argv
    assert "--output-retries=3" in argv
    parsed = exec_worker.build_parser().parse_args(argv[argv.index("-m") + 2 :])
    assert parsed.output_format == "json"
    assert parsed.output_schema == "/abs/report.schema.json"
    assert parsed.output_retries == 3
    # Opt-in: an unenforced run carries none of the three.
    bare = build_worker_argv("bare", ExecArgs())
    assert "--output-format" not in bare
    assert "--output-schema" not in bare
    assert "--output-retries" not in bare


def test_the_status_guard_covers_the_output_contract_flags() -> None:
    """`--status` may not combine with run options, and its guard reads
    ``STARTUP_FIELDS`` rather than a second hand-maintained list — so
    membership in that tuple IS the guard (see ``cli.py``'s run_options)."""
    from local_operator.exec_startup import STARTUP_FIELDS

    assert "output_format" in STARTUP_FIELDS
    assert "output_schema" in STARTUP_FIELDS
    assert "output_retries" in STARTUP_FIELDS
    # And the argv spelling STARTUP_FIELDS derives is what the worker parser
    # accepts (the underscore-to-dash form build_worker_argv emits).
    parsed = exec_worker.build_parser().parse_args(
        ["--prompt=p", "--output-format=json", "--output-retries=2"]
    )
    assert parsed.output_format == "json"
    assert parsed.output_retries == 2


def test_the_foreground_factory_carries_workstream_to_the_stamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The foreground half of the same journey: ExecArgs -> the narrow namespace.

    ``session_factory._prepare`` receives only this namespace, so a field left
    out here is a flag that parses, validates and silently does nothing — the
    failure mode `--supervisor-fd` had before a real supervised run caught it.
    """
    seen: dict[str, Any] = {}

    def fake_create_session(session_args, *managers, **kwargs):
        seen["workstream"] = getattr(session_args, "workstream", "<field missing>")
        return None

    monkeypatch.setattr("local_operator.config.ConfigManager", lambda *a, **kw: object())
    monkeypatch.setattr("local_operator.agents.AgentRegistry", lambda *a: object())
    monkeypatch.setattr("local_operator.session_factory.create_session", fake_create_session)
    exec_mode._make_default_session_factory(ExecArgs(workstream=True))()
    assert seen["workstream"] is True


def test_the_foreground_factory_carries_the_team_suggestion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The team's stored suggestion reaches the session args (§4.4).

    Carried as its OWN attribute -- never synthesized --hosting/--model flags,
    which resume would read as deliberate overrides -- and ``None`` for every
    run without a team, which is what keeps the parity with the SDK's published
    namespace keyed on the one exec-only field.
    """
    from local_operator.teams import ModelSuggestion

    seen: dict[str, Any] = {}

    def fake_create_session(session_args, *managers, **kwargs):
        seen["suggestion"] = getattr(session_args, "team_model_suggestion", "<field missing>")
        return None

    monkeypatch.setattr("local_operator.config.ConfigManager", lambda *a, **kw: object())
    monkeypatch.setattr("local_operator.agents.AgentRegistry", lambda *a: object())
    monkeypatch.setattr("local_operator.session_factory.create_session", fake_create_session)
    suggestion = ModelSuggestion(hosting="openrouter", model="vendor/model")
    team = SimpleNamespace(model_suggestion=suggestion)

    exec_mode._make_default_session_factory(ExecArgs(), team)()
    assert seen["suggestion"] is suggestion

    exec_mode._make_default_session_factory(ExecArgs())()
    assert seen["suggestion"] is None


def test_the_auto_probe_writes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A launch-time check must not create a config root (review R1-2).

    Constructing ``ConfigManager`` can mkdir a fresh root (and move a
    malformed config aside); the probe must answer "no saved mode" from the
    ABSENCE of the file, without constructing anything.
    """
    root = _redirect_logs_dir(monkeypatch, tmp_path).parent
    assert not root.exists()
    assert exec_mode._saved_auto_approval() is False
    assert not root.exists(), "the probe created the config root it read"


# -- stop attribution: N workers signalled in a batch (the 2026-09-30 18:14 shape) -----------

_BATCH_WORKER = (
    "import asyncio, os, sys\n"
    "from pathlib import Path\n"
    "import local_operator.exec_worker as ew\n"
    "from tests.unit.test_exec_mode import FakeSession\n"
    "SID = os.environ['BATCH_SESSION_ID']\n"
    "class Slow(FakeSession):\n"
    "    def __init__(self):\n"
    "        super().__init__([])\n"
    "        self._abort = asyncio.Event()\n"
    "        self.active_team_name = None\n"
    "        class _T:\n"
    "            directory = Path(os.environ['BATCH_SESSION_DIR'])\n"
    "        self._transcript = _T()\n"
    "    @property\n"
    "    def session_id(self):\n"
    "        return SID\n"
    "    def subscribe(self, handler):\n"
    "        return lambda: None\n"
    "    def abort(self, reason):\n"
    "        self._abort.set()\n"
    "    async def prompt(self, text, images=None):\n"
    "        print('READY', flush=True)\n"
    "        await self._abort.wait()\n"
    "    async def dispose(self):\n"
    "        self.disposed = True\n"
    "ew.run.__defaults__  # the real entry, below\n"
    "_real_run = ew.run\n"
    "ew.run = lambda parsed, session_factory=None, stop_facts=None: _real_run(\n"
    "    parsed, session_factory=Slow, stop_facts=stop_facts)\n"
    "sys.argv = ['exec_worker', '--prompt', 'sleepy', '--job-id', os.environ['BATCH_JOB_ID']]\n"
    "sys.exit(ew.main())\n"
)


def _spawn_batch(tmp_path: Path, count: int) -> list[Any]:
    """N real exec workers on a private config root, each parked inside a live turn.

    Returns ``[(proc, job_id, session_id, session_dir)]`` once every worker has said
    READY (the only point where the SIGTERM handler is provably installed). The env is
    rebuilt without any inherited ``CMUX_*`` and nothing outside this test is signalled.
    """
    import subprocess as sp
    import time

    repo_root = Path(exec_worker.__file__).resolve().parent.parent
    config = tmp_path / "config"
    workers: list[Any] = []
    for index in range(count):
        session_id = f"batch-sess-{index}"
        session_dir = config / "sessions" / session_id
        session_dir.mkdir(parents=True)
        env = {key: value for key, value in os.environ.items() if not key.startswith("CMUX_")}
        env.update(
            HOME=str(tmp_path / "home"),
            LOCAL_OPERATOR_CONFIG_DIR=str(config),
            BATCH_SESSION_ID=session_id,
            BATCH_SESSION_DIR=str(session_dir),
            BATCH_JOB_ID=f"batch-job-{index}",
            PYTHONPATH=str(repo_root) + os.pathsep + env.get("PYTHONPATH", ""),
        )
        proc = sp.Popen(
            [sys.executable, "-c", _BATCH_WORKER],
            stdout=sp.PIPE,
            stderr=sp.PIPE,
            text=True,
            cwd=str(tmp_path),
            env=env,
        )
        workers.append((proc, f"batch-job-{index}", session_id, session_dir))
    deadline = time.monotonic() + 60.0
    for proc, *_rest in workers:
        assert proc.stdout is not None
        ready = False
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if line.strip() == "READY":
                ready = True
                break
        if not ready:
            for other, *_ in workers:
                other.kill()
            stderr = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"a batch worker never became ready: {stderr}")
    return workers


def _reap_batch(workers: list[Any]) -> list[int]:
    codes = []
    for proc, *_rest in workers:
        try:
            proc.communicate(timeout=30)
        except Exception:  # noqa: BLE001
            proc.kill()
            proc.communicate(timeout=15)
        codes.append(proc.returncode)
    return codes


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_a_sigterm_batch_with_no_marker_is_refused_and_the_workers_keep_their_turns(
    monkeypatch, tmp_path: Path
) -> None:
    """The 18:14 wave in miniature, under the sanction gate: three workers, nothing staged.

    BEFORE SLICE 1 this cell asserted the incident itself — three exit-130 runs and three
    ``interrupted`` / ``unattributed-signal`` rows — which is precisely the old
    unconditional rule ("any SIGTERM ends the worker"). That assertion is what the gate
    changes, so it is restated rather than deleted: the victim now REFUSES, every worker
    keeps its turn, and the ledger carries the ATTEMPT (an arrival row with
    ``action: refused``) and no terminal row at all.

    The second half is the honest killability: a sender that does not care about
    cooperation escalates to SIGKILL, and the reconcile verdict for that shape is
    ``unattributed-death`` — no receipt, no sender, no evidence a signal was handled.
    """
    import signal as signal_module
    import time

    from local_operator import siginfo
    from local_operator.session.runtime import stop_ledger

    workers = _spawn_batch(tmp_path, 3)
    try:
        for proc, *_rest in workers:
            os.kill(proc.pid, signal_module.SIGTERM)
        # THE REFUSAL: nothing staged means nothing obeyed, so every turn survives.
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if any(proc.poll() is not None for proc, *_ in workers):
                break
            time.sleep(0.1)
        assert all(
            proc.poll() is None for proc, *_ in workers
        ), "a worker obeyed an unsanctioned SIGTERM"
    finally:
        # SIGKILL, because a refusing worker will not leave on its own: that is the
        # property under test, not a flake.
        for proc, *_rest in workers:
            if proc.poll() is None:
                proc.kill()
        codes = _reap_batch(workers)
    assert codes == [-signal_module.SIGKILL] * 3

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    records = exec_mode.read_job_records()
    for _proc, job_id, _sid, _dir in workers:
        mine = [r for r in records if r["id"] == job_id]
        arrivals = [r for r in mine if "signal" in r]
        assert len(arrivals) == 1 and "status" not in arrivals[0], mine
        assert arrivals[0]["signal"]["number"] == 15
        assert arrivals[0]["signal"]["sanction"] == "none"
        assert arrivals[0]["signal"]["action"] == "refused", arrivals[0]["signal"]
        # THE SENDER IS STILL NAMED ON A REFUSED ARRIVAL (#3214 x the sanction gate): the
        # worker's sensor is armed, the test sent the SIGTERM, so the arrival row names
        # THIS process — refusing the signal must not cost the fact of who tried. On a
        # platform that cannot capture, the old sentence is still the whole truth.
        sender = arrivals[0]["signal"]["sender"]
        if siginfo.supported():
            assert sender["state"] == "known", sender
            assert sender["pid"] == os.getpid(), sender
            assert sender["uid"] == os.getuid(), sender
        else:
            assert sender["state"] == "unavailable", sender
        # THE START ROW IS THERE (``status: running``); what must NOT be there is a
        # TERMINAL row, because this worker never ended a run — it was killed.
        assert not [r for r in mine if "exit_code" in r], "a refused worker wrote a terminal row"
        final = exec_mode.job_status(job_id)
        assert final["status"] == "interrupted", final
        assert final["stop_class"] == "unattributed-death", final
    assert stop_ledger.read_sweeps(tmp_path / "config") == [], "an unsanctioned wave has no sweep"


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_a_sigterm_batch_with_staged_markers_is_deliberate_and_names_the_sweep(
    monkeypatch, tmp_path: Path
) -> None:
    """The sanctioned shape: a marker staged per worker BEFORE the signal, carrying a sweep id."""
    import signal as signal_module
    import time

    from local_operator.session.runtime import registry

    workers = _spawn_batch(tmp_path, 3)
    try:
        for proc, _job, session_id, session_dir in workers:
            registry.write_stop_marker(
                session_dir,
                {
                    "session_id": session_id,
                    "pid": proc.pid,
                    "started_at": None,
                    "at": time.time(),
                    "rung": "sigterm",
                    "deliberate": True,
                    "killer": {"pid": 1, "argv0": "lop", "command": "lop stop --all"},
                    "sweep_id": "swp-batch-0001",
                },
            )
            os.kill(proc.pid, signal_module.SIGTERM)
    finally:
        codes = _reap_batch(workers)
    assert codes == [130, 130, 130]

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    for _proc, job_id, _sid, _dir in workers:
        final = exec_mode.job_status(job_id, reconcile=False)
        assert final["status"] == "cancelled", final
        assert final["stop_class"] == "deliberate", final
        assert final["sweep_id"] == "swp-batch-0001", final
        assert final["stop"]["signal"]["sanction"] == "marker"


def test_classify_exit_vocabulary_and_the_negative_cases() -> None:
    """The ledger vocabulary in one table, including what must write NOTHING extra."""
    sanctioned = {"signal": {"sanction": "marker", "stop_marker": {"deliberate": True}}}
    involuntary = {"signal": {"sanction": "marker", "stop_marker": {"deliberate": False}}}
    bare = {"signal": {"sanction": "none", "stop_marker": None}}
    assert exec_mode.classify_exit(0, None) == ("succeeded", {})
    assert exec_mode.classify_exit(0, bare) == ("succeeded", {})  # a clean exit carries no stop
    assert exec_mode.classify_exit(1, None) == ("failed", {})
    assert exec_mode.classify_exit(130, {"via": "control-stop"})[1]["stop_class"] == "deliberate"
    assert exec_mode.classify_exit(130, {"via": "control-stop"})[0] == "cancelled"
    assert exec_mode.classify_exit(130, sanctioned)[0] == "cancelled"
    assert exec_mode.classify_exit(130, involuntary)[1]["stop_class"] == "attributed-involuntary"
    assert exec_mode.classify_exit(130, involuntary)[0] == "interrupted"
    assert exec_mode.classify_exit(130, bare)[0] == "interrupted"
    assert exec_mode.classify_exit(143, None)[1]["stop_class"] == "unattributed-signal"


def test_a_clean_worker_exit_writes_no_stop_keys_and_no_arrival_row(
    monkeypatch, tmp_path: Path
) -> None:
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    logs_dir.mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["exec_worker", "--prompt", "x", "--job-id", "clean1"])
    monkeypatch.setattr(exec_worker, "run", lambda _p, session_factory=None, stop_facts=None: 0)
    assert exec_worker.main() == 0
    rows = [r for r in exec_mode.read_job_records() if r["id"] == "clean1"]
    assert len(rows) == 1 and rows[0]["status"] == "succeeded"
    assert not {"stop", "stop_class", "signal", "sweep_id"} & set(rows[0])


def test_an_unattributed_death_is_classified_on_reconcile(monkeypatch, tmp_path: Path) -> None:
    """A dead owner with no terminal row is the SIGKILL-class bucket, and says so."""
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    logs_dir.mkdir(parents=True)
    exec_mode._append_job_update(
        {
            "id": "dead1",
            "status": "running",
            "pid": 2**22 + 5,
            "process_generation": "gen-x",
        }
    )
    import local_operator.tools.group_reaper as group_reaper

    monkeypatch.setattr(group_reaper, "_owner_is_dead", lambda pid, gen: True)
    state = exec_mode.job_status("dead1")
    assert state["status"] == "interrupted" and state["stop_class"] == "unattributed-death"


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_the_latest_signal_decides_when_a_run_is_signalled_twice(tmp_path: Path) -> None:
    """One rule for every caller: the LATEST signal decides (agent review round 1, MINOR 3).

    An unexplained SIGTERM followed by a stop somebody asked for must read as the
    asked-for stop — the ladder stages its marker before it signals, so the second
    arrival pairs. Deciding on the FIRST arrival instead (which this worker used to
    do) made the same run ``cancelled``/``deliberate`` on the runtime paths and
    ``unattributed-signal`` here, for one event.
    """
    import time as _time

    from local_operator.session.runtime import registry

    directory = tmp_path / "sessions" / "twice"
    directory.mkdir(parents=True)

    class _Session:
        session_id = "twice0000001"
        active_team_name = None

        class _T:
            directory: Any = None

        # ``_transcript``, the name the real ``Session`` carries: this is the
        # attribute ``exec_worker._record_arrival`` reads the conversation
        # directory from, so a double with the public spelling would silently
        # report "no marker readable" and pass the negative case for the wrong
        # reason.
        _transcript = _T()
        _transcript.directory = directory

        def subscribe(self, handler):  # noqa: ANN001
            return lambda: None

        def abort(self, reason: str) -> None:
            self.aborted = reason

    class _Recorder:
        """The loop slice the handler is installed on; the signal is delivered by hand."""

        def __init__(self) -> None:
            self.callbacks: dict[Any, Any] = {}

        def add_signal_handler(self, sig: Any, callback: Any) -> None:
            self.callbacks[sig] = callback

    session = _Session()
    facts: dict[str, Any] = {}
    loop = _Recorder()
    sessions: list[Any] = [session]
    install: Any = exec_worker._install_sigterm_handler
    install(loop, sessions, asyncio.Event(), facts, "twice-job")
    loop_handler = loop.callbacks[exec_worker.signal.SIGTERM]

    loop_handler()  # 1: nothing staged — nobody has asked yet
    first = dict(facts["signal"])
    assert first["sanction"] == "none"
    assert exec_mode.classify_exit(130, facts)[0] == "interrupted"

    registry.write_stop_marker(
        directory,
        {
            "session_id": session.session_id,
            "pid": os.getpid(),
            "started_at": None,
            "at": _time.time() - 1.0,
            "rung": "sigterm",
            "deliberate": True,
            "killer": {"pid": 1, "argv0": "lop", "command": "lop stop"},
        },
    )
    loop_handler()  # 2: the same run, now asked for
    assert facts["signal_count"] == 2
    assert facts["signal"]["sanction"] == "marker", "the latest arrival must win"
    status, detail = exec_mode.classify_exit(130, facts)
    assert status == "cancelled" and detail["stop_class"] == "deliberate", detail


# --- the victim-side sanction gate: nothing staged, nothing ends -------------


def _worker_handler(
    directory: Path | None, *, job_id: str, facts: dict[str, Any]
) -> tuple[Any, Any, asyncio.Event]:
    """Install the REAL SIGTERM handler on a loop double; return (session, handler, event).

    The same shape ``test_the_latest_signal_decides_when_a_run_is_signalled_twice``
    uses: ``_install_sigterm_handler`` is driven directly and the signal is delivered
    by hand, so a cell can say exactly what arrived and what had been staged.
    """

    class _Session:
        session_id = "gates0000001"
        active_team_name = None
        aborted: str = ""

        class _T:
            pass

        _transcript = _T()

        def subscribe(self, handler):  # noqa: ANN001
            return lambda: None

        def abort(self, reason: str) -> None:
            self.aborted = reason

    class _Recorder:
        """A loop double: the handler only ever calls ``add_signal_handler``."""

        def __init__(self) -> None:
            self.callbacks: dict[Any, Any] = {}

        def add_signal_handler(self, sig: Any, callback: Any) -> None:
            self.callbacks[sig] = callback

    _Session._transcript.directory = directory  # type: ignore[attr-defined]
    session = _Session()
    loop = _Recorder()
    interrupted = asyncio.Event()
    sessions: list[Any] = [session]
    exec_worker._install_sigterm_handler(cast(Any, loop), sessions, interrupted, facts, job_id)
    return session, loop.callbacks[exec_worker.signal.SIGTERM], interrupted


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_an_unsanctioned_sigterm_is_refused_and_the_worker_keeps_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The largest population the 2026-10-30 sweep took: nothing staged, exit 130.

    Under the gate the handler records the arrival, says so, and ends NOTHING: the
    turn is not aborted and ``interrupted`` is never set, so ``async_main`` keeps
    racing the real lifetime instead of cancelling it.
    """
    _redirect_logs_dir(monkeypatch, tmp_path)
    directory = tmp_path / "sessions" / "gates0000001"
    directory.mkdir(parents=True)
    facts: dict[str, Any] = {}
    session, handler, interrupted = _worker_handler(directory, job_id="gate-job-1", facts=facts)

    handler()

    assert not interrupted.is_set(), "an unsanctioned SIGTERM ended the worker's turn"
    assert session.aborted == "", "an unsanctioned SIGTERM aborted a live turn"
    assert facts["signal"]["sanction"] == "none"
    assert facts["signal"]["action"] == "refused", facts["signal"]
    assert facts["refused"] == 1
    # THE DURABLE ROW: the ledger is this worker's receipt, and the arrival is on it.
    rows = [r for r in exec_mode.read_job_records() if r["id"] == "gate-job-1"]
    assert rows and rows[-1]["signal"]["action"] == "refused", rows[-1:]
    # The evidence still classifies this arrival for what it is, not as a cancellation.
    status, detail = exec_mode.classify_exit(130, facts)
    assert status == "interrupted" and detail["stop_class"] == "unattributed-signal", detail


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_a_sanctioned_sigterm_still_ends_the_worker_with_130(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The sanctioned path is unchanged: abort, set the event, exit 130 ``cancelled``.

    The marker is the one ``control.stop_session`` stages (its own payload builder),
    so this is the ladder's shape rather than a hand-written dict.
    """
    _redirect_logs_dir(monkeypatch, tmp_path)
    directory = tmp_path / "sessions" / "gates0000001"
    directory.mkdir(parents=True)
    import time as _time

    from local_operator.session.runtime import registry

    registry.write_stop_marker(
        directory,
        {
            "session_id": "gates0000001",
            "pid": os.getpid(),
            "started_at": None,
            "at": _time.time() - 1.0,
            "rung": "sigterm",
            "deliberate": True,
            "killer": {"pid": 1, "argv0": "lop", "command": "lop stop"},
        },
    )
    facts: dict[str, Any] = {}
    session, handler, interrupted = _worker_handler(directory, job_id="gate-job-2", facts=facts)

    handler()

    assert interrupted.is_set(), "a sanctioned SIGTERM no longer ends the worker"
    assert session.aborted == "terminated"
    assert facts["signal"]["sanction"] == "marker"
    status, detail = exec_mode.classify_exit(130, facts)
    assert status == "cancelled" and detail["stop_class"] == "deliberate", detail


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX")
def test_the_discovery_window_keeps_todays_behaviour_and_records_the_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No conversation directory yet means no run key, so the gate cannot ask.

    The contract's own carve-out (design §7 step 4 at ``3ba837e6d9e``): during provider
    discovery a worker has no marker store, so nothing could have sanctioned the run
    and nothing could record a refusal. It keeps today's behaviour — abort, exit 130 —
    and the arrival is recorded with ``sanction: none`` exactly as before, so the
    attempt is evidence rather than silence. CLOSING THIS WINDOW IS A SEPARATE CHANGE:
    it needs a run key the worker holds before its session exists, which makes the job
    ledger a second sanction store.
    """
    _redirect_logs_dir(monkeypatch, tmp_path)
    facts: dict[str, Any] = {}
    session, handler, interrupted = _worker_handler(None, job_id="gate-job-3", facts=facts)

    handler()

    assert interrupted.is_set(), "the discovery window must keep today's exit"
    assert session.aborted == "terminated"
    assert facts["signal"]["sanction"] == "none"
    assert facts["signal"]["action"] == "stop", "the refusal word leaked into discovery"
    assert "refused" not in facts
    rows = [r for r in exec_mode.read_job_records() if r["id"] == "gate-job-3"]
    assert rows and rows[-1]["signal"]["sanction"] == "none", rows[-1:]


# --- the waiters' ledger reader: the appended bytes, and only those ---------


def test_read_job_records_since_reads_only_appended_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The readiness loop's reader: O(new bytes), partial-line tolerant.

    The old shape called ``job_status`` on a 50 ms grid and ``job_status``
    re-parses the WHOLE ledger per call (~682 KB of live history on the
    operator's machine; a bulk resume paid that parse again in every child).
    The delta reader exists so a quiet poll costs ~microseconds and never
    re-parses rows already folded. This pins the four properties the wait
    relies on: the offset advances positionally; an append yields exactly the
    new rows; a PARTIAL trailing line stays pending (a waiter must never see
    a torn row — the writer's ``O_APPEND`` is atomic per row but a reader can
    still catch one mid-write); and a SHRUNK ledger desynchronises nothing —
    the next poll re-reads from zero, because the durable fold always remains
    ``job_status``'s job.
    """
    logs_dir = _redirect_logs_dir(monkeypatch, tmp_path)
    ledger = logs_dir / exec_mode.JOBS_FILE
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"id": "a", "status": "starting"}) + "\n", encoding="utf-8")

    offset, rows = exec_mode.read_job_records_since(ledger, 0)
    assert [r["id"] for r in rows] == ["a"]
    assert offset == ledger.stat().st_size

    # A quiet poll reads nothing new and costs one stat.
    offset2, rows2 = exec_mode.read_job_records_since(ledger, offset)
    assert rows2 == [] and offset2 == offset

    # An append yields exactly the appended row.
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "a", "status": "running"}) + "\n")
    offset3, rows3 = exec_mode.read_job_records_since(ledger, offset2)
    assert [r["status"] for r in rows3] == ["running"]

    # A PARTIAL trailing line is left unconsumed until its newline arrives.
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "a", "status": "succ')
    partial_offset, partial_rows = exec_mode.read_job_records_since(ledger, offset3)
    assert partial_rows == []
    assert partial_offset == offset3
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write('eeded"}\n')
    _offset4, rows4 = exec_mode.read_job_records_since(ledger, partial_offset)
    assert [r["status"] for r in rows4] == ["succeeded"]

    # A SHRUNK ledger answers (0, []) once; the next poll re-reads from zero.
    ledger.write_text(json.dumps({"id": "b", "status": "failed"}) + "\n", encoding="utf-8")
    reset_offset, reset_rows = exec_mode.read_job_records_since(ledger, offset3)
    assert reset_offset == 0 and reset_rows == []
    _offset5, rows5 = exec_mode.read_job_records_since(ledger, reset_offset)
    assert [r["id"] for r in rows5] == ["b"]


def test_read_job_records_since_never_raises_on_a_missing_ledger(tmp_path: Path) -> None:
    """A waiter on a root that has no ledger keeps polling, not crashing."""
    assert exec_mode.read_job_records_since(tmp_path / "nope.jsonl", 0) == (0, [])


def test_the_arrival_row_carries_the_sender_the_capture_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The exec arrival row names the signaller when the capture has one (2026-10-30).

    TWELVE of these rows are what the 2026-10-30 21:57 fleet kill left behind, and
    every one of them said ``sender: unavailable``, which is precisely why the
    sender stayed unnameable. The row is the exec worker's receipt — it has no
    turn journal — so the capture has to reach it through ``signal_receipt`` and
    land in the ledger, not merely in the returned dict.

    The capture is injected through ``siginfo.take`` (the module's public claim)
    rather than by signalling this process: the real-delivery path is covered end
    to end in ``tests/unit/test_siginfo.py``, and a unit test here must not send
    SIGTERM to a pytest worker.
    """
    from local_operator import siginfo

    logs = _redirect_logs_dir(monkeypatch, tmp_path)
    directory = tmp_path / "sessions" / "signalled"
    directory.mkdir(parents=True)

    class _Session:
        session_id = "sender000001"

        class _T:
            # Annotated so a double can carry the real attribute the worker reads;
            # a bare class body infers ``None`` and the assignment is a type error.
            directory: Any = None

        _transcript = _T()
        _transcript.directory = directory

    monkeypatch.setattr(
        siginfo,
        "take",
        lambda number: {"signo": int(number), "pid": 66213, "uid": 501, "code": 0},
    )

    sessions: list[Any] = [_Session()]
    facts: dict[str, Any] = {}
    exec_worker._record_arrival(sessions, "sender-job", facts)

    entry = facts["signal"]
    assert entry["sender"] == {
        "state": "known",
        "reason": "siginfo",
        "pid": 66213,
        "uid": 501,
        "code": 0,
    }, entry["sender"]

    rows = [
        json.loads(line)
        for line in (logs / exec_mode.JOBS_FILE).read_text().splitlines()
        if line.strip()
    ]
    arrival = [row for row in rows if row.get("id") == "sender-job" and "signal" in row]
    assert arrival, rows
    assert arrival[-1]["signal"]["sender"]["pid"] == 66213
