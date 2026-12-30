"""Tools gated on a capability the session gets AFTER it is constructed.

``Session.__init__`` ends with a capability merge, because ``create_tools`` is
createIf-driven and the factory's ToolContext carries none of the fields only a
session owns. That merge runs ONCE, which is exactly long enough to miss the
``ask`` hook: every real host installs it later (the TUI resolves its session in
a worker and calls ``set_ask_handler`` in ``_adopt_session``), so ``ask`` was
built against ``ask_user=None``, returned ``None``, and was advertised to
nobody — while the system prompt told the model to use it. The per-turn
``_build_tool_context`` could not save it: that context decides what a tool RUNS
against, never whether the tool reached the provider's tools array.

So these assert on the array the provider actually receives, not on
``session._tools``, and the last one is derived rather than enumerated: it fails
when a NEW session-gated builder is added to the registry without joining the
merge set, which is the shape of this bug rather than one instance of it.

Asserting on the array alone was not enough, which is why the second half of
this file exists. Reaching the array only makes a tool CALLABLE; the model also
has to be told it exists, and it is told by the system prompt's
"## Available tools" inventory. Those two came from different objects: the
prompt provider closed over the list the factory built, while ``Session``
copied it and every later change REBOUND the copy. Nothing mutated the shared
list, so the prompt described the factory's inventory for the life of the
session and all six capability tools were advertised to a model never told they
existed (0 of 880 rendered inventories across 1056 local transcripts named
``ask``). The tests below therefore bind the prompt TO the array rather than
checking either alone.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.guides import discover_guides, make_guide_resolver
from local_operator.harness.types import (
    AbortSignal,
    AskQuestion,
    ChatRequest,
    CustomMessage,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolContext,
    ToolExecutionEndEvent,
)
from local_operator.prompts_api import TOOL_INVENTORY_HEADING, build_system_blocks
from local_operator.session.session import SESSION_CAPABILITY_TOOLS, Session
from local_operator.session.transcript import Transcript
from local_operator.session_factory import _KnowledgeHooks, _make_system_blocks_provider
from local_operator.skills.discovery import Skill
from local_operator.tools.registry import create_tools

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)

#: The opening of the inventory's deferred-tools line; see
#: ``tools.deferral.render_deferred_tools_line``.
DEFERRED_LINE_PREFIX = "Schema on demand"


class RecordingStream:
    """Records requests and plays any scripted tool calls before answering."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.calls: deque[tuple[str, dict[str, Any]]] = deque()

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)

        async def gen():
            if self.calls:
                name, args = self.calls.popleft()
                yield StreamToolCallDelta(
                    index=0, id=f"c{len(self.requests)}", name=name, argument_delta=json.dumps(args)
                )
                yield StreamEndEvent(stop_reason="toolUse")
                return
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    def advertised(self) -> list[str]:
        return [tool.name for tool in self.requests[-1].tools]

    def described(self) -> list[str]:
        """The tool names the model is EFFECTIVELY told about in the last request.

        Not simply the system blocks. Once the prefix is frozen those blocks
        are re-sent verbatim and later inventories arrive as ``[session-state]``
        records at the history tail, where each supplied section REPLACES the
        earlier snapshot — so the newest inventory the request carries, in
        either place, is what the model reads. Reading only the blocks would
        report a stale answer for exactly the sessions this bug affected;
        reading a session attribute would miss the wire entirely.

        RAISES rather than returning ``[]`` when it cannot find an inventory to
        parse, because ``[]`` is indistinguishable from "the model was told
        about nothing" and every negative assertion in this file would pass on
        it. That is not hypothetical: while ``_system_state_message`` prepended
        a label block 1 already carried, the record opened with the heading
        TWICE, the section scan broke on its own duplicate at line 1, and
        ``assert "ask" not in stream.described()`` in the uninstall test passed
        against an empty list — a guard that could not go red. A parser for a
        guard has to fail loudly on a shape it does not understand.
        """
        request = self.requests[-1]
        sources = list(request.system_blocks or [])
        # Rendered history, so a state record is a plain ``Message`` by the time
        # it reaches here: its custom type is gone and its text is exactly the
        # bytes the provider receives.
        sources += [
            message.text
            for message in request.messages
            if (message.text or "").startswith("[session-state]")
        ]
        latest = [text for text in sources if TOOL_INVENTORY_HEADING in text]
        if not latest:
            raise AssertionError(
                "no request source carries the tool inventory: neither the system "
                "blocks nor any [session-state] record names "
                f"{TOOL_INVENTORY_HEADING!r}"
            )
        source = latest[-1]
        if source.count(TOOL_INVENTORY_HEADING) != 1:
            raise AssertionError(
                f"malformed inventory: {TOOL_INVENTORY_HEADING!r} appears "
                f"{source.count(TOOL_INVENTORY_HEADING)} times in one source, so the "
                f"section cannot be delimited. Source begins: {source[:120]!r}"
            )
        section = source.split(TOOL_INVENTORY_HEADING, 1)[1]
        names: list[str] = []
        for line in section.splitlines():
            if line.startswith("## "):  # the next section of a multi-part delta
                break
            if line.startswith("- "):
                names.append(line[2:].split(":", 1)[0])
            elif line.startswith(DEFERRED_LINE_PREFIX):
                # A DEFERRED tool is described on the inventory's one "schema on
                # demand" line (``tools/deferral.py``) rather than as a bullet:
                # ``name (purpose), name (purpose).`` after the colon.
                listing = line.split(": ", 1)[1].rstrip(".")
                names += [entry.split(" (", 1)[0] for entry in listing.split(", ")]
        if not names:
            raise AssertionError(
                f"inventory section parsed to no tool names. Section begins: {section[:120]!r}"
            )
        return names


def make_session(
    tmp_path, stream: RecordingStream, *, has_ui: bool = True, **kwargs: Any
) -> Session:
    """A session in the shape a rich front end builds it, unless told otherwise.

    ``has_ui`` is a keyword with a default rather than a hard-coded argument
    because it is NOT what gates ``ask`` — the hook is (see ``build_ask_tool``)
    — and the detached runtime that every interactive ``lop`` session goes
    through builds with the flag OFF. A helper that could only produce
    ``has_ui=True`` could not express that shape, which is how #868 went
    unnoticed by this file.
    """
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        has_ui=has_ui,
        **kwargs,
    )


async def answer_nothing(questions: list[AskQuestion]) -> dict[str, list[str]] | None:
    """A host hook that exists: the tool gates on its presence, not its answer."""
    return None


async def allow_all(tool_name: str, description: str) -> bool:
    """A host approval gate that exists: Team Integrations gates on its PRESENCE
    (an interactive host has one; an unattended resume worker does not)."""
    return True


def make_prompt_session(tmp_path, stream: RecordingStream, **kwargs: Any) -> Session:
    """A session whose prompt is REAL, wired exactly as the shipped hosts wire it.

    ``make_session`` above returns a fixed one-block prompt, which is fine for
    array assertions and useless here. Both production providers
    (``session_factory._make_system_blocks_provider`` and
    ``subagent``'s) close over the tool list they were built with and hand the
    SAME list to ``Session`` — so this closure reproduces the shipped wiring
    including the bug it used to carry. ``append_only_state`` marks it as
    opting into the persisted-prefix protocol, as the real ones do.
    """
    tools: list[Any] = []

    def provider(model_label: str = "") -> list[str]:
        return build_system_blocks(tools, "", "", "2026-09-07")

    setattr(provider, "append_only_state", True)
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=provider,
        has_ui=True,
        **kwargs,
    )


@asynccontextmanager
async def local_owner_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: RecordingStream, **kwargs: Any
) -> AsyncIterator[Session]:
    """Use the owner host's real capability merge, routing, and tool resolver."""
    root = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    directory = root / "sessions" / "f00d01cab1"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    guides: dict[str, Skill] = {guide.name: guide for guide in discover_guides()}
    hooks = _KnowledgeHooks(guides_by_name=guides)
    tools = create_tools(ToolContext(), enabled=["read"])
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=transcript,
        system_blocks_provider=_make_system_blocks_provider(tools, transcript, hooks),
        skill_resolver=make_guide_resolver(guides),
        cwd=str(tmp_path),
        has_ui=True,
        owner_prompt_consent=True,
        local_plugin_setup_host=True,
        **kwargs,
    )
    try:
        session.set_knowledge_hooks(hooks)
        yield session
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_ask_handler_installed_after_construction_is_advertised(tmp_path) -> None:
    """The blocker: `ask` reached no model in any real host.

    The handler arrives after ``__init__``, so a merge that only runs there
    leaves the tool out of every request for the life of the session.
    """
    stream = RecordingStream()
    session = make_session(tmp_path, stream)

    await session.prompt("before the front end wires itself up")
    assert "ask" not in stream.advertised()

    session.set_ask_handler(answer_nothing)
    await session.prompt("and now?")

    assert "ask" in stream.advertised()
    # The rescue is additive: nothing the session already advertised moved out.
    assert {"task", "wait", "jobs", "wake", "hub"} <= set(stream.advertised())
    await session.dispose()


@pytest.mark.asyncio
async def test_the_detached_runtimes_session_shape_still_advertises_ask(tmp_path) -> None:
    """#868: the DEFAULT ``lop`` path built a session that could answer and was
    still refused the tool.

    ``spawn_owned_session`` constructs with ``has_ui=False`` — correctly, since
    that flag means "this host drives a rich frontend state store", not "a human
    is present" — and then installs a real ask gate
    (``ServingSessionHandle._install_gates``). A human sits at the terminal (or
    reaches it over the control socket) and can answer, but the old second
    clause in ``build_ask_tool`` vetoed the tool on the flag, so ``ask`` reached
    no model on the path every interactive session has taken since 0.45.0.

    This reproduces that wiring rather than the builder in isolation, because
    the builder's unit test passed throughout: the defect only appears once the
    two halves are assembled the way the shipped runtime assembles them.
    """
    stream = RecordingStream()
    session = make_session(tmp_path, stream, has_ui=False)
    session.set_ask_handler(answer_nothing)

    await session.prompt("hi")

    assert "ask" in stream.advertised(), (
        "a runtime that CAN mount a question does not advertise `ask`; "
        f"got {stream.advertised()}"
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_a_session_with_no_ask_handler_never_advertises_it(tmp_path) -> None:
    """The other half of the gate, and the reason it is a gate: a server, exec
    mode or a subagent has nobody at a keyboard, so a question it could only
    block on must not be offered."""
    stream = RecordingStream()
    session = make_session(tmp_path, stream)

    await session.prompt("hello")

    assert "ask" not in stream.advertised()
    await session.dispose()


@pytest.mark.asyncio
async def test_uninstalling_the_handler_takes_ask_back_off_the_inventory(tmp_path) -> None:
    """A host that hands the terminal back can no longer answer, and a tool
    advertised with no hook behind it can only fail when the model calls it."""
    stream = RecordingStream()
    session = make_session(tmp_path, stream)
    session.set_ask_handler(answer_nothing)
    await session.prompt("with a picker")
    assert "ask" in stream.advertised()

    session.set_ask_handler(None)
    await session.prompt("without one")

    assert "ask" not in stream.advertised()
    await session.dispose()


@pytest.mark.asyncio
async def test_installing_ask_does_not_resurrect_a_pruned_capability(tmp_path) -> None:
    """``_build_child_session`` prunes ``wake`` from a subagent's inventory (a
    child ends after one prompt, so a wake armed there is silently lost). The
    late merge re-runs builders, so it is scoped to the one capability that
    arrived — otherwise installing a question surface would quietly hand a
    pruned tool back."""
    stream = RecordingStream()
    session = make_session(tmp_path, stream)
    session.refresh_tools([tool for tool in session._tools if tool.name != "wake"])

    session.set_ask_handler(answer_nothing)
    await session.prompt("go")

    advertised = stream.advertised()
    assert "ask" in advertised
    assert "wake" not in advertised
    await session.dispose()


class _FakeCredential:
    def __init__(self, credential_type: str) -> None:
        self.credential_type = credential_type


def _sign_in_to_radient(monkeypatch: pytest.MonkeyPatch, rows: int = 1) -> None:
    """Back the REAL ``_gate_bridge_login`` with ``rows`` Radient OAuth rows.

    Patches the auth store the gate reads, not the gate, so the pin rule
    (exactly one row) is still evaluated by production code.
    """
    from local_operator.providers import auth_store

    class _Store:
        def list_credentials(self, provider: str) -> list[_FakeCredential]:
            assert provider == "radient"
            return [_FakeCredential("oauth") for _ in range(rows)]

    monkeypatch.setattr(auth_store, "shared_auth_store", lambda *a, **k: _Store())


def _sign_in_to_places(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the ``places`` sign-in probe the builder reads.

    ``build_places_tool`` checks ``places_radient_available`` (a persisted
    Radient login on disk or ``RADIENT_API_KEY``) — NOT the ``shared_auth_store``
    fake ``_sign_in_to_radient`` installs — and then its B1 guard: a context that
    names a session_id with no broker/provider is refused. Stubbing only the
    presence probe lets both contexts reach that guard, which is the half that
    differs: the warm factory context has no provider (tool absent) while the
    live session's per-turn context carries ``places_broker_provider`` (tool
    present, deferred).
    """
    from local_operator.places import tool as places_tool

    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    monkeypatch.setattr(places_tool, "places_radient_available", lambda *a, **k: True)


def _inventory_names(session: Session) -> list[str]:
    return [tool.name for tool in session._tools]


@pytest.mark.asyncio
async def test_an_ask_handler_installed_after_construction_mounts_integrations(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Team Integrations never reached a live session.

    ``build_integrations_tool`` needs ``ask_user`` AND the consent seam, and the
    constructor's one-time merge runs before any front end installs the hook, so
    it built against ``ask_user=None``. ``set_ask_handler`` re-ran only
    ``ask``/``ask_withdraw``. Goes through the REAL ``set_ask_handler`` — the
    earlier stub-context QA bound both fields by hand and so could not see it.
    """
    _sign_in_to_radient(monkeypatch)
    stream = RecordingStream()
    session = make_prompt_session(tmp_path, stream, request_approval=allow_all)
    assert "integrations" not in _inventory_names(session)

    session.set_ask_handler(answer_nothing)

    assert "integrations" in _inventory_names(session)
    assert {"ask", "ask_withdraw"} <= set(_inventory_names(session))
    # DEFERRED: described on the one "schema on demand" line, off the array
    # until read — and the read the model is told to make must resolve.
    await session.prompt("hi")
    assert "integrations" in stream.described()
    assert "integrations" not in stream.advertised()
    doc = session._skill_resolver("tool://integrations")
    assert doc and "integrations" in doc.lower()
    await session.dispose()


@pytest.mark.asyncio
async def test_integrations_stays_off_without_a_handler(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sign_in_to_radient(monkeypatch)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all)

    session.set_ask_handler(None)

    assert "integrations" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [0, 2])
async def test_integrations_stays_off_unless_exactly_one_radient_oauth_row(
    tmp_path, monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    """No login -> nothing to provision with; two -> the bridge client's pin
    rule cannot choose one, so the gate fails closed. ``ask`` still mounts, so
    this is the integrations gate and not a broken install."""
    _sign_in_to_radient(monkeypatch, rows=rows)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all)

    session.set_ask_handler(answer_nothing)

    assert "ask" in _inventory_names(session)
    assert "integrations" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
async def test_integrations_stays_off_for_a_delegated_child(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC §8.1 R4 / S-83: a child (or a channel post that reached one) must
    never reach an integration admin operation. The consent seam is None for a
    child, and the rescue must not route around that."""
    _sign_in_to_radient(monkeypatch)
    session = make_session(
        tmp_path,
        RecordingStream(),
        parent_session_id="parent-session",
        request_approval=allow_all,
    )

    session.set_ask_handler(answer_nothing)

    assert session._integration_consent_seam() is None
    assert "integrations" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
async def test_integrations_stays_off_on_the_blocking_ask_arm(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``LOP_ASK_NONBLOCKING=0``: no queue, so no consent seam, so no tool —
    while ``ask`` itself still mounts on its blocking path."""
    from local_operator.asks import policy

    _sign_in_to_radient(monkeypatch)
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all)

    session.set_ask_handler(answer_nothing)

    assert "ask" in _inventory_names(session)
    assert "integrations" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
async def test_uninstalling_the_handler_takes_integrations_off_with_ask(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sign_in_to_radient(monkeypatch)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all)
    session.set_ask_handler(answer_nothing)
    assert "integrations" in _inventory_names(session)

    session.set_ask_handler(None)

    names = _inventory_names(session)
    assert not {"ask", "ask_withdraw", "integrations"} & set(names)
    await session.dispose()


@pytest.mark.asyncio
async def test_integrations_rescue_does_not_resurrect_other_pruned_tools(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Widening the rescue set must stay a SUBSET of the merge set."""
    _sign_in_to_radient(monkeypatch)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all)
    session.refresh_tools([tool for tool in session._tools if tool.name != "wake"])

    session.set_ask_handler(answer_nothing)

    assert "integrations" in _inventory_names(session)
    assert "wake" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
async def test_integrations_stays_off_on_an_unattended_host_with_no_approval_gate(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-1: a resume worker / agent-started workstream installs
    ``_unanswerable_ask`` and NO approval gate. ``revoke``/``draft_app``/
    ``status``/``list`` never use the consent seam, and with no gate the loop
    skips the write-tier card, so the tool would run them with no person. The
    handler is the REAL one serving installs, through the real
    ``set_ask_handler``; ``ask`` still mounts (its queue is the point of that
    arm), so this is the integrations gate and not a broken install."""
    from local_operator.session.runtime.serving import _unanswerable_ask

    _sign_in_to_radient(monkeypatch)
    session = make_session(tmp_path, RecordingStream())  # no request_approval

    session.set_ask_handler(_unanswerable_ask)

    assert session._integration_consent_seam() is None
    assert "ask" in _inventory_names(session)
    assert "integrations" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("yolo", [False, True])
async def test_integrations_mounts_on_an_interactive_host_with_an_approval_gate(
    tmp_path, monkeypatch: pytest.MonkeyPatch, yolo: bool
) -> None:
    """The positive twin of the S-1 test, same sign-in and same handler path.
    ``--yolo`` is applied where the loop is handed the gate (the Session keeps
    it), so an interactive yolo session still gets the tool — the S-1 condition
    must not turn the flag into a feature kill switch."""
    _sign_in_to_radient(monkeypatch)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all, yolo=yolo)

    session.set_ask_handler(answer_nothing)

    assert session._integration_consent_seam() is not None
    assert "integrations" in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
async def test_integrations_stays_off_for_a_child_resumed_by_id(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2: a child reopened by id has no constructor parent, but ``origin.json``
    still records who delegated it (the divergence judge recovers it the same
    way). It must stay a child here too — RFC §8.1 R4 / S-83. The control
    session, identical but for the marker, DOES mount the tool, so the absence
    is the marker's doing and not a missing fixture."""
    import json

    _sign_in_to_radient(monkeypatch)
    control = make_session(tmp_path / "control", RecordingStream(), request_approval=allow_all)
    control.set_ask_handler(answer_nothing)
    assert "integrations" in _inventory_names(control)
    await control.dispose()

    child_dir = tmp_path / "child" / "sess"
    child_dir.mkdir(parents=True)
    (child_dir / "origin.json").write_text(
        json.dumps({"origin": "subagent", "parent": "parent-session"}), encoding="utf-8"
    )
    child = make_session(tmp_path / "child", RecordingStream(), request_approval=allow_all)
    assert child._parent_session_id == ""  # the premise: no live parent handle

    child.set_ask_handler(answer_nothing)

    assert child._integration_consent_seam() is None
    assert "integrations" not in _inventory_names(child)
    await child.dispose()


@pytest.mark.asyncio
async def test_the_moderation_eval_agent_is_never_offered_integrations(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-4: ``AgentLeg`` installs its ``RecordingAskSurface`` through the real
    ``set_ask_handler`` on an SDK session whose ``ApprovalPolicy.auto()`` gate is
    a real, non-None approver — so the S-1 condition alone does not keep the tool
    out of it. With one Radient row on the machine the model would hold an app
    revoker inside a harness that measures only the Team Bridge, and the measured
    inventory would differ per machine. The leg removes it by name."""
    from local_operator.evaluation.team_bridge_moderation.agent import (
        AgentLeg,
        RecordingAskSurface,
    )

    _sign_in_to_radient(monkeypatch)
    session = make_session(tmp_path, RecordingStream(), request_approval=allow_all)
    leg = AgentLeg.__new__(AgentLeg)  # only the two attributes the method reads
    leg.ask = RecordingAskSurface()
    leg.ask_surface = "missing"

    leg._install_ask_surface(session)

    assert leg.ask_surface == "installed"
    assert "ask" in _inventory_names(session)
    assert "integrations" not in _inventory_names(session)
    await session.dispose()


@pytest.mark.asyncio
async def test_every_session_gated_tool_is_in_the_merge_set(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drift guard. A builder gated on a field only a session can fill is
    invisible unless the merge names it, and the failure is silent: the tool
    simply never appears in any request. Derived from the two contexts rather
    than listed, so a NEW session-gated tool fails here instead of shipping
    unadvertised. The video pair carries a SECOND gate (a provider credential)
    a bare CI host cannot satisfy, so the probe is stubbed reachable: the pair
    must then diff session-side only (``jobs`` exists there and not in the
    factory's warm context), which is exactly what the equality asserts."""
    from local_operator.tools import video_tool

    monkeypatch.setattr(video_tool, "video_provider_reachable", lambda *a, **k: True)
    # The music tools also require a persisted Radient login, which a bare
    # CI host never holds. Stub only that presence probe, not the builders.
    from local_operator.tools import music_tool

    monkeypatch.setattr(music_tool, "radient_available", lambda *a, **k: True)
    # ``integrations`` carries a second gate too (a stored Radient OAuth row).
    _sign_in_to_radient(monkeypatch)
    # ``places`` carries a second gate too (the persisted Radient login read by
    # ``places_radient_available``, which the OAuth-row fake above does not
    # satisfy). Stub only that presence probe: the warm factory still drops
    # ``places`` (its context names a session_id with no broker — B1) while the
    # live session's context carries ``places_broker_provider``, so the diff is
    # exactly the merge-set entry the derived assertion below pins.
    _sign_in_to_places(monkeypatch)

    stream = RecordingStream()
    # A generic session can't exercise the owner-only plugins createIf. Use a
    # local owner host so it contributes to the derived diff like every other tool.
    async with local_owner_session(
        tmp_path, monkeypatch, stream, request_approval=allow_all
    ) as session:
        session.set_ask_handler(answer_nothing)

        # The warm factory has both roots, so ``skill`` and ``code_requests``
        # are factory-built. What it lacks are the live capability hooks.
        warm_context = ToolContext(
            cwd=str(tmp_path),
            session_id=session.session_id,
            session_dir=str(session.transcript.directory),
            has_ui=True,
            memory_config_dir=str(tmp_path / "config"),
        )
        factory_side = {tool.name for tool in create_tools(warm_context)}
        session_side = {tool.name for tool in create_tools(session._build_tool_context())}

        assert session_side - factory_side == set(SESSION_CAPABILITY_TOOLS)


def test_the_merge_set_names_only_real_tools() -> None:
    """A typo in the tuple is silent: ``create_tools`` skips unknown names, so
    the tool it was meant to rescue stays missing."""
    from local_operator.tools.registry import TOOL_BUILDERS

    assert set(SESSION_CAPABILITY_TOOLS) <= set(TOOL_BUILDERS)


@pytest.mark.asyncio
async def test_no_reply_reaches_a_session_the_constructor_itself_built(tmp_path) -> None:
    """The round-1 blocker's regression pin (B1/Q1).

    ``no_reply`` is createIf-gated on ``ToolContext.quiet_end`` — a field only
    the session's own per-turn context carries — so the constructor's
    capability merge is the mechanism that must mount it. The gate is invisible
    when a test hand-splices the inventory: every test of that slice did, and
    the one shape a real ``lop`` builds never held the tool (QA measured a live
    ``create_session`` inventory without it, so the feature did nothing live).
    No manual ``refresh_tools`` here, on purpose.
    """
    stream = RecordingStream()
    session = make_session(tmp_path, stream)
    try:
        assert "no_reply" in {tool.name for tool in session._tools}
        # The door must be bound too, or the mounted tool could only refuse.
        assert callable(session._build_tool_context().quiet_end)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_late_installed_ask_is_described_in_the_prompt_not_just_advertised(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The blocker, and the half the array tests could not see.

    ``ask`` reached the tools array as soon as the handler was installed, so
    every assertion in the first half of this file passed while the prompt went
    on describing the factory's empty inventory. The model was offered a schema
    it was never told about, and the field evidence is unambiguous: 104 ask
    calls in 1056 local transcripts, 0 of 880 rendered inventories naming it.
    """
    from local_operator.tools import video_tool

    # The video pair is credential-gated as well as session-gated; satisfy the
    # credential so it is IN the merge set's contribution this test asserts on
    # (a bare CI host has no provider key and the pair never appears).
    monkeypatch.setattr(video_tool, "video_provider_reachable", lambda *a, **k: True)
    # The music tools also require a persisted Radient login, which a bare
    # CI host never holds. Stub only that presence probe, not the builders.
    from local_operator.tools import music_tool

    monkeypatch.setattr(music_tool, "radient_available", lambda *a, **k: True)
    # ``integrations`` needs a stored Radient OAuth row as well as the hook.
    _sign_in_to_radient(monkeypatch)
    # ``places`` needs the persisted Radient login probe: with it the tool joins
    # the deferred set the assertions below partition, instead of leaving
    # ``eager`` naming a tool this signed-in session really does hold.
    _sign_in_to_places(monkeypatch)

    stream = RecordingStream()
    async with local_owner_session(
        tmp_path, monkeypatch, stream, request_approval=allow_all
    ) as session:
        session.set_ask_handler(answer_nothing)
        await session.prompt("go")

        described = set(stream.described())
        advertised = set(stream.advertised())
        deferred = session.deferred_tool_names()
        eager = set(SESSION_CAPABILITY_TOOLS) - deferred
        assert "ask" in described
        assert eager <= advertised & described
        # Deferrable capabilities still get the compact inventory entry, not an
        # eager schema. Use this session's partition so a host pin isn't exempt.
        assert deferred <= described - advertised


@pytest.mark.asyncio
@pytest.mark.parametrize("signed_in,excluded", [(True, False), (False, False), (True, True)])
async def test_music_reference_discovery_and_host_gate_on_the_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signed_in: bool, excluded: bool
) -> None:
    """The warm factory cannot build the upload tool; only the live merge can.

    No gate isn't Auto. Exercise discovery, then a real SDK policy change at
    the base gate, through the same turn loop that dispatches paid uploads.
    """
    from unittest.mock import AsyncMock

    from local_operator.tools import music_tool

    # Synthetic calls must not start the process-wide analytics writer.
    monkeypatch.setattr("local_operator.analytics.record_tool_call", lambda *_: None)
    monkeypatch.setattr("local_operator.analytics.enqueue_channel_record", lambda *_: None)
    monkeypatch.setattr(music_tool, "radient_available", lambda *_: signed_in)
    request = AsyncMock()
    monkeypatch.setattr(music_tool.MusicClient, "request", request)
    name = "upload_music_reference"
    enabled = ("read", "generate_music") if excluded else ("read", "generate_music", name)
    transcript = Transcript(tmp_path / "sessions" / "f00d01cab1")
    warm = ToolContext(cwd=str(tmp_path), session_dir=str(transcript.directory))
    tools = create_tools(warm, enabled=enabled)
    assert [tool.name for tool in tools] == ["read"]
    hooks = _KnowledgeHooks()
    stream = RecordingStream()
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        construction_tools=frozenset(enabled),
        transcript=transcript,
        system_blocks_provider=_make_system_blocks_provider(tools, transcript, hooks),
        cwd=str(tmp_path),
    )
    try:
        session.set_knowledge_hooks(hooks)
        await session.prompt("Which music tools are available?")
        available = signed_in and not excluded
        assert ("generate_music" in stream.described()) is signed_in
        assert (name in stream.described()) is available
        assert (name in {row.name for row in hooks.tool_roster}) is available
        assert name not in stream.advertised()

        stream.calls.append(("read", {"path": f"tool://{name}"}))
        await session.prompt("Read the reference tool's schema.")
        read = stream.requests[-1].messages[-1]
        assert read.role == "tool"
        assert name not in stream.advertised()  # frozen until the next turn
        if not available:
            assert "Unknown tool" in read.text
            return
        assert "`reference_id`" in read.text and "NEXT TURN" in read.text

        stream.calls.append((name, {"path": "owned.wav"}))
        await session.prompt("Use my reference clip.")
        (schema,) = (tool for tool in stream.requests[-1].tools if tool.name == name)
        assert "reference_id" in schema.parameters["properties"]
        result = stream.requests[-1].messages[-1]
        assert result.role == "tool" and "music_upload_approval_unavailable" in result.text
        request.assert_not_called()

        from local_operator import sdk
        from local_operator.harness.approval import MUSIC_UPLOAD_GATE
        from tests.unit.tools.test_music_reference import PRICING, REF, VERSION, clip

        path = tmp_path / "owned.wav"
        path.write_bytes(clip(10001))
        model = dict(
            enabled=True,
            id="radient/music",
            operations={"upload_reference": True},
            upload_pricing=PRICING,
        )
        receipt = dict(
            reference_id=REF,
            status="ready",
            duration_ms=10001,
            settled=True,
            revoked=False,
            cost=dict(v=1, basis="billed", amount_usd=0.025003, price_version=VERSION),
        )
        request.side_effect = [{"models": [model]}, receipt, receipt, {"models": [model]}]
        sdk._install_approval_policy(session, sdk.ApprovalPolicy.auto())
        stream.calls.append((name, {"path": str(path)}))
        await session.prompt("Upload this original recording of mine as the reference.")
        bought = stream.requests[-1].messages[-1].text
        assert REF in bought and "$0.025003 billed" in bought

        decline = AsyncMock(return_value=False)
        sdk._install_approval_policy(session, sdk.ApprovalPolicy.callback(decline))
        stream.calls.append((name, {"action": "status", "reference_id": REF}))
        await session.prompt("Check its status.")
        assert REF in stream.requests[-1].messages[-1].text
        decline.assert_not_called()
        stream.calls.append((name, {"path": str(path)}))
        await session.prompt("Upload the recording again.")
        assert "music_upload_declined" in stream.requests[-1].messages[-1].text
        decline.assert_awaited_once()
        review = decline.await_args
        assert review is not None
        assert review.args[0] == MUSIC_UPLOAD_GATE
        assert "$0.025003" in review.args[1]
        assert [c.args[0] for c in request.await_args_list] == [
            "models",
            "upload",
            "reference",
            "models",
        ]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_owner_plugin_setup_is_discoverable_and_callable_before_schema_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = RecordingStream()
    results: list[ToolExecutionEndEvent] = []

    def record(event: Any) -> None:
        if isinstance(event, ToolExecutionEndEvent):
            results.append(event)

    def recommends_setup(request: ChatRequest) -> bool:
        sources = list(request.system_blocks or [])
        sources.extend(
            message.text
            for message in request.messages
            if (message.text or "").startswith("[session-state]")
        )
        # The compact inventory entry also mentions guide://plugins; only the
        # standalone recommendation line is evidence that the classifier fired.
        return any("- guide://plugins" in text.splitlines() for text in sources)

    async with local_owner_session(tmp_path, monkeypatch, stream) as session:
        session.subscribe(record)
        await session.prompt("Summarize my Gmail inbox", input_surface="desktop")
        assert "plugins" in session.deferred_tool_names()
        assert "plugins" in stream.described()
        assert "plugins" not in stream.advertised()
        assert not recommends_setup(stream.requests[-1])

        first = len(stream.requests)
        stream.calls.extend([("read", {"path": "tool://plugins"}), ("plugins", {"op": "list"})])
        await session.prompt("Connect my Gmail", input_surface="desktop")

        setup_requests = stream.requests[first:]
        assert recommends_setup(setup_requests[0])
        assert all("plugins" not in {tool.name for tool in req.tools} for req in setup_requests)
        read, listed = [event.result for event in results]
        assert read.tool_name == "read" and not read.is_error
        assert "- `op` (" in read.text and "NEXT TURN" in read.text
        assert listed.tool_name == "plugins" and not listed.is_error
        assert listed.details is not None and listed.details["state"] == "listed"

        # Discovery resolves the tool in this turn; the wire latch publishes its
        # schema at the next turn boundary, not in the middle of a cached prefix.
        await session.prompt("Continue", input_surface="desktop")
        assert "plugins" in stream.advertised()


@pytest.mark.asyncio
async def test_no_advertised_tool_is_ever_missing_from_the_prompt_inventory(tmp_path) -> None:
    """The invariant, derived rather than enumerated — at the TURN BOUNDARY.

    This is the guard that matters: it does not name ``ask``, so it fails for
    ANY tool that reaches the provider without reaching the prompt — the next
    session-gated capability, an MCP tool spliced in mid-session, a role's
    rebuilt inventory. One instance of this bug was fixed before; asserting on
    the array alone let the same class ship again.

    SCOPED, since the tools array's one-publish latch (``Session._wire_tools``):
    this test installs its capability BETWEEN turns, so what it checks is the
    turn-boundary invariant — asking whether the tool list a turn STARTS with
    describes the tool list it sends. A mid-turn enable deliberately breaks the
    stricter reading until the next turn: the inventory and its delta name the
    tool while the array a running turn sends cannot carry it. That window is
    pinned in ``test_session_factory.py`` (the mid-turn grow and removal guards),
    not here, and a reader should not cite this test for the in-turn case.
    """
    stream = RecordingStream()
    session = make_prompt_session(tmp_path, stream)
    session.set_ask_handler(answer_nothing)

    await session.prompt("go")

    described = set(stream.described())
    advertised = {tool.name for tool in stream.requests[-1].tools if not tool.hidden}
    assert advertised - described == set()
    # And the converse: nothing is promised that the request cannot serve. A
    # DEFERRED tool (``tools/deferral.py``) is the one sanctioned gap: it is
    # described on the inventory's "schema on demand" line and absent from the
    # array, and it IS servable — resolution reads the inventory, not the
    # array — so the gap must be exactly the deferred set and nothing else.
    unserved = described - {tool.name for tool in stream.requests[-1].tools}
    assert unserved <= session.deferred_tool_names()
    assert unserved <= {tool.name for tool in session._tools}
    await session.dispose()


@pytest.mark.asyncio
async def test_uninstalling_the_handler_takes_ask_out_of_the_prompt_too(tmp_path) -> None:
    """A host that hands the terminal back stops offering ``ask`` in the array;
    the prompt has to stop naming it in the same turn, or the model is told to
    use a tool the request no longer carries.

    The negative is pinned against the inventory this turn ACTUALLY carries,
    not against ``"ask" not in []``. This turn's inventory reaches the model as
    a ``[session-state]`` record rather than in the frozen blocks, so a parser
    that silently failed on that record would make the assertion below vacuous
    — which it was, until ``_system_state_message`` stopped doubling the
    heading. Asserting the surviving capabilities are still described is what
    proves the parser read the delta rather than nothing.
    """
    stream = RecordingStream()
    session = make_prompt_session(tmp_path, stream)
    session.set_ask_handler(answer_nothing)
    await session.prompt("with a picker")
    assert "ask" in stream.described()

    session.set_ask_handler(None)
    await session.prompt("without one")

    described = stream.described()
    # The delta was read: everything the session still advertises is named, so
    # ``ask``'s absence below is a fact about the inventory rather than about a
    # parser that found none.
    assert {"task", "wait", "jobs", "wake", "hub"} <= set(described)
    # The equality spans both halves of a deferral-era inventory: the request
    # carries the non-deferred schemas (hidden entries excepted), while the
    # session's DEFERRED tools are NAMED on the inventory's schema-on-demand
    # line with their schemas withheld from the array (``no_reply`` is such a
    # tool — tools/deferral.py). Comparing against the array alone went red the
    # moment a deferred tool joined the merge set, which is exactly what this
    # assertion should have predicted.
    advertised = {tool.name for tool in stream.requests[-1].tools if not tool.hidden}
    assert set(described) == advertised | set(session.deferred_tool_names())
    assert "ask" not in described
    assert "ask" not in stream.advertised()
    await session.dispose()


@pytest.mark.asyncio
async def test_a_changed_inventory_rides_a_state_delta_and_keeps_block_zero(tmp_path) -> None:
    """The cache contract: fixing the inventory must not re-anchor the prefix.

    Block 0 is the byte-stable cached head and blocks 1+ ride ``[session-state]``
    deltas (``Session._prepare_system_blocks``). The inventory is block 1, so a
    capability arriving mid-session is journalled the way a changed goal or
    environment is. Re-rendering it into the head instead would invalidate the
    whole provider prefix on the first turn after the front end wires itself
    up — i.e. on essentially every real session.
    """
    stream = RecordingStream()
    session = make_prompt_session(tmp_path, stream)
    await session.prompt("before the front end wires itself up")
    first_blocks = list(stream.requests[0].system_blocks or [])
    assert "ask" not in stream.described()

    session.set_ask_handler(answer_nothing)
    await session.prompt("and now?")

    # The head is untouched, and the persisted prefix is re-sent verbatim.
    assert (stream.requests[-1].system_blocks or [])[:1] == first_blocks[:1]
    assert list(stream.requests[-1].system_blocks or []) == first_blocks
    # The change reached the model as a journalled state record instead.
    updates = [
        message
        for message in session._context.messages
        if isinstance(message, CustomMessage) and message.custom_type == "session_state"
    ]
    assert len(updates) == 1
    # Names only: the inventory deliberately carries no descriptions (schemas
    # ride the tools array), so match the whole line rather than a prefix.
    # The record now carries only the changed ``tools`` section, so the
    # capability notes no longer follow the list: the matched line can be
    # the record's last one, with no trailing newline to anchor on.
    assert any(line == "- ask" for line in str(updates[-1].details["text"]).splitlines())
    await session.dispose()


@pytest.mark.asyncio
async def test_the_state_delta_names_its_section_exactly_once(tmp_path) -> None:
    """The inventory delta is the fix's delivery mechanism, so its shape ships.

    ``_system_state_message`` labels each changed block, but block 1 is
    rendered by ``render_tool_inventory_block`` and already opens with that
    heading — so prepending unconditionally put ``## Available tools`` on the
    wire twice, back to back, on the one turn every real session emits this
    record. Latent on ``main`` (the inventory never changed mid-session, so the
    delta was never emitted) and reachable here.

    The other labelled sections are asserted alongside it, because the naive
    fix — stripping the label whenever one is configured — silently unlabels
    blocks 2 and 3, whose content carries no heading of its own.
    """
    stream = RecordingStream()
    session = make_prompt_session(tmp_path, stream)
    await session.prompt("before the front end wires itself up")

    session.set_ask_handler(answer_nothing)
    await session.prompt("and now?")

    updates = [
        message
        for message in session._context.messages
        if isinstance(message, CustomMessage) and message.custom_type == "session_state"
    ]
    assert len(updates) == 1
    text = str(updates[-1].details["text"])
    assert text.count(TOOL_INVENTORY_HEADING) == 1
    assert text.startswith(f"[session-state]\n{TOOL_INVENTORY_HEADING}\n")
    # And the section is still delimited, i.e. the guard's parser can read it.
    assert "ask" in stream.described()
    await session.dispose()


@pytest.mark.asyncio
async def test_a_labelled_state_section_without_its_own_heading_keeps_the_label(
    tmp_path,
) -> None:
    """The asymmetry the fix above must preserve.

    Blocks 2 and 3 (environment, knowledge) are plain content: without the
    prepended label the model receives anonymous prose it cannot attribute to a
    section. Only block 1 renders its own heading, so only block 1 skips it.
    """
    changes = {
        "1": f"{TOOL_INVENTORY_HEADING}\n\n- bash",
        "2": "Today is 2026-09-07.",
        "3": "goal: ship it",
    }
    text = str(Session._system_state_message(changes).details["text"])

    assert text.count(TOOL_INVENTORY_HEADING) == 1
    assert "## Environment\nToday is 2026-09-07." in text
    assert "## Knowledge and session state\ngoal: ship it" in text


@pytest.mark.asyncio
async def test_the_advisor_sends_the_turns_prefix_not_a_reconciled_one(tmp_path) -> None:
    """The compaction advisor must stay APPEND-ONLY on the turn's prefix.

    ``advise_compaction``'s own docstring records the measurement: adding one
    block there scored 0%% cache hit and a full ``cache_write=14590``. Changing
    block 1's CONTENT is worse than appending — it diverges at position 1, so
    everything from there on misses. Re-rendering the live inventory into the
    advisor's blocks did exactly that from the moment a tool was installed
    after the prefix froze, which is every real TUI session.

    The current inventory still has to reach the advisor; it rides the
    appended ``[session-state]`` record, the same way the aside carries it.
    """
    stream = RecordingStream()
    session = make_prompt_session(tmp_path, stream)
    await session.prompt("before the front end wires itself up")

    # After the freeze, as ``_adopt_session`` does it.
    session.set_ask_handler(answer_nothing)
    await session.prompt("and now?")
    turn_blocks = list(stream.requests[-1].system_blocks or [])

    await session.advise_compaction([])
    advisor = [request for request in stream.requests if request.purpose == "compaction_advisor"][
        -1
    ]

    assert list(advisor.system_blocks or []) == turn_blocks
    # Append-only, not merely equal: the inventory the advisor reads is current
    # because the record at the tail carries it, not because block 1 was
    # rewritten. Whole-line match — ``- task`` contains the substring ``ask``.
    assert "\n- ask\n" not in turn_blocks[1]
    tail = [
        message
        for message in advisor.messages
        if (message.text or "").startswith("[session-state]")
    ]
    # Whole-line match — ``- task`` contains the substring ``ask``, and the
    # section delta ships only the changed ``tools`` piece, so the matched line
    # can be the record's last (no trailing newline to anchor on).
    assert tail and any(line == "- ask" for line in (tail[-1].text or "").splitlines())
    assert "ask" in {tool.name for tool in advisor.tools}
    await session.dispose()


@pytest.mark.asyncio
async def test_places_reaches_a_signed_in_session_as_a_deferred_tool(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 regression: ``places`` was silently absent from every normal session.

    The warm factory's ``ToolContext`` names a ``session_id`` with no
    ``places_broker_provider``, so ``build_places_tool``'s B1 guard refused it
    there and ``Session._tools`` was seeded from that inventory. The per-turn
    context DOES carry the provider, but the constructor merge only re-runs
    builders named in ``SESSION_CAPABILITY_TOOLS`` — which did not name
    ``places``. The model never saw the tool or ``guide://places``.
    """
    from local_operator.tools.deferral import DEFERRED_TOOLS

    _sign_in_to_places(monkeypatch)
    stream = RecordingStream()
    async with local_owner_session(
        tmp_path, monkeypatch, stream, request_approval=allow_all
    ) as session:
        held = set(_inventory_names(session))
        assert "places" in held
        assert "places" in DEFERRED_TOOLS
        assert "places" in session.deferred_tool_names()
        # Genuinely available, not merely listed: the held tool is executable,
        # its guide recommendation fires on the live hooks, the warm context (the
        # P0 root cause) still refuses places — B1 guard intact — and the live
        # session's own context builds it.
        places_tool = next(tool for tool in session._tools if tool.name == "places")
        assert callable(places_tool.execute)
        from local_operator.session_factory import _places_recommendation

        assert session._knowledge_hooks is not None
        candidate = _places_recommendation(
            "how much is a plumber near me?", session._knowledge_hooks
        )
        assert candidate is not None and candidate.resource_url == "guide://places"
        warm_context = ToolContext(
            cwd=str(tmp_path),
            session_id=session.session_id,
            session_dir=str(session.transcript.directory),
            has_ui=True,
            memory_config_dir=str(tmp_path / "config"),
        )
        assert "places" not in {tool.name for tool in create_tools(warm_context)}
        assert "places" in {tool.name for tool in create_tools(session._build_tool_context())}
        # Rendered surface, not just the list: the model is told about it on the
        # schema-on-demand inventory line and never offered an eager schema.
        await session.prompt("go")
        assert "places" in stream.described()
        assert "places" not in stream.advertised()
        inventory = "\n".join(
            [(block or "") for block in (stream.requests[-1].system_blocks or [])]
            + [
                message.text or ""
                for message in stream.requests[-1].messages
                if (message.text or "").startswith("[session-state]")
            ]
        )
        assert DEFERRED_LINE_PREFIX in inventory
        assert "places (nearby places routes and ETAs via Radient Maps)" in inventory
        # Callable path: the deferred schema activates (the same door a tool://
        # read or the model's tool call uses) and joins the next provider array.
        assert session.activate_deferred_tool("places") is not None
        await session.prompt("again")
        assert "places" in stream.advertised()
        # The session's own resolver serves both the tool doc and the guide.
        tool_doc = session._skill_resolver("tool://places")
        assert tool_doc and "places" in tool_doc.lower()
        guide_doc = session._skill_resolver("guide://places")
        assert guide_doc and "places" in guide_doc.lower()


@pytest.mark.asyncio
async def test_places_stays_out_of_a_signed_out_session_and_its_recommendations(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No Radient sign-in -> no ``places`` and no ``guide://places`` candidate."""
    from local_operator.places.availability import places_radient_available
    from local_operator.session_factory import (
        _places_recommendation,
        _select_knowledge_block,
    )

    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    stream = RecordingStream()
    async with local_owner_session(
        tmp_path, monkeypatch, stream, request_approval=allow_all
    ) as session:
        assert places_radient_available(tmp_path / "config") is False
        assert "places" not in set(_inventory_names(session))
        assert "places" not in session.deferred_tool_names()
        await session.prompt("how much is a plumber?")
        assert "places" not in stream.described()
        assert "places" not in stream.advertised()
        hooks = _KnowledgeHooks(tool_names=frozenset(_inventory_names(session)))
        assert _places_recommendation("how much is a plumber?", hooks) is None
        block = await _select_knowledge_block(
            hooks, "how much is a plumber near me?", task_id="t-places-signed-out"
        )
        assert "guide://places" not in block


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"parent_session_id": "parent-session"},
        {"job_id": "job-1"},
        {"confinement_root": "/tmp"},
        {"shell_write_root": "/tmp"},
    ],
    ids=["child", "delegated", "confined", "shell-write-confined"],
)
async def test_places_stays_out_of_child_confined_and_delegated_sessions(
    tmp_path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    """The merge entry widens nothing: only a top-level session binds the
    broker provider, so a child, delegated job or confined session's builder
    still refuses ``places`` (B1 guard untouched)."""
    _sign_in_to_places(monkeypatch)
    session = make_session(tmp_path, RecordingStream(), **kwargs)
    try:
        assert "places" not in _inventory_names(session)
        assert "places" not in session.deferred_tool_names()
        assert "places" not in {tool.name for tool in create_tools(session._build_tool_context())}
    finally:
        await session.dispose()
