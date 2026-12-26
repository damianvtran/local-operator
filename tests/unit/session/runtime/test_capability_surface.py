"""The runtime's capability surface must be COMPLETE, not merely present.

Four consecutive review rounds each found another capability that did not
survive the owner-path deletion, one instance at a time:

- round 1: `subscribe_frontend` / `subscribe_events` — no session was usable;
- round 3: `run_slash_authoritative` / `cancel_subagents_count` — eleven slash
  commands failed, and Esc silently stopped cancelling subagents;
- round 3 (audit): `complete_aside`, `adopt_aside`, `recall_steer`,
  `slash_images` — four more nobody had reported;
- round 4: five of the eleven commands INSIDE `run_slash_authoritative` were
  never dispatched, so the defect class recurred one level down, inside the
  very method re-homed to end it.

The audit that found the third batch existed only as a table in a pull-request
description, which is not something anyone consults when the protocol next
changes (round 4, Q4). These tests are that audit, executable, and they check
BOTH layers the class has appeared at:

1. every attribute the server asks a handle for is answered by the handle;
2. every slash command the runtime ADVERTISES is dispatched by it.

Derived from the source and from a live class rather than from a hand-written
list: a list would need updating by the same person who forgot to implement
the capability.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest

from local_operator.session.protocol import RuntimeLocality

RUNTIME_DIR = Path(__file__).resolve().parents[4] / "local_operator" / "session" / "runtime"

#: Handle attributes the server reads that are genuinely OPTIONAL — each is
#: guarded by a `callable(...)` check whose negative branch is a designed
#: degradation, not a defect. Kept explicit and justified so that adding a
#: capability to this set is a deliberate act rather than a way to silence
#: the test.
OPTIONAL_CAPABILITIES = {
    # Answered by the TUI-owner handle only: a runtime IS the process being
    # stopped, so it has no separate "ask the host to stop" seam.
    "request_stop",
    # v4/v5 protocol additions. An older runtime answering `unknown op` is the
    # documented mixed-version path the viewer degrades against.
    "subscribe_events",
    "job_trajectory",
    # Set by the registrant on itself, not implemented by the handle.
    "_frontend",
    "_install_interactivity_probe",
    # Owned-handle instance state (assigned in ``ServingSessionHandle.__init__``),
    # not a class-declared capability, so the class-level ``hasattr`` cannot
    # see it. Read once at record construction to seed ``started`` from the
    # resumed conversation's durable history; a handle without one (the TUI's,
    # a reduced test host) takes the conservative ``started=False`` a first
    # real turn immediately corrects — a designed degradation, not a defect.
    "_session",
}


def _handle_attributes_read_by_the_server() -> set[str]:
    """Every handle attribute `server.py` reaches for, by AST rather than grep.

    Covers both shapes the server uses: `getattr(h, "name", None)` capability
    probes and direct `self._handle.name(...)` calls. A regex over one of them
    is how the round-3 audit missed four capabilities.
    """
    return _attributes_read_in((RUNTIME_DIR / "server.py").read_text())


def _attributes_read_in(source: str) -> set[str]:
    """The extractor itself, over arbitrary source.

    Split from its input so the mutation test below can feed it a synthetic
    module and prove the extractor sees a capability HOWEVER it is spelled.
    Testing the real extractor is the point: a second copy written for the
    test would pass while the production one stayed blind.
    """
    tree = ast.parse(source)
    names: set[str] = set()

    # LOCAL ALIASES OF THE HANDLE, discovered rather than hardcoded. The
    # server's own dispatchers open with `h = self._handle` and then call
    # `h.prompt(...)`, `h.slash(...)`, `h.abort()` — a shape that is neither a
    # `getattr` probe nor a `self._handle.x` access, so the audit could not see
    # TEN capabilities including the two most central ones. Proved by mutation:
    # the same missing capability was caught when spelled `self._handle.x` and
    # missed when spelled `h.x` (round 5, Q5).
    #
    # Collected from the assignments themselves so a future `handle = self._handle`
    # in a new dispatcher is covered without editing this list — the hardcoded
    # `{"h", "handle"}` set below is only the receiver names for `getattr`,
    # which is a separate and much older shape.
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if (
                isinstance(target, ast.Name)
                and isinstance(value, ast.Attribute)
                and value.attr == "_handle"
            ):
                aliases.add(target.id)

    for node in ast.walk(tree):
        # getattr(h, "name", ...) / getattr(handle, "name", ...)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            target = node.args[0]
            receiver = ""
            if isinstance(target, ast.Name):
                receiver = target.id
            elif isinstance(target, ast.Attribute):
                receiver = target.attr
            if receiver in {"h", "handle", "_handle"} | aliases:
                names.add(node.args[1].value)
        if isinstance(node, ast.Attribute):
            # self._handle.name(...)
            if isinstance(node.value, ast.Attribute) and node.value.attr == "_handle":
                names.add(node.attr)
            # h.name(...) — the aliased read, via a name assigned from the handle
            elif isinstance(node.value, ast.Name) and node.value.id in aliases:
                names.add(node.attr)

    return names


def test_the_owned_handle_answers_every_capability_the_server_asks_for() -> None:
    """The round-1/round-3 defect class, as an enforced property.

    `ServingSessionHandle` is the handle EVERY session on this release uses, so
    a capability the server asks for and it does not answer is a feature that
    fails for every user — which is exactly how eleven slash commands, both
    aside paths and Esc-cancels-subagents shipped broken behind a green suite.
    """
    from local_operator.session.runtime.serving import ServingSessionHandle

    asked = _handle_attributes_read_by_the_server()
    assert asked, "the AST walk found no handle attributes — the extractor has drifted"

    missing = sorted(
        name
        for name in asked
        if name not in OPTIONAL_CAPABILITIES and not hasattr(ServingSessionHandle, name)
    )
    assert not missing, (
        "the runtime's handle does not answer capabilities the server asks it for: "
        f"{missing}. Implement them on ServingSessionHandle, or add each to "
        "OPTIONAL_CAPABILITIES with the reason its absence is a designed degradation."
    )


def test_live_inbox_drain_is_disabled_until_the_process_installs_it() -> None:
    """The declared capability must not opt in an exec/in-process host.

    ``process.amain`` opts in its own instance before record construction;
    class-level visibility is for the audit, not permission for other handles
    to advertise a watcher they do not run.
    """
    from local_operator.session.runtime.serving import ServingSessionHandle

    assert ServingSessionHandle.live_inbox_drain is False
    child = object.__new__(ServingSessionHandle)
    other_host = object.__new__(ServingSessionHandle)
    child.live_inbox_drain = True
    assert child.live_inbox_drain is True
    assert other_host.live_inbox_drain is False


def test_every_optional_capability_is_actually_optional() -> None:
    """The escape hatch must not become a place to hide real gaps.

    A name in `OPTIONAL_CAPABILITIES` that the server does NOT guard with a
    `callable(...)` check is a hard requirement wearing an exemption, so the
    exemption list is itself checked against the source.
    """
    source = (RUNTIME_DIR / "server.py").read_text()
    unguarded = []
    for name in sorted(OPTIONAL_CAPABILITIES):
        if name.startswith("_"):
            continue  # registrant-owned attributes, not handle capabilities
        # Anchor on the GETATTR site specifically: a bare `"name"` also
        # appears in op-name sets like `_PAYLOAD_OPS`, and splitting on the
        # first occurrence reads the wrong window.
        anchor = next(
            (
                probe
                for probe in (f'getattr(h, "{name}"', f'getattr(handle, "{name}"')
                if probe in source
            ),
            "",
        )
        if not anchor:
            continue
        window = source.split(anchor, 1)[1][:400]
        if "callable(" not in window and "is None" not in window:
            unguarded.append(name)
    assert (
        not unguarded
    ), f"these are listed optional but the server does not guard them: {unguarded}"


def _advertised_authoritative_commands() -> set[str]:
    from local_operator.session.frontend_state import _slash_capabilities

    return {
        capability.command
        for capability in _slash_capabilities()
        if capability.scope == "authoritative_session"
    }


def _commands_dispatched_by_the_runtime() -> set[str]:
    """The commands `ServingSessionHandle._slash_result` actually handles.

    Read from the dispatcher body rather than from a list, so a command added
    to the advertisement without a branch here is caught by construction.
    """
    source = (RUNTIME_DIR / "serving.py").read_text()
    body = source.split("async def _slash_result", 1)[1].split("\n    def ", 1)[0]
    return set(re.findall(r'command == "([a-z_]+)"', body))


def test_the_runtime_dispatches_every_slash_command_it_advertises() -> None:
    """The round-4 defect class: advertised, then refused.

    The viewer routes a command BECAUSE the runtime advertises it as
    `authoritative_session`. Advertising eleven and dispatching six meant five
    commands were unreachable on every session — and the fallback told an
    attached user to "reattach", advice that routes straight back here.

    A command that genuinely cannot run in a session process should not be
    advertised as one the session process answers.
    """
    advertised = _advertised_authoritative_commands()
    dispatched = _commands_dispatched_by_the_runtime()
    assert advertised, "no authoritative capabilities found — the extractor has drifted"

    unhandled = sorted(advertised - dispatched)
    assert not unhandled, (
        f"advertised as authoritative_session but never dispatched: {unhandled}. "
        "Implement them in ServingSessionHandle._slash_result, or stop advertising them."
    )


def test_every_command_the_phone_sheet_offers_is_dispatched_by_the_runtime() -> None:
    """Sheet to route, the end of the chain the phone's composer actually walks.

    The composer sends every command it offers as ``slash_result``, which lands in
    ``_slash_result``. ``test_the_runtime_dispatches_every_slash_command_it_advertises``
    pins advertisement to dispatch; this pins the PHONE's catalogue to that same
    dispatch, through the daemon's own ``slash_commands()`` — so a catalogue that
    drifted back to "the whole registry" (issue #1869: 35 of 46 entries died with
    "terminal-only here") fails here by name, whatever the capability table says.
    """
    from local_operator.mobile.daemon import MobileDaemon

    offered = {entry["name"] for entry in MobileDaemon(port=0, password="x").slash_commands()}
    dispatched = _commands_dispatched_by_the_runtime()
    unrunnable = sorted(offered - dispatched)
    assert not unrunnable, (
        f"the phone's sheet offers commands the routed dispatcher has no branch for: "
        f"{unrunnable}. Hide them (change their scope) or implement them in "
        "ServingSessionHandle._slash_result."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["title", "models", "recall"])
async def test_a_routed_alias_reaches_the_same_handler_as_its_primary_name(
    spelling: str,
) -> None:
    """The same defect class, one layer along: dispatched, but only if spelled
    the way the branch happens to be written.

    Both routed dispatchers match string LITERALS, so an alias arriving off the
    wire fell past every branch and collected the terminal-only refusal — for a
    command the runtime implements, that the registry advertises, and that the
    invoker's own picker completed. Found on a live session: ``/title`` over the
    control socket answered "run it from a terminal on the machine you want to
    configure" while ``/rename`` worked, which is the local path's already-fixed
    `slash_command_for` bug reappearing on the routed one.

    Asserted as EQUIVALENCE to the primary spelling rather than as "not the
    refusal", because the refusal is a legitimate answer for some of these:
    ``/recall`` resolves to ``/resume``, which genuinely has no session-side
    home. What must never differ is the ANSWER the two spellings get — one
    entry, one behaviour, the same rule ``test_an_alias_inherits_its_command_policy``
    pins on the local path. Driven off the REGISTRY's aliases rather than a
    literal list, so the test keeps its meaning as commands gain and lose them.
    """
    from local_operator.session.frontend_state import SlashResult
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.slash_commands import slash_command_for

    entry = slash_command_for(f"/{spelling}")
    assert entry is not None and spelling != entry.name, f"{spelling} is not an alias"

    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    handle._session = None  # type: ignore[attr-defined]
    aliased = await handle._slash_result(spelling, "", SlashResult)
    primary = await handle._slash_result(entry.name, "", SlashResult)
    assert aliased.text == primary.text, (
        f"/{spelling} answered differently from /{entry.name}: the routed "
        "dispatcher matched the raw word instead of resolving it to its "
        "registry primary name"
    )
    # And the refusal, when there is one, names the command the user can
    # actually look up — never the alias that fell through to it.
    if "does not hold" in aliased.text:
        assert f"/{entry.name}" in aliased.text


@pytest.mark.parametrize(
    "command",
    sorted(_advertised_authoritative_commands()),
)
def test_no_advertised_command_tells_an_attached_user_to_reattach(command: str) -> None:
    """The refusal copy must never name an action the user has already taken.

    Every session on this release is detached and the viewer routes before its
    own local handling, so there is no terminal on which "reattach to run it"
    is followable. A command that cannot run here has to say what it actually
    reads and where it does work.
    """
    from local_operator.session.frontend_state import SlashResult
    from local_operator.session.runtime.serving import ServingSessionHandle

    # Read the STRING CONSTANTS the dispatcher can return, not its comments —
    # the comment explaining this rule contains the word by necessity.
    source = (RUNTIME_DIR / "serving.py").read_text()
    tree = ast.parse(source)
    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
            "_slash_result",
            "_effort_slash",
            "_fast_slash",
            "_model_slash",
            "_context_slash",
            "_team_slash",
            "_agent_slash",
            "_mcp_slash",
            "_project_slash",
        }:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Constant) and isinstance(inner.value, str):
                    literals.append(inner.value)

    offenders = [text for text in literals if "reattach" in text.lower()]
    assert not offenders, (
        f"the routed-slash dispatcher tells the user to reattach: {offenders}. "
        "Every session is detached and the viewer routes before its own local "
        "handling, so that instruction cannot be followed."
    )
    assert command in _advertised_authoritative_commands()
    assert SlashResult is not None and ServingSessionHandle is not None


def test_the_runtime_knows_every_mcp_verb_the_terminal_offers() -> None:
    """`/mcp add` and `/mcp remove` used to fall through to a server LISTING.

    That was worse than an error: a table of servers is a plausible answer to
    `add`, so the user read it as "done, here is the current state" and
    discovered days later that nothing had been written — and `/mcp remove
    github` had the same shape pointed at deletion (round 5, U15).

    The verb list is canonical in `session.frontend_state` precisely so the
    two surfaces cannot know different sets; this pins that they don't.
    """
    from local_operator.session.frontend_state import MCP_SUBCOMMANDS
    from local_operator.tui.app import OperatorApp

    assert OperatorApp.MCP_SUBCOMMANDS == MCP_SUBCOMMANDS

    source = (RUNTIME_DIR / "serving.py").read_text()
    body = source.split("def _mcp_slash", 1)[1].split("\n    def ", 1)[0]
    # Every mutating verb must be dispatched by name somewhere in the handler.
    for verb in ("add", "remove"):
        assert f'"{verb}"' in body, (
            f"/mcp {verb} is not dispatched by the runtime, so it falls through "
            "to a listing that looks like success"
        )


@pytest.mark.parametrize(
    "spelling",
    [
        "self._handle.{name}()",
        # The alias, which the extractor was blind to. `_dispatch` opens with
        # `h = self._handle` and calls `h.prompt(...)` / `h.slash(...)`, so
        # this is the shape the server ACTUALLY uses for its most central
        # capabilities — and the audit could not see ten of them (round 5, Q5).
        "h = self._handle\n    h.{name}()",
        'getattr(self._handle, "{name}", None)',
        'getattr(h, "{name}", None)',
    ],
)
def test_the_extractor_sees_a_capability_however_it_is_spelled(spelling: str) -> None:
    """QA's mutation, committed so the blind spot cannot silently return.

    The guard this file provides is only worth what its extractor can see. QA
    proved the same missing capability was CAUGHT when written
    `self._handle.x` and MISSED when written `h.x` — so whether the audit
    protects a capability depended on the author's spelling, not on the code.

    Runs the real extractor against a synthetic module rather than asserting
    against a name list: a list would be updated by the same person who
    forgot to teach the extractor a new shape.
    """
    import ast as _ast

    marker = "qa5_probe_capability"
    statements = spelling.format(name=marker).split("\n")
    module = "class RuntimeServer:\n    def _dispatch(self):\n" + "".join(
        f"        {line.strip()}\n" for line in statements
    )
    # Parse the fixture first: a malformed synthetic module would otherwise
    # yield an empty name set and read as a blind spot that is not there.
    _ast.parse(module)

    seen = _attributes_read_in(module)
    assert marker in seen, (
        f"the extractor cannot see a capability spelled {spelling!r}; a guard "
        "that depends on how a call is written does not guard anything"
    )


def test_the_runtime_applies_fast_mode_to_the_spec_it_builds_requests_from() -> None:
    """`/fast` from a phone reaches the DETACHED runtime's spec.

    The dial only matters on the spec the next provider call is built from,
    and in a headless process that is the runtime's own — the terminal's copy
    of the rule is not loaded there. A producer that reported success without
    writing the spec would be the round-2 MAJOR-1 shape: a receipt for an
    operation that never ran.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.session.frontend_state import SlashResult
    from local_operator.session.runtime.serving import ServingSessionHandle

    class _Session:
        # Runtime role (SessionProtocol). This fake stands in for an OWNER:
        # it carries no attached runtime, which is what the absent legacy
        # `is_remote` meant.
        owns_runtime = True
        outcome_is_synchronous = True
        runtime_locality: RuntimeLocality = "this-process"

        model_label = "anthropic/claude-opus-5"

        def __init__(self) -> None:
            self.model = build_model_spec("anthropic", "claude-opus-5")
            self._stream_fn: Any = None

        def set_model(
            self, spec, *, explicit: bool = False, effort_choice: object = None
        ) -> None:  # noqa: ANN001
            self.model = spec

        # ``SessionProtocol.credential_op``: the REAL verb table against a
        # memory-only store (the ``test_app_pilot.FakeSession`` pattern), so a
        # credential probe of this double answers the way the owner session it
        # stands in for does instead of silently refusing — a double that
        # swallows the verb is how #891 passed review on an unreachable path.
        @property
        def variables(self) -> Any:
            store = getattr(self, "_variables", None)
            if store is None:
                from local_operator.variables import VariableStore

                store = self._variables = VariableStore(cwd="/tmp", env={})
            return store

        async def credential_op(
            self, action: str, key: str = "", value: str = ""
        ) -> dict[str, Any]:
            from local_operator.session.credential_ops import run_credential_verb

            return await run_credential_verb(
                self.variables, getattr(self, "journal_credential_change", None), action, key, value
            )

    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    handle._notify = lambda: None  # type: ignore[method-assign]
    session = _Session()
    assert session.model.supports_fast_mode and not session.model.fast_mode

    on = handle._fast_slash(session, "", SlashResult)
    assert session.model.fast_mode is True
    assert "premium" in on.text.lower()

    again = handle._fast_slash(session, "on", SlashResult)
    assert session.model.fast_mode is True, "`on` names a state, it does not flip"
    assert "on" in again.text.lower()

    off = handle._fast_slash(session, "off", SlashResult)
    assert session.model.fast_mode is False
    assert "standard" in off.text.lower()

    bad = handle._fast_slash(session, "maybe", SlashResult)
    assert bad.style == "warning" and session.model.fast_mode is False

    # `on` clears the driver's refusal latch through the stream fn hook.
    class _Stream:
        forgotten = 0

        def forget_fast_refusal(self) -> None:
            self.forgotten += 1

    session._stream_fn = _Stream()
    handle._fast_slash(session, "on", SlashResult)
    assert session._stream_fn.forgotten == 1

    # A route with no fast tier says so rather than taking a state the wire
    # would silently drop.
    session.model = build_model_spec("google", "gemini-3-pro")
    refused = handle._fast_slash(session, "on", SlashResult)
    assert "not available" in refused.text.lower()
    assert session.model.fast_mode is False


def test_project_slash_runs_the_verbs_with_the_shared_receipts(
    tmp_path: Path,
) -> None:
    """Slice 3's routed handler: the same verbs, receipts and refusals as the TUI.

    The RECEIPTS are the contract this test exists for: both front ends call
    ``slash_commands.run_project_slash_op``, so proving the routed path emits
    the shared strings — and mutates the store the way the sentence claims — is
    what makes "identical receipts" checkable from the routed side alone.
    ``/delete``'s typed-``yes`` shape is asserted explicitly (rehearsal first,
    nothing removed; only the ``yes`` form removes), because on this surface a
    missed confirm is an irreversible act.
    """
    from types import SimpleNamespace

    from local_operator import slash_commands as sc
    from local_operator.projects import ProjectEdit, ProjectRegistry
    from local_operator.session.frontend_state import SlashResult
    from local_operator.session.runtime.serving import ServingSessionHandle

    registry = ProjectRegistry(tmp_path)
    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    session = SimpleNamespace(project_registry=registry, session_id="4e92693767fa")

    # Empty store: the shared empty sentence, info.
    empty = handle._project_slash(session, "", SlashResult)
    assert empty.kind == "notice" and empty.style == "info"
    assert empty.text == sc.project_empty_text()

    # new: creates and auto-links the calling session.
    created = handle._project_slash(session, "new alpha", SlashResult)
    assert created.style == "info"
    assert created.text == (
        "created project 'alpha' [active] and linked this session (4e92693767fa)."
    )
    stored = registry.get_project_by_name("alpha")
    assert stored is not None
    assert stored.sessions == ["4e92693767fa"]

    # A duplicate name is refused by name, with the way in named.
    duplicate = handle._project_slash(session, "new alpha", SlashResult)
    assert duplicate.style == "warning" and "already exists" in duplicate.text

    registry.create_project(ProjectEdit(name="beta"))

    # S3b: `show` with NO name prefers the calling session's own projects —
    # the page's mirror — and never answers the old name refusal.
    scoped = handle._project_slash(session, "show", SlashResult)
    assert scoped.style == "info"
    assert scoped.text.splitlines()[0] == sc.project_associated_heading_text(1)
    assert scoped.text.splitlines()[1].startswith("- alpha")
    # `board`/`timeline` are the all-projects entries, footer included.
    for entry in ("board", "timeline"):
        overview = handle._project_slash(session, entry, SlashResult)
        lines = overview.text.splitlines()
        assert lines[0].startswith("- alpha") and "- beta" in overview.text
        assert lines[-1] == sc.project_listing_hint_text()

    # list: one shared row per project, then the page-entry footer.
    listing = handle._project_slash(session, "list", SlashResult)
    assert listing.text.splitlines() == [
        "- alpha [active] · 1 working session (0 live) · no progress",
        "- beta [active] · 0 working sessions (0 live) · no progress",
        sc.project_listing_hint_text(),
    ]

    # link/unlink round-trip with the resulting link set in the receipt.
    unlinked = handle._project_slash(session, "unlink alpha", SlashResult)
    assert unlinked.text == "unlinked session 4e92693767fa from 'alpha' (0 working now)."
    linked = handle._project_slash(session, "link alpha", SlashResult)
    assert linked.text == (
        "linked session 4e92693767fa to 'alpha' as a working session (1 working now)."
    )
    already = handle._project_slash(session, "link alpha", SlashResult)
    assert already.text == (
        "session 4e92693767fa was already linked to 'alpha' as a working session (1 working)."
    )

    # remove: rehearsal first (nothing deleted), then the typed-yes form.
    rehearsal = handle._project_slash(session, "delete alpha", SlashResult)
    assert rehearsal.style == "warning"
    assert rehearsal.text == sc.project_delete_rehearsal_text("alpha")
    assert registry.get_project_by_name("alpha") is not None
    deleted = handle._project_slash(session, "delete alpha yes", SlashResult)
    assert deleted.style == "info"
    assert deleted.text == "deleted project 'alpha'."
    assert registry.get_project_by_name("alpha") is None

    # show: the unknown name names `list`; an unknown word names the vocabulary.
    unknown_name = handle._project_slash(session, "show nope", SlashResult)
    assert unknown_name.style == "warning"
    assert unknown_name.text == sc.project_show_refusal_text("nope")
    unknown_word = handle._project_slash(session, "frobnicate", SlashResult)
    assert unknown_word.text == sc.project_unknown_word_text("frobnicate")

    # A host with no registry answers with the shared sentence.
    unavailable = handle._project_slash(SimpleNamespace(), "", SlashResult)
    assert sc.project_unavailable_text() in unavailable.text
    assert unavailable.style == "warning"


@pytest.mark.asyncio
async def test_language_slash_writes_through_the_shared_funnel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Slice C's routed branch: the terminal's funnel and receipts, served.

    The write goes through ``settings_io.write_setting`` — the same funnel the
    TUI command uses (``OperatorApp._cmd_language``) — so a phone switch and a
    terminal switch land on the same key with the same value space; applying
    the swap is the frontend's half (the running TUI re-renders from its config
    watcher, whose external-change path announces it). Unknown values are
    refused with the option list (this client enumerates it because the phone
    sheet has no space picker; the terminal names the space key instead), and
    the ``lang`` alias routes to the same branch. A long unknown token is
    echoed truncated by display cells.
    """
    from types import SimpleNamespace

    from rich.cells import cell_len

    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.session.frontend_state import SlashResult
    from local_operator.session.runtime.serving import ServingSessionHandle

    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    monkeypatch.setenv(CONFIG_DIR_ENV, str(config_dir))
    handle = ServingSessionHandle.__new__(ServingSessionHandle)
    handle._session = SimpleNamespace()

    def stored() -> object:
        """The RAW stored value — the helper the TUI command tests read by."""
        return ConfigManager(config_dir).get_config().values.get("language")

    setting = settings_io.resolve_key("language")
    assert setting is not None
    for token in ("語" * 30, "\\" * 20):
        long_refusal = await handle._slash_result("language", token, SlashResult)
        assert long_refusal.text.startswith("unknown language '"), long_refusal.text
        assert "…" in long_refusal.text, long_refusal.text
        assert token not in long_refusal.text

    # Bare: this client enumerates the value space (no phone picker).
    bare = await handle._slash_result("language", "", SlashResult)
    assert bare.style == "info"
    assert bare.text == (
        "language: en (English) — auto, en, fr, es, zh-CN, ru, vi, ur, hi, ar, ko, pt, uk"
    )

    # Unknown: the option-list refusal, and nothing written.
    refused = await handle._slash_result("language", "xx", SlashResult)
    assert refused.style == "warning"
    assert refused.text == (
        "unknown language 'xx' — available: auto, en, fr, es, zh-CN, ru, vi, ur, hi, ar, ko, pt, uk"
    )
    assert stored() is None

    # The ALIAS routes to the same branch, and the switch writes the key.
    saved = await handle._slash_result("lang", "en", SlashResult)
    assert saved.style == "info"
    assert saved.text == "language: en saved — active en (English)"
    assert stored() == "en"

    # Repeating the value is the terminal's no-op receipt.
    already = await handle._slash_result("language", "en", SlashResult)
    assert already.text == "language: already en — resolves to en (English)"

    # Wave-2 QA: the longest resolved name (vi) must also fit the 70-cell
    # budget — switch through the same branch, then read the bare report.
    switched = await handle._slash_result("language", "vi", SlashResult)
    # The receipt is keyed copy (wire.language_receipts), so the vi switch now
    # answers in the shipped Vietnamese catalogue rather than the English
    # fallback this test used to pin.
    assert switched.text == "ngôn ngữ: đã lưu vi — đang dùng vi (Tiếng Việt)"
    wide = await handle._slash_result("language", "", SlashResult)
    assert wide.text == (
        "ngôn ngữ: vi (Tiếng Việt) — auto, en, fr, es, zh-CN, ru, vi, ur, hi, ar, ko, pt, uk"
    )
    # Exact text pinned above; bare phone report enumerates all shipped tags and
    # is exempt from the 70-cell terminal budget (see note below).

    # Hindi grows every bare receipt's option list. Exercise every accepted
    # value through the real shared write funnel, not a formatter-only budget.
    for value in (
        "auto",
        "en",
        "fr",
        "es",
        "zh-CN",
        "ru",
        "vi",
        "ur",
        "hi",
        "ar",
        "ko",
        "pt",
        "uk",
    ):
        switched = await handle._slash_result("language", value, SlashResult)
        assert switched.style == "info"
        assert stored() == value
        report = await handle._slash_result("language", "", SlashResult)
        assert "auto, en, fr, es, zh-CN, ru, vi, ur, hi, ar, ko, pt, uk" in report.text
        assert cell_len(switched.text) <= 70, switched.text
        # The saved receipt keeps the 70-cell bound; the BARE report does not.
        # It is the phone's own surface, which enumerates the option space
        # because it has no space picker, while 70 cells is the TERMINAL notice
        # row's budget (design D2). zh-CN's display name makes its enumerated
        # report 80 cells: holding the phone report to the terminal width would
        # fail on a correct receipt or force a product-copy change outside this
        # test slice. The contract pinned here is option completeness.
        assert report.style == "info"
        assert stored() == value
