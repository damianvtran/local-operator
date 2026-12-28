#!/usr/bin/env python3
"""Build the tool surface a REAL session advertises, for context measurement.

Why this exists
---------------
Every builder in ``local_operator.tools.registry`` follows the *createIf*
convention: it returns ``None`` when the capability its tool needs is absent
from the :class:`ToolContext`. That is correct for the product — a session
without a wake scheduler must not advertise ``wake`` — but it makes a bare
``ToolContext(cwd=...)`` a *misleading* thing to measure against. On this tree
a bare context builds 15 of 24 default tools; a fully-capable session builds
every one of them.

So any benchmark that constructs tools from a bare context is measuring a
surface no user ever has, and it understates the tool-schema cost — the single
largest per-request payload after the system prompt — by roughly a third. This
module exists so the budget guard measures the real thing.

How the gates are satisfied
---------------------------
The capability fields are typed as ``runtime_checkable`` Protocols (or bare
``Any``), and pydantic validates a Protocol-annotated field with an
``isinstance`` check. ``runtime_checkable`` tests only for the PRESENCE of the
protocol's attributes, never their signatures — but since 3.12 it resolves
them with ``inspect.getattr_static``, so a ``__getattr__`` catch-all does NOT
satisfy it and the attributes have to exist for real.

:func:`_stub_for` therefore synthesizes a class carrying exactly the names the
protocol declares (``__protocol_attrs__``), each bound to a no-op. Deriving
the names from the protocol rather than hardcoding them means a protocol that
grows a method does not silently drop a tool out of the measured surface —
which is the exact failure this module exists to correct.

The stubs are never CALLED: we build the tools to read their declared schemas
and throw them away.

This deliberately does NOT try to be a session. It is the smallest object that
makes the createIf gates say yes, so that the schemas we measure are the
schemas a real provider request would carry.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from local_operator.harness import types as _types
from local_operator.harness.types import AgentTool, ToolContext
from local_operator.tools import registry


def _stub_for(protocol: type, **extra: Any) -> Any:
    """An instance satisfying ``isinstance(obj, protocol)``.

    Attribute names come from the protocol itself, so this keeps working when
    a protocol gains a member. ``extra`` supplies the few attributes whose
    VALUE a builder inspects rather than merely requiring to exist.
    """
    names = set(getattr(protocol, "__protocol_attrs__", ()))
    namespace: dict[str, Any] = {
        name: (lambda self, *args, **kwargs: None) for name in names if name not in extra
    }
    namespace.update(extra)
    return type(f"_Stub{protocol.__name__}", (), namespace)()


class _UntypedStub:
    """Stand-in for the capability fields annotated ``Any`` (no isinstance).

    ``subagent_comms`` is the one whose value is read: ``hub``'s builder asks
    ``is_child(job_id)`` and returns the PARENT-side tool when it is false,
    which is the surface a fresh top-level session advertises.
    """

    def is_child(self, _job_id: Any = None) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


async def _allow_quiet() -> None:
    """A quiet-end door that allows — the value a real session binds.

    ``build_no_reply_tool`` only checks PRESENCE, and every call the benchmark
    makes is a builder call, so the body is never run; it stays async to match
    the field's declared type.
    """
    return None


async def _allow_notify(**_kwargs: Any) -> str:
    """An inbox door that accepts — the value a real top-level session binds.

    ``build_notify_tool`` only checks PRESENCE; the body is never run.
    """
    return "Notified."


async def _journal_music_job(record: dict[str, Any]) -> None:
    """Match the durable host callback contract without persisting benchmark data."""


async def _session_control(
    kind: str, action: str, *, prompt: str | None = None, iterations: int | None = None
) -> dict[str, Any]:
    raise AssertionError("measuring the tool surface must never run a session control")


def build_real_tool_context(cwd: str) -> ToolContext:
    """A ToolContext whose capabilities are all present.

    Mirrors what a fully-capable host injects, so ``create_tools`` takes the
    same branches it takes in a live session.
    """
    return ToolContext(
        cwd=cwd,
        # Each of these is a createIf gate; see the module docstring.
        wake_scheduler=_stub_for(_types.WakeSchedulerProtocol),
        monitor_scheduler=_stub_for(_types.MonitorSchedulerProtocol),
        # The proactive CLASS is the patience tool's other createIf gate
        # (design §8.2.5): without it the measured surface is 30 of 31 tools —
        # the same "measures a surface no user has" defect the project
        # registry note below records (found by the context-budget job on the
        # class PR).
        action_class="proactive",
        subagent_launcher=_stub_for(_types.SubagentLauncher),
        # Count the goal/loop inputs actual owning sessions see, not the
        # reduced variant for a host without a conversation controller.
        session_control=_session_control,
        jobs=_stub_for(_types.JobManagerProtocol),
        # Music submission requires durable identity before any paid request.
        journal_music_job=_journal_music_job,
        journal_music_reference=_journal_music_job,
        browser=_stub_for(_types.BrowserSurfaceProtocol, surface_id="stub"),
        subagent_comms=_UntypedStub(),
        agent_registry=_UntypedStub(),
        team_registry=_UntypedStub(),
        # The projects registry is the pair's createIf gate: without it
        # ``build_project_tool``/``build_project_delete_tool`` return ``None``
        # and the measured surface is 28 of 30 tools — the exact
        # "measures a surface no user has" defect this module exists to
        # prevent (found by the ``context-budget`` job on the projects PR).
        project_registry=_UntypedStub(),
        ask_user=lambda *args, **kwargs: None,  # pyright: ignore[reportArgumentType]
        # ``ask`` additionally requires an attached interactive surface.
        has_ui=True,
        # The agent-side settle (design §12): its builder is createIf-gated on
        # the callable the session binds while the queued engine is live — the
        # DEFAULT arm since the flip — so leaving it unbound here would measure
        # a surface no user has (the exact defect this module's docstring
        # records for the project registry and the patience class).
        withdraw_ask=lambda *args, **kwargs: {"ok": True},
        # The Team Integrations consent seam: a real top-level session binds
        # it whenever the queued engine is live, so the deferred
        # ``integrations`` tool's inventory line is part of the surface every
        # signed-in user pays. Presence only; never called by a measurement.
        integration_consent=object(),
        # Render the deferred owner-tool doc without granting any actual write.
        plugin_setup_authority=lambda *_: "not_requested",
        native_plugin_mount=lambda *_: "unavailable",
        # The code-requests tool's createIf gate reads the session's own
        # DIRECTORY (its derived index lives beside the transcript) — context
        # DATA rather than a machine probe, so the stub simply carries one;
        # the tool is never called by a measurement. Without it the measured
        # surface is one tool lighter than a real session's, the same defect
        # the project registry above records.
        session_dir=f"{cwd}/.stub-session",
        # The quiet-end door (docs/design/quiet-turns.md §4): the newest
        # createIf gate, carried as a bare callable rather than a Protocol —
        # a real session binds it, so leaving it unbound here would measure a
        # surface one tool short of every session's (``no_reply``), the same
        # defect the project registry above records. The stub is never
        # awaited: the builder only checks presence.
        quiet_end=_allow_quiet,
        # The bridge runtime (H5d, the signed-in/designated session's Team
        # Bridge bundle): its tool's createIf gate reads PRESENCE only, so a
        # stub satisfies it — without one the measured surface is one tool
        # short of a real signed-in session's (``bridge``), the same defect
        # the project registry above records. Never called by a measurement.
        bridge_runtime=_UntypedStub(),
        # The inbox door (docs/design/notifications-inbox.md §3.2): a bare
        # callable a real top-level session binds, so leaving it unbound would
        # measure a surface one tool short of every such session's
        # (``notify``). The builder checks presence only; never awaited here.
        notify_inbox=_allow_notify,
        # The ``skill`` tool's createIf is the managed profile root
        # (``skill_tool._config_dir``). A real session always has one; without
        # it here the measurement silently dropped ``skill`` from the surface.
        # Never read or written by a measurement.
        memory_config_dir=f"{cwd}/.stub-config",
    )


@contextmanager
def _forced_browser_backend() -> Iterator[None]:
    """Make ``build_browser_tool`` say yes regardless of the host.

    ``browser`` is the ONLY default tool whose gate ignores the ToolContext:
    it probes the machine (a cmux CLI on PATH, or the extension bridge's state
    files). Every other gate is satisfied by the stub context above, so this
    is the one capability a benchmark cannot express as data.

    That matters because it is measurement, not behaviour. Left unforced, this
    function returns 23 tools on a CI runner and 24 on a developer's cmux box
    — and ``browser`` is the single most expensive tool at 4,124 characters.
    A budget guard built on that reports 2,123 tokens of headroom on CI while
    a real host has 491, so the next tool added blows the budget on every real
    machine while CI stays green. That is precisely the green-by-fiction this
    benchmark was rewritten to eliminate, reintroduced one layer down.

    Patched into ``build_browser_tool.__globals__`` rather than by setting
    attributes on an imported module object. The two are normally the same
    dict, but only the former is guaranteed to be the namespace the function
    actually resolves its names from: a checkout that is BOTH on ``sys.path``
    and pip-installed can hold two distinct module objects for
    ``local_operator.tools.builtin``, and patching the copy this script
    imported then leaves the copy the builder reads untouched. That is not
    hypothetical — it is how this forcing silently did nothing on CI while
    working on the developer box, which the tool-count assertion in
    ``bench_context_budget`` caught.
    """
    from local_operator.tools.builtin import build_browser_tool

    namespace = build_browser_tool.__globals__
    names = ("cmux_browser_available", "bridge_browser_advertisable")
    saved = {n: namespace[n] for n in names}
    namespace.update({n: (lambda: True) for n in names})
    try:
        yield
    finally:
        namespace.update(saved)


@contextmanager
def _forced_console_backend() -> Iterator[None]:
    """Make ``build_console_tool`` say yes regardless of the host.

    The SECOND capability whose gate probes the machine rather than reading the
    :class:`ToolContext` (the browser above is the first): the console tool exists
    only where the desktop app publishes a console-capable record, so on a CI
    runner and on this fleet's hosts alike it would be gated off and the measured
    surface would be one tool lighter than a real session's. It is the same
    green-by-fiction the browser forcing exists to prevent, arriving through the
    same door: a budget guard whose answer depends on which machine ran it.

    Patched through ``__globals__`` for the reason :func:`_forced_browser_backend`
    spells out at length — a checkout both on ``sys.path`` and pip-installed can
    hold two distinct module objects, and patching the imported copy silently
    changes nothing in the namespace the builder reads.
    """
    from local_operator.tools.builtin import build_console_tool

    namespace = build_console_tool.__globals__
    name = "ui_console_advertisable"
    saved = namespace[name]
    namespace[name] = lambda: True
    try:
        yield
    finally:
        namespace[name] = saved


@contextmanager
def _forced_image_backend() -> Iterator[None]:
    """Make ``build_generate_image_tool`` say yes regardless of stored keys.

    The THIRD capability whose gate probes the machine rather than reading the
    ``ToolContext`` (browser, console, and now the image cascade): the tool
    exists only where some image provider credential is reachable, so on a CI
    runner — and on any host without a signed-in provider — it would be gated
    off and the measured surface one tool lighter than a session that HAS one.
    Same green-by-fiction the two above prevent, same fix.

    Patched on the module object the builder's globals actually hold
    (``image_availability``), so the attribute the builder resolves at call
    time is the one patched — the dual-module-copy hazard the browser leg
    documents at length is why the patch goes through ``__globals__``.
    """
    from local_operator.tools.image_tool import build_generate_image_tool

    namespace = build_generate_image_tool.__globals__
    availability = namespace["image_availability"]
    saved = availability.image_provider_reachable
    availability.image_provider_reachable = lambda *args, **kwargs: True
    try:
        yield
    finally:
        availability.image_provider_reachable = saved


@contextmanager
def _forced_video_backend() -> Iterator[None]:
    """Make ``build_generate_video_tool``/``build_video_status_tool`` say yes.

    The fourth machine-probing leg (browser, console, image, now video): the
    video pair exists only where a provider credential is reachable, so on a
    CI runner they would vanish from the measured surface and the drift tests
    would disagree about what "the default surface" is. Patched in the
    ``video_tool`` module's namespace — the attribute its builders resolve at
    call time (the dual-module-copy hazard the browser leg documents).
    """
    from local_operator.tools import video_tool

    saved = video_tool.video_provider_reachable
    video_tool.video_provider_reachable = lambda *args, **kwargs: True
    try:
        yield
    finally:
        video_tool.video_provider_reachable = saved


@contextmanager
def _forced_audio_backend() -> Iterator[None]:
    """Make the audio pair's builders say yes regardless of stored keys.

    The FIFTH machine-probing leg (browser, console, image, video, now the
    audio pair): both tools exist only where a credential for their direction
    is reachable, so on a CI runner they would be gated off and the measured
    surface would be two tools lighter than a session that has a provider —
    the same green-by-fiction the four legs above prevent, same fix. Both
    gates are patched, and they are DIFFERENT functions on purpose: the
    sound-effect gate legitimately excludes OpenAI-only machines.
    """
    from local_operator.tools import audio_tool

    saved_voiceover = audio_tool.audio_availability.voiceover_reachable
    saved_effect = audio_tool.audio_availability.sound_effect_reachable
    audio_tool.audio_availability.voiceover_reachable = lambda *args, **kwargs: True
    audio_tool.audio_availability.sound_effect_reachable = lambda *args, **kwargs: True
    try:
        yield
    finally:
        audio_tool.audio_availability.voiceover_reachable = saved_voiceover
        audio_tool.audio_availability.sound_effect_reachable = saved_effect


@contextmanager
def _forced_artifact_data_backend() -> Iterator[None]:
    """Make ``build_artifact_data_tool`` say yes regardless of stored logins.

    The SIXTH machine-probing leg: the tool exists only where an ``anthropic``
    OAuth grant is stored, so a CI runner would measure a surface one tool
    lighter than a signed-in session — the same green-by-fiction the legs
    above prevent, same fix (patched on the module the builder resolves).
    """
    from local_operator.tools import artifact_data_tool

    saved = artifact_data_tool.anthropic_grant_stored
    artifact_data_tool.anthropic_grant_stored = lambda *args, **kwargs: True
    try:
        yield
    finally:
        artifact_data_tool.anthropic_grant_stored = saved


@contextmanager
def _forced_integrations_backend() -> Iterator[None]:
    """Measure ``integrations`` as a Radient-signed-in session holds it.

    The tool's third gate is a stored Radient OAuth row (a machine probe), so a
    CI runner would otherwise measure a surface one tool lighter than a
    signed-in session — the artifact-data leg's reasoning, same fix.
    """
    from local_operator.tools import integrations_tool

    saved = integrations_tool._gate_bridge_login
    integrations_tool._gate_bridge_login = lambda *args, **kwargs: True
    try:
        yield
    finally:
        integrations_tool._gate_bridge_login = saved


@contextmanager
def _forced_guard_backend() -> Iterator[None]:
    """Measure ``guard`` as a Guard MEMBER holds it (no admin clause).

    Its gate is the machine's Team membership record plus an org-raised Guard
    prompt, so a CI runner would otherwise measure one tool lighter.
    """
    from local_operator.tools import guard_tool

    saved = guard_tool._gate
    guard_tool._gate = lambda: (True, False)
    try:
        yield
    finally:
        guard_tool._gate = saved


@contextmanager
def _forced_places_backend() -> Iterator[None]:
    """Measure ``places`` as a Radient-signed-in session holds it.

    Its createIf gate reads local Radient login state, which a CI runner lacks.
    """
    from local_operator.places import tool as places_tool

    saved = places_tool.places_radient_available
    places_tool.places_radient_available = lambda *a, **k: True
    try:
        yield
    finally:
        places_tool.places_radient_available = saved


@contextmanager
def _forced_music_backend() -> Iterator[None]:
    """Measure the credential-gated music tools without reading real secrets."""
    from local_operator.tools import music_tool

    saved = music_tool.radient_available
    music_tool.radient_available = lambda *args, **kwargs: True
    try:
        yield
    finally:
        music_tool.radient_available = saved


@contextmanager
def _forced_computer_backend() -> Iterator[None]:
    """Measure ``computer`` deterministically without requiring a running companion."""
    from local_operator.computer_use import state as computer_state

    saved = computer_state.advertisable
    computer_state.advertisable = lambda *args, **kwargs: True
    try:
        yield
    finally:
        computer_state.advertisable = saved


def build_real_tools(cwd: str, *, child: bool = False) -> list[AgentTool]:
    """The default tool set as a fully-capable session would advertise it.

    DETERMINISTIC across hosts: the count must not depend on whether the
    machine running the benchmark happens to have cmux, the desktop app, an
    image provider credential, a video provider credential, or an audio
    provider credential. See :func:`_forced_browser_backend`,
    :func:`_forced_console_backend`, :func:`_forced_image_backend`,
    :func:`_forced_video_backend` and :func:`_forced_audio_backend`. Callers
    that report a measurement should also report ``len()`` of this, so a drop
    below the full surface is visible rather than silent.
    """
    with (
        _forced_browser_backend(),
        _forced_console_backend(),
        _forced_image_backend(),
        _forced_video_backend(),
        _forced_audio_backend(),
        _forced_artifact_data_backend(),
        _forced_music_backend(),
        _forced_integrations_backend(),
        _forced_guard_backend(),
        _forced_places_backend(),
        _forced_computer_backend(),
    ):
        context = build_real_tool_context(cwd)
        if child:
            # A child can hold `sessions`, but Session.set_session_control never
            # binds the owner-only variant there. Measure its actual schema.
            context.session_control = None
        return registry.create_tools(context)


if __name__ == "__main__":  # pragma: no cover - developer convenience
    import os

    built = build_real_tools(os.getcwd())
    missing = sorted(set(registry.DEFAULT_TOOL_NAMES) - {t.name for t in built})
    print(f"built {len(built)} of {len(registry.DEFAULT_TOOL_NAMES)} default tools")
    print("  " + ", ".join(t.name for t in built))
    if missing:
        print(f"still gated off: {missing}")
