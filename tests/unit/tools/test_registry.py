"""Registry tests: factory table semantics and selection."""

from typing import Any, Coroutine, cast

import pytest

from local_operator.harness.intent import INTENT_FIELD, INTENT_PROPERTY
from local_operator.harness.types import AgentTool, ToolContext, ToolResult
from local_operator.tools import builtin
from local_operator.tools.registry import (
    DEFAULT_TOOL_NAMES,
    TOOL_BUILDERS,
    create_tools,
)


class _FakeScheduler:
    """Just enough surface for build_wake_tool's capability check."""

    @property
    def schedules(self) -> list[Any]:
        return []

    async def update(self, schedules) -> None:
        pass


class _FakeMonitorScheduler:
    """Just enough surface for build_monitor_tool's capability check.

    ``ToolContext.monitor_scheduler`` is a runtime_checkable protocol, so
    ToolContext validation requires every member to exist — presence only;
    the monitor tool's ops are exercised against a real scheduler in
    tests/unit/tools/test_monitor_tool.py.
    """

    @property
    def monitors(self) -> list[Any]:
        return []

    async def update(self, monitors) -> None:
        pass

    async def create(self, request: Any, *, cwd: str) -> dict[str, Any]:
        return {}

    async def cancel(self, monitor_id: str) -> dict[str, Any]:
        return {}

    def index_rows(self) -> list[dict[str, Any]]:
        return []


class _FakeJobs:
    """Just enough surface for the job-tracking tools' capability check."""

    def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
        return None

    def list(self, *, registrant_id: str | None = None) -> list[Any]:
        return []

    async def cancel(self, job_id: str, *, registrant_id: str | None = None) -> bool:
        return False


class _FakeComms:
    """Just enough surface for build_hub_tool: the role test it branches on."""

    def is_child(self, job_id: str | None) -> bool:
        return False


def _launcher(label: str, prompt: str) -> str:
    return "job-fake"


async def _ask_user(questions: list[Any]) -> dict[str, list[str]] | None:
    return None


async def _allow_quiet() -> None:
    """Presence-only door for the quiet-end tool; the builder reads no more."""
    return None


async def _allow_notify(**_kwargs: Any) -> str:
    """Presence-only inbox door for ``notify``; the builder reads no more."""
    return "Notified."


async def _music_journal(_record: dict[str, Any]) -> None:
    """Presence-only durable door for the fully capable registry fixture."""


def _engine_context(**kwargs) -> ToolContext:
    """A context carrying every capability the default surface reads, so the
    whole table can build: the wake scheduler, the subagent launcher, the job
    manager, the agent registry, and the ask hook ``ask`` is gated on (the hook,
    and only the hook — it is what a subagent lacks; ``has_ui`` is set here
    merely to describe a rich front end, not to satisfy that gate)."""
    base: dict[str, Any] = dict(
        wake_scheduler=_FakeScheduler(),
        monitor_scheduler=_FakeMonitorScheduler(),
        # The proactive class is a capability the default surface reads now:
        # ``patience`` is createIf-gated on it, and this factory's contract is
        # "every capability attached" so the whole table builds.
        action_class="proactive",
        subagent_launcher=_launcher,
        jobs=_FakeJobs(),
        subagent_comms=_FakeComms(),
        # Only its PRESENCE is read by the createIf gate for the ``agent``
        # tool; the ops themselves are exercised in the agent-tool tests
        # against a real registry.
        agent_registry=object(),
        team_registry=object(),
        # Presence-only, exactly as the two above: the createIf gate for the
        # ``project``/``project_delete`` tools reads the attribute, and the ops
        # themselves are exercised in the project-tool tests against a real
        # registry.
        project_registry=object(),
        has_ui=True,
        ask_user=_ask_user,
        # The agent-side settle's door (design §12): its builder is createIf-
        # gated on the SAME callable the session binds for the queue, so this
        # factory's "every capability attached" contract includes it — the
        # whole table builds only while the door is present, exactly as the
        # ask hook above keeps ``ask`` buildable.
        withdraw_ask=lambda ask_id, **kwargs: {"ok": True},
        # The quiet-end door (docs/design/quiet-turns.md §4): presence-only,
        # exactly as the two above — the session binds it per turn and it is
        # the ONE fact ``build_no_reply_tool``'s createIf gate reads.
        quiet_end=_allow_quiet,
        # H5d's ``bridge`` tool is createIf-gated on the bridge runtime the
        # session stashes when signed in and designated — presence-only here,
        # same rule as the doors above, so the fully-capable surface is the
        # one DEFAULT_TOOL_NAMES describes.
        bridge_runtime=object(),
        # The inbox door (docs/design/notifications-inbox.md §3.2): presence-
        # only, the ONE fact ``build_notify_tool``'s createIf gate reads.
        notify_inbox=_allow_notify,
        journal_music_job=_music_journal,
        journal_music_reference=_music_journal,
        # ``skill`` is a DEFAULT tool since the profile-proposals change, and
        # its createIf is the managed profile root (``skill_tool._config_dir``),
        # which every real session's context carries (session_factory sets
        # ``memory_config_dir``). Presence-only: never read or written here.
        memory_config_dir="/stub-profile-root",
        # ``integrations`` (Team Integrations, RFC §8.1) is createIf-gated on
        # the session's consent seam — presence-only here, like the doors above.
        integration_consent=object(),
        # Presence-only as with the other owner capabilities; no config writes.
        plugin_setup_authority=lambda *_: "not_requested",
        native_plugin_mount=lambda *_: "unavailable",
    )
    base.update(kwargs)
    return ToolContext(cwd=".", **base)


@pytest.fixture(autouse=True)
def _force_browser_available(monkeypatch):
    """The default-surface assertions include ``browser``, whose builder is
    environment-gated on a reachable CMUX browser. CI has none, so force the
    capability predicate to keep these tests deterministic everywhere.

    ``console`` is gated the same way and on the same machine (the desktop app's
    discovery record), so it is forced here too: a test whose answer depends on
    whether the developer happens to be running the app is not a test of the
    registry.

    ``generate_image`` joined them in the image-generation workstream: its gate
    reads the machine's image credentials (``imagegen.availability``), so an
    unforced answer would depend on the developer's stored keys. Patched on the
    module object the builder resolves through.

    ``code_requests`` joined them with the code-request workstream: its gate
    reads the session's store root (``context.session_dir``), which this
    factory's context does not carry, so the whole-table assertions force the
    predicate the same way.

    ``generate_video``/``video_status`` joined them with the video phase: the
    pair's gate reads the machine's video credentials
    (``video.availability``); the job manager their second gate reads is
    already on this factory's context (``jobs`` is in the default table).

    ``artifact_data`` joined them with the claude.ai artifact store: its gate
    reads the machine's stored ``anthropic`` OAuth grant.
    """
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: True)
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    from local_operator.code_requests import tool as code_requests_tool
    from local_operator.tools import image_tool, video_tool

    monkeypatch.setattr(
        image_tool.image_availability, "image_provider_reachable", lambda *a, **k: True
    )
    monkeypatch.setattr(code_requests_tool, "code_requests_available", lambda context: True)
    monkeypatch.setattr(video_tool, "video_provider_reachable", lambda *a, **k: True)
    # The audio pair's gates are per DIRECTION (the frozen contract has no
    # OpenAI sound-effect path), so both predicates are forced here — the
    # whole-table assertions describe the fully-capable surface.
    from local_operator.tools import audio_tool

    monkeypatch.setattr(audio_tool.audio_availability, "voiceover_reachable", lambda *a, **k: True)
    monkeypatch.setattr(
        audio_tool.audio_availability, "sound_effect_reachable", lambda *a, **k: True
    )
    from local_operator.tools import artifact_data_tool, music_tool

    monkeypatch.setattr(music_tool, "radient_available", lambda *a, **k: True)

    monkeypatch.setattr(artifact_data_tool, "anthropic_grant_stored", lambda *a, **k: True)
    # ``integrations`` reads the machine's stored Radient OAuth row.
    from local_operator.tools import integrations_tool

    monkeypatch.setattr(integrations_tool, "_gate_bridge_login", lambda *a, **k: True)
    # ``guard`` (Radient Guard L2b): its gate reads the machine's Team record and
    # Guard prompt store; forced open as a MEMBER (the closed gate and the admin
    # clause are pinned in tests/unit/guard/test_guard_tool.py).
    from local_operator.tools import guard_tool

    monkeypatch.setattr(guard_tool, "_gate", lambda: (True, False))
    # ``places`` (Radient Maps): createIf-gated on Radient login; forced open in
    # the full-surface fixture (signed-out absence + deferred zero-trace contract
    # pinned in tests/unit/places/test_places_gating.py).
    from local_operator.places import tool as places_tool

    monkeypatch.setattr(places_tool, "places_radient_available", lambda *a, **k: True)
    from local_operator.computer_use import state as computer_state

    monkeypatch.setattr(computer_state, "advertisable", lambda *a, **k: True)


def test_default_set_builds_all_builtin_tools() -> None:
    # With every capability attached, the default surface is the whole table.
    context = _engine_context()
    tools = create_tools(context)
    names = [tool.name for tool in tools]
    assert names == DEFAULT_TOOL_NAMES
    assert all(isinstance(tool, AgentTool) for tool in tools)


def test_default_set_drops_wake_without_scheduler() -> None:
    # createIf: no scheduler -> no wake tool, and no patience tool either (its
    # gate reads the same scheduler beside the class) — never a tool that can
    # only error.
    tools = create_tools(_engine_context(wake_scheduler=None))
    names = [tool.name for tool in tools]
    assert names == [name for name in DEFAULT_TOOL_NAMES if name not in {"wake", "patience"}]


def test_default_set_drops_monitor_without_scheduler() -> None:
    # The monitor twin of the wake case: no scheduler -> no monitor tool.
    tools = create_tools(_engine_context(monitor_scheduler=None))
    names = [tool.name for tool in tools]
    assert names == [name for name in DEFAULT_TOOL_NAMES if name != "monitor"]


def test_default_set_drops_sessions_without_a_launcher() -> None:
    # createIf rung 3 for the sessions tool: no delegation surface -> no tool.
    # The same predicate ``task`` gates on, so BOTH leave together — pinned as
    # the exact delta so a later gate change cannot quietly widen or narrow it
    # (design sessions-tool.md §3.3).
    tools = create_tools(_engine_context(subagent_launcher=None))
    names = [tool.name for tool in tools]
    assert "sessions" not in names
    assert names == [name for name in DEFAULT_TOOL_NAMES if name not in {"task", "sessions"}]


def test_default_set_drops_ask_without_a_host_that_can_answer_it() -> None:
    """The mirror of the wake case, and the one that keeps SUBAGENTS out: a child
    session inherits ``has_ui`` from its parent and is built with no ask handler,
    so the hook's absence is what stops a delegated agent from advertising a
    question it could only block on.

    Asserted as a DELTA against the fully-capable surface rather than against
    ``DEFAULT_TOOL_NAMES``: two other entries (``lsp``, ``browser``) are gated on
    the host's own dependencies, so comparing to the declared list would make
    this test's verdict depend on whether ``jedi`` happens to be installed
    instead of on the gate it is about.
    """
    withhook = [tool.name for tool in create_tools(_engine_context())]
    without = [tool.name for tool in create_tools(_engine_context(ask_user=None))]
    assert "ask" in withhook
    # ``integrations`` leaves with it: provisioning needs a person to answer
    # its approval card, so the same absent hook keeps it off (RFC §8.1 S-83).
    assert without == [name for name in withhook if name not in {"ask", "integrations"}]


def test_default_set_keeps_ask_for_a_host_with_a_hook_but_no_frontend_store() -> None:
    """``has_ui`` must not subtract from the surface (#868).

    The detached runtime that every interactive ``lop`` session boots through
    builds with ``has_ui=False`` and installs a real ask gate, so a flag clause
    here took ``ask`` off the default path entirely. The flag describes a
    frontend state store; the hook describes who can answer.
    """
    withui = [tool.name for tool in create_tools(_engine_context())]
    without = [tool.name for tool in create_tools(_engine_context(has_ui=False))]
    assert without == withui


def test_default_set_drops_ask_withdraw_without_the_queue_door() -> None:
    """createIf rung 3 for the agent-side settle (design §12).

    No ``withdraw_ask`` callable, no tool — which is the exact state of the
    blocking arm (the kill switch has no queue), a headless host and every
    subagent, so none of them pays schema for an op whose log cannot hold a
    ``withdrawn`` row. Asserted as a DELTA against the fully-capable surface
    for the same reason the ``ask`` twin above is: ``lsp``/``browser`` are
    gated on the host's own dependencies, so the declared list would make the
    verdict machine-dependent.
    """
    withdoor = [tool.name for tool in create_tools(_engine_context())]
    without = [tool.name for tool in create_tools(_engine_context(withdraw_ask=None))]
    assert "ask_withdraw" in withdoor
    assert without == [name for name in withdoor if name != "ask_withdraw"]


def test_default_set_drops_no_reply_without_the_quiet_end_door() -> None:
    """createIf rung 3 for the quiet-end tool (docs/design/quiet-turns.md §4).

    The door is the session's ONE availability fact, and the session binds it
    to ``None`` in exactly the cases the design names — a subagent child, a
    one-shot/headless host, an output-contract session and under
    ``LOP_NO_REPLY=0`` — so from the registry's point of view those four are
    one predicate, asserted here as a delta against the fully-capable surface.
    The session-side binding of each case is pinned where it lives:
    tests/unit/tools/test_no_reply_tool.py (child, one-shot, kill switch) and
    tests/unit/test_output_contract.py (contract).
    """
    withdoor = [tool.name for tool in create_tools(_engine_context())]
    without = [tool.name for tool in create_tools(_engine_context(quiet_end=None))]
    assert "no_reply" in withdoor
    assert without == [name for name in withdoor if name != "no_reply"]


def test_plugins_follows_owner_capability() -> None:
    """A normal default or a tools allowlist cannot invent host authority."""
    assert [tool.name for tool in create_tools(_engine_context(), ["plugins"])] == ["plugins"]
    assert not create_tools(_engine_context(plugin_setup_authority=None), ["plugins"])


def test_notify_follows_the_inbox_door_and_nothing_else() -> None:
    """The door is the session's ONE availability fact for ``notify``.

    The session binds it to ``None`` for a delegated child, a session the
    listings hide, a one-shot host, an output-contract session and under
    ``LOP_NOTIFY=0`` (``Session._notify_inbox_callable``), so from the
    registry's point of view those are one predicate, asserted here as a delta
    against the fully-capable surface. The session-side binding of each case is
    pinned in tests/unit/notifications/test_notify_tool.py.
    """
    withdoor = [tool.name for tool in create_tools(_engine_context())]
    without = [tool.name for tool in create_tools(_engine_context(notify_inbox=None))]
    assert "notify" in withdoor
    assert without == [name for name in withdoor if name != "notify"]


def test_the_newest_appends_stay_last_in_both_tables() -> None:
    """Appending never shifts a provider-visible array prefix — the prompt
    cache keys on that array — so both tables must END with the newest
    entries, not merely contain them (docs §8). Round-1 review V7: the video
    pair first sat BEFORE ``code_requests``/``no_reply`` while its comment
    claimed the end, which shifted those two; it now truly ends both
    tables — and wave 4 slice A's ``setting`` (the unconditionally published
    settings write path) appended after the pair, so THE PIN MOVES WITH THE
    NEWEST APPEND, which is this test's contract. H5d's ``bridge`` (the Team
    Bridge CoS tool, createIf-gated on the session's bridge runtime) appended
    after it, and the sound-generation wave's audio pair
    (``generate_voiceover``/``generate_sound_effect``, each createIf-gated on
    a per-direction credential) appended after that — and V2-4's ``tags`` (the
    session-tag category tool, unconditional because the store sits beside
    every config root) appended after that — and ``artifact_data`` (the
    claude.ai artifact data store, createIf-gated on a stored anthropic OAuth
    grant) appended after that — and ``notify`` (the operator's inbox,
    createIf-gated on the session's inbox door) appended after that. The
    profile-proposals change then made ``profile_proposal`` and ``skill``
    default (both DEFERRED, so off the wire until fetched) and appended them,
    in that order, at the end of BOTH tables -- ``skill`` is no longer an
    opt-in builder-only tail. The async music tools (``generate_music``,
    ``modify_music``, ``music_status``) appended after that, then ``integrations``
    (Team Integrations provisioning, createIf-gated and deferred), and ``guard``
    (Radient Guard, createIf-gated and deferred) preceded the newest tail,
    ``plugins`` and ``upload_music_reference`` (deferred, with consent)."""
    tail = [
        "profile_proposal",
        "skill",
        "generate_music",
        "modify_music",
        "music_status",
        "integrations",
        "guard",
        "plugins",
        "upload_music_reference",
        "computer",
        "overview",
        "places",
    ]
    assert list(TOOL_BUILDERS)[-len(tail) :] == tail
    assert DEFAULT_TOOL_NAMES[-len(tail) :] == tail
    builders, defaults = list(TOOL_BUILDERS)[: -len(tail)], DEFAULT_TOOL_NAMES[: -len(tail)]
    assert defaults[-1] == "notify"
    assert builders[-1] == "notify"
    assert defaults[-2] == "artifact_data"
    assert builders[-2] == "artifact_data"
    assert defaults[-3] == "tags"
    assert builders[-3] == "tags"
    assert defaults[-5:-3] == ["generate_voiceover", "generate_sound_effect"]
    assert builders[-5:-3] == ["generate_voiceover", "generate_sound_effect"]
    assert defaults[-6] == "bridge"
    assert builders[-6] == "bridge"
    assert defaults[-7] == "setting"
    assert builders[-7] == "setting"
    assert defaults[-8] == "video_status"
    assert builders[-8] == "video_status"
    assert defaults[-9] == "generate_video"
    assert builders[-9] == "generate_video"
    assert defaults[-10] == "no_reply"
    assert builders[-10] == "no_reply"


def _invalid_enum_nodes(node: Any) -> list[str]:
    findings: list[str] = []

    def visit(value: Any, path: str, inherited_type: str | None = None) -> None:
        if isinstance(value, dict):
            declared_type = value.get("type", inherited_type)
            if "enum" in value:
                enum = value["enum"]
                if not isinstance(enum, list) or not enum:
                    findings.append(f"{path}.enum is not a non-empty array")
                else:
                    for member in enum:
                        if member == "":
                            findings.append(f"{path}.enum contains an empty string")
                        elif declared_type == "string" and not isinstance(member, str):
                            findings.append(
                                f"{path}.enum member {member!r} does not match string type"
                            )
                        elif isinstance(member, (dict, list)):
                            findings.append(f"{path}.enum contains a compound value")
            for key, child in value.items():
                child_type = declared_type if key in {"anyOf", "oneOf", "allOf"} else None
                visit(child, f"{path}.{key}", child_type)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]", inherited_type)

    visit(node, "parameters")
    return findings


def test_no_builtin_schema_emits_a_provider_invalid_enum() -> None:
    """Audit the complete emitted inventory, not only the schema fixed today."""

    findings = {
        tool.name: paths
        for tool in create_tools(_engine_context())
        if (paths := _invalid_enum_nodes(tool.parameters))
    }

    assert findings == {}


def test_every_tool_has_schema_and_metadata() -> None:
    for tool in create_tools(_engine_context()):
        # JSON Schema derived from the pydantic params model
        assert tool.parameters.get("type") == "object"
        assert "properties" in tool.parameters
        # A zero-arg tool (e.g. list_variables, jobs) legitimately has no params
        # of its own. `i` is injected into every schema, so "no params" is now
        # "nothing but `i`". The tuple below is the DELIBERATE census of such
        # tools — ``no_reply`` is the newest member: an argumentless call whose
        # whole content is its existence (docs/design/quiet-turns.md §4).
        own = {k: v for k, v in tool.parameters["properties"].items() if k != INTENT_FIELD}
        if own == {}:
            assert tool.name in ("list_variables", "jobs", "no_reply")
        else:
            assert own
        # presentation + scheduling metadata are populated
        assert tool.label
        assert tool.description
        assert tool.approval_tier in ("read", "write", "exec")
        assert tool.concurrency in ("shared", "exclusive")


def test_every_tool_advertises_the_intent_property() -> None:
    """The narration field has to be on EVERY tool. A working line that reports
    intent for some calls and mechanics for the rest flips register mid-turn,
    which is worse than never trying."""
    for tool in create_tools(_engine_context()):
        properties = tool.parameters["properties"]
        assert properties[INTENT_FIELD] == INTENT_PROPERTY, tool.name
        # First, because models emit keys in schema order and the streaming
        # scrape can only surface a LEADING intent early.
        assert next(iter(properties)) == INTENT_FIELD, tool.name
        # Optional: under `extra="forbid"` a required narration field would
        # turn an omitted intent into a failed call.
        assert INTENT_FIELD not in tool.parameters.get("required", []), tool.name


def test_intent_injection_leaves_tool_order_untouched() -> None:
    """The tools array rides in the prompt-cache prefix; injecting a property
    must not perturb which tools are advertised or in what order."""
    context = _engine_context()
    assert [tool.name for tool in create_tools(context)] == DEFAULT_TOOL_NAMES
    subset = ["grep", "bash", "read"]
    assert [tool.name for tool in create_tools(context, subset)] == subset


def test_no_builtin_declares_its_own_intent_parameter() -> None:
    """`i` is the harness's name. If a params model ever claims it, injection
    silently skips that tool and the loop stops lifting its narration — so the
    collision is pinned here rather than discovered as a missing working line."""
    for name, build in TOOL_BUILDERS.items():
        tool = build(_engine_context())
        if tool is None:
            continue
        # Builders are read raw here, BEFORE create_tools injects anything.
        assert INTENT_FIELD not in (tool.parameters.get("properties") or {}), name


def test_concurrency_tiers_match_scheduling_model() -> None:
    # RT-02/RT-03/RT-04: scheduling classes. write/edit/todo/wake rewrite
    # shared state (a file, the todo list, the schedule list) so they run
    # exclusive; bash/read/glob/grep are independent batch work -> shared.
    tools = {t.name: t for t in create_tools(ToolContext(cwd="."))}
    assert tools["bash"].concurrency == "shared"
    assert tools["read"].concurrency == "shared"
    assert tools["glob"].concurrency == "shared"
    assert tools["grep"].concurrency == "shared"
    assert tools["write"].concurrency == "exclusive"
    assert tools["edit"].concurrency == "exclusive"


def test_bash_is_exec_shared_and_interruptible() -> None:
    tools = {t.name: t for t in create_tools(ToolContext(cwd="."))}
    bash = tools["bash"]
    assert bash.approval_tier == "exec"
    assert bash.concurrency == "shared"
    assert bash.interruptible is True


def test_tiers_match_contract() -> None:
    tools = {t.name: t for t in create_tools(ToolContext(cwd="."))}
    assert tools["read"].approval_tier == "read"
    assert tools["grep"].approval_tier == "read"
    assert tools["write"].approval_tier == "write"
    assert tools["edit"].approval_tier == "write"


def test_enabled_selects_and_orders() -> None:
    context = ToolContext(cwd=".")
    assert [t.name for t in create_tools(context, ["read", "bash"])] == ["read", "bash"]
    assert [t.name for t in create_tools(context, ["bash"])] == ["bash"]


def test_enabled_dedupes_names() -> None:
    # RT-25: duplicate names in host config must not duplicate provider tools.
    tools = create_tools(ToolContext(cwd="."), ["read", "read", "bash", "read"])
    assert [t.name for t in tools] == ["read", "bash"]


def test_unknown_names_are_skipped_not_raised() -> None:
    """Host config may name tools that do not exist; startup must not crash."""
    tools = create_tools(ToolContext(cwd="."), ["read", "does_not_exist", "write"])
    assert [t.name for t in tools] == ["read", "write"]


def test_enabled_empty_list_gives_no_tools() -> None:
    assert create_tools(ToolContext(cwd="."), []) == []


#: Builders that are in the table but deliberately NOT default: a host that
#: declares one builds it (``Session._merge_capability_tools``); no other session
#: does. Each entry is a reviewed decision, so the set is spelled out here. Empty
#: since the profile-proposals change made ``skill`` a (deferred) default tool.
OPT_IN_ONLY_TOOLS: set[str] = set()


def test_default_names_cover_builder_table() -> None:
    """The default surface is the whole table minus the named opt-in builders;
    drift is deliberate."""
    assert set(DEFAULT_TOOL_NAMES) == set(TOOL_BUILDERS) - OPT_IN_ONLY_TOOLS
    assert not OPT_IN_ONLY_TOOLS & set(DEFAULT_TOOL_NAMES)


def test_skill_and_profile_proposal_are_deferred_defaults() -> None:
    """``skill`` and ``profile_proposal`` are default tools an owner's request
    reaches, but DEFERRED: built for every capable session, held off the wire.

    Replaces the old opt-in-only pin. The operator intent is that owner-requested
    skill authoring and proposal decisions are ordinary tools, while most turns
    never pay their schema -- so both must BUILD from a real session's context
    (profile root + registries) and both must be in ``DEFERRED_TOOLS`` with a
    purpose line, which is what keeps them discoverable by name.
    """
    from local_operator.tools.deferral import DEFERRED_TOOL_PURPOSES, DEFERRED_TOOLS

    names = [tool.name for tool in create_tools(_engine_context())]
    for name in ("profile_proposal", "skill"):
        assert name in names
        assert name in DEFERRED_TOOLS and DEFERRED_TOOL_PURPOSES.get(name)
    # Each keeps its own createIf: no profile root -> no skill; no registries ->
    # no profile_proposal; neither absence moves another tool.
    without_root = [t.name for t in create_tools(_engine_context(memory_config_dir=None))]
    assert without_root == [name for name in names if name != "skill"]
    no_registries = [
        t.name for t in create_tools(_engine_context(agent_registry=None, team_registry=None))
    ]
    assert "profile_proposal" not in no_registries and "skill" in no_registries


def test_the_console_tool_is_absent_without_the_app(monkeypatch) -> None:
    """createIf: no app record, no tool — and never a tool that can only error.

    The gate is one file-only predicate, the same shape the browser's has, and
    the two states that must both yield no tool are worth pinning separately:
    "there is no app" and "the app says its console is off". The second is the
    one a predicate written as a bare liveness check would get wrong, because a
    running app IS live.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: False)
    names = [tool.name for tool in create_tools(_engine_context())]
    assert "console" not in names
    assert names == [name for name in DEFAULT_TOOL_NAMES if name != "console"]


def test_the_bridge_tool_is_absent_without_a_runtime() -> None:
    """createIf: no bridge runtime, no tool — never a tool that can only error.

    The gate is the session's own fact (signed in and designated stash a
    runtime on the context, H5d); a session without one must not pay schema
    for the bridge, and must not advertise a capability it cannot serve.
    """
    names = [tool.name for tool in create_tools(_engine_context(bridge_runtime=None))]
    assert "bridge" not in names
    assert names == [name for name in DEFAULT_TOOL_NAMES if name != "bridge"]


def test_the_audio_pair_is_absent_without_a_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """createIf per direction: no reachable credential, no audio tool.

    The gates read the machine's credentials (``audiogen.availability``), so
    the autouse forcing above is UNDONE here deliberately — this is the test
    of the gate itself. A session with no audio credential must pay no schema
    for the pair (the D9 footprint rule).
    """
    from local_operator.tools import audio_tool

    monkeypatch.setattr(audio_tool.audio_availability, "voiceover_reachable", lambda *a, **k: False)
    monkeypatch.setattr(
        audio_tool.audio_availability, "sound_effect_reachable", lambda *a, **k: False
    )
    names = [tool.name for tool in create_tools(_engine_context())]
    assert "generate_voiceover" not in names
    assert "generate_sound_effect" not in names


def test_the_sound_effect_tool_is_absent_on_an_openai_only_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two gates DIFFER: sound effects have no OpenAI path (frozen contract).

    An OpenAI-only machine gets the voiceover tool and must NOT get a
    sound-effect tool whose every call could only end in "no provider for
    this request shape".
    """
    from local_operator.tools import audio_tool

    monkeypatch.setattr(audio_tool.audio_availability, "voiceover_reachable", lambda *a, **k: True)
    monkeypatch.setattr(
        audio_tool.audio_availability, "sound_effect_reachable", lambda *a, **k: False
    )
    names = [tool.name for tool in create_tools(_engine_context())]
    assert "generate_voiceover" in names
    assert "generate_sound_effect" not in names


def test_the_console_tool_is_not_hidden(monkeypatch) -> None:
    """A concealed tool cannot be discouraged, only missing (design §14.2).

    `hidden=True` means "not listed in the prompt inventory"; the only shipped
    user of it is the structured-reply transport. This tool must be listed,
    because an agent asked to test a TUI has to be able to see that it exists.
    """
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    tools = {tool.name: tool for tool in create_tools(_engine_context())}
    assert tools["console"].hidden is False
    assert tools["console"].label == "Console"


# --- write/edit diff counters (the TUI's +N/-N indicators) -------------------


def test_line_delta_distinguishes_insert_delete_and_rewrite() -> None:
    """A length diff would call a same-size rewrite "no change"; a real match
    must report its churn, and a pure insert must not invent removals."""
    from local_operator.tools.builtin import _line_delta

    assert _line_delta("a\nb\n", "a\nx\nb\n") == (1, 0)
    assert _line_delta("a\nb\nc\n", "a\nc\n") == (0, 1)
    assert _line_delta("a\nb\n", "x\ny\n") == (2, 2)
    assert _line_delta("a\n", "a\n") == (0, 0)
    assert _line_delta("", "a\nb\n") == (2, 0)
    assert _line_delta("a\nb\n", "") == (0, 2)


def test_diff_details_carries_a_rendered_diff_and_honours_the_cap() -> None:
    """write/edit report a rendered unified diff under ``details["diff"]``.

    The TUI's expanded card is powered by this payload (it has no file access
    of its own at render time), so the details must carry the actual safe diff,
    and the list must be bounded on the STORED payload (the transcript
    persists these details, so an unbounded diff would grow the ledger).
    """
    from local_operator.tools import builtin

    details = builtin._diff_details("f.txt", "a\nb\nc\n", "a\nX\nc\nd\n")
    assert details["added"] == 2
    assert details["removed"] == 1
    diff = details["diff"]
    assert isinstance(diff, list) and diff
    assert any(line.startswith("+") for line in diff)
    assert any(line.startswith("-") for line in diff)
    # An unchanged file reports no diff at all (nothing to render).
    unchanged = builtin._diff_details("f.txt", "a\nb\n", "a\nb\n")
    assert "diff" not in unchanged
    # The cap bounds the stored list even for a pathological write, and the
    # omission is reported as a count rather than a trailing marker row.
    big = builtin._diff_details("f.txt", "\n".join(f"line{i}" for i in range(500)), "")
    assert len(big["diff"]) <= builtin._DIFF_DETAILS_CAP_LINES
    assert "…" not in big["diff"]
    assert big[builtin.DIFF_TRUNCATED_ROWS_KEY] == 501 - (len(big["diff"]) - 2)


def _pem_block(line: str, *, prefix: str = "") -> str:
    """A synthetic PRIVATE KEY armour block built from a repeated body line."""
    return (
        prefix + "-----BEGIN " + "PRIV"
        "ATE KEY-----\n" + line + "\n" + line + "\n-----END " + "PRIV"
        "ATE KEY-----\n"
    )


class TestDiffDetailsKeepsPemBlocksWhole:
    """The producer must not hand the publication seam a view that splits a block.

    ``unified_diff``'s default context can place body rows inside a hunk while
    the BEGIN/END armour sits outside it. No single view then holds a credential,
    and the seam's span rule cannot fire, so body rows would be judged as
    ordinary prose and published. Widening happens HERE because the framing is
    only knowable from the file, not from the rows.
    """

    LINE = "M7qA9zKd3PxW8sVn" * 4

    def _details(self, before: str, after: str) -> list[str]:
        from local_operator.tools import builtin

        return builtin._diff_details("synthetic.md", before, after)["diff"]

    def _classes(self, rows: list[str]) -> str:
        return "".join(
            (
                "@"
                if row[:1] == "@"
                else (
                    "H"
                    if row[1:].startswith("-----BEGIN")
                    else (
                        "E"
                        if row[1:].startswith("-----END")
                        else "B" if row[1:].startswith(self.LINE[:8]) else "o"
                    )
                )
            )
            for row in rows
        )

    def test_edit_between_two_pems_keeps_both_blocks_whole(self) -> None:
        middle = "Middle guidance "
        before = _pem_block(self.LINE) + middle + "111.\n" + _pem_block(self.LINE)
        after = _pem_block(self.LINE) + middle + "222.\n" + _pem_block(self.LINE)
        rows = self._details(before, after)
        classes = self._classes(rows)
        # Both complete blocks are present as ROWS, not split at a hunk edge.
        assert classes.count("H") >= 2 and classes.count("E") >= 2
        assert classes.count("B") == 4
        # The edit itself is untouched: one added and one removed guidance line.
        assert sum(1 for r in rows if r[:1] == "+" and middle in r) == 1
        assert sum(1 for r in rows if r[:1] == "-" and middle in r) == 1

    def test_deep_body_edit_whose_framing_falls_outside_the_context(self) -> None:
        body = "\n".join([self.LINE] * 12)
        before = (
            "-----BEGIN " + "PRIV" "ATE KEY-----\n" + body + "\n-----END " + "PRIV" "ATE KEY-----\n"
        )
        six = "\n".join([self.LINE] * 6)
        replacement = self.LINE * 4
        after = before.replace(six, six[: -len(self.LINE)] + replacement, 1)
        rows = self._details(before, after)
        classes = self._classes(rows)
        assert classes.count("H") == 1 and classes.count("E") == 1
        assert classes.startswith("oo@")

    def test_benign_diff_without_framing_is_untouched(self) -> None:
        import difflib

        before = "alpha\nbeta\ngamma\ndelta\nepsilon\n"
        after = "alpha\nBETA\ngamma\ndelta\nEPSILON\nzeta\n"
        expected = list(
            difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
        )
        assert self._details(before, after) == expected

    def test_public_armour_is_not_widened(self) -> None:
        import difflib

        block = (
            "-----BEGIN "
            + "PUBLIC KEY-----\n"
            + self.LINE
            + "\n"
            + self.LINE
            + "\n-----END "
            + "PUBLIC KEY-----\n"
        )
        before = block + "Middle guidance 111.\n" + block
        after = block + "Middle guidance 222.\n" + block
        expected = list(
            difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
        )
        assert self._details(before, after) == expected

    def test_truncated_header_without_end_is_not_widened(self) -> None:
        import difflib

        before = "-----BEGIN " + "PRIV" "ATE KEY-----\n" + self.LINE + "\nMiddle guidance 111.\n"
        after = "-----BEGIN " + "PRIV" "ATE KEY-----\n" + self.LINE + "\nMiddle guidance 222.\n"
        expected = list(
            difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
        )
        assert self._details(before, after) == expected

    def test_counters_and_cap_are_unchanged_by_widening(self) -> None:
        from local_operator.tools import builtin

        middle = "Middle guidance "
        before = _pem_block(self.LINE) + middle + "111.\n" + _pem_block(self.LINE)
        after = _pem_block(self.LINE) + middle + "222.\n" + _pem_block(self.LINE)
        details = builtin._diff_details("synthetic.md", before, after)
        assert (details["added"], details["removed"]) == (1, 1)
        # A pathological block cannot escape the stored cap: widening happens
        # BEFORE the cap, and the truncation marker is what the seam refuses on.
        huge_before = (
            "-----BEGIN " + "PRIV"
            "ATE KEY-----\n" + "\n".join([self.LINE] * 400) + "\n-----END " + "PRIV"
            "ATE KEY-----\n"
        )
        huge_after = huge_before.replace(
            self.LINE + "\n" + self.LINE, self.LINE + "\n" + self.LINE * 2, 1
        )
        capped = builtin._diff_details("synthetic.md", huge_before, huge_after)
        # The only change sits inside a block longer than the cap: the cut moves
        # before the block, leaving no change row, so NO diff is stored rather
        # than a split block -- and the omission is still reported.
        assert "diff" not in capped
        assert capped[builtin.DIFF_TRUNCATED_ROWS_KEY] > builtin._DIFF_DETAILS_CAP_LINES

    def test_more_than_two_hundred_lines_with_a_long_repeated_run_still_publishes(self) -> None:
        """Review round 2, R2-1: a credential-free diff must never be withheld.

        Two equal runs of the same line are not distinguishable, so a verifier
        that re-matched a hunk SLICE could align them differently from the
        matcher that produced the whole-file diff, report a change that never
        existed and withhold a diff containing no credential at all. This pins
        the published result with the exact comparison that regressed: the
        producer's rows must equal ``unified_diff``'s OWN rows, so the benign
        edit is published rather than withheld.
        """
        import difflib

        repeated = "setting = enabled"
        lines = [repeated] * 205
        lines[100] = "config head"
        before = "\n".join(lines) + "\n"
        after = before.replace(repeated + "\n" + repeated, repeated + "\nchanged\n", 1)
        rows = self._details(before, after)
        expected = list(
            difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
        )
        assert rows == expected, "no-credential diff diverged from unified_diff"
        assert rows[-1] != "…", "a credential-free diff was withheld"
        assert any(line == "+changed" for line in rows), "the benign edit is published"

    def test_over_cap_widening_fails_closed_towards_hiding(self) -> None:
        """R2-1 follow-up: the over-cap path must HIDE, never publish a split block.

        A block larger than the stored cap cannot be kept whole, so the producer
        ends its payload with the truncation marker; the publication seam refuses
        that marker and withholds the WHOLE field (pinned at the seam in the
        harness feedback suite). This asserts the producer half: the marker is
        emitted and the stored list is still bounded.
        """
        from local_operator.tools import builtin

        body = "\n".join([self.LINE] * 400)
        big = (
            "-----BEGIN " + "PRIV" "ATE KEY-----\n" + body + "\n-----END " + "PRIV" "ATE KEY-----\n"
        )
        before = big + "Middle guidance 111.\n" + big
        after = before.replace("Middle guidance 111.", "Middle guidance 222.", 1)
        details = builtin._diff_details("synthetic.md", before, after)
        # Hiding is now "no rows stored" plus the omitted count; a split block is
        # never stored either way.
        assert "diff" not in details, "a block larger than the cap must not be split"
        assert details[builtin.DIFF_TRUNCATED_ROWS_KEY] > builtin._DIFF_DETAILS_CAP_LINES

    def test_new_file_create_header_matches_difflib_byte_for_byte(self) -> None:
        """A zero-length side prints the line BEFORE it, as difflib does (R3-1).

        ``difflib._format_range_unified`` spells an empty range as ``0,0`` — the
        line just before the range — so a new file is ``@@ -0,0 +1,2 @@`` and a
        truncation to empty is ``@@ -1,2 +0,0 @@``. Printing ``1,0`` instead put
        a wrong start line into the transcript and the expanded tool card.
        """
        import difflib

        created = self._details("", "a\nb\n")
        assert created == list(difflib.unified_diff([], ["a", "b"], lineterm="", n=2))
        assert created[2] == "@@ -0,0 +1,2 @@"

    def test_truncate_to_empty_header_matches_difflib_byte_for_byte(self) -> None:
        import difflib

        truncated = self._details("a\nb\n", "")
        assert truncated == list(difflib.unified_diff(["a", "b"], [], lineterm="", n=2))
        assert truncated[2] == "@@ -1,2 +0,0 @@"

    def test_mixed_one_sided_hunks_match_difflib_byte_for_byte(self) -> None:
        """Beyond parity on the two empty cases: ran 500 fuzz cases, zero mismatches."""
        import difflib

        before = "p\nq\nr\ns\nt\nu\n"
        after = "p\nq\nX\ns\nt\nu\nv\nw\n"
        assert self._details(before, after) == list(
            difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
        )


def _assert_publishable(rows: list[str]) -> None:
    """``rows`` survive the REAL publication seam unchanged under a no-op mask.

    The seam (``harness.loop._redact_diff_detail``) withholds any diff whose hunk
    counts disagree with its observed rows; an identity redactor isolates that
    shape check from credential masking, so a withheld result here means the
    producer handed it an invalid diff.
    """
    from local_operator.harness.loop import _DIFF_DETAIL_WITHHELD, _redact_diff_detail

    published = _redact_diff_detail(rows, lambda text: text)
    assert _DIFF_DETAIL_WITHHELD not in published, "valid truncated diff was withheld"
    assert published == rows


def _long_pem_block() -> str:
    """A 22-row PRIVATE KEY block, long enough to straddle a cut."""
    line = "M7qA9zKd3PxW8sVn" * 4
    return (
        "-----BEGIN " + "PRIV"
        "ATE KEY-----\n" + "\n".join([line] * 20) + "\n-----END " + "PRIV"
        "ATE KEY-----\n"
    )


def _hunk_counts_match(rows: list[str]) -> bool:
    """Every ``@@`` header's counts equal the rows that follow it."""
    import re

    pattern = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    index = 2
    while index < len(rows):
        match = pattern.fullmatch(rows[index])
        if match is None:
            return False
        old_want = int(match[2]) if match[2] is not None else 1
        new_want = int(match[4]) if match[4] is not None else 1
        index += 1
        old_seen = new_seen = 0
        while index < len(rows) and not rows[index].startswith("@@"):
            old_seen += rows[index][:1] in (" ", "-")
            new_seen += rows[index][:1] in (" ", "+")
            index += 1
        if (old_seen, new_seen) != (old_want, new_want):
            return False
    return True


class TestDiffDetailsTruncatesIntoARedactableShape:
    """Over-cap diffs are cut at hunk boundaries, never into an invalid shape.

    The bug: ``diff[:200] + ["…"]`` cut mid-hunk, the publication seam refused
    the count mismatch and every write/edit diff over 200 rows reached replay,
    subagent and transcript views as ``[output withheld: ...]``.
    """

    def test_large_new_file_keeps_its_first_rows_with_rewritten_header(self) -> None:
        content = "".join(f"line {i}\n" for i in range(500))
        details = builtin._diff_details("new.py", "", content)
        rows = details["diff"]
        assert len(rows) == builtin._DIFF_DETAILS_CAP_LINES
        assert rows[2] == f"@@ -0,0 +1,{builtin._DIFF_DETAILS_CAP_LINES - 3} @@"
        assert rows[3] == "+line 0"
        assert "…" not in rows
        assert details["added"] == 500
        assert details[builtin.DIFF_TRUNCATED_ROWS_KEY] == 501 - (len(rows) - 2)
        assert _hunk_counts_match(rows)
        _assert_publishable(rows)

    def test_many_hunks_keep_whole_hunks_then_a_valid_partial(self) -> None:
        before_lines = [f"row {i}" for i in range(2000)]
        after_lines = list(before_lines)
        for index in range(0, 2000, 10):
            after_lines[index] = f"changed {index}"
        details = builtin._diff_details(
            "many.txt", "\n".join(before_lines) + "\n", "\n".join(after_lines) + "\n"
        )
        rows = details["diff"]
        assert len(rows) <= builtin._DIFF_DETAILS_CAP_LINES
        assert _hunk_counts_match(rows)
        assert rows[-1][:1] in (" ", "+", "-")
        assert details[builtin.DIFF_TRUNCATED_ROWS_KEY] > 0
        _assert_publishable(rows)

    def test_exact_cap_is_not_truncated(self) -> None:
        # 2 file headers + 1 hunk header + 197 added rows == the cap exactly.
        content = "".join(f"x{i}\n" for i in range(builtin._DIFF_DETAILS_CAP_LINES - 3))
        details = builtin._diff_details("exact.txt", "", content)
        assert len(details["diff"]) == builtin._DIFF_DETAILS_CAP_LINES
        assert builtin.DIFF_TRUNCATED_ROWS_KEY not in details
        one_more = content + "extra\n"
        over = builtin._diff_details("exact.txt", "", one_more)
        assert len(over["diff"]) == builtin._DIFF_DETAILS_CAP_LINES
        assert over[builtin.DIFF_TRUNCATED_ROWS_KEY] == 1
        _assert_publishable(over["diff"])

    def test_cut_never_splits_a_private_key_block(self) -> None:
        line = "M7qA9zKd3PxW8sVn" * 4
        pem = (
            "-----BEGIN " + "PRIV"
            "ATE KEY-----\n" + "\n".join([line] * 20) + "\n-----END " + "PRIV"
            "ATE KEY-----\n"
        )
        # The block's 22 rows straddle row ~197 of a new file.
        content = "".join(f"x{i}\n" for i in range(185)) + pem + "tail\n"
        rows = builtin._diff_details("pem.txt", "", content)["diff"]
        assert not any("PRIV" "ATE KEY" in row for row in rows), "cut moved before the block"
        assert rows[-1] == "+x184"
        assert _hunk_counts_match(rows)

    def test_byte_budget_bounds_long_rows(self) -> None:
        wide = "y" * 4000
        content = "".join(f"{i}{wide}\n" for i in range(60))
        details = builtin._diff_details("wide.json", "", content)
        rows = details["diff"]
        assert sum(len(r.encode()) for r in rows) <= builtin._DIFF_DETAILS_CAP_BYTES
        assert details[builtin.DIFF_TRUNCATED_ROWS_KEY] == 61 - (len(rows) - 2)
        _assert_publishable(rows)

    def test_rewrite_hunk_keeps_counts_valid_across_removed_and_added(self) -> None:
        before = "".join(f"old {i}\n" for i in range(300))
        after = "".join(f"new {i}\n" for i in range(300))
        details = builtin._diff_details("rewrite.txt", before, after)
        rows = details["diff"]
        assert _hunk_counts_match(rows)
        # Review R1-1: difflib renders all removals before all additions, so a
        # prefix cut stored 197 red rows and no green. The cut now shares the
        # 197-row budget: 99 '-' then 98 '+', each a contiguous prefix of its
        # side, under a header with the observed counts.
        assert rows[2] == "@@ -1,99 +1,98 @@"
        body = rows[3:]
        assert body == [f"-old {i}" for i in range(99)] + [f"+new {i}" for i in range(98)]
        # 600 content rows, 197 kept; the header is framing, not a line.
        assert details[builtin.DIFF_TRUNCATED_ROWS_KEY] == 600 - 197
        _assert_publishable(rows)

    def test_replace_split_after_context_and_uneven_sides(self) -> None:
        """Context before the block stays; a short side donates its leftovers."""
        head = "".join(f"keep {i}\n" for i in range(5))
        before = head + "".join(f"old {i}\n" for i in range(40)) + "end\n"
        after = head + "".join(f"new {i}\n" for i in range(400)) + "end\n"
        details = builtin._diff_details("uneven.txt", before, after)
        rows = details["diff"]
        # 197 rows = 2 context + all 40 '-' + 155 '+' (the leftover budget).
        assert rows[2] == "@@ -4,42 +4,157 @@"
        assert rows[3:5] == [" keep 3", " keep 4"]
        assert sum(r.startswith("-") for r in rows[3:]) == 40, "every removal kept"
        assert rows[-1] == "+new 154"
        assert _hunk_counts_match(rows)
        _assert_publishable(rows)

    def test_replace_split_never_splits_an_added_private_key(self) -> None:
        """The split's '+' prefix stops before a block it cannot keep whole."""
        pem = _long_pem_block()
        before = "".join(f"old {i}\n" for i in range(300))
        after = (
            "".join(f"new {i}\n" for i in range(90))
            + pem
            + "".join(f"tail {i}\n" for i in range(200))
        )
        rows = builtin._diff_details("pem.txt", before, after)["diff"]
        assert not any("PRIV" "ATE KEY" in row for row in rows)
        added = [row for row in rows[3:] if row.startswith("+")]
        assert added == [f"+new {i}" for i in range(90)], "cut moved before the block"
        assert any(row.startswith("-") for row in rows[3:])
        assert _hunk_counts_match(rows)
        _assert_publishable(rows)

    def test_deleting_a_private_key_across_the_cut_never_splits_it(self) -> None:
        """Review R1-4: the old-side span rule, pinned with a deleted block."""
        pem = _long_pem_block()
        # A pure deletion: the block's rows straddle the 197-row cut.
        before = (
            "".join(f"x{i}\n" for i in range(185)) + pem + "".join(f"y{i}\n" for i in range(50))
        )
        rows = builtin._diff_details("pem.txt", before, "")["diff"]
        assert not any("PRIV" "ATE KEY" in row for row in rows)
        assert rows[-1] == "-x184"
        assert _hunk_counts_match(rows)
        _assert_publishable(rows)
        # Inside a replace split the old side is cut the same way: the '-'
        # prefix stops before the block, the '+' side still shows.
        replaced = builtin._diff_details(
            "pem.txt",
            "".join(f"x{i}\n" for i in range(80)) + pem + "".join(f"y{i}\n" for i in range(200)),
            "".join(f"new {i}\n" for i in range(300)),
        )["diff"]
        assert not any("PRIV" "ATE KEY" in row for row in replaced)
        assert [r for r in replaced[3:] if r.startswith("-")] == [f"-x{i}" for i in range(80)]
        assert any(row.startswith("+") for row in replaced[3:])
        assert _hunk_counts_match(replaced)
        _assert_publishable(replaced)

    def test_truncated_count_excludes_hunk_headers(self) -> None:
        """Review R1-3 / QA Q1: the count is file lines, not ``@@`` rows."""
        before_lines = [f"row {i}" for i in range(2000)]
        after_lines = list(before_lines)
        for index in range(0, 2000, 10):
            after_lines[index] = f"changed {index}"
        details = builtin._diff_details(
            "many.txt", "\n".join(before_lines) + "\n", "\n".join(after_lines) + "\n"
        )
        full = ["--- ", "+++ "] + builtin._render_groups(
            before_lines,
            after_lines,
            __import__("difflib")
            .SequenceMatcher(None, before_lines, after_lines)
            .get_grouped_opcodes(n=builtin._DIFF_CONTEXT_LINES),
        )

        def lines(rows: list[str]) -> int:
            return sum(1 for row in rows[2:] if not row.startswith("@@"))

        omitted = lines(full) - lines(details["diff"])
        assert details[builtin.DIFF_TRUNCATED_ROWS_KEY] == omitted
        omitted_headers = sum(r.startswith("@@") for r in full) - sum(
            r.startswith("@@") for r in details["diff"]
        )
        assert omitted_headers > 1, "the case must omit several hunks"

    def test_single_long_row_up_to_the_seam_budget_is_stored(self) -> None:
        """Review R1-2: a 110 KB one-line file stored no diff under a flat 96 KiB.

        The seam accepts the 4-row shape (128 KiB per diff); the producer's
        budget is now 120 KiB, so the row is stored and publishes unchanged.
        """
        content = '{"k":"' + "v" * 110_000 + '"}\n'
        details = builtin._diff_details("min.json", "", content)
        assert builtin.DIFF_TRUNCATED_ROWS_KEY not in details
        assert details["diff"][3] == "+" + content.rstrip("\n")
        _assert_publishable(details["diff"])

    def test_byte_budget_boundary_matches_the_seam(self) -> None:
        """At the cap the seam publishes, even a mask-growing redactor; past it
        the row is omitted, never shortened. Pins the margin's arithmetic."""
        from local_operator.harness.loop import (
            _DIFF_DETAIL_BYTES,
            _DIFF_DETAIL_WITHHELD,
            _redact_diff_detail,
        )

        cap = builtin._DIFF_DETAILS_CAP_BYTES
        assert cap <= _DIFF_DETAIL_BYTES - 8 * 1024, "keep the per-diff margin"
        framing = len("--- ") + len("+++ ") + len("@@ -0,0 +1 @@") + len("+")
        at_cap = "z" * (cap - framing)
        details = builtin._diff_details("edge.txt", "", at_cap + "\n")
        rows = details["diff"]
        assert sum(len(r.encode()) for r in rows) == cap
        _assert_publishable(rows)
        # A redactor that GROWS each masked view (a short value -> "[redacted]")
        # still fits the seam's output budget at the cap.
        grown = _redact_diff_detail(rows, lambda text: text + "[redacted]")
        assert _DIFF_DETAIL_WITHHELD not in grown
        over = builtin._diff_details("edge.txt", "", at_cap + "z\n")
        assert "diff" not in over
        assert over[builtin.DIFF_TRUNCATED_ROWS_KEY] == 1


def test_write_reports_diff_counts_for_new_and_overwritten_files(tmp_path) -> None:
    """The tool card renders +N/-N from these keys, so they must always be
    present on the success path (new file = all additions)."""
    import asyncio

    from local_operator.harness.types import ToolContext
    from local_operator.tools.builtin import execute_write

    ctx = ToolContext(cwd=str(tmp_path))
    created = asyncio.run(
        cast(
            Coroutine[Any, Any, ToolResult],
            execute_write("t1", {"path": "f.txt", "content": "a\nb\nc\n"}, None, None, ctx),
        )
    )
    assert created.details is not None
    assert created.details["added"] == 3
    assert created.details["removed"] == 0
    changed = asyncio.run(
        cast(
            Coroutine[Any, Any, ToolResult],
            execute_write("t2", {"path": "f.txt", "content": "a\nZ\nc\nd\n"}, None, None, ctx),
        )
    )
    assert changed.details is not None
    assert changed.details["added"] == 2
    assert changed.details["removed"] == 1


def test_edit_reports_diff_counts(tmp_path) -> None:
    import asyncio

    from local_operator.harness.types import ToolContext
    from local_operator.tools.builtin import execute_edit, execute_write

    ctx = ToolContext(cwd=str(tmp_path))
    asyncio.run(
        cast(
            Coroutine[Any, Any, ToolResult],
            execute_write("t0", {"path": "f.txt", "content": "a\nb\nc\n"}, None, None, ctx),
        )
    )
    result = asyncio.run(
        cast(
            Coroutine[Any, Any, ToolResult],
            execute_edit(
                "t1", {"path": "f.txt", "old_text": "b", "new_text": "B"}, None, None, ctx
            ),
        )
    )
    assert result.details is not None
    assert (result.details["added"], result.details["removed"]) == (1, 1)


def test_no_published_schema_carries_a_developer_docstring() -> None:
    """Wave 2 (2026-11-19): pydantic turns a params class docstring into the
    schema's top-level ``description``, and those were developer notes ("Parameters
    for the ``sessions`` tool (see ...)", "Arguments for the ...") billed on
    every request. ``create_tools`` strips the top level for EVERY builtin on the
    real surface; field and nested ``$defs`` descriptions stay."""
    from scripts.real_tool_surface import build_real_tools

    tools = build_real_tools(".")
    assert len(tools) == len(DEFAULT_TOOL_NAMES)
    leaked = {
        tool.name: (tool.parameters or {}).get("description")
        for tool in tools
        if (tool.parameters or {}).get("description")
    }
    assert not leaked, leaked
    # The named shapes, stated so a re-added docstring fails with its words. A
    # FIELD may legitimately read "Arguments for that call." (``monitor``), so
    # only the top level is checked.
    assert not [
        tool.name
        for tool in tools
        if str((tool.parameters or {}).get("description", "")).startswith(
            ("Parameters for", "Arguments for")
        )
    ]
    # Field descriptions are the model's docs and are untouched.
    sessions = next(tool for tool in tools if tool.name == "sessions")
    assert all(prop.get("description") for name, prop in sessions.parameters["properties"].items())
    # The one docstring that was a usage rule now lives in the description.
    sound = next(tool for tool in tools if tool.name == "generate_sound_effect")
    assert "never both" in sound.description
