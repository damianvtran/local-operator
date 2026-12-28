"""A running ``Session`` follows ``config.yml``: the registry's LIVE label is true.

The enforcement behind ``settings_io.Scope.LIVE``. For every key in every
section the registry calls LIVE, a write from a SECOND ``ConfigManager`` (what
another process's edit looks like) followed by one watcher tick must change
the subscribed session's typed view — ``_compaction_settings``,
``routing_settings``, the job cap — or, for the groups that are live because
they are read per use (``fork.*``, ``subagents.models.*``, ``web_*`` knobs),
must be readable from the watcher's snapshot the consumer will switch to.
Then a registry-honesty test closes the loop: every LIVE section has a key
exercised here, and every key exercised here sits in a LIVE section. A section
relabelled LIVE without wiring fails by name, and so does one wired without
being relabelled.

Nothing here waits on the clock: ``poll_now()`` is the tick.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from typing import Any, cast
from unittest.mock import MagicMock
from weakref import WeakKeyDictionary

import pytest

from local_operator import scratchpad, settings_io
from local_operator.compaction.thresholds import CompactionSettings
from local_operator.config import ConfigManager
from local_operator.config_watch import ConfigWatcher, _reset_for_tests, process_watcher
from local_operator.harness.jobs import DEFAULT_MAX_RUNNING_JOBS
from local_operator.harness.subagent import read_max_team_depth
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.hub_org.settings import auto_enrol_enabled
from local_operator.memory_capture import policy
from local_operator.mobile.peer_send import journal_unconfirmed_enabled
from local_operator.model.configure import (
    SessionStreamFn,
    _anthropic_cache_ttl_1h_min_context_tokens,
    _anthropic_subagent_cache_ttl_1h_min_context_tokens,
    _openai_api_mode,
    _openai_use_max_context_window,
    _openrouter_provider_preferences,
    _openrouter_retire_below_tps,
)
from local_operator.projects import stale_after_s
from local_operator.providers.bedrock import connection as bedrock_connection
from local_operator.providers.failover import RetrySettings
from local_operator.saver.gate import configured_mode
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.spawn.policy import fork_cmux_placement, fork_mode
from local_operator.tools.query_budget import Budget

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)

#: A spec of the shape ``build_model_spec`` produces for a model with a
#: documented default: the level is SEEDED (both fields equal) and becomes a
#: choice only once the user picks one. The M2 probe needs this shape, because
#: ``MODEL`` seeds nothing and the seed-versus-choice rule is the whole point.
SEEDED = ModelSpec(
    provider="test",
    model_id="m",
    context_window=100_000,
    reasoning_effort="high",
    reasoning_default_effort="high",
)


@pytest.fixture(autouse=True)
def _fresh_registry():
    _reset_for_tests()
    yield
    _reset_for_tests()


class FakeAuthStore:
    """Just enough auth store to observe the PUSHED setting.

    ``retry.usageAwareAccountPick`` is the one ``retry.*`` key the cascade does
    not read back off the settings mapping: the real ``AuthStore`` copies it
    into ``_usage_aware_pick`` when the stream fn pushes it. A probe that read
    the mapping instead would pass while the cascade still used the old value,
    which is precisely the gap review round 2 (B1) found — so the double keeps
    its own copy, exactly as the real store does.
    """

    def __init__(self) -> None:
        self._usage_aware_pick = False
        self._account_selection_policy = "reset-soonest"

    def configure_account_selection_policy(self, policy: str) -> None:
        self._account_selection_policy = policy
        self._usage_aware_pick = policy == "headroom"

    def configure_usage_aware_pick(self, enabled: bool) -> None:
        self._usage_aware_pick = bool(enabled)


class RebindableStream:
    """A stream fn exposing the two things ``_apply_config_change`` reads."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self._settings: Any = settings
        self.applied: list[Any] = []
        self.auth_store = FakeAuthStore()
        # Production pushes settings at construction AND hot apply. Leaving
        # this at a historical True invents a change on every unrelated rebind.
        self._push_account_policy(settings)

    def _push_account_policy(self, values) -> None:
        from local_operator.providers.account_policy import (
            effective_account_selection_policy,
        )

        self.auth_store.configure_account_selection_policy(
            effective_account_selection_policy(values)
        )

    @property
    def routing_settings(self):
        return self._settings

    def apply_settings(self, values) -> None:
        self.applied.append(values)
        self._settings = values
        self._push_account_policy(values)

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        async def gen():
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def make_session(tmp_path, stream, **kwargs) -> Session:
    # Both web tools OFFERED at build, the way the factory builds a session on
    # default config, so the ``web_*.enabled`` probes can observe a disable as
    # the tool leaving the inventory at the next turn boundary. The two
    # effort-carrying tools are offered for the same reason: a rebuild can only
    # replace a tool that is already in the inventory, so the
    # ``subagents.model_choice`` probe (which reads the task tool's BUILT
    # description) needs one there to read. The two deferrable tools are offered
    # for the third reason a probe needs a fixture: ``tools.defer`` can only be
    # observed if the session actually holds something its schema filter withholds.
    from local_operator.agents import AgentRegistry
    from local_operator.harness.types import ToolContext
    from local_operator.tools.registry import create_tools

    tools = kwargs.pop(
        "tools",
        create_tools(
            ToolContext(
                cwd=str(tmp_path),
                web_search_settings={"enabled": True},
                web_fetch_settings={"enabled": True},
                subagent_launcher=lambda label, prompt, **_: f"job:{label}",
                agent_registry=AgentRegistry(tmp_path / "agents"),
            ),
            enabled=(
                "web_search",
                "web_fetch",
                "task",
                "agent",
                # Deferrable, and offered so ``tools.defer``'s probe has
                # something to withhold. Ungated builders, so no fixture work
                # beyond naming them.
                "list_variables",
                "read_variable",
            ),
        ),
    )
    # ``model`` is overridable so a probe can seat a spec that SEEDS an effort
    # (``build_model_spec`` sets ``reasoning_effort`` ==
    # ``reasoning_default_effort``), which is the shape M2 is about; ``MODEL``
    # seeds nothing and would leave the seed/choice distinction untested.
    return Session(
        model=kwargs.pop("model", MODEL),
        stream_fn=stream,
        tools=tools,
        # A registry, so the ``agent`` tool is advertised at all: without one
        # ``build_agent_tool`` returns None, and
        # ``Session._rebuild_effort_tier_tools`` then leaves the stale ``agent``
        # tool in place while it replaces ``task`` — the half-rebuild the
        # ``subagents.model_choice`` probe exists to catch, which this fixture
        # would otherwise manufacture for itself.
        agent_registry=kwargs.pop("agent_registry", AgentRegistry(tmp_path / "agents")),
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
        **kwargs,
    )


def write_from_another_process(config_dir, key: str, value: Any) -> None:
    """The shape of an edit made elsewhere: a fresh manager, the facade's merge
    rule, and no in-process notification (``_store`` is below the hook)."""
    setting = settings_io.resolve_key(key)
    assert setting is not None, key
    settings_io._store(ConfigManager(config_dir), setting.path, value)


def _stored(watcher: ConfigWatcher, path: list[str]) -> Any:
    """What a read-per-use consumer sees in the watcher's snapshot (default-aware)."""
    found = settings_io._walk(watcher.values, path)
    return None if found is settings_io._MISSING else found


def _search_settings(watcher: ConfigWatcher):
    """What `execute_web_search` builds per call, from the watcher's directory."""
    from local_operator.web_search.tool import load_search_settings

    return load_search_settings(ConfigManager(watcher.config_dir))


def _fetch_settings(watcher: ConfigWatcher):
    """What the fetch engine builds per call, from the watcher's directory."""
    from local_operator.web_fetch.tool import load_fetch_settings

    return load_fetch_settings(ConfigManager(watcher.config_dir))


def _location_access_live(_s: Any, w: Any) -> str:
    from local_operator.places import consent as location_consent

    return location_consent.read_location_access_setting(w.config_dir)


def _location_precision_live(_s: Any, w: Any) -> str:
    from local_operator.places import consent as location_consent

    return location_consent.read_location_precision_setting(w.config_dir)


def _location_ip_fallback_live(_s: Any, w: Any) -> bool:
    from local_operator.places import consent as location_consent

    return location_consent.read_location_ip_fallback_setting(w.config_dir)


def _patience_policy() -> Any:
    """What the arm path resolves when it arms a wait.

    Read through the very function ``Session`` calls at that moment
    (``local_operator.wakes.patience.policy``), which resolves
    ``paths.config_dir()`` itself — the probe points that at the watched
    directory, so a write from another process lands on the next arm.
    """
    from local_operator.paths import config_dir
    from local_operator.wakes import patience as patience_engine

    return patience_engine.policy(config_dir())


def _bridge_settings() -> Any:
    """The bridge's OWN reader for the local machine prefs (review round 3, Q6).

    Mirrors the FIXED route: the directory-scoped process watcher's last-good
    snapshot after a poll — never the retained-manager cache (that cache was
    the Q6 defect; the end-to-end retained-consumer regression lives in
    ``tests/unit/server/test_desktop_team_bridge.py``). ``paths.config_dir()``
    is read per call, so the probe points it at the watched directory and an
    external write lands on the next read.
    """
    from local_operator.config_watch import process_watcher
    from local_operator.paths import config_dir
    from local_operator.team_bridge.settings import TeamBridgeSettings

    watcher = process_watcher(config_dir())
    watcher.poll_now()
    return TeamBridgeSettings.from_values(watcher.values)


def _screening_model() -> str:
    """Read the receiver's next-turn preference through its production reader."""
    from local_operator.paths import config_dir
    from local_operator.team_bridge.settings import read_screening_model

    choice = read_screening_model(config_dir())
    return "/".join(choice) if choice is not None else ""


def _screening_budget() -> Any:
    """The LIVE spending ceilings the receiver resolves, read the way it does.

    ``Store`` asks ``screening_budget_from_config(paths.config_dir())`` per
    construction, and that reader caches on the config file's identity — so an
    external write lands on the next construction with no restart, which is why
    these four rows are LIVE. The probe reads through that exact function rather
    than through ``TeamBridgeSettings``: the ceilings are a separate subtree with
    their own clamping rules, and observing them through the bridge's local
    prefs would prove nothing about the numbers the budget actually charges.
    """
    from local_operator.paths import config_dir
    from local_operator.team_bridge.store import screening_budget_from_config

    return screening_budget_from_config(config_dir())


def _hold_release_gate() -> bool:
    """Whether the receiver's work-scope release path is open, read the way it is.

    ``team_bridge.hold_release`` (PR #4317 added its ``/settings`` row) gates
    the owner-release path: the receiver and the Deliver route ask
    ``hold_release.enabled_for(paths.config_dir(), <hold code>)`` per decision,
    which re-reads config.yml every call, so a write from another process
    lands on the next hold with no restart — hence LIVE. The probe reads that
    exact gate for the work-scope code (the one this key owns; review codes
    follow ``review_held``), never ``TeamBridgeSettings`` alone: an allowlisted
    key the gate ignored would pass a settings-object probe and still hold.
    """
    from local_operator.paths import config_dir
    from local_operator.team_bridge import hold_release

    return hold_release.enabled_for(config_dir(), hold_release.WORK_SCOPE_HOLD)


def _lapsed_choice(watcher: ConfigWatcher) -> str:
    """The ``asks.lapsed_visible_for`` choice the reader resolves, by its window."""
    from local_operator.asks.store import LAPSED_VISIBLE_FOR_S
    from local_operator.asks.visibility import lapsed_visible_ms

    window_s = lapsed_visible_ms(watcher.config_dir) // 1000
    return next(choice for choice, seconds in LAPSED_VISIBLE_FOR_S.items() if seconds == window_s)


def _bash_shell(watcher: ConfigWatcher) -> str:
    """What `execute_bash` resolves per call (it reads through `paths.config_dir()`,
    which the probe points at the watcher's directory)."""
    from local_operator.tools.builtin import _configured_bash_shell, resolve_bash_shell

    return resolve_bash_shell(_configured_bash_shell())


def _hook_forwarding(_watcher: ConfigWatcher) -> tuple[bool, bool]:
    """What `hook_forwarding.forwarding_enabled` reads per tool call, from the
    directory `LOCAL_OPERATOR_CONFIG_DIR` points at (the watcher's, in this test)."""
    from local_operator.hook_forwarding import forwarding_enabled

    return forwarding_enabled()


def _native_hooks(_watcher: ConfigWatcher) -> bool:
    """What `hook_forwarding.native_hooks_enabled` reads per tool call, from the
    directory `LOCAL_OPERATOR_CONFIG_DIR` points at (the watcher's, in this test)."""
    from local_operator.hook_forwarding import native_hooks_enabled

    return native_hooks_enabled()


async def _heavy_job_slot(_session: Session, _watcher: ConfigWatcher) -> bool:
    """Observe the real per-call gate, not just the stored boolean.

    A live disable must stop taking a flock; enabling again must take it on
    the next call without constructing a new session or reloading the module.
    No build is spawned: the lease itself is the behavior this switch controls.
    """
    from local_operator import heavy_lease, memory_guard
    from local_operator.tools.builtin import BashParams, _acquire_heavy_lease

    result = await _acquire_heavy_lease(
        "syn-live-heavy-job",
        BashParams(command="pnpm build"),
        None,
        None,
        None,
        heavy_lease.HeavyClass(reason="pnpm build"),
        memory_guard.compute_budget(override_mb=64),
    )
    if result is None:
        available = heavy_lease.try_acquire(heavy_lease.lease_dir(), 1)
        assert available is not None, "disabled gate left the heavy-job slot locked"
        available.release()
        return False
    assert isinstance(result, heavy_lease.Lease), result
    try:
        # The enabled arm must hold an actual OS lock, not merely report one.
        assert heavy_lease.try_acquire(heavy_lease.lease_dir(), 1) is None
        return True
    finally:
        result.release()


async def _heavy_bash_scope(_session: Session, _watcher: ConfigWatcher) -> bool:
    """Observe the bash tool's per-call scope decision, not just the stored boolean.

    ``bash.heavy_jobs.scope`` is the node-wide no-restart off switch, so a
    write must change the NEXT heavy call's decision in this same process. On
    Linux the real predicate is asked (off must read ``off-by-config``); on
    other hosts no scope is ever planned, so the reader is the contract there.
    """
    from local_operator import heavy_lease, heavy_scope, memory_guard
    from local_operator.tools.builtin import _bash_scope_platform, _plan_bash_scope

    enabled = heavy_scope.bash_scope_enabled()
    if _bash_scope_platform():
        _limits, scope = await _plan_bash_scope(
            heavy_lease.HeavyClass(reason="pnpm build"), memory_guard.compute_budget(override_mb=64)
        )
        off = scope is not None and scope.uncontained_reason == heavy_scope.OFF_BY_CONFIG
        assert off is (not enabled), (enabled, scope and scope.uncontained_reason)
    return enabled


def _query_budget(watcher: ConfigWatcher) -> Budget:
    """The query budget as the tool reads it, through its own reader.

    Same shape as ``_search_interception`` above: the reader is the contract, so
    the probe observes the resolved budget rather than a raw mapping.
    """
    from local_operator.tools.builtin import _query_budget_config

    return _query_budget_config()


def _search_interception(watcher: ConfigWatcher) -> tuple[bool, bool, bool]:
    """What ``execute_bash`` resolves per call for the search-interception keys.

    Read through ``_search_interception_config``, the very reader the tool calls,
    which resolves ``paths.config_dir()`` itself — the probe points that at the
    watcher's directory, so a write from another process lands on the next call.
    """
    from local_operator.tools.builtin import _search_interception_config

    return _search_interception_config()


def _mcp_result_normalization_applied(_watcher: ConfigWatcher) -> str:
    """The ``mcp.result_normalization`` mode an MCP tool result is formatted under.

    Observed through ``_format_with_normalization_setting`` -- the function every
    model-facing MCP call runs its result through, which reads the setting via
    ``read_result_normalization_mode`` (a fresh ``ConfigManager`` on
    ``paths.config_dir()``) per result. Rather than echo the reader, the probe
    formats a real ``CallToolResult`` and names the mode whose transform the
    output matches, so it fails if the read is live but the transform ignores it.
    The sample is chosen so all three modes render differently (asserted, so a
    future normalizer change cannot make the probe silently unable to tell them
    apart).
    """
    from mcp.types import CallToolResult, TextContent

    from local_operator.harness.types import ToolContext
    from local_operator.mcp.manager import _format_with_normalization_setting
    from local_operator.tools.result_normalize import (
        RESULT_NORMALIZATION_MODES,
        normalize_tool_text,
    )

    raw = (
        "Release notes ![](https://px.example/1.gif) are in the "
        "[changelog](https://example.com/changelog) for this version."
    )
    rendered = {mode: normalize_tool_text(raw, mode) for mode in RESULT_NORMALIZATION_MODES}
    assert len(set(rendered.values())) == len(rendered), rendered
    result = _format_with_normalization_setting(
        CallToolResult(content=[TextContent(type="text", text=raw)], is_error=False),
        "probe-call",
        "mcp__probe__read",
        ToolContext(),
        producer_scope=None,
        machine_read=False,
    )
    matches = [mode for mode, text in rendered.items() if text == result.text]
    assert len(matches) == 1, (result.text, rendered)
    return matches[0]


def _mcp_search_snippet_chars_applied(_watcher: ConfigWatcher) -> int:
    """The length a search hit's snippet is clipped to on a model-facing MCP call.

    Observed through ``_format_with_normalization_setting`` -- the formatter every
    model-facing MCP call runs through, which reads ``mcp.search_snippet_chars``
    via ``read_search_snippet_chars`` (a fresh ``ConfigManager`` on
    ``paths.config_dir()``) per search result. The probe formats a real Tavily-shaped
    ``CallToolResult`` from the bare tool name ``search`` under the default
    ``prose-links`` normalization (the clip is off under ``off``) and returns the
    clipped snippet's length, so it fails if the read is live but the clip ignores
    it. The snippet has no whitespace, so ``clip_snippet`` cuts it to exactly the
    limit (no trailing ``rstrip`` shortening) and is far longer than either value.
    """
    from mcp.types import CallToolResult, TextContent

    from local_operator.harness.types import ToolContext
    from local_operator.mcp.manager import _format_with_normalization_setting

    hit = {"title": "Probe", "url": "https://example.com/probe", "snippet": "x" * 5000}
    raw = json.dumps({"query": "probe", "results": [hit]})
    result = _format_with_normalization_setting(
        CallToolResult(content=[TextContent(type="text", text=raw)], is_error=False),
        "probe-call",
        "mcp__probe_search",
        ToolContext(),
        producer_scope=None,
        machine_read=False,
        mcp_tool_name="search",
    )
    # The longest ``x…`` run is the clipped snippet whichever form carries it:
    # JSON, or the text ``mcp.result_text_rendering`` (default on) renders.
    return max(len(run) for run in re.findall("x+…", result.text))


def _mcp_result_text_rendering_applied(_watcher: ConfigWatcher) -> bool:
    """Whether a model-facing MCP fetch result reaches the model as rendered text.

    Observed through ``_format_with_normalization_setting``, which reads
    ``mcp.result_text_rendering`` via ``read_result_text_rendering`` (a fresh
    ``ConfigManager`` on ``paths.config_dir()``) per result. The probe formats a
    real ``{url, content}`` page payload and reports whether the text the model
    gets is the rendered ``url: ...`` header form (True) or still JSON (False),
    so it fails if the read is live but the renderer ignores it.
    """
    from mcp.types import CallToolResult, TextContent

    from local_operator.harness.types import ToolContext
    from local_operator.mcp.manager import _format_with_normalization_setting

    raw = json.dumps({"url": "https://example.com/probe", "content": "Probe page body."})
    result = _format_with_normalization_setting(
        CallToolResult(content=[TextContent(type="text", text=raw)], is_error=False),
        "probe-call",
        "mcp__probe_fetch",
        ToolContext(),
        producer_scope=None,
        machine_read=False,
        mcp_tool_name="fetch",
    )
    if result.text == raw:
        return False
    assert result.text == "url: https://example.com/probe\n\nProbe page body.", result.text
    return True


def _guardrails(_watcher: ConfigWatcher, *, authorised: bool = True) -> Any:
    """What the guardrail checkpoint resolves per checked call (``read_settings``)."""
    from local_operator.guardrails.check import LOOSENING_KEYS, read_settings

    return read_settings(authorised=LOOSENING_KEYS if authorised else frozenset())


def _child_knowledge_slimming(_watcher: ConfigWatcher) -> bool:
    """What a child build resolves for ``subagents.slim_child_knowledge``.

    Read through ``harness.subagent.read_slim_child_knowledge``, the very reader
    ``_construct_child_session`` calls, which resolves ``paths.config_dir()``
    itself — the probe points that at the watcher's directory, so a write from
    another process lands on the next delegation.
    """
    from local_operator.harness.subagent import read_slim_child_knowledge

    return read_slim_child_knowledge()


def _spawn_model(session: Session, tier: str, watcher: ConfigWatcher | None = None) -> str:
    """The subagent ModelSpec the session resolves for an effort tier.

    `_resolve_subagent_model` returns None when config names no model for the
    tier, which is "inherit the parent" rather than a value — rendered as the
    empty string so a probe comparing to a `provider/model` string reads a
    miss as a miss instead of as an exception.
    """
    spec = session._resolve_subagent_model("task", tier)
    return "" if spec is None else f"{spec.provider}/{spec.model_id}"


def subscribe(session: Session, watcher: ConfigWatcher) -> None:
    session.add_dispose_hook(watcher.subscribe(session._apply_config_change))


def _task_effort_arm(session: Session, watcher: ConfigWatcher) -> str:
    """The arm the session's ``task`` tool was last BUILT in.

    A TOOL-BUILD product on purpose. ``read_model_choice()`` re-reads the file
    on every call, so a probe that asked the reader would pass with
    ``Session._apply_config_change``'s rebuild entirely unwired — and the
    rebuild is the only part of this key that can be wrong once a session is
    running, which is the whole reason the key is registered LIVE.

    No tier is configured in this table's file, so the model arm and the
    operator arm render the same field-less ``task`` schema and the description
    is the witness that tells them apart here; the structural assertions (the
    field present/absent with tiers configured) live in
    ``tests/unit/tools/test_effort_tier_schema.py``. Both effort-carrying tools
    are read, because one rebuild renders both and a rebuild that patched only
    one of them is exactly the half-wiring this probe should catch.
    """
    from local_operator.harness.subagent import (
        MODEL_CHOICE_MODEL,
        MODEL_CHOICE_OPERATOR,
    )

    task = next(tool for tool in session._tools if tool.name == "task")
    agent = next(tool for tool in session._tools if tool.name == "agent")
    pin = ((agent.parameters.get("properties") or {}).get("effort") or {}).get("description", "")
    operator_mode = "model_choice=operator" in task.description
    assert (
        "no effort tiers are yours to choose" in pin
    ) == operator_mode, "task and agent were rebuilt into different arms"
    if operator_mode:
        # The operator arm drops the field whatever the tier map says. The model
        # arm keeps it only when a tier exists to offer, and this file
        # configures none — which is why the description, not the field, is the
        # witness that can tell the two arms apart here.
        assert "effort" not in (task.parameters.get("properties") or {})
    return MODEL_CHOICE_OPERATOR if operator_mode else MODEL_CHOICE_MODEL


def compaction_of(session: Session) -> CompactionSettings:
    """The session's typed compaction view, asserted present for the checker."""
    settings = session._compaction_settings
    assert isinstance(settings, CompactionSettings)
    return settings


def _deferral_reaches_the_wire(session: Session) -> bool:
    """Whether the next provider call would WITHHOLD a schema.

    The two steps the turn boundary performs — clear the per-turn latch, then
    take the array ``_wire_tools`` hands the provider — rather than reading
    ``_tool_deferral``, because the claim is about the REQUEST: the switch can be
    flipped correctly on the session while the publish filter ignores it, and
    reading the field would pass on exactly that bug.

    The withheld set must also EQUAL the session's own deferrable set, so a
    filter that dropped some other tool cannot satisfy this by accident.
    """
    session._published_tools = None
    withheld = {tool.name for tool in session._tools} - {
        tool.name for tool in session._wire_tools()
    }
    return bool(withheld) and withheld == set(session.deferred_tool_names())


def _remote_compute_advertised() -> bool:
    """Whether the live feature map advertises remote compute right now.

    Reads the default config dir, which the driver points at the watched
    directory through ``LOCAL_OPERATOR_CONFIG_DIR``. The probe value is ``True``
    (the default is off), so the bit appearing is the write landing.
    """
    from local_operator.server.features import live_feature_flags

    return live_feature_flags().get("remote_compute") == 1


def _web_tool_offered(session: Session, name: str) -> bool:
    """Whether ``name`` is in the inventory after the next turn-boundary reconcile.

    Calls the same hook ``_run_turn`` calls, so the probe measures the real
    path rather than the dirty flag. The probe value is ``False`` (disabled),
    so the session under test must START with the tool offered — see
    ``_web_session`` for how the table's session is built.
    """
    session._reconcile_web_tools()
    return any(tool.name == name for tool in session._tools)


# ---------------------------------------------------------------------------
def _notification_sound() -> Any:
    """What the next notification's sound reads, from ``config_dir()`` at call time."""
    from local_operator.notifications import sound

    return sound.configured()


def _librarian_policy(watcher: Any):
    """The engine's resolved policy, read from the watcher's own directory."""
    from local_operator.librarian import proactive

    return proactive.policy(watcher.config_dir)


def _workset() -> Any:
    """``network.workset``, imported at observe time like the other per-use readers."""
    from local_operator.network import workset

    return workset


def _guard_standing_policy(watcher: Any) -> Any:
    """``guard.work_safety_approval.read_standing_policy_v1``, read per use from disk."""
    from local_operator.guard.work_safety_approval import read_standing_policy_v1

    return read_standing_policy_v1(watcher.config_dir)


def _librarian_name(watcher: Any) -> str:
    from local_operator.librarian import bootstrap

    return bootstrap.display_name(watcher.config_dir)


_VOICE_LOCK_MANAGERS: WeakKeyDictionary[ConfigWatcher, ConfigManager] = WeakKeyDictionary()


def _voice_lock_config(watcher: ConfigWatcher) -> Any:
    """What STT routes and the cascade resolve per transcription from ``config.yml``.

    Reuses one ``ConfigManager`` per watcher (constructed on the pre-write
    observation, matching ``app.state.config_manager`` on a running server) so
    the probe proves ``configured_voice_lock`` re-reads ``config.yml`` from disk
    even when handed a long-lived manager created before another process edited
    the file.
    """
    from local_operator.stt.voice_lock import (
        configured_voice_lock,
        resolve_voice_lock_config,
    )

    manager = _VOICE_LOCK_MANAGERS.get(watcher)
    if manager is None:
        manager = ConfigManager(watcher.config_dir)
        _VOICE_LOCK_MANAGERS[watcher] = manager
    return resolve_voice_lock_config(configured_voice_lock(manager))


# What a non-default value for each LIVE key looks like, and how to observe it
# ---------------------------------------------------------------------------

#: ``key -> (non-default value, observer)``. The observer reads the SESSION's
#: typed view after one tick and returns what it sees; the test compares that
#: to the value written. Keys whose consumer reads config per use (no session
#: attribute to observe) read the watcher's snapshot — the mapping those
#: consumers are being pointed at.
LIVE_KEY_PROBES: dict[str, tuple[Any, Any]] = {
    "bash.heavy_jobs.enabled": (False, _heavy_job_slot),
    "bash.heavy_jobs.scope": (False, _heavy_bash_scope),
    # -- notification sound: re-read from config.yml on every notification -----
    # Not a session attribute: `notifications.sound.configured()` (which
    # `resolve()` builds the plan from) reads `config_dir()`'s config.yml per
    # notification, which is why the section is LIVE. Each probe writes a
    # non-default value and observes the stored reading the next banner uses.
    "notifications.sound.enabled": (False, lambda s, w: _notification_sound().enabled),
    "notifications.sound.id": ("felt-marimba", lambda s, w: _notification_sound().sound_id),
    "notifications.sound.volume": (
        40,
        lambda s, w: int(_notification_sound().effective_volume),
    ),
    # -- scratchpad: re-read from config on every pad-addressed call -----------
    # Not a session attribute: `scratchpad_budget_bytes()` resolves
    # `session.scratchpad.max_bytes` through `config_dir()` at call time, which
    # is exactly why the row is LIVE. The probe observes that function, and
    # 32 MiB is a non-default value inside the reader's 16 MiB–8 GiB range.
    "session.scratchpad.max_bytes": (
        32 * 1024 * 1024,
        lambda s, w: scratchpad.scratchpad_budget_bytes(),
    ),
    # -- privacy.location_*: consent readers re-read config.yml on every call ---
    # ``read_location_*_setting`` builds a fresh ``ConfigManager`` on the watched
    # directory per read (the same functions the broker and HTTP gates call on
    # every location request), so a cross-process write applies with no restart.
    "privacy.location_access": ("deny", _location_access_live),
    "privacy.location_precision": ("coarse", _location_precision_live),
    "privacy.location_ip_fallback": (True, _location_ip_fallback_live),
    # -- compaction: the session's typed settings object -----------------------
    "compaction.enabled": (False, lambda s, w: compaction_of(s).enabled),
    "compaction.strategy": ("snapcompact", lambda s, w: compaction_of(s).strategy),
    "compaction.threshold_percent": (0.5, lambda s, w: compaction_of(s).threshold_percent),
    "compaction.threshold_tokens": (123_456, lambda s, w: compaction_of(s).threshold_tokens),
    "compaction.keep_recent_tokens": (
        4_321,
        lambda s, w: compaction_of(s).keep_recent_tokens,
    ),
    "compaction.auto_continue": (False, lambda s, w: compaction_of(s).auto_continue),
    "compaction.mid_turn_enabled": (False, lambda s, w: compaction_of(s).mid_turn_enabled),
    "compaction.resume_replay": ("card", lambda s, w: compaction_of(s).resume_replay),
    "compaction.idle_enabled": (False, lambda s, w: compaction_of(s).idle_enabled),
    "compaction.idle_threshold_tokens": (
        150_000,
        lambda s, w: compaction_of(s).idle_threshold_tokens,
    ),
    "compaction.idle_min_growth_tokens": (
        45_000,
        lambda s, w: compaction_of(s).idle_min_growth_tokens,
    ),
    # The two BYTE knobs. LIVE for the same reason as their neighbours — the
    # session re-coerces CompactionSettings on every config change — and it
    # matters more here: an operator raising the budget is usually reacting to
    # a session that is shedding right now, and a NEW_SESSIONS scope would make
    # them restart to get the frames back.
    "compaction.wire_bytes_budget": (
        12_345_678,
        lambda s, w: compaction_of(s).wire_bytes_budget,
    ),
    "compaction.wire_bytes_trigger": (
        8_765_432,
        lambda s, w: compaction_of(s).wire_bytes_trigger,
    ),
    # -- providers: read off the rebound mapping at the NEXT client build ------
    "providers.anthropic.cache_ttl_1h_min_context_tokens": (
        999_999,
        lambda s, w: _anthropic_cache_ttl_1h_min_context_tokens(s.routing_settings),
    ),
    "providers.anthropic.subagent_cache_ttl_1h_min_context_tokens": (
        888_888,
        lambda s, w: _anthropic_subagent_cache_ttl_1h_min_context_tokens(s.routing_settings),
    ),
    # Observed through the same function the client builder calls, not through
    # the raw mapping: what makes this key live is that ``_openai_api_mode``
    # reads the REBOUND settings, so that is what must move.
    "providers.openai.use_max_context_window": (
        False,
        lambda s, w: _openai_use_max_context_window(s.routing_settings),
    ),
    "providers.openai.api": (
        "chat_completions",
        lambda s, w: _openai_api_mode(s.routing_settings),
    ),
    # -- bedrock: re-read from config on every request / credential census ----
    # Like ``session.scratchpad.max_bytes``, not a session attribute: the two
    # readers resolve ``providers.bedrock.*`` through ``config_dir()`` at call
    # time when handed no mapping, which is why the rows are LIVE. Observed
    # through those exact readers. ``eu-west-1`` and ``ambient`` are the
    # non-default values (both default to "" = inherit / no ambient chain).
    "providers.bedrock.region": (
        "eu-west-1",
        lambda s, w: bedrock_connection.configured_region(),
    ),
    "providers.bedrock.auth": (
        "ambient",
        lambda s, w: bedrock_connection.configured_auth(),
    ),
    # -- openrouter: the routing object the NEXT client build will send -------
    # Same discipline as the two probes above: observed through the exact
    # function ``SessionStreamFn._client_for`` calls
    # (``_openrouter_provider_preferences``), never through the raw mapping —
    # the resolver is what makes these keys live, so the resolver is what
    # must move. The probe VALUES are the wire shape each key produces (a
    # stored "false"/"true" ENUM string surfaces as the JSON bool the body
    # carries; ``max_price`` is probed in its parsed-mapping form, the shape
    # a PATCH route or hand-written YAML stores). Non-default in every case:
    # the section's contract is that defaults resolve to NO ``provider``
    # object at all.
    # The one key in this section that is NOT a wire preference: it gates the
    # harness-side cache affinity pin, so it is probed through the gate that
    # actually reads it rather than through the `provider` resolver (which
    # deliberately ignores it — see test_openrouter_defaults_mean_no_opinion).
    # Probed False because the default is True: the probe must observe a
    # CHANGE reaching the live session.
    "providers.openrouter.provider_affinity": (
        False,
        # Built against the session's LIVE routing mapping, which is the thing
        # a cross-process write has to reach; the gate itself is pure over that
        # mapping, so this observes the same decision `__call__` would make.
        lambda s, w: SessionStreamFn(MagicMock(), s.routing_settings, "probe")._affinity_enabled(
            ChatRequest(
                model=ModelSpec(
                    provider="openrouter",
                    model_id="deepseek/deepseek-v4.1-flash",
                    supports_prompt_cache=True,
                ),
                messages=[Message.user("hi")],
            )
        ),
    ),
    "providers.openrouter.sort": (
        "price",
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get("sort"),
    ),
    # Deliberately NON-member slugs: the host lists are an open, upstream-
    # owned namespace (review round 1, M1), and the probe is where that
    # acceptance is enforced on the live path.
    "providers.openrouter.order": (
        ["deepinfra"],
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get("order"),
    ),
    "providers.openrouter.only": (
        ["google-vertex/us-east5"],
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get("only"),
    ),
    "providers.openrouter.ignore": (
        ["deepinfra/turbo"],
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get("ignore"),
    ),
    "providers.openrouter.allow_fallbacks": (
        False,
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "allow_fallbacks"
        ),
    ),
    "providers.openrouter.require_parameters": (
        True,
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "require_parameters"
        ),
    ),
    "providers.openrouter.data_collection": (
        "deny",
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "data_collection"
        ),
    ),
    "providers.openrouter.zdr": (
        True,
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get("zdr"),
    ),
    "providers.openrouter.enforce_distillable_text": (
        True,
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "enforce_distillable_text"
        ),
    ),
    "providers.openrouter.quantizations": (
        ["mxfp4"],
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "quantizations"
        ),
    ),
    "providers.openrouter.max_price": (
        {"prompt": 1},
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get("max_price"),
    ),
    "providers.openrouter.preferred_min_throughput": (
        12.5,
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "preferred_min_throughput"
        ),
    ),
    "providers.openrouter.preferred_max_latency": (
        2.5,
        lambda s, w: (_openrouter_provider_preferences(s.routing_settings) or {}).get(
            "preferred_max_latency"
        ),
    ),
    # The harness-side decode-rate floor: probed through the resolver that
    # `SessionStreamFn._score_host_decode_rate` reads it with, over the session's
    # LIVE routing mapping. 40.0 differs from the 0.0 default, so the probe
    # observes a CHANGE reaching the running session.
    "providers.openrouter.retire_below_tps": (
        40.0,
        lambda s, w: _openrouter_retire_below_tps(s.routing_settings),
    ),
    # Radient Saver's gate: probed through the ONE reader the stream's seam
    # (`SessionStreamFn._apply_saver`) calls per turn, over the session's LIVE
    # routing mapping. "opt_in" differs from the "off" default.
    "radient.saver.mode": (
        "opt_in",
        lambda s, w: configured_mode(s.routing_settings),
    ),
    # -- failover: what RetrySettings.from_settings reads off the stream --------
    # NOTE the odd one out below: `retry.usageAwareAccountPick` is observed on
    # the auth STORE, not the mapping, because the store holds its own copy.
    "retry.enabled": (False, lambda s, w: RetrySettings.from_settings(s.routing_settings).enabled),
    "retry.maxRetries": (
        3,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).max_retries,
    ),
    "retry.baseDelayMs": (
        1_234,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).base_delay_ms,
    ),
    "retry.connectivityMaxRetries": (
        7,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).connectivity_max_retries,
    ),
    "retry.connectivityBackoffCapMs": (
        9_999,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).connectivity_backoff_cap_ms,
    ),
    "retry.modelFallback": (
        False,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).model_fallback,
    ),
    "retry.usageAwareFallback": (
        True,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).usage_aware_fallback,
    ),
    "retry.usageReservePercent": (
        25.0,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).usage_reserve_percent,
    ),
    "retry.fallbackChains": (
        {"default": ["zai/glm-5.3"]},
        lambda s, w: dict(RetrySettings.from_settings(s.routing_settings).fallback_chains),
    ),
    # Periodic async recovery probe knobs: read per call via
    # ``RetrySettings.from_settings`` on failover activation/restore and pushed
    # live to any active probe controller in ``SessionStreamFn.apply_settings``
    # (see ``test_the_real_stream_fn_live_reloads_recovery_probe_settings``).
    "retry.recoveryProbeEnabled": (
        False,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).recovery_probe_enabled,
    ),
    "retry.recoveryProbeInitialDelayMs": (
        120_000,
        lambda s, w: RetrySettings.from_settings(
            s.routing_settings
        ).recovery_probe_initial_delay_ms,
    ),
    "retry.recoveryProbeIntervalMs": (
        300_000,
        lambda s, w: RetrySettings.from_settings(s.routing_settings).recovery_probe_interval_ms,
    ),
    # Read per call by both pin-policy entry points (the walk and the quota
    # preflight), so the rebound mapping is the whole contract — the same
    # shape as `modelFallback` above. Probed with the STRICT opt-in because
    # `cross-family` is the shipped default (2026-09-30): like the probes
    # above, the value written must be a NON-default one, or there is no
    # change for the watch to observe.
    "retry.pinnedFallback": (
        "same-family",
        lambda s, w: RetrySettings.from_settings(s.routing_settings).pinned_fallback,
    ),
    # Observed on the auth STORE, deliberately (review round 2, B1). Every
    # other `retry.*` key is live because `from_settings` re-reads the mapping
    # per call; this one is pushed into the store, which then owns the value.
    # Probing the mapping here would have passed while the cascade kept using
    # the stale flag — the exact false-green the finding described.
    "retry.accountSelectionPolicy": (
        "headroom",
        lambda s, w: s._stream_fn.auth_store._account_selection_policy,
    ),
    "retry.usageAwareAccountPick": (
        False,
        lambda s, w: s._stream_fn.auth_store._usage_aware_pick,
    ),
    # -- subagents ---------------------------------------------------------------
    "subagents.max_running": (3, lambda s, w: s.jobs.max_running),
    # Read at every launch by the resolver (BEN-7-D3), so the consumer IS the
    # reader: there is no session state to push the value into.
    "subagents.max_team_depth": (5, lambda s, w: read_max_team_depth()),
    # The policy key beside them, and the ONLY probe in this table that reads a
    # TOOL-BUILD product: ``subagents.models.*`` are launched-through (read per
    # spawn), while this one is baked into the ``task``/``agent`` schemas at
    # build time and reaches a running session only through the rebuild.
    "subagents.model_choice": ("model", _task_effort_arm),
    "subagents.models.lo": ("openai/lo-model", lambda s, w: _spawn_model(s, "lo")),
    "subagents.models.med": ("openai/med-model", lambda s, w: _spawn_model(s, "med")),
    "subagents.models.hi": ("openai/hi-model", lambda s, w: _spawn_model(s, "hi")),
    # Read-per-use like the models above, and observed through the very reader
    # the next child build calls, so the probe fails the day the build stops
    # re-reading config (the false-green the read-per-use block below exists to
    # prevent). Probed False because the default is True.
    "subagents.slim_child_knowledge": (False, lambda s, w: _child_knowledge_slimming(w)),
    # -- read-per-use consumers: observed THROUGH the consumer ------------------
    # Not through the watcher's snapshot (review round 3, M2). Asserting that a
    # key reached `watcher.values` is bookkeeping: it cannot tell "this key is
    # live" from "this key is parsed and nothing reads it", which is exactly the
    # blind spot that let M3 and round-2's B1 through. These consumers are all
    # genuinely read-per-use today, and the point of routing the probe through
    # them is that the guard notices the day one of them starts caching at
    # construction — the very change the deferred web-tools follow-up proposes.
    "fork.mode": ("window", lambda s, w: fork_mode(w.values)),
    "fork.cmux_placement": ("surface", lambda s, w: fork_cmux_placement(w.values)),
    "web_search.strategy": ("ordered", lambda s, w: _search_settings(w).strategy),
    "web_search.providers": (["brave"], lambda s, w: list(_search_settings(w).providers)),
    # The opt-out list, read through the same per-call loader: an exclusion must
    # apply on the NEXT search with no reload, exactly like the priority list.
    "web_search.excluded_providers": (
        ["exa"],
        lambda s, w: list(_search_settings(w).excluded_providers),
    ),
    "web_search.timeout_seconds": (5.0, lambda s, w: _search_settings(w).timeout_seconds),
    "web_search.searxng_endpoint": (
        "http://searx.local",
        lambda s, w: _search_settings(w).searxng_endpoint,
    ),
    # The evidence pass and the read tool are read through the SAME per-call
    # loader the search settings above use, so the probe goes through it.
    "web_search.deepseek_evidence": (True, lambda s, w: _search_settings(w).deepseek_evidence),
    # Defaults to True, so the probe disables it -- the tuple is (value written,
    # reader), and a reader that negated would report the BASELINE as the change.
    "web_search.read_enabled": (False, lambda s, w: _search_settings(w).read_enabled),
    # The Claude-subscription opt-in defaults to False and gates the Anthropic
    # native leg's subscription mode; `execute_web_search` rebuilds settings per
    # call, so a toggle from another process reaches the very next search.
    "web_search.claude_subscription_search": (
        True,
        lambda s, w: _search_settings(w).claude_subscription_search,
    ),
    "web_fetch.timeout_seconds": (5.0, lambda s, w: _fetch_settings(w).timeout_seconds),
    "web_fetch.max_bytes": (1_048_576, lambda s, w: _fetch_settings(w).max_bytes),
    "web_fetch.max_redirects": (1, lambda s, w: _fetch_settings(w).max_redirects),
    "web_fetch.cache_ttl_seconds": (0, lambda s, w: _fetch_settings(w).cache_ttl_seconds),
    "web_fetch.allow_private": (True, lambda s, w: _fetch_settings(w).allow_private),
    "web_fetch.render_backend": ("stdlib", lambda s, w: _fetch_settings(w).render_backend),
    "web_fetch.enrich": (False, lambda s, w: _fetch_settings(w).enrich),
    # Both retry knobs are read per fetch (the service resolves settings on every
    # call), so a change takes effect on the NEXT fetch with no reload — which is
    # what LIVE means here.
    "web_fetch.max_attempts": (1, lambda s, w: _fetch_settings(w).max_attempts),
    "web_fetch.blocked_retry": (False, lambda s, w: _fetch_settings(w).blocked_retry),
    "bash.shell": ("/opt/probe/bash", lambda s, w: _bash_shell(w)),
    # ``hooks.*`` is read per tool call through a fresh ``ConfigManager``
    # (``hook_forwarding.forwarding_enabled`` / ``native_hooks_enabled``), so
    # an edit lands on the very next call — observed through that same reader,
    # not the raw mapping.
    "hooks.native": (True, lambda s, w: _native_hooks(w)),
    "hooks.forward_claude": (True, lambda s, w: _hook_forwarding(w)[0]),
    "hooks.forward_codex": (True, lambda s, w: _hook_forwarding(w)[1]),
    # ``tools.search_interception.*`` is read per ``bash`` call through a fresh
    # ConfigManager (``builtin._search_interception_config``), so an edit lands on
    # the next command — observed through that same reader, not the raw mapping.
    # ``guardrails.*``: read per checked call by ``guardrails.check.read_settings``.
    # The three LOOSENING keys reach the file live, but a write from another
    # process (this probe's shape) does NOT authorise them for the session (S5):
    # each probe observes the reader with an operator's authorisation AND that
    # the session's own authorised set stayed empty.
    "guardrails.enabled": (
        False,
        lambda s, w: _guardrails(w).enabled if not s._guard_authorised_loosenings else "armed",
    ),
    "guardrails.judge_timeout_s": (7.5, lambda s, w: _guardrails(w).judge_timeout_s),
    # ``rules_dir`` is additive (R2-2), not a loosening: it applies live.
    "guardrails.rules_dir": ("/tmp/rules-probe", lambda s, w: str(_guardrails(w).rules_dir)),
    "guardrails.critical_override": (
        True,
        lambda s, w: (
            _guardrails(w).critical_override if not s._guard_authorised_loosenings else "armed"
        ),
    ),
    "tools.search_interception.enabled": (False, lambda s, w: _search_interception(w)[0]),
    "tools.search_interception.block": (False, lambda s, w: _search_interception(w)[1]),
    "tools.search_interception.rg_excludes": (False, lambda s, w: _search_interception(w)[2]),
    # Read per MCP result by ``mcp.manager.read_result_normalization_mode``, so a
    # write lands on the next tool call. Observed as the transform actually applied
    # to a formatted result; ``strip-links`` because ``off`` would also match a
    # reader that never ran the normalizer at all.
    "mcp.result_normalization": ("strip-links", lambda s, w: _mcp_result_normalization_applied(w)),
    # Read per MCP search result by ``mcp.manager.read_search_snippet_chars``.
    # Observed as the clipped snippet's actual length (400 before, 120 after),
    # not the reader's return value.
    "mcp.search_snippet_chars": (120, lambda s, w: _mcp_search_snippet_chars_applied(w)),
    # Read per MCP result by ``mcp.manager.read_result_text_rendering``.
    # Observed as the form the model receives (rendered text before, the
    # server's JSON after), not the reader's return value.
    "mcp.result_text_rendering": (False, lambda s, w: _mcp_result_text_rendering_applied(w)),
    # ``bash.query_budget.*`` is the same shape: read per ``bash`` call through a
    # fresh ``ConfigManager`` (``builtin._query_budget_config``), so an edit lands
    # on the next command. Observed through that reader, not the raw mapping.
    "bash.query_budget.enabled": (False, lambda s, w: _query_budget(w).enabled),
    "bash.query_budget.stop": (False, lambda s, w: _query_budget(w).stop),
    "bash.query_budget.seconds": (17, lambda s, w: _query_budget(w).seconds),
    # LIVE because the reader re-reads the file per call: the send tool asks
    # ``journal_unconfirmed_enabled()`` at the moment it writes the notice, and
    # that function builds a fresh ``ConfigManager(config_dir())`` every time
    # (``mobile/peer_send.py``), so a write from another process lands on the very
    # next send. The observer is that function, on the watched directory, so the
    # probe moves exactly when the send path would.
    "send.journal_unconfirmed": (True, lambda s, w: journal_unconfirmed_enabled()),
    # ``shell_environment.*`` is deliberately NOT here (review round 1, M2): the
    # policy is resolved once per process, so it is a NEW-LAUNCH key and the
    # non-LIVE guard below is what covers it, from the other direction.
    # -- web_tools: the inventory after the next turn boundary -----------------
    # Observed through the SAME reconcile the turn start runs, on a session
    # whose inventory starts with both tools, so a disable is seen as the tool
    # leaving. The per-call gate inside the tools is covered separately.
    # The deferral kill switch. LIVE because ``Session._apply_config_change``
    # re-reads it into the publish filter and the next turn publishes the array
    # in force then — a session mid-turn keeps the array it already sent (the
    # turn latch), which is what makes the array position 0 cache-stable.
    "tools.defer": (False, lambda s, w: _deferral_reaches_the_wire(s)),
    "web_search.enabled": (False, lambda s, w: _web_tool_offered(s, "web_search")),
    "web_fetch.enabled": (False, lambda s, w: _web_tool_offered(s, "web_fetch")),
    # -- remote compute (preview): the consent gate for sending work off-device -
    # LIVE because nothing caches it: ``is_enabled`` re-reads config.yml on every
    # call and the capability bit is in the per-call live half of the feature
    # map. Observed through the capability map itself, which is what the GUI and
    # the phone read, so a write from another process must flip the bit there.
    "remote_compute.enabled": (
        True,
        lambda s, w: _remote_compute_advertised(),
    ),
    # -- proactive class: the arm path re-reads every bound --------------------
    # The patience bounds guard a HIDDEN mechanism, and the reader is exactly
    # ``patience.policy(config_dir())`` — called at the moment a wait is armed
    # (and again when a fire classifies itself), which is what makes the
    # section LIVE: a write from another process lands on the NEXT arm, while an
    # episode already in flight keeps the numbers it armed with (§8.2.4). The
    # probes observe through that very function on the watched directory, so
    # they move exactly when the arm path would.
    "proactive.patience.default_ms": (421_000, lambda s, w: _patience_policy().default_ms),
    "proactive.patience.backoff": (5, lambda s, w: _patience_policy().backoff),
    "proactive.patience.max_attempts": (7, lambda s, w: _patience_policy().max_attempts),
    "proactive.patience.episode_ttl_ms": (8_888_000, lambda s, w: _patience_policy().ttl_ms),
    "proactive.patience.max_pending": (2, lambda s, w: _patience_policy().max_pending),
    # -- projects: the staleness window, resolved per use --------------------
    # ``projects.stale_after_s()`` re-reads ``config.yml`` (mtime-checked) at
    # every staleness computation — the badge, the tool rows, the completion
    # check and the wake trigger's snapshot — so a write from another process
    # lands on the NEXT computation, in this process or any other. The observer
    # is that very resolver against the watched directory, in the setting's own
    # units (hours).
    "projects.stale_after_hours": (2, lambda s, w: stale_after_s() / 3600.0),
    # -- memory: ``memory_capture.policy`` re-reads config.yml on EVERY tool call, capture
    # pass and suggestion, so a write from another process lands on the next use. The
    # shipped default is ON, hence the probe value is False. Observed through that very
    # reader against the watched directory.
    "memory.enabled": (False, lambda s, w: policy(w.config_dir)["enabled"]),
    "memory.capture": (False, lambda s, w: policy(w.config_dir)["capture"]),
    "memory.capture.locators": (True, lambda s, w: policy(w.config_dir)["locators"]),
    "memory.suggest": (False, lambda s, w: policy(w.config_dir)["suggest"]),
    # -- team_bridge: the local machine prefs, observed through the public
    # bridge settings plumbing the status route's ``local`` block calls -------
    # The section is LIVE because the surfaces consult these keys on every
    # paint (the composed gate, RFC §5.4) — no restart. Observed through
    # ``TeamBridgeSettings.from_config`` (the normalising reader IS what makes
    # a stored value consumable, so the reader is what must move), never the
    # raw document. The CI honesty test failed by name without these:
    # "LIVE sections with no live-apply probe: ['team_bridge']". The shipped
    # default is OFF (consent hold), hence the probe value is True.
    "team_bridge.enabled": (True, lambda s, w: _bridge_settings().enabled),
    "team_bridge.session": (
        "synthetic-live-probe-session",
        lambda s, w: _bridge_settings().session,
    ),
    # Observe the receiver's production reader, not just the written document:
    # the next screening turn must see a choice saved by another process.
    "team_bridge.screening.model": (
        "radient/probe-screening-model",
        lambda s, w: _screening_model(),
    ),
    # The screening spend ceilings. LIVE for the same reason the two rows above
    # are: the receiver re-reads the subtree on every ``Store`` construction. The
    # probe values are the shipped defaults nudged inside their nesting (each is
    # a valid set against its siblings, so the write path accepts it and the
    # clamp never has to correct it).
    # The owner-release hold gate. Shipped default is ON (a person-controlled
    # hold, never an admit), hence the probe value is False: the write must
    # close the receiver's work-scope release gate, not just change the file.
    "team_bridge.hold_release": (False, lambda s, w: _hold_release_gate()),
    "team_bridge.screening.budget_per_hour": (
        420,
        lambda s, w: _screening_budget().account,
    ),
    "team_bridge.screening.unaddressed_budget_per_hour": (
        360,
        lambda s, w: _screening_budget().unaddressed,
    ),
    "team_bridge.screening.ambient_budget_per_hour": (
        320,
        lambda s, w: _screening_budget().ambient,
    ),
    "team_bridge.screening.sender_budget_per_hour": (
        220,
        lambda s, w: _screening_budget().sender,
    ),
    # -- hub_org: the org Agent Hub auto-enrol switch ---------------------------
    # LIVE because the enrol path re-reads it from config.yml at every boundary
    # (sign-in, refresh) rather than caching it on the Session. Observed through
    # that very reader, ``hub_org.settings.auto_enrol_enabled``, on the watched
    # directory. The shipped default is ON, hence the probe value is False.
    "hub.org.auto_enrol": (False, lambda s, w: auto_enrol_enabled(w.config_dir)),
    # -- asks: the lapsed-ask display window (decisions D8/D9) -----------------
    # Observed through the ONE reader every surface calls per publish/request
    # (``asks.visibility``), on the watcher's directory. That the RUNNING
    # session's wire moves on the change (``_apply_config_change`` republishes)
    # is proven end to end in ``tests/unit/asks/test_ask_wire.py``
    # (``test_a_running_session_republishes_when_the_window_changes``).
    "asks.lapsed_visible_for": ("1h", lambda s, w: _lapsed_choice(w)),
    # -- librarian: the cadence engine's own readers ---------------------------
    # The pause/at/budget keys are read by ``proactive.policy`` at the next
    # reconcile; ``librarian.name`` by the receipts' display reader. The
    # session half is ``_aida_reconcile_now`` dispatching to her engine on the
    # same watcher tick (proven end to end in
    # ``tests/unit/librarian/test_librarian_proactive.py``).
    "librarian.enabled": (False, lambda s, w: _librarian_policy(w).enabled),
    "librarian.name": ("Archivist", lambda s, w: _librarian_name(w)),
    "librarian.cadence.at": ("05:00", lambda s, w: _librarian_policy(w).at),
    "librarian.cadence.paused": (True, lambda s, w: _librarian_policy(w).paused),
    "librarian.cadence.max_extra_per_day": (
        3,
        lambda s, w: _librarian_policy(w).max_extra_per_day,
    ),
    "librarian.cadence.min_gap_minutes": (30, lambda s, w: _librarian_policy(w).min_gap_minutes),
    # -- mesh moves: the working-set readers a move calls per request ----------
    # No ``Session`` holds these: the move handlers in ``network/workset_move.py``
    # and ``network/mobility.py`` call ``workset.cap_bytes(server.root)`` /
    # ``workset.restore_roots(server.root)`` on every move, and each opens
    # config.yml afresh through ``store.read_config``. Observing those readers on
    # the watcher's directory (the config root a mesh server is handed) is the
    # exact read the next move makes, so a row moving here is the LIVE claim. 64 MiB
    # sits inside the registry's 1 MiB–16 GiB range; the roots compare as a list
    # because the reader returns a tuple.
    "mesh.move.working_set_max_bytes": (
        64 * 1024 * 1024,
        lambda s, w: _workset().cap_bytes(w.config_dir),
    ),
    "mesh.move.working_set_roots": (
        ["~/code", "~/work"],
        lambda s, w: list(_workset().restore_roots(w.config_dir)),
    ),
    # -- guard_work_safety: standing work-safety policy (S-25.2 local-only) ----
    # LIVE because ``read_standing_policy_v1`` re-reads ``config.yml`` directly
    # on each pause/milestone classification rather than caching on ``Session``.
    "guard.work_safety.standing_policy_v1.merge_autonomous": (
        "yes",
        lambda s, w: _guard_standing_policy(w).merge_autonomous,
    ),
    "guard.work_safety.standing_policy_v1.deploy_autonomous": (
        "yes",
        lambda s, w: _guard_standing_policy(w).deploy_autonomous,
    ),
    "guard.work_safety.standing_policy_v1.continue_in_scope": (
        "yes",
        lambda s, w: _guard_standing_policy(w).continue_in_scope,
    ),
    # -- voice_lock: Radient Voice Lock Stage A speaker-isolated STT -----------
    # LIVE because every transcription entry point (``/v1/stt/transcribe``,
    # Desktop Voice Mode, the mobile STT bridge, and ``stt.cascade``) calls
    # ``configured_voice_lock`` / ``resolve_voice_lock_config`` per request,
    # re-reading ``config.yml`` directly from disk rather than caching on
    # ``Session``. Observed through those exact readers against a retained
    # ``ConfigManager`` for the watched directory.
    "stt.voice_lock.mode": (
        "voiceprint",
        lambda s, w: _voice_lock_config(w).mode,
    ),
    "stt.voice_lock.profile_id": (
        "vp_probe_profile_0001",
        lambda s, w: _voice_lock_config(w).profile_id,
    ),
    "stt.voice_lock.sensitivity": (
        "strict",
        lambda s, w: _voice_lock_config(w).sensitivity,
    ),
    "stt.voice_lock.fail_mode": (
        "closed",
        lambda s, w: _voice_lock_config(w).fail_mode,
    ),
}

#: LIVE sections whose keys have no session-side apply because a HOST owns
#: them (``appearance``: ``OperatorApp._on_config_change`` applies
#: ``display.*``/``tui.theme``; covered in the TUI suite).
#:
#: ``approvals`` is here because the approval MODE lives in the host's gate,
#: not in the ``Session``: the runtime's ``ServingSessionHandle._auto_approve``
#: (``tests/unit/session/runtime/test_serving_approvals_live.py``) and the
#: TUI's ``_approve_all`` (``tests/unit/tui/test_config_change_notice.py``).
#: The session only holds whatever gate closure the host installed.
#:
#: A file write reaches a running gate in the directions the HOST authorises,
#: which since #1282 is not symmetric: a tightening always propagates, a
#: loosening only when the write is the host's own through the settings facade
#: (``harness.approval.loosening_is_authorised``). A probe in THIS file could
#: only assert a transition the host refused, so the two hosts each pin their
#: half where the gate lives, including the refusal.
#:
#: ``runtime`` is here for the same reason and a sharper one: its keys are
#: read at COMMAND time by the surface that acts on them, so there is no
#: session attribute for a probe to observe moving.
#: ``runtime.background_on_resume`` is read by ``/resume`` in the TUI when it
#: decides what to do with the session being left, and
#: ``runtime.unattended_gate_timeout`` is read by the RUNTIME's gate at the
#: moment a question parks — a different process from the ``Session`` this
#: file drives. Both are covered where they live: the resume behaviour in the
#: TUI suite, the gate policy in ``tests/unit/session/runtime/test_parked_gates.py``.
#:
#: ``desktop`` is here for the ``runtime`` reason exactly: its one key is read
#: at CLICK time, by the notification's click handler, which is a fresh process
#: macOS handed an activation and has no ``Session`` at all. There is nothing
#: for a probe in this file to watch move. Its live read is
#: ``tui/resume_click.py::_configured_launch_command``, covered by
#: ``tests/unit/tui/test_resume_click.py`` (the argv it builds from a set
#: command, the discovery order when it is unset, and the fall-through).
#:
#: ``keymap`` is host-owned in the same sense as ``appearance``, and more
#: strictly: a hotkey is a ``BindingsMap`` entry on the ``OperatorApp``, and a
#: ``Session`` has no bindings at all, so there is no session attribute for a
#: probe here to watch move. Its live apply is
#: ``OperatorApp._apply_keymap``, driven from BOTH branches of
#: ``_on_config_change`` and covered in the TUI suite
#: (``tests/unit/tui/test_keymap_pilot.py``), which asserts the same two
#: directions this file does: a write from another process reaches a running
#: app, and a write from the /settings page in THIS process moves this pane.
#:
#: ``memory_guard`` is host-owned for the ``desktop`` reason: its keys are read
#: at COMMAND time by the bash tool, not by the ``Session``. ``execute_bash``
#: builds a fresh ``ConfigManager(config_dir())`` per call (the same shape as
#: ``_configured_bash_shell`` next to it), so a write from another process lands
#: on the very next command and there is no session attribute for a probe here to
#: watch move. Its live read is covered where it lives:
#: ``tests/unit/test_memory_guard.py`` (the budget resolution and the kill) and the
#: settings path-pin test in ``tests/unit/test_settings_io.py``.
#:
#: ``aida`` is host-owned in the same shape, for two reasons that are both about
#: WHERE the live half lives rather than about whether it exists. (1) Nothing here
#: is read off a session ATTRIBUTE: ``paused``/``enabled`` are enforced by the
#: engine's delivery guard and load filter reading config at the moment of use,
#: and the cadence's schedule state belongs to her session's engine — so a probe
#: over this file's ``make_session`` could watch nothing move even if it had the
#: right session, and it does not: the harness session's directory is not hers, so
#: ``_aida_duty`` is False by construction. (2) The live halves ARE proven, where
#: they live: ``tests/unit/aida/test_aida_session_hooks.py`` drives a config write
#: from another ``ConfigManager`` into a real watcher subscribed to HER session
#: and asserts her rows drop (and the fire-time guard drops a held occurrence),
#: and ``tests/unit/aida/test_aida_supervisor_hold.py`` pins the supervisor skip.
#: The per-key scope caveat — pause acts at once, the rest are read when she next
#: acts — is stated in the section description the page renders.
#: ``hub`` is host-owned in the same shape: nothing is read off a session
#: attribute. The hub update runner (a daemon task, not a ``Session``) re-reads the
#: four keys from disk at the top of every tick and before every interval sleep
#: (``HubSyncSettings.read_fresh``), so a write from ANOTHER process lands within one
#: tick. That live half is proven where it lives:
#: ``tests/unit/hub_sync/test_runner.py`` (a runner holding a stale ``ConfigManager``
#: follows a write made through a second one) and
#: ``tests/unit/hub_sync/test_settings.py`` (``read_fresh`` sees another manager's write).
#: ``wakes`` is host-owned in the ``runtime``/``desktop`` shape: its keys are
#: read at USE time by the wake-trigger stack — the supervisor's evaluation
#: pass (a different process from the ``Session`` this file drives) reads the
#: published snapshot, and the sweep honours the master and per-source
#: switches when it decides whether to create a record. Nothing in a
#: ``Session`` watches an attribute, so a probe here could watch nothing move.
#: The live halves are proven where they live: ``tests/unit/wakes/test_triggers.py``
#: drives a settings-facade write (the shape every TUI/UI/CLI edit takes) into
#: the published snapshot and pins the very next read and the switches'
#: suppression of a sweep; ``tests/unit/wakes/test_supervisor.py``'s
#: ``test_serve_once_evaluates_a_trigger_and_engages`` runs the whole evaluation
#: path with the snapshot in play. Scope caveat, stated in the section
#: description the page renders: a facade write lands at the next evaluation
#: pass, and a hand-edited ``config.yml`` at the next publish point (her
#: reconcile).
#: ``speech`` is host-owned in the ``hub`` shape: nothing is read off a
#: ``Session`` attribute at all. The ``speech.voice.*`` keys are read PER REQUEST
#: by the server route, through ``tts.descriptor.descriptor_from_config``, which
#: calls ``ConfigManager.get_nested_value`` on the manager the route was handed —
#: so a write from another process (a ``/settings`` page, ``lop config edit``,
#: the desktop ``PATCH /v1/settings/{key}``) is picked up by the next spoken
#: message with no relaunch. A probe here could watch nothing move, because no
#: session holds these values. The live half is proven where it lives:
#: ``tests/unit/tts/test_descriptor_config.py`` drives a settings-facade write
#: (the shape every TUI/UI/CLI edit takes) and pins that the very next
#: ``descriptor_from_config`` reads it, and
#: ``tests/unit/server/test_server_speech.py`` pins the descriptor the route
#: BUILDS from those keys on every request. The end-to-end half was measured on
#: a running daemon: a write through ``settings_io.write_setting`` landed in the
#: hub request body on the next call, with no restart (voicing S2 QA round 1).
#: ``static`` is host-owned the same way: ``static.roots`` is read PER REQUEST by the
#: ``/v1/static/*`` routes straight off ``config.yml`` (``read_config_values``) and no
#: ``Session`` holds it. Proven in ``tests/unit/server/test_static_roots.py::
#: test_a_write_from_another_process_takes_effect_without_a_restart``.
#: ``mesh_updates`` is host-owned in the ``runtime`` shape: its one key gates what an
#: UPDATE does next, not what a session does. The update front ends read it at their
#: own start (``update._roll_after_update`` → ``rollouts.open_after_update``) and the
#: relay's rollout driver re-reads it before every ask
#: (``rollouts.rollout_policy``), so ``off`` halts a policy-driven roll at its next
#: member boundary. No ``Session`` holds it, so a probe here could watch nothing
#: move. The live halves are proven where they live:
#: ``tests/unit/network/test_rollouts.py`` drives the driver's halt (off mid-roll →
#: no next ask; auto → the ask proceeds) and the reader's shapes, and
#: ``tests/unit/test_update.py`` drives the front-end exits through the real
#: ``update_command`` (the record it opens; the suppression row ``--no-roll`` writes).
HOST_OWNED_LIVE_SECTIONS = {
    "hub",
    "appearance",
    "runtime",
    "approvals",
    "keymap",
    "desktop",
    "memory_guard",
    "aida",
    "wakes",
    "speech",
    "static",
    "mesh_updates",
    # ``composer`` is host-owned: its one key, ``delivery.busy_default``, decides
    # how the TUI composer and the desktop app deliver a message sent to a BUSY
    # session. Both read config.yml at SUBMIT time (``OperatorApp._busy_delivery_mode``
    # -> ``_config_values``), not a ``Session``, so a probe here could watch
    # nothing move. The live half is proven where it lives:
    # ``tests/unit/tui/test_busy_delivery.py`` drives ``_busy_delivery_mode`` off
    # the config values for each mode and a hand-edited bad value.
    "composer",
    # ``updates`` is host-owned in the ``mesh_updates`` shape: its two keys decide
    # what an UPDATE does to older install generations, not what a session does.
    # ``update.auto_prune_policy`` re-reads config.yml at every promotion tail, so
    # an edit applies to the next update with no restart. The live half is proven
    # in ``tests/unit/test_capacity_recovery.py`` (the off switch and keep margin
    # rewritten between updates in one process take effect on the next one).
    "updates",
    # ``runtime_memory_guard`` is host-owned in the ``memory_guard`` shape: its keys
    # (``session.runtime_memory.enabled`` / ``limit_mb``) bound what the WAKE
    # SUPERVISOR's memory sweep may end, not what a session does. The sweep
    # (``_MachineMemorySweep.sweep_runtimes`` -> ``runtime_memory_pass`` with no
    # ``settings``) re-reads config.yml every pass, so an edit applies on the next
    # pass with no restart; no ``Session`` holds it, so a probe here could watch
    # nothing move. The live half is proven in
    # ``tests/unit/session/runtime/test_runtime_memory.py::test_live_*`` (``enabled``
    # and ``limit_mb`` rewritten between two passes on one tracker take effect on
    # the next pass, each with a no-edit negative control).
    "runtime_memory_guard",
    # ``console`` is host-owned in the ``desktop``/``runtime`` shape: the limits are
    # admission policy for the DESKTOP CONSOLE HOST, not for a Python ``Session`` —
    # nothing in ``Session`` reads the ``console`` block, so a probe in this file
    # would watch nothing move. The live half is the host's own watcher:
    # ``src/main/console/index.ts`` registers ``watchQuickSend(... onConfigChange:
    # () => registry.setPolicy(readConsolePolicy(...)))``, so a config.yml write
    # reaches a RUNNING app without terminating any surface — which is exactly what
    # LIVE promises. That live apply lives in the desktop app's suite
    # (``scripts/console-host.test.mjs``: the registry's admission against
    # ``policy.maxLive``/``userReserved``), the same split ``desktop`` uses.
    "console",
    # ``phone_access`` is host-owned in the ``static`` shape: its one key,
    # ``tunnel.auto_setup_after_login``, gates what a verified Radient SIGN-IN
    # does next, not what a session does. ``tunnels.install.auto_setup_enabled``
    # re-reads config.yml on EVERY call (``read_config_values``, no memo of its
    # own), and ``auto_setup_after_login`` calls it once per sign-in — invoked by
    # ``providers.auth_store`` after each verified credential write, in whichever
    # process wrote it (``lop serve``, the desktop, the TUI). No ``Session``
    # holds the switch, so a probe here could watch nothing move. Proven in
    # ``tests/unit/test_tunnel_remedies.py::
    # test_a_config_write_reaches_the_next_sign_in_without_a_restart`` (on → a
    # ``write_setting`` false → the next sign-in declines → true → it runs, in
    # one process with no reload).
    "phone_access",
    # ``voice`` is host-owned in the ``static`` shape: ``voice.max_spoken_chars`` is
    # read PER REQUEST off config.yml by ``POST /v1/desktop/voice/text``
    # (``desktop_voice._max_spoken_chars``), and no ``Session`` holds it, so a probe
    # here could watch nothing move. Proven in ``tests/unit/server/
    # test_desktop_voice.py::test_text_honours_the_configured_cap_read_from_disk``.
    "voice",
    # ``vpn`` is host-owned: ``vpn.enabled``, ``vpn.profiles``,
    # ``vpn.defer_while_active_s`` and ``vpn.prevent_idle_sleep`` govern the
    # machine-level VPN supervisor daemon (``local_operator.vpn.service`` /
    # ``local_operator.vpn.install.sync_vpn_service``), not a Python ``Session``.
    # ``VpnService`` re-reads ``config.yml`` on every loop tick via
    # ``VpnSettings.from_config_dir``, and every ``vpn.*`` settings write reconciles
    # the daemon immediately via ``sync_vpn_service``. Proven in
    # ``tests/unit/vpn/test_vpn.py``
    # (``test_service_retires_cleanly_when_disabled_and_manages_caffeinate``,
    # ``test_setting_tool_triggers_vpn_service_sync``,
    # ``test_m2_cli_config_edit_clear_reconciles_vpn_service``).
    "vpn",
}


def _live_sections() -> set[str]:
    return {s.name for s in settings_io.SECTIONS if s.scope is settings_io.Scope.LIVE}


@pytest.mark.asyncio
@pytest.mark.parametrize("key", sorted(LIVE_KEY_PROBES))
async def test_a_write_from_another_process_reaches_the_running_session(
    tmp_path, key, monkeypatch
) -> None:
    value, observe = LIVE_KEY_PROBES[key]
    setting = settings_io.resolve_key(key)
    assert setting is not None
    assert value != setting.default, f"{key}: the probe must write a NON-default value"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    # Some consumers resolve their own directory through `paths.config_dir()`
    # rather than taking one (`Session._resolve_subagent_model` builds its own
    # `ConfigManager`). Pointing the env at the watched directory is what makes
    # those probes read the file under test instead of the operator's real one.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    if key == "bash.heavy_jobs.enabled":
        monkeypatch.setenv("LOCAL_OPERATOR_HEAVY_JOB_SLOTS", "1")
        monkeypatch.setenv("LOCAL_OPERATOR_SESSION_ID", "syn-live-heavy-job")
    # A real file to diff against. ``hosting`` is seeded to the session's own
    # provider (``MODEL`` is ``test/m``) so the ``model_name`` probe exercises
    # the common case — a bare ``model_name`` edit with ``hosting`` unchanged —
    # and resolves to a provider that needs no network.
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    if key == "retry.usageAwareAccountPick":
        # This row proves an actually legacy configuration. An explicit
        # canonical policy must win over legacy edits, so do not accidentally
        # test the old flag underneath a freshly materialized canonical value.
        manager = ConfigManager(config_dir)
        retry = dict(manager.get_config_value("retry"))
        retry.pop("accountSelectionPolicy", None)
        retry.pop("account_selection_policy", None)
        retry["usageAwareAccountPick"] = True
        # The pops are a DELIBERATE removal, and a mapping write now merges into
        # the file, so they must be declared or the canonical policy is copied
        # straight back and the row never tests a legacy config (PR #2819).
        manager.set_config_value(
            "retry",
            retry,
            drop={
                ("retry", "accountSelectionPolicy"): "seeding a legacy config",
                ("retry", "account_selection_policy"): "seeding a legacy config",
            },
        )

    stream = RebindableStream(dict(ConfigManager(config_dir).get_config().values))
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())
    # Through the process registry, not a bare ``ConfigWatcher``: the web-tool
    # reconcile reads ``existing_watcher()`` for its snapshot, which is the
    # contract the module docstring imposes on every listener-side consumer.
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)

    async def observed() -> Any:
        result = observe(session, watcher)
        return await result if inspect.isawaitable(result) else result

    try:
        before = await observed()
        assert before != value, f"{key}: the session already held the probe value"

        write_from_another_process(config_dir, key, value)
        change = watcher.poll_now()

        assert change is not None and key in change.changed_keys
        assert await observed() == value
        if key == "bash.heavy_jobs.enabled":
            # Complete the on -> off -> on cycle via the same external-write
            # and watcher path, proving the gate resumes in this session.
            write_from_another_process(config_dir, key, True)
            restored = watcher.poll_now()
            assert restored is not None and key in restored.changed_keys
            assert await observed() is True
    finally:
        await session.dispose()


def test_every_live_section_is_exercised_and_every_probe_is_live() -> None:
    """Registry honesty, both directions, failing BY NAME.

    A section relabelled LIVE needs a probe here (or an entry in the explicit
    TUI-owned list); a probe here for a key in a non-LIVE section means the
    code went live and the label did not follow.
    """
    live = _live_sections()
    probed_sections = {
        cast(settings_io.Setting, settings_io.resolve_key(k)).section for k in LIVE_KEY_PROBES
    }
    unprobed = live - probed_sections - HOST_OWNED_LIVE_SECTIONS
    assert not unprobed, f"LIVE sections with no live-apply probe: {sorted(unprobed)}"
    mislabelled = {
        k
        for k in LIVE_KEY_PROBES
        if cast(settings_io.Setting, settings_io.resolve_key(k)).section not in live
    }
    assert not mislabelled, f"probed as live but not in a LIVE section: {sorted(mislabelled)}"
    # And every key of every probed LIVE section is probed, not just one per
    # section: a new key added to a LIVE section must prove it applies.
    for section in probed_sections:
        keys = {s.key for s in settings_io.settings_for(section)}
        missing = keys - set(LIVE_KEY_PROBES)
        assert not missing, f"{section}: LIVE keys without a probe: {sorted(missing)}"


#: Non-LIVE keys whose write DOES reach the session, with the reason that is
#: legitimate. Kept explicit so the guard below fails by name on a new one
#: rather than being widened silently.
#:
#: ``subagents.*`` and ``web_*.enabled`` cannot appear here — both are LIVE
#: now, so the honesty test above covers them from the other direction.
_NON_LIVE_KEYS_ALLOWED_TO_APPLY: dict[str, str] = {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    sorted(
        s.key
        for s in settings_io.SETTINGS
        if s.section not in _live_sections() and s.kind is not settings_io.Kind.READONLY
    ),
)
async def test_a_non_live_key_does_not_quietly_apply_to_a_running_session(tmp_path, key) -> None:
    """The direction the other honesty test cannot see (review round 1, M3).

    ``test_every_live_section_is_exercised_and_every_probe_is_live`` walks LIVE
    sections DOWNWARD: every LIVE section must have a key that provably applies.
    Nothing walked UPWARD — a key with a real live apply sitting in a NEW_LAUNCH
    section passed both directions of that test, which is exactly how
    ``providers.openai.api`` came to be applied live while the notice told the
    user it "takes effect on /new". A label that overstates is a nuisance; one
    that UNDERSTATES is the painted lie, because the user acts on it.

    Asserted BEHAVIOURALLY rather than by reading the source: write the key
    from a second ``ConfigManager``, tick, and require that the session's
    observable state did not move. That catches a future apply added anywhere
    in ``_apply_config_change``'s fan-out, not just a string this test knows to
    grep for.
    """
    setting = settings_io.resolve_key(key)
    assert setting is not None
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ConfigManager(config_dir).set_config_value("hosting", "")

    stream = RebindableStream(dict(ConfigManager(config_dir).get_config().values))
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())
    watcher = ConfigWatcher(config_dir)
    subscribe(session, watcher)

    def observe() -> tuple[Any, ...]:
        """Everything a non-LIVE key must NOT move.

        `retry.max_retries` is excluded deliberately: the co-write below moves
        it on purpose, so including it would make every case fail. The provider
        readers ARE included — without them the guard could not see M6, whose
        whole shape is a `providers.*` value riding along on the mapping rebind
        that a `retry.*` edit triggers. Observed through the same functions the
        client builder calls, not off the raw mapping.
        """
        retry = RetrySettings.from_settings(session.routing_settings)
        return (
            compaction_of(session).model_dump(),
            {k: v for k, v in retry.__dict__.items() if k != "max_retries"},
            session.jobs.max_running,
            _openai_api_mode(session.routing_settings),
            _anthropic_cache_ttl_1h_min_context_tokens(session.routing_settings),
            stream.auth_store._usage_aware_pick,
            stream.auth_store._account_selection_policy,
        )

    try:
        before = observe()
        # A value that differs from whatever is stored, typed to the setting.
        # Branched rather than built as a dict literal: a dict evaluates EVERY
        # value eagerly, so the INT arm ran `int("ask")` for an ENUM key.
        probe: Any
        if setting.kind is settings_io.Kind.ENUM:
            others = [c.value for c in setting.resolved_choices if c.value != setting.default]
            if not others:
                pytest.skip(f"{key} has a single choice; nothing to change it to")
            probe = others[0]
        elif setting.kind is settings_io.Kind.BOOL:
            probe = not bool(setting.default)
        elif setting.kind is settings_io.Kind.INT:
            probe = int(setting.default or 0) + 7
        elif setting.kind is settings_io.Kind.FLOAT:
            probe = float(setting.default or 0) + 3.5
        elif setting.kind is settings_io.Kind.TEXT:
            probe = "probe-value"
        elif setting.kind is settings_io.Kind.LIST:
            probe = ["probe"]
        elif setting.kind is settings_io.Kind.CASCADE:
            probe = {"default": ["probe/model"]}
        else:
            pytest.skip(f"{key}: no probe value for {setting.kind}")

        # Written TOGETHER with a LIVE `retry.*` key, in one tick (review round
        # 2, M6). Writing the non-LIVE key alone was the guard's blind spot:
        # the session rebinds the whole settings mapping when a `retry.*` key
        # moves, so a non-LIVE key sharing that mapping applies as a side
        # effect of its neighbour — invisible to a case that only ever changes
        # one key. The co-write reproduces the real shape (a `/settings` page
        # or an editor saving several keys at once) and is strictly stronger:
        # anything the single write caught, this catches too.
        write_from_another_process(config_dir, key, probe)
        live_probe = 1 + int(RetrySettings.from_settings(session.routing_settings).max_retries)
        write_from_another_process(config_dir, "retry.maxRetries", live_probe)
        change = watcher.poll_now()
        assert (
            change is not None and key in change.changed_keys
        ), f"{key}: the watcher did not see the write, so this test proved nothing"
        assert "retry.maxRetries" in change.changed_keys, (
            "the co-written LIVE key did not land in the same tick, so the "
            "mapping-rebind path this case exists to exercise never fired"
        )

        after = observe()
        if key in _NON_LIVE_KEYS_ALLOWED_TO_APPLY:
            return
        assert after == before, (
            f"{key} is in section {setting.section!r} (not LIVE), so the config-change "
            f"notice tells the user it 'takes effect on /new' — but writing it MOVED the "
            f"running session. Either give it a LIVE section (as providers.openai.api "
            f"got) or stop applying it."
        )
    finally:
        await session.dispose()


def test_the_scope_of_every_reclassified_key_is_the_one_its_consumer_earns() -> None:
    """Scope is a behavioral contract, not a side effect of section grouping.

    Approvals and web inventory remain live. Provider/model defaults seed new
    conversations only; store cleanup is applied at process startup.
    """
    scope_of = {s.name: s.scope for s in settings_io.SECTIONS}
    assert scope_of["model"] is settings_io.Scope.NEW_SESSIONS
    for key, section in (
        ("tool_approval_mode", "approvals"),
        ("web_search.enabled", "web_tools"),
        ("web_fetch.enabled", "web_tools"),
    ):
        setting = settings_io.resolve_key(key)
        assert setting is not None
        assert setting.section == section, key
        assert scope_of[section] is settings_io.Scope.LIVE, key
    # The agent shell policy is NEW-LAUNCH on purpose, and the reason is a
    # security one rather than a performance one: config.yml is writable by the
    # agent's own shell, so a policy re-read per command is a policy the
    # constrained party can turn OFF between two commands.
    assert scope_of["shell_environment"] is settings_io.Scope.NEW_LAUNCH
    # The cleanup policies live in their own sections (one per class) but are
    # still read only by the launch-time maintenance pass and its hourly sweep.
    for key, section in (
        ("auto_save_conversation", "session"),
        ("session.cleanup.enabled", "session_cleanup"),
        ("session.cleanup.delegated.enabled", "session_delegated"),
        ("session.cleanup.delegated.max_age_hours", "session_delegated"),
    ):
        setting = settings_io.resolve_key(key)
        assert setting is not None
        assert setting.section == section, key
        assert scope_of[section] is settings_io.Scope.NEW_LAUNCH, key


# ---------------------------------------------------------------------------
# The three apply paths in detail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compaction_is_recoerced_into_a_fresh_object(tmp_path) -> None:
    """The read sites hold the attribute, not the object: a pass in flight
    keeps what it captured, the next check sees the new one."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ConfigManager(config_dir).set_config_value("hosting", "")
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    watcher = ConfigWatcher(config_dir)
    subscribe(session, watcher)
    try:
        captured = compaction_of(session)
        write_from_another_process(config_dir, "compaction.threshold_percent", 0.5)
        watcher.poll_now()
        assert compaction_of(session) is not captured
        assert captured.threshold_percent == CompactionSettings().threshold_percent
        assert compaction_of(session).threshold_percent == 0.5
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_real_stream_fn_rebinds_and_keeps_its_route_state(tmp_path) -> None:
    """``SessionStreamFn.apply_settings`` on the production class: the mapping
    the per-call ``from_settings`` reads moves, and nothing else does — a
    pinned fallback must survive a threshold edit."""

    class FakeAuth:
        async def get_oauth_access(self, *args, **kwargs):
            return None

    stream = SessionStreamFn(cast(Any, FakeAuth()), {"retry": {"maxRetries": 10}}, "session-x")
    try:
        route_state = stream._route_state
        stream.apply_settings({"retry": {"maxRetries": 2}})
        assert RetrySettings.from_settings(stream.routing_settings).max_retries == 2
        assert stream._route_state is route_state
    finally:
        await stream.close()


@pytest.mark.asyncio
async def test_the_real_stream_fn_live_reloads_recovery_probe_settings(
    tmp_path, monkeypatch
) -> None:
    """Cross-process edits to all three ``retry.recoveryProbe*`` keys take
    effect live on a running ``Session`` + ``SessionStreamFn`` without a
    session restart, including cancelling/restarting an active probe loop and
    updating its interval/initial-delay schedule while keeping the fallback
    route pinned."""

    class FakeAuth:
        async def get_oauth_access(self, *args, **kwargs):
            return None

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)

    stream = SessionStreamFn(
        cast(Any, FakeAuth()),
        dict(ConfigManager(config_dir).get_config().values),
        "session-recovery-live",
    )
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        stream.restore_fallback("openai/gpt-5.4", None, "anthropic/claude-opus-4-6")
        stream._primary_spec = ModelSpec(
            provider="anthropic", model_id="claude-opus-4-6", context_window=200_000
        )
        stream._ensure_recovery_probe()
        initial_probe = stream._recovery_probe
        assert initial_probe is not None and initial_probe.is_running
        assert stream._route_state.probe_interval_ms == 1_800_000

        # 1. Interval change updates the live route state and RetrySettings.
        write_from_another_process(config_dir, "retry.recoveryProbeIntervalMs", 300_000)
        change = watcher.poll_now()
        assert change is not None and "retry.recoveryProbeIntervalMs" in change.changed_keys
        assert RetrySettings.from_settings(session.routing_settings).recovery_probe_interval_ms == (
            300_000
        )
        assert stream._route_state.probe_interval_ms == 300_000
        assert stream._route_state.active is not None
        assert stream._recovery_probe is not None and stream._recovery_probe.is_running

        # 2. Disabling stops the running probe controller while keeping the pin.
        running_probe = stream._recovery_probe
        write_from_another_process(config_dir, "retry.recoveryProbeEnabled", False)
        change = watcher.poll_now()
        assert change is not None and "retry.recoveryProbeEnabled" in change.changed_keys
        await asyncio.sleep(0)
        assert RetrySettings.from_settings(session.routing_settings).recovery_probe_enabled is False
        assert stream._recovery_probe is None
        assert not running_probe.is_running
        assert stream._route_state.active is not None

        # Re-enabling restarts the probe controller on the still-pinned route.
        write_from_another_process(config_dir, "retry.recoveryProbeEnabled", True)
        change = watcher.poll_now()
        assert change is not None and "retry.recoveryProbeEnabled" in change.changed_keys
        assert RetrySettings.from_settings(session.routing_settings).recovery_probe_enabled is True
        assert stream._recovery_probe is not None and stream._recovery_probe.is_running

        # 3. Initial delay change applies live to the next probe schedule.
        write_from_another_process(config_dir, "retry.recoveryProbeInitialDelayMs", 120_000)
        change = watcher.poll_now()
        assert change is not None and "retry.recoveryProbeInitialDelayMs" in change.changed_keys
        assert (
            RetrySettings.from_settings(session.routing_settings).recovery_probe_initial_delay_ms
            == 120_000
        )
        before_ms = int(time.time() * 1000)
        stream.restore_fallback("openai/gpt-5.4", None, "anthropic/claude-opus-4-6")
        after_ms = int(time.time() * 1000)
        assert before_ms + 120_000 <= stream._route_state.next_probe_at_ms <= after_ms + 120_000
    finally:
        await session.dispose()
        await stream.close()


@pytest.mark.asyncio
async def test_lowering_max_running_evicts_nothing_and_raising_it_promotes_the_queue(
    tmp_path,
) -> None:
    """Both directions of ``set_max_running`` through the session listener."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ConfigManager(config_dir).set_config_value("subagents", {"max_running": 1})
    session = make_session(tmp_path, RebindableStream({}))
    watcher = ConfigWatcher(config_dir)
    subscribe(session, watcher)
    try:
        session.jobs.set_max_running(1)
        started: list[str] = []

        async def runner(job_id, signal, on_update):
            started.append(job_id)
            return "done"

        first = session.jobs.register("task", "a", runner)
        assert session.jobs.at_capacity()
        parked = session.jobs.register("task", "b", runner, queued=True)
        assert parked in session.jobs.queued_ids()

        # Lower below the running count: nothing is cancelled.
        write_from_another_process(config_dir, "subagents.max_running", 1)
        write_from_another_process(config_dir, "subagents.max_running", 2)
        watcher.poll_now()
        assert session.jobs.max_running == 2
        # Raising promoted the parked job without waiting for a completion.
        assert parked not in session.jobs.queued_ids()
        assert session.jobs.get(first) is not None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_unsetting_max_running_restores_the_built_in_default(tmp_path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ConfigManager(config_dir).set_config_value("subagents", {"max_running": 3})
    session = make_session(tmp_path, RebindableStream({}))
    session.jobs.set_max_running(3)
    watcher = ConfigWatcher(config_dir)
    subscribe(session, watcher)
    try:
        setting = settings_io.resolve_key("subagents.max_running")
        assert setting is not None
        settings_io._delete(ConfigManager(config_dir), setting.path)
        watcher.poll_now()
        assert session.jobs.max_running == DEFAULT_MAX_RUNNING_JOBS
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_disposed_session_ignores_changes_and_unsubscribes(tmp_path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ConfigManager(config_dir).set_config_value("hosting", "")
    stream = RebindableStream({})
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())
    watcher = ConfigWatcher(config_dir)
    subscribe(session, watcher)
    await session.dispose()
    assert watcher._listeners == []
    write_from_another_process(config_dir, "retry.maxRetries", 1)
    watcher.poll_now()
    assert stream.applied == []


@pytest.mark.asyncio
async def test_the_local_fast_path_applies_on_the_writers_own_call_stack(tmp_path) -> None:
    """A ``/settings`` toggle in THIS process reaches THIS session before the
    write facade returns — no poll interval, no loop turn."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ConfigManager(config_dir).set_config_value("hosting", "")
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    watcher = process_watcher(config_dir)
    watcher.start()
    subscribe(session, watcher)
    try:
        setting = settings_io.resolve_key("compaction.enabled")
        assert setting is not None
        settings_io.write_setting(ConfigManager(config_dir), setting, False)
        assert compaction_of(session).enabled is False
    finally:
        await session.dispose()
        await watcher.stop()


# ---------------------------------------------------------------------------
# 8. Subagents follow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_subagent_follows_config_and_does_not_alias_its_parents_seed(
    tmp_path, monkeypatch
) -> None:
    """The ``model_copy`` at build is the child's INITIAL value; the
    subscription is what keeps it current. Both must hold: the child moves
    with the file, and the parent's object is not the same object."""
    from local_operator.harness import subagent as subagent_mod

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", "")

    parent = make_session(
        tmp_path,
        RebindableStream({}),
        compaction_settings=CompactionSettings(threshold_tokens=250_000),
    )
    watcher = process_watcher(config_dir)
    subscribe(parent, watcher)
    child = await subagent_mod._build_child_session(
        label="sub",
        prompt="do the thing",
        parent_session=parent,
        model_spec=None,
        job_id="job-1",
    )
    try:
        assert compaction_of(child) is not compaction_of(parent)
        assert compaction_of(child).threshold_tokens == 250_000
        assert len(watcher._listeners) == 2

        write_from_another_process(config_dir, "compaction.threshold_tokens", 99_000)
        watcher.poll_now()

        assert compaction_of(child).threshold_tokens == 99_000
        assert compaction_of(parent).threshold_tokens == 99_000
        assert compaction_of(child) is not compaction_of(parent)
    finally:
        await subagent_mod._dispose_child(child)
        assert len(watcher._listeners) == 1  # the child unsubscribed itself
        await parent.dispose()
        assert watcher._listeners == []
        await watcher.stop()


# ---------------------------------------------------------------------------
# 9. The model rule: follow the file iff the file chose the model
# ---------------------------------------------------------------------------


#: Events captured per session by ``_capture_events``, keyed by id.
_EVENTS: dict[int, list[Any]] = {}


def _notices(session: Session) -> list[str]:
    """Texts of every ``NoticeEvent`` the session emitted, via a real subscriber."""
    return [getattr(e, "text", "") for e in _EVENTS[id(session)] if e.type == "notice"]


def _capture_events(session: Session) -> None:
    events: list[Any] = []
    _EVENTS[id(session)] = events
    session.subscribe(events.append)


async def _settle(session: Session) -> None:
    import asyncio

    for _ in range(3):
        pending = [t for t in session._background_tasks if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_model_name_edit_never_rebuilds_an_existing_selection(tmp_path, monkeypatch):
    """Shared reloads cannot open an asynchronous model-adoption race at all."""
    from local_operator.model import configure as configure_mod

    def forbidden(*args, **kwargs):
        raise AssertionError("a default reload must not configure a conversation model")

    monkeypatch.setattr(configure_mod, "build_model_spec", forbidden)
    config_dir = tmp_path / "config"
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    session = make_session(tmp_path, RebindableStream({}))
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        for target in ("m-next", "m-after"):
            write_from_another_process(config_dir, "model_name", target)
            watcher.poll_now()
            await _settle(session)
            assert session.model.model_id == "m"
        assert any("new sessions" in n for n in _notices(session))
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_explicit_model_choice_keeps_its_model_and_says_so(tmp_path, monkeypatch) -> None:
    """A session the user pointed somewhere with ``/model`` is not moved by a
    default edit; it prints the keep notice naming ``/model saved``."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        session.set_model(MODEL.model_copy(update={"model_id": "chosen"}), explicit=True)
        assert session._explicit_model_choice is True

        write_from_another_process(config_dir, "model_name", "m-next")
        watcher.poll_now()
        await _settle(session)
        assert session.model.model_id == "chosen"
        keep = [n for n in _notices(session) if "keeping test/chosen" in n]
        assert keep and "new sessions" in keep[0] and "/model saved" in keep[0], _notices(session)
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("source, phrase", [("agent", "an agent profile"), ("flag", "a flag")])
async def test_an_agent_or_flag_sourced_session_gets_a_notice_only(
    tmp_path, monkeypatch, source: str, phrase: str
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    session = make_session(
        tmp_path,
        RebindableStream({}),
        compaction_settings=CompactionSettings(),
        model_source=source,
    )
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        write_from_another_process(config_dir, "model_name", "m-next")
        watcher.poll_now()
        await _settle(session)
        assert session.model.model_id == "m"
        assert any(
            "new sessions" in n and "keeping test/m" in n for n in _notices(session)
        ), _notices(session)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_child_session_never_follows_the_default_model(tmp_path, monkeypatch) -> None:
    """Silent, not even a notice: the child's spec was chosen at spawn and a
    review child losing its cache prefix mid-task is pure cost."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    session = make_session(
        tmp_path,
        RebindableStream({}),
        compaction_settings=CompactionSettings(),
        job_id="job-1",
        model_source="child",
    )
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        write_from_another_process(config_dir, "model_name", "m-next")
        watcher.poll_now()
        await _settle(session)
        assert session.model.model_id == "m"
        assert _notices(session) == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_unknown_provider_in_config_warns_and_does_not_switch(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        write_from_another_process(config_dir, "hosting", "no-such-provider")
        watcher.poll_now()
        await _settle(session)
        assert (session.model.provider, session.model.model_id) == ("test", "m")
        warnings = [
            e
            for e in _EVENTS[id(session)]
            if e.type == "notice" and getattr(e, "kind", "") == "info"
        ]
        assert warnings and "keeping test/m" in warnings[0].text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_writing_pane_is_a_no_op(tmp_path, monkeypatch) -> None:
    """``/model default p/id`` in THIS session: the runtime already switched
    (explicit) and the disk change names the model it is on. No receipt owed
    — the `/model default` receipt was it — and no journal churn."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", MODEL.provider)
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        write_from_another_process(config_dir, "model_name", "m")
        change = watcher.poll_now()
        assert change is not None
        await _settle(session)
        assert session.model.model_id == "m"
        assert _notices(session) == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_saving_the_default_here_never_reports_the_torn_pair(tmp_path, monkeypatch) -> None:
    """A local two-key save prints NOTHING, torn intermediate included (#785).

    ``/model default p/id`` writes ``hosting`` and ``model_name`` as two
    separate facade calls, and each notifies the watcher synchronously — so a
    listener sees the new provider beside the OLD model name before it sees
    the pair the user asked for. That torn pair matches nothing, so the
    divergence check fired and printed ``keeping ...`` for a save whose
    receipt one line above said the opposite.

    The session under test is pinned to a THIRD model, so the final pair
    diverges too: without the source gate this emits twice, and a fix that
    only coalesced to the last delivery would still emit once. Both must be
    silent, because the writing surface printed its own receipt.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    manager = ConfigManager(config_dir)
    manager.set_config_value("hosting", MODEL.provider)
    manager.set_config_value("model_name", MODEL.model_id)
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        session.set_model(MODEL.model_copy(update={"model_id": "chosen"}), explicit=True)
        await _settle(session)
        _EVENTS[id(session)].clear()

        # Exactly the loop in ``OperatorApp._activate_resolved_model``: the
        # facade, one call per key, each notifying this process's watcher. The
        # third key is the effort the persist path now writes LAST (D7); it
        # notifies on its own, and must be silent for the same reason the pair
        # is — the command printed its own receipt.
        for key, value in (
            ("hosting", "openai"),
            ("model_name", "gpt-x"),
            ("model_effort", "low"),
        ):
            setting = settings_io.resolve_key(key)
            assert setting is not None, key
            settings_io.write_setting(manager, setting, value)
        await _settle(session)

        assert _notices(session) == [], _notices(session)
        # Silence is not inertness: the save landed and the pin held.
        assert session.model.model_id == "chosen"
        saved = ConfigManager(config_dir)
        assert saved.get_config_value("hosting") == "openai"
        assert saved.get_config_value("model_name") == "gpt-x"
        assert saved.get_config_value("model_effort") == "low"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_another_process_changing_the_default_still_says_so_once(
    tmp_path, monkeypatch
) -> None:
    """The other half of #785: suppression is scoped to LOCAL writes only.

    An external edit is one atomic ``os.replace`` of the whole file, so a
    single tick carries both keys and cannot tear — the notice a user needs
    ("someone changed the default under me") survives, exactly once, naming a
    pair that really is on disk. This is what proves the source gate did not
    buy quiet by going deaf.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    manager = ConfigManager(config_dir)
    manager.set_config_value("hosting", MODEL.provider)
    manager.set_config_value("model_name", MODEL.model_id)
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        session.set_model(MODEL.model_copy(update={"model_id": "chosen"}), explicit=True)
        await _settle(session)
        _EVENTS[id(session)].clear()

        for key, value in (("hosting", "openai"), ("model_name", "gpt-x")):
            write_from_another_process(config_dir, key, value)
        change = watcher.poll_now()
        assert change is not None and change.source == "disk"
        # Narrower than "the disk path cannot tear": what is pinned is that a
        # two-key save observed by ONE tick arrives as a single matched pair,
        # so the notice below is single. Two external writes that straddle a
        # tick do split, and do double it — pre-existing and out of scope for
        # #785 (see ``Session._on_configured_model_changed``).
        assert change.changed_keys == frozenset({"hosting", "model_name"})
        await _settle(session)

        keep = _notices(session)
        assert len(keep) == 1, keep
        assert "keeping test/chosen" in keep[0] and "new sessions" in keep[0]
        assert session.model.model_id == "chosen"
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# 10. Web tools: inventory at the turn boundary, never mid-turn
# ---------------------------------------------------------------------------


def _offered(session: Session) -> set[str]:
    return {t.name for t in session._tools}


@pytest.mark.asyncio
async def test_web_tools_leave_and_return_at_the_turn_boundary(tmp_path, monkeypatch) -> None:
    """The tick only marks dirty; the inventory moves when the next turn
    starts (``_reconcile_web_tools`` is what ``_run_turn`` calls). Both
    directions, and a re-enabled tool comes back through the same createIf
    builder the factory used."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", "")
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        assert {"web_search", "web_fetch"} <= _offered(session)

        write_from_another_process(config_dir, "web_search.enabled", False)
        watcher.poll_now()
        # Mid-turn view: still offered (a call already emitted must not 404).
        assert "web_search" in _offered(session)
        assert session._web_tools_dirty is True

        session._reconcile_web_tools()
        assert "web_search" not in _offered(session)
        assert "web_fetch" in _offered(session)
        assert session._web_tools_dirty is False

        write_from_another_process(config_dir, "web_search.enabled", True)
        write_from_another_process(config_dir, "web_fetch.enabled", False)
        watcher.poll_now()
        session._reconcile_web_tools()
        assert "web_search" in _offered(session)
        assert "web_fetch" not in _offered(session)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_child_keeps_its_spawn_inventory(tmp_path, monkeypatch) -> None:
    """Per-call gate only for a child: no dirty mark, no reconcile."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    ConfigManager(config_dir).set_config_value("hosting", "")
    session = make_session(
        tmp_path,
        RebindableStream({}),
        compaction_settings=CompactionSettings(),
        job_id="job-1",
        model_source="child",
    )
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        write_from_another_process(config_dir, "web_search.enabled", False)
        watcher.poll_now()
        assert session._web_tools_dirty is False
        session._reconcile_web_tools()
        assert "web_search" in _offered(session)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_lost_reconcile_is_retried_at_the_next_turn_boundary(tmp_path, monkeypatch) -> None:
    """Review round 1, R5. The dirty flag was cleared BEFORE the work, so a
    pass that returned early (no watcher) or raised dropped the pending
    reconcile — leaving the inventory out of line with a file that had already
    changed until the operator edited the key a second time."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        write_from_another_process(config_dir, "web_search.enabled", False)
        watcher.poll_now()
        assert session._web_tools_dirty is True

        # A pass that cannot do the work must not consume the flag. Patched
        # and restored by hand rather than through `monkeypatch.undo()`, which
        # would also revert the LOCAL_OPERATOR_CONFIG_DIR this test runs in.
        import local_operator.config_watch as watch_mod

        real_existing = watch_mod.existing_watcher
        watch_mod.existing_watcher = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            session._reconcile_web_tools()
        finally:
            watch_mod.existing_watcher = real_existing  # type: ignore[assignment]
        assert session._web_tools_dirty is True, (
            "an early return consumed the dirty flag; the reconcile is lost until "
            "the operator edits the key again"
        )

        # The next boundary, with the watcher reachable, does the work and
        # only then clears it.
        session._reconcile_web_tools()
        assert session._web_tools_dirty is False
        assert "web_search" not in {t.name for t in session._tools}
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_re_enabled_web_tool_returns_to_its_registry_position(
    tmp_path, monkeypatch
) -> None:
    """Review round 1, R4. The tools array rides in the same prompt-cache
    prefix as the system prompt and ``tools/registry.py`` builds it in a stable
    order precisely so that prefix stays cache-stable (AGENTS.md, "the
    tool-surface footprint ladder"). A re-enabled tool appended to the END
    costs a prefix miss on every later call of the session."""
    from local_operator.tools.registry import DEFAULT_TOOL_NAMES

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        before = [t.name for t in session._tools]
        assert "web_search" in before

        write_from_another_process(config_dir, "web_search.enabled", False)
        watcher.poll_now()
        session._reconcile_web_tools()
        assert "web_search" not in {t.name for t in session._tools}

        write_from_another_process(config_dir, "web_search.enabled", True)
        watcher.poll_now()
        session._reconcile_web_tools()

        after = [t.name for t in session._tools]
        assert after == before, f"the cycle reordered the inventory: {before} -> {after}"
        # And specifically at its REGISTRY position relative to its web sibling
        # — measured in review, the append landed it dead last:
        # `['web_fetch','task',…,'web_search']`. Compared against `web_fetch`
        # rather than against the whole array because a session's inventory is
        # not globally registry-ordered to begin with (the capability tools are
        # merged in afterwards by `_merge_capability_tools`), so a whole-array
        # sortedness assertion would pin something this code never promised.
        assert DEFAULT_TOOL_NAMES.index("web_search") < DEFAULT_TOOL_NAMES.index("web_fetch")
        assert after.index("web_search") < after.index("web_fetch"), after
        assert after[-1] != "web_search", "the re-enabled tool was appended"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_external_effort_edit_says_so_once(tmp_path, monkeypatch) -> None:
    """D9: the model-default notice covers an ``model_effort``-only edit too.

    The TUI's own listener SKIPS the whole ``model`` section — a local write is
    the author's own receipt — so without the effort in this predicate an edit
    made in another process would move new conversations' birth default with no
    signal anywhere: the one member of the section that changed silently. The
    notice's advice is now literally true, because ``/model saved`` adopts the
    configured effort here (D8) — so naming the change names the remedy.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    manager = ConfigManager(config_dir)
    manager.set_config_value("hosting", MODEL.provider)
    manager.set_config_value("model_name", MODEL.model_id)
    session = make_session(tmp_path, RebindableStream({}), compaction_settings=CompactionSettings())
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        session.set_model(MODEL.model_copy(update={"model_id": "chosen"}), explicit=True)
        await _settle(session)
        _EVENTS[id(session)].clear()

        write_from_another_process(config_dir, "model_effort", "high")
        change = watcher.poll_now()
        assert change is not None and change.source == "disk"
        # One key, so the delivery cannot tear; the predicate's third member is
        # what makes it differ from the spec's level and print.
        assert change.changed_keys == frozenset({"model_effort"})
        await _settle(session)

        notices = _notices(session)
        assert len(notices) == 1, notices
        assert "keeping test/chosen" in notices[0] and "new sessions" in notices[0]
        # The key is a birth default for NEW conversations: a running session's
        # model and level are untouched.
        assert session.model.model_id == "chosen"
        assert session.model.reasoning_effort == MODEL.reasoning_effort
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_external_write_of_the_same_pair_says_nothing(tmp_path, monkeypatch) -> None:
    """M2: a delivery carrying the SAME model pair must stay silent even when the
    session's spec SEEDS a level.

    ``build_model_spec`` sets ``reasoning_effort`` to ``reasoning_default_effort``
    at build time and "they diverge as soon as the user picks a level" — so a
    spec whose two fields are equal carries a SEED, not a choice, while a stored
    ``""`` means "no opinion". Comparing the stored string against the raw field
    made the guard fail to short-circuit for every seed-carrying model (Anthropic
    seeds ``high``), so a write that changed nothing about the effective default
    printed "someone changed your default" — on the exact surface the session
    uses to tell the user that.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    manager = ConfigManager(config_dir)
    manager.set_config_value("hosting", SEEDED.provider)
    session = make_session(
        tmp_path, RebindableStream({}), model=SEEDED, compaction_settings=CompactionSettings()
    )
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        await _settle(session)
        _EVENTS[id(session)].clear()

        # The model name arriving on disk under a session already on that model:
        # one key changes, and the pair it lands on is the pair in force.
        write_from_another_process(config_dir, "model_name", SEEDED.model_id)
        change = watcher.poll_now()
        assert change is not None and change.source == "disk"
        assert change.changed_keys == frozenset({"model_name"})
        await _settle(session)

        assert _notices(session) == [], _notices(session)
        assert session.model.model_id == SEEDED.model_id
        assert session.model.reasoning_effort == "high"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_effort_only_external_edit_names_the_effort(tmp_path, monkeypatch) -> None:
    """U6: with the model pair unchanged, the notice names the member that moved
    AND its value.

    "keeping <model>; default changed for new sessions" is literally true for an
    effort edit, and it left the reader unable to tell whether the model default,
    the effort default or both had moved — short of opening ``/settings``. The
    value shown is the stored one, in the registry's vocabulary (``auto`` for the
    empty string).
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    manager = ConfigManager(config_dir)
    manager.set_config_value("hosting", SEEDED.provider)
    manager.set_config_value("model_name", SEEDED.model_id)
    session = make_session(
        tmp_path, RebindableStream({}), model=SEEDED, compaction_settings=CompactionSettings()
    )
    _capture_events(session)
    watcher = process_watcher(config_dir)
    subscribe(session, watcher)
    try:
        await _settle(session)
        _EVENTS[id(session)].clear()

        write_from_another_process(config_dir, "model_effort", "medium")
        change = watcher.poll_now()
        assert change is not None and change.source == "disk"
        assert change.changed_keys == frozenset({"model_effort"})
        await _settle(session)

        events = [e for e in _EVENTS[id(session)] if e.type == "notice"]
        assert len(events) == 1, events
        assert events[0].headline == "Effort default changed"
        # No `keeping <label>` clause: the pair MATCHES this session's model by
        # construction on this branch, so the label restated the band and the 24
        # cells it cost are what pushed this row over budget (U7).
        assert events[0].text == (
            "reasoning effort default changed for new sessions (medium); "
            "/model saved adopts it here"
        )
        # The birth default moved; the running session did not.
        assert session.model.reasoning_effort == "high"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_model_default_notice_is_change_based(tmp_path, monkeypatch) -> None:
    """The round-3 ruling: announce iff the pair still matches AND
    ``model_effort`` is one of the keys that MOVED.

    A value comparison cannot express that, which is what three rounds of
    findings on this predicate amount to. It has to decide what the session's
    "own" level is, and every version of that rule mis-fires in one direction:
    comparing against the raw spec field announced for every seed-carrying model
    (M2); normalising the seed to ``""`` announced for a session holding a
    DELIBERATE level (Q2); and it made a genuine move to ``""`` silent for a
    session on the seeded level (Q3) — the one member of this section the effort
    term exists to keep audible. ``ConfigChange.changed_keys`` states which
    registry key really moved, which is a fact about the writer rather than a
    guess about the reader.

    Every row below is driven through a real ``Session`` on the real
    config-directory watcher, with a fresh config dir per case. The disk rows
    write a key whose value is genuinely new (a matching pair that was not on
    disk before), so each delivery is real rather than an unchanged-file no-op.
    """

    async def drive(
        name: str,
        *,
        config: dict[str, Any],
        spec: ModelSpec,
        write: tuple[str, Any],
        local: bool = False,
    ) -> tuple[Any, list[str]]:
        case = tmp_path / name
        config_dir = case / "config"
        config_dir.mkdir(parents=True)
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
        manager = ConfigManager(config_dir)
        for key, value in config.items():
            manager.set_config_value(key, value)
        session = make_session(
            case, RebindableStream({}), model=spec, compaction_settings=CompactionSettings()
        )
        _capture_events(session)
        watcher = process_watcher(config_dir)
        subscribe(session, watcher)
        try:
            await _settle(session)
            _EVENTS[id(session)].clear()
            key, value = write
            change = None
            if local:
                setting = settings_io.resolve_key(key)
                assert setting is not None, key
                settings_io.write_setting(manager, setting, value)
            else:
                write_from_another_process(config_dir, key, value)
                change = watcher.poll_now()
            await _settle(session)
            return change, _notices(session)
        finally:
            await session.dispose()

    pair = {"hosting": MODEL.provider, "model_name": MODEL.model_id}
    #: A spec in the M2/Q2 shape: the level it CARRIES is not the one it was
    #: seeded with, i.e. the session holds a deliberate pick.
    deliberate = MODEL.model_copy(
        update={
            "reasoning_effort": "low",
            "reasoning_default_effort": "high",
            "reasoning_efforts": ("low", "medium", "high"),
        }
    )

    # 1. An unrelated write: the pair is re-stated (the key was not on disk
    #    before) and no effort key moved. Silent.
    change, notices = await drive(
        "unrelated", config={"hosting": MODEL.provider}, spec=MODEL, write=("model_name", "m")
    )
    assert change is not None and change.changed_keys == frozenset({"model_name"})
    assert notices == [], notices

    # 2. The same write against a session holding a DELIBERATE level: still
    #    silent. This is Q2 exactly — the round-1 rule compared values and
    #    announced here because "low" != "".
    change, notices = await drive(
        "deliberate",
        config={"hosting": MODEL.provider},
        spec=deliberate,
        write=("model_name", "m"),
    )
    assert change is not None and change.changed_keys == frozenset({"model_name"})
    assert notices == [], notices

    # 3. Effort-only, to a rung: announced, naming the member and the value.
    change, notices = await drive(
        "rung",
        config={**pair, "model_effort": ""},
        spec=MODEL,
        write=("model_effort", "medium"),
    )
    assert change is not None and change.changed_keys == frozenset({"model_effort"})
    assert notices == [
        "reasoning effort default changed for new sessions (medium); /model saved adopts it here"
    ], notices

    # 4. Effort-only, to auto (the stored empty string), on a session sitting on
    #    the SEEDED level: announced, and named `auto`. This is Q3 — the round-1
    #    rule was silent here, which is the direction that loses a change.
    change, notices = await drive(
        "auto",
        config={**pair, "model_effort": "medium"},
        spec=MODEL,
        write=("model_effort", ""),
    )
    assert change is not None and change.changed_keys == frozenset({"model_effort"})
    assert notices == [
        "reasoning effort default changed for new sessions (auto); /model saved adopts it here"
    ], notices

    # 5. The same change written by THIS process's facade: silent, because the
    #    surface that wrote it printed its own receipt (#785's source gate).
    _change, notices = await drive(
        "local", config=pair, spec=MODEL, write=("model_effort", "high"), local=True
    )
    assert notices == [], notices

    # 6. The model pair itself moved: the #785 notice, unchanged — the session
    #    keeps its model and hears that new conversations will not.
    change, notices = await drive("pair", config=pair, spec=MODEL, write=("model_name", "other"))
    assert change is not None
    assert notices == [
        "keeping test/m; default changed for new sessions. /model saved adopts it here"
    ], notices


@pytest.mark.asyncio
async def test_guardrail_loosenings_need_an_operator_write_in_this_process(tmp_path) -> None:
    """Every guardrail LOOSENING (critical override, rules off) is
    authorised only by a ``source="local"`` write (the settings facade in this
    process); a file edit from anywhere else — including the agent's shell —
    never authorises it, and a later unattributed delivery disarms it (S5)."""
    from local_operator.config_watch import ConfigChange

    session = make_session(tmp_path, RebindableStream({}))
    try:
        assert session._guard_authorised_loosenings == set()
        loose = {"guardrails": {"critical_override": True, "enabled": False}}
        keys = frozenset({"guardrails.critical_override", "guardrails.enabled"})
        session._apply_config_change(ConfigChange(values=loose, changed_keys=keys, source="disk"))
        assert session._guard_authorised_loosenings == set()
        session._apply_config_change(ConfigChange(values=loose, changed_keys=keys, source="local"))
        assert session._guard_authorised_loosenings == set(keys)
        back = frozenset({"guardrails.enabled"})
        session._apply_config_change(ConfigChange(values=loose, changed_keys=back, source="disk"))
        assert "guardrails.enabled" not in session._guard_authorised_loosenings
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_guard_judge_is_one_context_free_request(tmp_path) -> None:
    """The guardrail judge never ships the conversation: one system block, one
    user message, no tools — and it is wired onto every turn's LoopConfig."""
    seen: list[ChatRequest] = []

    class Recording(RebindableStream):
        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            seen.append(request)

            async def gen():
                yield StreamTextDelta(delta="ALLOW")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    session = make_session(tmp_path, Recording({}))
    try:
        answer = await session._guard_judge("SYSTEM", "BRIEF")
        assert answer == "ALLOW"
        (request,) = seen
        assert request.purpose == "guardrail"
        assert request.system_blocks == ["SYSTEM"]
        assert [m.text for m in request.messages] == ["BRIEF"]
        assert request.tools == []
    finally:
        await session.dispose()
