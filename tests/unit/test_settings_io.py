"""Tests for the settings schema registry and its write facade.

The two that matter most, and why:

- **Anti-drift.** Every ``Setting.default`` is compared against what its actual
  consumer defaults to. A registry that claims ``retry.maxRetries`` defaults to
  10 while ``RetrySettings`` uses 4 would paint a page of confident lies, and
  the divergence would appear silently on the next change to either side.
- **The ``display.*`` flat-key round trip.** ``display.shimmer`` is a literal
  dotted TOP-LEVEL key, not a nested one. A facade that split it would write a
  ``display:`` mapping nothing reads — a failure that looks exactly like
  success from every angle except the one that matters.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
import yaml
from rich.cells import cell_len

from local_operator import keymap, settings_io
from local_operator.config import DEFAULT_CONFIG, ConfigManager
from local_operator.i18n import catalogues, text
from local_operator.i18n.keys import wire_settings as ws
from local_operator.i18n.keys import wire_settings_account_policy as ap
from local_operator.i18n.messages import Msg
from local_operator.memory import DEFAULT_EXCLUDED_DEVICES, SCOPES
from local_operator.memory_capture import (
    LOCATORS_DEFAULT_ENABLED,
    MEMORY_DEFAULT_ENABLED,
)
from local_operator.model.effort import EFFORT_ORDER
from local_operator.providers import local as local_providers
from local_operator.settings_io import Kind


@pytest.fixture()
def manager(tmp_path: Path) -> ConfigManager:
    return ConfigManager(tmp_path)


def test_fresh_approval_default_is_local_not_an_unattended_opt_in(tmp_path: Path) -> None:
    from local_operator.session_factory import (
        local_tool_approval_is_auto,
        saved_tool_approval_is_auto,
    )

    root = tmp_path / "first-run"
    setting = settings_io.resolve_key("tool_approval_mode")
    assert setting is not None and setting.default == "auto"
    assert local_tool_approval_is_auto(root) and not saved_tool_approval_is_auto(root)
    assert not root.exists(), "the read-only probes must not initialize a root"

    manager = ConfigManager(root)
    assert settings_io.read_setting(manager, setting) == "auto"
    assert settings_io.is_default(manager, setting)
    assert manager.tool_approval_decision("local-fixture")[0]
    assert not (root / "config.yml").exists()

    manager.set_config_value("conversation_length", 12)
    assert "tool_approval_mode" not in yaml.safe_load((root / "config.yml").read_text())["values"]
    assert local_tool_approval_is_auto(root) and not saved_tool_approval_is_auto(root)
    assert ConfigManager(root).tool_approval_decision("local-fixture")[0]
    saved_only = ConfigManager(root, require_saved_approval=True)
    assert not saved_only.tool_approval_decision("local-fixture")[0]

    settings_io.write_setting(manager, setting, "ask", notify=False)
    assert settings_io.read_setting(manager, setting) == "ask"
    assert not local_tool_approval_is_auto(root)
    assert not ConfigManager(root).tool_approval_decision("local-fixture")[0]
    settings_io.reset_setting(manager, setting, notify=False)
    assert settings_io.read_setting(manager, setting) == "auto"
    assert manager.tool_approval_decision("local-fixture")[0]
    assert not saved_tool_approval_is_auto(root)

    settings_io.write_setting(manager, setting, "auto", notify=False)
    assert saved_tool_approval_is_auto(root)
    saved_only.reload()
    assert saved_only.tool_approval_decision("local-fixture")[0]


@pytest.mark.parametrize(
    ("document", "effective"),
    [
        ("", "ask"),
        ("{}", "ask"),
        ("values: {conversation_length: 12}", "ask"),
        ("values: {tool_approval_mode: ask}", "ask"),
        ("values: {tool_approval_mode: ' Auto '}", "auto"),
        ("values: {tool_approval_mode: false}", "ask"),
        ("values: {tool_approval_mode: typo}", "ask"),
        ("values: [auto]", "ask"),
        ("metadata: [invalid]\nvalues: {tool_approval_mode: auto}", "ask"),
    ],
)
def test_existing_config_approval_matches_gate_and_resets_to_ask(
    tmp_path: Path, document: str, effective: str
) -> None:
    from local_operator.session_factory import local_tool_approval_is_auto

    config_file = tmp_path / "config.yml"
    config_file.write_text(document, encoding="utf-8")
    setting = settings_io.resolve_key("tool_approval_mode")
    assert setting is not None
    assert local_tool_approval_is_auto(tmp_path) == (effective == "auto")
    manager = ConfigManager(tmp_path)
    assert settings_io.setting_default(manager, setting) == "ask"
    assert settings_io.read_setting(manager, setting) == effective
    assert manager.tool_approval_decision("local-fixture")[0] == (effective == "auto")
    if effective == "auto":
        settings_io.reset_setting(manager, setting, notify=False)
        assert settings_io.read_setting(manager, setting) == "ask"
        assert not manager.tool_approval_decision("local-fixture")[0]
        assert not ConfigManager(tmp_path).tool_approval_decision("local-fixture")[0]


@pytest.mark.parametrize("values", ["", "values: {}\n", "values: null\n"])
def test_an_unrelated_save_cannot_restore_a_truncated_approval_marker(
    tmp_path: Path, values: str
) -> None:
    from local_operator.session_factory import local_tool_approval_is_auto

    # A manager that started fresh must also see the current on-disk evidence,
    # not resurrect the marker from its own pre-truncation snapshot.
    stale = ConfigManager(tmp_path)
    config_file = tmp_path / "config.yml"
    config_file.write_text(f"metadata: {{fresh_tool_approval_default: true}}\n{values}")
    assert not local_tool_approval_is_auto(tmp_path)
    assert ConfigManager(tmp_path).tool_approval_decision("local-fixture") == (False, False)
    language = settings_io.resolve_key("language")
    assert language is not None
    settings_io.write_setting(stale, language, "en", notify=False)
    assert "fresh_tool_approval_default" not in yaml.safe_load(config_file.read_text())["metadata"]
    assert not local_tool_approval_is_auto(tmp_path)
    assert ConfigManager(tmp_path).tool_approval_decision("local-fixture") == (False, False)


def test_approval_setting_matches_local_gate_after_mesh_enrollment(tmp_path: Path) -> None:
    from local_operator.network import store as network_store
    from local_operator.network.types import NetworkRecord
    from local_operator.session_factory import local_tool_approval_is_auto

    manager = ConfigManager(tmp_path)
    manager.set_config_value("conversation_length", 12)
    setting = settings_io.resolve_key("tool_approval_mode")
    assert setting is not None and settings_io.read_setting(manager, setting) == "auto"
    network_store.save(
        NetworkRecord(network_id="n_0123456789abcdef0123456789abcdef", name="test"), root=tmp_path
    )
    assert settings_io.read_setting(manager, setting) == "ask"
    assert settings_io.setting_default(manager, setting) == "ask"
    assert not manager.tool_approval_decision("local-fixture")[0]
    assert not local_tool_approval_is_auto(tmp_path)


@pytest.mark.parametrize(
    ("record_trust", "allows_auto"),
    [
        ("active", False),
        ("untrusted", True),
        ("disconnected", True),
        ("unknown", False),
        ([], False),
    ],
)
def test_implicit_approval_requires_known_inactive_enrollment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_trust: object, allows_auto: bool
) -> None:
    from types import SimpleNamespace

    from local_operator.network import store as network_store

    manager = ConfigManager(tmp_path)
    records = network_store.networks_dir(tmp_path)
    records.mkdir(parents=True)
    (records / "synthetic.json").touch()
    monkeypatch.setattr(
        network_store, "load", lambda *_a, **_kw: SimpleNamespace(trust=record_trust)
    )
    assert manager.tool_approval_decision("local-fixture") == (allows_auto, True)


def _consumer_defaults() -> dict[str, object]:
    """What each setting's REAL consumer falls back to when the key is absent.

    Built by asking the consumers themselves rather than by restating their
    values here — a second hard-coded table would drift from the first and the
    test would then guard nothing.
    """
    # The starter-update switch's real consumer constant, from the module that
    # READS it (``startup_seed_update_pass`` via ``_auto_update_seeds_enabled``).
    # The registry carries a literal because settings_io stays off that
    # module's import path; THIS is what turns a drift into a red test.
    from local_operator.agent_profiles import AUTO_UPDATE_SEEDS_DEFAULT
    from local_operator.compaction.thresholds import CompactionSettings
    from local_operator.cross_session import DEFAULT_HIDE_CROSS_SESSION
    from local_operator.guardrails.check import (
        GUARDRAILS_CRITICAL_OVERRIDE_DEFAULT,
        GUARDRAILS_ENABLED_DEFAULT,
        GUARDRAILS_RULES_DIR_DEFAULT,
    )
    from local_operator.guardrails.judge import GUARDRAILS_JUDGE_TIMEOUT_DEFAULT
    from local_operator.harness.jobs import DEFAULT_MAX_RUNNING_JOBS
    from local_operator.harness.subagent import (
        DEFAULT_MAX_TEAM_DEPTH,
        DEFAULT_MODEL_CHOICE,
        DEFAULT_SLIM_CHILD_KNOWLEDGE,
    )
    from local_operator.heavy_lease import HEAVY_JOBS_ENABLED_DEFAULT
    from local_operator.heavy_scope import BASH_SCOPE_ENABLED_DEFAULT
    from local_operator.hook_forwarding import (
        FORWARD_CLAUDE_DEFAULT,
        FORWARD_CODEX_DEFAULT,
        NATIVE_DEFAULT,
    )
    from local_operator.hub_org.settings import DEFAULT_ORG_AUTO_ENROL
    from local_operator.hub_sync.settings import (
        DEFAULT_AUTO_UPDATE_AGENTS,
        DEFAULT_AUTO_UPDATE_TEAMS,
        DEFAULT_CHECK_INTERVAL_MIN,
    )
    from local_operator.i18n.resolve import DEFAULT_LANGUAGE
    from local_operator.install_defaults import (
        DEFAULT_AUTO_PRUNE_GENERATIONS,
        DEFAULT_KEEP_GENERATIONS,
    )
    from local_operator.memory_guard import (
        BASH_MEMORY_ENABLED_DEFAULT,
        BASH_MEMORY_LIMIT_MB_DEFAULT,
        BASH_MEMORY_MODE_DEFAULT,
        BASH_MEMORY_SOFT_FRACTION_DEFAULT,
    )
    from local_operator.model.configure import (
        ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS,
        ANTHROPIC_SUBAGENT_CACHE_TTL_1H_MIN_CONTEXT_TOKENS,
        OPENAI_USE_MAX_CONTEXT_WINDOW,
        OPENROUTER_RETIRE_BELOW_TPS,
    )

    # The mesh audit log's three bounds, taken from the module that READS them:
    # `AuditLog.__init__` resolves an absent key against exactly these constants, so
    # pinning them here is what makes a registry default that drifts a red test
    # rather than a page that lies about what the writer will do.
    from local_operator.network.audit import (
        AUDIT_GENERATIONS,
        AUDIT_MAX_AGE_DAYS,
        AUDIT_MAX_BYTES,
    )

    # The relay's pre-auth cap, from the module that reads it:
    # ``NetworkSettings.from_config`` resolves an absent key against
    # ``DEFAULT_MAX_HANDSHAKES``, so a registry default that disagrees with it is a
    # page advertising a number the accept loop will not honour.
    #
    # The mesh-roll switch is the same shape, from ITS reader: ``rollouts``'
    # ``rollout_policy`` resolves an absent ``network.rollout_on_update`` against
    # ``DEFAULT_ROLLOUT_ON_UPDATE``, and the registry row's own default must be the
    # same value or the page would advertise a policy the driver does not apply.
    from local_operator.network.credentials import GRANT_TTL_S, OFFLINE_HOLD_S
    from local_operator.network.credentials.github import DEFAULT_REPOSITORIES
    from local_operator.network.relay import (
        DEFAULT_ADVERTISE_HOSTS,
        DEFAULT_FIRST_BYTE_TIMEOUT_S,
        DEFAULT_LISTEN_ADDRESS,
        DEFAULT_MAX_HANDSHAKES,
        DEFAULT_MAX_HANDSHAKES_PER_SOURCE,
        DEFAULT_PORT,
    )
    from local_operator.network.rollouts import DEFAULT_ROLLOUT_ON_UPDATE

    # The mesh sync cadence, from the module whose watcher reads it
    # (``SyncSettings.from_config`` falls back to exactly these).
    from local_operator.network.sync import SYNC_DEBOUNCE_S, SYNC_TICK_S
    from local_operator.network.workset import (
        DEFAULT_CAP_BYTES as WORKSET_DEFAULT_CAP_BYTES,
    )
    from local_operator.network.workset import (
        DEFAULT_RESTORE_ROOTS as WORKSET_DEFAULT_RESTORE_ROOTS,
    )
    from local_operator.notifications import sound as notification_sound
    from local_operator.providers.bedrock.connection import (
        DEFAULT_BEDROCK_AUTH_SETTING,
        DEFAULT_BEDROCK_REGION_SETTING,
    )
    from local_operator.providers.failover import (
        CONNECTIVITY_BACKOFF_CAP_MS,
        CONNECTIVITY_MAX_RETRIES,
        DEFAULT_PINNED_FALLBACK,
        RetrySettings,
    )
    from local_operator.remote_compute import DEFAULT_REMOTE_COMPUTE_ENABLED
    from local_operator.remote_files.cache import REMOTE_FILES_CACHE_BYTES
    from local_operator.saver.gate import DEFAULT_MODE as SAVER_DEFAULT_MODE
    from local_operator.scratchpad import SCRATCHPAD_TOTAL_BUDGET_BYTES
    from local_operator.session.cleanup import (
        DEFAULT_DELEGATED_ENABLED,
        DEFAULT_DELEGATED_MAX_AGE_HOURS,
        DEFAULT_ENABLED,
        DEFAULT_MAX_INACTIVE_DAYS,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_MAX_TOTAL_BYTES,
        DEFAULT_REMOVE_EMPTY,
    )

    # The compression policy's own constants, from the module that READS them
    # (``policy_from_config``). Aliased because ``cleanup`` exports the same
    # names for its own, unrelated switch.
    from local_operator.session.compression import (
        DEFAULT_AFTER_DAYS as DEFAULT_COMPRESSION_AFTER_DAYS,
    )
    from local_operator.session.compression import (
        DEFAULT_ENABLED as DEFAULT_COMPRESSION_ENABLED,
    )
    from local_operator.session.runtime.control import DEFAULT_BACKGROUND_ON_RESUME
    from local_operator.session.runtime.presence import DEFAULT_AWAY_AFTER_S
    from local_operator.session.runtime.process import (
        DEFAULT_KEEP_ALIVE_MAX,
        DEFAULT_KEEP_ALIVE_SECONDS,
    )
    from local_operator.session.runtime.runtime_memory import (
        RUNTIME_MEMORY_ENABLED_DEFAULT,
        RUNTIME_MEMORY_LIMIT_MB_DEFAULT,
    )
    from local_operator.session.runtime.serving import DEFAULT_UNATTENDED_GATE_TIMEOUT_H
    from local_operator.session.temporary import (
        DEFAULT_IDLE_MINUTES as _TEMPORARY_DEFAULT_IDLE_MINUTES,
    )
    from local_operator.spawn.policy import (
        DEFAULT_FORK_CMUX_PLACEMENT,
        DEFAULT_FORK_MODE,
    )
    from local_operator.tools import shell_env
    from local_operator.tools.builtin import (
        BASH_SHELL_DEFAULT,
        SEARCH_INTERCEPTION_BLOCK_DEFAULT,
        SEARCH_INTERCEPTION_ENABLED_DEFAULT,
        SEARCH_INTERCEPTION_RG_CONFIG_DEFAULT,
    )
    from local_operator.tools.deferral import DEFAULT_TOOL_DEFERRAL
    from local_operator.tools.query_budget import (
        QUERY_BUDGET_ENABLED_DEFAULT,
        QUERY_BUDGET_SECONDS_DEFAULT,
        QUERY_BUDGET_STOP_DEFAULT,
    )
    from local_operator.tools.result_normalize import (
        RESULT_NORMALIZATION_DEFAULT,
        RESULT_TEXT_RENDERING_DEFAULT,
        SEARCH_SNIPPET_CHARS_DEFAULT,
    )
    from local_operator.tui import settings as tui_settings
    from local_operator.tui import status_command
    from local_operator.tui.busy_delivery import DEFAULT_BUSY_DELIVERY
    from local_operator.tui.resume_click import DESKTOP_LAUNCH_COMMAND_DEFAULT
    from local_operator.tui.session_catalog import (
        DEFAULT_SIDEBAR_POSITION,
        DEFAULT_SIDEBAR_SHOW_SUBAGENTS,
        DEFAULT_SIDEBAR_VISIBLE,
    )
    from local_operator.tui.theme import DEFAULT_THEME
    from local_operator.tunnels.install import AUTO_SETUP_DEFAULT
    from local_operator.ui_console.policy import (
        DEFAULT_LIVE_LIMIT,
        DEFAULT_OWNER_LIMIT,
        DEFAULT_USER_RESERVED,
    )
    from local_operator.wakes.display import DEFAULT_TIME_FORMAT
    from local_operator.web_fetch.models import DEFAULT_WEB_FETCH_CONFIG
    from local_operator.web_search.models import DEFAULT_WEB_SEARCH_CONFIG

    retry = RetrySettings()
    compaction = CompactionSettings()
    consumers: dict[str, object] = {
        "console.max_live": DEFAULT_LIVE_LIMIT,
        "console.max_owner": DEFAULT_OWNER_LIMIT,
        "console.user_reserved": DEFAULT_USER_RESERVED,
        # The theme the TUI actually boots on. The registry restates "dark"
        # rather than importing this (that import would put `rich` on the CLI's
        # path), so THIS is what stops the two drifting — as they had: the
        # registry said `""` while the app used `dark`, so the page reported a
        # user explicitly on `dark` as having changed the setting (round 1, M1).
        "tui.theme": DEFAULT_THEME,
        "display.time_format": DEFAULT_TIME_FORMAT,
        # The transcript layout mode's own vocabulary, from the module the TUI
        # reader lives in (``tui/settings.py:transcript_display_mode``). The
        # registry restates "by-turn" because it must not import the TUI
        # module's cache; THIS entry is what turns a drift into a red test.
        "display.transcript_display": tui_settings.DEFAULT_TRANSCRIPT_DISPLAY,
        # The language resolver's own default, from the module that READS the
        # key (`i18n.resolve.resolve_language`). The registry restates "auto"
        # rather than importing it (settings_io stays off the resolver's import
        # path); THIS entry is what turns a drift between the two into a red
        # test rather than a page advertising a default nothing honours.
        "language": DEFAULT_LANGUAGE,
        # Read by `notifications/sound.py:resolve` on every notification.
        "notifications.sound.enabled": notification_sound.DEFAULT_ENABLED,
        "notifications.sound.id": notification_sound.DEFAULT_SOUND_ID,
        "notifications.sound.volume": notification_sound.DEFAULT_VOLUME,
        # The opt-in hider's own constant, beside the predicate that reads it
        # (`local_operator.cross_session`), so a registry default that drifts
        # from the code's is a red test rather than a page that lies.
        "display.hide_cross_session": DEFAULT_HIDE_CROSS_SESSION,
        "tui.sidebar_visible": DEFAULT_SIDEBAR_VISIBLE,
        "tui.sidebar_position": DEFAULT_SIDEBAR_POSITION,
        "tui.sidebar_show_subagents": DEFAULT_SIDEBAR_SHOW_SUBAGENTS,
        # The submit-time reader's own constant, beside the fallback
        # ``OperatorApp._busy_delivery_mode`` applies; the registry restates it
        # rather than importing the TUI (settings_io stays off that path).
        "delivery.busy_default": DEFAULT_BUSY_DELIVERY,
        "retry.enabled": retry.enabled,
        "retry.maxRetries": retry.max_retries,
        "retry.baseDelayMs": retry.base_delay_ms,
        "retry.connectivityMaxRetries": CONNECTIVITY_MAX_RETRIES,
        "retry.connectivityBackoffCapMs": CONNECTIVITY_BACKOFF_CAP_MS,
        "retry.modelFallback": retry.model_fallback,
        "retry.usageAwareFallback": retry.usage_aware_fallback,
        "retry.usageReservePercent": retry.usage_reserve_percent,
        "retry.usageAwareAccountPick": retry.usage_aware_account_pick,
        "retry.accountSelectionPolicy": retry.account_selection_policy,
        "retry.fallbackChains": dict(retry.fallback_chains),
        "retry.recoveryProbeEnabled": retry.recovery_probe_enabled,
        "retry.recoveryProbeInitialDelayMs": retry.recovery_probe_initial_delay_ms,
        "retry.recoveryProbeIntervalMs": retry.recovery_probe_interval_ms,
        "retry.pinnedFallback": DEFAULT_PINNED_FALLBACK,
        # Empty means "auto-resolve" (bash on PATH, else /bin/sh) rather than
        # an interpreter, so the consumer's constant is the empty string too.
        "bash.shell": BASH_SHELL_DEFAULT,
        "hooks.native": NATIVE_DEFAULT,
        "hooks.forward_claude": FORWARD_CLAUDE_DEFAULT,
        "hooks.forward_codex": FORWARD_CODEX_DEFAULT,
        # The four memory_guard keys. The consumer constants live next to the
        # reader in memory_guard.py, so this mapping is what stops the registry
        # default and the code default drifting.
        "bash.memory.enabled": BASH_MEMORY_ENABLED_DEFAULT,
        "bash.memory.mode": BASH_MEMORY_MODE_DEFAULT,
        "bash.memory.limit_mb": BASH_MEMORY_LIMIT_MB_DEFAULT,
        "bash.memory.soft_fraction": BASH_MEMORY_SOFT_FRACTION_DEFAULT,
        # The per-runtime guard's two keys; consumers in runtime_memory.py.
        "session.runtime_memory.enabled": RUNTIME_MEMORY_ENABLED_DEFAULT,
        "session.runtime_memory.limit_mb": RUNTIME_MEMORY_LIMIT_MB_DEFAULT,
        # The heavy-job queue switch; its consumer constant sits beside the
        # reader in heavy_lease.py.
        "bash.heavy_jobs.enabled": HEAVY_JOBS_ENABLED_DEFAULT,
        # The bash tool's heavy-call scope switch; its constant sits beside
        # its reader in heavy_scope.py.
        "bash.heavy_jobs.scope": BASH_SCOPE_ENABLED_DEFAULT,
        # The three search_interception keys. The consumer constants live next to
        # the reader in tools/builtin.py, so this mapping is what stops the
        # registry default and the code default drifting.
        "tools.search_interception.enabled": SEARCH_INTERCEPTION_ENABLED_DEFAULT,
        "tools.defer": DEFAULT_TOOL_DEFERRAL,
        # Read by mcp.manager.read_result_normalization_mode; the constant
        # lives beside the pure normalizer it configures.
        "mcp.result_normalization": RESULT_NORMALIZATION_DEFAULT,
        "mcp.search_snippet_chars": SEARCH_SNIPPET_CHARS_DEFAULT,
        "mcp.result_text_rendering": RESULT_TEXT_RENDERING_DEFAULT,
        "tools.search_interception.block": SEARCH_INTERCEPTION_BLOCK_DEFAULT,
        "tools.search_interception.rg_excludes": SEARCH_INTERCEPTION_RG_CONFIG_DEFAULT,
        # The guardrail keys; consumer constants live beside the reader in
        # guardrails/check.py and guardrails/judge.py.
        "guardrails.enabled": GUARDRAILS_ENABLED_DEFAULT,
        "guardrails.critical_override": GUARDRAILS_CRITICAL_OVERRIDE_DEFAULT,
        "guardrails.judge_timeout_s": GUARDRAILS_JUDGE_TIMEOUT_DEFAULT,
        "guardrails.rules_dir": GUARDRAILS_RULES_DIR_DEFAULT,
        # The three query_budget keys, whose consumer constants live in
        # tools/query_budget.py beside the predicates that read them — the same
        # arrangement, and for the same reason: a registry default that disagrees
        # with the code would advertise a budget the guard does not apply.
        "bash.query_budget.enabled": QUERY_BUDGET_ENABLED_DEFAULT,
        "bash.query_budget.stop": QUERY_BUDGET_STOP_DEFAULT,
        "bash.query_budget.seconds": QUERY_BUDGET_SECONDS_DEFAULT,
        "runtime.background_on_resume": DEFAULT_BACKGROUND_ON_RESUME,
        # The residency knobs, whose consumer constants sit beside the reaper
        # that reads them (``process._keep_alive_*``).
        "runtime.keep_alive_seconds": DEFAULT_KEEP_ALIVE_SECONDS,
        "runtime.keep_alive_max": DEFAULT_KEEP_ALIVE_MAX,
        # The registry restates this empty string rather than importing the
        # reader (an import edge from the CLI's settings layer into the TUI for
        # one empty string), so THIS is what stops the two drifting — the same
        # guard `tui.theme` gets for the same reason.
        "desktop.launch_command": DESKTOP_LAUNCH_COMMAND_DEFAULT,
        "desktop.remote_files_cache_bytes": REMOTE_FILES_CACHE_BYTES,
        "runtime.unattended_gate_timeout": DEFAULT_UNATTENDED_GATE_TIMEOUT_H,
        "hub.auto_update.agents": DEFAULT_AUTO_UPDATE_AGENTS,
        "hub.auto_update.teams": DEFAULT_AUTO_UPDATE_TEAMS,
        "hub.check_interval_min": DEFAULT_CHECK_INTERVAL_MIN,
        "hub.org.auto_enrol": DEFAULT_ORG_AUTO_ENROL,
        "agents.auto_update.seeds": AUTO_UPDATE_SEEDS_DEFAULT,
        "session.cleanup.enabled": DEFAULT_ENABLED,
        "session.cleanup.max_sessions": DEFAULT_MAX_SESSIONS,
        "session.cleanup.max_inactive_days": DEFAULT_MAX_INACTIVE_DAYS,
        "session.cleanup.max_total_bytes": DEFAULT_MAX_TOTAL_BYTES,
        "session.cleanup.remove_empty": DEFAULT_REMOVE_EMPTY,
        "session.cleanup.delegated.enabled": DEFAULT_DELEGATED_ENABLED,
        "session.cleanup.delegated.max_age_hours": DEFAULT_DELEGATED_MAX_AGE_HOURS,
        "session.cleanup.temporary.idle_minutes": _TEMPORARY_DEFAULT_IDLE_MINUTES,
        # The compression switch and threshold. ``enabled`` defaults TRUE here,
        # unlike every cleanup switch: nothing is removed, so the page must
        # advertise the value the pass actually runs with.
        "session.compression.enabled": DEFAULT_COMPRESSION_ENABLED,
        "session.compression.after_days": DEFAULT_COMPRESSION_AFTER_DAYS,
        # The pad cap's reader falls back to this module constant when the key is
        # absent (``scratchpad.scratchpad_budget_bytes``); the registry row
        # carries a literal because settings_io stays off the write path's
        # import graph, so this pin is what makes a drift red.
        "session.scratchpad.max_bytes": SCRATCHPAD_TOTAL_BUDGET_BYTES,
        "display.composer.command_interval": status_command.DEFAULT_INTERVAL_S,
        "subagents.max_running": DEFAULT_MAX_RUNNING_JOBS,
        # Read at every child build by ``subagent.read_slim_child_knowledge``;
        # the constant sits beside that reader, not here, so the registry
        # default and the code default cannot drift.
        "subagents.slim_child_knowledge": DEFAULT_SLIM_CHILD_KNOWLEDGE,
        "subagents.max_team_depth": DEFAULT_MAX_TEAM_DEPTH,
        # The post-update prune: ``update.auto_prune_policy`` falls back to these
        # when the keys are absent; the registry carries literals.
        "update.auto_prune": DEFAULT_AUTO_PRUNE_GENERATIONS,
        "update.keep_generations": DEFAULT_KEEP_GENERATIONS,
        "network.audit.max_bytes": AUDIT_MAX_BYTES,
        "network.audit.generations": AUDIT_GENERATIONS,
        "network.audit.max_age_days": AUDIT_MAX_AGE_DAYS,
        "network.advertise_hosts": list(DEFAULT_ADVERTISE_HOSTS),
        # Compared as a LIST because that is how the registry stores a LIST;
        # ``DEFAULT_ADVERTISE_HOSTS`` is the reader's tuple and ``[] == ()`` is
        # False, so a bare restatement would fail on the SHAPE rather than on the
        # value. The other two are the reader's own constants, verbatim.
        "network.listen_address": DEFAULT_LISTEN_ADDRESS,
        "network.port": DEFAULT_PORT,
        "network.max_handshakes": DEFAULT_MAX_HANDSHAKES,
        "network.max_handshakes_per_source": DEFAULT_MAX_HANDSHAKES_PER_SOURCE,
        "network.first_byte_timeout_s": DEFAULT_FIRST_BYTE_TIMEOUT_S,
        # Read fresh by every update front end and re-read by the rollout driver
        # (``rollouts.rollout_policy`` resolves an absent key against exactly
        # this constant — the reader's own fallback, not a restatement).
        "network.rollout_on_update": DEFAULT_ROLLOUT_ON_UPDATE,
        # Read at every move by ``workset.cap_bytes``, which falls back to exactly this.
        "mesh.move.working_set_max_bytes": WORKSET_DEFAULT_CAP_BYTES,
        # Read at every arrival by ``workset.restore_roots``: an absent key is exactly this.
        "mesh.move.working_set_roots": list(WORKSET_DEFAULT_RESTORE_ROOTS),
        "memory.enabled": MEMORY_DEFAULT_ENABLED,
        "tunnel.auto_setup_after_login": AUTO_SETUP_DEFAULT,
        # ADR 0008: the reader's own default, which is also what a desk report
        # omitting `away_after_s` is evaluated with.
        "notifications.phone_away_after_s": DEFAULT_AWAY_AFTER_S,
        "memory.capture": MEMORY_DEFAULT_ENABLED,
        "memory.capture.locators": LOCATORS_DEFAULT_ENABLED,
        "memory.suggest": MEMORY_DEFAULT_ENABLED,
        "network.memory.enabled": MEMORY_DEFAULT_ENABLED,
        "network.memory.scopes": list(SCOPES),
        "network.memory.exclude_devices": list(DEFAULT_EXCLUDED_DEVICES),
        "network.sync.debounce_s": SYNC_DEBOUNCE_S,
        "network.sync.tick_s": SYNC_TICK_S,
        "network.credentials.grant_ttl_s": GRANT_TTL_S,
        "network.credentials.offline_hold_s": OFFLINE_HOLD_S,
        # The github adapter's allow-list default: empty, and empty is a REFUSAL
        # at mint time — so the registry default and the reader's fallback must
        # stay the same "none designated" answer.
        "network.credentials.github.repositories": list(DEFAULT_REPOSITORIES),
        # No workers: the reader (``forge.workers.load_workers``) answers the same for unset.
        "network.credentials.forge.workers": {},
        # Off, as the reader (``forge.workers.is_kind_on``) takes anything but ``true``.
        "network.credentials.forge.github_enabled": False,
        # The reader's own fallback, which is also what every unrecognised
        # shape resolves to — so the page cannot advertise a default the
        # delegating model's tier picker disagrees with.
        "subagents.model_choice": DEFAULT_MODEL_CHOICE,
        "providers.openai.api": DEFAULT_CONFIG.values["providers"]["openai"]["api"],
        "providers.openai.use_max_context_window": OPENAI_USE_MAX_CONTEXT_WINDOW,
        # The client-side constant is the real consumer (``_anthropic_cache_ttl_
        # 1h_min_context_tokens`` restates it for a settings mapping without the
        # key); the config default is checked against the same constant below.
        "providers.anthropic.cache_ttl_1h_min_context_tokens": (
            ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
        ),
        "providers.anthropic.subagent_cache_ttl_1h_min_context_tokens": (
            ANTHROPIC_SUBAGENT_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
        ),
        # Bedrock's two inherit keys: the connection module's own defaults.
        "providers.bedrock.region": DEFAULT_BEDROCK_REGION_SETTING,
        "providers.bedrock.auth": DEFAULT_BEDROCK_AUTH_SETTING,
        # The openrouter routing rows are guarded against the shipped config
        # block itself: their consumer is the single-shot resolver
        # ``model.configure._openrouter_provider_preferences`` (no independent
        # constant exists to compare against, and inventing one would be a
        # third restatement), so the registry default and DEFAULT_CONFIG must
        # not be allowed to disagree.
        # Not a wire key: its consumer is ``SessionStreamFn._affinity_enabled``,
        # which reads the settings mapping directly. Guarded against the shipped
        # config block for the same reason as the rows below.
        "providers.openrouter.provider_affinity": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["provider_affinity"]
        ),
        "providers.openrouter.sort": DEFAULT_CONFIG.values["providers"]["openrouter"]["sort"],
        "providers.openrouter.order": DEFAULT_CONFIG.values["providers"]["openrouter"]["order"],
        "providers.openrouter.only": DEFAULT_CONFIG.values["providers"]["openrouter"]["only"],
        "providers.openrouter.ignore": DEFAULT_CONFIG.values["providers"]["openrouter"]["ignore"],
        "providers.openrouter.allow_fallbacks": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["allow_fallbacks"]
        ),
        "providers.openrouter.require_parameters": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["require_parameters"]
        ),
        "providers.openrouter.data_collection": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["data_collection"]
        ),
        "providers.openrouter.zdr": DEFAULT_CONFIG.values["providers"]["openrouter"]["zdr"],
        "providers.openrouter.enforce_distillable_text": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["enforce_distillable_text"]
        ),
        "providers.openrouter.quantizations": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["quantizations"]
        ),
        "providers.openrouter.max_price": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["max_price"]
        ),
        "providers.openrouter.preferred_min_throughput": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["preferred_min_throughput"]
        ),
        "providers.openrouter.preferred_max_latency": (
            DEFAULT_CONFIG.values["providers"]["openrouter"]["preferred_max_latency"]
        ),
        # Three restatements of one number (registry literal, DEFAULT_CONFIG, the
        # consumer constant): the registry default is checked against the
        # constant here, and DEFAULT_CONFIG against it in
        # ``test_the_retire_below_tps_default_config_matches_the_consumer``.
        "providers.openrouter.retire_below_tps": OPENROUTER_RETIRE_BELOW_TPS,
        # Radient Saver's gate reads ``saver.gate.DEFAULT_MODE`` when nothing is
        # configured; the registry row and DEFAULT_CONFIG restate it, and the
        # contract's "later flip" must move all three together.
        "radient.saver.mode": SAVER_DEFAULT_MODE,
        # The fork keys have REAL single-value consumers — the constants
        # ``/fork`` itself reads — so they are mapped here rather than
        # allow-listed. An allow-list entry would buy a green test while leaving
        # the registry default and the feature's default free to disagree.
        "fork.mode": DEFAULT_FORK_MODE,
        "fork.cmux_placement": DEFAULT_FORK_CMUX_PLACEMENT,
    }
    # The three ``shell_environment`` rows answer to constants in their reader
    # (``tools/shell_env.py``), for the same reason the fork keys do and with a
    # security stake: a registry default that disagreed with ``MODE_DEFAULT``
    # would have the page offer to reset the policy to a mode the harness does
    # not implement.
    consumers["shell_environment.mode"] = shell_env.MODE_DEFAULT
    consumers["shell_environment.inherit"] = []
    consumers["shell_environment.exclude"] = []
    # The remote-compute preview switch, from the module that READS it (the
    # capability bit calls ``is_enabled``). The registry carries a literal
    # ``False`` because settings_io must not import the mesh-facing package;
    # this entry is what keeps the two from drifting.
    consumers["remote_compute.enabled"] = DEFAULT_REMOTE_COMPUTE_ENABLED
    # The hotkeys have a REAL single-value consumer for the same reason the
    # fork keys do, and a stricter one: `KeyAction.default` is what
    # `OperatorApp.BINDINGS` binds and what `resolved_keymap` falls back to
    # when the override is absent or unusable, so a registry default that
    # disagreed with it would mean the page offering to reset a row to a key
    # the app never binds. Derived rather than restated, so adding an action
    # cannot leave this guard behind.
    for action in keymap.KEY_ACTIONS:
        consumers[action.id] = action.default
    for field in type(compaction).model_fields:
        consumers[f"compaction.{field}"] = getattr(compaction, field)
    for key, value in DEFAULT_WEB_SEARCH_CONFIG.items():
        consumers[f"web_search.{key}"] = value
    for key, value in DEFAULT_WEB_FETCH_CONFIG.items():
        consumers[f"web_fetch.{key}"] = value
    for key, value in DEFAULT_CONFIG.values.items():
        if not isinstance(value, dict):
            consumers.setdefault(key, value)
    from local_operator.providers.local import DEFAULT_MODEL_OVERRIDES, LOCAL_PRESETS

    for provider, (_name, endpoint, _url) in LOCAL_PRESETS.items():
        consumers[f"providers.{provider}.base_url"] = endpoint
        consumers[f"providers.{provider}.models"] = DEFAULT_MODEL_OVERRIDES
    consumers.update(_classification_consumer_defaults())
    consumers.update(_monitor_consumer_defaults())
    consumers.update(_supplements_consumer_defaults())
    consumers.update(_team_bridge_consumer_defaults())
    consumers.update(_vpn_consumer_defaults())
    # ``asks.lapsed_visible_for``'s reader table lives beside its consumer in
    # the stdlib-only store; the registry row carries a literal (D7).
    from local_operator.asks.store import DEFAULT_LAPSED_VISIBLE_FOR

    consumers["asks.lapsed_visible_for"] = DEFAULT_LAPSED_VISIBLE_FOR
    # `operator.presence_window_s` is read by `window_config` from config.yml on
    # every challenge/sign; the registry literal (900) and consumer default come
    # from the one constant `PRESENCE_WINDOW_S` re-exported here.
    from local_operator.operator.window_config import DEFAULT_PRESENCE_WINDOW_S

    consumers["operator.presence_window_s"] = DEFAULT_PRESENCE_WINDOW_S
    # The Aida keys, asked of the package that reads them. The registry rows
    # above carry literals on purpose (``settings_io`` must stay off the aida
    # package's import path — it is loaded on every CLI start), and this block
    # is the half that turns a drifted literal into a red test rather than a
    # page that lies about what the engine will do.
    from local_operator.aida import naming as aida_naming
    from local_operator.aida import onboarding as aida_onboarding
    from local_operator.aida import proactive as aida_proactive
    from local_operator.aida.bootstrap import DEFAULT_ENABLED

    # The static routes' served-root list, asked of the module that reads it.
    from local_operator.server.utils.static_roots import DEFAULT_CONFIGURED_ROOTS

    consumers["static.roots"] = DEFAULT_CONFIGURED_ROOTS
    consumers["aida.enabled"] = DEFAULT_ENABLED
    consumers["aida.name"] = aida_naming.DEFAULT_NAME
    consumers["aida.cadence.at"] = aida_proactive.DEFAULT_CADENCE_AT
    consumers["aida.cadence.interval_hours"] = aida_proactive.DEFAULT_INTERVAL_HOURS
    consumers["aida.cadence.paused"] = aida_proactive.DEFAULT_PAUSED
    consumers["aida.cadence.max_extra_per_day"] = aida_proactive.DEFAULT_MAX_EXTRA_PER_DAY
    consumers["aida.cadence.min_gap_minutes"] = aida_proactive.DEFAULT_MIN_GAP_MINUTES
    consumers["aida.onboarding.nudge_days"] = aida_onboarding.DEFAULT_NUDGE_DAYS
    # The Librarian keys, asked of the package that reads them — the same split
    # and the same reason as the Aida block above.
    from local_operator.librarian import bootstrap as librarian_bootstrap
    from local_operator.librarian import proactive as librarian_proactive

    consumers["librarian.enabled"] = librarian_proactive.DEFAULT_ENABLED
    consumers["librarian.name"] = librarian_bootstrap.SESSION_TITLE
    consumers["librarian.cadence.at"] = librarian_proactive.DEFAULT_CADENCE_AT
    consumers["librarian.cadence.paused"] = librarian_proactive.DEFAULT_PAUSED
    consumers["librarian.cadence.max_extra_per_day"] = librarian_proactive.DEFAULT_MAX_EXTRA_PER_DAY
    consumers["librarian.cadence.min_gap_minutes"] = librarian_proactive.DEFAULT_MIN_GAP_MINUTES

    # The wake-trigger keys, asked of the layer that reads them
    # (``local_operator/wakes/triggers/``). The registry rows carry literals
    # because ``settings_io`` must stay off the trigger package's import path
    # only in the sense that it never imports it at module scope; this block
    # is the half that turns a drifted literal into a red test.
    from local_operator.wakes import triggers as wake_triggers
    from local_operator.wakes.triggers.sources import project_staleness

    consumers["wakes.triggers.enabled"] = wake_triggers.DEFAULT_ENABLED
    consumers["wakes.triggers.max_per_day"] = wake_triggers.DEFAULT_MAX_PER_DAY
    consumers["wakes.triggers.min_gap_minutes"] = wake_triggers.DEFAULT_MIN_GAP_MINUTES
    consumers["wakes.triggers.project_staleness.enabled"] = project_staleness.DEFAULT_ENABLED
    # The staleness window is an INT in HOURS whose consumer constant lives in
    # seconds beside the rule that reads it; derived so the two spellings
    # cannot drift (and a non-integral constant floors red against the row).
    from local_operator.projects import PROJECT_PROGRESS_STALE_S

    consumers["projects.stale_after_hours"] = int(PROJECT_PROGRESS_STALE_S // 3600)

    # The proactive class's bounds come from the engine module that reads them
    # (``wakes/patience``) — the one place the delivery-time defaults exist.
    from local_operator.wakes import patience as patience_engine

    consumers["proactive.patience.default_ms"] = patience_engine.DEFAULT_WAIT_MS
    consumers["proactive.patience.backoff"] = patience_engine.DEFAULT_BACKOFF
    consumers["proactive.patience.max_attempts"] = patience_engine.DEFAULT_MAX_ATTEMPTS
    consumers["proactive.patience.episode_ttl_ms"] = patience_engine.DEFAULT_TTL_MS
    consumers["proactive.patience.max_pending"] = patience_engine.DEFAULT_MAX_PENDING

    # The send tool's notice key, asked of the module that READS it: the reader
    # is ``peer_send.journal_unconfirmed_enabled``, whose fallback constant is
    # the shipped default. Restating ``False`` here would guard nothing.
    from local_operator.mobile.peer_send import JOURNAL_UNCONFIRMED_DEFAULT

    consumers["send.journal_unconfirmed"] = JOURNAL_UNCONFIRMED_DEFAULT

    # The speech voicing descriptor, asked of the package that BUILDS it
    # (``local_operator.tts.descriptor``). The registry rows carry literals
    # because ``settings_io`` never imports the tts package; this block is the
    # half that turns a drifted literal into a red test rather than a settings
    # page advertising a default the synthesizer does not send.
    from local_operator.tts import descriptor as voicing_descriptor

    consumers["speech.voice.gender"] = voicing_descriptor.DEFAULT_GENDER
    consumers["speech.voice.tone"] = voicing_descriptor.DEFAULT_TONE
    consumers["speech.voice.expressiveness"] = voicing_descriptor.DEFAULT_EXPRESSIVENESS
    consumers["speech.voice.pace"] = voicing_descriptor.DEFAULT_PACE
    consumers["speech.voice.language"] = voicing_descriptor.DEFAULT_LANGUAGE
    consumers["speech.voice.accent"] = voicing_descriptor.DEFAULT_ACCENT
    consumers["speech.voice.instructions"] = voicing_descriptor.DEFAULT_SPEECH_INSTRUCTIONS

    # The cleanup policy's own default, asked of the module the routes read.
    from local_operator.stt import cleanup as cleanup_policy
    from local_operator.stt import voice_lock as voice_lock_policy

    consumers["speech.transcription.cleanup"] = cleanup_policy.DEFAULT_CLEANUP
    consumers["stt.voice_lock.mode"] = voice_lock_policy.DEFAULT_VOICE_LOCK_MODE
    consumers["stt.voice_lock.profile_id"] = voice_lock_policy.DEFAULT_VOICE_LOCK_PROFILE_ID
    consumers["stt.voice_lock.sensitivity"] = voice_lock_policy.DEFAULT_VOICE_LOCK_SENSITIVITY
    consumers["stt.voice_lock.fail_mode"] = voice_lock_policy.DEFAULT_VOICE_LOCK_FAIL_MODE
    # Voice mode's cap: the registry literal against ``/voice/text``'s own
    # fallback (``voice.speakable``), imported here for the same reason.
    from local_operator.voice import speakable as voice_speakable

    consumers["voice.max_spoken_chars"] = voice_speakable.DEFAULT_MAX_SPOKEN_CHARS
    # The spoken-summary switch: the registry literal against the reader's own
    # fallback (``voice.summary_note``), the same pairing as the cap above.
    from local_operator.voice import summary_note as voice_summary_note

    consumers["voice.summary_always"] = voice_summary_note.DEFAULT_SUMMARY_ALWAYS
    # The chosen speech provider: the reader's own "nothing valid chosen" answer
    # (``voice.provider``), asked of an empty directory.
    from local_operator.voice import provider as voice_provider

    consumers["speech.provider"] = voice_provider.configured_provider(Path("/nonexistent"))
    # Guard work-safety standing policy defaults (S-25.2 local-only): literals in
    # settings_io pinned against the module-level defaults beside the reader.
    from local_operator.guard.work_safety_approval import (
        DEFAULT_STANDING_POLICY_CONTINUE_IN_SCOPE,
        DEFAULT_STANDING_POLICY_DEPLOY_AUTONOMOUS,
        DEFAULT_STANDING_POLICY_MERGE_AUTONOMOUS,
    )

    consumers["guard.work_safety.standing_policy_v1.merge_autonomous"] = (
        DEFAULT_STANDING_POLICY_MERGE_AUTONOMOUS
    )
    consumers["guard.work_safety.standing_policy_v1.deploy_autonomous"] = (
        DEFAULT_STANDING_POLICY_DEPLOY_AUTONOMOUS
    )
    consumers["guard.work_safety.standing_policy_v1.continue_in_scope"] = (
        DEFAULT_STANDING_POLICY_CONTINUE_IN_SCOPE
    )
    from local_operator.places import consent as location_consent

    consumers["privacy.location_access"] = location_consent.DEFAULT_LOCATION_ACCESS
    consumers["privacy.location_precision"] = location_consent.DEFAULT_LOCATION_PRECISION
    consumers["privacy.location_ip_fallback"] = location_consent.DEFAULT_LOCATION_IP_FALLBACK
    return consumers


def test_the_voice_cap_bounds_match_the_reader_clamp() -> None:
    """Every value the settings page accepts is applied as stored, no more and no less."""
    from local_operator.voice import speakable

    setting = settings_io.BY_KEY["voice.max_spoken_chars"]
    assert setting.minimum == speakable.MIN_MAX_SPOKEN_CHARS
    assert setting.maximum == speakable.MAX_MAX_SPOKEN_CHARS


def _classification_consumer_defaults() -> dict[str, object]:
    """``values.classification.*`` defaults, asked of the layer that reads them.

    For every key but one the consumer is the classification package —
    ``service.py``, ``context.py``, ``recommend.py`` and ``cascade.py`` each own one
    of the §8 constants — so this imports THEM rather than restating the numbers
    beside the registry rows. That is the same rule the rest of
    ``_consumer_defaults`` follows, and it is what catches a registry default that
    drifted from the layer's own fallback (the painted-lie failure this test exists
    for).

    ``waitMs`` is the exception, and the reason is structural rather than a
    choice: it is the WIRING's number (how long a turn waits before it stops
    waiting and lets the call ride a later message), which the package never
    reads. Its consumer is ``session_factory.DEFAULT_CLASSIFICATION_WAIT_MS``, so
    that is what is imported here.

    The wiring restates two of the package's values in ``session_factory``
    (``DEFAULT_CLASSIFICATION_MAX_RECOMMENDATIONS``,
    ``DEFAULT_CLASSIFICATION_TIMEOUT_MS``) for a turn-path copy that must not
    import the package; those two are pinned HERE to the same constants, so the
    third and fourth spellings cannot drift either.
    """
    from local_operator.classification import (
        DEFAULT_AUTO,
        DEFAULT_MAX_CANDIDATES,
        DEFAULT_MAX_RECOMMENDATIONS,
        DEFAULT_MAX_STATE_CHARS,
        DEFAULT_MODEL,
        DEFAULT_TIMEOUT_MS,
        DEFAULT_VENDOR,
    )
    from local_operator.session_factory import DEFAULT_CLASSIFICATION_WAIT_MS

    return {
        "classification.auto": DEFAULT_AUTO,
        "classification.vendor": DEFAULT_VENDOR,
        "classification.model": DEFAULT_MODEL,
        "classification.timeoutMs": DEFAULT_TIMEOUT_MS,
        "classification.waitMs": DEFAULT_CLASSIFICATION_WAIT_MS,
        "classification.maxStateChars": DEFAULT_MAX_STATE_CHARS,
        "classification.maxCandidates": DEFAULT_MAX_CANDIDATES,
        "classification.maxRecommendations": DEFAULT_MAX_RECOMMENDATIONS,
    }


def _supplements_consumer_defaults() -> dict[str, object]:
    """``values.supplements.*`` defaults, asked of the module that reads them
    (``local_operator.supplements.policy``), not restated beside the registry rows."""
    from local_operator.supplements import policy

    return {
        "supplements.enabled": policy.DEFAULT_ENABLED,
        "supplements.files": policy.DEFAULT_FILES,
        "supplements.graphics": policy.DEFAULT_GRAPHICS,
        "supplements.model": policy.DEFAULT_MODEL,
        "supplements.maxTurns": policy.DEFAULT_MAX_TURNS,
        "supplements.maxOutputTokens": policy.DEFAULT_MAX_OUTPUT_TOKENS,
        "supplements.timeoutS": policy.DEFAULT_TIMEOUT_S,
        "supplements.maxCostUsd": policy.DEFAULT_MAX_COST_USD,
        "supplements.maxFeatured": policy.DEFAULT_MAX_FEATURED,
        "supplements.denyPrefixes": list(policy.DEFAULT_DENY_PREFIXES),
    }


def _monitor_consumer_defaults() -> dict[str, object]:
    """``values.monitor.*`` defaults, asked of the package that reads them.

    Every §16 key's reader lives in ``local_operator.monitors.settings`` (the
    snapshot module beside the code the scheduler and diff engine read), so
    this imports THEM rather than restating the numbers beside the registry
    rows — the rule the classification block above follows, and what catches a
    registry default that drifted from the package's own fallback.
    ``classifyMaxChars`` is registered in this slice for the next one; its
    constant ships with the rest so the key exists from day one.
    """
    from local_operator.monitors import settings as monitor_settings

    return {
        "monitor.defaultIntervalS": monitor_settings.DEFAULT_DEFAULT_INTERVAL_S,
        "monitor.maxMonitors": monitor_settings.DEFAULT_MAX_MONITORS,
        "monitor.runTimeoutMs": monitor_settings.DEFAULT_RUN_TIMEOUT_MS,
        "monitor.snapshotMaxChars": monitor_settings.DEFAULT_SNAPSHOT_MAX_CHARS,
        "monitor.maxDeltaLines": monitor_settings.DEFAULT_MAX_DELTA_LINES,
        "monitor.deltaMaxChars": monitor_settings.DEFAULT_DELTA_MAX_CHARS,
        "monitor.classifyMaxChars": monitor_settings.DEFAULT_CLASSIFY_MAX_CHARS,
        "monitor.maxConsecutiveFailures": monitor_settings.DEFAULT_MAX_CONSECUTIVE_FAILURES,
        "monitor.maxDeliveriesPerHour": monitor_settings.DEFAULT_MAX_DELIVERIES_PER_HOUR,
        "monitor.normalizeTimestamps": monitor_settings.DEFAULT_NORMALIZE_TIMESTAMPS,
    }


def _team_bridge_consumer_defaults() -> dict[str, object]:
    """The registry's ``team_bridge.*`` rows, asked of the module that reads them.

    The agent-messages feature's readers live in
    ``local_operator.team_bridge.settings`` (stdlib-only precisely so this test
    can import it cheaply), and the registry rows carry literals because
    ``settings_io`` stays off the package's import path. This block is what
    turns a drifted literal into a red test rather than a page that advertises
    a state the feature will not honour — the rule every consumer block above
    follows. Only the REGISTERED rows appear here: ``onboarding`` is internal
    state (no row), the allowlist's defaults are server truth surfaced as data
    by ``team_bridge.client.allowlist_view``, not config, and
    ``hold_alert_after_minutes`` is a read key with no row. ``hold_release``
    is registered (BOOL, default ON) and its DEFAULT is pinned below to
    DEFAULT_HOLD_RELEASE; agreement on PRESENT hand-edited values is a
    separate claim, pinned by ``test_hold_release_page_and_every_consumer_read_one_value``.
    The four ``team_bridge.screening.*`` ceilings are here because a page that
    showed a ceiling the receiver does not read would be exactly this drift.
    """

    from local_operator.team_bridge.settings import (
        DEFAULT_HOLD_RELEASE,
        DEFAULT_TEAM_BRIDGE_ENABLED,
        DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR,
        DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR,
        DEFAULT_TEAM_BRIDGE_SCREENING_MODEL,
        DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR,
        DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR,
        DEFAULT_TEAM_BRIDGE_SESSION,
    )

    return {
        "team_bridge.enabled": DEFAULT_TEAM_BRIDGE_ENABLED,
        "team_bridge.hold_release": DEFAULT_HOLD_RELEASE,
        "team_bridge.screening.ambient_budget_per_hour": (
            DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR
        ),
        "team_bridge.screening.budget_per_hour": DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR,
        # The ONE screening default that is not a number: "no preference". A row
        # advertising anything else would mean the page offers a model the chain
        # does not try until a write lands.
        "team_bridge.screening.model": DEFAULT_TEAM_BRIDGE_SCREENING_MODEL,
        "team_bridge.screening.sender_budget_per_hour": (
            DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR
        ),
        "team_bridge.screening.unaddressed_budget_per_hour": (
            DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR
        ),
        "team_bridge.session": DEFAULT_TEAM_BRIDGE_SESSION,
    }


def _vpn_consumer_defaults() -> dict[str, object]:
    """The registry's ``vpn.*`` rows, asked of the stdlib-only reader module."""
    from local_operator.vpn.settings import (
        DEFAULT_VPN_DEFER_WHILE_ACTIVE_S,
        DEFAULT_VPN_ENABLED,
        DEFAULT_VPN_PREVENT_IDLE_SLEEP,
        DEFAULT_VPN_PROFILES,
    )

    return {
        "vpn.enabled": DEFAULT_VPN_ENABLED,
        "vpn.profiles": DEFAULT_VPN_PROFILES,
        "vpn.defer_while_active_s": DEFAULT_VPN_DEFER_WHILE_ACTIVE_S,
        "vpn.prevent_idle_sleep": DEFAULT_VPN_PREVENT_IDLE_SLEEP,
    }


#: Settings with no independent consumer constant to compare against, and WHY
#: each one is exempt. An explicit list rather than a blanket
#: ``if key not in consumers: skip`` (review round 1, M1): a skip makes the
#: drift guard reward the thing it exists to catch, because adding a setting
#: with no consumer entry buys a green test instead of a prompt to wire one up.
#: With the list explicit, a NEW unmapped key fails here by name.
#:
#: Every ``display.*`` flag is exempt for a specific reason: ``tui/settings.py``
#: DERIVES its defaults from this registry (``display_defaults()``), so it is
#: not an independent second source and comparing them would be a tautology.
#: ``test_display_defaults_matches_the_tui_reader`` pins that derivation, and
#: the prose in ``_DEFAULT_NOTES`` is what documents the intent.
_NO_SINGLE_VALUE_CONSUMER: dict[str, str] = {
    "display.shimmer": "tui/settings.py derives its defaults from this registry",
    "display.narration": "tui/settings.py derives its defaults from this registry",
    "display.reasoning": "tui/settings.py derives its defaults from this registry",
    "display.rail": "tui/settings.py derives its defaults from this registry",
    "display.comfortable_rows": "tui/settings.py derives its defaults from this registry",
    "display.nerd_icons": "derived; tri-state None means auto-detect, not a value",
    "display.heading_markers": "tui/settings.py derives its defaults from this registry",
    "display.terminal_title": "tui/settings.py derives its defaults from this registry",
    "display.images": "tui/settings.py derives its defaults from this registry",
    "display.notifications": "tui/settings.py derives its defaults from this registry",
    "display.notification_session_name": (
        "tui/settings.py derives its defaults from this registry"
    ),
    "display.dock": "tui/settings.py derives its defaults from this registry",
    "display.turn_answer_rail": (
        "read only by the desktop app; the TUI has no answer mark, so no code here consumes it"
    ),
    "display.composer.band": "tui/settings.py derives its defaults from this registry",
    "display.composer.chevron": "tui/settings.py derives its defaults from this registry",
    "display.composer.model": "tui/settings.py derives its defaults from this registry",
    "display.composer.cwd": "tui/settings.py derives its defaults from this registry",
    "display.composer.context": "tui/settings.py derives its defaults from this registry",
    "display.composer.rate": "tui/settings.py derives its defaults from this registry",
    "display.composer.cost": "tui/settings.py derives its defaults from this registry",
    "display.composer.duration": "tui/settings.py derives its defaults from this registry",
    "display.composer.command": "free text; empty means no command runs, so no constant",
    "subagents.models.lo": "free text; empty removes the tier; 'default' tracks it, no constant",
    "subagents.models.med": "free text; empty removes the tier; 'default' tracks it, no constant",
    "subagents.models.hi": "free text; empty removes the tier; 'default' tracks it, no constant",
    "classification.notice": (
        "retired: the row gates a render path that was deleted outright, so it has no "
        "reader to compare a default against"
    ),
}


def test_the_harness_copy_of_the_classification_limits_matches_the_package() -> None:
    """The wiring's two restated numbers are pinned to the package's §8 defaults.

    ``session_factory`` carries ``DEFAULT_CLASSIFICATION_MAX_RECOMMENDATIONS``
    and ``DEFAULT_CLASSIFICATION_TIMEOUT_MS`` because the turn path must not
    import the classification package (the off path is byte-identical down to
    its import graph, and the unit tests inject a double that never sees the real
    types). Those two copies are the only place a §8 default is spelled twice, so
    they are the only place this file can miss a drift: the registry rows above
    are compared against the package by ``test_every_default_matches_its_consumer``,
    and this asserts the harness's copies against the same constants.
    """
    from local_operator import session_factory
    from local_operator.classification import (
        DEFAULT_MAX_RECOMMENDATIONS,
        DEFAULT_TIMEOUT_MS,
    )

    assert session_factory.DEFAULT_CLASSIFICATION_MAX_RECOMMENDATIONS == DEFAULT_MAX_RECOMMENDATIONS
    assert session_factory.DEFAULT_CLASSIFICATION_TIMEOUT_MS == DEFAULT_TIMEOUT_MS


def test_the_drift_allow_list_is_not_stale() -> None:
    """An allow-listed key that HAS gained a consumer must leave the list.

    The allow-list is a standing exemption, so it needs its own guard: without
    this, wiring a consumer up for an exempt key would leave the exemption in
    place and the drift guard still not watching it.
    """
    consumers = _consumer_defaults()
    now_mapped = sorted(set(_NO_SINGLE_VALUE_CONSUMER) & set(consumers))
    assert not now_mapped, f"these now have a consumer; drop them from the allow-list: {now_mapped}"
    unknown = sorted(set(_NO_SINGLE_VALUE_CONSUMER) - set(settings_io.BY_KEY))
    assert not unknown, f"allow-list names settings that no longer exist: {unknown}"


@pytest.mark.parametrize("setting", settings_io.SETTINGS, ids=lambda s: s.key)
def test_every_default_matches_its_consumer(setting) -> None:
    """A registry default that disagrees with its consumer is a painted lie."""
    consumers = _consumer_defaults()
    if setting.key not in consumers:
        assert setting.key in _NO_SINGLE_VALUE_CONSUMER, (
            f"{setting.key} has no consumer entry in _consumer_defaults(). Add one so its "
            f"default is guarded, or add it to _NO_SINGLE_VALUE_CONSUMER with the reason "
            f"it genuinely has no single-value consumer."
        )
        return
    assert setting.default == consumers[setting.key], (
        f"{setting.key}: registry says {setting.default!r}, "
        f"consumer defaults to {consumers[setting.key]!r}"
    )


def test_the_team_depth_maximum_matches_max_org_depth() -> None:
    """The registry's ``maximum`` for ``subagents.max_team_depth`` is a literal
    beside a comment naming ``teams.MAX_ORG_DEPTH``, and the reader clamps to
    the real constant — so a moved constant with a stale literal here would let
    the settings page accept a value every launch silently clamps. This is that
    pair's guard, the shape ``_consumer_defaults`` gives the defaults."""
    from local_operator.teams import MAX_ORG_DEPTH

    setting = settings_io.BY_KEY["subagents.max_team_depth"]
    assert setting.maximum == MAX_ORG_DEPTH


def test_the_screening_read_maximum_matches_the_registry_rows() -> None:
    """``SCREENING_BUDGET_MAX_READ`` is the read path's own upper bound.

    The four rows carry ``maximum=100_000`` as literals because ``settings_io``
    stays off ``team_bridge.settings``'s import path, and the receiver's config
    read clamps a hand edit above it (review round 1, S-5): the read may only
    run a ceiling some surface can still show and edit back down. A moved
    maximum with a stale literal here would either refuse a value the receiver
    runs or run one the page cannot reach — the same drift pair, and the same
    guard shape, as the team-depth maximum above.
    """
    from local_operator.team_bridge.settings import SCREENING_BUDGET_MAX_READ

    rows = [
        setting
        for setting in settings_io.SETTINGS
        if setting.key.startswith("team_bridge.screening.")
    ]
    assert [row.key for row in rows] == [
        "team_bridge.screening.budget_per_hour",
        "team_bridge.screening.unaddressed_budget_per_hour",
        "team_bridge.screening.ambient_budget_per_hour",
        "team_bridge.screening.sender_budget_per_hour",
        # The model CHOICE is not a ceiling: it has no maximum to mirror, and
        # the read path clamps nothing about it. Pinned here as well as in
        # ``test_no_setting_can_disable_the_admission_gate`` because a row that
        # slid into this list would have to satisfy one of the two shapes, and
        # this is the assertion that would notice.
        "team_bridge.screening.model",
    ]
    for row in rows:
        if row.key == "team_bridge.screening.model":
            assert row.maximum is None, row.key
            continue
        assert row.maximum == SCREENING_BUDGET_MAX_READ, row.key


def test_supplements_registry_bounds_are_honoured_by_the_reader() -> None:
    """Every value the settings page ACCEPTS must come back AS STORED from the reader.

    The registry's ``[minimum, maximum]`` is the page's control range; the reader's
    accept range (``policy``'s bounds, applied by ``SupplementSettings.from_values``)
    must CONTAIN it, or a value a user clicked is silently swapped for the default.
    Agent review round 1, R4 found the two pairs disagreeing both ways: ``maxCostUsd: 0``
    -- "never spend" -- came back as the default, and ``maxOutputTokens`` had no page
    maximum while the reader maps anything above 1,000,000 to 6000. Exercised THROUGH
    ``from_values`` at both extremes of every bounded row, so it fails on whichever side
    of the pair drifts -- the shape ``test_the_team_depth_maximum_matches_max_org_depth``
    gives the one-sided case.
    """
    from local_operator.supplements import policy
    from local_operator.supplements.policy import SupplementSettings

    rows = (
        ("supplements.maxTurns", "maxTurns", "max_turns", policy.MAX_TURNS_BOUNDS),
        (
            "supplements.maxOutputTokens",
            "maxOutputTokens",
            "max_output_tokens",
            policy.MAX_OUTPUT_TOKENS_BOUNDS,
        ),
        ("supplements.timeoutS", "timeoutS", "timeout_s", policy.TIMEOUT_S_BOUNDS),
        ("supplements.maxFeatured", "maxFeatured", "max_featured", policy.MAX_FEATURED_BOUNDS),
    )
    for key, value_key, field, bounds in rows:
        setting = settings_io.BY_KEY[key]
        assert (
            setting.minimum,
            setting.maximum,
        ) == bounds, f"{key}: the page's range is not the reader's range {bounds!r}"
        for bound in bounds:
            stored = SupplementSettings.from_values({"supplements": {value_key: bound}})
            assert getattr(stored, field) == bound, (
                f"{key}: the page accepts {bound!r} but the reader stores "
                f"{getattr(stored, field)!r}"
            )
    # The cost cap is the one deliberately ONE-SIDED pair: the page's [0, 100] is a control
    # window, while the reader honours any value >= 0 as stored (no upper cutoff -- a
    # hand-edited higher cap is the user's own stated guard, not a number to substitute).
    # ``0`` is the load-bearing end: "never spend" must survive as 0.
    cost = settings_io.BY_KEY["supplements.maxCostUsd"]
    assert (cost.minimum, cost.maximum) == (0.0, 100.0)
    assert SupplementSettings.from_values({"supplements": {"maxCostUsd": 0.0}}).max_cost_usd == 0.0
    assert (
        SupplementSettings.from_values({"supplements": {"maxCostUsd": 100.0}}).max_cost_usd == 100.0
    )


def test_supplements_max_cost_default_is_pinned_as_a_literal() -> None:
    """The shipped cap is $1.00 per job, pinned as a LITERAL.

    ``test_every_default_matches_its_consumer`` compares the registry row against
    ``policy.DEFAULT_MAX_COST_USD``, so the two moving together stays green; the NUMBER is
    what needs pinning. $1.00 is the operator directive of 2026-10-10 -- roughly one
    Opus-class turn -- where the original $0.20 assumed a Sonnet-class generator envelope.
    """
    from local_operator.supplements import policy
    from local_operator.supplements.policy import SupplementSettings

    assert settings_io.BY_KEY["supplements.maxCostUsd"].default == 1.00
    assert policy.DEFAULT_MAX_COST_USD == 1.00
    # And the reader's own fallback agrees, so an absent key stores the same number.
    assert SupplementSettings.from_values({}).max_cost_usd == 1.00


def test_display_keys_are_flat_dotted() -> None:
    """THE trap. Every display flag's path is ONE element containing a dot."""
    for key in settings_io.flat_dotted_keys():
        setting = settings_io.BY_KEY[key]
        assert len(setting.path) == 1, f"{key} was split into {setting.path}"
        assert "." in setting.path[0]
    assert set(settings_io.flat_dotted_keys()) >= {
        "display.shimmer",
        "display.nerd_icons",
        "display.heading_markers",
        "display.terminal_title",
        "display.images",
        "display.notifications",
        "display.dock",
        "display.hide_cross_session",
        "display.turn_answer_rail",
    }


def test_display_flag_round_trips_through_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point: a written display flag is READ BACK by the fast path.

    Writing it as a nested ``display:`` mapping would pass a test that only
    checked the file, and fail here — ``tui.settings.settings_get`` reads the
    flat key and nothing reads the nested one. The reload is asserted too: the
    facade must drop the process cache or the running TUI keeps the old value.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.tui.settings import settings_get, settings_reload

    settings_reload()
    manager = ConfigManager(tmp_path)
    assert settings_get("display.shimmer") is True

    settings_io.write_setting(manager, settings_io.BY_KEY["display.shimmer"], False)

    # Flat on disk, under the literal dotted key.
    stored = yaml.safe_load((tmp_path / "config.yml").read_text())["values"]
    assert stored["display.shimmer"] is False
    assert "display" not in stored, "wrote a nested mapping nothing reads"

    # And visible to the reader WITHOUT a manual reload, because the facade
    # invalidated the cache itself.
    assert settings_get("display.shimmer") is False


def test_the_hide_cross_session_flag_round_trips_through_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absent ⇒ False (today's rendering); written flat, read back by the fast path.

    Same contract as the sibling above, for the one display flag whose absent
    reading is the SAFE side rather than the shipped one: an untouched config
    must hide nothing, and the predicate every gate consults
    (``cross_session_hidden``) must agree with the registry and obey a write
    in both directions without a relaunch.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.cross_session import cross_session_hidden
    from local_operator.tui.settings import settings_get, settings_reload

    settings_reload()
    manager = ConfigManager(tmp_path)
    assert settings_get("display.hide_cross_session") is False
    assert cross_session_hidden() is False

    settings_io.write_setting(manager, settings_io.BY_KEY["display.hide_cross_session"], True)

    # Flat on disk, under the literal dotted key.
    stored = yaml.safe_load((tmp_path / "config.yml").read_text())["values"]
    assert stored["display.hide_cross_session"] is True
    assert "display" not in stored, "wrote a nested mapping nothing reads"

    assert settings_get("display.hide_cross_session") is True
    assert cross_session_hidden() is True

    # And back off — the same round trip, not a separate mechanism.
    settings_io.write_setting(manager, settings_io.BY_KEY["display.hide_cross_session"], False)
    assert cross_session_hidden() is False


def test_the_turn_answer_rail_flag_defaults_off_and_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opt-in desktop mark: absent reads False, written flat, read back both ways.

    Default OFF is the contract (the rail looked heavy, so it ships opt-in);
    the desktop app reads this key through the settings read/write path, so the
    key must land flat-dotted at the top level of ``values`` like its siblings.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.tui.settings import settings_get, settings_reload

    settings_reload()
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY["display.turn_answer_rail"]
    assert setting.default is False
    assert settings_get("display.turn_answer_rail") is False

    settings_io.write_setting(manager, setting, True)
    stored = yaml.safe_load((tmp_path / "config.yml").read_text())["values"]
    assert stored["display.turn_answer_rail"] is True
    assert "display" not in stored, "wrote a nested mapping nothing reads"
    assert settings_get("display.turn_answer_rail") is True

    settings_io.write_setting(manager, setting, False)
    assert settings_get("display.turn_answer_rail") is False


def test_hold_release_row_round_trips_through_the_consumer(manager: ConfigManager) -> None:
    """``team_bridge.hold_release``: listed, read, written, reset — and the receiver agrees.

    The row is NESTED (``values.team_bridge.hold_release``), the only path
    ``TeamBridgeSettings`` reads, so every state is asserted on the consumer,
    not just on the file: an absent key reads ON (the shipped default), a
    written ``false`` is the one value that turns release off, and reset
    returns to ON by removing the key rather than writing a literal.
    """
    from local_operator.team_bridge.settings import TeamBridgeSettings

    setting = settings_io.BY_KEY["team_bridge.hold_release"]
    assert setting in settings_io.SETTINGS
    assert setting.section == "team_bridge" and setting.kind is settings_io.Kind.BOOL
    assert setting.path == ("team_bridge", "hold_release") and setting.default is True
    assert setting.label and setting.help and "screen" not in setting.help.lower()

    assert settings_io.read_setting(manager, setting) is True
    assert TeamBridgeSettings.from_config(manager).hold_release is True

    settings_io.write_setting(manager, setting, False)
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["team_bridge"]["hold_release"] is False
    assert settings_io.read_setting(manager, setting) is False
    assert TeamBridgeSettings.from_config(manager).hold_release is False

    settings_io.write_setting(manager, setting, True)
    assert TeamBridgeSettings.from_config(manager).hold_release is True

    settings_io.write_setting(manager, setting, False)
    settings_io.reset_setting(manager, setting)
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text()) or {}
    assert "hold_release" not in ((stored.get("values") or {}).get("team_bridge") or {})
    assert settings_io.read_setting(manager, setting) is True
    assert TeamBridgeSettings.from_config(manager).hold_release is True


def test_hold_release_copy_fits_the_settings_row_in_every_locale() -> None:
    """Copy C3 + design D2 / QA Q2 (PR #4317), measured on rendered frames.

    The label column is 30 cells (29 plus a gutter), so a longer label is cut
    with an ellipsis, as fr/es/vi/ur were. Bridge rows paint help in a two-row
    WRAP band 74 cells wide at 80 columns and 94 at 100; English stays under
    140 cells so the hedged claims survive at 100 columns in translation, and
    every space-delimited translation must take the two-row rung at 94.
    zh-CN has no spaces for ``_wrap_cells`` to break on, so it can never take
    that rung (pre-existing for every bridge row); it is held to the band's
    total instead.
    """
    from rich.cells import cell_len

    from local_operator.i18n import catalogues
    from local_operator.tui.widgets.settings_view import _wrap_cells

    label_key = "wire.settings.team_bridge_hold_release.label"
    help_key = "wire.settings.team_bridge_hold_release.help"
    english = catalogues.load_catalogue("en", "wire.settings")
    assert cell_len(english[help_key]) <= 140
    assert _wrap_cells(english[help_key], 74, max_lines=2) is not None
    for locale in catalogues.locales():
        messages = catalogues.load_catalogue(locale, "wire.settings")
        assert cell_len(messages[label_key]) <= 29, (locale, messages[label_key])
        help_text = messages[help_key]
        if locale == "zh-CN":
            assert cell_len(help_text) <= 2 * 94, help_text
        else:
            assert _wrap_cells(help_text, 94, max_lines=2) is not None, (locale, help_text)


_ABSENT = object()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (_ABSENT, True),
        (True, True),
        (False, False),
        ("false", False),
        ("off", False),
        ("no", False),
        ("0", False),
        (0, False),
        (1, True),
        ("", True),
        ("garbage", True),
        (None, True),
        ([], True),
    ],
)
def test_hold_release_page_and_every_consumer_read_one_value(
    tmp_path: Path, raw: object, expected: bool
) -> None:
    """S-1 (security round 1, PR #4317): a hand-edited value reads ONE way.

    Before the fix the row (``strict_bool``) painted ``"false"``/``0`` as off
    while the receiver (``is not False``) still converted new-work bounces and
    opened the #4308 fallback-review entry. Every consumer of the flag is
    asserted here against the page: the settings object, the release gate,
    the per-code gate for a work-scope hold, and the fallback-review entry
    (which needs this flag AND ``review_held``).
    """
    from local_operator.team_bridge import hold_release
    from local_operator.team_bridge.settings import TeamBridgeSettings

    section: dict[str, object] = {"enabled": True}
    if raw is not _ABSENT:
        section["hold_release"] = raw
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump({"values": {"team_bridge": section}}), encoding="utf-8"
    )
    manager = ConfigManager(tmp_path)
    setting = settings_io.BY_KEY["team_bridge.hold_release"]

    page = settings_io.read_setting(manager, setting)
    assert page is expected
    assert TeamBridgeSettings.from_config(manager).hold_release is page
    assert hold_release.enabled(tmp_path) is page
    assert hold_release.enabled_for(tmp_path, hold_release.WORK_SCOPE_HOLD) is page
    # The #4308 fallback-review entry: review_held is absent (ON), so the
    # entry is open exactly when the page says release is on.
    settings = TeamBridgeSettings.from_config(manager)
    assert (settings.hold_release and settings.review_held) is page


def test_the_narration_key_is_flat_dotted() -> None:
    """THE trap, named for this key so it fails BY NAME.

    ``test_display_keys_are_flat_dotted`` covers it by iteration; this one
    exists because a split path here is invisible from every angle except the
    one that matters — the toggle reports success, the config file gains a
    plausible ``display:`` block, and the flag never changes.
    """
    setting = settings_io.BY_KEY["display.narration"]
    assert len(setting.path) == 1, f"split into {setting.path}"
    assert "." in setting.path[0]


def test_the_narration_default_matches_its_module_constant() -> None:
    """The registry and the live path's fallback must be ONE answer.

    ``tui/narration.py::DEFAULT_NARRATION`` is what the live path reads when
    config is unavailable; the registry is what an untouched config resolves
    to. Disagreeing means the feature is ON in one circumstance and OFF in the
    other, which is the worst version of an opt-in flag.
    """
    from local_operator.tui.narration import DEFAULT_NARRATION

    assert settings_io.BY_KEY["display.narration"].default == DEFAULT_NARRATION
    assert DEFAULT_NARRATION is True, "the toggle must be opt-in: ON is today's behaviour"


def test_the_narration_flag_round_trips_through_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Written flat, read back by the fast path, with no nested mapping."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.tui.settings import settings_get, settings_reload

    settings_reload()
    manager = ConfigManager(tmp_path)
    assert settings_get("display.narration") is True

    settings_io.write_setting(manager, settings_io.BY_KEY["display.narration"], False)

    stored = yaml.safe_load((tmp_path / "config.yml").read_text())["values"]
    assert stored["display.narration"] is False
    assert "display" not in stored, "wrote a nested mapping nothing reads"

    settings_reload()
    assert settings_get("display.narration") is False


def _sample_value(setting: settings_io.Setting) -> object:
    """A valid, NON-default value for ``setting``, so the round trip cannot
    pass by reading back the default it never wrote."""
    from local_operator.settings_io import Kind

    if setting.kind is Kind.BOOL:
        return not bool(setting.default)
    if setting.kind is Kind.INT:
        base = int(setting.default or 0)
        candidate = base + 1
        if setting.maximum is not None and candidate > setting.maximum:
            candidate = base - 1
        return candidate
    if setting.kind is Kind.FLOAT:
        base = float(setting.default or 0)
        candidate = base + 0.5
        if setting.maximum is not None and candidate > setting.maximum:
            candidate = base - 0.5
        return candidate
    if setting.kind is Kind.ENUM:
        for choice in setting.resolved_choices:
            if choice.value != setting.default:
                return choice.value
        return setting.default
    if setting.kind is Kind.LIST:
        return list(setting.members[:1]) or []
    if setting.kind is Kind.HOTKEY and setting.hotkey_scope == "composer":
        # The composer rows ship unbound (default ""), so the default is not
        # a writable sample. This row's own deliverable chord is the probe.
        return "ctrl+enter"
    if setting.kind is Kind.TEXT:
        if setting.validate_value is not None:
            # A validated TEXT setting rejects an arbitrary probe by design
            # (a typo must not disable a working endpoint). Each validator
            # needs a valid, non-default sample here; a new validator without
            # one fails loudly on KeyError rather than silently skipping the
            # round trip.
            return _VALID_TEXT_SAMPLES[setting.validate_value]
        return "round-trip-probe"
    return setting.default


_VALID_TEXT_SAMPLES: dict[object, str] = {
    local_providers.validate_endpoint_setting: "http://127.0.0.1:9/v1",
    local_providers.model_overrides: '{"round-trip-probe":{"context_window":8192}}',
    settings_io._validate_openrouter_max_price: '{"prompt": 1, "completion": 2}',
    # The desktop launcher is validated for EXECUTABILITY, not shape (UX round
    # 1, U4), so the probe has to name a command that can really be run here.
    # `sys.executable` is one on every machine the suite runs on; an invented
    # name would be refused by the very check this sample exists to satisfy.
    settings_io._validate_desktop_launch_command: f"{sys.executable} --open-session {{session}}",
    # A display name that is valid, non-default, and reads as a name (the
    # validator refuses empties, control characters and over-longs, so the
    # arbitrary "round-trip-probe" spelling would do fine — but a real name
    # keeps the sample honest about what the field carries).
    settings_io._validate_aida_name: "Sovereign",
    settings_io._validate_librarian_name: "Archivist",
    # A subagent tier's ordinary form is still a bare selector (#2428 adds the
    # ``{model, effort}`` mapping beside it; test_config covers that form).
    settings_io.validate_tier_value: "openai/gpt-5-mini",
}


_ROUND_TRIPPABLE = [
    s
    for s in settings_io.SETTINGS
    if s.kind not in (settings_io.Kind.READONLY, settings_io.Kind.CASCADE)
]


@pytest.mark.parametrize("setting", _ROUND_TRIPPABLE, ids=lambda s: s.key)
def test_every_setting_round_trips_through_the_consumer_accessor(
    setting: settings_io.Setting, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``write_setting(v)`` then read it back through the accessor the
    CONSUMING code uses — never through ``settings_io.read_setting``, which
    shares the writer's notion of the path and would agree with it by
    construction.

    The consumer accessor is decided by the registry's own declaration:

    - a ONE-element path is a top-level key, read with
      ``ConfigManager.get_config_value(path[0])`` (this covers the flat-dotted
      ``display.*`` keys — the literal dotted string is the top-level key);
    - a longer path is nested, read with ``ConfigManager.get_nested_value(path)``.

    The #576 reaper's opt-out failed because its consumer called
    ``get_config_value("session.reap_unused")`` — the flat accessor — for a
    setting the registry declared NESTED. This test would have failed on that
    setting by name, and it fails today for any consumer that reads through
    the wrong accessor for its declared shape.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    value = _sample_value(setting)
    settings_io.write_setting(manager, setting, value)

    fresh = ConfigManager(tmp_path)  # what a consumer in another process sees
    if len(setting.path) == 1:
        assert fresh.get_config_value(setting.path[0], _MISSING) == value, setting.key
        assert fresh.get_nested_value(setting.path, _MISSING) == value, setting.key
    else:
        assert fresh.get_nested_value(setting.path, _MISSING) == value, setting.key
        # And the FLAT accessor on the dotted key must see NOTHING: if it did,
        # a consumer reading the wrong way would appear to work.
        assert (
            fresh.get_config_value(setting.key, _MISSING) is _MISSING
        ), f"{setting.key}: nested setting is also visible under the flat dotted key"


_MISSING = object()


def test_no_consumer_reads_a_nested_setting_through_the_flat_accessor() -> None:
    """Source-level belt for the round trip: no ``get_config_value("a.b")``
    call in the package names a key the registry declares as NESTED."""
    import re
    from pathlib import Path as _Path

    package = _Path(settings_io.__file__).parent
    nested = {s.key for s in settings_io.SETTINGS if len(s.path) > 1}
    pattern = re.compile(r"""get_config_value\(\s*["']([^"']+\.[^"']+)["']""")
    offenders: list[str] = []
    for path in package.rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in pattern.finditer(line):
                if match.group(1) in nested:
                    offenders.append(
                        f"{path.relative_to(package.parent)}:{number}: {match.group(0)}"
                    )
    assert not offenders, "\n".join(offenders)


def test_bash_shell_row_shares_the_consumer_path(manager: ConfigManager) -> None:
    """The ``bash.shell`` row is pinned to ``builtin.BASH_SHELL_PATH`` and a
    write lands as a nested ``bash: {shell: ...}`` block the tool reads back.
    Pinned by test rather than import because ``settings_io`` must stay cheap
    for the CLI and ``tools.builtin`` is not."""
    from local_operator.tools.builtin import BASH_SHELL_PATH, _configured_bash_shell

    assert settings_io.BY_KEY["bash.shell"].path == BASH_SHELL_PATH
    settings_io.write_setting(manager, settings_io.BY_KEY["bash.shell"], "/opt/x/bash")
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["bash"]["shell"] == "/opt/x/bash"
    assert "bash.shell" not in stored
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        assert _configured_bash_shell() == "/opt/x/bash"


def test_guardrails_rows_share_the_consumer_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``guardrails.*`` rows write exactly where ``guardrails.check`` reads,
    and stored values round-trip through the real reader (with the critical
    override honoured only when the host says the write was authorised)."""
    from local_operator.guardrails import check

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    assert settings_io.BY_KEY["guardrails.enabled"].path == check.GUARDRAILS_ENABLED_PATH
    assert (
        settings_io.BY_KEY["guardrails.critical_override"].path
        == check.GUARDRAILS_CRITICAL_OVERRIDE_PATH
    )
    assert (
        settings_io.BY_KEY["guardrails.judge_timeout_s"].path == check.GUARDRAILS_JUDGE_TIMEOUT_PATH
    )
    assert settings_io.BY_KEY["guardrails.rules_dir"].path == check.GUARDRAILS_RULES_DIR_PATH
    settings_io.write_setting(manager, settings_io.BY_KEY["guardrails.enabled"], False)
    settings_io.write_setting(manager, settings_io.BY_KEY["guardrails.critical_override"], True)
    settings_io.write_setting(manager, settings_io.BY_KEY["guardrails.judge_timeout_s"], 7.5)
    unauthorised = check.read_settings()
    # Loosenings without an operator's proof read as their safe defaults (S5).
    assert unauthorised.enabled is True and unauthorised.judge_timeout_s == 7.5
    assert unauthorised.critical_override is False
    authorised = check.read_settings(authorised=check.LOOSENING_KEYS)
    assert authorised.critical_override is True and authorised.enabled is False


def test_search_interception_rows_share_the_consumer_paths(manager: ConfigManager) -> None:
    """The three ``search_interception`` rows write exactly where
    ``tools.builtin`` reads, and a stored value round-trips through the real
    reader.

    Pinned by test rather than import for the same reason the rows around it
    are: ``settings_io`` must stay cheap for the CLI while the reader lives in
    ``tools/builtin``. A registry writing ``tools.search_interception.*`` while
    the reader looked elsewhere would leave the guard reading its defaults
    forever — silently un-configurable from ``/settings`` — so the paths and the
    defaults are asserted against the consumer's own constants.
    """
    from local_operator.tools.builtin import (
        SEARCH_INTERCEPTION_BLOCK_PATH,
        SEARCH_INTERCEPTION_ENABLED_PATH,
        SEARCH_INTERCEPTION_RG_CONFIG_PATH,
        _search_interception_config,
    )

    assert (
        settings_io.BY_KEY["tools.search_interception.enabled"].path
        == SEARCH_INTERCEPTION_ENABLED_PATH
    )
    assert (
        settings_io.BY_KEY["tools.search_interception.block"].path == SEARCH_INTERCEPTION_BLOCK_PATH
    )
    assert (
        settings_io.BY_KEY["tools.search_interception.rg_excludes"].path
        == SEARCH_INTERCEPTION_RG_CONFIG_PATH
    )
    assert settings_io.BY_KEY["tools.search_interception.enabled"].default is True

    settings_io.write_setting(manager, settings_io.BY_KEY["tools.search_interception.block"], False)
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["tools"]["search_interception"]["block"] is False
    assert "tools.search_interception.block" not in stored
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        _enabled, block, _rg = _search_interception_config()
        assert block is False


def test_query_budget_rows_share_the_consumer_paths(manager: ConfigManager) -> None:
    """The three ``query_budget`` rows write exactly where the bash tool reads.

    Pinned by test rather than import for the reason the rows above are:
    ``settings_io`` must stay cheap for the CLI while the reader lives in
    ``tools/builtin`` and the constants live in ``tools/query_budget``. A
    registry writing ``bash.query_budget.*`` while ``_query_budget_config``
    looked elsewhere would leave the budget stuck on its constants — silently
    un-configurable from ``/settings`` — so the paths, the defaults and one real
    read are all asserted.
    """
    from local_operator.tools.builtin import _query_budget_config
    from local_operator.tools.query_budget import (
        QUERY_BUDGET_ENABLED_PATH,
        QUERY_BUDGET_SECONDS_DEFAULT,
        QUERY_BUDGET_SECONDS_PATH,
        QUERY_BUDGET_STOP_PATH,
    )

    assert settings_io.BY_KEY["bash.query_budget.enabled"].path == QUERY_BUDGET_ENABLED_PATH
    assert settings_io.BY_KEY["bash.query_budget.stop"].path == QUERY_BUDGET_STOP_PATH
    assert settings_io.BY_KEY["bash.query_budget.seconds"].path == QUERY_BUDGET_SECONDS_PATH
    assert settings_io.BY_KEY["bash.query_budget.seconds"].default == QUERY_BUDGET_SECONDS_DEFAULT

    settings_io.write_setting(
        manager, settings_io.BY_KEY["bash.query_budget.seconds"], QUERY_BUDGET_SECONDS_DEFAULT + 5
    )
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["bash"]["query_budget"]["seconds"] == QUERY_BUDGET_SECONDS_DEFAULT + 5
    assert "bash.query_budget.seconds" not in stored
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        assert _query_budget_config().seconds == QUERY_BUDGET_SECONDS_DEFAULT + 5


def test_heavy_jobs_row_shares_the_consumer_path(manager: ConfigManager) -> None:
    """``bash.heavy_jobs.enabled`` writes exactly where ``heavy_lease`` reads.

    A registry writing one path while the reader looked at another would leave
    the kill switch painted but dead, so the path is pinned to the consumer's
    constant and a stored ``false`` round-trips through the real reader.
    """
    from local_operator import heavy_lease

    row = settings_io.BY_KEY["bash.heavy_jobs.enabled"]
    assert row.path == heavy_lease.HEAVY_JOBS_ENABLED_PATH
    settings_io.write_setting(manager, row, False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        assert heavy_lease.configured_settings().enabled is False


def test_heavy_jobs_scope_row_shares_the_consumer_path(manager: ConfigManager) -> None:
    """``bash.heavy_jobs.scope`` writes exactly where ``heavy_scope`` reads it.

    It is the node-wide, no-restart off switch for the bash tool's scope; a
    row writing elsewhere would paint an off switch that does nothing. Absent
    means on.
    """
    from local_operator import heavy_scope

    row = settings_io.BY_KEY["bash.heavy_jobs.scope"]
    assert row.path == heavy_scope.BASH_SCOPE_ENABLED_PATH
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        assert heavy_scope.bash_scope_enabled() is True
        settings_io.write_setting(manager, row, False)
        assert heavy_scope.bash_scope_enabled() is False


def test_memory_guard_rows_share_the_consumer_paths(manager: ConfigManager) -> None:
    """The four ``memory_guard`` rows write exactly where ``memory_guard.py``
    reads, and a stored ``limit_mb`` round-trips through the real reader.

    Pinned by test rather than import for the same reason the rows above are:
    ``settings_io`` must stay cheap for the CLI while the reader lives in
    ``memory_guard``. A registry writing ``bash.memory.*`` while the reader
    looked elsewhere would leave the guard silently unbounded — the failure this
    key exists to close — so the paths and the mode default are asserted against
    the consumer's own constants.
    """
    from local_operator import memory_guard

    assert settings_io.BY_KEY["bash.memory.enabled"].path == memory_guard.BASH_MEMORY_ENABLED_PATH
    assert settings_io.BY_KEY["bash.memory.mode"].path == memory_guard.BASH_MEMORY_MODE_PATH
    assert settings_io.BY_KEY["bash.memory.limit_mb"].path == memory_guard.BASH_MEMORY_LIMIT_MB_PATH
    assert (
        settings_io.BY_KEY["bash.memory.soft_fraction"].path
        == memory_guard.BASH_MEMORY_SOFT_FRACTION_PATH
    )
    assert settings_io.BY_KEY["bash.memory.mode"].default == memory_guard.BASH_MEMORY_MODE_DEFAULT

    settings_io.write_setting(manager, settings_io.BY_KEY["bash.memory.mode"], "manual")
    settings_io.write_setting(manager, settings_io.BY_KEY["bash.memory.limit_mb"], 1024)
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["bash"]["memory"] == {"mode": "manual", "limit_mb": 1024}
    assert "bash.memory.mode" not in stored

    # Round-trip through the REAL reader: a stored manual ceiling must resolve to
    # that ceiling, so the registry and the guard cannot disagree about a number
    # the user set. `compute_budget` takes no host probes on the manual arm.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        budget = memory_guard.compute_budget(mode="manual", limit_mb=1024)
        assert budget.source == "manual"
        assert budget.ceiling_mb == 1024


def test_shell_environment_rows_share_the_reader_paths(manager: ConfigManager) -> None:
    """The three ``shell_environment`` rows write exactly where
    ``tools/shell_env.py`` reads, and a stored mode round-trips through the real
    reader.

    Pinned by test rather than import for the reason the row above is: the
    reader lives in the tool layer (which the CLI must not pay for) while the
    rows live in the registry. This is the security-relevant half of that split
    — a registry writing ``shell_environment: {mode: allowlist}`` while the
    reader looked for something else would leave the strict mode silently
    unset, which is the failure class this key exists to close.
    """
    from local_operator.tools import shell_env

    assert settings_io.BY_KEY["shell_environment.mode"].path == shell_env.MODE_PATH
    assert settings_io.BY_KEY["shell_environment.inherit"].path == shell_env.INHERIT_PATH
    assert settings_io.BY_KEY["shell_environment.exclude"].path == shell_env.EXCLUDE_PATH
    assert settings_io.BY_KEY["shell_environment.mode"].default == shell_env.MODE_DEFAULT

    settings_io.write_setting(manager, settings_io.BY_KEY["shell_environment.mode"], "allowlist")
    settings_io.write_setting(manager, settings_io.BY_KEY["shell_environment.inherit"], ["LANG"])
    settings_io.write_setting(
        manager, settings_io.BY_KEY["shell_environment.exclude"], ["GH_TOKEN"]
    )
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["shell_environment"] == {
        "mode": "allowlist",
        "inherit": ["LANG"],
        "exclude": ["GH_TOKEN"],
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(manager.config_dir))
        policy = shell_env.load_policy()
    assert policy.mode == shell_env.MODE_ALLOWLIST
    assert policy.inherit == ("LANG",)
    assert policy.exclude == frozenset({"GH_TOKEN"})


def test_cleanup_settings_are_nested_under_session_cleanup(manager: ConfigManager) -> None:
    """The five cleanup rows share ``cleanup.CLEANUP_PATH`` with the consumer,
    and a write lands as a nested ``session: {cleanup: {...}}`` block."""
    from local_operator.session.cleanup import CLEANUP_PATH, policy_from_config

    for key in (
        "session.cleanup.enabled",
        "session.cleanup.max_sessions",
        "session.cleanup.max_inactive_days",
        "session.cleanup.max_total_bytes",
        "session.cleanup.remove_empty",
    ):
        assert settings_io.BY_KEY[key].path[:2] == CLEANUP_PATH, key
    settings_io.write_setting(manager, settings_io.BY_KEY["session.cleanup.max_inactive_days"], 9)
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["session"]["cleanup"]["max_inactive_days"] == 9
    assert "session.cleanup.max_inactive_days" not in stored
    assert policy_from_config(ConfigManager(manager.config_dir)).max_inactive_days == 9


def test_nested_write_preserves_siblings(manager: ConfigManager) -> None:
    """``_load_config`` back-fills missing TOP-LEVEL keys only, so a partial
    ``retry`` block never regains its siblings. A replacing writer would delete
    them and nothing would notice until a failover did not happen."""
    settings_io.write_setting(manager, settings_io.BY_KEY["retry.maxRetries"], 4)
    retry = manager.get_config_value("retry")
    assert retry["maxRetries"] == 4
    for sibling in ("enabled", "baseDelayMs", "modelFallback", "fallbackChains"):
        assert sibling in retry, f"{sibling} was destroyed by the write"


def test_deeply_nested_write_preserves_siblings(manager: ConfigManager) -> None:
    """Three levels down (``providers.openai.api``) follows the same rule."""
    manager.set_config_value("providers", {"openai": {"api": "responses", "extra": 1}})
    settings_io.write_setting(
        manager, settings_io.BY_KEY["providers.openai.api"], "chat_completions"
    )
    providers = manager.get_config_value("providers")
    assert providers["openai"]["api"] == "chat_completions"
    assert providers["openai"]["extra"] == 1


def test_reset_deletes_rather_than_writing_the_default(manager: ConfigManager) -> None:
    """Absence and an explicit value differ for the tri-state, and a config
    carrying only what its owner chose stays readable by hand."""
    setting = settings_io.BY_KEY["display.shimmer"]
    settings_io.write_setting(manager, setting, False)
    assert "display.shimmer" in manager.get_config().values
    settings_io.reset_setting(manager, setting)
    assert "display.shimmer" not in manager.get_config().values
    assert settings_io.read_setting(manager, setting) is True


def test_nerd_icons_auto_writes_nothing(manager: ConfigManager) -> None:
    """The tri-state's ``auto`` is ABSENCE, not an explicit null.

    ``settings_get`` returns None only when the key is missing, so storing
    ``null`` would report an explicit choice where the user asked for the
    automatic one.
    """
    setting = settings_io.BY_KEY["display.nerd_icons"]
    settings_io.write_setting(manager, setting, True)
    assert manager.get_config().values["display.nerd_icons"] is True
    settings_io.write_setting(manager, setting, None)
    assert "display.nerd_icons" not in manager.get_config().values


def test_validation_rejects_out_of_range(manager: ConfigManager) -> None:
    """Bounds are enforced here because the consumers clamp SILENTLY: a stored
    500 that the tool reads as 120 is the config and the behaviour disagreeing
    with nothing on screen admitting it."""
    setting = settings_io.BY_KEY["web_search.timeout_seconds"]
    assert settings_io.validate(setting, 500.0) is not None
    with pytest.raises(ValueError):
        settings_io.write_setting(manager, setting, 500.0)
    assert "web_search" not in manager.get_config().values or (
        manager.get_config_value("web_search", {}).get("timeout_seconds") != 500.0
    )


@pytest.mark.parametrize("value", [1.5, float("nan"), float("inf"), -float("inf")])
def test_numeric_settings_reject_non_finite_or_fractional_integers(value: float) -> None:
    # HTTP clients supply typed JSON numbers, bypassing the terminal's int()
    # parser. The shared writer must enforce the same constraint for both hosts.
    integer = next(s for s in settings_io.SETTINGS if s.kind is settings_io.Kind.INT)
    assert settings_io.validate(integer, value) is not None
    if not math.isfinite(value):
        decimal = next(s for s in settings_io.SETTINGS if s.kind is settings_io.Kind.FLOAT)
        assert settings_io.validate(decimal, value) is not None


def test_enum_values_do_not_accept_equal_but_different_json_types() -> None:
    tri_state = next(
        s
        for s in settings_io.SETTINGS
        if s.kind is Kind.ENUM and any(type(c.value) is bool for c in s.resolved_choices)
    )
    assert settings_io.validate(tri_state, 1) is not None
    assert settings_io.validate(tri_state, True) is None
    provider_list = next(s for s in settings_io.SETTINGS if s.kind is Kind.LIST)
    assert settings_io.validate(provider_list, [True]) is not None


def test_validation_rejects_unknown_enum_and_list_members(manager: ConfigManager) -> None:
    assert settings_io.validate(settings_io.BY_KEY["compaction.strategy"], "nope") is not None
    assert settings_io.validate(settings_io.BY_KEY["web_search.providers"], ["bing"]) is not None
    assert settings_io.validate(settings_io.BY_KEY["web_search.providers"], []) is not None


def test_openrouter_rows_round_trip(manager: ConfigManager) -> None:
    """Write path → stored value → read back, for each kind the block uses."""
    sort = settings_io.BY_KEY["providers.openrouter.sort"]
    settings_io.write_setting(manager, sort, "throughput")
    assert settings_io.read_setting(manager, sort) == "throughput"
    assert settings_io.validate(sort, "fastest") is not None

    ignore = settings_io.BY_KEY["providers.openrouter.ignore"]
    settings_io.write_setting(manager, ignore, ["groq"])
    assert settings_io.read_setting(manager, ignore) == ["groq"]
    # The host lists are an OPEN namespace (review round 1, M1): any non-empty
    # slug validates — including slugs outside any list this repo might hold
    # and regional/variant tokens the upstream docs themselves use. Only the
    # empty TOKEN is refused (a trailing or doubled comma, not a host).
    assert settings_io.validate(ignore, ["deepinfra"]) is None
    assert settings_io.validate(ignore, ["google-vertex/us-east5", "deepinfra/turbo"]) is None
    assert settings_io.coerce(ignore, "deepinfra, novita") == ["deepinfra", "novita"]
    assert settings_io.validate(ignore, ["groq", ""]) is not None
    # Unlike web_search.providers, an EMPTY routing list is "no opinion" and
    # must be writable — the resolver emits nothing for it.
    assert settings_io.validate(ignore, []) is None
    settings_io.write_setting(manager, ignore, [])
    assert settings_io.read_setting(manager, ignore) == []

    # The tri-state switches round-trip as ENUM strings (design round 1, D5):
    # "" is no opinion, "true"/"false" is the literal the wire carries.
    zdr = settings_io.BY_KEY["providers.openrouter.zdr"]
    settings_io.write_setting(manager, zdr, "true")
    assert settings_io.read_setting(manager, zdr) == "true"
    assert settings_io.validate(zdr, "bogus") is not None
    fallbacks = settings_io.BY_KEY["providers.openrouter.allow_fallbacks"]
    settings_io.write_setting(manager, fallbacks, "false")
    assert settings_io.read_setting(manager, fallbacks) == "false"


def test_openrouter_quantizations_accept_the_documented_extras() -> None:
    """The closed quantization set carries the full documented vocabulary
    (review round 1, m2): mxfp4/nvfp4/mxfp8 sit beside the classic levels."""
    setting = settings_io.BY_KEY["providers.openrouter.quantizations"]
    for member in ("int8", "fp8", "mxfp4", "nvfp4", "mxfp8", "unknown"):
        assert settings_io.validate(setting, [member]) is None, member
    assert settings_io.validate(setting, ["not-a-level"]) is not None


def test_openrouter_max_price_validation(manager: ConfigManager) -> None:
    """The JSON-object row accepts both its write shapes and rejects the rest."""
    setting = settings_io.BY_KEY["providers.openrouter.max_price"]
    assert settings_io.validate(setting, "") is None
    assert settings_io.validate(setting, '{"prompt": 1, "completion": 2}') is None
    assert settings_io.validate(setting, {"request": 0.5}) is None
    assert settings_io.validate(setting, "{not json") is not None
    assert settings_io.validate(setting, "[1, 2]") is not None
    assert settings_io.validate(setting, {"weight": 1}) is not None
    assert settings_io.validate(setting, {"prompt": -1}) is not None

    # A mapping stored via PATCH/hand-written YAML reads back as JSON text the
    # TUI editor can round-trip.
    settings_io.write_setting(manager, setting, {"prompt": 1})
    assert settings_io.read_setting(manager, setting) == '{"prompt": 1}'


def test_openrouter_defaults_mean_no_opinion() -> None:
    """Every default is the resolver's "unset" sentinel, so the shipped config
    emits NO `provider` object (sticky routing / warm cache stays in force)."""
    from local_operator.model.configure import _openrouter_provider_preferences

    defaults = {
        key.split(".")[-1]: settings_io.BY_KEY[key].default
        for key in settings_io.BY_KEY
        if key.startswith("providers.openrouter.")
    }
    assert len(defaults) == 15
    # STILL None with all 14 defaults present, including the ON-by-default
    # ``provider_affinity``. That is the point of asserting it here: that key is
    # a HARNESS switch read by ``SessionStreamFn._affinity_enabled``, and it is
    # deliberately NOT read by this resolver — so turning it on must not make
    # the shipped config start emitting a ``provider`` object. The pin reaches
    # the wire through ``ChatRequest.provider_affinity`` instead, per request,
    # only once a host has actually served a turn.
    assert _openrouter_provider_preferences({"providers": {"openrouter": defaults}}) is None


def test_retired_settings_cannot_be_written(manager: ConfigManager) -> None:
    setting = settings_io.BY_KEY["conversation_length"]
    with pytest.raises(ValueError):
        settings_io.write_setting(manager, setting, 5)
    with pytest.raises(ValueError):
        settings_io.reset_setting(manager, setting)


def test_a_write_does_not_revert_another_managers_change(tmp_path: Path) -> None:
    """A page write must not clobber keys it never touched (round 1, B1).

    ``set_config_value`` dumps the manager's WHOLE in-memory snapshot, and the
    ``/settings`` page holds one manager for as long as it is open. Without a
    reload before the write, toggling one unrelated row wrote back a stale copy
    of the entire file — reverting the theme, the default model, everything
    another writer had changed since the page opened. Silent, and with no undo.

    Both writers here are real: ``SettingsView`` captures a manager at open,
    and ``OperatorApp._persist_theme`` constructs a fresh one per call, so this
    fires within a single session and not only across two.
    """
    page = ConfigManager(tmp_path)  # captured when /settings opened

    # Something else writes while the page sits open: /theme, /model default,
    # or another session entirely.
    other = ConfigManager(tmp_path)
    other.set_config_value("tui", {"theme": "gruvbox"})
    other.set_config_value("model_name", "claude-opus-4")
    retry = dict(other.get_config_value("retry", {}) or {})
    retry["maxRetries"] = 42
    other.set_config_value("retry", retry)

    # The user toggles one unrelated row on the still-open page.
    settings_io.write_setting(page, settings_io.BY_KEY["display.shimmer"], False)

    disk = ConfigManager(tmp_path)
    assert disk.get_config_value("tui", {}) == {"theme": "gruvbox"}
    assert disk.get_config_value("model_name", None) == "claude-opus-4"
    assert (disk.get_config_value("retry", {}) or {})["maxRetries"] == 42
    # ...and the toggle itself still landed.
    assert disk.get_config_value("display.shimmer", None) is False
    # The page's own manager now agrees with the file, so the next repaint
    # shows what is really there rather than the snapshot it opened with.
    assert settings_io.read_setting(page, settings_io.BY_KEY["model_name"]) == "claude-opus-4"


def test_a_reset_does_not_revert_another_managers_change(tmp_path: Path) -> None:
    """The delete path carries the same staleness trap as the write path."""
    page = ConfigManager(tmp_path)
    page.set_config_value("model_name", "claude-opus-5")

    other = ConfigManager(tmp_path)
    other.set_config_value("tui", {"theme": "gruvbox"})

    settings_io.reset_setting(page, settings_io.BY_KEY["model_name"])

    disk = ConfigManager(tmp_path)
    assert disk.get_config_value("tui", {}) == {"theme": "gruvbox"}
    assert not disk.get_config_value("model_name", "")


def test_editing_one_chain_preserves_effort_in_the_others(manager: ConfigManager) -> None:
    """Structured hops keep their ``effort`` when another chain is edited.

    Round 1, B2. The page rewrites EVERY chain on any edit, and un-labelling a
    display string back to a bare selector silently dropped ``effort`` from
    every structured hop in every untouched chain. ``failover.py`` calls that
    "the one key that makes the entry mean something different" — it is the
    "retry cheaper on failure" routing decision, not decoration.
    """
    manager.set_config_value(
        "retry",
        {
            "fallbackChains": {
                "primary": [
                    {"provider": "openai", "model": "gpt-5", "effort": "high"},
                    "anthropic/claude-opus-5",
                ],
                "backup": ["anthropic/claude-opus-5"],
            }
        },
    )
    # The effort is SHOWN, so the user can see the routing decision they have.
    assert settings_io.read_chains(manager)["primary"][0] == "openai/gpt-5 (high)"

    # The user adds a hop to the unrelated 'backup' chain; the page writes all.
    chains = {key: list(hops) for key, hops in settings_io.read_chains(manager).items()}
    chains["backup"].append("openrouter/qwen/qwen3-coder")
    settings_io.write_chains(manager, chains)

    stored = ConfigManager(manager.config_dir).get_config_value("retry")["fallbackChains"]
    assert stored["primary"][0] == {"provider": "openai", "model": "gpt-5", "effort": "high"}
    assert stored["primary"][1] == "anthropic/claude-opus-5"
    assert stored["backup"] == ["anthropic/claude-opus-5", "openrouter/qwen/qwen3-coder"]

    # And the failover layer still resolves the effort it was given.
    from local_operator.providers.failover import RetrySettings

    resolved = RetrySettings.from_settings(ConfigManager(manager.config_dir).get_config().values)
    assert resolved.fallback_chains["primary"][0] == {
        "provider": "openai",
        "model": "gpt-5",
        "effort": "high",
    }


def test_retyping_a_structured_hop_replaces_it(manager: ConfigManager) -> None:
    """Editing a hop's text DOES drop its effort, and that is correct.

    The preservation in ``write_chains`` is keyed on the label, so it must not
    resurrect an effort onto a hop the user deliberately retyped: they replaced
    that hop, and the page has no field in which to have kept it.
    """
    manager.set_config_value(
        "retry",
        {
            "fallbackChains": {
                "primary": [{"provider": "openai", "model": "gpt-5", "effort": "high"}]
            }
        },
    )
    settings_io.write_chains(manager, {"primary": ["openai/gpt-5-mini"]})
    stored = ConfigManager(manager.config_dir).get_config_value("retry")["fallbackChains"]
    assert stored["primary"] == ["openai/gpt-5-mini"]


def test_coerce_parses_what_a_user_types() -> None:
    assert settings_io.coerce(settings_io.BY_KEY["retry.maxRetries"], " 7 ") == 7
    assert settings_io.coerce(settings_io.BY_KEY["display.shimmer"], "off") is False
    assert settings_io.coerce(settings_io.BY_KEY["web_search.providers"], "brave, exa") == [
        "brave",
        "exa",
    ]
    # Stable de-duplication, matching coerce_search_settings: a repeated
    # provider is a typo, not a request to weight it twice.
    assert settings_io.coerce(settings_io.BY_KEY["web_search.providers"], "exa,exa") == ["exa"]
    with pytest.raises(ValueError):
        settings_io.coerce(settings_io.BY_KEY["retry.maxRetries"], "ten")


def test_cascade_round_trips_and_survives_normalization(manager: ConfigManager) -> None:
    """A chain written here must be one ``providers/failover.py`` will accept:
    a page that stored a shape the failover layer drops would show a cascade
    that does not exist."""
    from local_operator.providers.failover import RetrySettings

    settings_io.write_chains(
        manager,
        {"default": ["anthropic/claude-opus-5", "openrouter/deepseek/deepseek-chat"]},
    )
    assert settings_io.read_chains(manager) == {
        "default": ["anthropic/claude-opus-5", "openrouter/deepseek/deepseek-chat"]
    }
    resolved = RetrySettings.from_settings(manager.get_config().values)
    assert list(resolved.fallback_chains["default"]) == [
        "anthropic/claude-opus-5",
        "openrouter/deepseek/deepseek-chat",
    ]

    # A STRUCTURED hop through the same round trip. Plain strings alone kept
    # this test green while `effort` was being stripped (round 1, B2): the
    # lossy step only exists for the mapping form.
    manager.set_config_value(
        "retry",
        {
            "fallbackChains": {
                "default": [{"provider": "anthropic", "model": "claude-opus-5", "effort": "low"}]
            }
        },
    )
    read = settings_io.read_chains(manager)
    assert read == {"default": ["anthropic/claude-opus-5 (low)"]}
    settings_io.write_chains(manager, read)
    assert settings_io.read_chains(manager) == read
    resolved = RetrySettings.from_settings(manager.get_config().values)
    assert resolved.fallback_chains["default"] == [
        {"provider": "anthropic", "model": "claude-opus-5", "effort": "low"}
    ]


def test_empty_chain_is_dropped(manager: ConfigManager) -> None:
    """``_normalize_chains`` drops it on read, so storing it would put a row in
    the file that the page shows and the failover layer does not have."""
    settings_io.write_chains(manager, {"gone": [], "kept": ["anthropic/claude-opus-5"]})
    assert set(settings_io.read_chains(manager)) == {"kept"}


def test_read_chains_survives_a_hand_broken_config(manager: ConfigManager) -> None:
    """A malformed chain must render as absent, never raise: the page that
    would let a user FIX it is the one thing that must not crash on it."""
    manager.set_config_value("retry", {"fallbackChains": "not-a-mapping"})
    assert settings_io.read_chains(manager) == {}
    manager.set_config_value("retry", "not-a-mapping")
    assert settings_io.read_chains(manager) == {}
    assert settings_io.read_setting(manager, settings_io.BY_KEY["retry.maxRetries"]) == 10


def test_validate_hop_requires_a_selector() -> None:
    assert settings_io.validate_hop("anthropic/claude-opus-5") is None
    assert settings_io.validate_hop("anthropic") is not None
    assert settings_io.validate_hop("") is not None


def test_every_key_is_unique_and_resolvable() -> None:
    keys = [setting.key for setting in settings_io.SETTINGS]
    assert len(keys) == len(set(keys)), "duplicate key in the registry"
    for key in keys:
        assert settings_io.resolve_key(key) is not None
    assert settings_io.resolve_key("nope") is None


def test_every_setting_belongs_to_a_declared_section() -> None:
    names = {section.name for section in settings_io.SECTIONS}
    for setting in settings_io.SETTINGS:
        assert setting.section in names, setting.key
    # And no section is empty, which would paint a header with nothing under it.
    for section in settings_io.SECTIONS:
        assert settings_io.settings_for(section.name), section.name


def test_enum_settings_declare_choices_including_their_default() -> None:
    """A default outside its own choice list cannot be selected back."""
    for setting in settings_io.SETTINGS:
        if setting.kind is Kind.ENUM:
            # `resolved_choices`, which is what `validate` and the page read:
            # a registry-sourced enum declares nothing in the static field.
            values = [choice.value for choice in setting.resolved_choices]
            assert values, setting.key
            assert setting.default in values, setting.key


def test_theme_is_an_enum_over_the_live_registry(manager: ConfigManager) -> None:
    """``tui.theme`` offers the registry's themes and refuses anything else.

    Round 1, m1. As free TEXT the page accepted a theme that does not exist and
    then displayed a value the app was not using — ``app.py`` catches the
    KeyError and quietly falls back to the default. Sourced from the registry
    rather than a literal list because the palettes add ~30 of them.
    """
    from local_operator.tui.theme import DEFAULT_THEME, available_themes

    setting = settings_io.BY_KEY["tui.theme"]
    assert setting.kind is Kind.ENUM
    offered = [choice.value for choice in setting.resolved_choices]
    assert offered == available_themes()
    assert len(offered) > 2, "the curated palettes are part of the value space"
    assert DEFAULT_THEME in offered

    with pytest.raises(ValueError):
        settings_io.write_setting(manager, setting, "not-a-real-theme")
    settings_io.write_setting(manager, setting, "gruvbox")
    assert settings_io.read_setting(manager, setting) == "gruvbox"

    # A user explicitly on the default is NOT reported as having changed it,
    # which is what the `default=""` drift used to claim.
    settings_io.write_setting(manager, setting, DEFAULT_THEME)
    assert settings_io.is_default(manager, setting)


def test_display_defaults_matches_the_tui_reader() -> None:
    """The page and the fast-path reader must agree on what 'unset' means."""
    from local_operator.tui import settings as tui_settings

    assert settings_io.display_defaults() == tui_settings._DEFAULT_NOTES


def test_display_dock_is_a_closed_enum_whose_default_is_the_panels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#525 case 8: the dock density key.

    Its default is the panel's own constant (the registry is the guarded
    source, the constant is the panel's fallback — they must agree), its
    value space is exactly the enum's, and a write round-trips through the
    flat-dotted reader the panel uses.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.tui.settings import settings_get, settings_reload
    from local_operator.tui.widgets.subagent_panel import DEFAULT_DOCK_DENSITY, Density

    settings_reload()
    setting = settings_io.BY_KEY["display.dock"]
    assert setting.section == "appearance"
    assert setting.kind is settings_io.Kind.ENUM
    assert setting.default == DEFAULT_DOCK_DENSITY.value == "full"
    assert [choice.value for choice in setting.choices] == [d.value for d in Density]
    assert settings_io.display_defaults()["display.dock"] == "full"

    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, setting, "summary")
    raw = yaml.safe_load((tmp_path / "config.yml").read_text())
    assert raw["values"]["display.dock"] == "summary", raw
    assert "display" not in raw["values"], "split into a nested mapping nothing reads"
    # The facade dropped the cache, so the panel's reader sees it at once.
    assert settings_get("display.dock", "full") == "summary"
    settings_reload()


def test_write_is_atomic_and_leaves_no_temp_file(tmp_path: Path) -> None:
    """``_write_config`` writes through a temp file and renames it; a stray
    ``.config.*.yml.tmp`` beside a config the user is about to hand-edit is its
    own small confusion."""
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["retry.maxRetries"], 3)
    # The persistent writer sidecar is deliberate, not an abandoned atomic
    # replacement temporary. Removing it after release would split lock domains.
    assert {path.name for path in tmp_path.iterdir()} == {"config.yml", ".config-write.lock"}


def test_write_fsyncs_the_parent_directory_after_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename is only durable once the parent directory is synced.

    Round 1, m3. Syncing the file's data (which ``_write_config`` already did,
    in the right order) guarantees the bytes; the directory entry that gives
    them the config's name is separate metadata, so a crash in between can
    still surface the old file.
    """
    import os

    real_open, real_fsync = os.open, os.fsync
    dir_fds: set[int] = set()
    synced_dirs: list[int] = []

    def spy_open(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        fd = real_open(path, flags, *args, **kwargs)
        if os.path.isdir(path):
            dir_fds.add(fd)
        return fd

    def spy_fsync(fd):  # type: ignore[no-untyped-def]
        if fd in dir_fds:
            synced_dirs.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "fsync", spy_fsync)

    ConfigManager(tmp_path).set_config_value("model_name", "claude-opus-5")

    assert synced_dirs, "the parent directory was never fsynced after os.replace"


def test_write_survives_a_filesystem_that_cannot_fsync_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused directory fsync must not fail a write that already landed."""
    import os

    real_fsync = os.fsync

    def refuse_dir_fsync(fd):  # type: ignore[no-untyped-def]
        if os.fstat(fd).st_mode & 0o040000:  # S_IFDIR
            raise OSError("directory fsync unsupported")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", refuse_dir_fsync)

    ConfigManager(tmp_path).set_config_value("model_name", "claude-opus-5")
    assert ConfigManager(tmp_path).get_config_value("model_name", None) == "claude-opus-5"


def test_write_preserves_a_widened_file_mode(tmp_path: Path) -> None:
    """0600 at CREATION only. A user who widened config.yml on purpose must not
    find it narrowed again by every toggle — the rule ``_load_config`` already
    states for the directory."""
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["retry.maxRetries"], 3)
    config_file = tmp_path / "config.yml"
    config_file.chmod(0o644)
    settings_io.write_setting(manager, settings_io.BY_KEY["retry.maxRetries"], 4)
    assert config_file.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize(
    "corruption",
    [
        pytest.param("\thosting: broken\n", id="tab-indented-line"),
        pytest.param("values:\n  retry:\n    maxRetries: [1, 2\n", id="truncated-file"),
        pytest.param("", id="zero-byte-file"),
        pytest.param("- a\n- b\n", id="top-level-list"),
    ],
)
@pytest.mark.parametrize("path", ["write", "reset"])
def test_an_unreadable_config_aborts_the_write_instead_of_defaulting_over_it(
    tmp_path: Path, corruption: str, path: str
) -> None:
    """A config that stopped parsing must not be REPLACED BY DEFAULTS.

    The regression this pins is data loss, and it came from the fix for B1
    (review round 2, B3). ``ConfigManager._load_config`` does not raise on a
    malformed config.yml \u2014 it moves the file aside and returns a fresh default
    config \u2014 so the reload before a write silently succeeded, the manager
    became defaults, and the write dumped those defaults over the user's file.
    The ``.bad`` backup then held only the broken edit, so the last good config
    was recoverable from nowhere.

    Asserts on the FILE'S BYTES rather than on parsed values: the property that
    matters is that nothing was written at all, and a value-level assertion
    would pass on a rewrite that happened to round-trip.
    """
    page = ConfigManager(tmp_path)  # holding a GOOD snapshot, as an open page does
    page.set_config_value("model_name", "claude-opus-4")
    page.set_config_value("retry", {"maxRetries": 42})

    # The user hand-edits config.yml in another window and breaks it.
    config_file = tmp_path / "config.yml"
    config_file.write_text(corruption)
    before = config_file.read_bytes()

    setting = settings_io.BY_KEY["display.shimmer"]
    with pytest.raises(settings_io.ConfigUnreadableError):
        if path == "write":
            settings_io.write_setting(page, setting, True)
        else:
            settings_io.reset_setting(page, setting)

    assert config_file.read_bytes() == before, "the broken file was overwritten"
    # And nothing was moved aside, so the user still has the file to repair.
    assert not list(tmp_path.glob("config.yml.bad*"))


def test_a_non_utf8_config_is_refused_as_unreadable_not_as_a_bad_value(
    tmp_path: Path,
) -> None:
    """Review round 3, n2 \u2014 a codec error must reach the unreadable-config slot.

    ``UnicodeDecodeError`` is a ``ValueError`` subclass, so left uncaught it was
    caught by the page's ``except ValueError`` one branch BEFORE the
    ``ConfigUnreadableError`` handler \u2014 and the user saw "'utf-8' codec can't
    decode byte 0xff in position 0" sitting where "the value you typed is
    wrong" goes, on a row whose value was perfectly fine. Reachable from a
    Windows editor or a PowerShell redirect writing UTF-16.

    The bytes were already safe on this path; it is the message that pointed at
    the wrong thing, so the type is what this pins.
    """
    page = ConfigManager(tmp_path)
    page.set_config_value("model_name", "claude-opus-4")
    config_file = tmp_path / "config.yml"
    config_file.write_bytes("values:\n  hosting: anthropic\n".encode("utf-16"))
    before = config_file.read_bytes()

    with pytest.raises(settings_io.ConfigUnreadableError):
        settings_io.write_setting(page, settings_io.BY_KEY["display.shimmer"], True)

    assert config_file.read_bytes() == before, "the non-UTF-8 file was overwritten"
    assert not list(tmp_path.glob("config.yml.bad*"))


def test_a_missing_config_is_not_treated_as_unreadable(tmp_path: Path) -> None:
    """A first run has no file and no prior config to destroy, so it writes."""
    manager = ConfigManager(tmp_path)
    (tmp_path / "config.yml").unlink(missing_ok=True)
    settings_io.write_setting(manager, settings_io.BY_KEY["retry.maxRetries"], 7)
    assert ConfigManager(tmp_path).get_config_value("retry", {})["maxRetries"] == 7


def test_a_concurrent_chain_add_survives_a_page_write(tmp_path: Path) -> None:
    """``write_chains`` merges the caller's own edit rather than replacing all.

    Review round 2, M2. The page builds its chain list from an earlier
    ``read_chains`` and edits one hop in it. Replacing ``retry.fallbackChains``
    wholesale then deleted a chain another session had added in the meantime \u2014
    reloading first read the fresh state and immediately discarded it.
    """
    page = ConfigManager(tmp_path)
    settings_io.write_chains(page, {"primary": ["openai/gpt-5"]})
    base = settings_io.read_chains(page)
    working = {key: list(hops) for key, hops in base.items()}

    other = ConfigManager(tmp_path)
    other_chains = {key: list(hops) for key, hops in settings_io.read_chains(other).items()}
    other_chains["newchain"] = ["anthropic/claude-opus-5"]
    settings_io.write_chains(other, other_chains)

    # The page adds a hop to ITS chain and saves.
    working["primary"].append("groq/llama-3")
    settings_io.write_chains(page, working, base=base)

    stored = settings_io.read_chains(ConfigManager(tmp_path))
    assert "newchain" in stored, "the concurrent chain was deleted"
    assert stored["primary"] == ["openai/gpt-5", "groq/llama-3"], "our own edit was lost"


def test_a_concurrent_effort_edit_is_not_flattened_by_a_page_write(tmp_path: Path) -> None:
    """The sharper half of M2: a stale label missed the lookup and dropped effort.

    The page's label for an untouched hop (``anthropic/claude (low)``) no longer
    matched the freshly-reloaded entry once another session changed its effort,
    so the originals lookup missed and the hop was rewritten as a BARE SELECTOR
    \u2014 losing both the concurrent edit and the effort itself.
    """
    page = ConfigManager(tmp_path)
    page.set_config_value(
        "retry",
        {
            "fallbackChains": {
                "primary": [{"provider": "openai", "model": "gpt-5", "effort": "high"}],
                "backup": [{"provider": "anthropic", "model": "claude", "effort": "low"}],
            }
        },
    )
    page = ConfigManager(tmp_path)
    base = settings_io.read_chains(page)
    working = {key: list(hops) for key, hops in base.items()}

    other = ConfigManager(tmp_path)
    other.set_config_value(
        "retry",
        {
            "fallbackChains": {
                "primary": [{"provider": "openai", "model": "gpt-5", "effort": "high"}],
                "backup": [{"provider": "anthropic", "model": "claude", "effort": "minimal"}],
            }
        },
    )

    # The page edits only `primary`.
    working["primary"].append("groq/llama-3")
    settings_io.write_chains(page, working, base=base)

    stored = ConfigManager(tmp_path).get_config_value("retry")["fallbackChains"]
    assert stored["backup"] == [
        {"provider": "anthropic", "model": "claude", "effort": "minimal"}
    ], "the untouched chain was flattened to a bare selector"
    assert stored["primary"][0] == {"provider": "openai", "model": "gpt-5", "effort": "high"}


def test_a_page_delete_still_removes_the_chain_it_deleted(tmp_path: Path) -> None:
    """The merge must not resurrect a chain the caller deliberately deleted."""
    page = ConfigManager(tmp_path)
    settings_io.write_chains(page, {"keep": ["openai/gpt-5"], "drop": ["anthropic/claude"]})
    base = settings_io.read_chains(page)
    working = {key: list(hops) for key, hops in base.items()}
    del working["drop"]
    settings_io.write_chains(page, working, base=base)
    assert sorted(settings_io.read_chains(ConfigManager(tmp_path))) == ["keep"]


def test_a_hop_typed_in_the_displayed_format_is_refused_rather_than_narrowed(
    manager: ConfigManager,
) -> None:
    """n1: the page shows ``openai/gpt-5 (high)``, so copying it must not
    silently store a hop without its effort."""
    assert settings_io.validate_hop("anthropic/claude (low)") is not None
    assert settings_io.validate_hop("anthropic/claude") is None


def test_an_unresolvable_choice_list_says_so_rather_than_offering_nothing() -> None:
    """m4: an empty value space is a broken host, not a rejected value."""
    setting = settings_io.Setting(
        key="scratch.enum",
        path=("scratch",),
        section="Appearance",
        label="Scratch",
        kind=settings_io.Kind.ENUM,
        default="dark",
        help="",
        choices_source=lambda: (),
    )
    problem = settings_io.validate(setting, "dark")
    assert problem is not None
    assert "could not be read" in problem
    assert not problem.endswith(": ")


@pytest.mark.parametrize(
    "raw,expected",
    [("false", False), ("no", False), ("banana", False), ("yes", True), (1, True), ([], False)],
)
def test_bool_settings_read_strictly(tmp_path: Path, raw: object, expected: bool) -> None:
    """``read_setting`` on a BOOL goes through ``strict_bool`` (R2-4), so the
    page cannot paint ``on`` for a value the consumer reads as off."""
    manager = ConfigManager(tmp_path)
    manager.update_config({"session": {"cleanup": {"enabled": raw}}})
    setting = settings_io.BY_KEY["session.cleanup.enabled"]
    assert settings_io.read_setting(ConfigManager(tmp_path), setting) is expected


def test_the_write_boundary_refuses_a_key_another_hotkey_already_holds(tmp_path) -> None:
    """`lop config edit` and `PATCH /v1/settings` have no UI that could warn.

    The group check therefore lives at the write boundary every writer funnels
    through, not in the page. Before review round 1's M2 fix both writes
    succeeded and one action became unreachable.
    """
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["keymap.new_session"], "ctrl+y")

    with pytest.raises(ValueError, match="already uses ctrl\\+y"):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.resume"], "ctrl+y")

    # And through the ALTERNATES form, which is the shape `lop config edit`
    # reaches for a second key (design §H.1) and which bypassed the guard
    # entirely while it compared whole strings (review round 2, M4).
    with pytest.raises(ValueError, match="already uses ctrl\\+y"):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.resume"], "f5,ctrl+y")

    # A free key still stores, and re-writing a row's own key is not a clash.
    settings_io.write_setting(manager, settings_io.BY_KEY["keymap.resume"], "f5")


def test_the_write_boundary_covers_every_newly_exposed_app_row(tmp_path) -> None:
    """The rows this slice exposes are ordinary rows at the write boundary.

    A newly exposed id that skipped the group check would let `lop config
    edit keymap.aside ctrl+t` take the todo panel's shipped key with no
    refusal anywhere — the exact silent disable §C.4 exists to prevent, now
    with twelve more rows that can be the victim.
    """
    manager = ConfigManager(tmp_path)
    with pytest.raises(ValueError, match="already uses ctrl\\+t"):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.aside"], "ctrl+t")
    with pytest.raises(ValueError, match="already uses ctrl\\+p"):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.fork_aside"], "ctrl+p")
    # The default of a NEW row is itself refused for an older row, because the
    # defaults are live whether or not any value was written.
    with pytest.raises(ValueError, match="already uses f9"):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.resume"], "f9")
    # A non-clearable app row cannot be cleared: `none` is not a terminal key.
    with pytest.raises(ValueError):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.command_palette"], "none")
    settings_io.write_setting(manager, settings_io.BY_KEY["keymap.resume"], "f5")
    assert settings_io.read_setting(manager, settings_io.BY_KEY["keymap.resume"]) == "f5"


@pytest.mark.parametrize(
    ("existing", "candidate"),
    [
        ("f5,ctrl+y", "ctrl+y"),
        ("ctrl+y", "f5,ctrl+y"),
        ("ctrl+y", "ctrl+y,ctrl+y"),
        ("f5,ctrl+y", "ctrl+t,ctrl+y"),
    ],
)
def test_write_boundary_refuses_every_alternate_overlap(tmp_path, existing, candidate):
    """All documented alternate forms must reach the same refusal boundary."""
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["keymap.new_session"], existing)
    with pytest.raises(ValueError, match=r"already uses ctrl\+y"):
        settings_io.write_setting(manager, settings_io.BY_KEY["keymap.resume"], candidate)
    assert settings_io.read_setting(manager, settings_io.BY_KEY["keymap.resume"]) == "ctrl+s"


class TestTheModelEffortRow:
    """The ``model_effort`` row: the birth-default reasoning level for new sessions.

    Registered rather than read-only because ``/settings`` is where a user
    discovers what is configurable and ``lop config edit`` resolves names out of
    the same registry (AGENTS.md, "Adding a configuration key"). Its value space
    is the shared FIXED vocabulary rather than anything model-derived — a paint
    must not resolve a model, and the CLI must work with no model configured —
    and an unsupported rung is exactly what the clamp at session build is for,
    not a reason to hide rungs.
    """

    def test_the_row_is_a_fixed_vocabulary_enum(self) -> None:
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        assert setting.kind is Kind.ENUM
        assert setting.path == ("model_effort",)
        assert setting.section == "model"
        assert setting.default == ""
        # Deliberately NOT a `choices_source` (which would need a model) and NOT
        # `empty_unsets` ("" is a real choice here — `auto`, the model's own
        # default — rather than a deletion).
        assert setting.choices_source is None
        assert setting.empty_unsets is False
        labels = [choice.label for choice in setting.resolved_choices]
        assert labels[0] == "auto"
        assert labels[1:] == list(EFFORT_ORDER)
        assert setting.resolved_choices[0].value == ""

    def test_every_rung_carries_a_description(self) -> None:
        """The page's expanded list wants a three-argument Choice per member.

        The help dict's lookup falls back to an empty description on purpose
        (a KeyError at import would take the whole CLI down for a missing
        sentence), so the loud failure for a rung added without one belongs
        HERE."""
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        for choice in setting.resolved_choices:
            assert choice.description, choice

    def test_a_level_round_trips_through_the_facade(self, manager: ConfigManager) -> None:
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        settings_io.write_setting(manager, setting, "high")
        assert settings_io.read_setting(manager, setting) == "high"

    def test_the_empty_value_is_accepted_as_no_opinion(self, manager: ConfigManager) -> None:
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        settings_io.write_setting(manager, setting, "high")
        settings_io.write_setting(manager, setting, "")
        assert settings_io.read_setting(manager, setting) == ""

    def test_an_off_vocabulary_value_is_refused(self, manager: ConfigManager) -> None:
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        with pytest.raises(ValueError):
            settings_io.write_setting(manager, setting, "turbo")


class TestConfigEditAcceptsAnEnumLabel:
    """``lop config edit`` must accept a choice's displayed LABEL.

    It matched the typed text against the choice VALUES only, which left two
    documented words unreachable: ``model_effort auto`` (the stored ``""``) was
    rejected outright, and ``model_effort none`` — a real rung of
    ``EFFORT_ORDER`` — was converted to Python ``None`` by the generic value
    guess before ``write_setting`` ever saw it. The guard maps a label to its
    value before that guess, and only for ENUM settings.

    It lives in this file because it is really about the registry's
    LABEL→VALUE pair, which is this module's subject; the command is just the
    keyboard for it.
    """

    @pytest.mark.parametrize(
        ("typed", "stored"),
        [
            ("auto", ""),
            ("none", "none"),
            ("HIGH", "high"),
        ],
    )
    def test_a_label_is_stored_as_its_value(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        typed: str,
        stored: str,
    ) -> None:
        import argparse

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        code = config_edit_command(argparse.Namespace(key="model_effort", value=typed))
        assert code == 0, capsys.readouterr()
        assert ConfigManager(tmp_path).get_config_value("model_effort") == stored


class TestConfigEditEchoesTheTypedLabel:
    """``lop config edit <enum key> <label>`` reports the word the user used.

    The receipt printed the STORED value, which for an ENUM is a wire form, not
    vocabulary: ``model_effort auto`` stores ``""``, so the confirmation read
    "Successfully updated model_effort to " — the user typed a word and the
    answer named nothing (design review D8). The same blank met every other
    member whose value is empty (the ``providers.openrouter.*`` "default" rows),
    and members whose label is not their value at all proposed a third spelling
    (``display.nerd_icons auto`` stores ``None``).
    """

    @pytest.mark.parametrize(
        ("key", "typed", "echoed"),
        [
            ("model_effort", "auto", "auto"),
            ("model_effort", "none", "none"),
            ("model_effort", "HIGH", "high"),
            ("display.nerd_icons", "auto", "auto"),
        ],
    )
    def test_the_label_is_what_comes_back(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        key: str,
        typed: str,
        echoed: str,
    ) -> None:
        import argparse

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        code = config_edit_command(argparse.Namespace(key=key, value=typed))
        out = capsys.readouterr().out
        assert code == 0, out
        assert f"Successfully updated {key} to {echoed}" in out, out

    def test_a_value_that_matched_no_label_still_echoes_what_was_stored(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The other half: a value the schema accepts WITHOUT being a label is
        echoed as stored, so nothing about the normalising path moved.

        ``display.time_format`` stores ``12h`` while its label is ``12-hour``, so
        the typed word matches no label and must fall through to the stored form
        (a label lookup that swallowed this case would print ``12-hour`` for a
        config that holds ``12h`` — the same class of lie the stored-value echo
        exists to prevent, mirrored)."""
        import argparse

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        code = config_edit_command(argparse.Namespace(key="display.time_format", value="12h"))
        out = capsys.readouterr().out
        assert code == 0, out
        assert "Successfully updated display.time_format to 12h" in out, out


class TestTheModelRowsHelpBudget:
    """The three ``model`` rows' help must survive an 80-column footer.

    The detail line for a row that is not at its default is
    ``<help> · default: —``, measured at 74 usable cells at 80 columns, and the
    ladder SHEDS the whole sentence rather than trimming it — so a help one cell
    too long disappears entirely in exactly the state (an off-default row) where
    the user is reading it. The new ``model_effort`` row shipped at 68 and was
    the only one of the three to shed (design review D4); the cells went to the
    row's own meaning instead, because the cell renders the unset value as ``—``
    and the word ``auto`` is otherwise visible only inside the expansion (D5).
    """

    @pytest.mark.parametrize("key", ["hosting", "model_name", "model_effort"])
    def test_the_help_fits_with_the_default_clause(self, key: str) -> None:
        setting = settings_io.resolve_key(key)
        assert setting is not None
        assert setting.help
        assert cell_len(f"{setting.help} · default: —") <= 74, setting.help

    def test_the_effort_help_says_what_the_resting_cell_means(self) -> None:
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        assert "Unset" in setting.help and "model's default" in setting.help, setting.help

    def test_the_effort_help_keeps_headroom_for_another_word(self) -> None:
        """D10: the first cut sat EXACTLY on the 74-cell detail budget, so one
        more word anywhere — in the help, in the ladder's ` · default: —`
        suffix — would shed the whole sentence in the state the sentence exists
        for, with no warning on the frame.

        Three cells of margin is the floor this pins: enough that a later edit
        has to notice, not so much that the sentence has to lose a word it needs.
        """
        setting = settings_io.resolve_key("model_effort")
        assert setting is not None
        # `cell_len`, like every other width in this round: the composed line
        # carries an em dash and a middot, so a character count is not a cell
        # count (review round 3, NIT-1). It measures the same today.
        assert cell_len(f"{setting.help} · default: —") <= 71, setting.help


class TestTheSubagentModelChoiceRow:
    """``subagents.model_choice``'s default, and the caller it must NOT gate.

    Two obligations of the same key. The first is the registry's ordinary one,
    already covered by ``_consumer_defaults`` and asserted here by name so a
    reader of the ROW can find the pairing: the page's default and the reader's
    fallback are the same member. The second is the boundary the key must not
    cross — it stops a delegating MODEL spending on another model, so a caller
    that cannot be shown to be a model is the operator and may name a tier.
    """

    def test_the_row_ships_the_readers_own_fallback(self) -> None:
        from local_operator.harness.subagent import (
            DEFAULT_MODEL_CHOICE,
            MODEL_CHOICE_OPERATOR,
        )

        setting = settings_io.resolve_key("subagents.model_choice")
        assert setting is not None
        assert setting.default == DEFAULT_MODEL_CHOICE == MODEL_CHOICE_OPERATOR

    def test_an_operator_side_pin_is_accepted_without_a_validation_context(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``/v1/desktop/profiles`` and the operator's own surfaces build
        ``AgentParams`` directly, with no advertised schema behind them.

        An absent context cannot be evidence of a model, so the pin is allowed —
        the same direction the vanished-tier branch takes, and the reason a role
        pinned to a tier keeps working under the shipped default. The tier has to
        be CONFIGURED for the call to be valid at all: the policy gate is what
        this asserts, and the ``model_choice`` key deliberately does not touch
        ``effort_tier_rejection``'s ordinary "no such tier" refusal.
        """
        from local_operator.tools.agent_tool import AgentParams

        config_dir = tmp_path / "config"
        config_dir.mkdir()
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
        (config_dir / "config.yml").write_text(
            "values:\n  subagents:\n    models:\n      hi: anthropic/claude-opus-5\n"
        )

        params = AgentParams(
            op="create",
            name="reviewer",
            description="Reviews a diff",
            instructions="Review it.",
            effort="hi",
        )
        assert params.effort == "hi"

    def test_the_model_choice_row_states_the_decision_and_fits_its_choices(self) -> None:
        """U1 and D1's halves, pinned as facts rather than as wording.

        U1: the help described the CAPABILITY ("Lets a delegating model swap a
        child onto a configured model tier"), so at the shipped default it read
        backwards — the resting state of the row claimed the picker was open.
        It now says what the row DECIDES, which is true at either value, and
        names the operator's own route to a pin (a role's profile), because the
        model-side pin is refused on purpose.

        D1: both choice descriptions are sized to the EXPANDED row — the only
        place they render — and the bounds below are measured on a RENDERED
        FRAME at 100 columns: 26 cells for the default's row (its ``(default)``
        marker and the expansion's own marker cost the rest) and 40 for the
        other. The pair this replaced measured 93 and 120 painted cells, so
        "role pins still apply" and "different, costlier model" — the two
        consequences the row exists to state — were clipped at every width the
        page is measured at. Bounds, not the strings: this copy is sized against
        a column, and the next person may find better words for the same cells.
        """
        setting = settings_io.resolve_key("subagents.model_choice")
        assert setting is not None
        assert "swap a child" not in setting.help
        assert "pins" in setting.help and "profile" in setting.help
        by_value = {choice.value: choice for choice in setting.choices}
        assert cell_len(by_value["operator"].description) <= 26
        assert cell_len(by_value["model"].description) <= 40
        assert "inherits" in by_value["operator"].description
        assert "costlier model" in by_value["model"].description

    def test_the_pinned_fallback_row_fits_its_copy(self) -> None:
        """Design round 1, D1/D3, pinned as facts rather than as wording;
        bounds re-derived in design review round 1 of the failover PR (D1).

        The choice descriptions render ONLY on the expanded rows, where the
        60x20 captured-frame fields are 17 and 26 cells (a clipped line spends
        its last cell on the truncation ellipsis; the pairs at 80x24 are 37/46
        and at 100x30 are 23/32). The ``(default)`` marker costs its row ~9 of
        those cells, so the row that wears it has a 17-cell description field:
        both descriptions must fit 17, whichever row carries the marker. This
        pin held when the marker sat on ``same-family``; the default flip
        moved it to ``cross-family``, and the frame showed the old 22-cell
        ``any vendor (announced)`` clipped to ``(announce…`` — so that hint is
        now the 10-cell ``any vendor``, and the shipped pair, 16 and 10 cells,
        paints WITHOUT an ellipsis at 60x20, 80x24 and 100x30 (frames). The
        pair this replaced ran to 121 and 129 characters, was clipped at every
        size, and always lost the discriminating words (which vendor the child
        may reach). The help must fit the detail line's 93 cells at 100x30
        WITHOUT losing `same-family hops only, or any vendor (announced)` —
        the clause the overlong predecessor dropped on the line that exists to
        say it; it now paints all 87 cells there (frame).
        """
        setting = settings_io.resolve_key("retry.pinnedFallback")
        assert setting is not None
        by_value = {choice.value: choice for choice in setting.choices}
        assert cell_len(by_value["same-family"].description) <= 17
        assert cell_len(by_value["cross-family"].description) <= 17
        assert "same vendor" in by_value["same-family"].description
        assert "any vendor" in by_value["cross-family"].description
        assert "same-family hops only, or any vendor (announced)" in setting.help
        assert cell_len(setting.help) <= 92

    @pytest.mark.parametrize("tier", ["lo", "med", "hi"])
    def test_the_tier_rows_name_the_billing_the_sentinel_and_what_empty_does(
        self, tier: str
    ) -> None:
        """The three facts the incident and the sentinel proved these rows need.

        The sentence here used to say "empty inherits", which is the OPPOSITE of
        what the code does: empty (and absent) REMOVE the tier, so the schema
        stops advertising it and a role pinned to it is refused at launch
        rather than quietly inheriting (#635). It also had no spelling for the
        explicit opt-in, `default`, which resolves at launch to the session's
        current model. The billing fact is the incident's own lesson: a
        deliberate tier pin read as harmless because nothing said a child on it
        RUNS, and is billed, at that model's rates. All three are pinned here
        because the sentence is one string — a later edit that trims a clause
        for width drops a fact, not a word.
        """
        setting = settings_io.resolve_key(f"subagents.models.{tier}")
        assert setting is not None
        assert "Bills at that model's rates" in setting.help
        # The explicit opt-in, named by the word the config stores.
        assert "'default': session" in setting.help
        # The correction: empty removes the tier. The false sentence this
        # replaced is asserted ABSENT so a future edit cannot restore it.
        assert "empty removes the tier" in setting.help
        assert "inherits" not in setting.help
        # ...and all three FIT beside the row's own key path at 100 columns,
        # which is the width the /settings evidence frames are captured at. The
        # detail line sheds the WHOLE help once it and the key no longer fit
        # (``settings_view``'s shed ladder), so an edit that buys words here
        # loses a fact in exactly the state the row is read in.
        #
        # 72 is the frame-derived budget, not a round number: the row is 94
        # cells, `subagents.models.hi` is 19 and the separator 3, leaving 72 for
        # the help — and 73 is precisely the width the review caught shedding
        # the key path (95 cells against 94), so a bound of 74 would admit the
        # string this assertion exists to prevent. The shipped string measures
        # 70 and was re-measured on a rendered frame at 100 columns.
        #
        # The `See subagents.model_choice` cross-reference the previous wording
        # carried is gone on purpose: three facts do not fit in 72 cells beside
        # a 26-cell pointer, and this row's own contract is what each VALUE
        # does. Its absence is not asserted (the row it named is two above and
        # still labelled "Who picks a subagent's model").
        assert cell_len(setting.help) <= 72, setting.help


# ---------------------------------------------------------------------------
# Which half of a rejection is the user's input (design round 2, D16; QA
# round 1, Q1)
# ---------------------------------------------------------------------------


def _value_rejection(value: str, advice: str) -> str:
    """The string this module's executable validator would build, verbatim."""
    return f"{value}{settings_io.REJECTION_VALUE_SEP}{advice}"


@pytest.mark.parametrize("advice", settings_io._VALUE_REJECTION_ADVICE)
def test_a_value_shaped_rejection_splits_at_its_advice(advice: str) -> None:
    """Both halves come back, whatever the VALUE looks like.

    The head is a ``shlex`` token, so it can contain spaces (a quoted path), the
    separator itself, or non-ASCII — none of which a token count or a
    first-separator ``partition`` can be trusted with. The advice is the anchor:
    it is written once, in this module, and the message ends with it.
    """
    for value in (
        "/usr/local/bin/local-operator-ui",
        "/Applications/Local Operator Canary.app/Contents/MacOS/local-operator-ui",
        "/tmp/od — d/has/the/separator/inside-it",
        "/tmp/ünïcøde/launcher",
    ):
        message = _value_rejection(value, advice)
        assert settings_io.split_value_rejection(message) == (value, advice), message
        # ...and the copy length the page's 80x24 budget is pinned to.
        assert cell_len(advice) <= 74, cell_len(advice)


def test_a_prose_notice_is_not_a_value_rejection() -> None:
    """The page keeps the HEAD of these, so recognising them matters.

    Each opens with the phrase that says what happened — the part a shed would
    remove — while carrying the same separator in the same position a value
    rejection does. "A message that uses the separator opts in" is true of the
    PRODUCER, not of the character sequence.
    """
    for message in (
        f"config.yml is unreadable, nothing was written{settings_io.REJECTION_VALUE_SEP}"
        "ValueError: values is not a mapping at line 3 column 1",
        f"could not save{settings_io.REJECTION_VALUE_SEP}/tmp/c.yml has an unexpected structure "
        "that needs repairing before this page can write to it",
        f"chain needs a first hop{settings_io.REJECTION_VALUE_SEP}expected provider/model",
        "this setting is retired and cannot be changed",
        f"/usr/local/bin/nope{settings_io.REJECTION_VALUE_SEP}does not exist",
    ):
        assert settings_io.split_value_rejection(message) is None, message


def test_the_real_validator_is_what_marks_the_shape(tmp_path, monkeypatch) -> None:
    """The check the renderer relies on, driven through the producer itself.

    ``desktop.launch_command`` is the only setting whose rejection interpolates
    the user's input, and the ONLY reason the renderer may shed its head. A
    validator that stopped ending in ``ADVICE_*`` — a copy edit, a new clause —
    would silently turn the line back into the plain clip D11 removed, so the
    link is asserted here rather than assumed.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    setting = settings_io.BY_KEY["desktop.launch_command"]
    quoted = (
        '"/Applications/Local Operator Canary.app/Contents/MacOS/local-operator-ui"'
        " --open-session {session}"
    )
    problem = settings_io.validate(setting, quoted)
    assert problem is not None
    split = settings_io.split_value_rejection(problem)
    assert split is not None, problem
    value, advice = split
    # The value is the shlex-parsed first word INCLUDING the spaces the quotes
    # protected, which is exactly what a token-count predicate got wrong.
    assert value == quoted.split('"')[1], value
    assert " " in value
    assert advice == settings_io.ADVICE_NOT_FOUND, advice


class TestTheApprovalsCopyIsTrueOnBothSurfaces:
    """The one approvals string the TUI paints, and the one the desktop paints.

    ``Section.description`` has exactly ONE consumer in this repository — the
    desktop settings header (``server/routes/settings.py``) — while the TUI page
    paints the section TITLE and its scope tag, then the row and the row HELP.
    The caveat #1282 adds therefore cannot live in the description alone: in the
    production topology (``lop`` always attaches, so the gate is a runtime
    process) the row the operator edits would go on promising that a config write
    reaches every running session, which the runtime refuses on the next poll
    (design round 1, D1; agent review round 1, m1).
    """

    def test_the_help_fits_the_detail_ladder_beside_its_default_clause(self) -> None:
        """74 cells is the detail line at 80x24, and the ladder sheds WHOLE rungs.

        So the budget that decides whether this sentence is on the frame at all is
        74 minus the ``· default: ask`` suffix — the off-default state is exactly
        the one the user is in after writing this key. Measured on the head with
        the real page: the first cut (72 cells) painted nothing off-default at
        80x24, and the ladder fell through to ``default: ask  tool_approval_mode``.
        """
        setting = settings_io.resolve_key("tool_approval_mode")
        assert setting is not None
        assert cell_len(f"{setting.help} · default: {setting.default}") <= 74, setting.help

    def test_the_help_drops_the_promise_that_made_it_false(self) -> None:
        """The old help promised ``every running session … from its next call``,
        which no longer holds in the loosening direction, and it names the route
        that does loosen one."""
        setting = settings_io.resolve_key("tool_approval_mode")
        assert setting is not None
        assert "every running session" not in setting.help, setting.help
        assert "/approvals auto" in setting.help, setting.help

    def test_the_section_description_does_not_over_claim_the_command(self) -> None:
        """It must not say a loosening ALWAYS needs the command.

        In the embedded pane the page's own write IS the gate-holding process's
        write, so it is authorised and does loosen the session — pinned by
        ``tests/unit/tui/test_config_change_notice.py::
        test_the_page_says_nothing_when_its_own_write_is_authorised``. The first
        wording said "loosening a running one needs /approvals auto in it", which
        that test falsifies (agent review round 1, m1).
        """
        section = next(entry for entry in settings_io.SECTIONS if entry.name == "approvals")
        assert "tightens every running session" in section.description, section.description
        assert "that session's own process" in section.description, section.description


class TestTheResidencyKeysStateTheirOwnCaveats:
    """Review round 1, F6 and QA round 1, Q-5: the two warm-runtime keys.

    Both are ``Scope.LIVE``, and the qualification a user needs is that LIVE is a
    statement about the KEY, not a promise that an edit reaches a runtime that is
    already inside the window it drew — that runtime keeps it. A caveat living
    only in a code comment is a claim the user cannot read, so it belongs in the
    section description, and this pins it there (and out of the per-key comment,
    which contradicted itself on exactly this point).

    Q-5 rides along because it is the same class of correction: the cap is
    enforced over the runtime's OWN config root, so "machine-wide" was a promise
    the code does not make — two installs on one host hold a cap each.
    """

    def test_the_section_says_an_edit_lands_at_the_next_window(self) -> None:
        section = next(entry for entry in settings_io.SECTIONS if entry.name == "runtime")
        assert "next draws its window" in section.description, section.description

    def test_the_cap_names_its_scope_and_not_the_machine(self) -> None:
        setting = settings_io.resolve_key("runtime.keep_alive_max")
        assert setting is not None
        assert "this install" in setting.help, setting.help
        assert "Machine-wide" not in setting.help, setting.help

    def test_the_window_help_still_names_the_off_switch(self) -> None:
        setting = settings_io.resolve_key("runtime.keep_alive_seconds")
        assert setting is not None
        assert "keeps nothing warm" in setting.help, setting.help


class TestConfigEditQualifiesALoosening:
    """``lop config edit tool_approval_mode auto`` must not read as "ungated now".

    Since #1282 a ``config.yml`` write can only TIGHTEN a session that is already
    running, and this command's process holds no gate at all, so the unqualified
    "Successfully updated …" line was the only account of a change that reaches
    no live agent (UX round 1, U4).
    """

    def test_the_loosening_receipt_names_the_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import argparse

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        code = config_edit_command(argparse.Namespace(key="tool_approval_mode", value="auto"))
        out = capsys.readouterr().out
        assert code == 0, out
        assert "Successfully updated tool_approval_mode to auto" in out, out
        assert "Running sessions are unchanged" in out, out
        assert "/approvals auto in each session" in out, out

    def test_a_tightening_receipt_carries_no_such_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A tightening really does reach every running session — the safe
        direction — so the same warning there would be a false alarm."""
        import argparse

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        ConfigManager(tmp_path).set_config_value("tool_approval_mode", "auto")
        code = config_edit_command(argparse.Namespace(key="tool_approval_mode", value="ask"))
        out = capsys.readouterr().out
        assert code == 0, out
        # PR #4435 intentionally revised the reviewed English display label
        # (also pinned in wire_settings_en_golden.json), not the machine token.
        # Keep the golden's full slot guard; only those reviewed copy values move.
        assert "Successfully updated tool_approval_mode to Ask" in out, out
        assert ConfigManager(tmp_path).get_config_value("tool_approval_mode") == "ask"
        assert "Running sessions are unchanged" not in out, out


@pytest.mark.parametrize(
    ("key", "default", "valid", "invalid"),
    [
        ("network.max_handshakes_per_source", 3, (1, 1024), (0, 1025, 1.5)),
        ("network.first_byte_timeout_s", 2.0, (0.0, 60.0), (-0.1, 60.1, math.inf)),
    ],
)
def test_network_preauth_settings_keep_their_write_bounds(
    manager: ConfigManager,
    key: str,
    default: int | float,
    valid: tuple[int | float, ...],
    invalid: tuple[int | float, ...],
) -> None:
    row = settings_io.BY_KEY[key]
    assert settings_io.read_setting(manager, row) == default
    for value in valid:
        settings_io.write_setting(manager, row, value, notify=False)
        manager.reload()
        assert settings_io.read_setting(manager, row) == value
    for value in invalid:
        with pytest.raises(ValueError):
            settings_io.write_setting(manager, row, value, notify=False)
        manager.reload()
        assert settings_io.read_setting(manager, row) == valid[-1]


class TestRegistryLocaleResolution:
    """Carried settings follow the live locale; English-only children do not."""

    @pytest.fixture(autouse=True)
    def _restore_english(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        # Some cases pin the active locale directly to exercise missing-catalogue
        # fallback; a no-op public move would otherwise leave the next test in es.
        monkeypatch.setattr(text, "_active_locale", "en")
        yield
        monkeypatch.undo()
        # Direct locale pins bypass set_active_locale's refresh, and a public
        # switch in a test can make the restored value a no-op. Restore both.
        settings_io._refresh_registry_copy()

    def test_a_locale_move_rematerialises_frozen_rows_in_place(self) -> None:
        section = next(section for section in settings_io.SECTIONS if section.name == "model")
        setting = settings_io.BY_KEY["hosting"]
        by_key = settings_io.BY_KEY
        assert section.title == "Model"
        text.set_active_locale("es")
        assert section.title == "Modelo"
        assert setting.label == "Proveedor predeterminado"
        assert settings_io.BY_KEY is by_key
        assert settings_io.BY_KEY["hosting"] is setting
        text.set_active_locale("en")
        assert section.title == "Model"
        assert setting.label == "Default provider"

    def test_missing_locale_and_key_fall_back_to_english_then_code(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        root = tmp_path / "catalogues"
        (root / "es").mkdir(parents=True)
        (root / "en").mkdir()
        (root / "en" / "wire.settings.json").write_text(
            json.dumps({ws.model_title().code: "Model"}), encoding="utf-8"
        )
        monkeypatch.setattr(catalogues, "_CATALOGUES", root)
        monkeypatch.setattr(text, "_active_locale", "es")
        assert settings_io._t(ws.model_title()) == "Model"
        (root / "en" / "wire.settings.json").unlink()
        # Both layers: the file cache outlives the merged map by design.
        settings_io._namespace_sources.cache_clear()
        settings_io._sources.cache_clear()
        assert settings_io._t(ws.model_title()) == ws.model_title().code

    def test_child_namespaces_resolve_in_the_active_locale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The seven children are separate for hashing, not for language.

        QA round 1, Q1: pinning them to English left seven English islands on a
        Spanish page even though each child ships a Spanish catalogue. The
        namespace SPLIT is what preserves the audited `wire.settings` source
        hash, so the children follow the active locale like any other copy.
        """
        message = ap.label()
        spanish = json.loads(
            Path("local_operator/i18n/catalogues/es/wire.settings.account_policy.json").read_text(
                encoding="utf-8"
            )
        )[message.code]
        monkeypatch.setattr(text, "_active_locale", "es")
        assert settings_io._t(message) == spanish
        english = settings_io._namespace_sources(
            str(catalogues.catalogue_root()), "wire.settings.account_policy", "en"
        )[message.code]
        assert spanish != english

    def test_a_child_missing_from_the_locale_falls_back_to_english(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        message = ap.label()
        english = settings_io._catalogues.load_catalogue("en", "wire.settings.account_policy")[
            message.code
        ]
        root = tmp_path / "catalogues"
        (root / "es").mkdir(parents=True)
        (root / "en").mkdir()
        (root / "en" / "wire.settings.account_policy.json").write_text(
            json.dumps({message.code: english}), encoding="utf-8"
        )
        # Present in es for the CARRIED namespace, absent for the child: the
        # child's own key must come from English, not from its code.
        (root / "es" / "wire.settings.json").write_text(
            json.dumps({ws.model_title().code: "Modelo"}), encoding="utf-8"
        )
        monkeypatch.setattr(catalogues, "_CATALOGUES", root)
        settings_io._namespace_sources.cache_clear()
        settings_io._sources.cache_clear()
        monkeypatch.setattr(text, "_active_locale", "es")
        assert settings_io._t(message) == english
        assert settings_io._t(ws.model_title()) == "Modelo"

    def test_registry_copy_costs_one_read_per_namespace_per_locale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings_io._namespace_sources.cache_clear()
        settings_io._sources.cache_clear()
        reads: list[tuple[str, str]] = []
        real_load = settings_io._catalogues.load_catalogue

        def counted(locale: str, namespace: str) -> dict[str, str]:
            reads.append((locale, namespace))
            return real_load(locale, namespace)

        monkeypatch.setattr(settings_io._catalogues, "load_catalogue", counted)
        monkeypatch.setattr(text, "_active_locale", "es")
        settings_io._refresh_registry_copy()
        # ~800 messages, and each (locale, namespace) FILE read at most once: a
        # read-per-message would put hundreds of parses on this path.
        assert len(reads) == len(set(reads)), f"a catalogue was read twice: {reads}"
        assert len(reads) <= 2 * (1 + len(settings_io._CHILD_SETTINGS_NAMESPACES))
        assert ("es", "wire.settings") in reads
        # A repeat refresh is served entirely from the cache.
        reads.clear()
        settings_io._refresh_registry_copy()
        assert reads == [], f"a repeat refresh re-read {reads}"
        # A move to another locale reads THAT locale's files, and returning to
        # es costs nothing: children are keyed by file, so they are shared
        # rather than re-read per move (QA round 1, Q3).
        reads.clear()
        monkeypatch.setattr(text, "_active_locale", "fr")
        settings_io._refresh_registry_copy()
        assert any(locale == "fr" for locale, _ in reads)
        assert len(reads) == len(set(reads))
        reads.clear()
        monkeypatch.setattr(text, "_active_locale", "es")
        settings_io._refresh_registry_copy()
        assert reads == [], f"returning to a cached locale re-read {reads}"

    def test_a_render_failure_degrades_to_the_message_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        message = Msg("wire.settings.model.title", {})
        monkeypatch.setattr(
            settings_io,
            "_sources",
            lambda root, namespace, locale: {message.code: "{bad" if locale == "es" else "Model"},
        )
        monkeypatch.setattr(text, "_active_locale", "es")
        assert settings_io._t(message) == "Model"

        def no_english(root: str, namespace: str, locale: str) -> dict[str, str]:
            return {message.code: "{bad"} if locale == "es" else {}

        monkeypatch.setattr(settings_io, "_sources", no_english)
        assert settings_io._t(message) == message.code


def test_the_exclusion_row_round_trips_and_treats_empty_as_none(manager: ConfigManager) -> None:
    """`web_search.excluded_providers` is the opt-out list, and [] is its DEFAULT.

    The opposite of `web_search.providers`, where an empty list is refused: there
    an empty priority list would be an empty chain, here `[]` means "nothing
    excluded" -- the resting state of every existing config, which is why this
    key needs no migration.
    """
    excluded = settings_io.BY_KEY["web_search.excluded_providers"]

    assert settings_io.validate(excluded, ["exa"]) is None
    assert settings_io.validate(excluded, []) is None
    assert settings_io.validate(excluded, ["parallel", "duckduckgo"]) is None
    # An id the catalogue does not own is still a typo, not an opt-out.
    assert settings_io.validate(excluded, ["bing"]) is not None

    assert settings_io.coerce(excluded, "exa, parallel") == ["exa", "parallel"]
    assert settings_io.coerce(excluded, "exa,exa") == ["exa"]

    settings_io.write_setting(manager, excluded, ["exa", "parallel"])
    assert settings_io.read_setting(manager, excluded) == ["exa", "parallel"]

    # An ABSENT key and an empty list are the same thing to the consumer, which is
    # why this key needs no migration. `empty_unsets` is what lets a user clear the
    # row (the settings view and the server route both reset the key on an empty
    # edit) instead of being refused for choosing "none excluded".
    assert settings_io.read_setting(manager, excluded) == ["exa", "parallel"]
    settings_io.reset_setting(manager, excluded)
    assert manager.get_config_value("web_search").get("excluded_providers") is None
    assert settings_io.read_setting(manager, excluded) == []


def test_parallel_is_a_providers_member(manager: ConfigManager) -> None:
    providers = settings_io.BY_KEY["web_search.providers"]

    assert settings_io.validate(providers, ["parallel"]) is None
    assert settings_io.coerce(providers, "exa, parallel") == ["exa", "parallel"]


# ---------------------------------------------------------------------------
# Two rows whose answer is a PLATFORM question (B26 and D23).
# ---------------------------------------------------------------------------


def test_the_bash_shell_help_names_the_shell_this_os_falls_back_to() -> None:
    """``/bin/sh`` cannot exist on Windows, so that row must not promise it (B26).

    The row names a PATH, and the resolver behind it (``tools.builtin``, pinned
    to this row by ``test_bash_shell_row_shares_the_consumer_path``) ends
    somewhere different on each platform: ``/bin/sh`` on POSIX, a Git for Windows
    ``bash.exe`` on Windows, and — with neither — a refusal with an install hint
    rather than an execution in a dialect the tool does not advertise.

    THE WINDOWS SPELLING IS ALSO A WIDTH (design round 1, D1). The first cut was
    163 cells against a 74-cell detail field with no wrapping and a shed ladder
    that DROPS the sentence rather than trimming it, so it rendered as
    `…else the bash.exe` at 80 columns and `…with neit` at 120 — unreadable on
    the platform it was written for at every width the page supports. The
    clause it drops is not lost information; the test below is what pins it to
    the message that still carries it.
    """
    posix = settings_io._bash_shell_help(windows=False)
    windows = settings_io._bash_shell_help(windows=True)

    assert posix == "Interpreter for the bash tool. Empty uses bash on PATH, else /bin/sh."
    assert "/bin/sh" not in windows, "Windows has no /bin/sh to fall back to"
    assert "bash.exe" in windows

    # The row itself carries this host's spelling, and only one of them.
    assert settings_io._BASH_SHELL_HELP == settings_io._bash_shell_help(settings_io._IS_WINDOWS)
    assert settings_io.BY_KEY["bash.shell"].help == settings_io._BASH_SHELL_HELP


def test_the_bash_shell_help_fits_the_80_column_footer() -> None:
    """A cell budget, not a style preference: the field does not wrap (D1).

    ``.settings-view-detail`` is ``height: 2`` with no wrap, its shed ladder has
    no rung below "help alone", and its floor cuts the sentence mid-clause with
    a visible ``…``. So a help string that overruns is not merely ugly — the
    half that says what a blank field does is what disappears, and it disappears
    silently on a frame a reviewer of the string cannot see.

    Pinned at the hard budget the POSIX sibling is already written against, and
    the failure this would have caught is the one that shipped: the Windows
    spelling measured 163 cells.
    """
    for windows in (False, True):
        help_text = settings_io._bash_shell_help(windows)
        assert cell_len(help_text) <= 74, f"{cell_len(help_text)} cells: {help_text!r}"


def test_the_dropped_refusal_clause_lives_in_the_tools_own_message() -> None:
    """D1's fix shortens the row; it must not DELETE what it shortened away.

    "with neither, the tool refuses and says how to install one" was the half of
    the 163-cell sentence that told a Windows user what a blank field means.
    It moved into ``WINDOWS_NO_BASH_MESSAGE`` — where the tool card gives it a
    whole row — and the two surfaces are checked together here, because a
    later edit could otherwise shorten one by dropping the claim entirely.
    """
    from local_operator.tools.builtin import WINDOWS_NO_BASH_MESSAGE

    assert "Install Git for Windows" in WINDOWS_NO_BASH_MESSAGE
    assert "no /bin/sh" in WINDOWS_NO_BASH_MESSAGE
    # And the row still names the same interpreter that message refuses over.
    assert "bash.exe" in settings_io._bash_shell_help(windows=True)


def test_a_windows_launcher_is_judged_by_what_windows_can_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``os.access(path, X_OK)`` is vacuous on Windows, so PATHEXT answers (D23).

    The check it replaced was satisfied by ANY existing file, so a ``.txt`` or a
    ``.ps1`` was accepted as a click launcher and the failure arrived later as an
    unexplained refusal to launch. What Windows itself uses is the extension
    list, plus the ``.exe`` ``CreateProcess`` appends to a name with none.
    """
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")

    assert settings_io._windows_command_is_runnable(r"C:\tools\app.exe")
    assert settings_io._windows_command_is_runnable(r"C:\tools\app.CMD")
    assert not settings_io._windows_command_is_runnable(r"C:\tools\notes.txt")
    assert not settings_io._windows_command_is_runnable(r"C:\tools\script.ps1")

    # A name with no extension runs ``<name>.exe``, and only when that exists.
    naked = tmp_path / "app"
    assert not settings_io._windows_command_is_runnable(str(naked))
    (tmp_path / "app.exe").write_text("", encoding="utf-8")
    assert settings_io._windows_command_is_runnable(str(naked))

    # PATHEXT is the user's own list, read rather than hardcoded.
    monkeypatch.setenv("PATHEXT", ".PY")
    assert settings_io._windows_command_is_runnable(r"C:\tools\tool.py")
    assert not settings_io._windows_command_is_runnable(r"C:\tools\app.exe")


class TestConfigEditStoresACascadeAsAMapping:
    """``lop config edit retry.fallbackChains '<json>'`` must store a MAPPING.

    ``config_edit_command`` guesses a typed value's type with its own
    int/float/bool/null ladder and never consults :func:`coerce`, which has no
    ``CASCADE`` arm either. A JSON object therefore falls through both as a
    plain ``str`` and is written verbatim into ``config.yml``:

        fallbackChains: '{"default":["anthropic/claude-sonnet-5"]}'

    ``validate`` cannot catch it because it has no ``CASCADE`` arm and returns
    ``None`` for the kind, so the write is accepted and the command prints
    "Successfully updated". Every reader of the cascade
    (``providers.failover.resolve_chain``, ``read_chains``) requires a
    ``Mapping`` and silently treats a string as no cascade at all, so the
    failover the user just configured never runs. The receipt says it worked;
    nothing else does.

    Observed on 0.54.13 and still on 0.62.12.
    """

    CHAIN = '{"default":["anthropic/claude-haiku-4-5-20251001"]}'

    def test_the_stored_value_is_a_mapping(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import argparse

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        code = config_edit_command(argparse.Namespace(key="retry.fallbackChains", value=self.CHAIN))
        assert code == 0, capsys.readouterr()

        stored = ConfigManager(tmp_path).get_config_value("retry")["fallbackChains"]
        assert isinstance(stored, Mapping), f"stored as {type(stored).__name__}: {stored!r}"
        assert stored == {"default": ["anthropic/claude-haiku-4-5-20251001"]}

    def test_the_stored_cascade_resolves_for_the_failover_layer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The point of the write: the cascade the user configured is LIVE.

        Asserted through the failover layer's own resolver rather than by
        re-reading the file, because "is a dict" is not the contract the user
        cares about — "a quota failure now has somewhere to go" is.
        """
        import argparse

        from local_operator.cli import config_edit_command
        from local_operator.providers.failover import (
            RetrySettings,
            expand_fallback_candidates,
            resolve_chain,
        )

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        assert (
            config_edit_command(argparse.Namespace(key="retry.fallbackChains", value=self.CHAIN))
            == 0
        ), capsys.readouterr()

        raw = ConfigManager(tmp_path).get_config_value("retry")["fallbackChains"]
        # Through ``RetrySettings.from_settings`` rather than handing ``raw``
        # straight to ``resolve_chain``: no production caller reads the config
        # mapping directly, and ``_normalize_chains`` in between is where a
        # hop that survived validation but cannot become a route is silently
        # dropped. Asserting past it is what makes "the failover now has
        # somewhere to go" an end-to-end claim.
        chains = RetrySettings.from_settings({"retry": {"fallbackChains": raw}}).fallback_chains
        selector = "anthropic/claude-opus-5"
        chain = resolve_chain(selector, chains)
        assert chain is not None, "no chain resolved for the configured selector"
        assert expand_fallback_candidates(selector, chain) == [
            "anthropic/claude-haiku-4-5-20251001"
        ]

    def test_a_malformed_cascade_is_refused_rather_than_stored(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Refusing beats storing a shape every reader will ignore.

        The failure this guards is the one above wearing a different hat: a
        value the cascade cannot use must not be written and then reported as
        a success, whether it arrived as bare text or as JSON of the wrong
        shape.

        Run against a config that ALREADY holds a working cascade, because
        the exit code is only half the contract the name promises. On an empty
        store "refused" and "stored nothing" are indistinguishable, and the
        case that costs a user something is the one where a fat-fingered edit
        lands on a cascade they were relying on.
        """
        import argparse
        import json as _json

        from local_operator.cli import config_edit_command

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        good = {"default": ["anthropic/claude-haiku-4-5-20251001"]}
        assert (
            config_edit_command(
                argparse.Namespace(key="retry.fallbackChains", value=_json.dumps(good))
            )
            == 0
        ), capsys.readouterr()

        for bad in (
            "not json at all",
            '["a","b"]',
            '{"default":"not-a-list"}',
            # Parses, is a mapping, and every hop is a non-empty string — but
            # `gpt-4o` names no provider, so `expand_fallback_targets` would
            # drop it and the cascade would route nothing. The display helper
            # `_hop_label` accepts it; `validate_hop` is what catches it.
            '{"default":["gpt-4o"]}',
            '{"default":["anthropic/claude-opus-5 (low)"]}',
            '{"":["anthropic/claude-opus-5"]}',
            # The mapping-hop shape (F8, round 2): `_hop_label` only checks
            # `provider`/`model` are non-empty strings, so this passed it,
            # was stored, and reported success — `_normalize_chain_entry`
            # then dropped it with a log warning nobody sees at the command
            # line, and `expand_fallback_targets` routed nothing.
            '{"default":[{"provider":"anthropic","model":"claude-opus-5","effort":"bogus"}]}',
        ):
            code = config_edit_command(argparse.Namespace(key="retry.fallbackChains", value=bad))
            assert code == 1, f"{bad!r} was accepted: {capsys.readouterr()}"
            stored = ConfigManager(tmp_path).get_config_value("retry")["fallbackChains"]
            assert (
                stored == good
            ), f"{bad!r} was refused but still overwrote the cascade: {stored!r}"

    def test_a_mapping_hop_with_an_unsupported_effort_is_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """F8 (round 2): the mapping-hop arm must check `effort` too.

        `_hop_label`, which gates a structured hop, only checks that
        `provider` and `model` are non-empty strings — it does not read
        `effort` at all. Before this fix, `{"provider": ..., "model": ...,
        "effort": "bogus"}` passed `validate`, was reported as stored, and
        then `_normalize_chain_entry` (the runtime's own reader) dropped it
        with a log warning nobody sees at the command line, so
        `expand_fallback_targets` resolved zero routes for it — byte-for-byte
        the defect this PR exists to close, one hop shape over from F1's
        string-array repro.

        Resolved through `RetrySettings.from_settings` and
        `expand_fallback_targets` rather than re-reading the raw config,
        matching `test_the_stored_cascade_resolves_for_the_failover_layer`
        above: the contract is "a configured hop routes somewhere", not
        merely "is a dict".
        """
        import argparse
        import json as _json

        from local_operator.cli import config_edit_command
        from local_operator.providers.failover import (
            RetrySettings,
            expand_fallback_targets,
            resolve_chain,
        )

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        bad = {"default": [{"provider": "anthropic", "model": "claude-opus-5", "effort": "bogus"}]}
        code = config_edit_command(
            argparse.Namespace(key="retry.fallbackChains", value=_json.dumps(bad))
        )
        assert code == 1, capsys.readouterr()

        raw = ConfigManager(tmp_path).get_config_value("retry")
        stored_chains = (raw or {}).get("fallbackChains") or {}
        assert not stored_chains, f"refused edit still wrote a cascade: {stored_chains!r}"
        # Even if it HAD been written, prove it resolves to nothing — the
        # silent-drop this whole setting exists to refuse.
        chains = RetrySettings.from_settings({"retry": {"fallbackChains": bad}}).fallback_chains
        selector = "openai/gpt-5"
        chain = resolve_chain(selector, chains)
        assert chain is not None, "no chain resolved for the configured selector"
        assert expand_fallback_targets(selector, chain) == []


def test_declared_endpoints_must_be_host_port_pairs() -> None:
    """The row's help promises "every entry needs its port"; ``validate`` enforces it.

    Through the SCHEMA rather than through one command, because this is the check every
    writer shares — the page, ``lop config edit`` and ``PATCH /v1/settings`` all reach
    ``validate`` before anything is stored. A declared entry is carried into every invite
    this device mints, so an entry a peer cannot dial is a lie the device tells on the
    operator's behalf (review round 1, M1).
    """
    setting = settings_io.BY_KEY["network.advertise_hosts"]

    assert settings_io.validate(setting, ["tunnel.example.com:4100"], None) is None
    assert (
        settings_io.validate(setting, ["203.0.113.7:4097", "tunnel.example.com:4100"], None) is None
    )

    for bad in (
        ["203.0.113.7"],
        ["tunnel.example.com:70000"],
        ["tunnel.example.com:"],
        ["x:0"],
        "not-a-list",
    ):
        problem = settings_io.validate(setting, bad, None)
        assert problem and "host:port" in problem, (bad, problem)


# ---------------------------------------------------------------------------
# Desktop-scope hotkeys: the facade applies the ROW's own grammar
# ---------------------------------------------------------------------------


def test_a_desktop_hotkey_row_validates_with_the_desktop_rules() -> None:
    """The facade dispatches by the row's scope.

    Judged by the app rules, the shipped default itself would be refused (it is
    not a terminal key) and an OS-reserved chord would PASS. One shared answer
    is what keeps the page, ``lop config edit`` and ``PATCH /v1/settings`` from
    disagreeing — the writers all reach ``validate`` rather than a private
    predicate.
    """
    setting = settings_io.BY_KEY["keymap.quick_send"]

    assert settings_io.validate(setting, setting.default) is None
    for bad in ("meta+space", "n", "ctrl+n,f5"):
        problem = settings_io.validate(setting, bad)
        assert problem, f"the desktop row accepted {bad!r}"
    # The app-scope rows keep the terminal rules, unchanged.
    assert settings_io.validate(settings_io.BY_KEY["keymap.new_session"], "primary+alt+shift+space")


def test_a_desktop_hotkey_write_canonicalizes_through_the_facade(
    manager: ConfigManager,
) -> None:
    """``write_setting`` normalizes in the row's grammar (a value typed as
    ``CMD+SHIFT+N`` stores as the canonical ``meta+shift+n``), and ``coerce``
    agrees with it so the CLI and the page spell the same stored value."""
    setting = settings_io.BY_KEY["keymap.quick_send"]

    assert settings_io.coerce(setting, "CMD+SHIFT+N") == "meta+shift+n"
    settings_io.write_setting(manager, setting, "CMD+SHIFT+N")
    assert settings_io.read_setting(manager, setting) == "meta+shift+n"
    # The app-scope normalization is untouched beside it.
    assert settings_io.coerce(settings_io.BY_KEY["keymap.new_session"], "CTRL+G") == "ctrl+g"


def test_a_hold_hotkey_row_validates_with_its_own_grammar() -> None:
    """The SECOND desktop grammar, through the same facade: the hold row is
    judged by the hold family's rules — not the accelerator's, which could
    never accept one of the six and would admit chords no consumer can hold.
    """
    setting = settings_io.BY_KEY["keymap.push_to_talk"]

    assert settings_io.validate(setting, setting.default) is None
    assert settings_io.validate(setting, "ctrl-left-hold") is None
    for bad in ("primary+alt+shift+space", "ctrl+n", "alt-right", "space"):
        problem = settings_io.validate(setting, bad)
        assert problem, f"the hold row accepted {bad!r}"
    # The accelerator row beside it refuses the hold family right back.
    assert settings_io.validate(settings_io.BY_KEY["keymap.quick_send"], "alt-right-hold")


def test_a_hold_hotkey_write_canonicalizes_through_the_facade(
    manager: ConfigManager,
) -> None:
    """Case-insensitive input stores the lowercase canonical token — the
    stored value is what the desktop consumer parses."""
    setting = settings_io.BY_KEY["keymap.push_to_talk"]

    assert settings_io.coerce(setting, "ALT-RIGHT-HOLD") == "alt-right-hold"
    settings_io.write_setting(manager, setting, "ALT-RIGHT-HOLD")
    assert settings_io.read_setting(manager, setting) == "alt-right-hold"


def test_the_grammar_speaks_before_the_sibling_check() -> None:
    """`primary+alt+shift+space` is both an accelerator and quick_send's default.

    Before this ordering the sibling check answered first and the hold row was
    told "pick another" — advice that is wrong there, because no accelerator
    can be stored on a hold row at all. The row's own grammar must speak
    first; a grammar-VALID value that collides still gets the sibling message
    (proved on the app rows below).
    """
    setting = settings_io.BY_KEY["keymap.push_to_talk"]
    problem = settings_io.validate(
        setting, "primary+alt+shift+space", {"keymap.quick_send": "primary+alt+shift+space"}
    )
    assert problem is not None and "hold" in problem, problem

    # A grammar-valid value that collides keeps the sibling sentence.
    problem = settings_io.validate(settings_io.BY_KEY["keymap.resume"], "ctrl+n", {})
    assert problem is not None and "already uses ctrl+n" in problem, problem


def test_a_hotkey_row_without_a_derived_scope_falls_back_to_the_app_rules() -> None:
    """An empty/unknown ``hotkey_scope`` means the APP grammar — the behaviour
    every row had before the scope axis existed — never a crash and never a
    silent desktop acceptance. A hand-built ``Setting`` or a future row shape
    meets this fallback first, so it is pinned rather than incidental."""
    setting = settings_io.Setting(
        key="keymap.unknown_row",
        path=("keymap.unknown_row",),
        section="keymap",
        label="Unknown",
        kind=Kind.HOTKEY,
        default="ctrl+g",
        help="",
        hotkey_scope="",
    )

    assert settings_io.validate(setting, "ctrl+g") is None
    assert settings_io.validate(setting, "banana") is not None
    assert settings_io.validate(setting, "primary+alt+shift+space") is not None


# -- delegated-work retention keys ------------------------------------------


@pytest.mark.parametrize("hours", [2, 48, 720])
def test_delegated_max_age_accepts_the_whole_range(manager: ConfigManager, hours: int) -> None:
    setting = settings_io.BY_KEY["session.cleanup.delegated.max_age_hours"]
    assert settings_io.validate(setting, hours) is None
    settings_io.write_setting(manager, setting, hours)
    stored = yaml.safe_load((manager.config_dir / "config.yml").read_text())["values"]
    assert stored["session"]["cleanup"]["delegated"]["max_age_hours"] == hours


@pytest.mark.parametrize("hours", [1, 0, -5, 721, 100000])
def test_delegated_max_age_refuses_out_of_range_with_the_range_sentence(
    manager: ConfigManager, hours: int
) -> None:
    setting = settings_io.BY_KEY["session.cleanup.delegated.max_age_hours"]
    message = settings_io.validate(setting, hours)
    assert message == f"max_age_hours must be between 2 and 720 (30 days); got {hours}"
    with pytest.raises(ValueError, match="between 2 and 720"):
        settings_io.write_setting(manager, setting, hours)


@pytest.mark.parametrize("raw", ["abc", "2.5", ""])
def test_delegated_max_age_text_that_is_not_a_whole_number_is_refused(raw: str) -> None:
    setting = settings_io.BY_KEY["session.cleanup.delegated.max_age_hours"]
    with pytest.raises(ValueError, match="whole number"):
        settings_io.coerce(setting, raw)


def test_delegated_max_age_refuses_a_bool_and_a_float() -> None:
    setting = settings_io.BY_KEY["session.cleanup.delegated.max_age_hours"]
    assert settings_io.validate(setting, True) == "expected a number"
    assert settings_io.validate(setting, 2.5) == "expected a whole number"


def test_delegated_rows_carry_the_contract_a_bounded_control_needs() -> None:
    """minimum/maximum/unit are the whole contract the desktop control renders."""
    hours = settings_io.BY_KEY["session.cleanup.delegated.max_age_hours"]
    assert (hours.minimum, hours.maximum, hours.unit, hours.default) == (2, 720, "hours", 24)
    assert hours.gated_by == "session.cleanup.delegated.enabled"
    switch = settings_io.BY_KEY["session.cleanup.delegated.enabled"]
    assert switch.default is True and switch.kind is Kind.BOOL
    # The two classes are separate sections; the parent keys stayed parent keys.
    assert switch.section == hours.section == "session_delegated"
    assert settings_io.BY_KEY["session.cleanup.enabled"].section == "session_cleanup"


def test_delegated_rows_round_trip_through_the_policy_reader(manager: ConfigManager) -> None:
    from local_operator.session.cleanup import DELEGATED_PATH, policy_from_config

    for key in ("session.cleanup.delegated.enabled", "session.cleanup.delegated.max_age_hours"):
        assert settings_io.BY_KEY[key].path[:3] == DELEGATED_PATH, key
    settings_io.write_setting(
        manager, settings_io.BY_KEY["session.cleanup.delegated.max_age_hours"], 96
    )
    settings_io.write_setting(
        manager, settings_io.BY_KEY["session.cleanup.delegated.enabled"], False
    )
    policy = policy_from_config(ConfigManager(manager.config_dir))
    assert (policy.delegated_enabled, policy.delegated_max_age_hours) == (False, 96)


class TestTheLapsedAskWindowRow:
    """``asks.lapsed_visible_for`` (decisions D6/D7): a four-choice dropdown."""

    def test_the_row_is_a_nested_enum_in_its_own_live_section(self) -> None:
        setting = settings_io.BY_KEY["asks.lapsed_visible_for"]
        assert setting.path == ("asks", "lapsed_visible_for")
        assert setting.kind is settings_io.Kind.ENUM
        assert setting.default == "7d"
        section = next(s for s in settings_io.SECTIONS if s.name == setting.section)
        assert section.name == "asks"
        assert section.scope is settings_io.Scope.LIVE

    def test_the_choices_are_exactly_the_readers_table(self) -> None:
        from local_operator.asks.store import LAPSED_VISIBLE_FOR_S

        setting = settings_io.BY_KEY["asks.lapsed_visible_for"]
        values = [choice.value for choice in setting.choices]
        assert values == ["at_expiry", "1h", "24h", "7d"]
        assert set(values) == set(LAPSED_VISIBLE_FOR_S)

    @pytest.mark.parametrize("value", ["at_expiry", "1h", "24h", "7d"])
    def test_every_choice_validates(self, value: str) -> None:
        assert settings_io.validate(settings_io.BY_KEY["asks.lapsed_visible_for"], value) is None

    @pytest.mark.parametrize("value", ["2h", "", "7D", 3600, None])
    def test_a_value_outside_the_dropdown_is_refused(self, value: object) -> None:
        assert (
            settings_io.validate(settings_io.BY_KEY["asks.lapsed_visible_for"], value) is not None
        )

    def test_the_help_fits_with_the_default_clause(self) -> None:
        setting = settings_io.BY_KEY["asks.lapsed_visible_for"]
        assert cell_len(f"{setting.help} · default: {setting.default}") <= 74, setting.help


class TestTheBusyDefaultRow:
    """``delivery.busy_default`` (architect D1/D2): the neutral busy-send default.

    The row was renamed outright from the TUI-only ``tui.busy_delivery``
    (nothing shipped, so no alias): a neutral path the TUI and the desktop
    app share through one config.yml, a LIVE section of its own, an ENUM
    over the engine vocabulary, and the shipped default pinned to the
    submit-time reader's constant.
    """

    def test_the_row_is_a_nested_enum_in_its_own_live_section(self) -> None:
        setting = settings_io.BY_KEY["delivery.busy_default"]
        assert setting.path == ("delivery", "busy_default")
        assert setting.kind is settings_io.Kind.ENUM
        assert setting.default == "steer"
        section = next(s for s in settings_io.SECTIONS if s.name == setting.section)
        assert section.name == "composer"
        assert section.scope is settings_io.Scope.LIVE

    def test_the_old_tui_key_is_gone_without_an_alias(self) -> None:
        assert "tui.busy_delivery" not in settings_io.BY_KEY

    def test_the_choices_are_exactly_the_engine_vocabulary(self) -> None:
        from local_operator.tui.busy_delivery import DEFAULT_BUSY_DELIVERY

        setting = settings_io.BY_KEY["delivery.busy_default"]
        values = [choice.value for choice in setting.choices]
        assert values == ["steer", "queue", "both"]
        assert setting.default == DEFAULT_BUSY_DELIVERY

    @pytest.mark.parametrize("value", ["steer", "queue", "both"])
    def test_every_choice_validates(self, value: str) -> None:
        assert settings_io.validate(settings_io.BY_KEY["delivery.busy_default"], value) is None

    @pytest.mark.parametrize("value", ["sometimes", "", "STEER", 0, None])
    def test_a_value_outside_the_dropdown_is_refused(self, value: object) -> None:
        assert settings_io.validate(settings_io.BY_KEY["delivery.busy_default"], value) is not None

    def test_the_section_holds_only_this_row(self) -> None:
        assert [s.key for s in settings_io.settings_for("composer")] == ["delivery.busy_default"]

    def test_the_row_present_advertises_the_busy_delivery_feature(self) -> None:
        """T2: the settings row and the feature key stand or fall together.

        The desktop composer sends ``delivery`` only when ``busy_delivery``
        is in ``server/features.py``'s flags, and a backend without the row
        has no default for the client to resolve. If either side is removed
        alone the client is left sending a field the gate will not open (or
        gating on a field nothing defaults), so this asserts both exist.
        """
        from local_operator.server.features import feature_flags

        assert "delivery.busy_default" in settings_io.BY_KEY
        assert "busy_delivery" in feature_flags()

    def test_an_old_body_without_delivery_hashes_as_before(self) -> None:
        """T2: an absent ``delivery`` must not change the receipt fingerprint.

        The receipt journal (``server/utils/desktop_receipts.py``) fingerprints
        the whole request body, so a same-``request_id`` retry of a body written
        before the field existed must read as the same body, not a changed one:
        ``Prompt``'s wrap-serializer drops a ``None`` delivery.

        The fingerprint here is the REAL journal's: the test drives
        ``DesktopReceipts.run`` twice — first with the parsed old body,
        then with the same body again — and requires the second to REPLAY
        the first's outcome. A changed fingerprint would raise
        ``ReceiptConflict`` on the retry instead, so any drift between
        ``Prompt.model_dump`` and the journal's hash breaks this. The
        literal digest the old body must produce is pinned too (derived
        once from the journal's canonical form).
        """
        import asyncio
        import hashlib
        import json

        from local_operator.server.routes.desktop_sessions import Prompt
        from local_operator.server.utils.desktop_receipts import DesktopReceipts

        old_body = {"text": "hello", "request_id": "00000000-0000-0000-0000-000000000001"}
        prompt = Prompt.model_validate(old_body)
        assert prompt.delivery is None
        dumped = prompt.model_dump()
        assert "delivery" not in dumped
        # Pinned literal: sha256 of json.dumps(dumped, sort_keys, separators)
        # — the journal's canonical form for this exact old body.
        pinned = hashlib.sha256(
            json.dumps(dumped, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert pinned == "caad6969613c9171da0becc65ed5cb2b8d687be4821fe2f745bd73bfe4bc6481"
        # And a body that IS an old body (no delivery key at all, as stored
        # before the field existed) is byte-identical after a round trip.
        assert Prompt.model_validate(old_body).model_dump() == dumped

        async def _replay() -> tuple[dict[str, object], dict[str, object]]:
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as root:
                journal = DesktopReceipts(Path(root))
                calls: list[str] = []

                async def _operation() -> dict[str, object]:
                    calls.append("run")
                    return {"status": "ok"}

                first = await journal.run("req-1", dumped, _operation)
                # Same id, same body (an explicit None delivery round-trips
                # to the same dumped dict asserted above): must replay, not
                # conflict and not re-run.
                second = await journal.run("req-1", dumped, _operation)
                assert first == {"status": "ok"}
                assert second == {"status": "ok", "replayed": True}
                assert calls == ["run"]
                return first, second

        asyncio.run(_replay())


class TestComposerHotkeyRawValidation:
    """Q-r2-1: a repeated modifier is refused on the RAW spelling.

    ``coerce`` and ``write_setting`` receive the raw string from the wire
    (``lop config edit`` / ``PATCH /v1/settings``); canonicalising first
    would collapse ``ctrl+ctrl+enter`` to ``ctrl+enter`` before the
    validator sees it and store a chord the operator never asked for.
    """

    def test_coerce_refuses_a_repeated_modifier(self) -> None:
        setting = settings_io.BY_KEY["keymap.send_queue"]
        with pytest.raises(ValueError, match="twice"):
            settings_io.coerce(setting, "ctrl+ctrl+enter")
        with pytest.raises(ValueError, match="twice"):
            settings_io.coerce(setting, "alt+alt+enter")

    def test_coerce_still_canonicalises_a_valid_spelling(self) -> None:
        setting = settings_io.BY_KEY["keymap.send_queue"]
        assert settings_io.coerce(setting, "ctrl+alt+b") == "alt+ctrl+b"

    def test_write_setting_refuses_a_repeated_modifier(self, manager: ConfigManager) -> None:
        setting = settings_io.BY_KEY["keymap.send_queue"]
        with pytest.raises(ValueError, match="twice"):
            settings_io.write_setting(manager, setting, "ctrl+ctrl+enter")
        # Nothing was stored: the row still reads as unbound.
        assert settings_io.read_setting(manager, setting) == ""

    def test_write_setting_stores_a_valid_spelling_canonicalised(
        self, manager: ConfigManager
    ) -> None:
        setting = settings_io.BY_KEY["keymap.send_queue"]
        settings_io.write_setting(manager, setting, "ctrl+alt+b")
        assert settings_io.read_setting(manager, setting) == "alt+ctrl+b"

    def test_validate_is_the_same_sentence_as_coerce(self) -> None:
        setting = settings_io.BY_KEY["keymap.send_queue"]
        assert settings_io.validate(setting, "ctrl+ctrl+enter", {}) is not None
        assert "twice" in (settings_io.validate(setting, "ctrl+ctrl+enter", {}) or "")


def test_transcription_cleanup_setting_is_an_enum_with_a_safe_default(
    manager: ConfigManager,
) -> None:
    setting = settings_io.BY_KEY["speech.transcription.cleanup"]

    assert setting.kind is Kind.ENUM
    assert setting.default == "auto"
    assert {choice.value for choice in setting.resolved_choices} == {
        "auto",
        "provider",
        "client",
        "off",
    }
    assert settings_io.read_setting(manager, setting) == "auto"

    settings_io.write_setting(manager, setting, "off")
    assert settings_io.read_setting(manager, setting) == "off"

    with pytest.raises(ValueError):
        settings_io.write_setting(manager, setting, "bogus")
    # The rejected write did not land.
    assert settings_io.read_setting(manager, setting) == "off"


# ---------------------------------------------------------------------------
# A reset must REMOVE the leaf, not have it copied back off disk
# ---------------------------------------------------------------------------


def test_a_reset_removes_the_leaf_it_promises_to_remove(tmp_path: Path) -> None:
    """Deep preservation is why ``_delete`` has to DECLARE its deletion.

    ``ConfigManager._write_config`` now copies every disk value the payload does
    not model straight back into the file — that is what keeps an unknown
    ``retry.fallbackChains`` alive through a writer whose dict is default-shaped.
    The same mechanism resurrects a key ``/settings`` just removed unless the
    delete names it, so ``reset_setting`` would report success and the value
    would still be there after the next read: silently, because the page's own
    manager sees the deleted state until it reloads.
    """
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["retry.maxRetries"], 4)
    settings_io.write_setting(manager, settings_io.BY_KEY["model_name"], "openai/gpt-5")

    settings_io.reset_setting(manager, settings_io.BY_KEY["retry.maxRetries"])
    settings_io.reset_setting(manager, settings_io.BY_KEY["model_name"])

    # Read the FILE, not a fresh manager's view: ``_load_config`` back-fills the
    # shipped top-level defaults, so ``model_name`` would be there either way.
    stored = yaml.safe_load((tmp_path / "config.yml").read_text(encoding="utf-8"))["values"]
    assert "maxRetries" not in stored["retry"], stored["retry"]
    # The sibling a defaults-shaped write would have taken with it is untouched.
    assert stored["retry"]["baseDelayMs"] == 500
    assert "model_name" not in stored
    assert settings_io.read_setting(manager, settings_io.BY_KEY["retry.maxRetries"]) == 10


def test_the_account_policy_reset_retires_its_legacy_aliases(tmp_path: Path) -> None:
    """``_reset_account_policy`` is a DELIBERATE deletion, so it must declare one.

    It pops the four legacy aliases and writes the ``retry`` subtree whole; under
    deep preservation an undeclared pop is copied straight back off disk and the
    reset is a no-op that reports success (review round 1, n2 — the same story as
    B1, caught here rather than in production).
    """
    manager = ConfigManager(tmp_path)
    manager.set_config_value(
        "retry",
        {
            "maxRetries": 4,
            "accountSelectionPolicy": "headroom",
            "account_selection_policy": "headroom",
            "usageAwareAccountPick": True,
            "usage_aware_account_pick": True,
        },
    )

    settings_io.reset_setting(manager, settings_io.BY_KEY["retry.accountSelectionPolicy"])

    stored = ConfigManager(tmp_path).get_config().values["retry"]
    for alias in (
        "accountSelectionPolicy",
        "account_selection_policy",
        "usageAwareAccountPick",
        "usage_aware_account_pick",
    ):
        assert alias not in stored, f"{alias} survived the reset: {stored!r}"
    assert stored["maxRetries"] == 4


def test_deleting_a_chain_actually_deletes_it(tmp_path: Path) -> None:
    """``write_chains`` removes chains; the removal has to be declared (n2).

    ``merged`` is built from what is on disk plus the caller's edits, so a chain
    that is on disk and absent from the result is one this call deleted. Without
    the declaration, preservation re-adds it and the page's delete does nothing.
    """
    manager = ConfigManager(tmp_path)
    manager.set_config_value(
        "retry",
        {"fallbackChains": {"default": ["openai/gpt-5"], "extra": ["openrouter/x"]}},
    )
    base = settings_io.read_chains(manager)
    assert set(base) == {"default", "extra"}

    settings_io.write_chains(manager, {"default": ["openai/gpt-5"]}, base=base)

    stored = ConfigManager(tmp_path).get_config_value("retry")["fallbackChains"]
    assert "extra" not in stored, stored
    assert stored["default"] == ["openai/gpt-5"]


#: Section name -> the title the page searches. A query for "hotkeys" has to
#: reach the keymap rows, and the only string carrying that word is the title.
_SECTION_TITLES = {section.name: section.title for section in settings_io.SECTIONS}


def _fold_for_search(text: str) -> str:
    """Fold a string the way the settings page folds it before matching.

    Case, then every separator run to one space, because ``tui.theme``,
    ``TUI Theme`` and ``tui theme`` are one string to a query. Comparisons
    below are on whole tokens, so ``auth`` does not "match" only because it
    sits inside ``authoring``.
    """
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split())


def _row_copy_text(setting: settings_io.Setting) -> str:
    """Every string that already reaches a query WITHOUT the synonyms.

    Three surfaces, because the page searches the PAYLOAD rather than this
    module: the row's own copy (label/help/key), its section's title (a keymap
    row is findable by "hotkeys" today) and every choice it ships - the
    projection puts each choice's label and description on the wire and the row
    detail paints them (``tui.theme`` ships "dark" and "light"). A synonym
    repeating any of these can never be the reason the row matched, which is
    the rule the hygiene test below enforces (review round 1, R2: guarding only
    label/help/key left the other two surfaces silently unenforced).
    """
    title = _SECTION_TITLES.get(setting.section, setting.section)
    choices = " ".join(
        f"{choice.label} {choice.description}" for choice in setting.resolved_choices
    )
    return _fold_for_search(f"{setting.label} {setting.help} {setting.key} {title} {choices}")


def _row_search_text(setting: settings_io.Setting) -> str:
    """Everything one row is searched by: its own copy, its section, synonyms."""
    return _fold_for_search(f"{_row_copy_text(setting)} {' '.join(setting.synonyms)}")


def test_every_synonym_is_clean_and_absent_from_the_row_it_decorates() -> None:
    """Registry-wide hygiene for ``Setting.synonyms``.

    Why a test rather than a review note: the page reports WHY a row matched,
    naming the word that hit, so a synonym repeating a word the row already
    carries can never be that reason - it is dead weight wearing a lie. That
    judgment is made over ``_row_copy_text``: label, help, key, its section's
    title AND its choice labels/descriptions, because the payload ships all of
    them and the page renders them beside the row.

    Stray case or padding is just as costly in the other direction: a synonym
    that is not lowercase-with-no-padding no longer matches the fold a query
    goes through, so it silently stops working. Both are cheap to author wrong,
    so both need a guard.
    """
    authored = [setting for setting in settings_io.SETTINGS if setting.synonyms]
    # An empty list here would make the query test below pass vacuously, which
    # is how a vocabulary gets deleted while its tests stay green.
    assert authored, "no registry row carries search synonyms"

    for setting in authored:
        own = f" {_row_copy_text(setting)} "
        assert len(set(setting.synonyms)) == len(
            setting.synonyms
        ), f"{setting.key} repeats a synonym: {setting.synonyms}"
        for synonym in setting.synonyms:
            assert synonym and synonym == synonym.strip(), (setting.key, synonym)
            assert synonym == synonym.lower(), (setting.key, synonym)
            assert (
                f" {_fold_for_search(synonym)} " not in own
            ), f"{setting.key} repeats its own words: {synonym!r}"


@pytest.mark.parametrize(
    ("query", "row_key"),
    [
        # The theme row's guard: "color"/"colors"/"palette" are NOT usable as
        # synonyms here, because its own choice descriptions already say them
        # ("classic 16 color discipline"), so the widened hygiene rule below
        # rejects them. These phrases appear nowhere in the row, its section or
        # any choice, so this case can only pass because of the vocabulary.
        ("color scheme", "tui.theme"),
        ("keyboard", "keymap.new_session"),
        ("shortcut", "keymap.push_to_talk"),
        # The singular of the section's title: `hotkeys` reaches these rows
        # through the title, `hotkey` does not under a whole-token fold, which
        # is why _HOTKEY_SYNONYMS spells it out.
        ("hotkey", "keymap.resume"),
        ("llm", "hosting"),
        ("retention", "session.cleanup.max_sessions"),
        ("tts", "speech.voice.gender"),
        ("locale", "language"),
        ("privacy", "providers.openrouter.data_collection"),
    ],
)
def test_each_authored_query_reaches_the_row_it_is_about(query: str, row_key: str) -> None:
    """The gaps the slice was authored against (issue #1492).

    Every pair here is a word that found this row in NO other way: delete the
    row's synonyms and the assertion fails, which is what makes it a guard
    rather than a description (review round 1, R1). Pinning the ROW rather than
    "some row" is the whole point - `retention` used to match only through a
    key, and the row a person typing it wants is a cleanup row.

    `theme`, `model` and `effort` were dropped in the same round: they matched
    their rows before the vocabulary existed, so they were cases that could not
    fail. `color` was dropped for a different reason - the theme row's own
    choice descriptions already carry it (see the case comment above) - so it
    documents the projection rather than the vocabulary.
    """
    reachable = {
        setting.key
        for setting in settings_io.SETTINGS
        if f" {query} " in f" {_row_search_text(setting)} "
    }
    assert row_key in reachable, f"{query!r} no longer reaches {row_key}"


def test_the_status_command_interval_bounds_match_the_runner() -> None:
    """The page's range for the interval is the range the runner clamps to.

    The registry carries literals because it stays off the TUI's import path;
    this is what turns a drift between the two into a red test.
    """
    from local_operator.tui import status_command

    row = settings_io.resolve_key("display.composer.command_interval")
    assert row is not None
    assert (row.minimum, row.maximum, row.unit) == (
        status_command.MIN_INTERVAL_S,
        status_command.MAX_INTERVAL_S,
        "seconds",
    )


def test_the_status_command_is_operator_only_on_the_agent_write_path(tmp_path) -> None:
    """The agent's ``setting`` tool cannot install a command the TUI then runs.

    A write-tier approval card does not say "this runs on a timer, forever",
    and a host with standing approval has no human in the loop at all, so the
    row is refused before any write. The interval is NOT refused: changing how
    often an operator-chosen command runs grants nothing new.
    """
    from local_operator import settings_control
    from local_operator.config import ConfigManager

    manager = ConfigManager(tmp_path)
    command = settings_io.resolve_key("display.composer.command")
    assert command is not None
    with pytest.raises(ValueError, match="operator-only"):
        settings_control.apply(manager, command, "echo hi")
    assert settings_control.read(manager, command) == ""

    interval = settings_io.resolve_key("display.composer.command_interval")
    assert interval is not None
    settings_control.apply(manager, interval, 60)
    assert settings_control.read(manager, interval) == 60


def test_the_temporary_window_is_an_int_enum_typed_text_coerces_to_the_member() -> None:
    """The four presets are stored as whole minutes; ``lop config edit ... 120``
    must store ``120`` (an int), and a value outside the presets is refused."""
    setting = settings_io.BY_KEY["session.cleanup.temporary.idle_minutes"]
    assert [choice.value for choice in setting.choices] == [15, 30, 120, 1440]
    assert settings_io.coerce(setting, "120") == 120
    assert settings_io.validate(setting, 120) is None
    assert settings_io.validate(setting, 45) is not None
    assert settings_io.validate(setting, "30") is not None


def test_runtime_memory_rows_share_the_consumer_paths(tmp_path) -> None:
    """The registry rows write exactly where the supervisor's guard reads.

    A row whose ``path`` disagreed with ``runtime_memory.RUNTIME_MEMORY_*_PATH``
    would look like a working off switch while the guard kept reading its
    default — the failure "Adding a configuration key" in AGENTS.md describes.
    Negative control: a value written through the row must change what
    ``read_settings`` returns (it would not if the paths diverged).
    """
    from local_operator.config import ConfigManager
    from local_operator.session.runtime import runtime_memory

    assert (
        settings_io.BY_KEY["session.runtime_memory.enabled"].path
        == runtime_memory.RUNTIME_MEMORY_ENABLED_PATH
    )
    assert (
        settings_io.BY_KEY["session.runtime_memory.limit_mb"].path
        == runtime_memory.RUNTIME_MEMORY_LIMIT_MB_PATH
    )
    manager = ConfigManager(tmp_path)
    assert runtime_memory.read_settings(tmp_path).enabled is True
    settings_io.write_setting(manager, settings_io.BY_KEY["session.runtime_memory.enabled"], False)
    settings_io.write_setting(manager, settings_io.BY_KEY["session.runtime_memory.limit_mb"], 2048)
    conf = runtime_memory.read_settings(tmp_path)
    assert conf.enabled is False
    assert conf.limit_mb == 2048
