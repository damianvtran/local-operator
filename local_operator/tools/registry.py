"""Tool registry — the createIf factory table for builtin tools.

The registration model is a
``name -> factory`` table where each factory returns an :class:`AgentTool` or
``None`` when the tool cannot exist in this session (the *createIf*
convention — no separate capability table). ``create_tools`` walks the table
in a stable order so the provider-visible tool list is deterministic, which
matters for prompt-cache stability (the tools array rides in the same prefix
as the system prompt).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from local_operator.code_requests.tool import build_code_requests_tool
from local_operator.harness.intent import apply_intent_schema
from local_operator.harness.types import AgentTool, ToolContext
from local_operator.network.tool import build_network_tool
from local_operator.team_bridge.tool import build_bridge_tool
from local_operator.tools import builtin
from local_operator.tools.agent_tool import build_agent_tool
from local_operator.tools.artifact_data_tool import build_artifact_data_tool
from local_operator.tools.audio_tool import (
    build_generate_sound_effect_tool,
    build_generate_voiceover_tool,
)
from local_operator.tools.eval import build_eval_tool
from local_operator.tools.guard_tool import build_guard_tool
from local_operator.tools.harness_import_tool import build_harness_import_tool
from local_operator.tools.image_tool import build_generate_image_tool
from local_operator.tools.integrations_tool import build_integrations_tool
from local_operator.tools.library_tool import build_library_tool
from local_operator.tools.lsp import build_lsp_tool
from local_operator.tools.memory_tools import build_memory_tool
from local_operator.tools.music_tool import (
    build_generate_music_tool,
    build_modify_music_tool,
    build_music_status_tool,
    build_upload_music_reference_tool,
)
from local_operator.tools.overview_tool import build_overview_tool
from local_operator.tools.profile_proposal_tool import build_profile_proposal_tool
from local_operator.tools.project_tool import (
    build_project_delete_tool,
    build_project_tool,
)
from local_operator.tools.public_copy import build_read_public_copy_tool
from local_operator.tools.secret_tool import build_secret_tool
from local_operator.tools.skill_tool import build_skill_tool
from local_operator.tools.tags_tool import build_tags_tool
from local_operator.tools.team_tool import build_team_delete_tool, build_team_tool
from local_operator.tools.video_tool import (
    build_generate_video_tool,
    build_video_status_tool,
)
from local_operator.web_fetch.tool import build_web_fetch_tool
from local_operator.web_search.read_tool import build_web_read_tool
from local_operator.web_search.tool import build_web_search_tool


def _build_places_tool(context: ToolContext) -> AgentTool | None:
    """createIf: ``places`` exists only where Radient is signed in.

    Lazy import so signed-out sessions never import the Maps broker/httpx stack
    and never pay startup time for a tool they cannot use.
    """
    from local_operator.places.tool import build_places_tool

    return build_places_tool(context)


def _build_plugins_tool(context: ToolContext) -> AgentTool | None:
    if context.plugin_setup_authority is None:
        return None
    # Do not import the tool for unsupported sessions, or the plugin catalogue,
    # account store and OAuth orchestration until a call actually needs them.
    from local_operator.tools.plugins_tool import build_plugins_tool

    return build_plugins_tool(context)


#: Factory table: tool name -> builder (createIf convention). ``wake`` takes
#: the context and returns ``None`` when no wake scheduler is attached, so a
#: session without wakes never advertises a tool that can only error; the
#: table order below is also the provider-visible tool order.
TOOL_BUILDERS: dict[str, Callable[[ToolContext], AgentTool | None]] = {
    # Takes the context: a scout's write-confined shell is described as
    # sandboxed and approved at ``read`` tier (see ``build_bash_tool``).
    "bash": lambda context: builtin.build_bash_tool(context),
    "read": lambda _context: builtin.build_read_tool(),
    "read_public_copy": lambda _context: build_read_public_copy_tool(),
    "write": lambda _context: builtin.build_write_tool(),
    "edit": lambda _context: builtin.build_edit_tool(),
    "memory": lambda _context: build_memory_tool(),
    "glob": lambda _context: builtin.build_glob_tool(),
    "grep": lambda _context: builtin.build_grep_tool(),
    "eval": lambda _context: build_eval_tool(),
    "lsp": lambda _context: build_lsp_tool(),
    "todo": lambda _context: builtin.build_todo_tool(),
    "web_search": lambda context: build_web_search_tool(context),
    "web_read": lambda context: build_web_read_tool(context),
    "web_fetch": lambda context: build_web_fetch_tool(context),
    "wake": lambda context: builtin.build_wake_tool(context),
    # createIf: proactive-class sessions with a scheduler only (rung 3 — a
    # reactive session pays no schema for a capability it cannot use).
    "patience": lambda context: builtin.build_patience_tool(context),
    "task": lambda context: builtin.build_task_tool(context),
    "wait": lambda context: builtin.build_wait_tool(context),
    "jobs": lambda context: builtin.build_jobs_tool(context),
    "hub": lambda context: builtin.build_hub_tool(context),
    # Unconditional createIf entry: peer messaging rides the registry + loopback
    # substrate every session sits on, so the tool exists in every session even
    # when no peer happens to be running right now (see build_send_tool).
    "send": lambda context: builtin.build_send_tool(context),
    "ask": lambda context: builtin.build_ask_tool(context),
    # createIf: returns None where the encrypted secret store is unreachable,
    # so a session that cannot use it pays no schema for it (design §5.2).
    "secret": lambda context: build_secret_tool(context),
    "list_variables": lambda _context: builtin.build_list_variables_tool(),
    "read_variable": lambda _context: builtin.build_read_variable_tool(),
    "browser": lambda _context: builtin.build_browser_tool(_context),
    # createIf: returns None unless the desktop app publishes a console-capable
    # host. One row, one predicate, and NO settings row for availability — the
    # tool is absent, not hidden, where the app cannot serve it (design
    # ui-console-tab §14.1/§14.2).
    "console": lambda _context: builtin.build_console_tool(_context),
    "agent": lambda context: build_agent_tool(context),
    "team": lambda context: build_team_tool(context),
    "team_delete": lambda context: build_team_delete_tool(context),
    # Unconditional entry, appended rather than inserted so the array's prefix —
    # which the prompt cache keys on — is unchanged for every existing session:
    # `lop network init` is how a first network comes into existence, so a gate
    # on "a relay is configured" would strip the tool from exactly the session
    # that has to create one (see build_network_tool).
    "network": lambda context: build_network_tool(context),
    # createIf: projects need the store beside them; both tools are absent — not
    # hidden — in a session without a registry (mirroring team/team_delete).
    # Appended at the END of both tables on purpose: appending never shifts a
    # provider-visible array prefix, which is what the prompt cache keys on.
    "project": lambda context: build_project_tool(context),
    "project_delete": lambda context: build_project_delete_tool(context),
    # Agent-usable import surface over the same core service. Read-only
    # discovery needs no store; import itself is write-tier and preview-gated.
    "harness_import": lambda context: build_harness_import_tool(context),
    # createIf: returns None without a monitor scheduler, so a session that
    # cannot arm a monitor pays no schema for it (footprint rung 3, like
    # `wake`). Appended at the end of both tables for the same cache-prefix
    # reason the two rows above are (design monitor-tool.md §19.1).
    "monitor": lambda context: builtin.build_monitor_tool(context),
    # createIf: rung 3 — only a session that can hold the delegation surface
    # builds it (`context.subagent_launcher is not None`), so a context that
    # cannot delegate pays no schema for it. A built top-level session that
    # cannot delegate still gets it and its `spawn` is refused per call by the
    # CLI guard — the accepted cost of not inventing a second gating
    # convention (design sessions-tool.md §3.3). Appended at the END of both
    # tables on purpose: appending never shifts a provider-visible array
    # prefix, which is what the prompt cache keys on.
    "sessions": lambda context: builtin.build_sessions_tool(context),
    # Unconditional: the Library is the user's OWN catalog, and a session that
    # cannot read it has no way to name what it already produced. Appended at
    # the END of both tables for the prompt-cache-prefix rule above.
    "library": lambda _context: build_library_tool(),
    # createIf: rung 3 — the agent-side settle exists only where the queued
    # engine does (`context.withdraw_ask`), so the blocking arm, headless hosts
    # and subagents pay zero schema for it (design ask-nonblocking.md §12).
    # Appended at the END of both tables for the same cache-prefix reason.
    "ask_withdraw": lambda context: builtin.build_ask_withdraw_tool(context),
    # createIf: rung 3 — present only where an image provider is reachable
    # (`imagegen.availability`: persisted rows / store rows / env; sync and
    # socket-free), so a session that cannot generate pays no schema for it
    # (design image-gen §2.4/D9). Appended at the END of both tables on
    # purpose: appending never shifts a provider-visible array prefix, which
    # is what the prompt cache keys on.
    "generate_image": lambda context: build_generate_image_tool(context),
    # createIf: rung 3 — present only where the session has a store root
    # (its own directory plus a resolvable config root), so a reduced host
    # pays no schema for a tool whose every call could only say "no store".
    # Read-only (`list`/`show`) and deferred by default (its schema is the
    # biggest part of its cost; the recommendation hook and the tracked note
    # are what keep it discoverable). Appended at the END of both tables on
    # purpose: appending never shifts a provider-visible array prefix, which
    # is what the prompt cache keys on.
    "code_requests": lambda context: build_code_requests_tool(context),
    # createIf: rung 3 — present only where the session may END A TURN QUIETLY
    # (`context.quiet_end`; absent for subagent children, one-shot hosts,
    # output-contract sessions and under LOP_NO_REPLY=0 — see
    # `Session._quiet_end_callable` and docs/design/quiet-turns.md §4).
    # Deferred (its schema is never needed to form its argumentless call, and
    # the rule is named in the system prompt). Appended at the END of both
    # tables on purpose: appending never shifts a provider-visible array
    # prefix, which is what the prompt cache keys on.
    "no_reply": lambda context: builtin.build_no_reply_tool(context),
    # createIf: rung 3 — present only where a video job can run (a persisted
    # Radient login or a FAL key, plus the session's job manager), sync and
    # socket-free like the image gate. The pair rides together: the start
    # tool and the one callable that answers a pending job after a restart.
    # TRULY at the end of both tables when they landed (round-1 review V7:
    # the pair first sat before `code_requests`/`no_reply`, which made the
    # comment false and shifted those two entries) — and wave 4 slice A's
    # `setting` appended after them, which is fine: only the NEWEST appends
    # may follow, and the pin test moves with each newest append.
    "generate_video": lambda context: build_generate_video_tool(context),
    "video_status": lambda context: build_video_status_tool(context),
    # The sanctioned AGENT write path for the settings registry (wave 4,
    # slice A): reads and writes one /settings row through
    # `settings_io.write_setting` — the same funnel every other surface uses —
    # so the user's language (and every other setting) has ONE truth. Published
    # rather than deferred: the tool exists for the moment the user asks for a
    # change, which is exactly when a model that must read a tool:// page first
    # is most likely not to reach for it (the `ask_withdraw` adoption lesson;
    # see tools/deferral.py). Appended at the END of both tables on purpose:
    # appending never shifts a provider-visible array prefix, which is what
    # the prompt cache keys on.
    "setting": lambda _context: builtin.build_setting_tool(),
    # createIf: returns None without a bridge runtime on the context (not
    # signed in, disabled, or not the designated session) — a session that
    # cannot use the bridge pays no schema for it. Appended at the END of
    # both tables on purpose: appending never shifts a provider-visible
    # array prefix, which is what the prompt cache keys on (H5d).
    "bridge": lambda context: build_bridge_tool(context),
    # createIf: rung 3 — the audio pair exists only where a credential for the
    # direction is reachable (``audiogen.availability``: persisted rows / store
    # rows / env; sync and socket-free), so a session that cannot generate
    # audio pays no schema for it. The gates DIFFER per tool: sound effects
    # have no OpenAI BYOK path (the frozen server contract), so an OpenAI-only
    # machine gets the voiceover tool and not a sound-effect tool that could
    # only fail. Appended at the END of both tables on purpose: appending
    # never shifts a provider-visible array prefix, which is what the prompt
    # cache keys on.
    "generate_voiceover": lambda context: build_generate_voiceover_tool(context),
    "generate_sound_effect": lambda context: build_generate_sound_effect_tool(context),
    # Unconditional (the tag store sits beside every config root) and appended at
    # the END of both tables on purpose: appending never shifts a provider-visible
    # array prefix, which is what the prompt cache keys on.
    "tags": lambda _context: build_tags_tool(),
    # createIf: rung 3 — present only where an ``anthropic`` OAuth grant is
    # stored (sync, socket-free probe), because the claude.ai artifact store
    # accepts nothing else and a session without one would hold a tool whose
    # every call says "log in". Appended at the END of both tables on purpose:
    # appending never shifts a provider-visible array prefix, which is what the
    # prompt cache keys on.
    "artifact_data": lambda context: build_artifact_data_tool(context),
    # createIf: rung 3 — present only where the session bound its inbox door
    # (`context.notify_inbox`; absent for delegated children, sessions the
    # operator's listings hide, one-shot hosts, output-contract sessions and
    # under LOP_NOTIFY=0 — see `Session._notify_inbox_callable` and
    # docs/design/notifications-inbox.md §3.2). Published after the live deferred
    # pilot failed discovery; the measured budget is recorded in the bench.
    # The system.md clause names when to reach for it. Appended at END on
    # purpose: appending never shifts a provider-visible array prefix, which is
    # what the prompt cache keys on.
    "notify": lambda context: builtin.build_notify_tool(context),
    # Deferred: filing receipts name the conversation decision door.
    "profile_proposal": lambda context: build_profile_proposal_tool(context),
    # Standard authoring tool, reachable in owner conversations as well as the
    # Agents configuration run. Mutations independently require host consent;
    # availability alone cannot authorize a remote or delegated account write.
    # Kept in the SAME relative order as ``DEFAULT_TOOL_NAMES`` below so both
    # tables share one tail (pinned by test_the_newest_appends_stay_last...).
    "skill": lambda context: build_skill_tool(context),
    # Appended: existing provider schema prefixes remain stable.
    "generate_music": build_generate_music_tool,
    "modify_music": build_modify_music_tool,
    "music_status": build_music_status_tool,
    # createIf: rung 3 — Radient Team Integrations provisioning (RFC §8.1). Only
    # where a person can answer (``ask_user``), the session bound its consent
    # seam (never a child) and a Radient OAuth row exists; deferred, so even
    # there it costs the inventory phrase until read. Appended at END: appending
    # never shifts a provider-visible array prefix.
    "integrations": lambda context: build_integrations_tool(context),
    # createIf: rung 3 — Radient Guard (RFC v0.9 slice L2b). Only where the
    # account is on Radient Team AND an org turned Guard on for this member
    # (``guard.surface.guard_available``: cached, zero-network); everyone else
    # pays no schema and is never told about Guard. Deferred. Appended at END:
    # appending never shifts a provider-visible array prefix.
    "guard": lambda context: build_guard_tool(context),
    # Native setup is rare and owner-only. Keep the schema deferred and append
    # to preserve the existing provider cache prefix.
    "plugins": _build_plugins_tool,
    "upload_music_reference": build_upload_music_reference_tool,
    # createIf: returns None unless Local Operator Computer publishes host.json
    # (FRESH or STALE-alive). Deferred and appended at END so existing provider
    # schema prefixes remain untouched.
    "computer": lambda context: builtin.build_computer_tool(context),
    # createIf: read-only cross-session status aggregator over local stores.
    # Deferred and appended at END so existing provider schema prefixes remain
    # untouched and sessions never pay upfront schema tokens for it.
    "overview": lambda context: build_overview_tool(context),
    # createIf-gated on Radient sign-in (``places``): deferred via DEFERRED_TOOLS.
    # Appended at the END of both tables so the provider schema prefix never shifts.
    "places": lambda context: _build_places_tool(context),
}

#: Tool set used when the session does not restrict the names. Kept explicit
#: (not ``list(TOOL_BUILDERS)``) so the default surface is a deliberate
#: decision, and hidden/discoverable tools can join the table later without
#: silently entering every session.
DEFAULT_TOOL_NAMES: list[str] = [
    "bash",
    "read",
    "read_public_copy",
    "write",
    "edit",
    "memory",
    "glob",
    "grep",
    "eval",
    "lsp",
    "todo",
    "web_search",
    "web_read",
    "web_fetch",
    "wake",
    "patience",
    "task",
    "wait",
    "jobs",
    "hub",
    "send",
    "ask",
    "secret",
    "list_variables",
    "read_variable",
    "browser",
    "console",
    "agent",
    "team",
    "team_delete",
    "network",
    "project",
    "project_delete",
    "harness_import",
    "monitor",
    "library",
    "sessions",
    "ask_withdraw",
    "generate_image",
    "code_requests",
    "no_reply",
    "generate_video",
    "video_status",
    "setting",
    "bridge",
    # The audio pair (see the table comments): createIf-gated per direction,
    # and the newest append BEFORE `tags` below — the pin test moves with the
    # newest append, so only `tags` ends both tables now.
    "generate_voiceover",
    "generate_sound_effect",
    "tags",
    # createIf-gated on a stored anthropic OAuth grant.
    "artifact_data",
    # The newest append (see the table comment above): createIf-gated on the
    # session's inbox door.
    "notify",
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
    # createIf-gated on Radient login (``places``): deferred via DEFERRED_TOOLS.
    "places",
]


_NULL_BRANCH: dict[str, Any] = {"type": "null"}


class CollapsedSchema(NamedTuple):
    """A rewritten schema plus the TOP-LEVEL property names it rewrote.

    The two travel together because they must: the loop's validator has to skip
    exactly the properties this rewrite put a top-level ``type`` on, and two
    functions computing that independently would drift. ``unchecked`` is a flat
    name set because the validator checks top-level arguments only — a property
    inside a nested ``$defs`` entry still reports its own name, which is the
    key the loop would look it up by.
    """

    parameters: dict[str, Any]
    unchecked: frozenset[str]


def collapse_optional_nulls(schema: Any) -> CollapsedSchema:
    """Rewrite pydantic's optional-field shape to the plain type it wraps.

    Every ``x: T | None = None`` field renders as
    ``{"anyOf": [<T>, {"type": "null"}], "default": null, "description": …}``.
    The null branch and the ``default: null`` restate what NOT listing the
    property in ``required`` already says — the model may leave it out — and
    the default surface carried 121 of them (123 declarations of that shape, of
    which two are REQUIRED and therefore kept). This rewrites each optional one
    to ``{<T>, "description": …}``.

    ONLY the optional, single-branch case: a REQUIRED nullable property (where
    ``null`` is a meaningful value the model must be able to send) and a
    multi-branch union are left exactly as generated.

    EVERY REWRITE IS REPORTED in :attr:`CollapsedSchema.unchecked` and the
    loop's validator SKIPS that property. ``unchecked`` holds the ROOT-level
    names only, because ``validate_tool_arguments`` reads the root
    ``properties`` and nothing else — a rewrite inside a nested ``$defs`` entry
    is never type-checked by the loop in the first place, so reporting it would
    put a name in the set that no lookup can match. That is what keeps the rewrite honest:
    an optional ``T | None`` had no top-level ``type``, so the loop checked
    nothing and the tool's own pydantic model decided — including coercers tools
    ship on purpose (``hub``'s ``to`` takes a bare id or its JSON; ``jobs``'
    ``job_id`` takes a number). Without it the collapsed ``type`` would make the
    loop enforce a type the tool would have coerced, refusing the call before
    the tool ran (review round 1, MAJOR-1). The names stay HOST-SIDE on
    ``AgentTool.optional_null_unions``: an in-schema marker rode every published
    request for a third of this feature's saving (review round 2, MAJOR-2).

    Builtins only: called from :func:`create_tools`, never on an MCP server's
    schema, which is the server's contract to state.
    """
    unchecked: set[str] = set()

    def walk(node: Any, *, root: bool = False) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        required = set(node.get("required") or ())
        for key, value in node.items():
            if key == "properties" and isinstance(value, Mapping):
                properties: dict[str, Any] = {}
                for name, prop in value.items():
                    if name in required:
                        properties[name] = walk(prop)
                        continue
                    collapsed, changed = _collapse_one(prop)
                    if changed and root:
                        unchecked.add(name)
                    properties[name] = walk(collapsed)
                out[key] = properties
            else:
                out[key] = walk(value)
        return out

    return CollapsedSchema(walk(schema, root=True), frozenset(unchecked))


def _collapse_one(prop: Any) -> tuple[Any, bool]:
    """``(property, collapsed)`` for one optional-null union; unchanged otherwise."""
    if not isinstance(prop, dict):
        return prop, False
    branches = prop.get("anyOf")
    if not isinstance(branches, list) or len(branches) != 2 or _NULL_BRANCH not in branches:
        return prop, False
    if "default" in prop and prop["default"] is not None:
        return prop, False
    kept = [branch for branch in branches if branch != _NULL_BRANCH]
    if len(kept) != 1 or not isinstance(kept[0], dict):
        return prop, False
    if set(kept[0]) & set(prop) - {"anyOf"}:
        # A key on both levels (a description inside the branch AND beside it)
        # would have to be merged by preference; not a shape pydantic emits, so
        # leave it rather than guess.
        return prop, False
    collapsed = {key: value for key, value in prop.items() if key not in ("anyOf", "default")}
    return {**kept[0], **collapsed}, True


def create_tools(
    context: ToolContext,
    enabled: Sequence[str] | None = None,
    *,
    include_intent: bool = True,
) -> list[AgentTool]:
    """Build the tool list for one session.

    ``enabled=None`` builds the default set; an explicit sequence selects from
    the table in the given order, first occurrence winning — duplicate names
    in host config must not produce duplicate provider tools. Names absent
    from the table are skipped — unknown tool names in host config must not
    crash session startup (availability resolves at creation time, never
    at dispatch time). ``include_intent=False`` omits the TUI-only ``i``
    narration property while retaining title stripping and optional-null
    collapsing.
    """
    if enabled is None:
        names: list[str] = list(DEFAULT_TOOL_NAMES)
    else:
        names = list(dict.fromkeys(enabled))
    tools: list[AgentTool] = []
    for name in names:
        builder = TOOL_BUILDERS.get(name)
        if builder is None:
            continue
        tool = builder(context)
        if tool is not None:
            # The `i` intent property is added HERE, not in each params model:
            # one choke point cannot grow holes as tools are added, and a
            # working line that narrates intent for some calls and mechanics
            # for the rest is worse than one that never tries. The transform
            # only prepends a property inside `parameters`; the tool list this
            # function returns keeps its order, which the prompt cache depends
            # on (see the module docstring).
            collapsed = collapse_optional_nulls(tool.parameters)
            # The names stay on the tool and OFF the wire: the validator reads
            # them here, and ``exclude=True`` keeps them out of every dump.
            tool.optional_null_unions = collapsed.unchecked
            tool.parameters = _without_model_docstring(
                apply_intent_schema(collapsed.parameters, include_intent=include_intent)
            )
            tools.append(tool)
    return tools


def _without_model_docstring(parameters: dict[str, Any]) -> dict[str, Any]:
    """Drop the schema's TOP-LEVEL ``description``: a params class docstring.

    Pydantic turns a params model's class docstring into the schema's top-level
    ``description``, and those docstrings are written for developers ("Parameters
    for the ``sessions`` tool (see ``_SESSIONS_TOOL_DESCRIPTION``)", the
    ``no_reply`` design note). They rode every request that published the tool:
    ~715 chars across published tools plus 693 on ``no_reply`` once activated,
    ~60M tokens/week on the 7-day ledger to 2026-11-19 (wave 2). The model's
    docs are the tool description and the FIELD descriptions, both untouched;
    the one docstring that carried a usage rule (``generate_sound_effect``'s
    "never both") moved into that tool's description, ``notify``'s "metrics as a
    markdown table" likewise. Nested ``$defs`` keep their descriptions: those
    document a field's item shape, not the class. Pinned by
    ``test_no_published_schema_carries_a_developer_docstring``.
    """
    if "description" not in parameters:
        return parameters
    return {key: value for key, value in parameters.items() if key != "description"}
