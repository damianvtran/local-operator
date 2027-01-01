"""Child-session runner for the ``task`` tool (subagent engine).

One :func:`run_subagent` call registers an AsyncJob (``type='task'``) whose
runner builds a CHILD :class:`~local_operator.session.session.Session`,
drives ONE prompt to completion, and settles the job:

- the child gets its own transcript directory under
  ``config_dir()/sessions/<hex>`` (the factory's ephemeral-session shape);
- every child AgentEvent is appended to ``job.trajectory`` serialized
  (``model_dump(mode="json")``), bounded by :data:`TRAJECTORY_CAP`, so the
  TUI can render the run on click-through;
- a THROTTLED relay re-emits child activity on the PARENT session stream as
  ``SubagentStartEvent`` / ``SubagentProgressEvent`` / ``SubagentEndEvent``
  — progress fires on tool starts/ends and assistant message ends, NEVER on
  stream deltas;
- completion is delivered ONLY as ``SubagentEndEvent``: no NoticeEvent and no
  parent-transcript write, so the front end has exactly one delivery path —
  with ONE deliberate exception, which is a state notice rather than a
  completion: a PINNED child whose route settles onto a fallback emits a
  ``NoticeEvent`` on the parent stream (see :func:`_pinned_fallback_notice`),
  because a silently substituted review is the failure the pin exists to
  prevent and it has to be loud on the surface the operator reads.

Construction reuses the session primitives directly (the way
``session_factory.create_session`` composes a Session) rather than calling
the factory: the factory needs the three legacy managers plus an argparse
namespace to resolve hosting/model/skills, none of which a child needs — the
child inherits the parent's model and a conversation-owned stream handle
(the parent's shared httpx pool serves any spec, while routing, effort,
callbacks and analytics identity are isolated per child), the parent's cwd,
the parent's approval handler, the
parent's compaction settings (a one-shot child was assumed too short to need
them, but a real review child ran 48 requests / 1.5M tokens — a delegated
task must not bypass the operator's compaction cap), the parent's lazy
internal-URL resolver, the parent's ``/goal`` (a standing constraint binds
the delegated slice too), the parent's transcript→LLM rendering, and the
parent's LIVE MCP manager (see :func:`_child_mcp_wiring`), the parent's
variable store, and the parent's approval MODE.

That last one is a decision, not an accident, and it is the one an operator
has to know about. The child is built ``yolo=False``, which reads like a
protection and is not one: the mode lives in the HANDLER, which the child
inherits, so under ``--yolo`` the parent's handler is ``auto_approve`` and
the child auto-approves too, and a ``/approvals auto`` (or a single ``a``
answer) latched anywhere in a TUI session applies to every subagent spawned
for the rest of that session. AUTO-APPROVE IS SESSION-WIDE, INCLUDING
DELEGATED WORK. It is deliberate: a delegated slice must not be able to
re-demand approval the operator has already granted, and a background job
blocking on a prompt nobody is watching is a hang, not a safety feature. All
``yolo=False`` actually buys is that the child cannot skip the gate object
the way ``Session._build_tool_context`` lets a yolo session skip it.

The child inherits a bounded directory of the parent's selected knowledge and
repository guidance, with on-demand ``read skill://`` / ``read guide://``
resolution. It does not copy the parent's full conversation. The
session-capability tools ``task``/``wait``/``jobs``/``wake`` are scoped below,
and the rule is WHO MAY DELEGATE, not how deep this child sits (operator,
2026-09-18): a subagent that is ALLOWED ``task`` must delegate with it and one
that was not given it may not create subagents at all. An allowance therefore
follows the role down the lineage rather than stopping at one level — a
``delegate: yes`` manager keeps ``task`` at any depth, so a manager's child is
a manager too, and the tree it grows is walked one page at a time by the TUI
and the desktop UI, both of which read the comms tree recursively. A
role-less child inherits its parent's allowance. What no child ever keeps is
``wake``: a child session ends after one prompt, so a wake armed there would
be silently lost. The scoping used to be implicit in the child's ToolContext
carrying no launcher; that stopped holding when ``Session.__init__`` grew
``_merge_capability_tools``, which re-derives those four from the session's
OWN context and so handed every child a ``task`` tool, so it is applied
explicitly in :func:`_build_child` now.

``hub`` is the deliberate exception to that prune, and the mechanism matters:
it is built into the inventory this module CONSTRUCTS (the child's tool
context carries the parent's ``subagent_comms``), so it is never part of what
``_merge_capability_tools`` added and the prune never sees it. A child gets
the child-shaped tool — one peer, its parent — which is how it answers a
question the parent asked and how it reports being blocked without waiting
for its final result. See :mod:`local_operator.harness.comms`.

A role's tool allowlist bounds CHANGE, not reach. An allowlisted child keeps
the read-only network tools even when its allowlist does not name them
(:func:`_with_network_floor` — a role installed under an older release carries
that release's tool list frozen into its registry row, and a research role that
cannot search the web is structurally unable to work), and it inherits the MCP
tools the parent had already enabled while being refused the ability to enable
more (:func:`_child_mcp_wiring`). Nothing in either path grants an edit, a
write or an execution the allowlist denies.

``jobs`` and ``wait`` are a SECOND, CONDITIONAL exception, on a different
principle. They observe, cancel and block on the child's OWN background jobs —
they spawn nothing (that is ``task``) and die with the child's job manager —
so they cross no boundary the prune protects. But a child can only produce a
background job while its ``bash`` retains ``background``, and the bash receipt
tells the model to poll such a job with ``jobs(op='peek')``. So the invariant
is: a child keeps ``jobs`` and ``wait`` IFF it can still background a bash
command. The prune below re-adds them exactly under that condition
(:func:`_can_background`), which is what stops a non-delegating role or
grandchild that backgrounds a long command from looping forever on ``Tool not
found: jobs`` — and, for ``wait``, from blocking on it with a foreground
``sleep`` that no hub note can interrupt.

Approvals the child asks for carry ``ToolContext.job_id`` — the id of the job
this child IS — so a host can scope an approval decision to the delegated
work that provoked it. Live failure it exists for: a subagent outliving its
parent's turn was stamped with that turn's approval state and had its tools
denied with no prompt shown to anyone.

Capacity: registration honours ``AsyncJobManager.at_capacity`` by parking
the job with ``queued=True``; the manager's ``_promote_oldest_queued`` starts
parked jobs whenever any job settles and frees a slot. ``jobs.cancel`` aborts the
child: the manager aborts the job signal (bridged onto ``child.abort``) and
cancels the runner task, and the runner's teardown disposes the child — after
:func:`_persist_inflight` saves the turn the hard cancel pre-empted, so a
``resume_dir`` relaunch replays what the stopped child had already done
rather than only its launch prompt.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
import time
import uuid
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Iterable,
    Literal,
    Mapping,
    cast,
)

from local_operator.agent_profiles import (
    READ_ONLY_NETWORK_TOOLS,
    READ_ONLY_TOOLS,
    filter_tools,
)
from local_operator.divergence import ORIGIN_DETACHED_TEAM_KEY, origin_detached_team
from local_operator.harness.intent import (
    ACTIVITY_RESPONDING,
    ACTIVITY_THINKING,
    batch_activity,
    delegated_input_from,
    tool_activity,
)
from local_operator.harness.jobs import (
    TRAJECTORY_SEQ_KEY,
    effort_fallback_clause,
    take_unrun_commands,
)
from local_operator.harness.types import (
    AgentEndEvent,
    AgentEvent,
    AgentTool,
    AudioContent,
    DocumentContent,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelChangeEvent,
    ModelSpec,
    NoticeEvent,
    ReasoningDeltaEvent,
    SubagentEndEvent,
    SubagentProgressEvent,
    SubagentStartEvent,
    TextContent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolGate,
    ToolResult,
    Usage,
    invoke_tool_gate,
    tool_gate_accepts_call_info,
)
from local_operator.harness.wip_checkpoint import WipCheckpointer, restore_hint
from local_operator.mcp.config import server_own_turn_only

# Re-exported from the leaf module: ``teams.py`` validates ``TeamMember.tier``
# against it and must not import this module, while every reader here keeps the
# same import site.
from local_operator.model.effort import (
    CANONICAL_EFFORT_TIERS,
    TIER_EFFORTS,
    parse_tier_mapping,
)
from local_operator.model.naming import model_label as model_label_forms
from local_operator.paths import config_dir
from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
from local_operator.session import subagent_ledger as ledger
from local_operator.session.coalescing_writer import EVIDENCE_WRITER


class SubagentModelUnavailable(RuntimeError):
    """A launch asked for an effort tier that cannot be honoured.

    Raised BEFORE a child is registered, so the ``task`` tool reports it as
    "could not launch" with the tier and the reason, and no job row ever
    exists for a child that would have run on the wrong model. Deliberately
    not a subclass of ``ValueError``: the tool's argument validation has its
    own error shape, and this is a configuration/availability fact about the
    machine, not a malformed call.

    ``tier`` and ``reason`` are attributes as well as message text so a
    caller that wants to react (retry on another tier, tell the operator
    which key to fix) does not have to parse the string.
    """

    def __init__(self, tier: str, reason: str, *, remedy: str = "") -> None:
        # ``remedy`` rides the MESSAGE only, never ``reason``: ``reason`` is the
        # fact the desktop ``/effective`` contract and existing callers key on,
        # while the message is what the ``task`` tool hands the delegating model.
        # A mesh node with ``subagents: {}`` refused every tier-pinned role with
        # no hint of the fix, and node managers then fell back to
        # ``model=inherit`` or spawned whole sessions instead of subagents.
        message = f"effort tier {tier!r} is unavailable: {reason}"
        super().__init__(f"{message}. {remedy}" if remedy else message)
        self.tier = tier
        self.reason = reason
        self.remedy = remedy


def missing_tier_remedy(
    tier: str,
    *,
    where: str = "this device",
    push_peer: str = "",
    keeps_own_map: bool = False,
) -> str:
    """The fix for a tier that is simply NOT configured on this device.

    One sentence shared by the launch refusal (:class:`SubagentModelUnavailable`)
    and the tool-argument refusal (:func:`effort_tier_rejection`), both through
    :func:`local_missing_tier_remedy`, and by the peer readiness row
    (``readiness.subagent_tier_pins_row``), so the model and the operator read
    the same remedy wherever the gap surfaces.

    WHY IT NAMES THE MESH PUSH FIRST: the common way to land here is a mesh node
    whose ``config.yml`` keeps the shipped ``subagents: {}`` while the roles it
    received through the definitions sync pin ``effort: hi``. The operator's
    device carries its tier models to its nodes with that push (PR #3869), so
    the push is the fix that keeps the node on the operator's models; setting the
    key locally is the alternative for a standalone machine. "The operator's
    device" is ``mirror_authority``'s term, spelled out as "the one that signs for
    the operator": #3869 sends tiers ONLY from the device holding the operator
    anchor's private half (``may_send_to``), so a push from any other device —
    including a credential "owner device", a different concept — sends nothing.

    THE COMMAND MUST RUN AS PRINTED: a bare ``definitions push`` is refused
    (``peer_required``), so it names ``--peer <push_peer>`` when the caller
    knows the node (the readiness viewer does) and ``--all-peers`` otherwise
    (a node does not know the name the operator's device files it under).

    ``keeps_own_map`` (the node's tier state is ``authored``/``edited``): #3869's
    apply never installs over a node's own map, so the push changes nothing
    there and is NOT offered. The node may hold its own map through
    ``subagents.model_choice`` alone, so the clear advice names both keys.

    Model-facing and operator-facing technical text (a command and a config
    key), English by design like the rest of this refusal. ``where`` names the
    device for a reader on ANOTHER device (the readiness viewer names the peer).
    """
    if keeps_own_map:
        return (
            f"To fix: set subagents.models.{tier} on {where}, or clear its "
            "subagents.models and subagents.model_choice (whichever are set) to receive "
            "the operator's tiers; it keeps its own tier map, so `lop network "
            "definitions push` does not replace it"
        )
    target = f"--peer {push_peer}" if push_peer else "--all-peers"
    return (
        f"To fix: run `lop network definitions push {target}` on the operator's device "
        f"(the one that signs for the operator; only it sends the subagent tier models "
        f"to mesh nodes), or set subagents.models.{tier} on {where}"
    )


def keeps_own_tier_map(root: Path | None = None) -> bool:
    """Whether THIS device holds a tier map of its own (``authored``/``edited``).

    The same status the peer readiness row keys its remedy on
    (``definitions.subagent_tiers_state``), read here so the launch refusal on
    that node gives the same advice (review m3 / QA Q-2). ``False`` when the
    state cannot be read: the push remedy is the right default for the
    ``subagents: {}`` node this exists for, and a refusal must not fail on it.
    """
    try:
        from local_operator.network import definitions

        state = definitions.subagent_tiers_state(root if root is not None else config_dir())
    except Exception:  # noqa: BLE001 — advice only; never fail a refusal on it
        return False
    return str(state.get("status") or "") in ("authored", "edited")


def local_missing_tier_remedy(tier: str) -> str:
    """:func:`missing_tier_remedy` for a refusal on THIS device, own-map aware."""
    return missing_tier_remedy(tier, keeps_own_map=keeps_own_tier_map())


# ``CANONICAL_EFFORT_TIERS`` is imported above from ``local_operator.model.effort``
# rather than defined here. The value and its long rationale (why the set is
# closed, and why widening it means touching ``settings_io.SETTINGS``) moved to
# that leaf module because ``teams.TeamMember.tier`` now validates against it and
# the data layer must not import this 3.5k-line harness module. Nothing else here
# changes: the name still resolves at ``local_operator.harness.subagent``.

#: The one tier VALUE that means "this tier is CONFIGURED, and it runs on
#: whatever model the launching session is on": ``subagents.models.hi: default``.
#:
#: Why a sentinel is needed at all, given the tier already had two spellings
#: for "use the session's model": both of them were the ABSENCE of the tier.
#: An absent key and an empty string are the same state to every consumer —
#: :func:`read_effort_tier_selectors` keeps only a non-empty selector, so
#: :func:`configured_effort_tiers` drops the tier and unadvertises it, the
#: strict launch path (:class:`SubagentModelUnavailable`) REFUSES it, and a
#: role pinned to that tier dies at launch rather than inheriting. So an
#: operator could not say "hi means the session model" in a way anything would
#: honour, assert, or show them: writing it looked exactly like deleting it.
#: This sentinel is that third state, and it is the only one of the three that
#: is a choice the operator made — which is what keeps PR #635's loud-failure
#: rule intact. The other two still refuse a PINNED role, deliberately: the
#: whole point of that rule is that an unconfigured tier must not silently
#: collapse into self-review. This is an explicit opt-in to one model (the
#: session's own), never an implicit fallback to whatever was left around.
#:
#: The SPELLING is ``default`` and not ``inherit`` on purpose. ``inherit`` is
#: already taken in this codebase for the OPPOSITE operation: it is
#: :data:`~local_operator.tools.builtin.INHERIT_EFFORT`, the value a delegating
#: MODEL passes to mean "no tier" / "clear this role's pin". A config VALUE
#: spelled the same would read as its own negation — the same word meaning
#: "unset the tier" on one surface and "this tier is set" on the other — and
#: an operator copying the token they saw in an ``agent`` tool result onto the
#: config row would get the exact opposite of what they asked for. ``default``
#: also matches the vocabulary the rest of the config already uses for "the
#: model this session would otherwise run on" (``/model default``).
#:
#: The value stays a plain string under the existing key, so the config SHAPE
#: and the live-rebuild prefix match (``Session._apply_config_change``, which
#: fires on any ``subagents.models.`` key) are unchanged.
INHERIT_TIER_SENTINEL = "default"


def is_inherit_tier_sentinel(selector: object) -> bool:
    """Is ``selector`` the inherit sentinel, however it was typed?

    Case-insensitive and whitespace-tolerant, and BOTH tolerances are safe for
    one reason: every real selector is a ``provider/model`` string and so
    contains a ``/``, which no casing of ``default`` has. So there is no
    ``provider/model`` this can misread as the sentinel, and no ``DEFAULT``
    that can be a model.

    Why it exists at all: :func:`read_model_choice` — the neighbouring
    operator-facing reader on the same config block — already accepts
    ``"MODEL"`` and ``" model "``, so matching the sentinel exactly made the
    two sentinel-ish surfaces disagree, and a single typo'd tier (``hi:
    DEFAULT``) fell out of the advertised set and drew "no tiers are
    configured", which reads as "you configured nothing" to an operator who
    did write a value. The failure direction was safe (it refuses, it never
    silently inherits) but the reason was wrong, and a wrong reason is what
    this whole change is about.

    A non-string is not the sentinel: the reader keeps such values precisely so
    the launch path can name them (``lo: 0`` must draw "lacks provider/model",
    not "not configured").
    """
    return isinstance(selector, str) and selector.strip().lower() == INHERIT_TIER_SENTINEL


def read_effort_tier_selectors() -> dict[str, Any]:
    """``values.subagents.models``, narrowed to the tiers the harness supports.

    The one place the tier mapping is read from ``config.yml``, shared by the
    strict launch path (``Session._resolve_subagent_model``), the tool-argument
    refusal (:func:`effort_tier_rejection`) and the tool schemas
    (:func:`configured_effort_tiers`), so no two of them can disagree about
    what is configured.

    The narrowing to :data:`CANONICAL_EFFORT_TIERS` happens HERE rather than
    in each consumer, because a key filtered in only one of them is exactly
    the drift this shared reader exists to prevent: a hand-added ``xl`` left
    visible to the launch path but hidden from the schema would be
    unadvertised yet launchable through a role pin, and would draw the
    "lacks provider/model" refusal (which is false — the selector is
    well-formed) instead of the accurate "not configured". One filter, one
    key set, one story. See :data:`CANONICAL_EFFORT_TIERS` for why the
    registry set is the honest boundary.

    That membership test also disposes of keys YAML silently coerced away
    from ``str`` (``1:``, ``on:``, ``yes:`` parse as int/bool): they match no
    canonical name, so they never reach a ``sorted()`` or an enum. Stringifying
    them instead would advertise an ``effort='1'`` no operator ever typed.

    Selector VALUES are stripped here and nowhere else: ``lop config edit``
    preserves surrounding whitespace verbatim, and two consumers stripping
    (or not) independently is how a padded ``'  openai/gpt-5-mini  '`` got
    advertised, passed the strict launch check, and then failed on the first
    provider call with ``provider='  openai'`` instead of at launch. A
    non-string value is passed through raw so the launch path can still turn
    it into a *named* refusal, which it cannot do if the read dropped it.

    Raises whatever the config read raises; callers decide whether that is a
    reason (launch) or nothing (schema).
    """
    return {tier: selector for tier, (selector, _effort) in read_effort_tier_targets().items()}


def read_effort_tier_targets(root: Path | None = None) -> dict[str, tuple[Any, str | None]]:
    """``{tier: (selector, reasoning effort)}`` — the tier read with its depth.

    A tier is either a bare ``provider/model`` selector (effort ``None``: the
    child runs at that model's own default, the only behaviour before #2428)
    or a ``{model, effort}`` mapping, the shape a fallback-chain hop already
    uses (:func:`local_operator.model.effort.parse_tier_mapping`). A
    well-formed mapping is normalised to its stripped selector here, so every
    consumer of :func:`read_effort_tier_selectors` — the schema, the
    tool-argument refusal, the launch — sees one string per tier whichever
    form the operator wrote, and the tier MEANING (which model) is unchanged.
    A mapping that does not parse is passed through raw, exactly like any
    other non-string value, so it reaches the same named refusal.

    The effort is NOT clamped here: the ladder belongs to the resolved
    ``ModelSpec`` (the ``default`` sentinel resolves only at launch), so the
    launch path clamps against it, as ``failover.spec_for_target`` does.

    ``root`` reads another config root than this process's own: the peer
    readiness fact (``readiness.subagent_tier_pins_fact``) answers for the root
    its handler was given, and must resolve tiers exactly as a launch there
    would rather than through a second parser.
    """
    from local_operator.config import ConfigManager

    raw = ConfigManager(root if root is not None else config_dir()).get_config_value(
        "subagents", None
    )
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        return {}
    targets: dict[str, tuple[Any, str | None]] = {}
    for tier, value in models.items():
        if tier not in CANONICAL_EFFORT_TIERS:
            continue
        if isinstance(value, str):
            targets[tier] = (value.strip(), None)
            continue
        parsed = parse_tier_mapping(value)
        targets[tier] = parsed if parsed is not None else (value, None)
    return targets


MemberModelUnavailableKind = Literal[
    "config_unreadable",
    "tier_invalid_value",
    "tier_invalid_mapping",
    "tier_unconfigured",
    "tier_invalid_selector",
]


@dataclass(frozen=True)
class MemberModelResolution:
    """Which model and reasoning depth ONE roster slot resolves to (design §4).

    The single answer LAUNCH, RESUME and the desktop ``/effective`` read share,
    so a surface that DISPLAYS what a member will run on cannot disagree with
    the launch that actually runs it — the schema-vs-launch drift this repo has
    already paid for once. Pure: it reads config and the agent registry, builds
    no ``ModelSpec``, and touches no session state.

    ``selector`` is the TIER's model selector (``provider/model``), the
    ``default`` sentinel ("run it on the launching session's model"), or ``None``
    (no tier anywhere — inherit). ``unavailable`` is ``""`` exactly when the
    tier is usable; otherwise it is the refusal text a strict launch raises.
    """

    tier: str | None
    #: WHICH layer chose the tier. ``launch`` is a caller's ``effort=`` argument,
    #: ``team`` a ``TeamMember.tier``, ``row`` the role's own ``effort:`` tag.
    tier_source: Literal["launch", "team", "row", "none"]
    selector: Any
    #: The requested REASONING effort, unclamped — the ladder belongs to the
    #: resolved spec. ``auto`` means "the model's own default" (which is NOT the
    #: same as unset: unset falls through to the tier's map effort instead).
    effort: str | None
    effort_source: Literal["team", "tier", "role_suggestion", "model_default"]
    unavailable: str = ""
    #: Whether ``unavailable`` is the ORDINARY case -- a tier nothing is
    #: configured at -- rather than a malformed or unreadable value. The lenient
    #: caller (session naming) is silent about the first: a session with no
    #: ``subagents.models`` at all names itself on the parent's model by design.
    unavailable_quiet: bool = False
    #: Whether the ROLE's own pin is the inherit sentinel -- "always run on the
    #: launching session's model", stated absolutely.
    #:
    #: This is a DIFFERENT kind of statement from an ordinary tier pin, and it
    #: is kept as its own field rather than folded into ``tier`` because the two
    #: are resolved by different rules: a tier pin is the role's DEFAULT and a
    #: launch may override it, while the sentinel is the role's decision and
    #: nothing a delegating model can pass may move it. Folding them together
    #: would make the resolver's own output unable to say which kind of pin it
    #: honoured -- and the launch receipt has to name that difference, because
    #: "your tier was ignored" is only honest when something ignored it.
    role_pins_inherit: bool = False
    #: Presentation classification only: shared launch/model diagnostics above
    #: stay English. The desktop wire boundary localizes without parsing prose.
    unavailable_kind: MemberModelUnavailableKind | None = None
    #: Why a live edit of the role's own ``effort:`` tag was NOT applied on a
    #: bound session (provider ceiling / mesh replica), worded for the operator.
    #: The launch receipt shows it (``[selection: ...]``): a refusal the operator
    #: cannot see reads as the edit having taken effect.
    held_back: tuple[str, ...] = ()
    #: A structurally authorized candidate and its own depth. The fields above
    #: are the intact fallback until the candidate passes exact eligibility.
    suggestion: str | None = None
    suggestion_effort: str | None = None
    suggestion_status: str = ""
    suggestion_spec: ModelSpec | None = None
    skipped_suggestion: str = ""

    @property
    def decided_by_team(self) -> bool:
        """Whether a ``TeamMember`` field decided the tier or the depth.

        What ``model_selection_source`` reports as ``team``.
        """
        return self.tier_source == "team" or self.effort_source == "team"


def _suggestion_selection_note(status: str, skipped: str, *, retained: str = "") -> str:
    # Never forward provider/free-form validation error text into the receipt.
    # Use a closed reason plus a bounded, credential-scrubbed selector.
    from local_operator.model.suggestion import role_suggestion_label

    if status == "provider_ceiling":
        detail = "re-attach via /team to use this provider"
        if retained:
            detail = f"still using {role_suggestion_label(retained)}; {detail}"
    elif status == "local_attach_required":
        detail = "re-attach via /team to use this preference"
    else:
        detail = {
            "local_not_configured": "the local endpoint isn't configured",
            "model_unknown": "this provider doesn't offer the model here",
            "provider_unusable": "the provider isn't usable here",
            "invalid_selector": "the stored model selector is invalid",
        }.get(status, "the model couldn't be validated here")
    return f"skipped role suggestion {role_suggestion_label(skipped)} — {detail}"


def qualify_member_suggestion(resolution: MemberModelResolution) -> MemberModelResolution:
    """Try the authorized candidate, preserving the entire old path on a refusal.

    Called after registry-resolution error handling, so a selector race or an
    unexpected validator error cannot masquerade as an unavailable suggestion.
    Tool callers prepare the exact selector off-loop; read projections run on a
    worker already. This is also why a speculative suggestion never needs to be
    validated if an explicit choice won.
    """
    if resolution.suggestion is None:
        return resolution
    from local_operator.mobile.peer_model import validate_subagent_selection
    from local_operator.model.configure import ModelSelectionRefused

    provider, _, model_id = resolution.suggestion.partition("/")
    try:
        spec = validate_subagent_selection(provider, model_id, suggestion=True)
    except ModelSelectionRefused as refusal:
        notes = resolution.held_back
        if resolution.skipped_suggestion:
            notes += (
                _suggestion_selection_note("provider_ceiling", resolution.skipped_suggestion),
            )
        return replace(
            resolution,
            suggestion_status=refusal.code,
            held_back=(*notes, _suggestion_selection_note(refusal.code, resolution.suggestion)),
        )
    notes = resolution.held_back
    if resolution.skipped_suggestion:
        notes += (
            _suggestion_selection_note(
                "provider_ceiling", resolution.skipped_suggestion, retained=resolution.suggestion
            ),
        )
    return replace(
        resolution,
        held_back=notes,
        tier=None,
        tier_source="none",
        selector=resolution.suggestion,
        effort=(
            resolution.effort
            if resolution.effort_source == "team"
            else resolution.suggestion_effort
        ),
        effort_source=(
            "team"
            if resolution.effort_source == "team"
            else "role_suggestion" if resolution.suggestion_effort else "model_default"
        ),
        unavailable="",
        unavailable_quiet=False,
        unavailable_kind=None,
        suggestion_status=resolution.suggestion_status or "selected",
        suggestion_spec=spec,
    )


def resolve_member_model(
    role: str,
    *,
    roster: Any = None,
    slot_kind: str = "agent",
    slot_role: str | None = None,
    launch_tier: str | None = None,
    agent_registry: Any = None,
    tier_targets: Mapping[str, tuple[Any, str | None]] | None = None,
    bound_authority: Any = None,
    allow_suggestion: bool = True,
) -> MemberModelResolution:
    """Resolve ``role``'s model tier and reasoning effort from every layer.

    ``bound_authority`` is the launching session's ``/team`` snapshot
    (``TeamAuthority``) when it is bound. Then the role's own ``effort:`` tag is
    the SNAPSHOTTED one, and a live edit of it is taken only through the
    provider ceiling (:func:`move_team.live_role_tier`); a held-back edit is
    reported in ``held_back`` for the launch receipt.

    Precedence, and the two fields fall through INDEPENDENTLY (an ``effort``
    override alone keeps whatever model the tier below it chose):

    * **tier** — the caller's ``launch_tier`` → the roster slot's ``tier`` → the
      role's suggestion (if eligible) → role's own ``effort:`` tag → none.
      Explicit model selections pass ``allow_suggestion=False``; so do readers
      reconstructing an old pin from legacy records. The selected model's depth
      is independent: the roster's reasoning override, if any, still applies.
    * **effort** — the roster slot's ``effort`` → the chosen tier's
      ``{model, effort}`` mapping → the model's own default.

    **One exception, and it is absolute: the role's own pin may BE the inherit
    sentinel** (``effort: default`` on a role row or in a packaged seed), which
    means "this role always runs on the launching session's model". When it is,
    the role's decision wins outright — over the caller's ``launch_tier`` AND
    over a roster slot's ``tier`` — and the resolution reports
    ``role_pins_inherit``.

    Why it outranks the ROSTER slot too, and not only the launch argument: every
    layer it outranks is reachable by a DELEGATING MODEL. The ``task`` tool's
    ``effort``/``model`` arguments are the launch tier and the explicit pick,
    and the ``team`` tool lets a model set a roster slot's ``tier`` outright
    (``subagents.model_choice=model``). A pin that a model could move by any of
    those routes would not be a pin at all: the role would run on whatever the
    delegating model last asked for, which is the failure this sentinel exists
    to close (a coder that silently ran on a tier its parent picked instead of
    the model the parent itself runs on). What the sentinel does NOT outrank is
    the operator changing the role's own pin — the role row, the packaged seed
    and the operator's registry edit are the only ways to state or withdraw it.

    The ordinary tier pin keeps its documented meaning: a role's ``effort: hi``
    is the role's DEFAULT and a launch tier may still override it. Only the
    sentinel is absolute, because only the sentinel claims the session's model
    rather than naming a tier.

    ``slot_role`` is the roster SLOT's name when it differs from the role the
    child runs as: a ``team:pod`` launch runs as pod's manager, while the
    override that moved it is stored on the ``team:pod`` slot of the PARENT's
    roster (see :func:`team_slot_name`). Lookup is casefolded, first match.

    Configured-ness is deliberately NOT checked at write time — config moves
    independently of teams — but it IS checked here, so a display surface can
    say "tier hi is not configured" before a launch fails on it. The refusal
    TEXT is the launch's own (:func:`malformed_tier_reason`), because two
    spellings of one fault is how the two surfaces start disagreeing.
    """
    from local_operator.teams import find_member

    slot = find_member(getattr(roster, "members", None), slot_role or role, kind=slot_kind)
    member_tier = getattr(slot, "tier", None)
    member_effort = getattr(slot, "effort", None)

    # The role's OWN pin is read FIRST, and ALWAYS -- not only when nothing
    # else could have chosen a tier. The reason is the sentinel: a role may
    # state "always run on the launching session's model", and that statement
    # has to be known before a launch tier or a roster tier is allowed to
    # decide, or the absolute pin would lose to exactly the layers it exists to
    # outrank. The read is the same one this resolver has always made, on the
    # same freshness (the registry is re-read per launch, so a pin written
    # between two spawns is obeyed by the next one) -- what changed is that a
    # launch which NAMES a tier now pays for it too.
    profile = _routing_profile(role, agent_registry)
    row_tier = profile.effort if profile is not None else None
    held_back: tuple[str, ...] = ()
    if bound_authority is not None and role and role != "task":
        # A BOUND session: the live read above only supplies a candidate. A tag
        # names a tier, a tier a model, a model a provider (= where the data
        # goes), so taking it unchecked would let a role-pin edit move a bound
        # child onto a provider/account the binding never authorized -- around
        # the ceiling the roster slot's ``tier`` already passes. The snapshot is
        # the authority; ``live_role_tier`` owns the rule, shared with the slot.
        from local_operator.network.move_team import live_role_tier

        try:
            ceiling_targets: Any = (
                read_effort_tier_targets() if tier_targets is None else tier_targets
            )
        except Exception as error:  # noqa: BLE001 — unreadable config fails closed
            logger.debug("tier map unreadable for a role-tag ceiling: %s", error)
            ceiling_targets = {}
        live_tag = row_tier
        row_tier, reason = live_role_tier(bound_authority, role, live_tag, ceiling_targets)
        # Surfaced only when the tag could have DECIDED the model: either side
        # is the absolute inherit pin, or no launch/slot tier outranks the tag.
        # A held-back tag that a higher layer overrode anyway changed nothing.
        decides = (
            is_inherit_tier_sentinel(row_tier)
            or is_inherit_tier_sentinel(live_tag)
            or not (launch_tier or member_tier)
        )
        if reason and decides:
            logger.warning("live role effort edit not applied: %s", reason)
            held_back = (reason,)
    role_pins_inherit = is_inherit_tier_sentinel(row_tier)

    suggestion = suggestion_effort = None
    suggestion_status = ""
    skipped_suggestion = ""
    if allow_suggestion and not (role_pins_inherit or launch_tier or member_tier):
        suggestion, suggestion_effort = _profile_suggestion(role, profile, agent_registry)
        live_suggestion = suggestion or ""
        if bound_authority is not None:
            from local_operator.network.move_team import bound_role_suggestion

            (suggestion, suggestion_effort), suggestion_status = bound_role_suggestion(
                bound_authority, role, (suggestion, suggestion_effort)
            )
        if suggestion:
            from local_operator.model.suggestion import role_suggestion_selector

            try:
                suggestion = role_suggestion_selector(suggestion)
            except ValueError:
                # A row can be edited on disk or predate this provider registry.
                # Never send an invalid selector into catalogue preparation.
                suggestion = suggestion_effort = None
                suggestion_status = "invalid_selector"
        if suggestion_status == "provider_ceiling" and suggestion:
            # Do not claim we kept running the previous choice until it also
            # passes eligibility. Qualification owns that part of the note.
            skipped_suggestion = live_suggestion
        elif suggestion_status:
            held_back = (*held_back, _suggestion_selection_note(suggestion_status, live_suggestion))

    if role_pins_inherit:
        # The role decides, and the decision is "the launching session's
        # model": no tier is named, so the tier lookup below is skipped
        # entirely and the sentinel is carried straight through to the launch.
        tier: str | None = None
        tier_source: Literal["launch", "team", "row", "none"] = "row"
    elif launch_tier:
        tier = str(launch_tier).strip().lower()
        tier_source = "launch"
    elif member_tier:
        tier, tier_source = str(member_tier), "team"
    else:
        tier, tier_source = (row_tier, "row") if row_tier else (None, "none")

    selector: Any = None
    tier_effort: str | None = None
    unavailable = ""
    unavailable_quiet = False
    unavailable_kind: MemberModelUnavailableKind | None = None

    def _effort_of(
        tier_level: str | None,
    ) -> tuple[str | None, Literal["team", "tier", "model_default"]]:
        if member_effort:
            return str(member_effort), "team"
        if tier_level:
            return str(tier_level), "tier"
        return None, "model_default"

    if role_pins_inherit:
        # The sentinel IS the selector: the launch resolves it to the
        # launching session's own model through the existing sentinel path
        # (``is_inherit_tier_sentinel``), so there is no second way of saying
        # "the session's model" here.
        selector = INHERIT_TIER_SENTINEL
    elif tier is not None:
        try:
            targets = read_effort_tier_targets() if tier_targets is None else tier_targets
        except Exception as exc:  # noqa: BLE001 — a config read error is a reason, not a crash
            # Reported as ``unavailable`` rather than raised, so BOTH callers get
            # the right sentence: the strict launch refuses with this reason
            # (the read used to live in the launch and said exactly this), and
            # the lenient naming path cannot die in its retry, which would
            # otherwise re-read the same broken config.
            logger.warning("subagents.models could not be read (%s)", exc)
            effort, effort_source = _effort_of(None)
            return MemberModelResolution(
                tier=tier,
                tier_source=tier_source,
                selector=None,
                effort=effort,
                effort_source=effort_source,
                unavailable=f"config could not be read ({exc})",
                unavailable_kind="config_unreadable",
                held_back=held_back,
                suggestion=suggestion,
                suggestion_effort=suggestion_effort,
                suggestion_status=suggestion_status,
            )
        raw_selector, tier_effort = targets.get(tier, (None, None))
        if raw_selector is not None and not isinstance(raw_selector, str):
            unavailable = malformed_tier_reason(tier, raw_selector)
            unavailable_kind = (
                "tier_invalid_mapping" if isinstance(raw_selector, dict) else "tier_invalid_value"
            )
        elif is_inherit_tier_sentinel(raw_selector):
            selector = INHERIT_TIER_SENTINEL
        elif not raw_selector:
            unavailable = f"no model configured at subagents.models.{tier}"
            unavailable_quiet = True
            unavailable_kind = "tier_unconfigured"
        else:
            provider, _, model_id = str(raw_selector).partition("/")
            if not provider or not model_id:
                unavailable = f"subagents.models.{tier}={raw_selector!r} lacks provider/model"
                unavailable_kind = "tier_invalid_selector"
            else:
                selector = str(raw_selector)

    # The effort is resolved from the member first and the tier's map second, and
    # an ``unavailable`` tier contributes no level: an entry the shared reader
    # could not parse never carries one, so the member's own effort (or the
    # model's default) stands either way.
    effort, effort_source = _effort_of(tier_effort)
    return MemberModelResolution(
        tier=tier,
        tier_source=tier_source,
        selector=selector,
        effort=effort,
        effort_source=effort_source,
        unavailable=unavailable,
        unavailable_quiet=unavailable_quiet,
        role_pins_inherit=role_pins_inherit,
        unavailable_kind=unavailable_kind,
        held_back=held_back,
        suggestion=suggestion,
        suggestion_effort=suggestion_effort,
        suggestion_status=suggestion_status,
        skipped_suggestion=skipped_suggestion,
    )


def _routing_profile(role: str, agent_registry: Any) -> AgentProfile | None:
    """Keep the established registered-role/seed tier lookup, including hard inherit.

    An unreadable registry is not a missing row. Leave the latter's documented
    fallback alone and let the strict caller report the former.
    """
    if not role or role == "task":
        return None
    from local_operator.agent_profiles import resolve_profile

    refresh = getattr(agent_registry, "refresh_now", None)
    if callable(refresh):
        # Fresh per launch, not up to a refresh interval stale: an operator who
        # pins a role between two spawns must be obeyed by the next one.
        refresh()
    return resolve_profile(role, registry=agent_registry, strict_registry=True)


def _profile_suggestion(
    role: str, profile: AgentProfile | None, registry: Any
) -> tuple[str | None, str | None]:
    """Match the delegated persona; never activate an ordinary chat row by name."""
    if not role or role == "task":
        return None, None
    if profile is not None:
        # A role or packaged seed supplies the child's preamble before the
        # specialist fallback runs. Keep their same-name routing priorities.
        return profile.suggested_model or None, profile.suggested_effort or None
    if registry is not None:
        from local_operator.agent_profiles import is_specialist

        row = registry.get_agent_by_name(role)
        if row is not None and is_specialist(row):
            return row.suggested_model or None, row.suggested_effort or None
    return None, None


def malformed_tier_reason(tier: str, raw: object) -> str:
    """The one refusal text for a present-but-unusable tier value.

    Shared by the launch path and :func:`effort_tier_rejection` so the two
    surfaces keep classifying a value identically ("lacks provider/model").
    A MAPPING additionally names the accepted shape, because "lacks
    provider/model" alone is misleading for ``{model: ..., effort: extreme}``.
    """
    reason = f"subagents.models.{tier}={raw!r} lacks provider/model"
    if isinstance(raw, dict):
        levels = "|".join(TIER_EFFORTS)
        reason += f" (a mapping takes model: <provider/model> and optional effort: {levels})"
    return reason


#: Whose choice a subagent's model is, as ``values.subagents.model_choice``
#: spells it. ``operator`` is the shipped default: a child inherits the
#: launching session's model unless an OPERATOR-authored role pin or launcher
#: argument moves it, which is the contract ``run_subagent``'s module docstring
#: states. ``model`` additionally lets a DELEGATING MODEL pick a configured
#: ``subagents.models`` tier from the ``task`` tool's schema.
#:
#: Why this key exists, since the default is the behaviour the harness already
#: had: the ``task`` schema advertised an ``effort`` enum whose members are
#: provider/model SWAPS while its name is this harness's REASONING-effort
#: vocabulary, so a delegating model read "pick your child's effort" and took a
#: provider/model swap instead. Measured over the last 500 session transcripts
#: of this machine: a ``deepseek/deepseek-v4.1-flash`` parent pinned ``hi`` 157
#: times and ``med`` 46 times against 365 inherits, and one
#: ``~/.local-operator/sessions/61f378649fbc`` run spent $0.083 on parent calls
#: against $13.05 across its three opus children.
#:
#: The tiers themselves are the operator's own legitimate configuration, and
#: this key does not take them away: every route an operator has into a tier
#: keeps working — its own ``/settings`` row, a role's pin, an explicit launcher
#: argument — and flipping this key to ``model`` hands the reflex back. What the
#: default changes is only WHO may take one without asking, because a choice
#: made reflexively by each delegating model is not a decision the operator made
#: and, until this shipped, nothing in the loop said a child had moved onto a
#: different model until the bill arrived.
MODEL_CHOICE_OPERATOR = "operator"
MODEL_CHOICE_MODEL = "model"

#: The default :func:`read_model_choice` falls back to for every unrecognised
#: shape, and the value the ``subagents.model_choice`` registry row ships with.
#: Named once so the reader, the registry and the tests cannot disagree about
#: which member is the safe one.
DEFAULT_MODEL_CHOICE = MODEL_CHOICE_OPERATOR

#: Values :func:`read_model_choice` has already warned about, so a config file
#: holding ``modle`` warns once per distinct value per process rather than on
#: every tool build, every spawn and every schema read.
_WARNED_MODEL_CHOICES: set[str] = set()


def _warn_unrecognised_model_choice(shown: str) -> None:
    """Warn once per distinct unrecognised value. See :func:`read_model_choice`."""
    if shown in _WARNED_MODEL_CHOICES:
        return
    _WARNED_MODEL_CHOICES.add(shown)
    logger.warning(
        "subagents.model_choice=%s is neither %r nor %r; treating it as %r",
        shown,
        MODEL_CHOICE_MODEL,
        MODEL_CHOICE_OPERATOR,
        DEFAULT_MODEL_CHOICE,
    )


def read_model_choice() -> str:
    """``values.subagents.model_choice``, coerced to the two values it may take.

    The one place the key is read, shared by the tool schemas
    (:func:`model_may_choose_tier`) and by the tool-argument refusal, so the
    surface that advertises the field and the surface that validates it cannot
    disagree about who owns the choice.

    **Fails CLOSED, and that direction is the whole point.** Only a ``str``
    whose ``strip().lower()`` is exactly ``"model"`` enables model choice;
    absent, blank, wrongly typed (YAML's ``true``/``1``, a list) and misspelled
    all mean :data:`DEFAULT_MODEL_CHOICE`. A reader that failed OPEN on an
    unrecognised value would re-authorise exactly the spend this key was added
    to stop, on nothing worse than a typo — silently, in a way that looks like
    the key working. A value that is PRESENT but unrecognised still warns once,
    because gating an operator who typed ``modle`` with no clue why is the other
    way to be wrong.

    Never raises, deliberately: this is read while the tool schemas are being
    built, and a corrupt ``config.yml`` must cost the operator a delegating
    model's tier picker — which is the fail-closed answer anyway — rather than a
    session. :func:`configured_effort_tiers` takes the same position on the
    same read path.
    """
    from local_operator.config import ConfigManager

    try:
        raw = ConfigManager(config_dir()).get_config_value("subagents", None)
    except Exception as exc:  # noqa: BLE001 — schema construction must never fail a turn
        _warn_unrecognised_model_choice(f"<unreadable: {exc}>")
        return DEFAULT_MODEL_CHOICE
    choice = raw.get("model_choice") if isinstance(raw, dict) else None
    if isinstance(choice, str):
        normalised = choice.strip().lower()
        if normalised in (MODEL_CHOICE_MODEL, MODEL_CHOICE_OPERATOR):
            return normalised
        _warn_unrecognised_model_choice(choice)
        return DEFAULT_MODEL_CHOICE
    if choice is not None:
        # A non-string is a shape YAML produced (``true``, ``1``, ``[]``), so the
        # warning shows it as the repr an operator can find in the file.
        _warn_unrecognised_model_choice(repr(choice))
    return DEFAULT_MODEL_CHOICE


def model_may_choose_tier() -> bool:
    """May a DELEGATING MODEL pick the model a child runs on?

    The policy half of the ``task``/``agent`` schemas: when this is ``False``
    (the default) no tier is advertised on any model-facing surface, and asking
    for one anyway is refused at the tool-argument boundary with a message that
    says what to do instead. See :func:`read_model_choice` for why the default
    is the restrictive one.

    Honoured at EVERY delegation depth, on purpose: ``model_choice=model`` hands
    the picker to the delegating model wherever it sits in the tree. A gate at
    depth >= 1 was tried (and reverted) because it removed a capability the
    operator wanted; the cost surprise behind it (nested ``effort='hi'`` scouts
    billed to a paid tier while the panel showed only the depth-1 child's own
    usage) is a cost-DISPLAY defect, so fix it in the display, not here.
    """
    return read_model_choice() == MODEL_CHOICE_MODEL


def configured_effort_tiers() -> dict[str, str]:
    """``{tier: selector}`` for every tier a launch could honour.

    What the ``task`` and ``agent`` tool schemas advertise. A tier is included
    when its selector is a non-empty ``provider/model`` string OR the
    :data:`INHERIT_TIER_SENTINEL`, because those are exactly the tiers the
    strict launch path (:class:`SubagentModelUnavailable`) accepts: the
    incident behind this was
    the schema hard-coding ``lo|med|hi`` while the operator had configured
    NONE, so the delegating model read the enum, picked ``hi``, and the launch
    refused it — the tool's own schema was steering the model into a
    guaranteed failure, and nothing told it that omitting ``effort`` was the
    only working choice.

    Never raises. A config that cannot be read reports no tiers: this runs
    while the tool inventory is being built, and a corrupt ``config.yml`` must
    cost the operator a tier picker, not a session. The launch path reads the
    file again on its own terms and still names the read error there.
    """
    try:
        selectors = read_effort_tier_selectors()
    except Exception:  # noqa: BLE001 — schema construction must never fail a turn
        return {}
    # Iterating CANONICAL_EFFORT_TIERS rather than the config's own keys is
    # what makes this function's "never raises" contract hold. The previous
    # shape sorted the non-canonical leftovers, and that ``sorted()`` sat
    # OUTSIDE the ``try``: one YAML-coerced ``1:`` key beside a ``hi:`` was a
    # ``TypeError`` through ``create_tools`` (the session could not boot) and
    # through ``TaskParams(effort=...)`` as a non-ValidationError. There is no
    # ordering decision left to make here — the canonical tuple IS the order,
    # which also keeps the schema byte-stable in the prompt-cache prefix.
    ordered = [tier for tier in CANONICAL_EFFORT_TIERS if selectors.get(tier)]
    tiers: dict[str, str] = {}
    for tier in ordered:
        selector = selectors[tier]
        if not isinstance(selector, str):
            # A non-string VALUE is kept by the read so the launch path can
            # name it; it is simply not a tier the schema may advertise.
            continue
        if is_inherit_tier_sentinel(selector):
            # Advertised by its sentinel, NOT by the model it currently
            # resolves to: the value is read at every build and every spawn,
            # so a session that switches model mid-flight must not be shown a
            # tier whose advertised model is the one it left. The schema
            # description names the resolved model BESIDE the sentinel (see
            # :func:`describe_effort_tiers`), which is the honest form of the
            # same fact: the sentinel is what is stored, and the label says
            # what it runs right now.
            #
            # Stored CANONICAL (not as typed) so every downstream exact
            # comparison -- the schema description, the launch path's own
            # check -- sees one spelling for one state. The raw value is kept
            # by the shared reader for the "lacks provider/model" refusal;
            # this is the advertised view, and it has one spelling.
            tiers[tier] = INHERIT_TIER_SENTINEL
            continue
        provider, _, model_id = selector.partition("/")
        if not provider or not model_id:
            continue
        tiers[tier] = selector
    return tiers


def effort_tier_rejection(tier: str, *, session_model_label: str | None = None) -> str | None:
    """Why ``tier`` cannot be asked for right now, or ``None`` when it can.

    The tool-argument counterpart of the strict launch check: the ``task``
    and ``agent`` tools validate ``effort`` against the LIVE config with this
    (``subagents.models.*`` is a live setting, read at every spawn), so a tier
    that is not usable is refused with a message that names what IS — before
    a job row, a role pin, or a launch attempt exists. The launch path keeps
    its own refusal for the case this cannot see: a pin recorded while the
    tier existed and read after the operator removed it.

    Always tells the model the working alternative. The failure this guards
    against was a model that could see tiers and not the fact that omitting
    the field was the only choice that worked.
    """
    tiers = configured_effort_tiers()
    if tier in tiers:
        return None
    inherit = "omit 'effort' to inherit this session's model and reasoning effort"
    if not tiers:
        # A lone tier whose value is present but unusable (``{model: ...,
        # effort: extreme}``) also leaves no usable tier; "no tiers are
        # configured" would send the operator looking for a missing key when
        # the key is there and its VALUE is wrong. Same read and fallback as
        # the configured-tiers branch below.
        try:
            raw = read_effort_tier_selectors().get(tier)
        except Exception:  # noqa: BLE001 — the tier list above already survived the read
            raw = None
        if raw not in (None, ""):
            return (
                f"effort tier {tier!r} is unavailable: {malformed_tier_reason(tier, raw)}; "
                f"{inherit}"
            )
        return (
            f"effort tier {tier!r} is unavailable: no tiers are configured under "
            f"subagents.models; {inherit}. {local_missing_tier_remedy(tier)}"
        )
    try:
        raw = read_effort_tier_selectors().get(tier)
    except Exception:  # noqa: BLE001 — the tier list above already survived the read
        raw = None
    # Same wording as the launch path's refusal for a selector that is present
    # but unusable, so an operator who set ``lo: gpt-5`` (no provider) learns
    # that the KEY is there and the VALUE is wrong, not that it is missing.
    why = (
        malformed_tier_reason(tier, raw)
        if raw not in (None, "")
        else f"not configured at subagents.models.{tier}"
    )
    # The remedy only for a MISSING tier: a present-but-malformed value is fixed
    # by correcting it, and a push would not name that.
    remedy = "" if raw not in (None, "") else f". {local_missing_tier_remedy(tier)}"
    return (
        f"effort tier {tier!r} is unavailable: {why} "
        f"(configured: {describe_effort_tiers(tiers, session_model_label=session_model_label)}); "
        f"pick one of those or {inherit}{remedy}"
    )


def describe_effort_tiers(tiers: dict[str, str], *, session_model_label: str | None = None) -> str:
    """One short clause naming what each tier resolves to, for a schema
    description: ``lo → openai/gpt-5-mini, hi → anthropic/claude-opus-5``.

    The model chooses on this, so it must carry the MODEL and not just the
    label — "hi" says nothing about cost, family, or capability — while
    staying short, because a schema description is billed on every turn.

    A tier on the :data:`INHERIT_TIER_SENTINEL` is the one case where the
    stored value is NOT a model, so naming the stored value alone would
    advertise a tier without saying what it runs — the exact gap PR #635 was
    written to close. It is therefore rendered as
    ``hi → default (session model: anthropic/claude-sonnet-5-5)`` when the
    caller knows the session's model, and ``hi → default (this session's
    model)`` when it does not. Both forms keep the sentinel visible (that is
    what a reader copies back into the config) and add what it resolves to on
    this session; the bare word ``default`` never stands alone in a schema.

    ``session_model_label`` is optional because the schema builders have a
    ``ToolContext`` (which carries the label the session itself paints) while
    pure callers — a launch refusal, a test — may not. Absence degrades to
    the generic phrase, never to silence about the sentinel.

    Sentinels are grouped into ONE clause rather than repeated per tier: a
    session with all three tiers on the sentinel otherwise spends 176 cells of
    a description that is billed on every turn naming the same model three
    times. Grouping cannot hide a tier (every tier name is still listed) and it
    cannot drop the model (the group carries the one label they all resolve
    to), which is the constraint the per-tier form was introduced to satisfy.

    Which shapes are byte-identical to the previous form, exactly: the
    no-sentinel shape, and a single sentinel tier that is ALREADY LAST. The
    sentinel clause is emitted last, so a `{lo: default, hi: a/b}` config lists
    `hi` first — the order moves, the text does not otherwise change (review
    round 2, NIT 1; the earlier note claimed byte-identity for "the common
    single sentinel tier", which is looser than what holds). That is still
    enough for prompt-cache stability: a pre-delta config could not advertise a
    sentinel tier at all — the reader dropped it — so the only configs whose
    text can move are new-state ones this feature created.
    """
    parts: list[str] = []
    sentinel_tiers: list[str] = []
    for tier, selector in tiers.items():
        if is_inherit_tier_sentinel(selector):
            sentinel_tiers.append(tier)
            continue
        parts.append(f"{tier} → {selector}")
    if sentinel_tiers:
        names = ", ".join(sentinel_tiers)
        if session_model_label:
            parts.append(
                f"{names} → {INHERIT_TIER_SENTINEL} (session model: {session_model_label})"
            )
        else:
            parts.append(f"{names} → {INHERIT_TIER_SENTINEL} (this session's model)")
    return ", ".join(parts)


if TYPE_CHECKING:
    from local_operator.agent_profiles import AgentProfile
    from local_operator.harness.comms import SubagentComms
    from local_operator.harness.jobs import AsyncJobManager
    from local_operator.mcp.manager import McpManager
    from local_operator.session.session import Session

logger = logging.getLogger(__name__)

#: Bound on the in-memory child-event trajectory kept on the AsyncJob. One
#: dict per child event (JSON-shaped); the oldest entries are dropped past
#: the cap so a chatty child cannot grow a live session without limit.
TRAJECTORY_CAP = 500

#: How long a child's streamed text may sit in the relay before it is written
#: to the trajectory as one coalesced ``message_update`` row (see
#: ``_make_relay.flush_text``). 250 ms keeps the subagent page visibly
#: streaming (4 Hz) while writing ~1/50th of the rows a per-token relay did;
#: any non-text event flushes immediately, so the bound only ever delays text.
SUBAGENT_TEXT_FLUSH_S = 0.25


#: The read-only inventory a ``scout`` child is filtered down to. Allowlist,
#: not tier-filter: approval tiers drift as tools are added, and a scout's
#: promise is narrower than "nothing marked write" — it makes no local change
#: at all (browser drives the user's browser; eval executes code; both are
#: excluded by name for that reason even where a tier alone would admit them).
#: It DOES reach the network: retrieval changes nothing, and a research role
#: that cannot search the web is structurally unable to do its job.
#:
#: Kept as the FALLBACK for ``agent="scout"`` when no profile resolves (a
#: stripped install with no packaged seeds, a registry that cannot be read):
#: the read-only promise is a safety property, so it must not depend on a file
#: being present. DERIVED from :data:`~local_operator.agent_profiles.READ_ONLY_TOOLS`
#: rather than spelled out again — two hand-maintained copies of the same
#: allowlist is exactly how the packaged scout seed and this fallback came to
#: disagree about whether a scout has network access.
SCOUT_TOOL_ALLOWLIST = frozenset(READ_ONLY_TOOLS)


def _with_network_floor(
    allowed: "list[AgentTool]", available: "list[AgentTool]"
) -> "list[AgentTool]":
    """Re-admit the read-only network tools an allowlist merely failed to name.

    A role's ``tools`` list is PERSISTED — installing a seed freezes it into a
    ``tools:a,b,c`` registry tag, and ``resolve_profile`` reads the registry
    BEFORE the packaged seeds. So a role installed under an older release
    carries that release's idea of the read-only surface forever, and editing
    the shipped seed files reaches none of it. That is how ``web_search`` and
    ``web_fetch`` — session defaults since long before this floor — stayed
    invisible to every already-installed ``scout``, ``reviewer``, ``architect``
    and ``manager`` on a machine, leaving a research role to report that it had
    no network access and grep the local disk instead.

    The repair is applied HERE, at child construction, and deliberately not by
    rewriting the operator's registry rows: a profile is user data, an agent
    silently editing it would erase a deliberate edit, and a floor computed per
    launch is correct on the next launch after a seed changes rather than only
    after a migration nobody remembers to run.

    Only :data:`~local_operator.agent_profiles.READ_ONLY_NETWORK_TOOLS` is
    floored. Every write and execution denial — no ``edit``, no ``write``, no
    ``bash`` a role lacks — is untouched, which is what keeps a reviewer unable
    to modify the diff it reviews. ``available`` is the pre-filter inventory,
    so a session with web search configured off contributes nothing and the
    floor stays empty; it also cannot admit an MCP tool, since those are minted
    ``mcp__<server>_<tool>`` and can never match these two names.

    THE TRADE-OFF, stated rather than implied (review round 1, R2): a persisted
    tag list cannot distinguish "omits ``web_search`` because it predates the
    tool" from "omits it on purpose", so an operator who deliberately narrowed a
    role to keep it offline gets retrieval back, and ``agent show`` keeps
    printing the narrower list the row actually stores. That is a real change to
    user-data semantics and it is accepted here, not overlooked: the alternative
    leaves every role installed before this release permanently unable to do the
    research it exists for, and what is re-admitted is read-tier retrieval
    behind the ``web_fetch`` SSRF gate. If anyone needs the offline case, the
    fix is an explicit opt-out (a ``network: no`` frontmatter key) rather than
    inferring intent from an omission.
    """
    # Keyed by NAME, and deduped against ``missing`` as well as ``allowed``:
    # matching on a bare name means a pathological inventory holding two tools
    # called ``web_search`` would otherwise contribute both and put a duplicate
    # in the child's schema list (R3). Unreachable through the normal path,
    # cheap to make impossible.
    present = {tool.name for tool in allowed}
    floored: dict[str, AgentTool] = {}
    for tool in available:
        if tool.name in READ_ONLY_NETWORK_TOOLS and tool.name not in present:
            floored.setdefault(tool.name, tool)
    return allowed + list(floored.values())


#: Roles whose children get a WRITE-CONFINED ``bash``: reads open, writes only
#: to the child's own scratchpad, no network -- enforced by the kernel sandbox
#: in :class:`~local_operator.tools.confinement.ShellWriteConfinement`, never
#: by the command's text. A role here is a READ-ONLY role that still needs to
#: run things: two scout jobs failed because they could not run ``strings`` on
#: a binary or unpack an ``.asar`` into scratch, and fell back to an edited
#: copy of the source on GitHub. Keyed by ROLE rather than by ``bash`` being
#: in the allowlist, so a row that later syncs ``bash`` in is still wrapped;
#: and :data:`READ_ONLY_TOOLS` is left without ``bash``, so no other role
#: inherits a shell through that list. ``reviewer``/``architect``/
#: ``qa-tester`` are NOT here: they need network and write test caches.
#: The harness completion verifier is deliberately NOT here: a name in this
#: set confines EVERY session of that name, including an operator's own
#: registry role of the same name and any ``task(agent=...)`` naming it (PR
#: #3837 review R2 / QA Q1: this machine already has a ``verifier`` role that
#: needs ``gh``/``curl``). It is confined by its launch instead
#: (:attr:`ChildSurface.readonly_shell`), which only harness code can set.
READ_ONLY_SHELL_ROLES = frozenset({"scout"})


#: Supported ``ChildSurface.tool_gate`` call shapes: legacy 0-arg request-cap
#: gates (``() -> str | None``) and call-aware gates that inspect the pending
#: tool name and arguments (``(tool_name, args) -> str | None``).
ChildToolGate = ToolGate


@dataclass(frozen=True)
class ChildSurface:
    """A HARNESS-chosen bound on one child's tools, beyond its role allowlist.

    Only harness code builds one (``Session.verify_completion`` today); the
    ``task`` tool never does, so nothing a model says can widen a child here.

    ``ceiling`` is the set of names the child may hold at all, applied as the
    child's FIRST tool declaration (``Session.set_tool_inventory``), so it is
    enforced at every later inventory write -- lazy MCP discovery and the
    capability merges included -- not only on the construction-time list. It
    is intersected with the parent's own declaration when one is in force,
    so it can only narrow. It exists because a role-limited child is ALWAYS
    handed the ``web_*`` network floor (:func:`_with_network_floor`), and a
    harness-launched check must not gain a reach its launcher never had.

    ``host_tools`` are in-process tools the embedding code supplies for this
    one child (the OSWorld arm's lock-free ``inspect_command``). They join
    the declaration by name: the embedder that declared the parent's surface
    is the one handing them over, and they never enter the parent's own
    inventory, so the model that launched nothing cannot reach them.

    ``readonly_shell`` confines THIS child's ``bash`` exactly as a
    :data:`READ_ONLY_SHELL_ROLES` child's (writes only to its own scratchpad,
    no network, no shell at all without a sandbox). It rides the launch, not
    the role name, so it binds only the child the harness built -- a registry
    row or a ``task`` launch that happens to share the name is untouched.

    ``on_assistant_message(text, tool_names)`` is called synchronously from
    the child's relay at every finished assistant message. The launcher of a
    bounded child needs the answer itself, not just the job's settled
    result: a cap may cancel the job between the answer message and the
    settle, and the cancelled job's ``result_text`` is then empty (PR #3837
    round 3: a ``VERDICT: PASS`` on the request after the cap was discarded).
    The tool names say whether the message was an answer or another step;
    ``stop_reason`` says whether it was FINISHED: a provider error mid-answer
    still ends the message (``stop_reason="error"``) with its partial text,
    which must never be read as an answer (PR #3837 round 3, M1).

    ``tool_gate`` is asked before every one of the child's OWN tools runs
    (host tools gate themselves); a string refuses the call with that text as
    the tool result. A bounded launcher uses it to give the same "answer now"
    cue on its last request whichever tool the child reaches for, instead of
    cancelling a child that was never warned (round 3, m1).
    """

    ceiling: frozenset[str] | None = None
    host_tools: tuple["AgentTool", ...] = ()
    readonly_shell: bool = False
    on_assistant_message: Callable[[str, tuple[str, ...], str | None], None] | None = None
    #: Optional synchronous tool-result observer called from the child's relay
    #: on every ``ToolExecutionEndEvent`` with ``(tool_name, args, content, is_error)``.
    #: Used by the Gen 13 Independent Finisher to track reads, image blocks, and
    #: mutations in real time without parsing transcripts.
    on_tool_result: Callable[[str, dict[str, Any], list[Any], bool], None] | None = None
    tool_gate: ChildToolGate | None = None
    #: Server-owned addressing restriction for a bounded worker. It is not a
    #: model argument and is copied into the child's host ToolContext.
    send_name_only: bool = False
    #: Host tool names explicitly exempted from BOTH :attr:`tool_gate` and the
    #: child loop's scoped ``LoopConfig.tool_gate`` (e.g. Critic v5's terminal
    #: ``submit_verdict`` tool, which must always be callable on the final answer
    #: turn even when request budget caps are reached).
    ungated_host_tools: frozenset[str] = frozenset()
    # Harness evidence is real multimodal content, not base64 embedded in prose.
    # Empty by default so ordinary delegated turns retain their existing path.
    initial_images: tuple[ImageContent, ...] = ()
    require_images: bool = False
    #: Opt into a compact, self-contained system prompt carrying only the role's
    #: own instructions, compact tool list, and minimal env block (no interactive
    #: ``system.md`` boilerplate, no ``<guides>``/``<skills>``, no operator
    #: ``user_instructions``/``repo_guidance``). Used by harness-launched
    #: internal checks such as ``Session.verify_completion``.
    minimal_system_prompt: bool = False
    #: Optional 1-shot warm follow-up producer invoked inside the SAME child
    #: session right after the initial prompt completes cleanly (returning a
    #: non-empty follow-up message or ``None``). Used by Critic v2.1 to nudge an
    #: ``INCONCLUSIVE`` verifier child once while budgets remain.
    follow_up_prompt: Callable[[str], str | None] | None = None
    #: Optional loop-termination predicate polled after tool execution so a
    #: terminal host tool (such as Critic v5's ``submit_verdict``) can end the
    #: child turn cleanly without spending an extra follow-up model request.
    stop_when: Callable[[], bool] | None = None
    #: Share the parent's provider cache lineage (sticky OAuth credential &
    #: warm host affinity) when a non-pinned child stays on the parent's provider
    #: (e.g. a ``ComputerUseWorker`` running the same provider's ``mid`` tier).
    share_provider_lineage: bool = False
    #: Optional explicit static prompt-cache routing key (e.g. cold verifier
    #: static system+tools hash ``lop-cv-<16hex>``) passed as
    #: ``cache_lineage_id`` when forking the child stream so identical static
    #: child prefixes reuse warm provider cache slots across rounds and tasks.
    #: Defaults to ``None`` so standard subagents retain per-session UUID keys.
    prompt_cache_key: str | None = None
    #: Optional pure request-only context transform chained inside
    #: ``Session._compose_transform_context`` (e.g. rolling observation
    #: compaction for ``ComputerUseWorker`` children without mutating stored
    #: transcript rows).
    transform_context: Callable[[list[Any]], list[Any]] | None = None

    @property
    def host_tool_names(self) -> frozenset[str]:
        return frozenset(tool.name for tool in self.host_tools)

    def declaration(self, parent_declared: "frozenset[str] | None") -> "frozenset[str] | None":
        """The child's first declaration, or ``None`` to inherit as before."""

        if self.ceiling is None:
            if parent_declared is None or not self.host_tools:
                return parent_declared
            return frozenset(parent_declared) | self.host_tool_names
        base = frozenset(self.ceiling)
        if parent_declared is not None:
            base &= frozenset(parent_declared)
        return base | self.host_tool_names


def is_readonly_shell_role(*names: "str | None") -> bool:
    """Whether any of ``names`` is a :data:`READ_ONLY_SHELL_ROLES` role.

    THE one predicate for "this session is a scout", read by BOTH places a
    scout can come into being: a delegated child (:func:`_readonly_shell_root`)
    and a profile attached to a session that already exists
    (``Session._apply_readonly_shell_role``, reached from ``lop exec
    --profile``, the ``sessions`` tool's spawn, mesh ``--profile``, the SDK and
    ``/agent``). Round 1 of PR #2987 found the second path missing: a
    top-level ``lop exec --profile scout`` got the seed's ``bash`` UNWRAPPED
    and, unattended, auto-approved. One predicate so the two cannot drift.
    """

    return any(name in READ_ONLY_SHELL_ROLES for name in names if name)


def readonly_shell_write_root(
    scratchpad: "Path | str | None", *, unavailable: "str | None"
) -> "str | None":
    """The write root a confined session's shell gets, or ``None`` for NO shell.

    ``scratchpad`` is the session's own ``scratchpad://`` root and
    ``unavailable`` the host's sandbox answer (whichever spelling the caller
    can afford: the awaited probe on the async child path, the known-so-far
    answer on the synchronous attach path). No scratchpad (an agent
    directory) or no sandbox means no shell: a read-only role's shell runs
    sandboxed or not at all.
    """

    if scratchpad is None or unavailable is not None:
        return None
    return str(scratchpad)


async def _readonly_shell_root(
    *,
    agent: str,
    profile: "AgentProfile | None",
    parent_session: "Session",
    session_dir: "Path",
    surface: "ChildSurface | None" = None,
) -> "tuple[bool, str | None]":
    """Whether this child is write-confined, and its shell root if it may HAVE one.

    Returns ``(confined, root)``. ``confined`` is True for a
    :data:`READ_ONLY_SHELL_ROLES` child -- by launch name (the no-profile
    fallback), by resolved profile name (a ``team:`` launch carries
    ``team:<name>`` as ``agent``) -- and for ANY descendant of a write-confined
    session, which is the sticky-downward rule ``confinement_root`` follows:
    a child that was not confined would be the bypass. The parent may be a
    top-level session a scout profile was ATTACHED to, which carries
    ``_readonly_shell`` even when it got no shell root (no scratchpad, no
    sandbox). Scouts drop ``task`` today, so the descendant arm is belt and
    braces.

    ``root`` is the child's own scratchpad when the host can enforce the
    sandbox, else ``None`` -- and ``confined`` with ``root=None`` means the
    child gets NO shell (see :func:`_with_readonly_shell_floor`). Never the
    parent's scratchpad: a descendant writes into its own, as ``bash``'s
    scratchpad export already guarantees for ordinary children. ASYNC because
    the host's first sandbox probe is a spawn, run off the event loop
    (review round 1 R4).
    """
    from local_operator.scratchpad import scratchpad_root
    from local_operator.tools.confinement import shell_sandbox_unavailable_reason_async

    confined = (
        is_readonly_shell_role(agent, profile.name if profile is not None else None)
        # A harness launch's own confinement (``ChildSurface``), keyed on the
        # launch so no same-named registry role inherits it.
        or bool(surface is not None and surface.readonly_shell)
        or bool(getattr(parent_session, "_shell_write_root", None))
        or bool(getattr(parent_session, "_readonly_shell", False))
    )
    if not confined:
        return False, None
    root = readonly_shell_write_root(
        scratchpad_root(session_dir), unavailable=await shell_sandbox_unavailable_reason_async()
    )
    return True, root


def readonly_shell_floor_names(
    names: "Iterable[str]", *, shell_root: str | None
) -> tuple[str, ...]:
    """``names`` with the write-confined shell floor applied: THE one rule.

    With a ``shell_root`` (the host can enforce the sandbox) ``bash`` is
    ensured; without one it is removed, even when ``names`` lists it. Order is
    kept and ``bash`` is appended last when added.

    One rule for every place a confined session's tool NAMES are decided, so
    they cannot drift: the delegated child's allowlist (:func:`run_subagent`
    builds and pins from it), the child's built inventory
    (:func:`_with_readonly_shell_floor`), and a profile ATTACHED top-level
    (``Session._apply_readonly_shell_role``), whose names become the unattended
    ``lop exec --profile`` declaration. That last one is why this is a
    name-level function: before it existed the top-level declaration was the
    raw stored row, so a scout installed before the shell got no ``bash`` at
    top level while the same row delegated got one.
    """
    floored = tuple(name for name in names if name != "bash" or shell_root is not None)
    if shell_root is not None and "bash" not in floored:
        floored = (*floored, "bash")
    return floored


#: Attribute stamped on ``_gated_tool`` wrapper callables holding the bound gate
#: identity so MCP tools wrapped inside :func:`_child_mcp_wiring` are never
#: double-wrapped during child construction.
_SURFACE_TOOL_GATE_ATTR = "_lop_surface_tool_gate"

_tool_gate_accepts_call_info = tool_gate_accepts_call_info


def _gated_tool(tool: "AgentTool", gate: ChildToolGate) -> "AgentTool":
    """``tool`` refusing (``is_error``, the gate's text) whenever ``gate``
    returns a string; see :attr:`ChildSurface.tool_gate`.

    Idempotent for the same ``gate`` callable so MCP tools wrapped inside
    :func:`_child_mcp_wiring` (initial selection, deferred fallback resolution,
    and over-cap activation) are never double-wrapped during child setup.
    """
    if getattr(tool.execute, _SURFACE_TOOL_GATE_ATTR, None) is gate:
        return tool

    inner = tool.execute
    accepts_call_info = _tool_gate_accepts_call_info(gate)

    async def execute(  # type: ignore[no-untyped-def]
        tool_call_id, args, signal=None, on_update=None, context: Any = None
    ):
        refusal = invoke_tool_gate(
            gate,
            tool.name,
            args,
            accepts_call_info=accepts_call_info,
        )
        if refusal is not None:
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=tool.name,
                content=[TextContent(text=refusal)],
                is_error=True,
            )
        return await inner(tool_call_id, args, signal, on_update, context)

    setattr(execute, _SURFACE_TOOL_GATE_ATTR, gate)
    return tool.model_copy(update={"execute": execute})


def _with_readonly_shell_floor(
    allowed: "list[AgentTool]", available: "list[AgentTool]", *, shell_root: str | None
) -> "list[AgentTool]":
    """Add or STRIP ``bash`` for a write-confined child; fail closed.

    Applied only to children :func:`_readonly_shell_root` marks confined, on
    BOTH the profile path and the no-profile scout fallback, modelled on
    :func:`_with_network_floor` and for the same reason: an installed scout's
    tool list is frozen in its registry tag and seed sync holds tool changes
    back on purpose, so a floor computed per launch is how this reaches
    machines that installed the scout before it had a shell.

    With a root (the host can enforce the sandbox): ``bash`` is added from
    ``available`` if the allowlist did not name it. Without one: ``bash`` is
    REMOVED even when the stored row lists it -- a read-only role's shell can
    run sandboxed or not at all, and ``execute_bash`` would refuse every call
    anyway; withholding the schema saves the model discovering that one
    refused command at a time. The decision is
    :func:`readonly_shell_floor_names`'s; this only maps it onto tool objects.
    """
    if "bash" not in readonly_shell_floor_names(
        (tool.name for tool in allowed), shell_root=shell_root
    ):
        return [tool for tool in allowed if tool.name != "bash"]
    if any(tool.name == "bash" for tool in allowed):
        return allowed
    bash = next((tool for tool in available if tool.name == "bash"), None)
    return allowed + [bash] if bash is not None else allowed


#: The tools that OBSERVE or await a background job and spawn nothing. Kept for
#: any session whose ``bash`` can background (:func:`_can_background`): the
#: ``background=true`` receipt tells the model to follow up with them, so a
#: shell that can background without them strands its own jobs. Read by both
#: the delegated child's prune (:func:`run_subagent`) and a top-level scout's
#: floored declaration (``Session._apply_readonly_shell_role``).
BACKGROUND_OBSERVER_TOOLS = frozenset({"jobs", "wait"})


def _can_background(tools: "list[AgentTool]") -> bool:
    """Whether this toolset can PRODUCE a background job.

    Only ``bash`` spawns background jobs, and only while its schema still
    carries the ``background`` parameter. A toolset with no such ``bash`` (a
    scout, an allowlist that omits it) cannot register a job, so it has
    nothing for ``jobs`` to observe. Deriving the answer from the actual
    schema — rather than hard-coding which roles background — is what keeps
    the ``jobs``-retention rule below tied to reality if the bash schema or a
    role's allowlist later changes.
    """
    bash = next((tool for tool in tools if tool.name == "bash"), None)
    if bash is None:
        return False
    return "background" in bash.parameters.get("properties", {})


#: Preamble stamped onto a scout prompt when no profile resolves. The tool
#: filter enforces the letter; this states the intent, so the scout REPORTS
#: rather than trying to route around its missing tools.
SCOUT_PREAMBLE = (
    "[scout mode: you are a READ-ONLY research agent. Investigate, read, "
    "search the workspace and the web, and report findings with evidence "
    "(file:line locally, a URL remotely); you cannot edit or write files. If "
    "you have `bash`, it is sandboxed: it reads anywhere but writes only to "
    "your scratchpad and has no network. Your final message is the "
    "deliverable.]\n\n"
)


def _specialist_instructions(agent: str, parent_session: "Session") -> str:
    """A non-role agent's own system_prompt.md, or ''."""
    if not agent or agent in {"task", "scout"}:
        return ""
    authority = getattr(parent_session, "_team_authority", None)
    if authority is not None:
        return authority.roles[agent][2]
    registry = getattr(parent_session, "agent_registry", None)
    if registry is None or not hasattr(registry, "get_agent_by_name"):
        return ""
    try:
        from local_operator.agent_profiles import is_specialist

        row = registry.get_agent_by_name(agent)
        if row is None or not is_specialist(row):
            # The registry also contains ordinary persistent chat agents. Their
            # prompts can carry private user context and must never be injected
            # into a delegated child merely because its name was supplied.
            return ""
        return (registry.get_agent_system_prompt(row.id) or "").strip()
    except Exception:  # noqa: BLE001 — guidance is enrichment
        logger.warning("could not read specialist instructions for %r", agent)
        return ""


def _resolve_role(agent: str, parent_session: "Session") -> "AgentProfile | None":
    """The profile for ``agent``, or None for a plain full child.

    ``"task"`` is the no-role default and never resolves, so the common launch
    pays no registry lookup at all. Anything else is looked up in the
    operator's registry first and then in the packaged starters, which is what
    lets ``task(agent="reviewer")`` work on a machine where nobody has authored
    a reviewer while still preferring the operator's own once they have.

    Never raises: an unresolvable role degrades to a full child, because the
    parent already decided the work should happen and a typo in a role name is
    not a reason to lose the delegation.
    """

    if not agent or agent == "task":
        return None
    authority = getattr(parent_session, "_team_authority", None)
    if authority is not None:
        from local_operator.agent_profiles import with_delivery_pointer

        profile = authority.roles[agent][1]
        return with_delivery_pointer(profile) if profile is not None else None
    try:
        from local_operator.agent_profiles import resolve_profile, with_delivery_pointer

        profile = resolve_profile(agent, registry=getattr(parent_session, "agent_registry", None))
        # Same delivery pointer as top-level attach, never persisted.
        return with_delivery_pointer(profile) if profile is not None else None
    except Exception:  # noqa: BLE001 - role guidance is enrichment, not a gate
        logger.warning("could not resolve agent role %r; launching a full child", agent)
        return None


class TeamLaunchError(Exception):
    """A launch named a team it cannot run (BEN-7-D2/D3).

    Raised BEFORE a job is registered, so ``execute_task``'s existing
    launcher-failure path reports it by name and no child exists. The
    alternative it replaces was a silent generic child told "you are
    team:pod" (BEN-1 N3), which looked like delegation and was not.
    """


#: Default ceiling on how deep a TEAM-bearing tree may launch (BEN-7-D3).
#: Depth counts hops below the top session: the top is 0, its ``task``
#: children are 1. Measured basis: 1,505 of 1,546 child sessions were depth 1,
#: 33 depth 2, and the only depth-3/4 chain was a probe. Only trees with a team
#: somewhere are capped; a team-less tree keeps today's unbounded behaviour.
DEFAULT_MAX_TEAM_DEPTH = 3

#: The ``task`` ``agent`` prefix that starts another team's manager.
TEAM_LAUNCH_PREFIX = "team:"

#: Where a top session's launches report. A depth-1 child has no parent job.
TOP_SESSION_REPORTS_TO = "the operator's top session"


def read_max_team_depth(root: "Path | None" = None) -> int:
    """``subagents.max_team_depth``, clamped to ``1..MAX_ORG_DEPTH``.

    Read at launch, like the tier selectors, so an edit applies live. Never
    raises: a corrupt config must cost the operator the configured value, not
    the delegation, so anything unusable means the default.
    """
    from local_operator.config import ConfigManager
    from local_operator.teams import MAX_ORG_DEPTH

    try:
        config = ConfigManager(root if root is not None else config_dir())
        raw = config.get_config_value("subagents", None)
        value = raw.get("max_team_depth") if isinstance(raw, dict) else None
        if value is None or isinstance(value, bool):
            return DEFAULT_MAX_TEAM_DEPTH
        return max(1, min(MAX_ORG_DEPTH, int(value)))
    except Exception:  # noqa: BLE001 — a bad value must not fail a launch
        logger.warning("subagents.max_team_depth is unreadable; using the default")
        return DEFAULT_MAX_TEAM_DEPTH


@dataclass(frozen=True)
class LaunchTarget:
    """What one launch resolves to: the single contract from the ``task`` tool
    through ``run_subagent`` and ``_build_child_session`` to ``comms.resume``
    (BEN-7-D1). Every later launch feature goes through it."""

    #: The role the child RUNS as (a ``team:`` launch runs as the sub-team's
    #: manager), used for the profile, the preamble and the model tier.
    role: str
    #: The team whose text the child carries, or None.
    team: Any
    #: Team ids from the top down. Stamped rather than derived from comms
    #: ancestry, because the registry evicts settled records and an evicted
    #: ancestor would undercount depth and fail the cap open (D1 (b)).
    team_lineage: tuple[str, ...]
    depth: int
    reports_to: str
    is_team_launch: bool
    #: The team whose ``team.yml`` NAMES this slot -- the PARENT's active team,
    #: which is where a member override is looked up. Not ``team``: a
    #: ``team:pod`` launch has ``team`` = pod (the roster the child carries),
    #: while the override that moved it lives on pod's slot in the PARENT's
    #: roster. Derived, never persisted: a resume re-derives it from the carried
    #: ``team_lineage`` (see ``resolve_launch_target``), so an edited override
    #: reaches the resumed child rather than being frozen at its birth.
    #: ``None`` when the launch has no roster at all (no active team).
    roster: Any = None
    authority: Any = None
    #: Why a live tier/effort edit for THIS slot was held back on a bound
    #: session (``move_team.live_member_roster``). ``run_subagent`` puts it on
    #: the job so the launch/resume receipt shows it beside ``[selection: ...]``.
    selection_notes: tuple[str, ...] = ()
    #: The team that is NOT attached above this launch (see
    #: :func:`detached_team_name`), or ``""``. Stamped on the child as
    #: ``_detached_team`` so the child's own launches and resumes keep team
    #: launches paused too: a teamless child of a detached session must not
    #: regain a team from the live registry one level down.
    detached_team: str = ""
    #: Set only on a TEAMLESS RESUME of a child that may have run under a
    #: team brief: drives the one-time notice in its first resumed turn
    #: (:func:`_effective_prompt`) and the ``resumed teamless`` line on the
    #: parent's hub receipt and listing. Kept apart from ``teamless_from``
    #: because a legacy record does not know its birth team, and such a child
    #: still replays whatever brief it was born with.
    teamless: bool = False
    #: The team the child was born under and now runs without, as recorded;
    #: ``""`` when the record does not say (the notice then uses generic copy).
    teamless_from: str = ""
    #: On ANY resume under a detached parent: the record's own BIRTH team,
    #: lineage and depth, exactly as stored (``CarriedLaunch.recorded``). The
    #: continuation is registered with these, not with this target's teamless
    #: launch facts, so they survive even when the roster cap evicts the
    #: predecessor before ``SubagentComms.attach`` could fold them over; a
    #: resume after the operator re-attaches re-enters that birth team.
    birth: tuple[str, tuple[str, ...], int] | None = None


def inherits_bound_team_authority(agent: str, target: LaunchTarget) -> bool:
    return agent == "task" and not target.is_team_launch and target.authority is not None


def team_slot_name(agent: str, is_team_launch: bool) -> str | None:
    """The roster SLOT a launching ``agent`` token names, for a team slot.

    A ``team:pod`` launch resolves its ROLE to pod's manager (that is what the
    child runs as), but the override belongs to the slot that NAMED it -- pod
    -- so the member lookup needs the slot's own name. ``None`` for an agent
    slot, whose role IS its slot name. ``agent`` may be the bare roster name
    (a team slot addressed without the prefix) and may differ in case from the
    stored slot, which is why the lookup that consumes this casefolds.
    """
    if not is_team_launch:
        return None
    token = (agent or "").strip()
    if token.lower().startswith(TEAM_LAUNCH_PREFIX):
        token = token[len(TEAM_LAUNCH_PREFIX) :].strip()
    return token or None


@dataclass(frozen=True)
class CarriedLaunch:
    """What a resume carries forward from the child's record (BEN-7-D1).

    ``comms.resume`` rebuilds against a session that may not be the child's
    real parent, so the team, lineage and depth the child was born with cannot
    be re-derived there and ride the record instead, like ``restricted``.
    """

    team_name: str
    team_lineage: tuple[str, ...]
    depth: int
    reports_to: str
    #: The record's team, lineage and depth AS STORED, before the legacy
    #: fallback in ``SubagentComms._carried_launch`` fills an unknown depth
    #: (0) from the live ancestry. A teamless resume re-registers these
    #: verbatim (``LaunchTarget.birth``), so "unknown" stays unknown and a
    #: later resume derives it exactly as it would have. ``None``: the three
    #: fields above are already the stored ones.
    recorded: tuple[str, tuple[str, ...], int] | None = None


def _session_lineage(session: "Session") -> tuple[str, ...]:
    """A session's team lineage. A child carries a stamp; the top session's is
    its attached team alone, or nothing."""
    stamped = getattr(session, "_team_lineage", None)
    if stamped is not None:
        return tuple(stamped)
    team = getattr(session, "active_team", None)
    team_id = getattr(team, "id", None) if team is not None else None
    return (str(team_id),) if team_id else ()


def _session_depth(session: "Session") -> int:
    depth = getattr(session, "_delegation_depth", 0)
    return depth if isinstance(depth, int) and depth >= 0 else 0


def lookup_team(session: "Session", name: str) -> Any:
    """The registered team called ``name`` (the registry casefolds), or None.

    None also covers "no registry" and an unreadable one: the caller turns it
    into a named ``unknown team`` error rather than a generic child.
    """
    authority = getattr(session, "_team_authority", None)
    if authority is not None:
        return authority.teams.get(name.casefold())
    registry = getattr(session, "team_registry", None)
    if registry is None or not hasattr(registry, "get_team_by_name"):
        return None
    try:
        return registry.get_team_by_name(name)
    except Exception:  # noqa: BLE001 — the caller turns None into a named error
        logger.warning("could not look up team %r", name, exc_info=True)
        return None


def describe_reports_to(team_name: str, role: str, job_id: str | None) -> str:
    """``"<team> <role> (job <id>)"`` for a parent, or the top session (D2).

    ``role`` is the role the parent RUNS as: a ``team:pod`` parent is pod's
    manager, which is the name a child should report to.
    """
    if not job_id:
        return TOP_SESSION_REPORTS_TO
    head = f"{team_name} {role or 'task'}" if team_name else (role or "task")
    return f"{head} (job {job_id})"


def _parent_reports_to(parent_session: "Session") -> str:
    job_id = getattr(parent_session, "_job_id", None)
    if not job_id:
        return TOP_SESSION_REPORTS_TO
    role = "task"
    team = getattr(parent_session, "active_team", None)
    comms = getattr(parent_session, "subagent_comms", None)
    node = comms.node(job_id) if comms is not None and hasattr(comms, "node") else None
    if node is not None and getattr(node, "agent_role", ""):
        role = str(node.agent_role)
    if role.lower().startswith(TEAM_LAUNCH_PREFIX) and team is not None:
        role = str(getattr(team, "manager", role))
    team_name = str(getattr(team, "name", "") or "") if team is not None else ""
    return describe_reports_to(team_name, role, job_id)


def _team_slot_kinds(team: Any, name: str) -> set[str]:
    kinds: set[str] = set()
    for member in getattr(team, "members", None) or ():
        if str(getattr(member, "role", "")) == name:
            kinds.add(str(getattr(member, "kind", "agent")))
    return kinds


def _bound_team_authority(session: "Session") -> Any:
    from local_operator.network.move_team import TeamAuthority

    value = getattr(session, "_team_authority", None)
    return value if isinstance(value, TeamAuthority) else None


def detached_team_name(session: Any) -> str:
    """The team that is not attached above ``session``, or ``""``.

    A session is DETACHED when its team restore was refused (definition
    changed, or its recorded authority could not be verified): it holds no
    authority and records the team it could not attach in
    ``_unresolved_team``. A child built under a detached session inherits
    the name as ``_detached_team`` (see :class:`LaunchTarget`).

    The detach withholds the team's authority on purpose, so nothing below
    it may regain that authority from the live registry: the live definition
    is exactly what the restore refused to trust. A never-teamed session has
    neither attribute and answers ``""``, keeping today's behaviour.
    """
    if getattr(session, "_team_authority", None) is not None:
        return ""
    for attr in ("_unresolved_team", "_detached_team"):
        name = getattr(session, attr, "")
        if isinstance(name, str) and name:
            return name
    return ""


def shown_team_name(name: str) -> str:
    """``name`` as it may appear in model- or parent-facing copy, else ``""``.

    The unresolved team comes from ``attachment.json`` (another device, or a
    hand edit) and a birth team from the roster sidecar, so neither is a
    validated name. The bound is the one the session's own restore notice
    applies to the same input (``session.session._NOTICE_NAME_RE``); a name
    outside it (multiline, control characters, oversized) answers ``""`` and
    the caller uses generic copy, so the raw value is never rendered.
    """
    from local_operator.session.session import plain_notice_name

    return plain_notice_name(name)


def team_launch_paused_message(team: str) -> str:
    """Why a ``team:`` launch is refused under a detached session, and what works."""
    from local_operator.divergence import UNRECORDED_DETACHED_TEAM

    if team == UNRECORDED_DETACHED_TEAM:
        # A reopened child whose ``origin.json`` exists but could not be read:
        # it may have been built under a detached session, so it fails closed.
        return (
            "this session's team restriction record could not be read, so team launches "
            "are paused until the operator attaches a team with /team; plain role "
            "launches still work"
        )
    shown = shown_team_name(team)
    if not shown:
        return (
            "this session's team isn't attached here, so team launches are paused until "
            "the operator re-attaches it with /team; plain role launches still work"
        )
    return (
        f"team '{shown}' isn't attached here, so team launches are paused until the "
        f"operator re-attaches it with /team {shown}; plain role launches still work"
    )


def teamless_resume_refused_message(team: str, agent: str) -> str:
    """Why a recorded child cannot resume teamless, and what to do instead.

    Only a child that LED a team (a carried ``team:`` launch) lands here: it
    exists to run that team, and without its brief and roster a resume would
    be a manager with nothing to manage. A fresh plain-role launch is the
    remedy that works now; re-attaching is the other one, not the only one.
    """
    # ``agent`` is the RECORDED ``team:<name>`` role (roster sidecar), so it
    # gets the same bound as the team name rather than verbatim rendering.
    sub = agent[len(TEAM_LAUNCH_PREFIX) :] if agent.lower().startswith(TEAM_LAUNCH_PREFIX) else ""
    who = f"{TEAM_LAUNCH_PREFIX}{shown_team_name(sub)}" if shown_team_name(sub) else "This child"
    shown = shown_team_name(team)
    where = f"team '{shown}' isn't" if shown else "this session's team isn't"
    remedy = f"/team {shown}" if shown else "/team"
    return (
        f"{who} led a team of its own, which cannot run while {where} "
        "attached here; launch a fresh 'task' (or a plain role) for the work instead. "
        f"Team launches stay paused until the operator re-attaches with {remedy}"
    )


#: The one-time notice at the head of a TEAMLESS resume's first turn. The
#: replayed transcript still holds the team brief the child was born with, so
#: without this the child would keep following remembered team rules as if
#: they were current. Model-facing, so English.
TEAMLESS_RESUME_NOTICE = (
    "[team notice: you now run without {born}'s brief. {team} is not "
    "attached on your parent, so this resume carries no team brief and no roster. "
    "Team instructions earlier in this conversation are no longer current: do not "
    "act on them as if they were, and do not launch team: subagents (team launches "
    "are paused until the operator re-attaches the team).]\n\n"
)


def teamless_resume_notice(born: str, team: str) -> str:
    """:data:`TEAMLESS_RESUME_NOTICE` for ``born`` (birth) and ``team`` (detached).

    Either name may be unknown (a legacy record has no birth team; an
    unreadable child marker has no detached team) or malformed; each then
    reads generically ("your former team", "Your parent's team"), never raw.
    """
    shown_born, shown_team = shown_team_name(born), shown_team_name(team)
    return TEAMLESS_RESUME_NOTICE.format(
        born=f"team {shown_born}" if shown_born else "your former team",
        team=f"Team {shown_team}" if shown_team else "Your parent's team",
    )


def _require_roster_slot(roster: Any, name: str, *, kind: str) -> None:
    # A live registry key outside the recorded graph is not evidence that the
    # source could delegate to it. Explicit local /team reattach records the
    # changed roster and is the remedy, rather than silently granting the slot.
    if kind == "agent" and name == "task":
        return
    if kind == "team":
        matched = any(
            slot.kind == "team" and slot.role.casefold() == name.casefold()
            for slot in getattr(roster, "members", ())
        )
    else:
        matched = kind in _team_slot_kinds(roster, name)
    if not matched:
        raise TeamLaunchError(f"{name!r} is outside the recorded roster; re-attach via /team")


def resolve_launch_target(
    agent: str,
    parent_session: "Session",
    *,
    carried: CarriedLaunch | None = None,
) -> LaunchTarget:
    """Resolve one ``task`` launch to the team and depth its child runs under.

    Raises :class:`TeamLaunchError` for an unknown team, a counted launch, a
    manager that cannot delegate, a cycle, or a fresh launch past the depth
    cap (a resume keeps its recorded depth) — never a silent generic child
    (BEN-1 N3).

    Under a DETACHED parent (:func:`detached_team_name`) team launches are
    paused (a ``team:`` launch raises) and a resume comes back TEAMLESS, as a
    fresh launch of its role would: the detach withholds the team's
    authority, and neither path may regain it from the live registry.
    """
    agent = agent or "task"
    parent_team = getattr(parent_session, "active_team", None)
    authority = getattr(parent_session, "_team_authority", None)
    sub_name = ""
    if agent.lower().startswith(TEAM_LAUNCH_PREFIX):
        sub_name = agent[len(TEAM_LAUNCH_PREFIX) :].strip()
        if not sub_name:
            raise TeamLaunchError(f"invalid team launch {agent!r}: no team name")
        if ":" in sub_name:
            raise TeamLaunchError(
                f"{agent!r} names a count; launch one "
                f"'{TEAM_LAUNCH_PREFIX}{sub_name.split(':', 1)[0]}' per copy"
            )
    elif (
        carried is None
        and parent_team is not None
        and _team_slot_kinds(parent_team, agent) == {"team"}
    ):
        # (Not on resume: a bare-name team launch was recorded as
        # ``team:<name>``, so a carried bare name is always an agent launch.)
        # Bare name: a team launch ONLY when the roster's slot of that name is
        # a team and no agent slot shares it; a clash stays an agent launch,
        # exactly as today, so depth-1 meaning cannot shift (D2 (d)).
        sub_name = agent

    detached = detached_team_name(parent_session)
    if carried is not None:
        if detached:
            # TEAMLESS RESUME. The parent's team is detached, so its authority
            # is withheld; re-entering the child's birth team here would read
            # that team from the LIVE registry (``lookup_team``) and skip the
            # roster/depth checks below (they need authority), regaining what
            # the detach withheld. Instead the child resumes exactly as a
            # fresh launch of its role from this parent would run: no team,
            # no roster, the parent's lineage and depth, and refused only
            # where that fresh launch would be refused.
            if sub_name:
                raise TeamLaunchError(teamless_resume_refused_message(detached, agent))
            fresh = resolve_launch_target(agent, parent_session)
            birth = carried.recorded or (carried.team_name, carried.team_lineage, carried.depth)
            born, _lineage, born_depth = birth
            # "Resumed teamless" (notice + listing) whenever the child may have
            # run under a brief: a known birth team, OR a legacy record
            # (depth 0 = unknown) whose replayed launch row can still hold one.
            # Only a record that says it was born teamless needs neither.
            return replace(
                fresh,
                teamless=bool(born) or born_depth <= 0,
                teamless_from=born,
                birth=(born, tuple(_lineage), born_depth),
            )
        # A resume re-enters the team the child was BORN under, at the depth
        # its record carries. Checks that guarded its original launch are not
        # re-run: it already exists. That includes the depth cap — a child
        # recorded at depth N resumes at N even after the operator lowers
        # ``subagents.max_team_depth`` below it, and only its FURTHER launches
        # are capped (the ``if lineage:`` check below). Refusing the resume
        # instead would strand work that already exists; a resume is recovery,
        # not a new launch.
        team = None
        if carried.team_name:
            if parent_team is not None and getattr(parent_team, "name", "") == carried.team_name:
                team = parent_team
            else:
                team = lookup_team(parent_session, carried.team_name)
            if team is None:
                raise TeamLaunchError(
                    f"team {carried.team_name!r} this subagent ran under no longer exists"
                )
        role = str(team.manager) if sub_name and team is not None else agent
        held: list[str] = []
        roster = _carried_roster(parent_session, carried, bool(sub_name), team, notes=held)
        if authority is not None:
            # An orphan generic child cannot reconstruct the narrower
            # inventory of its missing real parent from the root session.
            orphan_generic = (
                not sub_name
                and role == "task"
                and (carried.depth != _session_depth(parent_session) + 1)
            )
            if team is None or not 1 <= carried.depth <= authority.max_depth or orphan_generic:
                raise TeamLaunchError("recorded delegation does not match; re-attach via /team")
            _require_roster_slot(roster, sub_name or role, kind="team" if sub_name else "agent")
            if sub_name:
                profile = _resolve_role(role, parent_session)
                if (
                    team.name.casefold() != sub_name.casefold()
                    or role == "scout"
                    or (profile and not profile.may_delegate)
                ):
                    raise TeamLaunchError(f"delegated manager for team {sub_name!r} is unavailable")
        return LaunchTarget(
            role=role,
            team=team,
            team_lineage=tuple(carried.team_lineage),
            depth=carried.depth,
            reports_to=carried.reports_to or TOP_SESSION_REPORTS_TO,
            is_team_launch=bool(sub_name),
            roster=roster,
            authority=authority,
            selection_notes=_slot_notes(held, sub_name or role),
        )

    if sub_name and detached:
        # Team launches are paused while a team is not attached: with no
        # authority the roster and cycle checks below are skipped and
        # ``lookup_team`` would hand the child the LIVE registry's brief and
        # roster -- including the very definition the restore refused. Plain
        # role launches stay teamless and keep working.
        raise TeamLaunchError(team_launch_paused_message(detached))
    if authority is not None:
        _require_roster_slot(parent_team, sub_name or agent, kind="team" if sub_name else "agent")
    depth = _session_depth(parent_session) + 1
    parent_lineage = _session_lineage(parent_session)
    if sub_name:
        sub = lookup_team(parent_session, sub_name)
        if sub is None:
            raise TeamLaunchError(f"unknown team {sub_name!r}")
        role = str(sub.manager)
        if role == "scout":
            raise TeamLaunchError(f"team {sub.name!r} manager {role!r} cannot delegate")
        profile = _resolve_role(role, parent_session)
        if profile is not None and not profile.may_delegate:
            # Never force ``task`` onto a non-delegating role to make the
            # launch work (frozen rule; D2 (b)).
            raise TeamLaunchError(f"team {sub.name!r} manager {role!r} cannot delegate")
        if sub.id in parent_lineage:
            names = _lineage_names(parent_session, parent_lineage)
            raise TeamLaunchError(
                f"cycle: team {sub.name!r} is already above this session ({' > '.join(names)})"
            )
        team: Any = sub
        lineage = parent_lineage + (str(sub.id),)
    else:
        role = agent
        team = parent_team
        lineage = parent_lineage
    if lineage:
        cap = read_max_team_depth()
        if authority is not None:
            cap = min(cap, authority.max_depth)
        if depth > cap:
            raise TeamLaunchError(
                f"depth cap: this launch would be depth {depth}; "
                f"subagents.max_team_depth is {cap}"
            )
    held_fresh: list[str] = []
    return LaunchTarget(
        role=role,
        team=team,
        team_lineage=lineage,
        depth=depth,
        reports_to=_parent_reports_to(parent_session),
        is_team_launch=bool(sub_name),
        # BOTH branches: the override lives on the slot that named this launch,
        # and that slot is on the PARENT's roster -- which for a ``team:pod``
        # launch is not ``team`` (pod). Read FRESH, not from the attached object:
        # see :func:`_reread_roster`.
        roster=_reread_roster(
            parent_session,
            str(getattr(parent_team, "name", "") or ""),
            parent_team,
            notes=held_fresh,
        ),
        authority=authority,
        # Evaluated after ``roster=`` above filled ``held_fresh`` (keyword
        # arguments are evaluated left to right).
        selection_notes=_slot_notes(held_fresh, sub_name or role),
        detached_team=detached,
    )


def _slot_notes(reasons: list[str], slot: str) -> tuple[str, ...]:
    """The held-back reasons that concern THIS launch's slot.

    ``live_member_roster`` reports every edited slot of the roster (each reason
    reads ``team '<t>' slot '<role>': ...``), while a launch receipt should name
    only what moved -- or failed to move -- the child it launched. Casefolded,
    the same rule the roster lookup uses.
    """
    marker = f" slot {slot.casefold()!r}:"
    return tuple(reason for reason in reasons if marker in reason.casefold())


def _reread_roster(
    parent_session: "Session", name: str, fallback: Any, *, notes: list[str] | None = None
) -> Any:
    """The registry's CURRENT copy of the roster named ``name``, else ``fallback``.

    WHY this is not just ``session.active_team``: that object is assigned once,
    in ``attach_team``, and nothing refreshes it -- an edit through
    ``update_team`` stages a detached candidate, so the attached object keeps
    the roster as it was when the session attached the team. Every other reader
    of the override (the resume, the desktop ``/effective``) reads the registry,
    so a launch that used the snapshot would disagree with them about the model
    a child runs on -- display-versus-launch drift, on a COST pin, until the
    next ``/team`` re-attach. The P3 editor's whole loop is "edit the override,
    then the next launch uses it".

    One registry read per launch, the same cost the row pin already pays
    (``_row_effort_tier`` calls ``refresh_now``).

    ``fallback`` covers the cases where the registry cannot answer at all -- a
    reduced host with no registry, an unreadable row -- where the attached
    object is still the best available answer and is what every path used
    before.
    """
    if not name:
        return fallback
    authority = _bound_team_authority(parent_session)
    if authority is not None:
        # A bound session: tool authority stays the attach-time snapshot, and
        # only a tier/effort edit the binding already authorizes is read live
        # (``move_team.live_member_roster`` owns the rules and the ceiling).
        snapshot = authority.teams.get(name.casefold(), fallback)
        return _live_tiers_over(parent_session, authority, snapshot, name=name, notes=notes)
    try:
        found = lookup_team(parent_session, name)
    except Exception:  # noqa: BLE001 — an unreadable registry falls back
        logger.debug("could not re-read roster %r", name, exc_info=True)
        return fallback
    return found if found is not None else fallback


def _live_tiers_over(
    parent_session: "Session",
    authority: Any,
    snapshot: Any,
    *,
    name: str = "",
    team_id: str = "",
    notes: list[str] | None = None,
) -> Any:
    """``snapshot`` with any AUTHORIZED live tier/effort edit applied.

    ``notes`` collects the held-back reasons for the caller to SURFACE (the
    launch receipt's ``[selection: ...]``): a log line alone is not where the
    operator sees which model a child got.


    The registry read only supplies candidate values; whether any is taken is
    decided against the snapshot by :func:`move_team.live_member_roster`. A
    held-back edit is logged with its reason, the same channel the registry
    uses for an override it ignores, so the operator can see why the model did
    not move. Any registry failure keeps the snapshot.
    """
    from local_operator.network.move_team import live_member_roster

    registry = getattr(parent_session, "team_registry", None)
    live = None
    if registry is not None and snapshot is not None:
        try:
            live = registry.get_team(team_id) if team_id else registry.get_team_by_name(name)
        except Exception:  # noqa: BLE001 — no live row means the snapshot stands
            logger.debug("could not re-read roster %r", name or team_id, exc_info=True)
    roster, reasons = live_member_roster(authority, snapshot, live)
    for reason in reasons:
        logger.warning("live tier edit not applied: %s", reason)
    if notes is not None:
        notes.extend(reasons)
    return roster


def _carried_roster(
    parent_session: "Session",
    carried: CarriedLaunch,
    is_team_launch: bool,
    team: Any,
    *,
    notes: list[str] | None = None,
) -> Any:
    """The roster a RESUMED launch reads its member override from.

    Derived from the carried lineage rather than persisted, because a resume
    must FOLLOW an override edited since the child was born (the documented
    resume rule). Every session's last lineage id IS its ``active_team``
    (``run_subagent`` stamps ``child.active_team = target.team``), so an AGENT
    child -- whose lineage its birth did not extend -- was named by the team it
    ran under, while a TEAM child's lineage gained the sub-team's id at birth,
    putting the roster that named it one entry below. No new record field:
    ``team_lineage`` already rides the snapshot.

    ``None`` (no roster to consult) for a depth-1 team child, whose parent had
    no team, and for a registry the session does not expose.
    """
    if not is_team_launch:
        # The roster that named this slot, read FRESH from the registry for the
        # same reason the fresh-launch branch re-reads it: a resume is documented
        # to follow an override edited since the child last ran, and the session's
        # attached ``active_team`` object is a snapshot from ``attach_team`` time.
        return _reread_roster(parent_session, carried.team_name, team, notes=notes)
    lineage = tuple(carried.team_lineage)
    if len(lineage) < 2:
        return None
    authority = getattr(parent_session, "_team_authority", None)
    if authority is not None:
        snapshot = next((row for row in authority.teams.values() if row.id == lineage[-2]), None)
        bound = _bound_team_authority(parent_session)
        if bound is None or snapshot is None:
            return snapshot
        return _live_tiers_over(
            parent_session, bound, snapshot, team_id=str(lineage[-2]), notes=notes
        )
    registry = getattr(parent_session, "team_registry", None)
    if registry is None:
        return None
    try:
        return registry.get_team(str(lineage[-2]))
    except Exception:  # noqa: BLE001 — an unreadable ancestor roster is "no roster"
        logger.debug("could not read the roster above %s", lineage[-1], exc_info=True)
        return None


def _lineage_names(session: "Session", lineage: tuple[str, ...]) -> list[str]:
    """Team names for a lineage of ids, for an error a reader can act on."""
    registry = getattr(session, "team_registry", None)
    names: list[str] = []
    for team_id in lineage:
        name = team_id
        try:
            if registry is not None:
                name = str(registry.get_team(team_id).name)
        except Exception:  # noqa: BLE001 — the id is still a usable name
            logger.debug("could not name lineage team %r", team_id, exc_info=True)
        names.append(name)
    return names


def _requested_effort(spec: ModelSpec | None) -> str | None:
    """The reasoning LEVEL this pin asked for, or ``None`` when none was chosen.

    The effort half of the registration stamp beside
    ``AsyncJob.requested_model_label``. A ``{model, effort}`` tier (#2428) — and
    the team-member ``effort`` layer that lands the same way — reaches the
    harness as a resolved ``ModelSpec`` whose ``reasoning_effort`` a fallback
    hop is free to clamp away (``failover.spec_for_target`` keeps the level only
    where the target's ladder accepts it). Without this stamp the level the
    launch chose survives in no field of the job row, so the completion receipt
    and the parent notice have nothing to compare the fallback's level against
    and the drop stays silent — the trade-off the design note accepts on
    condition that the receipt names it.

    "Asked for" is read as DIVERGENCE from the model's own default, because that
    is the only difference the spec still carries once it exists. A
    bare-selector tier and an explicit ``model=`` pick both resolve to a spec
    sitting ON ``reasoning_default_effort`` — the field whose docstring is
    exactly "what ``/effort auto`` restores, as distinct from
    ``reasoning_effort``, which is what is selected right now" — so nothing was
    asked for and ``None`` is the honest answer rather than the target's own
    rung dressed up as a request.

    The inherit sentinel is the case to read carefully, and NOT a third member
    of that list: it resolves to the PARENT's spec (``self.model``), so the
    parent's own ``/effort`` choice rides along and a parent sitting at ``max``
    stamps ``max`` for every child inheriting into it. That is the right answer
    rather than a leak — those children do run at ``max``, and a hop off it costs
    them exactly the level this stamp exists to name, which no caller could
    recover by asking "was a tier named": the parent's level is a real request,
    just made one layer up.

    EXTENSION POINT (PR A, team members): the ``tier``/``effort`` pair resolves
    into this same spec field, so an override is covered without a second stamp.
    A team ``effort: auto`` deliberately yields ``None`` here — it MEANS the
    model's own default, so there is no level to lose. What this cannot see is a
    level the resolver applied that happens to equal the target's own default:
    ``_with_tier_effort`` returns the spec untouched there, erasing the
    distinction. Widen this signature (pass the resolution's SOURCE in and stamp
    whatever it says was requested) rather than teaching a reader to guess.
    """
    if spec is None:
        return None
    level = str(spec.reasoning_effort or "").strip()
    if not level:
        return None
    default = str(spec.reasoning_default_effort or "").strip()
    return None if level == default else level


def _first_exhausted_scoped_budget(child: Any) -> Any | None:
    """Return the first exhausted ``ScopedRequestBudget`` attached to ``child``.

    Inspects both the child's own subagent budget and any inherited outer
    scoped budgets on ``child._stream_fn`` / ``child._scoped_request_budgets``
    (e.g. a tighter ``verifier-repair`` cap inherited via ``fork()``).
    """
    candidates: list[Any] = []
    stream_budgets = getattr(getattr(child, "_stream_fn", None), "_scoped_request_budgets", ())
    if stream_budgets:
        candidates.extend(stream_budgets)
    session_budgets = getattr(child, "_scoped_request_budgets", ())
    if session_budgets:
        candidates.extend(session_budgets)
    own_budget = getattr(child, "_subagent_request_budget", None)
    if own_budget is not None:
        candidates.append(own_budget)
    seen: set[int] = set()
    for budget in candidates:
        ident = id(budget)
        if ident in seen:
            continue
        seen.add(ident)
        if getattr(budget, "exhausted", False):
            return budget
    return None


def run_subagent(
    label: str,
    prompt: str,
    *,
    parent_session: "Session",
    jobs_manager: "AsyncJobManager",
    model_spec: ModelSpec | None = None,
    pin_model: bool = True,
    resume_dir: "Path | None" = None,
    resume_facts: Mapping[str, Any] | None = None,
    agent: str = "task",
    effort: str | None = None,
    model_selector: str | None = None,
    selection_source: str | None = None,
    restricted: bool = False,
    inherited_model: ModelSpec | None = None,
    target: LaunchTarget | None = None,
    profile_override: "AgentProfile | None" = None,
    surface: ChildSurface | None = None,
    announce: bool = True,
    selection_notes: Iterable[str] = (),
    launch_attachments: tuple[Any, ...] = (),
    include_tool_intent: bool | None = None,
) -> str:
    """Register one child-session run as a background job; return the job id.

    Synchronous by contract: the ``task`` tool must answer with the job id
    immediately, so registration happens here and the runner coroutine is the
    manager's own task. The parent session's dispose cancels it through
    ``jobs_manager.dispose()`` like every other job.

    ``resume_dir`` continues a PREVIOUS child instead of starting a new one:
    the child is built on that session directory, so ``Transcript`` rehydrates
    it and the new run replays everything the old one said and did before
    reading ``prompt``. Used by ``hub op='resume'`` (see
    :mod:`local_operator.harness.comms`); ``None`` is a fresh child.

    ``effort`` is recorded on the job for display only — the caller has already
    resolved it into ``model_spec`` (``Session._resolve_subagent_model``), so
    the runner never re-reads it. It rides here rather than being derived from
    ``model_spec`` because a tier does not survive that resolution: two tiers
    can point at the same model, and a child on the parent's own model still
    ran at a chosen level the band should name.

    ``restricted`` forces the MCP activation denial on regardless of what this
    child's own role says, and exists for the resume path. A denial is
    inherited from the LINEAGE, so a plain ``task`` grandchild of a restricted
    role carries one while its role claims otherwise; ``hub op='resume'``
    rebuilds against the comms-owning root rather than that child's real
    parent, so neither the role nor the parent session can recover the fact and
    it has to be carried forward from the child's record (review round 2, R5).

    ``inherited_model`` exists for the resume path too, for the same reason.
    It is the model an INHERITING child takes from its real parent when that
    parent is not ``parent_session`` (D9.1). It is kept apart from
    ``model_spec`` because it is not a pin: ``owns_model`` stays False and a
    failure is not described as a pinned model's. ``None`` means the child
    inherits ``parent_session``'s own model, as on every launch.

    The last three exist for a HARNESS-launched child (``Session
    .verify_completion``), never the ``task`` tool. ``profile_override`` is a
    code-defined role used verbatim: no registry lookup (an operator row of
    the same name cannot widen it, and an unresolvable name cannot degrade it
    into a full child) and no team stamping (the check is not a team member,
    and its prompt must hold only what the launcher put in it). ``surface`` is
    the :class:`ChildSurface` bound. ``announce=False`` marks the job consumed
    at registration, so its result is never delivered into the parent's
    conversation: the launcher awaits it and decides what the parent sees.

    ``launch_attachments`` are content blocks (image, document, audio) that
    ride the child's launch row WITH the prompt — the operator composer's
    resume-with-attachments (``comms._operator_resume``). Carried on the first
    request rather than steered in after attach so the child's first provider
    call sees text and attachment as ONE user row and no steer can interrupt
    its first step (docs/SUBAGENT_COMPOSER.md §7). Empty for every other launch.
    """
    if target is None and profile_override is not None:
        # The harness verifier has a code-defined name and surface, not a
        # named team slot. It neither borrows nor adds to the recorded roster.
        target = LaunchTarget(agent, None, (), 0, TOP_SESSION_REPORTS_TO, False)
    if target is None:
        # Every launch resolves its team and depth, including a direct caller
        # that did not: an unresolved ``team:`` launch must raise here rather
        # than degrade into a generic child (BEN-1 N3).
        target = resolve_launch_target(agent, parent_session)
    if inherits_bound_team_authority(agent, target):
        # Fresh and carried generic children both use their parent's model.
        # A stale selector or a slot cannot pin a different one.
        model_spec, inherited_model, effort = None, None, None
        model_selector, selection_source = "inherit", None
    if target.is_team_launch and target.team is not None:
        # Recorded as ``team:<name>`` whatever spelling launched it (a bare
        # roster name, a different case), so the row says what it is and a
        # resume re-enters the team path (BEN-7-D2).
        agent = f"{TEAM_LAUNCH_PREFIX}{target.team.name}"
    if profile_override is not None:
        if surface is not None and surface.minimal_system_prompt:
            # Role instructions ride system block 0 under minimal_system_prompt
            # so they are cached cleanly across turns instead of duplicated in
            # the user prompt. Keep the compact `[role: <name>]` tag on the
            # user row for transcript/diagnostic identification.
            effective_prompt = f"[role: {profile_override.name}]\n\n{prompt}"
        else:
            effective_prompt = profile_override.preamble + prompt
        profile = profile_override
    else:
        effective_prompt, profile = _effective_prompt(prompt, agent, parent_session, target)
    queued = jobs_manager.at_capacity()
    pinned = model_spec is not None and pin_model
    job_id = jobs_manager.register(
        "task",
        label,
        _make_runner(
            label=label,
            effective_prompt=effective_prompt,
            parent_session=parent_session,
            jobs_manager=jobs_manager,
            model_spec=model_spec,
            pin_model=pinned,
            resume_dir=resume_dir,
            resume_facts=resume_facts,
            agent=agent,
            profile=profile,
            restricted=restricted,
            inherited_model=inherited_model,
            target=target,
            surface=surface,
            announced=announce,
            launch_attachments=launch_attachments,
            include_tool_intent=include_tool_intent,
        ),
        queued=queued,
    )
    if not announce:
        # Before the runner can settle it: a delivery that raced this line
        # would inject the result the launcher is about to interpret itself.
        jobs_manager.mark_consumed(job_id)
    if friction := getattr(parent_session, "_work_friction", None):
        # Registration itself cuts outstanding content checks. Until the
        # child is fully attached the family cannot prove complete coverage.
        friction.family.generation += 1
    job = jobs_manager.get(job_id)
    launch_message_id = f"subagent-launch:{job_id}"
    if job is not None:
        # Recorded at REGISTRATION, not in the runner: a queued job has not
        # started and may never start, and a reader opening its panel still
        # needs to see what it was asked to do. ``trajectory`` is the opposite
        # case and is deliberately left until the runner, because an empty list
        # would claim the child had begun and produced nothing.
        job.prompt = prompt
        job.effective_prompt = effective_prompt
        job.launch_message_id = launch_message_id
        # Same registration-time rule as ``prompt``: the role and effort tier
        # identify the child before its runner exists, and a queued job that
        # never starts still shows both in the page title and the status band.
        job.agent_role = agent
        job.effort = effort
        # The MODEL too, on the same registration-time rule and for the same
        # reason (a queued job that never starts must still be able to name what
        # it is): ``model_spec`` is the tier or role pin this launch resolved,
        # and ``None`` means the child owns no model and runs on the PARENT's —
        # which is what the label says in that case, so the ``task`` result can
        # say "inherits this session's model" as a fact rather than as an
        # absence. The runner still overwrites this once the child is built, and
        # that write must win: a restored provider fallback is the model the
        # child actually calls, and pricing reads this field.
        # Mirror the builder's selected-spec precedence, not the parent's
        # transient effective route: a fresh child does not inherit that fallback.
        named = model_spec if model_spec is not None else inherited_model
        if named is None:
            named = parent_session.model
        job.model_label = f"{named.provider}/{named.model_id}"
        # And whose choice that was, on the same registration-time rule. Stamped
        # here rather than inferred from the label later: a tier or role pin
        # that resolves to the session's OWN model produces a label identical to
        # the parent's, so the ``task`` result line cannot tell the two apart by
        # comparing them — and it must, because "the child inherited" and "a pin
        # was accepted" are different facts about who spent the money. The
        # runner never rewrites this one (see ``AsyncJob.owns_model``).
        job.owns_model = pinned
        job.model_selector = model_selector
        # The caller's own answer wins when it has one, because only the caller
        # can see a ROSTER: a ``TeamMember`` override decides a child's model
        # without appearing anywhere in these arguments, and the expression
        # below would file it as ``role`` or ``parent`` -- naming the wrong layer
        # on the receipt an operator reads to check who chose what. The
        # expression is kept for every other caller (a direct ``run_subagent``,
        # the comms resume) and produces the same values it always has.
        job.model_selection_source = selection_source or (
            "explicit_inherit"
            if model_selector == "inherit"
            else (
                "explicit_model"
                if model_selector is not None
                else "effort" if effort else "role" if pinned else "parent"
            )
        )
        # Roster-slot reasons ride the target (resolved before any model was
        # priced); role-tag reasons come from the model resolution itself.
        job.model_selection_note = "; ".join(
            dict.fromkeys(
                [*(target.selection_notes if target is not None else ()), *selection_notes]
            )
        )
        # And WHICH model the pin asked for, on the same registration-time rule
        # and as the mirror of that attribution: ``model_label`` above is
        # overwritten once the child is built (and again by every route edge),
        # so without this the pin label survives NOWHERE and "pinned to X,
        # running on Y" — the comparison that makes a silent substitution
        # visible — cannot be rendered at all. Never rewritten, unlike the
        # effective label (see ``AsyncJob.requested_model_label``).
        job.requested_model_label = (
            f"{model_spec.provider}/{model_spec.model_id}"
            if pinned and model_spec is not None
            else None
        )
        # The same rule for the LEVEL the pin asked for, and the same never-
        # rewritten guarantee: a fallback hop clamps the requested effort away
        # (``failover.spec_for_target``) and only this stamp survives to compare
        # against, so the receipt can name the drop instead of asserting a pin
        # that quietly got shallower as well as substituted.
        # ``_requested_effort`` holds what "asked for" means and where PR A's
        # team-member source joins in; it reads the RESOLVED spec because the
        # caller has already applied the tier's ``{model, effort}`` (#2428).
        job.requested_effort = _requested_effort(model_spec) if pinned else None
        jobs_manager._notify_roster_change()
    # Same reason: the parent must be able to address a child that is parked
    # behind the capacity gate (messages to it buffer until it starts), so the
    # comms record exists from the moment the id does.
    comms = getattr(parent_session, "subagent_comms", None)
    if comms is not None:
        comms.record_launch(
            job_id,
            label,
            parent_job_id=getattr(parent_session, "_job_id", None),
            prompt=prompt,
            effective_prompt=effective_prompt,
            launch_message_id=launch_message_id,
            agent_role=agent,
            effort=effort or "",
            model_selector=model_selector,
            model_selection_source=job.model_selection_source if job is not None else "",
            # A resume under a detached parent registers the record's BIRTH
            # team, lineage and depth explicitly (``LaunchTarget.birth``), not
            # its teamless launch facts and not left to the continuation fold:
            # at the roster cap ``record_launch`` evicts the predecessor before
            # ``attach`` could fold anything over. A resume after the operator
            # re-attaches re-enters that team through the authority-checked path.
            **(
                {
                    "team_name": target.birth[0],
                    "team_lineage": target.birth[1],
                    "depth": target.birth[2],
                }
                if target.birth is not None
                else {
                    "team_name": str(getattr(target.team, "name", "") or ""),
                    "team_lineage": target.team_lineage,
                    "depth": target.depth,
                }
            ),
            **(
                {"teamless": True, "teamless_from": target.teamless_from} if target.teamless else {}
            ),
        )
    if queued:
        logger.info("subagent job %s (%s) queued: manager at capacity", job_id, label)
    return job_id


#: Read-only review roles that should reuse the manager-owned PR worktree.
#: Measured 2026-11-04 over 141 PRs: QA cut a fresh worktree per round
#: (qa-1602, qa-1602-r2, qa-1602-r3) when the brief named none, each one a
#: clone/install on a disk ~25 sessions share. Prose in the seeds alone kept
#: failing, so the launch receipt names the omission to the one who can fix it.
READER_ROLES = frozenset({"reviewer", "qa-tester", "designer", "ux-reviewer", "copy-reviewer"})

#: ``Worktree: <path>`` ANYWHERE in the brief, optionally followed by
#: ``@ <sha>`` and the other brief fields (guide://delivery, context contract).
#: Not anchored to line start: managers inline it (``PR: #1 · Worktree: ~/w @
#: abc``), list it (``- Worktree:``) or decorate it (``**Worktree:**``,
#: `` `~/w` ``), and a line-start anchor false-fired the notice on all of
#: those. Markdown emphasis/code marks around the path are skipped, never
#: captured, so they cannot make a real directory look missing.
_WORKTREE_FIELD = re.compile(r"\bWorktree:[*_`\s]*([^\s`*]+)")

#: Shown to the PARENT only. The child never sees it: a reader cannot fix a
#: brief it was handed, and a refusal would cost a whole relaunch for a field
#: the reader may not even need (a doc-only review).
MISSING_WORKTREE_NOTICE = (
    "note: brief has no `Worktree: <abs path> @ <sha>` line naming an existing "
    "directory; brief the shared PR worktree so this reader does not clone or cut its own."
)


def missing_worktree_notice(agent: str, prompt: str) -> str | None:
    """:data:`MISSING_WORKTREE_NOTICE` when a reader role's brief names no
    existing worktree directory, else None.

    Advisory by design: the launch already happened and is never refused.
    ``~`` is expanded because briefs are written portable (AGENTS.md forbids
    home-folder absolute paths in shared docs, and managers copy that habit).
    """

    if agent.strip().lower() not in READER_ROLES:
        return None
    named = [match.group(1) for match in _WORKTREE_FIELD.finditer(prompt or "")]
    if any(Path(path).expanduser().is_dir() for path in named):
        return None
    if named:
        # The field is there but points nowhere: name the path so the parent
        # can spot the typo or the reaped worktree instead of re-adding a
        # field it already wrote.
        return (
            f"note: brief's `Worktree:` path {named[0]} is not an existing "
            "directory; brief the shared PR worktree so this reader does not "
            "clone or cut its own."
        )
    return MISSING_WORKTREE_NOTICE


def reader_evidence_root(agent: str, profile_name: str | None, prompt: str) -> str | None:
    """The verified worktree a reader child's ``evidence`` tool binds to, or None.

    Only :data:`READER_ROLES` (by launch name, or by resolved profile name for a
    ``team:`` launch), and only when the brief's ``Worktree:`` field names a
    real checkout (``tools/evidence_tool.verified_worktree_root``). Coder,
    manager, plain and top-level sessions never reach this, so they never get
    the tool: it sanctions one receipt path for roles that review, it is not a
    general write grant. Blocking (two ``git`` calls); call it off the loop.
    """
    from local_operator.tools.evidence_tool import first_verified_root

    roles = {agent.strip().lower(), (profile_name or "").strip().lower()}
    if not roles & READER_ROLES:
        return None
    return first_verified_root(match.group(1) for match in _WORKTREE_FIELD.finditer(prompt or ""))


def _effective_prompt(
    prompt: str,
    agent: str,
    parent_session: "Session",
    target: LaunchTarget | None = None,
) -> tuple[str, "AgentProfile | None"]:
    """The exact launch message after reusable and team instruction layers.

    ``target is None``, and a plain member launch at depth 1, keep the
    original bytes exactly: that path is BEN-1 N0's baseline, pinned by a
    golden test. Only a ``team:`` launch or a launch at depth >= 2 inside a
    team lineage gains text (BEN-7-D2/D4).
    """
    role = target.role if target is not None else agent
    profile = _resolve_role(role, parent_session)
    if profile is not None:
        effective_prompt = profile.preamble + prompt
    elif role == "scout":
        effective_prompt = SCOUT_PREAMBLE + prompt
    else:
        specialist_prompt = _specialist_instructions(role, parent_session)
        effective_prompt = specialist_prompt + "\n\n" + prompt if specialist_prompt else prompt
    if target is None:
        team = getattr(parent_session, "active_team", None)
    else:
        team = target.team
    nested = target is not None and (
        target.is_team_launch or (target.depth >= 2 and bool(target.team_lineage))
    )
    if not nested:
        if team is not None:
            try:
                effective_prompt = team.member_preamble(agent) + effective_prompt
            except Exception:  # noqa: BLE001 — a bad brief must not lose the child
                logger.warning("could not stamp team preamble for %r", agent, exc_info=True)
        return _teamless_notice(target) + effective_prompt, profile
    assert target is not None
    from local_operator.teams import escalation_preamble

    # Team text first, then the chain of command, then the role: the order
    # depth-1 member stamping already uses, and the head the N1/N3 scorers
    # read (D2). NOT ``attach_team``'s profile-first order.
    head = ""
    if team is not None:
        try:
            head = (
                team.manager_preamble()
                if target.is_team_launch
                else team.member_preamble(target.role)
            )
        except Exception:  # noqa: BLE001 — a bad brief must not lose the child
            logger.warning("could not stamp team preamble for %r", agent, exc_info=True)
    return (
        _teamless_notice(target) + head + escalation_preamble(target.reports_to) + effective_prompt,
        profile,
    )


def _teamless_notice(target: LaunchTarget | None) -> str:
    """The one-time teamless notice for a TEAMLESS resume's first turn, else ``""``.

    It rides the launch row only, so the child reads it once, in the turn the
    resume opens, never on later turns. Every other launch gains no bytes.
    """
    if target is None or not target.teamless:
        return ""
    return teamless_resume_notice(target.teamless_from, target.detached_team)


def _child_failure_cause(evidence: str) -> str:
    """Name a provider only when its own renderer attests to the refusal.

    Startup/filesystem/programming errors can occur before any model request;
    an arbitrary error string is not evidence that a provider was involved.
    """
    from local_operator.providers.failover import (
        is_rendered_auth_error,
        is_rendered_billing_error,
        is_rendered_out_of_credits_error,
    )

    return (
        "child-provider-error"
        if is_rendered_auth_error(evidence)
        or is_rendered_out_of_credits_error(evidence)
        or is_rendered_billing_error(evidence)
        else "child-failed"
    )


def _note_checkpoint_cause(directory: Path, job_id: str, cause: str) -> None:
    """Retain settle classification where a restart-only resume can read it."""
    import json

    path = directory / f"subagent-wip-{job_id}.v1.json"
    # Under the evidence writer's ``exclusive`` (review round 1, R1-3): this is
    # a read-modify-write of the receipt ``WipCheckpointer.note_step`` rewrites
    # WHOLE from the writer thread. A late relayed step still queued would land
    # after this and drop ``death_cause`` — the classification restart-resume
    # reads. ``exclusive`` drops that queued step (settle has already happened,
    # so it is stale) and waits out one mid-write, so the read below sees the
    # final bytes and nothing overwrites them afterwards.
    with EVIDENCE_WRITER.exclusive(path):
        try:
            payload = json.loads(path.read_text())
            payload["death_cause"] = cause
            ledger._staged_write(path, payload)
        except (OSError, ValueError, TypeError):
            pass


def _resume_context(directory: Path, facts: Mapping[str, Any] | None = None) -> str:
    """Read the latest recovery receipts and todo snapshot, never replay work.

    Uses the same backward custom-entry reader as serving, without importing
    serving (which imports the harness). Old transcripts with no evidence add
    no prompt noise. Recovery remains the child's explicit choice.
    """
    import json

    from local_operator.incidents import render_child_death
    from local_operator.session.transcript import read_latest_custom

    facts = facts or {}
    lanes = ledger.read_lane_receipts(directory)
    stops = ledger.read_stop_receipts(directory)
    checkpoints = []
    for path in directory.glob("subagent-wip-*.v1.json"):
        try:
            payload = json.loads(path.read_text())
            if isinstance(payload, dict):
                checkpoints.append(payload)
        except (OSError, ValueError):
            continue
    wip = max(checkpoints, key=lambda r: float(r.get("at") or 0), default={})
    lane = max(lanes, key=lambda r: float(r.get("started_at") or 0), default={})
    stop = max(stops, key=lambda r: float(r.get("at") or 0), default={})
    step = str(facts.get("last_step") or wip.get("step") or lane.get("last_step") or "")
    cause = str(
        facts.get("cut_off_cause") or facts.get("death_cause") or wip.get("death_cause") or ""
    )
    if cause:
        pass
    elif facts.get("error_text"):
        cause = _child_failure_cause(str(facts["error_text"]))
    elif stop.get("mechanism") == "cancel":
        cause = "child-parent-gone" if stop.get("actor") == "parent-teardown" else "child-cancelled"
    elif stop.get("mechanism") == "pause":
        cause = "child-paused"
    elif lane:
        cause = "child-never-settled"

    try:
        todo = read_latest_custom(directory, "todo_snapshot") or {}
    except (OSError, ValueError, TypeError):
        todo = {}
    pending = []
    for phase in todo.get("items", []):
        for item in phase.get("items", [phase]):
            if item.get("status") in ("pending", "blocked", "in_progress"):
                pending.append(str(item.get("text") or item.get("content") or ""))
    blocks = []
    if cause or step:
        detail = str(facts.get("error_text") or "") if cause == "child-failed" else ""
        rendered_cause = render_child_death(cause, detail=detail)
        blocks.append(
            f"[resume context — the previous attempt ended: {rendered_cause}. "
            f"Last completed step: {step or 'not recorded'}.]"
        )
    if wip.get("commit"):
        command = restore_hint(str(wip.get("root") or directory), str(wip["commit"]))
        ref = facts.get("wip_ref") or wip.get("ref")
        if wip.get("head_moved"):
            import shlex

            root = shlex.quote(str(wip.get("root") or directory))
            inspect = f"git -C {root} diff {shlex.quote(str(ref))} HEAD"
            reading = (
                "The worktree is clean while HEAD moved since the checkpoint. "
                if wip.get("worktree_clean")
                else "HEAD moved since the checkpoint. "
            )
            guidance = (
                reading + f"Inspect {inspect} before restoring; only after inspection, "
                f"the recovery overlay is: {command}"
            )
        else:
            guidance = (
                "Check whether these changes are present; if the worktree is clean, "
                f"restore with: {command}"
            )
        blocks.append(
            f"[WIP checkpoint: {ref} ({len(wip.get('files', []))} files, at {wip.get('at')}). "
            f"{guidance}]"
        )
    if pending:
        blocks.append("[Open work: " + "; ".join(f"- {item}" for item in pending) + "]")
    return (
        "\n".join(
            [
                *blocks,
                "Continue from there; do not repeat completed steps or re-read the whole diff.",
                "",
            ]
        )
        if blocks
        else ""
    )


def _snapshot_profile_lineage(parent_session: Any) -> tuple[bool, bool]:
    """``(seam_inherited, untrusted)`` of the parent right now (host-only).

    A parent that cannot say (an unknown host or test double) hands its child
    no seam and a tainted lineage: unknown provenance fails closed.
    """
    lineage = getattr(parent_session, "profile_lineage", None)
    if not callable(lineage):
        return False, True
    try:
        snapshot = lineage()
    except Exception:  # noqa: BLE001 — unknown provenance fails closed
        return False, True
    # Validate the shape at runtime instead of trusting the annotation: an
    # unknown host may return anything, and anything else fails closed.
    if not isinstance(snapshot, tuple) or len(snapshot) != 2:
        return False, True
    seam, untrusted = snapshot
    return bool(seam), bool(untrusted)


def _propagate_child_profile_taint(parent_session: Any, child: Any) -> None:
    """Taint the parent's profile episode when its child ended tainted.

    HOST metadata only (the child's own lineage), never a field of the child's
    result text, so a model cannot claim a child was clean. A child whose
    lineage cannot be read is treated as tainted; a parent without the hook
    (a reduced host) has no autonomous profile writes to protect.
    """
    note = getattr(parent_session, "note_child_profile_taint", None)
    if not callable(note):
        return
    if _snapshot_profile_lineage(child)[1]:
        try:
            note()
        except Exception:  # noqa: BLE001 — must never fail the child's job
            logger.warning("could not record the child's profile taint", exc_info=True)


def _redact_child_result(parent_session: "Session", text: str) -> str:
    """``text`` through the session store's redactor (known values, then shapes).

    The child shares the parent's store, so a value either side registered is
    caught here too. Fail closed: a filter that cannot vouch for the text must
    not persist it.
    """
    redact = getattr(getattr(parent_session, "_variables", None), "redact", None)
    if not text or not callable(redact):
        return text
    try:
        return str(redact(text))
    except Exception:  # noqa: BLE001 — see the docstring: withholding IS the guard
        logger.warning("subagent result redaction failed", exc_info=True)
        return "[subagent result withheld: the credential filter could not read it]"


def _launch_media(
    surface: "ChildSurface | None", launch_attachments: tuple[Any, ...]
) -> dict[str, list[Any]]:
    """The ``images``/``documents``/``audio`` keywords a launch row carries.

    Sorted by block kind for ``Session.prompt``'s three named parameters;
    ``surface.initial_images`` (the harness verifier's evidence) come first
    and the operator's resume attachments follow. Empty when the launch has
    no media, so the caller keeps the bare, byte-compatible ``prompt`` call.
    An unknown block type is dropped rather than mis-filed under a kind the
    row would then validate against.
    """
    media: dict[str, list[Any]] = {}
    blocks: list[Any] = list(surface.initial_images) if surface is not None else []
    blocks.extend(launch_attachments)
    for block in blocks:
        if isinstance(block, ImageContent):
            media.setdefault("images", []).append(block)
        elif isinstance(block, DocumentContent):
            media.setdefault("documents", []).append(block)
        elif isinstance(block, AudioContent):
            media.setdefault("audio", []).append(block)
    return media


def _make_runner(
    *,
    label: str,
    effective_prompt: str,
    parent_session: "Session",
    jobs_manager: "AsyncJobManager",
    model_spec: ModelSpec | None,
    pin_model: bool = True,
    resume_dir: "Path | None" = None,
    resume_facts: Mapping[str, Any] | None = None,
    agent: str = "task",
    profile: "AgentProfile | None" = None,
    restricted: bool = False,
    inherited_model: ModelSpec | None = None,
    target: LaunchTarget | None = None,
    surface: ChildSurface | None = None,
    announced: bool = True,
    launch_attachments: tuple[Any, ...] = (),
    include_tool_intent: bool | None = None,
) -> Callable[[str, Any, Callable[[str], None]], Awaitable[str | None]]:
    """Build the JobRunFn for one child run (closure over its launch args)."""
    # The parent seam is private-attribute access on purpose: this module is
    # the session's own launch path (Session._launch_subagent is the only
    # production caller), and the session exposes no public emit/stream
    # accessors. ``_emit`` gives the parent's isolated handler fan-out.
    emit = parent_session._emit
    comms = getattr(parent_session, "subagent_comms", None)
    # PROFILE TAINT IS SNAPSHOT AT DISPATCH, here, not when a queued child
    # finally gets a slot: by then the parent's run may have ended and reset
    # its flags, and a peer-tainted request would reach the child clean.
    profile_lineage = _snapshot_profile_lineage(parent_session)

    async def runner(
        job_id: str, signal: Any, report_progress: Callable[[str], None]
    ) -> str | None:
        job = jobs_manager.get(job_id)
        if job is not None:
            # ``None`` means "no trajectory yet" to a ``getattr`` probe; the
            # list materializes when the child actually starts running.
            job.trajectory = []
        checkpoint: WipCheckpointer | None = None
        checkpoint_task: asyncio.Task[None] | None = None
        event_checkpoint_task: asyncio.Task[None] | None = None
        settled_status = "failed"
        forced_snapshot = False
        take_checkpoint: Callable[..., Awaitable[None]] | None = None
        child: Session | None = None
        activity = None
        unsubscribe: Callable[[], None] | None = None
        # Mutable cells the relay handler writes into across the run.
        final: dict[str, Any] = {"text": "", "error": None}

        async def stop_checkpoint_background() -> None:
            # Join workers before clear/final snapshot: a timer must not
            # republish a ref after a completed child has released it.
            for task in (checkpoint_task, event_checkpoint_task):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

        # CHILD START is a design §5 handoff (review R3): a parent bound to a
        # team-follow binding starts no child until the durable ordering check
        # exists. Read from the parent's on-disk binding, independent of the
        # turn admission gate; covers hub resume, which re-enters here.
        deny_managed = getattr(parent_session, "_deny_unordered_managed_work", None)
        if callable(deny_managed):
            deny_managed()

        try:
            child = await _build_child_session(
                label=label,
                prompt=effective_prompt,
                parent_session=parent_session,
                # The child is BUILT on its inherited model when a resume found
                # one (see ``run_subagent``); ``model_spec`` alone keeps its
                # meaning of "a pin" for the failure text below.
                model_spec=model_spec if model_spec is not None else inherited_model,
                pin_model=bool(pin_model and model_spec is not None),
                job_id=job_id,
                resume_dir=resume_dir,
                agent=agent,
                profile=profile,
                restricted=restricted,
                target=target,
                profile_lineage=profile_lineage,
                surface=surface,
                apply_subagent_budget=(surface is None),
                include_tool_intent=include_tool_intent,
            )
            # Subscribe before publishing this child to comms or starting any
            # turn. A parent relay is lossy and cannot distinguish descendants.
            parent_activity = getattr(parent_session, "_exec_activity", None)
            if parent_activity is not None:
                activity = parent_activity.child(child)
            if surface is not None and surface.require_images:
                child._required_image_evidence = True
            try:
                interval = float(os.environ.get("LOCAL_OPERATOR_SUBAGENT_WIP_INTERVAL_S", "30"))
                if not math.isfinite(interval) or interval <= 0:
                    interval = 30.0
            except ValueError:
                interval = 30.0
            checkpoint_lock = asyncio.Lock()

            async def checkpoint_now(force: bool = False, *, event_driven: bool = False) -> None:
                nonlocal forced_snapshot
                if force:
                    if forced_snapshot:
                        return
                assert checkpoint is not None
                # Offload Git without allowing a cancelled thread to race the
                # final snapshot/clear. The lock spans worker completion.
                async with checkpoint_lock:
                    previous_commit = checkpoint.result.get("commit")
                    worker = asyncio.create_task(
                        asyncio.to_thread(checkpoint.snapshot, force or event_driven)
                    )
                    try:
                        result = await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        await worker
                        raise
                ref = checkpoint.ref if result.get("commit") else ""
                try:
                    if job is not None:
                        job.last_step = checkpoint.step
                        job.wip_ref = ref
                    if comms is not None:
                        comms.note_checkpoint(
                            job_id,
                            last_step=checkpoint.step,
                            wip_ref=ref,
                            wip_files=len(result.get("files", [])),
                            wip_at=result.get("at", 0),
                        )
                    ledger.note_lane_step(
                        child._transcript.directory,
                        job_id,
                        checkpoint.step,
                        checkpoint.step_at,
                        ref,
                        force=bool(
                            result.get("commit") and result.get("commit") != previous_commit
                        ),
                    )
                except Exception:
                    logger.warning("could not publish WIP checkpoint evidence", exc_info=True)
                if force:
                    forced_snapshot = True

            async def on_tool_end(tool_name: str, intent: str, is_error: bool) -> None:
                nonlocal event_checkpoint_task
                assert checkpoint is not None
                try:
                    if not is_error:
                        checkpoint.note_step(tool_name, intent, time.time())
                    # A failed tool may still have written recoverable files.
                    ref = checkpoint.ref if checkpoint.result.get("commit") else ""
                    ledger.note_lane_step(
                        child._transcript.directory,
                        job_id,
                        checkpoint.step,
                        checkpoint.step_at,
                        ref,
                    )
                    if job is not None:
                        job.last_step = checkpoint.step
                    if comms is not None:
                        comms.note_checkpoint(
                            job_id,
                            last_step=checkpoint.step,
                            wip_ref=ref,
                            wip_files=len(checkpoint.result.get("files", [])),
                            wip_at=checkpoint.result.get("at", 0),
                        )
                    # Tool events have their own 10s debounce, independent of
                    # the periodic interval override.
                    if (
                        time.monotonic() - checkpoint.last_snapshot >= 10
                        and not checkpoint_lock.locked()
                        and (event_checkpoint_task is None or event_checkpoint_task.done())
                    ):
                        event_checkpoint_task = asyncio.create_task(
                            checkpoint_now(force=False, event_driven=True)
                        )
                except Exception:
                    logger.warning("could not record child tool completion", exc_info=True)

            async def checkpoint_loop() -> None:
                while True:
                    await asyncio.sleep(interval)
                    if not checkpoint_lock.locked():
                        await checkpoint_now()

            take_checkpoint = checkpoint_now
            checkpoint = WipCheckpointer(
                child._cwd, child._transcript.directory, job_id, label, interval
            )

            checkpoint_task = asyncio.create_task(checkpoint_loop())
            if resume_dir is not None:
                effective_resume = _resume_context(resume_dir, resume_facts)
            else:
                effective_resume = ""
            if job is not None:
                # Off the CHILD, not the parent: ``model_spec`` may have put
                # this child on a different model, which is precisely the fact
                # a reader of the job row needs. The EFFECTIVE label (with a
                # getattr degrade for reduced hosts) because a resumed child
                # may boot straight onto a restored provider fallback, and the
                # job row exists to say which model is actually doing the work.
                job.model_label = str(
                    getattr(child, "effective_model_label", "") or child.model_label
                )
                # From the spec the child was ALREADY built with, so this
                # costs nothing: no registry resolve, no provider discovery,
                # and none of it on anyone's render path.
                job.context_window = int(
                    getattr(
                        getattr(child, "effective_model", None) or child.model,
                        "context_window",
                        0,
                    )
                    or child.model.context_window
                )
                # Live reads may expose descendants before this child settles.
                # The edge is only a lease: the finalizer atomically replaces it
                # with detached components before disposal can evict rows or pin
                # the child Session through its manager callback.
                attach_child_manager = getattr(parent_session.jobs, "attach_child_manager", None)
                if callable(attach_child_manager):
                    attach_child_manager(job_id, child.jobs)
                else:
                    job.child_jobs = child.jobs
                # The new child edge is canonical frontend state too: the
                # accounting invalidation above feeds cost, this publish feeds
                # the roster snapshot every attached full TUI renders.
                jobs_manager._notify_roster_change()
            if comms is not None:
                # Before the prompt runs: the parent may already have a
                # question queued for this child, and attach is what flushes
                # it into the child's first injection boundary.
                # ``_transcript`` is the same private seam ``_emit`` above is:
                # this module composes the child, and its transcript directory
                # is what makes the child resumable later.
                comms.attach(job_id, child, child._transcript.directory)
                # The child's transcript directory is the WHOLE basis of resume,
                # and it becomes known only here (the runner just built the
                # child). The job-manager roster hook fired at registration —
                # before this session_dir existed — so persist again now that
                # the record carries a resumable directory, or a crash between
                # launch and settle would leave a snapshot naming a child with
                # no way to reach its transcript. Best-effort: a failed persist
                # must never stop the child from running.
                schedule_persist = getattr(parent_session, "_schedule_subagent_persist", None)
                if callable(schedule_persist):
                    try:
                        schedule_persist()
                    except Exception:  # noqa: BLE001 - persistence is not load-bearing here
                        logger.warning("could not persist roster after attach", exc_info=True)
                # THE LAUNCH RECEIPT (a3). Staged here because this is the first
                # moment the child's transcript directory is known, and a crash
                # any time after this leaves the on-disk statement "a lane ran
                # here" that no later artifact can supply — the parent writes
                # nothing once it is killed. Withdrawn on settle (the finally
                # below); a leftover file IS the evidence. Best-effort: a failed
                # write must never stop the child from running.
                try:
                    ledger.write_lane_receipt(
                        child._transcript.directory,
                        ledger.build_lane_payload(
                            job_id=job_id,
                            label=label,
                            agent_role=str(getattr(job, "agent_role", "") or ""),
                            child_session_id=child._transcript.directory.name,
                            parent_session_id=str(getattr(parent_session, "session_id", "") or ""),
                            parent_job_id=getattr(job, "parent_job_id", None),
                            started_at=float(getattr(job, "start_time", 0.0) or time.time()),
                        ),
                    )
                except Exception:  # noqa: BLE001 - evidence is not load-bearing here
                    logger.warning("could not write subagent lane receipt", exc_info=True)
            # ``model`` is the child's EFFECTIVE selector, read off the built
            # child exactly as ``job.model_label`` is above. A consumer of the
            # event stream (the Axis runner, a UI) can then state which model
            # a review actually ran on without cross-referencing the job row —
            # the fact that was missing when a pinned reviewer silently ran on
            # the author's model.
            await emit(
                SubagentStartEvent(
                    job_id=job_id,
                    label=label,
                    agent_id=child.agent_id,
                    model=str(getattr(child, "effective_model_label", "") or child.model_label),
                    announced=announced,
                )
            )
            unsubscribe = child.subscribe(
                _make_relay(
                    job_id,
                    label,
                    job,
                    jobs_manager,
                    emit,
                    report_progress,
                    final,
                    parent_session.jobs,
                    comms,
                    announced=announced,
                    on_tool_end=on_tool_end,
                    on_assistant_message=(
                        surface.on_assistant_message if surface is not None else None
                    ),
                    on_tool_result=(surface.on_tool_result if surface is not None else None),
                )
            )
            bridge = asyncio.create_task(_abort_bridge(signal, child))
            try:
                # The raw launch task and the role-expanded child prompt are two
                # views of one turn. Persist the job-derived correlation id so
                # projections render that durable row once without text matching.
                media = _launch_media(surface, launch_attachments)
                # The launch prompt is the PARENT's words, not a person's: say
                # so before it is minted, and hand down the person stamp the
                # parent holds right now (``intent.DelegatedInput``). Without
                # this the child's first browser command claimed "a person
                # spoke at launch time" (agent review round 2, R2-M1). Every
                # launch takes this path, a resume included: an operator's
                # resume text is relaunched as a prompt too and deliberately
                # reads the same way (it fails towards "still paused"; the
                # live composer row is the one that counts as the person).
                # Probed, not required: the reduced child doubles have no
                # epoch to protect.
                announce = getattr(child, "expect_delegated_prompt", None)
                if callable(announce):
                    announce(f"subagent-launch:{job_id}", delegated_input_from(parent_session))
                if media:
                    # ``Session.prompt`` takes the three block kinds by name;
                    # only the kinds present are passed (``None`` adds nothing)
                    # so a launch carrying images alone keeps its historical
                    # call shape.
                    await child.prompt(
                        effective_resume + effective_prompt,
                        message_id=f"subagent-launch:{job_id}",
                        images=media.get("images"),
                        documents=media.get("documents"),
                        audio=media.get("audio"),
                    )
                else:
                    # Keep ordinary child launches byte-for-byte compatible:
                    # no optional media argument and no decode on that path.
                    await child.prompt(
                        effective_resume + effective_prompt,
                        message_id=f"subagent-launch:{job_id}",
                    )
                surface_stopped = False
                if surface is not None and surface.stop_when is not None:
                    with contextlib.suppress(Exception):
                        surface_stopped = bool(surface.stop_when())
                if (
                    surface is not None
                    and surface.follow_up_prompt is not None
                    and not surface_stopped
                    and not final["error"]
                    and not getattr(signal, "aborted", False)
                    and _first_exhausted_scoped_budget(child) is None
                ):
                    follow_up_text: str | None = None
                    with contextlib.suppress(Exception):
                        follow_up_text = surface.follow_up_prompt(final["text"])
                    if follow_up_text:
                        followup_id = f"subagent-followup:{job_id}"
                        if callable(announce):
                            announce(followup_id, delegated_input_from(parent_session))
                        await child.prompt(follow_up_text, message_id=followup_id)
            finally:
                bridge.cancel()
                with contextlib.suppress(BaseException):
                    await bridge
                # Upward, on every settle (completed, failed, cancelled): what
                # the child read reaches the parent with its result.
                _propagate_child_profile_taint(parent_session, child)
            if lines := take_unrun_commands(child):
                # The parent reads only this string, and must not take a command
                # that was cut off in the queue for one that ran.
                key = "error" if final["error"] else "text"
                final[key] = "\n\n".join(
                    [str(final[key] or ""), "[" + " ".join(lines) + "]"]
                ).strip()
            if final["error"]:
                # The child's loop reported a provider/turn error; the job
                # must settle failed with it, not completed with the partial
                # text.
                raise RuntimeError(
                    _describe_child_failure(str(final["error"]), model_spec if pin_model else None)
                )
            # An opt-in subagent request budget — or an inherited outer scoped
            # budget such as ``verifier-repair`` — stops runaway subtrees
            # without crashing: if any attached scoped cap was hit, return an
            # honest partial handoff using whatever the child already produced.
            exhausted_budget = _first_exhausted_scoped_budget(child)
            if exhausted_budget is not None:
                partial = final["text"].strip()
                if not partial:
                    for msg in reversed(getattr(child._context, "messages", ()) or ()):
                        if getattr(msg, "role", None) == "assistant":
                            candidate = str(getattr(msg, "text", "") or "").strip()
                            if candidate:
                                partial = candidate
                                break
                scope_label = str(getattr(exhausted_budget, "scope", "") or "").strip()
                scope_prefix = (
                    f"{scope_label} request budget"
                    if scope_label and scope_label != "subagent"
                    else "request budget"
                )
                budget_note = (
                    f"[Subagent stopped at {scope_prefix} "
                    f"({exhausted_budget.used}/{exhausted_budget.max_requests} requests); "
                    "partial handoff returned.]"
                )
                final["text"] = f"{partial}\n\n{budget_note}" if partial else budget_note
            # Scrubbed HERE, once, because this one string becomes the comms
            # record, the job row (the checkpoint's ``result_text``) and the
            # parent's ``job_result`` message — all persisted history (PR
            # #3756, QA Q6: a child's own text quoting a value reached disk raw).
            result_text = _redact_child_result(parent_session, final["text"])
            # Recorded on the comms record, not just the job row: the manager
            # sweeps settled rows after its retention window while comms
            # records outlive them so a child stays resumable, and without
            # this the roster (``hub op='list'``) could not say whether a
            # swept child finished or crashed.
            settled_status = "completed"
            await stop_checkpoint_background()
            async with checkpoint_lock:
                await asyncio.to_thread(checkpoint.clear)
            if job is not None:
                job.wip_ref = ""
            if comms is not None:
                comms.note_checkpoint(job_id, last_step=checkpoint.step)
            browser_fates = await _finish_child_browser(
                child, comms, job_id, "completed", parent_session=parent_session
            )
            result_text = _with_browser_fates(result_text, browser_fates)
            await _publish_terminal_outcome(
                comms,
                emit,
                job=job,
                job_id=job_id,
                label=label,
                status="completed",
                result_text=result_text,
                announced=announced,
            )
            return result_text
        except asyncio.CancelledError:
            # jobs.cancel both aborts the signal (bridged to child.abort) and
            # cancels THIS task. Emit the settle event shielded: the current
            # task is mid-cancellation, but the parent stream must still see
            # the end of the subagent it was shown start.
            if child is not None:
                await _persist_inflight(child)
            # After _persist_inflight, so the outcome is only recorded once the
            # transcript a resume would replay is actually on disk. A pause
            # arrives here too (it cancels underneath); record_outcome leaves
            # the record's ``paused`` flag alone precisely so the roster can
            # still tell the two apart.
            #
            # A cancellation is a DELIBERATE stop unless the child's own loop
            # already classified the end as involuntary — a cancel that raced
            # the budget guard is still the budget guard, and the child's
            # recorded cause is the more specific fact.
            settled_status = "cancelled"
            await stop_checkpoint_background()
            if checkpoint is not None and take_checkpoint is not None:
                await take_checkpoint(force=True)
            cancelled_cause = str(final.get("cut_off_cause") or "")
            # The fate lines are discarded here on purpose (QA Q1, cancelled
            # half): a cancelled job row has no parent-visible text — ``wait``/
            # ``jobs`` render only ``[cancelled]`` (``tools.builtin._job_summary``
            # prints result_text for completed and error_text for failed), and
            # ``_run_job`` delivers nothing for a cancel. The handed tab still
            # reaches the parent's ``handed`` list, so its ``tabs`` listing marks
            # it its own and its dispose closes it; only the line is not shown.
            with contextlib.suppress(BaseException):
                await _settle_child_cleanup(
                    asyncio.create_task(
                        _finish_child_browser(
                            child, comms, job_id, "cancelled", parent_session=parent_session
                        )
                    )
                )
                await _publish_terminal_outcome(
                    comms,
                    emit,
                    job=job,
                    job_id=job_id,
                    label=label,
                    status="cancelled",
                    announced=announced,
                    cut_off_cause=cancelled_cause,
                    cut_off=str(final.get("cut_off") or ""),
                )
            raise
        except Exception as exc:
            # The error text is kept on the record as well as the job row: it
            # is what the roster shows for a failed child once the row is
            # swept, which is the state an operator is most likely to be
            # looking at when they ask what went wrong.
            #
            # The CAUSE comes from the child's own classification, read off the
            # relay's cell (the loop reported its end) with the child's own flag
            # as the fallback for an arm the relay never saw — the budget guard
            # ends the child's run normally, so the relay always sees it, but a
            # cancellation that races the settle can reach here without one.
            # ``None``-safe on ``child``: this arm can fire before the child is
            # even built.
            cut_off_cause = str(final.get("cut_off_cause") or "")
            if not cut_off_cause and child is not None:
                cut_off_cause = str(getattr(child, "_cut_off_cause", "") or "")
            await stop_checkpoint_background()
            if checkpoint is not None and take_checkpoint is not None:
                await take_checkpoint(force=True)
            browser_fates = await _finish_child_browser(
                child, comms, job_id, "failed", parent_session=parent_session
            )
            failed_text = _with_browser_fates(str(exc), browser_fates)
            await _publish_terminal_outcome(
                comms,
                emit,
                job=job,
                job_id=job_id,
                label=label,
                status="failed",
                announced=announced,
                failure_evidence=str(final.get("error") or ""),
                error_text=failed_text,
                cut_off_cause=cut_off_cause,
                cut_off=str(final.get("cut_off") or ""),
            )
            if browser_fates:
                # The job ROW is what the parent's `wait`/`jobs` read, and
                # ``AsyncJobManager._run_job`` writes it as ``str(exc)`` from
                # what this arm raises (QA Q1) — re-raising the original would
                # drop the fate lines, leaving the parent unaware it now owns a
                # handed tab. Chained, so the original stays in the traceback.
                raise ChildFailedWithBrowserFates(failed_text) from exc
            raise
        finally:
            if activity is not None:
                activity.close(
                    {"completed": "ok", "cancelled": "cancelled"}.get(settled_status, "error")
                )
            await stop_checkpoint_background()
            if (
                checkpoint is not None
                and take_checkpoint is not None
                and settled_status != "completed"
            ):
                await take_checkpoint(force=True)
            if unsubscribe is not None:
                unsubscribe()
            # WITHDRAW THE LANE RECEIPT. Every settle arm (completed /
            # cancelled / failed) and every bare exception falls through this
            # single finally, so one call here covers them all — a separate
            # call per arm would be the same unlink three more times. A receipt
            # that survives this is exactly the "started, never settled"
            # reading the boot reconcile pass reports. Best-effort.
            if child is not None:
                try:
                    ledger.withdraw_lane_receipt(child._transcript.directory, job_id)
                except Exception:  # noqa: BLE001 - teardown must not fail over evidence
                    logger.warning("could not withdraw subagent lane receipt", exc_info=True)
            if comms is not None:
                # BEFORE dispose: detach fails any question still waiting on
                # this child with "it finished before answering" rather than
                # leaving the parent to burn its whole timeout on an agent
                # that no longer exists.
                comms.detach(job_id)
            if child is not None:
                browser_error = ""
                try:
                    # Disposal owns cancellation settlement for every running
                    # descendant. Await it before detaching the ledger so a
                    # cancellation cleanup's final provider delta reaches the
                    # manager accumulator even when retention evicts its row.
                    await _dispose_child(child)
                    await _hand_up_late_browser_surfaces(child, parent_session)

                    def close_allowed() -> bool:
                        # Pause can land during disposal or recovery.
                        record = comms._record(job_id) if comms is not None else None
                        return record is None or not record.paused

                    # Dispose releases the child's claim so exact cleanup can
                    # take the lease; no close is admitted after a pause lands.
                    try:
                        browser_error = await _retry_stranded_child_browser(
                            child, close_allowed=close_allowed
                        )
                    except asyncio.CancelledError:
                        # The exact cleanup has already unwound its lease. A
                        # cancelled request does not prove the surface closed.
                        # i18n: ignore structured eval-harness cleanup verdict (no product UI)
                        browser_error = "browser cleanup retry cancelled; closure unverified"
                        raise
                finally:
                    # Record the child's cleanup VERDICT on its owning ancestor
                    # BEFORE detaching the job edge (review round 2,
                    # R7-descendant / QA Q5): once this returns, nothing else
                    # holds the child object, and a settled job is not proof
                    # its resources joined cleanly. Recorded through this
                    # existing finalization path, one hop per level; the
                    # child's verdict is itself recursive, so a grandchild's
                    # failure reaches the root the same way.
                    verdict = child._cleanup_verdict_errors()
                    if browser_error:
                        verdict = (*verdict, browser_error)
                    if verdict:
                        parent_session._record_descendant_cleanup_failures(
                            child.session_id, verdict
                        )
                    if job is not None:
                        # Clear the live edge even if teardown itself fails: a
                        # retained parent row must never pin the child Session.
                        descendant_usage = child.jobs.accounting_components()
                        detach_child_manager = getattr(
                            parent_session.jobs, "detach_child_manager", None
                        )
                        if callable(detach_child_manager):
                            detach_child_manager(job_id, descendant_usage)
                        else:
                            job.descendant_usage = descendant_usage
                            job.child_jobs = None

    return runner


def _describe_child_failure(error: str, model_spec: ModelSpec | None) -> str:
    """The error a failed child settles with, naming the model when that is the point.

    A pinned child (``model_spec`` given) that dies on an auth/availability
    error is not a generic failure: the operator chose that model for this
    child, and the only correct responses are to fix the model's access or to
    consciously run the child elsewhere. Left as the provider's bare text
    (``authentication failed (HTTP 403): ...``), the parent model read it as
    a transient launch problem and retried on another tier \u2014 the observed
    path to a self-review. Naming the pinned model and saying what NOT to do
    is the cheapest intervention that changes that decision.

    Only the auth kind gets the suffix: a pinned child that fails on a
    transient 5xx should be retried on the SAME model, and the suffix would
    argue against exactly that.
    """
    if model_spec is None:
        return error
    from local_operator.providers.failover import is_rendered_auth_error

    # ``final["error"]`` is the loop's RENDERED text, not an exception, so the
    # kind is read the way the display layer reads it (``append_auth_recovery``):
    # by the stable "authentication failed" label the failover module puts in
    # front of every auth-kind error. ``classify_provider_error`` is
    # deliberately not used here — it refuses to read kinds out of text, and
    # this text is the harness's own rendering, which is the one case where
    # the prefix is authoritative.
    if not is_rendered_auth_error(error):
        return error
    pinned = f"{model_spec.provider}/{model_spec.model_id}"
    return (
        f"{error} [pinned model {pinned} is unavailable to this credential. This "
        f"child was pinned to it on purpose; do not re-run it at another effort "
        f"tier, which would silently substitute a different model. Fix access to "
        f"{pinned} or launch without 'effort' and disclose that the child inherits "
        f"the parent's model.]"
    )


async def _abort_bridge(signal: Any, child: "Session") -> None:
    """Translate the job's abort into a graceful child turn abort.

    The manager also hard-cancels the runner task, but the bridge is what
    makes the child's loop settle through its own abort machinery (persisting
    what it produced) instead of dying mid-await.
    """
    await signal.wait()
    child.abort(signal.reason or "cancelled")


async def _persist_inflight(child: "Session") -> None:
    """Publish the already-durable state of a cancelled child.

    ``Session._run_turn`` owns message durability in its ``finally`` block, and
    todo mutations are persisted at their tool-completion boundary. Keeping
    those writes with their owners means cancellation never needs a detached
    task that can retain the child or touch its transcript after disposal.
    """
    comms = getattr(child, "_subagent_comms", None)
    job_id = getattr(child, "_job_id", None)
    notify = getattr(comms, "notify_detail_persisted", None)
    if isinstance(job_id, str) and callable(notify):
        notify(job_id)


def _answered_prefix(messages: list[Any]) -> list[Any]:
    """The longest prefix whose every tool call has its result.

    Only the TAIL can be incoherent: a cancel interrupts one in-flight tool
    batch, and every earlier batch completed. So this walks back from the end
    and cuts at the last assistant message whose calls are unanswered,
    stopping at the first fully-answered one. Messages before the cut are
    untouched, which is the point — the child keeps everything it finished
    and loses only the batch it was cancelled inside.
    """
    answered = {
        message.tool_call_id
        for message in messages
        if isinstance(message, Message) and message.role == "tool" and message.tool_call_id
    }
    cut = len(messages)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not (isinstance(message, Message) and message.role == "assistant"):
            continue
        if not message.tool_calls:
            continue
        if all(call.id in answered for call in message.tool_calls):
            break
        cut = index
    return messages[:cut]


class ChildFailedWithBrowserFates(RuntimeError):
    """A failed child's error, with the runner's browser fate lines appended.

    Raised from the runner's failed arm in place of the original exception
    (chained as ``__cause__``) only when the child held a browser surface, so
    the parent-visible job error carries ``Browser: …`` like a completed
    child's result does. Every other failure re-raises unchanged.
    """


def _with_browser_fates(text: str | None, fates: list[str]) -> str | None:
    """Append the harness's browser fate lines to a child's result/error text.

    Appended by the RUNNER, after the settle, so the parent reads what actually
    happened to each tab rather than the child's claim about it — the claim is
    how an operator was twice sent to a tab teardown had already closed.
    """
    if not fates:
        return text
    return f"{text or ''}\n\n" + "\n".join(fates)


async def _finish_child_browser(
    child: "Session | None",
    comms: Any,
    job_id: str,
    outcome: str,
    *,
    parent_session: Any = None,
) -> list[str]:
    """Resource settlement precedes authoritative outcome publication.

    Pausing cancels the runner too, but is not task completion. Preserve that
    explicit lifecycle hold through dispose rather than classifying cancellation
    (or a dead process) as authority to close a suspended interaction.

    A RETAINED surface (explicit ``retain``, or the retention a pending
    ``request_access`` writes) is handed to ``parent_session`` instead of being
    closed: it exists for a human, and the child's lifetime does not bound the
    human's (see ``browser_bridge.handoff``). Everything else closes as before.

    Returns one fate line per surface (``Browser: closed ui:N`` / ``Browser:
    handed ui:N to parent <sid>`` / an honest "could not close"), derived from
    the settle result, for the runner to append to the child's outcome.
    """
    from local_operator.browser_bridge.handoff import (
        close_handed_browser_surfaces,
        hand_off,
        public_surface_label,
    )
    from local_operator.browser_bridge.resources import cleanup_disposition

    if child is None:
        return []
    record = comms._record(job_id) if comms is not None else None
    browser = getattr(child, "_browser", None)
    if browser is not None:
        browser.terminal_cleanup_generation = ""
    resource = getattr(browser, "resource", None)
    if record is not None and record.paused and resource is not None:
        if resource.generation or resource.path.exists():
            try:
                resource.initialize()
                resource.record["retention"] = "paused scope"
                resource.remember(child._browser.surface_id, state="retained")
            except (RuntimeError, OSError, ValueError):
                logger.warning("paused browser ownership changed; retained successor untouched")
        return []
    if resource is None or not callable(getattr(child, "finish_browser_scope", None)):
        # A host that built a BrowserSurface without a resource has no durable
        # ownership to settle. Reading the generation anyway raised straight
        # through the completed/failed paths, replacing the child's real outcome.
        return []
    browser = child._browser
    fates: list[str] = []
    parent_browser = getattr(parent_session, "_browser", None)
    parent_sid = str(getattr(parent_session, "session_id", "") or "")
    if parent_browser is not None and isinstance(getattr(parent_browser, "handed", None), list):
        fates.extend(
            hand_off(
                browser,
                parent_browser,
                child_session_id=str(child.session_id),
                parent_session_id=parent_sid,
            )
        )
        # Grandchildren this child's dispose is about to cancel hand their tabs
        # here late; the runner passes those up after dispose (review R1).
        browser.late_handoff_to_parent = True
    else:
        # No live parent able to own a tab: whatever grandchildren handed to
        # this child is closed with it, rather than stranded behind it.
        fates.extend(await close_handed_browser_surfaces(browser, outcome=outcome))
    if getattr(browser, "handed_to", ""):
        return fates
    surface = str(browser.surface_id or resource.record.get("surface_id", "") or "")
    result = await child.finish_browser_scope(
        scope_id=child.session_id,
        # Off the resource the branch has already proven non-None, not the
        # Session property, so this cannot fault on an unwired host.
        generation=resource.execution_generation,
        outcome=outcome,
    )
    if result.state not in ("closed", "retained"):
        logger.warning("child browser cleanup %s: %s", result.state, result.detail)
        value = resource.record
        generation = value.get("generation")
        if (
            surface
            and isinstance(generation, str)
            and generation
            and not value.get("handed_to")
            and cleanup_disposition(value)[0]
        ):
            browser.terminal_cleanup_generation = generation
    if surface:
        label = public_surface_label(surface)
        if result.state == "closed":
            fates.append(f"Browser: closed {label}")
        elif result.state == "retained":
            # Reachable only without a parent able to take it (a detached run):
            # say so instead of implying anyone owns it.
            fates.append(
                f"Browser: {label} is retained but no parent session could take it; "
                "'lop browser tabs' lists it"
            )
        else:
            detail = f": {result.detail}" if result.detail else ""
            fates.append(
                f"Browser: could not close {label} ({result.state}{detail}); it may still be open"
            )
    return fates


async def _retry_stranded_child_browser(
    child: "Session", *, close_allowed: Callable[[], bool] | None = None
) -> str:
    """Retry one exact failed close; never search session history for a target."""
    from local_operator.browser_bridge.resources import cleanup_exact
    from local_operator.session_lease import SessionLeaseHeldError

    browser = getattr(child, "_browser", None)
    if browser is None:
        return ""
    generation = getattr(browser, "terminal_cleanup_generation", "")
    if not generation:
        return ""
    browser.terminal_cleanup_generation = ""
    resource = browser.resource
    value = resource.record
    if (
        (close_allowed is not None and not close_allowed())
        or resource.directory != child._transcript.directory
        or value.get("generation") != generation
        or value.get("state") in ("closed", "retained")
        or not value.get("terminal")
        or value.get("retention")
        or value.get("handed_to")
        or browser.handed_to
    ):
        # Dispose may already have closed it; a successor or human hold is
        # not ours to settle, even when the earlier close failed.
        return ""
    try:
        # cleanup_exact owns the deadline and releases its lease in finally.
        # Await inline so cancellation cannot leave cleanup running after
        # the job settles and an in-process resume becomes possible.
        root = config_dir()
        result = await cleanup_exact(
            resource.directory,
            generation,
            config_dir=root if resource.directory.parent == root / "sessions" else None,
            close_allowed=close_allowed,
        )
    except SessionLeaseHeldError:
        # i18n: ignore structured eval-harness cleanup verdict (no product UI)
        return "browser cleanup retry refused: child execution lease is held"
    except Exception:
        # i18n: ignore structured eval-harness cleanup verdict (no product UI)
        return "browser cleanup retry failed; closure unverified"
    # Bridge details and arbitrary state strings are not safe receipt text.
    if result.admission_skipped or result.state in ("closed", "retained"):
        return ""
    if result.state == "pending":
        # i18n: ignore structured eval-harness cleanup verdict (no product UI)
        return "browser cleanup still pending after exact retry"
    # i18n: ignore structured eval-harness cleanup verdict (no product UI)
    return "browser cleanup unresolved after exact retry"


async def _hand_up_late_browser_surfaces(child: "Session", parent_session: Any) -> None:
    """Pass up tabs handed to ``child`` AFTER its own handoff ran (review R1).

    The terminal handoff (``_finish_child_browser``) runs before the child is
    disposed, but disposal is what cancels the child's still-running children,
    and each of those hands its retained tab to this child on the way out — into
    a list nobody reads again, stranding a tab a human may still be using. With
    ``late_handoff_to_parent`` set, dispose leaves them in place and this moves
    them to the parent, the next session that outlives them. The fate lines were
    already published with the child's result, so these are logged only; the
    parent's ``tabs`` listing still marks them its own and its dispose closes
    them. Teardown path: never raises.
    """
    from local_operator.browser_bridge.handoff import (
        close_handed_browser_surfaces,
        hand_off,
    )

    browser = getattr(child, "_browser", None)
    if browser is None or not getattr(browser, "handed", None):
        return
    try:
        parent_browser = getattr(parent_session, "_browser", None)
        if parent_browser is not None and isinstance(getattr(parent_browser, "handed", None), list):
            fates = hand_off(
                browser,
                parent_browser,
                child_session_id=str(child.session_id),
                parent_session_id=str(getattr(parent_session, "session_id", "") or ""),
            )
        else:
            fates = await close_handed_browser_surfaces(browser, outcome="cancelled")
        if fates:
            logger.info("late browser handoff from %s: %s", child.session_id, "; ".join(fates))
    except Exception:  # noqa: BLE001 - teardown reports, never raises
        logger.warning("late browser handoff failed", exc_info=True)


async def _dispose_child(child: "Session") -> None:
    await _settle_child_cleanup(asyncio.create_task(child.dispose()))


async def _settle_child_cleanup(dispose_task: asyncio.Task[Any]) -> None:
    """Finish child teardown even while the runner itself is being cancelled.

    Shielding alone is insufficient here: it lets teardown continue but returns
    control before descendant cancellation has settled, which makes the caller's
    accounting handoff stale. Keep joining the one dispose task after each outer
    cancellation so teardown remains single-shot and the ledger is final when
    this function returns.
    """
    while not dispose_task.done():
        try:
            await asyncio.shield(dispose_task)
        except asyncio.CancelledError:
            continue
        except Exception:
            logger.warning("subagent child session dispose failed", exc_info=True)
            return
    if not dispose_task.cancelled():
        try:
            dispose_task.result()
        except Exception:
            logger.warning("subagent child session dispose failed", exc_info=True)


async def _publish_terminal_outcome(
    comms: "SubagentComms | None",
    emit: Callable[[AgentEvent], Awaitable[None]],
    *,
    job: Any,
    job_id: str,
    label: str,
    status: str,
    error_text: str | None = None,
    result_text: str | None = None,
    cut_off_cause: str = "",
    cut_off: str = "",
    failure_evidence: str = "",
    announced: bool = True,
) -> tuple[str, str | None, str | None]:
    """Resolve and deliver the one terminal fact owned by a child run.

    A terminal outcome exists before its parent event fan-out. Cancellation in
    that fan-out must therefore interrupt delivery, not rewrite completion or
    failure into cancellation. Retrying the interrupted fan-out also reaches
    subscribers skipped when an earlier subscriber was cancelled.

    ``cut_off_cause``/``cut_off`` ride the same three surfaces as the status:
    the child's job ROW (what the panel and ``jobs.list()`` read), the emitted
    ``SubagentEndEvent`` (what the parent's stream sees), and the comms RECORD
    (the durable half that outlives the swept row). A child the loop cut off
    mid-flight used to settle with no vocabulary at all, so its parent saw a
    child that had "finished" — the reported "stopping without committing".
    """
    last_step = str(getattr(job, "last_step", "") or "")
    wip_ref = str(getattr(job, "wip_ref", "") or "")
    death_cause = cut_off_cause
    if not death_cause and status != "completed":
        directory = comms.session_dir_of(job_id) if comms is not None else None
        stops = ledger.read_stop_receipts(directory) if directory is not None else []
        stop = next((r for r in reversed(stops) if r.get("job_id") == job_id), {})
        if stop.get("mechanism") == "pause":
            death_cause = "child-paused"
        elif stop.get("mechanism") == "cancel":
            death_cause = (
                "child-parent-gone" if stop.get("actor") == "parent-teardown" else "child-cancelled"
            )
        elif status == "cancelled":
            death_cause = "child-cancelled"
        else:
            death_cause = _child_failure_cause(failure_evidence or error_text or "")
    if job is not None:
        job.death_cause = death_cause
        job.last_step = last_step
        job.wip_ref = wip_ref
    if comms is not None:
        record = comms._record(job_id)
        comms.note_checkpoint(
            job_id,
            last_step=last_step,
            wip_ref=wip_ref,
            death_cause=death_cause,
            wip_files=getattr(record, "wip_files", 0),
            wip_at=getattr(record, "wip_at", 0),
        )
        directory = comms.session_dir_of(job_id)
        if directory is not None and death_cause:
            _note_checkpoint_cause(directory, job_id, death_cause)
    outcome = (
        comms.record_outcome(
            job_id,
            status,
            error_text=error_text,
            result_text=result_text,
            cut_off_cause=cut_off_cause,
        )
        if comms is not None
        else None
    )
    resolved_status, resolved_error, resolved_result = outcome or (
        status,
        error_text,
        result_text,
    )
    if job is not None:
        # The row is the LIVE surface: ``subagent_panel.status_glyph`` reads it
        # as ``cut_off=bool(job.cut_off_cause)`` and renders the word "cut off".
        # Written here rather than at the call sites so every settle arm (the
        # clean, the cancelled and the failed one) stamps it exactly once.
        job.cut_off_cause = cut_off_cause
    event = SubagentEndEvent(
        job_id=job_id,
        label=label,
        status=resolved_status,
        last_step=last_step,
        wip_ref=wip_ref,
        death_cause=death_cause,
        error_text=resolved_error,
        result_text=resolved_result,
        cut_off_cause=cut_off_cause,
        cut_off=cut_off,
        announced=announced,
    )
    try:
        await emit(event)
    except asyncio.CancelledError:
        # ``jobs.cancel`` stamps cancellation before interrupting this runner.
        # The terminal fact already won, so restore its live row before retrying
        # delivery to handlers skipped by the interrupted fan-out.
        if job is not None:
            job.status = resolved_status
            job.error_text = resolved_error
            job.result_text = resolved_result
        await emit(event)
    return resolved_status, resolved_error, resolved_result


def _display_model_name(selector: str) -> str:
    """The product's own vocabulary for one ``provider/model_id`` selector.

    ``model/naming.py``'s honesty rule decides: a display name only where one
    names this model and no other, else the selector itself. Shared by the two
    halves of the notice pair so neither can be spelled in a vocabulary the
    other does not speak.
    """
    provider, _, model_id = selector.partition("/")
    return model_label_forms(provider, model_id).full


def _pinned_fallback_notice(
    label: str,
    role: str,
    requested: str,
    effective: str,
    reason: str,
    *,
    requested_effort: str | None = None,
    actual_effort: str | None = None,
) -> str:
    """The notice a pinned child's fallback shows on the PARENT's stream.

    Four facts, because a reader must be able to judge the substitution without
    opening anything: WHICH child (its label and role), WHAT the launch asked
    for (the pin), what is ACTUALLY serving, and the route edge's own cause
    phrase. The cause is carried VERBATIM — never re-derived here — so the
    enrichment that names the refusing provider and the failure kind (done at
    the descent point, where the classification already exists) reaches this
    surface unchanged; an absent reason leaves the sentence without a cause
    clause rather than inventing one.

    A FIFTH fact when it applies: the reasoning level. A model swap can also
    cost depth — the target keeps the requested effort only where its own
    ladder accepts it and otherwise runs at its default
    (``failover.spec_for_target``), so a pin launched at ``xhigh`` can land on a
    model thinking at nothing in particular. That is a quieter loss than the
    model swap and lands on the same row, which is why the design note requires
    the drop be named rather than discovered. The clause appears only when the
    two levels DIFFER (``jobs.effort_fallback_clause``), so a hop that kept the
    level adds nothing, and it
    sits between the model pair and the cause clause in both this sentence and
    the durable completion row, so the reader sees one relation in one order.

    It states the hop it is built FOR — the first descent of an episode, the
    only one that gets a notice — and not the episode's final state: a later hop
    may clamp the level further or restore it, and the durable completion row
    (``Session._job_result_message``) is the surface that follows the child to
    where it ended up. A reader comparing the two across a multi-hop episode can
    see them differ, which is why the split is stated here rather than left to be
    discovered.

    The two models are stated in the PRODUCT's vocabulary — resolved display
    names where naming can vouch for one, else the selector — and as an
    ``A → B`` pair, the same relation spelling the band's badge uses, rather
    than words the badge does not (design D4 / UX U3). The pair is joined with
    non-breaking spaces INSIDE each display name too — the names carry spaces
    of their own — because the notice's own wrap breaks on ASCII spaces only
    (``transcript.wrap_cells``): with a plain-space join the pair still split
    (`…Sonnet 5.5 →` / `DeepSeek Flash…`) at exactly the widths this fix
    exists for. The pair reads identically in every renderer and copies as
    visible spaces; the rest of the sentence wraps as prose. The effort clause
    is deliberately NOT joined that way: its two halves are single words of a
    closed vocabulary, so a wrap inside it cannot split a display name from its
    partner and misread as a false pairing.
    """
    role_clause = f" ({role})" if role else ""
    cause = f" — {reason.strip()}" if reason.strip() else ""
    effort = effort_fallback_clause(requested_effort, actual_effort)
    pin = _display_model_name(requested).replace(" ", "\u00a0")
    running = _display_model_name(effective).replace(" ", "\u00a0")
    pair = f"{pin}\u00a0→\u00a0{running}"
    return f"subagent '{label}'{role_clause} pinned {pair}{effort}{cause}."


def _pinned_return_notice(label: str, role: str, requested: str, previous: str) -> str:
    """The parent-stream line for a pinned child's route RETURNING to its pin.

    The other half of :func:`_pinned_fallback_notice`, in the same vocabulary
    and pair spelling. Without it the parent heard the descent and never the
    recovery, so it could only infer from silence which model finished the
    child's work.
    """
    role_clause = f" ({role})" if role else ""
    pin = _display_model_name(requested).replace(" ", "\u00a0")
    was = _display_model_name(previous).replace(" ", "\u00a0") if previous else ""
    left = f" (was {was})" if was else ""
    return f"subagent '{label}'{role_clause} back on pinned {pin}{left}."


def _make_relay(
    job_id: str,
    label: str,
    job: Any,
    jobs_manager: "AsyncJobManager",
    emit: Callable[[AgentEvent], Awaitable[None]],
    report_progress: Callable[[str], None],
    final: dict[str, Any],
    owner_jobs: Any = None,
    comms: Any = None,
    announced: bool = True,
    on_tool_end: Callable[[str, str, bool], Awaitable[None]] | None = None,
    on_assistant_message: Callable[[str, tuple[str, ...], str | None], None] | None = None,
    on_tool_result: Callable[[str, dict[str, Any], list[Any], bool], None] | None = None,
) -> Callable[[AgentEvent], Awaitable[None]]:
    """The child-stream handler: trajectory + throttled parent relay.

    EVERY child event lands in the trajectory; only message boundaries, tool
    starts/ends and the FIRST text delta of a message become parent-stream
    progress events — per-delta relaying would flood the parent stream while
    a child streams a long message.

    The progress string is what the child's ROW says it is doing, and it is
    phrased the way the main conversation's working line phrases the parent's
    step (:mod:`local_operator.harness.intent`): the model's own intent while a
    tool runs, ``running N tools`` for a batch, ``responding`` while prose is
    actually streaming, ``thinking`` for a model call in flight with nothing
    streamed yet. It used to read ``tool: bash done`` — the mechanism rather
    than the work, which is the exact narration the intent field exists to
    replace, and a reader watching both surfaces at once should not have to
    learn two vocabularies for one state.

    ``responding`` is keyed to the first ``MessageUpdateEvent`` with text, NOT
    to ``MessageStartEvent``. The loop yields ``message_start`` from a
    placeholder at the top of EVERY provider call, before the request is even
    built (``loop._model_turn``), and a tool-only turn streams tool-call
    deltas that never become a ``MessageUpdateEvent`` at all — so keying on
    ``message_start`` said ``responding`` for the whole of every model call,
    including ones that never produced a word of prose. The main working line
    already keys on the first delta (it mounts its streaming block there), and
    this relay has to agree with it.

    ``running`` is the live tool-call set, kept because the phrase for a batch
    is a COUNT: a relay that only remembered the last event said ``thinking``
    the moment one call of three settled, with two still running.
    """
    running: dict[str, str] = {}
    #: Whether the current assistant message has already reported
    #: ``responding``. One report per message: the transition is the news, and
    #: re-reporting on every delta is the flood the docstring rules out.
    streaming = False
    #: Events relayed by this job so far. Counts RELAYS, not retained entries,
    #: so it keeps rising past the cap and never reissues a number an evicted
    #: event already used — see :data:`TRAJECTORY_SEQ_KEY`.
    relayed = 0
    #: Text deltas of the CURRENT assistant message not yet written to the
    #: trajectory, and the timer that will write them. See ``flush_text``.
    pending_text: list[str] = []
    pending_event: list[MessageUpdateEvent] = []
    flush_handle: list[asyncio.TimerHandle] = []

    def append_record(record: dict[str, Any]) -> None:
        nonlocal relayed
        # Stamped BEFORE the append and never revised, because this is the
        # identity the subagent page keys its rows by and the eviction two
        # lines below is precisely what makes list position unusable for
        # that (see TRAJECTORY_SEQ_KEY). Overwritten unconditionally rather
        # than defaulted, so an event that somehow already carries the key
        # cannot inject a duplicate identity into its parent's page.
        record[TRAJECTORY_SEQ_KEY] = relayed
        relayed += 1
        job.trajectory.append(record)
        overflow = len(job.trajectory) - TRAJECTORY_CAP
        if overflow > 0:
            del job.trajectory[:overflow]

    def flush_text(*, from_timer: bool = False) -> None:
        """Write the buffered text deltas as ONE ``message_update`` row.

        WHY TEXT IS COALESCED. The loop yields one ``MessageUpdateEvent`` per
        provider text chunk -- roughly one per token. Appending each as its own
        trajectory row had two costs, both measured with
        ``scripts/bench_subagent_fanout.py``:

        * the WINDOW: a child streaming a long answer filled the 500-row cap
          with deltas (489 of 500 rows in a 3-turn run), evicting the tool
          calls the subagent page exists to show -- the same defect the
          reasoning skip above fixed for the thinking channel;
        * the LOOP: every append invalidates the parent's roster memo, so the
          parent's 50 ms coalescer re-froze and re-shipped rows at token rate
          for every streaming child. With a viewer attached that refresh was
          about half of all process CPU at 16 children.

        LOSSLESS FOR THE PAGE. The page folds ``message_update`` rows by
        concatenating their ``delta`` per message id
        (``tui/widgets/subagent_view.py``) and ``message_end`` then adopts the
        authoritative text, so one row holding the concatenation renders the
        same text as the N rows it replaces. The page still streams, at the
        ``SUBAGENT_TEXT_FLUSH_S`` cadence instead of per token.

        ORDER IS PRESERVED because every non-delta event flushes FIRST, so a
        coalesced row can never land after a later event and the relay's
        monotonic stamp still orders rows exactly as the child emitted them.
        """
        while flush_handle:
            flush_handle.pop().cancel()
        if not pending_text or not pending_event:
            pending_text.clear()
            pending_event.clear()
            return
        latest = pending_event[-1]
        delta = "".join(pending_text)
        pending_text.clear()
        pending_event.clear()
        if job is None or job.trajectory is None:
            return
        record = latest.model_dump(mode="json")
        record["delta"] = delta
        append_record(record)
        if from_timer:
            # A boundary flush rides the event that caused it, which already
            # reaches the parent's roster coalescer through the comms watcher.
            # A TIMER flush has no such event behind it, so it says so itself
            # -- otherwise a child that streams prose and then goes quiet would
            # leave its last quarter-second of text unpublished until its next
            # event. Transient: the durable roster sidecar holds no trajectory.
            notify = getattr(jobs_manager, "_notify_transient_job_change", None)
            if callable(notify):
                notify()

    completed_intents: dict[str, str] = {}
    started_args: dict[str, dict[str, Any]] = {}

    async def relay(event: AgentEvent) -> None:
        nonlocal streaming
        # The model's private reasoning is display-only and has NO row on the
        # subagent page, so it must not consume a slot in this bounded window:
        # reasoning is one event per reasoning token, and 250 of them per model
        # call silently evicted the tool calls and messages the page exists to
        # show (review round 1, MAJOR-1 — measured: three tool rows became one
        # with 250 fragments per call, all three stayed with none). Coalescing
        # would still spend a slot per model call on a row nothing can paint,
        # so the family is dropped here and the parent's own stream keeps
        # receiving it untouched.
        if isinstance(event, MessageUpdateEvent) and event.delta:
            # Buffered, not appended: see ``flush_text``. A text chunk for a
            # DIFFERENT message than the buffered one flushes first, so one
            # coalesced row never spans two messages.
            if pending_event and getattr(pending_event[-1].message, "id", None) != getattr(
                event.message, "id", None
            ):
                flush_text()
            pending_text.append(event.delta)
            pending_event[:] = [event]
            if not flush_handle:
                flush_handle.append(
                    asyncio.get_running_loop().call_later(
                        SUBAGENT_TEXT_FLUSH_S, lambda: flush_text(from_timer=True)
                    )
                )
        elif not isinstance(event, ReasoningDeltaEvent):
            # Any other event is a boundary: the buffered text precedes it.
            flush_text()
            if job is not None and job.trajectory is not None:
                append_record(event.model_dump(mode="json"))
        progress: str | None = None
        if isinstance(event, ToolExecutionStartEvent):
            streaming = False
            completed_intents[event.tool_call_id] = event.intent or ""
            started_args[event.tool_call_id] = dict(event.args or {})
            running[event.tool_call_id] = tool_activity(event.tool_name, event.intent)
            progress = batch_activity(list(running.values()))
        elif isinstance(event, ToolExecutionEndEvent):
            tool_args = started_args.pop(event.tool_call_id, {})
            if on_tool_result is not None:
                # A launcher's observer (``ChildSurface``) must not break the
                # relay that settles the job it is observing.
                with contextlib.suppress(Exception):
                    on_tool_result(
                        event.tool_name,
                        tool_args,
                        list(event.result.content),
                        bool(event.is_error or event.result.is_error),
                    )
            if on_tool_end is not None:
                await on_tool_end(
                    event.tool_name, completed_intents.pop(event.tool_call_id, ""), event.is_error
                )
            running.pop(event.tool_call_id, None)
            # Back to the model as soon as the batch empties: a settled call is
            # not the child's current activity, and the ledger the page draws
            # already carries its outcome.
            progress = batch_activity(list(running.values())) if running else ACTIVITY_THINKING
        elif isinstance(event, MessageStartEvent):
            # A model call is in flight and nothing has streamed: that is
            # ``thinking``, not ``responding`` — see the docstring for why this
            # event cannot mean prose. The user placeholder the loop yields for
            # a steered prompt is not a model call, so it reports nothing.
            streaming = False
            message = event.message
            if isinstance(message, Message) and message.role == "assistant":
                progress = ACTIVITY_THINKING
        elif isinstance(event, MessageUpdateEvent):
            # Text is actually arriving. Report the transition once per
            # message, and only when no tool is running: a call that is still
            # executing is the child's activity, and prose arriving beside it
            # (a provider that narrates before a batch settles) does not
            # outrank it — the same priority the main working line applies.
            if event.delta and not streaming and not running:
                streaming = True
                progress = ACTIVITY_RESPONDING
        elif isinstance(event, MessageEndEvent):
            streaming = False
            message = event.message
            if isinstance(message, Message) and message.role == "assistant":
                # Capture the last assistant text as the job's result.
                final["text"] = message.text
                if on_assistant_message is not None:
                    # A launcher's observer (``ChildSurface``) must not break
                    # the relay that settles the job it is observing.
                    with contextlib.suppress(Exception):
                        on_assistant_message(
                            message.text or "",
                            tuple(call.name for call in message.tool_calls),
                            message.stop_reason,
                        )
                _accumulate_usage(job, message.usage)
                note_usage_changed = getattr(owner_jobs, "note_usage_changed", None)
                if callable(note_usage_changed):
                    note_usage_changed()
                jobs_manager._notify_roster_change()
                progress = ACTIVITY_THINKING
        elif isinstance(event, ModelChangeEvent):
            # Keep the job row's label truthful about which model is doing the
            # child's work — the band and the jobs list read it live, and a
            # child that fell over to another provider mid-run is exactly what
            # a reader of those surfaces needs to know.
            if job is not None:
                effective = f"{event.provider}/{event.model_id}"
                previous_label = str(getattr(job, "model_label", "") or "")
                job.model_label = effective
                if event.context_window > 0:
                    job.context_window = event.context_window
                # Pin integrity, the loud half. A PINNED child (``owns_model``)
                # the route has taken off its requested model is the failure
                # this harness must never let pass silently: the pin exists so
                # a review cannot collapse onto the author's model, and a quiet
                # substitution restores exactly that collapse — "Independence
                # that can silently collapse into self-review is not
                # independence" (Session._launch_subagent). The marker and its
                # ONE notice are stamped HERE because the relay is where the
                # child's route edge meets the parent's job row, and the SAME
                # edge restores the state when the requested model serves
                # again. An unpinned child (``requested`` empty) inherits the
                # parent's routing and carries none of this by design.
                requested = str(getattr(job, "requested_model_label", "") or "")
                # The effort half of the same disclosure, read from the
                # registration stamp. Kept BESIDE the model comparison rather
                # than inside it: a fallback may keep the level it was given
                # (the target's ladder accepts it) and still be a substitution,
                # and the two clauses are then not both true.
                requested_effort = getattr(job, "requested_effort", None)
                if getattr(job, "owns_model", None) is True and requested:
                    if event.is_fallback and effective != requested:
                        was = bool(getattr(job, "model_fallback", False))
                        job.model_fallback = True
                        job.model_fallback_reason = str(event.reason or "")
                        # The level the fallback IS on, straight off the edge
                        # that moved the child: ``None`` means the target model
                        # exposes no effort knob, which the renderers spell
                        # ``model default``. Recorded on every hop of the
                        # episode, so the completed row names the LAST one.
                        job.model_fallback_effort = event.effort
                        if not was:
                            # ONE notice per fallback EPISODE. A later hop to
                            # another fallback updates the row's label (and so
                            # the badge) without re-announcing the descent, and
                            # a recovery clears the flag so a genuinely new
                            # episode speaks again. That makes this notice the
                            # ANNOUNCEMENT rather than the record: it describes
                            # the hop that TRIGGERED it, while a later hop in the
                            # same episode may clamp the level further (or
                            # restore it) with no second notice. The row's
                            # effort is rewritten on every hop, so the durable
                            # COMPLETION ROW is the surface that follows the
                            # child to where it ended up, and the two legitimately
                            # differ across a multi-hop episode —
                            # ``test_a_two_hop_episode_leaves_the_notice_on_the_first_hop``
                            # pins both directions.
                            await emit(
                                NoticeEvent(
                                    text=_pinned_fallback_notice(
                                        label,
                                        str(getattr(job, "agent_role", "") or ""),
                                        requested,
                                        effective,
                                        str(event.reason or ""),
                                        requested_effort=requested_effort,
                                        actual_effort=event.effort,
                                    ),
                                    kind="warning",
                                    headline=f"'{label}' fell back to {effective}",
                                )
                            )
                    elif not event.is_fallback and effective == requested:
                        # Recovery edge: the requested model serves again, so
                        # the marker must not outlive it — a stale badge would
                        # claim a substitution that has ended.
                        if bool(getattr(job, "model_fallback", False)):
                            # Said once per episode, like the descent: the
                            # parent must hear the return too, not infer it.
                            await emit(
                                NoticeEvent(
                                    text=_pinned_return_notice(
                                        label,
                                        str(getattr(job, "agent_role", "") or ""),
                                        requested,
                                        previous_label,
                                    ),
                                    kind="info",
                                    headline=f"'{label}' back on {requested}",
                                )
                            )
                        job.model_fallback = False
                        job.model_fallback_reason = ""
                        # Cleared with the flag, never left to be read as "this
                        # fallback runs at its model's default": after a
                        # recovery there is no fallback effort to name at all.
                        job.model_fallback_effort = None
                jobs_manager._notify_roster_change()
        elif isinstance(event, AgentEndEvent):
            if event.error:
                final["error"] = event.error
            # The child's OWN classification, carried rather than re-derived:
            # ``Session._classify_cut_off`` has already decided whether this end
            # is involuntary, and re-deciding from ``error`` here would answer
            # the same question in a second place — the drift this taxonomy
            # exists to remove. Both fields default to "", so a clean child end
            # and an OLD child runtime that has never heard of them both leave
            # the cells empty.
            if event.cut_off_cause:
                final["cut_off_cause"] = event.cut_off_cause
                final["cut_off"] = event.cut_off
            # REJOIN the answer across an output-limit continuation. The last
            # assistant message is the right "what did it say" for every run
            # whose answer is one message, and it is only the TAIL of one when
            # ``continue_truncated_answer`` split the answer in two with the
            # harness chrome prompt between them. Handing the parent that tail
            # alone loses the beginning of the deliverable mid-word with no
            # marker -- strictly worse than the cut-but-coherent beginning this
            # change exists to repair (agent review round 1, B-1).
            joined = _final_answer_text(event.messages)
            if joined:
                final["text"] = joined
        if progress is not None:
            # Same string into latest_details so the 1 Hz jobs.list() poll
            # and the event stream agree about what the child is doing.
            report_progress(progress)
            # And the same moment onto the comms RECORD, so the stamp survives a
            # path that never sees the job row (a nested child after a restart).
            # Best-effort inside note_progress; the relay must not care.
            if comms is not None:
                comms.note_progress(job_id)
            await emit(
                SubagentProgressEvent(
                    job_id=job_id, label=label, progress=progress, announced=announced
                )
            )

    return relay


def _final_answer_text(messages: "list[Any]") -> str:
    """The child's final answer, REJOINED across an output-limit continuation.

    The relay's ``final["text"]`` is the last assistant message's text, which is
    the correct deliverable for every run whose answer is one message. The
    ``continue_truncated_answer`` arm splits ONE answer into two assistant
    messages with ``CONTINUE_TRUNCATED_ANSWER_PROMPT`` between them; without this
    join the parent's ``result_text`` is the second half only -- the beginning
    gone, mid-word, with no marker -- so the repair would deliver a worse answer
    than the truncation it repairs.

    Walks back from the last assistant text and keeps walking ONLY across that
    exact chrome prompt, so a run with ordinary tool narration still reports its
    last message (the previous behaviour) and cannot accidentally concatenate
    unrelated assistant turns.
    """
    from local_operator.harness.loop import CONTINUE_TRUNCATED_ANSWER_PROMPT

    # The walk STARTS at the last assistant row, and only when that row HAS
    # text. An empty final row means the run produced no answer at all (a
    # wordless stop), and starting the walk past it would hand the parent an
    # EARLIER assistant message -- stale narration like "Let me check the files."
    # in place of the "" it has always received (agent review round 2, M-1). So
    # an empty start keeps the old answer, exactly.
    start = -1
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "role", "") == "assistant":
            start = i
            break
    if start < 0 or not (getattr(messages[start], "text", "") or ""):
        return ""

    parts: list[str] = []
    idx = start
    while idx >= 0:
        text = getattr(messages[idx], "text", "") or ""
        if not text:
            break
        parts.append(text)
        prompt_idx = idx - 1
        if (
            prompt_idx >= 0
            and getattr(messages[prompt_idx], "role", "") == "user"
            and (getattr(messages[prompt_idx], "text", "") or "")
            == CONTINUE_TRUNCATED_ANSWER_PROMPT
        ):
            prev = prompt_idx - 1
            while prev >= 0 and getattr(messages[prev], "role", "") != "assistant":
                prev -= 1
            idx = prev
            continue
        break
    return "".join(reversed(parts))


def _accumulate_usage(job: Any, usage: "Usage | None") -> None:
    """Fold one child ``message_end``'s usage into the job's running total.

    Summed per assistant message rather than taken from the final one: a
    tool-using child spends most of its tokens in the earlier model calls of
    the same run, so the last message's usage understates the child by
    whatever the tool loop cost.

    ``context_tokens`` is point-in-time (how full the child's window was on
    that request), so it is REPLACED, never summed. The field stays ``None``
    until a provider actually reports something: a zeroed total would read as
    "this child used nothing" when the truth is "nobody told us".
    """
    if job is None or usage is None:
        return
    from local_operator.tui.costs import turn_cost

    # Price detached leaf calls while the owning runtime still has the serving
    # model metadata. A viewer has neither that memo nor necessarily credentials;
    # durable estimates must survive that process boundary without becoming bills.
    components = []
    for item in usage.cost_components or [usage]:
        component = item.model_copy(deep=True)
        provider, _, model_id = (getattr(job, "model_label", None) or "").partition("/")
        component.provider = component.provider or provider or None
        component.model_id = component.model_id or model_id or None
        if component.usd_cost is None and component.estimated_usd_cost is None:
            component.estimated_usd_cost = turn_cost(
                f"{component.provider}/{component.model_id}", component
            )
        components.append(component)
    total = job.usage
    if total is None:
        first = usage.model_copy()
        first.cost_components = components
        # An aggregate receipt is meaningful only when it covers the aggregate.
        # Components retain each call's receipt, so leave the outer field unset
        # and force readers through the provenance-preserving path.
        first.usd_cost = None
        first.estimated_usd_cost = None
        job.usage = first
        return
    total.input_tokens += usage.input_tokens
    total.output_tokens += usage.output_tokens
    total.cache_read_tokens += usage.cache_read_tokens
    total.cache_write_tokens += usage.cache_write_tokens
    # The TTL split of the write count folds exactly where the write count
    # does (they are subsets of it; see ``Usage.cache_write_1h_tokens``), so
    # the job aggregate can price the two rates apart the moment a reader
    # needs to.
    total.cache_write_5m_tokens += usage.cache_write_5m_tokens
    total.cache_write_1h_tokens += usage.cache_write_1h_tokens
    # Child failover can mix provider receipts and table-priced calls. Preserve
    # every original call so the TUI can price each one independently instead of
    # treating one receipt as authoritative for the aggregate token buckets.
    total.cost_components.extend(components)
    total.usd_cost = None
    total.estimated_usd_cost = None
    if usage.context_tokens is not None:
        total.context_tokens = usage.context_tokens


@dataclass(frozen=True)
class _ChildMcp:
    """The child's slice of the parent's MCP surface (see :func:`_child_mcp_wiring`).

    ``attach`` is called once, after the child Session exists, because lazy
    activation has to refresh the child's inventory and the closure cannot
    hold a session that has not been constructed yet.

    ``catalogue`` is a callable and not a string, matching the parent's
    ``knowledge_hooks.mcp_catalogue`` exactly: a ``reload()`` replaces
    ``McpManager._configs`` wholesale, and a catalogue frozen at child build
    would go on advertising a server the operator just removed while hiding
    one they just added.
    """

    tools: list[AgentTool]
    catalogue: Callable[[str], str]
    resolve: Callable[[str], str | None]
    attach: Callable[["Session"], None]


#: Attribute stamped on a child Session recording that IT was built under an
#: MCP activation denial. Read back off ``parent_session`` when that child
#: delegates, which is what makes the denial inherit at any depth of LIVE
#: delegation.
#:
#: It is in-memory Session state and nothing re-derives it, so it does not by
#: itself survive a resume: ``hub op='resume'`` builds a new Session against
#: the comms-owning root rather than the child's real parent.
#:
#: The denial therefore has to be carried at THREE widening scopes, and it took
#: three review rounds because each one held at its own scope while leaking at
#: the next:
#:
#: 1. this attribute — one live lineage, read off ``parent_session`` when a
#:    child delegates (R1: without it, depth 2 escaped);
#: 2. ``_ChildRecord.restricted`` — one process, stamped at ``attach`` and fed
#:    back through ``run_subagent(restricted=...)`` (R5: without it, a resume
#:    escaped);
#: 3. ``snapshot``/``restore`` of that field — across a process exit, since the
#:    roster sidecar is how a child that settled hours ago is resumed at all
#:    (R6: without it, a resume after a restart escaped).
#:
#: ALL THREE are required. Removing any one reopens the escalation on exactly
#: the path the other two do not cover, and the failure is silent — the child
#: comes back merely wider, not broken.
#:
#: A named constant rather than two spelled-out ``getattr``/``setattr`` strings:
#: the reader and the writer are ~200 lines apart, and a typo in either would
#: silently reopen the escalation it exists to close — the failure mode is a
#: quiet loss of a security boundary, not an exception.
MCP_DENIED_ATTR = "_mcp_activation_denied"

#: Rendered in place of a tool schema when a tool-restricted role reads
#: ``mcp://<server>/<tool>``. It names the boundary and what the child still
#: has, because a child told only "no" retries the same URL; a child told the
#: rule reports it to the parent, which is the outcome the delegation wants.
_MCP_ACTIVATION_DENIED = (
    "This role runs on a restricted tool allowlist, so it can use the MCP "
    "tools its parent had already enabled but cannot enable new ones. Use the "
    "tools already in your inventory, or report to your parent (`hub`) that "
    "this tool needs enabling on its side."
)

#: Rendered in place of a tool schema when a child reads an ``mcp://`` tool URL
#: of a server declared ``ownTurnOnly`` (see ``MCPStdioServerConfig``). The
#: server belongs to the OWNING session's own turn: a child discovers it but
#: must route the work back to the parent, the only session that can act.
_OWN_TURN_ONLY_DENIED = (
    "This MCP server is reserved for the owning session's own turn "
    "(`ownTurnOnly`): a delegated child neither inherits its tools nor can "
    "enable them. If the task needs this server, report to your parent "
    "(`hub`) so the parent's own turn makes the call."
)


def _with_intent_mode(tool: AgentTool, *, include_intent: bool) -> AgentTool:
    """Align ``tool.parameters`` with ``include_intent`` without mutating ``tool``.

    * ``include_intent=False`` strips our injected ``i`` property (preserving
      any tool-owned ``i`` parameter via :func:`strip_injected_intent`).
    * ``include_intent=True`` applies our injected ``i`` property when absent
      (preserving any tool-owned ``i`` parameter via :func:`apply_intent_schema`).

    Non-destructive: returns ``tool`` unchanged when its schema already matches
    the target mode, and builds a shallow ``model_copy`` otherwise so shared
    parent/manager ``AgentTool`` objects are never mutated.
    """
    from local_operator.harness.intent import (
        INTENT_FIELD,
        apply_intent_schema,
        intent_is_injected,
        strip_injected_intent,
    )

    if not include_intent:
        if not intent_is_injected(tool.parameters):
            return tool
        return tool.model_copy(update={"parameters": strip_injected_intent(tool.parameters)})

    if intent_is_injected(tool.parameters):
        return tool
    props = (tool.parameters or {}).get("properties")
    if isinstance(props, Mapping) and INTENT_FIELD in props:
        return tool
    return tool.model_copy(
        update={"parameters": apply_intent_schema(tool.parameters, include_intent=True)}
    )


class _ChildMcpResourceView:
    """Read-only ``McpResourceManager`` proxy aligning tool schemas for a child.

    A child may override its parent's ``include_tool_intent`` mode (for example
    a zero-intent child under an interactive parent, or an intent-enabled child
    under a headless parent). Wrapping the borrowed parent manager here keeps
    ``mcp://<server>/<tool>`` and ``mcp://?search=...`` inline schemas aligned
    with the child's own policy without mutating the parent's cached tool
    objects.
    """

    __slots__ = ("_manager", "_include_tool_intent")

    def __init__(self, manager: Any, *, include_tool_intent: bool) -> None:
        self._manager = manager
        self._include_tool_intent = bool(include_tool_intent)

    def get_all_server_names(self) -> list[str]:
        return list(self._manager.get_all_server_names())

    def get_connection_status(self, name: str) -> str:
        return str(self._manager.get_connection_status(name))

    def get_server_config(self, name: str) -> object | None:
        return self._manager.get_server_config(name)

    def get_server_tools(self, name: str) -> list[AgentTool]:
        return [
            _with_intent_mode(tool, include_intent=self._include_tool_intent)
            for tool in self._manager.get_server_tools(name)
        ]

    def get_tool_meta(self, tool_name: str) -> Mapping[str, object] | None:
        return self._manager.get_tool_meta(tool_name)


def _child_mcp_wiring(
    parent_session: "Session",
    *,
    restricted: bool = False,
    include_tool_intent: bool = True,
    tool_gate: ChildToolGate | None = None,
) -> _ChildMcp | None:
    """Give the child the PARENT's MCP surface, on the parent's live manager.

    The reported failure: a delegated task could not call the Linear MCP tools
    its parent had, so it reached for the parent's stored OAuth token and made
    raw API calls instead. A child built from ``create_tools`` alone has no MCP
    tools, no ``mcp://`` resolver and no catalogue, so from inside the child
    those servers do not exist at all — improvising with credentials is the
    only route left, which is a capability gap and a credential-handling
    problem at once.

    The child BORROWS the parent's manager instead of running a second
    discovery pass: discovery costs a process spawn or an HTTP round trip per
    server plus an OAuth exchange, the duplicate connections would live for one
    prompt, and two managers racing the same refresh is exactly the token churn
    the shared auth store exists to prevent. Borrowing has two consequences,
    both deliberate. The child registers NO dispose hook — ``disconnect_all``
    belongs to the parent, and a child tearing the servers down mid-session
    would break the parent. And the child does NOT call
    ``set_on_tools_changed``: that is a single slot the parent already holds,
    so installing there would freeze the PARENT's inventory for the rest of the
    session. ``on_incident`` and ``on_recovery`` are the same shape and carry
    the same prohibition — a child installing either would silently REPLACE
    the parent's sink, and the parent would stop hearing about MCP failures
    and recoveries for the rest of the session. This is already correct
    because ``attach_mcp_dispose`` (which installs both) is never called for a
    child; do not add them here.

    The cost is that a reconnect during the child's run leaves the
    child holding stale ``AgentTool`` objects, which is harmless — their
    execute closes over the manager plus the (server, tool) pair, so calls
    still route and still reconnect (``manager._execute_tool_call``); only a schema
    changed mid-run is missed, over a window bounded by one prompt.

    Selection is the parent's lazy path unchanged: ``read mcp://<server>``
    lists a server, ``read mcp://<server>/<tool>`` shows one tool's schema
    inline and DEFERS it — callable through the child's fallback resolver, not
    published into the child's tools array (only an over-cap schema is
    published, see ``make_mcp_resolver``). The child starts from two parent
    sets. PUBLISHED: exactly what is in the parent's live tool list right now,
    derived from it rather than plumbed out of ``wire_mcp_into_session``'s
    closure — a tool the manager knows is in that list exactly when the parent
    has it enabled, so the fact is already public, and it is lean by
    construction: per-tool reads defer, and the parent's cold-boundary demotion
    has already taken idle published schemas out. Every schema in it is re-sent
    on each of the child's requests, which is why nothing beyond the parent's
    enabled set is published here. DEFERRED: a copy of the parent's
    ``_mcp_deferred_origins``, which includes everything the parent demoted, so
    a tool the parent used earlier still resolves in the child by name or via
    eval ``tool(...)`` — demoted never means unreachable. The copy is the
    child's own: its discoveries do not leak back into the parent.

    ``restricted`` is the tool-allowlist case (a reviewer, a scout). Such a
    child used to get NO MCP at all, which cost it the reads its role is made
    of — an MCP server is frequently the only route to the ticket, the design
    doc or the log the research was about — while the write risk it was
    protecting against is not evenly distributed: a server's tools are minted
    ``approval_tier="exec"`` because their side effects are unknowable from
    here, so the harness cannot tell a read tool from a write tool by
    inspection. The line drawn instead is the one the code CAN enforce
    honestly: INHERIT what the parent already enabled (the parent chose those
    tools for this very task and remains accountable for them), and refuse to
    ENABLE anything further, so a restricted role can never widen its own
    surface past its delegator's. Discovery still resolves, because reading the
    catalogue enables nothing.

    That claim only holds because restriction is INHERITED at
    ``_build_child_session`` rather than recomputed per child from its own
    profile. A delegating restricted role would otherwise launder the denial
    through a grandchild: it keeps ``task``, its child rebuilds with no profile
    and so counts as unrestricted, and it activates into this same borrowed
    manager. See the ``restricted`` computation there.

    ``None`` when the parent has no manager: MCP unconfigured, SDK missing, or
    a bare ``Session`` built by a host that never wired one.
    """
    manager: McpManager | None = getattr(parent_session, "mcp_manager", None)
    if manager is None:
        return None

    from local_operator.mcp.resources import make_mcp_resolver, render_mcp_catalogue

    def origin(tool: AgentTool) -> tuple[str, str] | None:
        meta = manager.get_tool_meta(tool.name)
        if meta is None:
            return None
        return (str(meta.get("server_name", "")), str(meta.get("mcp_tool_name", "")))

    enabled: set[tuple[str, str]] = {
        found for tool in parent_session._tools if (found := origin(tool)) is not None
    }
    # Deferred discoveries remain callable through the validated fallback
    # path without entering the advertised tool-prefix. A restricted child
    # may inherit its parent's discovered set but cannot expand it.
    deferred: set[tuple[str, str]] = set(getattr(parent_session, "_mcp_deferred_origins", ()))
    child: Session | None = None

    def _prepare_tool(tool: AgentTool) -> AgentTool:
        prepared = _with_intent_mode(tool, include_intent=include_tool_intent)
        if tool_gate is not None:
            # Wrap here — not only at construction time — so deferred fallback
            # resolutions and over-cap dynamic activations (which rebuild the
            # child's MCP list from fresh ``manager.get_tools()`` objects) stay
            # bound by ``ChildSurface.tool_gate``.
            prepared = _gated_tool(prepared, tool_gate)
        return prepared

    def selected(source: list[AgentTool]) -> list[AgentTool]:
        def included(tool: AgentTool) -> bool:
            found = origin(tool)
            if found is None or found not in enabled:
                return False
            # ``ownTurnOnly`` servers belong to the parent's own turn: a child
            # neither inherits their tools nor can activate them back in.
            return not server_own_turn_only(manager.get_server_config(found[0]))

        return [_prepare_tool(tool) for tool in source if included(tool)]

    def base() -> list[AgentTool]:
        # Derived from the LIVE inventory on every activation rather than
        # snapshotted at ``attach``: the config watcher swaps fresh
        # ``task``/``agent`` objects into a child mid-run when the effort
        # tiers change, and a frozen base would silently reinstate the
        # pre-rebuild objects (with the stale ``effort`` enum) the first time
        # the child activated an MCP tool. A live tool whose metadata has
        # been dropped from the manager (``origin`` can no longer answer for
        # it) keeps its earlier classification from being rewritten to base
        # here: the cost of a transient misclassification — it stays visible
        # until the next activation — beats disappearing a tool the child
        # was already using, and the top-level path accepts the same
        # trade-off with its ``installed_mcp`` name set.
        if child is None:
            return []
        return [tool for tool in child._tools if origin(tool) is None]

    def activate(server_name: str, raw_tool_name: str) -> bool:
        # Unreachable for a restricted child: its resolver is built with
        # ``deny_activation_reason``, which returns before calling this. Kept
        # unguarded so there is ONE activation path rather than a second
        # allow-check that could drift from the resolver's.
        #
        # The return value travels back to the resolver, which is what tells the
        # user whether the schema reaches the next model call or the next turn:
        # the tools array is published once per turn (``Session._wire_tools``),
        # so a child that activates mid-turn is deferred exactly like a top-level
        # session's.
        enabled.add((server_name, raw_tool_name))
        if child is None:
            return True
        return child.refresh_tools(base() + selected(manager.get_tools()))

    def defer(server_name: str, raw_tool_name: str) -> None:
        deferred.add((server_name, raw_tool_name))

    def attach(session: "Session") -> None:
        nonlocal child
        child = session
        prior = session._fallback_tool_resolver

        def resolve_deferred(name: str) -> AgentTool | None:
            # Resolve fresh after reload/reconnect; retaining AgentTool objects
            # would execute a stale server wrapper after its transport closes.
            for tool in manager.get_tools():
                found = origin(tool)
                if tool.name != name or found not in deferred:
                    continue
                # The fallback must not hand a child what ``selected`` would
                # not: an ``ownTurnOnly`` server stays out of reach even when a
                # discovery deferred its schema (search defers rather than
                # activates on this side).
                if server_own_turn_only(manager.get_server_config(found[0])):
                    continue
                return _prepare_tool(tool)
            return prior(name) if prior is not None else None

        setattr(session, "_mcp_deferred_origins", deferred)
        session.set_fallback_tool_resolver(resolve_deferred)

    def own_turn_only_reason(server_name: str) -> str | None:
        # Asked fresh per read: a ``reload()`` replaces the manager's configs
        # wholesale, so a snapshot taken at wiring time would go stale.
        if server_own_turn_only(manager.get_server_config(server_name)):
            return _OWN_TURN_ONLY_DENIED
        return None

    resource_view = _ChildMcpResourceView(manager, include_tool_intent=include_tool_intent)
    return _ChildMcp(
        tools=selected(manager.get_tools()),
        catalogue=lambda query: render_mcp_catalogue(resource_view, query),
        resolve=make_mcp_resolver(
            resource_view,
            activate,
            deny_activation_reason=_MCP_ACTIVATION_DENIED if restricted else None,
            deny_server_reason=own_turn_only_reason,
            defer=defer,
        ),
        attach=attach,
    )


def _parent_display_name_resolver(parent_session: "Session") -> Callable[[], str]:
    """A callable returning the parent's DISPLAY name at the moment it is asked.

    The child's browser tab group reads ``<parent conversation> › <job label>``,
    and both halves have to survive nesting. Handing the child the parent's
    title HOLDER only worked one level down: a middle child never generates a
    title of its own (naming runs in the TUI host and the owned-session
    runtime, neither of which a one-shot child passes through), so its holder
    is permanently empty and a grandchild fell back to the cwd that every
    sibling of every conversation shares — two ``qa`` grandchildren under two
    different conversations rendered identically. Delegation really does nest:
    a child of a top-level session keeps ``task``/``wait``/``jobs`` (see the
    depth-aware prune below), which is exactly the manager-fans-out-to-workers
    shape. Resolving through ``_display_session_name`` instead walks the
    lineage to whichever ancestor actually holds a title.

    Called per read rather than snapshotted, because a parent is normally named
    a second or two into its first turn while its children are launched later:
    a string captured here would be "" for the child's whole life.

    WEAK reference on purpose. Every other parent-derived value the child gets
    is a shared collaborator (the comms surface, the variable store, the job
    manager's parent row); this one would be a strong child→parent edge that
    pins the parent's entire object graph — transcript, tools, MCP manager —
    for as long as a detached child outlives it. A dead parent simply has no
    name to lend, and the caller degrades to the cwd form it already handles.
    """
    parent_ref = weakref.ref(parent_session)

    def resolve() -> str:
        parent = parent_ref()
        return parent._display_session_name() if parent is not None else ""

    return resolve


async def _build_child_session(
    *,
    label: str,
    prompt: str,
    parent_session: "Session",
    model_spec: ModelSpec | None,
    job_id: str,
    resume_dir: "Path | None" = None,
    agent: str = "task",
    profile: "AgentProfile | None" = None,
    restricted: bool = False,
    target: LaunchTarget | None = None,
    profile_lineage: tuple[bool, bool] | None = None,
    surface: ChildSurface | None = None,
    apply_subagent_budget: bool = True,
    pin_model: bool = True,
    include_tool_intent: bool | None = None,
) -> "Session":
    """Transfer child resource ownership only after construction succeeds.

    The runner cannot dispose a child the builder never returned. Keep every
    acquired resource on a rollback stack until async initialization completes;
    cancellation must join that rollback before the failed launch is observable.
    """
    cleanup = contextlib.AsyncExitStack()
    try:
        child = await _construct_child_session(
            label=label,
            prompt=prompt,
            parent_session=parent_session,
            model_spec=model_spec,
            job_id=job_id,
            resume_dir=resume_dir,
            agent=agent,
            profile=profile,
            restricted=restricted,
            target=target,
            cleanup=cleanup,
            profile_lineage=profile_lineage,
            surface=surface,
            apply_subagent_budget=apply_subagent_budget,
            pin_model=pin_model,
            include_tool_intent=include_tool_intent,
        )
    except BaseException:
        await _settle_child_cleanup(asyncio.create_task(cleanup.aclose()))
        raise
    # Normal lifetime now belongs to the returned Session's dispose hooks.
    cleanup.pop_all()
    return child


# ---------------------------------------------------------------------------
# Child knowledge tail: the config gate and the slimmer
# ---------------------------------------------------------------------------
#
# A child inherits a bounded copy of the parent's selected knowledge (the
# parent's ``frozen_block``). On this fleet children carry the large majority
# of context tokens, and the inherited copy ships notable furniture twice
# over: a ``<mcps>`` catalogue of its own next to the parent's, and any
# ``<resource_recommendations>`` block that was delivered for the PARENT's
# message. The reductions below cut that furniture while keeping every
# guide/skill NAME: the discoverability contract is that a child which sees a
# name can ``read`` its full text, and a name it never sees is one it cannot
# ask for.

#: Whether a child's inherited knowledge tail is slimmed before it rides the
#: child's system prompt (``subagents.slim_child_knowledge``). ON by default:
#: what the slimmer removes is either the parent's business (its
#: recommendations), a duplicate of something the child renders itself (its
#: catalogue), or available on demand (full descriptions).
DEFAULT_SLIM_CHILD_KNOWLEDGE = True

#: The parent's knowledge block, as ``session_factory._select_knowledge_block``
#: composes it, is a ``"\n\n"``-joined stack of sections: the skills render
#: (``<guides>``/``<skills>`` line listings), the query-situational ``<mcps>``
#: catalogue, then a ``<resource_recommendations>`` block per classification
#: answer. These markers are that composition's furniture; the slimmer only
#: ever strips exactly-marked sections, and a test pins the markers against
#: the producer so a rename cannot silently turn a strip into a no-op.
_RECOMMENDATIONS_OPEN = "<resource_recommendations>"
_RECOMMENDATIONS_CLOSE = "</resource_recommendations>"
_MCP_CATALOGUE_OPEN = "<mcps>"
_MCP_CATALOGUE_CLOSE = "</mcps>"

#: Marker pairs whose ``- name: description`` bullet lines are capped for a
#: child (see :func:`_cap_listing_descriptions`). Only these sections are
#: touched: the imperative paragraphs above the listings carry the
#: read-before-acting rule and must survive byte-identical.
_LISTING_SECTIONS: tuple[tuple[str, str], ...] = (
    ("<guides>", "</guides>"),
    ("<skills>", "</skills>"),
)

#: Hard bound on the inherited block, unchanged from before the slimmer: the
#: child tail is re-sent on every call, so a huge parent directory must not
#: grow the child's prompt without limit. Applied AFTER the slimming, so the
#: budget is spent on NAMES rather than on the furniture already removed.
_CHILD_KNOWLEDGE_MAX_CHARS = 12_000

#: Per-line description cap for the guides/skills listings. Descriptions exist
#: to help a model recognise which resource it wants; past this the line is
#: clipped, and the full text (plus every reference file) stays one
#: ``skill://``/``guide://`` read away.
_CHILD_KNOWLEDGE_MAX_DESCRIPTION_CHARS = 160


def read_slim_child_knowledge() -> bool:
    """``subagents.slim_child_knowledge``: slim the inherited tail?

    Read at every child BUILD rather than once per process, like
    ``subagents.models``: a running child's tail is frozen at construction, so
    the next delegation is the first moment an operator's edit can take effect
    — and it should.

    Never raises, and every unrecognised shape (absent, blank, a typo, or a
    string YAML never coerced) resolves to :data:`DEFAULT_SLIM_CHILD_KNOWLEDGE`:
    a corrupt ``config.yml`` must not cost a child its prompt, and the default
    is the behaviour this key ships as.
    """
    from local_operator.config import ConfigManager

    try:
        raw = ConfigManager(config_dir()).get_config_value("subagents", None)
    except Exception:  # noqa: BLE001 — a child build must never fail on a config read
        return DEFAULT_SLIM_CHILD_KNOWLEDGE
    stored = raw.get("slim_child_knowledge") if isinstance(raw, dict) else None
    if stored is None:
        return DEFAULT_SLIM_CHILD_KNOWLEDGE
    return _strict_bool(stored, DEFAULT_SLIM_CHILD_KNOWLEDGE)


def _strict_bool(value: object, default: bool) -> bool:
    """A REAL boolean or ``default`` — never ``bool(value)``.

    Deliberately the same reading as ``settings_io.strict_bool``, which the
    settings page reads through and every other consumer imports: a
    hand-edited ``"false"`` is a non-empty string, and ``bool("false")`` is
    ``True`` — the page would paint ``off`` for a child that still slims.

    The spelling table is duplicated here ON PURPOSE: this module lives in one
    of the agent-facing trees ``tests/unit/test_approval_source_boundary.py``
    pins against reaching ``settings_io`` at all (a function-local import is
    still a reach — the pin is on the IMPORT), because an agent-reachable
    module holding the facade could attribute its own write as ``"local"``.
    ``test_subagent_child_knowledge.py`` walks the two tables against each
    other, so a change to either spelling set fails a test instead of
    silently moving these readers apart (the ``resume.py`` title-type shape).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
    return default


def _slim_child_knowledge(knowledge: str, *, drop_catalogue: bool) -> str:
    """Slim a parent knowledge block for a child's system prompt.

    Each reduction is safe alone, and all three share one contract — what
    leaves is content the child does not lose access to:

    (a) The ``<resource_recommendations>`` block was advisory for the PARENT's
        message and deduped against the parent's own context; it was never
        selected for the child's task.
    (b) A ``<mcps>`` catalogue is inherited whenever MCP is configured, and
        the child composes its own against its task prompt; keeping both told
        the model the same protocol twice. Stripped only when
        ``drop_catalogue`` — i.e. when the child HAS a catalogue to stand in
        its place; with none, the inherited copy is the child's only MCP hint.
    (c) Listing descriptions past the cap are clipped per line; names are
        never touched.
    """
    text = _strip_marked_sections(knowledge, _RECOMMENDATIONS_OPEN, _RECOMMENDATIONS_CLOSE)
    if drop_catalogue:
        text = _strip_marked_sections(text, _MCP_CATALOGUE_OPEN, _MCP_CATALOGUE_CLOSE)
    return _cap_listing_descriptions(text)


def _strip_marked_sections(text: str, open_marker: str, close_marker: str) -> str:
    """Remove every ``open … close`` section, collapsing the seam.

    Sections are joined with ``"\n\n"`` by the producer, so dropping one must
    leave exactly one separator where two sections now meet and no dangling
    blank line at either end — otherwise every strip would grow the block it
    was meant to shrink. A marker whose close cannot be found is left alone:
    deleting from an unbounded marker would eat the rest of the block.
    """
    search_from = 0
    while True:
        start = text.find(open_marker, search_from)
        if start == -1:
            return text
        close = text.find(close_marker, start + len(open_marker))
        if close == -1:
            return text
        head = text[:start].rstrip("\n")
        tail = text[close + len(close_marker) :].lstrip("\n")
        text = f"{head}\n\n{tail}" if head and tail else head + tail
        search_from = len(head)


def _cap_listing_descriptions(text: str) -> str:
    """Clip ``- name: description`` bullets inside the guides/skills listings.

    Only the bullet lines INSIDE ``<guides>``/``</guides>`` and
    ``<skills>``/``</skills>`` are touched; the section imperatives, the
    ``<mcps>`` catalogue and any other prose pass through byte-identical, and
    the NAME (everything before the first ``": "``) is never shortened
    because it is the key a follow-up ``read`` needs.
    """
    for open_marker, close_marker in _LISTING_SECTIONS:
        search_from = 0
        while True:
            start = text.find(open_marker, search_from)
            if start == -1:
                break
            close = text.find(close_marker, start + len(open_marker))
            if close == -1:
                break
            inner_start = start + len(open_marker)
            capped = "\n".join(
                _cap_listing_line(line) for line in text[inner_start:close].split("\n")
            )
            text = f"{text[:inner_start]}{capped}{text[close:]}"
            search_from = inner_start + len(capped)
    return text


def _cap_listing_line(line: str) -> str:
    """One listing bullet, with its description clipped at the cap.

    Non-bullet lines and bullets without a ``": "`` separator are returned
    verbatim: the shapes here come from ``skills/index.render_block``, and a
    line this function cannot classify must not be edited into something the
    child reads differently.
    """
    if not line.startswith("- "):
        return line
    name, sep, description = line[2:].partition(": ")
    if not sep or len(description) <= _CHILD_KNOWLEDGE_MAX_DESCRIPTION_CHARS:
        return line
    clipped = description[: _CHILD_KNOWLEDGE_MAX_DESCRIPTION_CHARS - 1].rstrip()
    return f"- {name}: {clipped}…"


async def _construct_child_session(
    *,
    label: str,
    prompt: str,
    parent_session: "Session",
    model_spec: ModelSpec | None,
    job_id: str,
    resume_dir: "Path | None",
    agent: str,
    profile: "AgentProfile | None",
    restricted: bool,
    cleanup: contextlib.AsyncExitStack,
    target: LaunchTarget | None = None,
    profile_lineage: tuple[bool, bool] | None = None,
    surface: ChildSurface | None = None,
    apply_subagent_budget: bool = True,
    pin_model: bool = True,
    include_tool_intent: bool | None = None,
) -> "Session":
    """Compose the child Session directly (see module docstring for why the
    factory is not reused, and for the full inherit/do-not-inherit list).

    ``restricted`` forces the MCP activation denial on independently of this
    child's own role and parent. It is how a RESUMED child keeps a denial it
    inherited from a lineage the rebuild cannot see (review round 2, R5); a
    fresh launch leaves it False and the computation below derives the answer.

    ``profile`` is the resolved role (see :func:`_resolve_role`), passed in
    rather than re-resolved here so one launch performs exactly one registry
    lookup and the prompt the caller stamped cannot disagree with the tool
    surface applied here.
    """
    from datetime import datetime

    from local_operator.config import ConfigManager
    from local_operator.harness.types import ToolContext
    from local_operator.i18n.resolve import preferred_language_line
    from local_operator.prompts_api import (
        CHANNEL_HUB,
        COORDINATOR_ROLES,
        STABLE_HEAD_BLOCK_COUNT,
        build_system_blocks,
        render_tool_inventory_block,
    )
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from local_operator.session_factory import _env_details, load_user_instructions
    from local_operator.tools.registry import DEFAULT_TOOL_NAMES, create_tools

    # A resumed child is built on the STOPPED child's directory, and that is
    # the whole of the resume mechanism: ``Transcript.__init__`` reads the
    # file back, and ``Session.__init__`` seeds its ``LoopContext`` from
    # ``build_llm_history()``, so the new run starts holding everything the
    # old one said, did, and read. Same path the CLI's ``--resume`` takes.
    session_dir = (
        resume_dir if resume_dir is not None else config_dir() / "sessions" / uuid.uuid4().hex[:12]
    )
    # CLAIM FIRST, before anything else creates the directory. A child writes
    # its own directory under the same ``sessions/`` store the retention sweep
    # reclaims, and subagents routinely outlive the sweep another session's
    # startup runs. ``origin.json`` (written just below) already counts as
    # content and so protects the directory once it lands — but the claim is
    # liveness rather than content: it closes the window BEFORE the stamp, and
    # unlike content it lets the sweep still reclaim the directory of a child
    # whose process has died. ``claim_session`` creates the directory and
    # writes the marker in one step, so claiming here leaves no unclaimed-empty
    # window. The pid is this process's — the process whose death makes the
    # directory dead.
    from local_operator.session.retention import claim_session, release_session

    claim_session(session_dir)
    cleanup.callback(release_session, session_dir)
    # Stamp the directory as the machine's BEFORE the transcript exists, so a
    # picker painted while this child is mid-run already knows what it is. A
    # child's directory is shape-identical to a user conversation, which is how
    # every delegated reviewer, designer and scout run ended up offered under
    # ``/resume`` as if the user had opened it. Re-stamped on resume as well:
    # ``hub op='resume'`` rebuilds a child on its old directory, and a marker
    # lost to an earlier failed write is worth retrying while we are here.
    # ``mark_session_origin`` carries the DURABLE child→parent link: ``parent=`` below is
    # what lets a later backfill attribute a child's code-request rows to the conversation
    # that asked for the work, and it is the ONLY writer of that key — a second marker
    # writer in the same function is how the marker's shape and the directory's mtime
    # start disagreeing between them.
    parent_id = getattr(parent_session, "session_id", None)
    # The team NOT attached above this child: the target's when the launch was
    # resolved, else the parent's own (a target-less build).
    detached = target.detached_team if target is not None else detached_team_name(parent_session)
    mark_session_origin(
        session_dir,
        ORIGIN_SUBAGENT,
        label=label,
        agent=agent,
        **({"parent": parent_id} if isinstance(parent_id, str) and parent_id else {}),
        # Durable, so a stopped child reopened from disk keeps team launches
        # paused (``Session.__init__`` reads it back before any turn). A resume
        # under an attached parent rewrites the marker without it, lifting the
        # restriction exactly as the live stamp below does.
        **({ORIGIN_DETACHED_TEAM_KEY: detached} if detached else {}),
    )
    if detached and origin_detached_team(session_dir) != detached:
        # ``mark_session_origin`` is best-effort; this restriction is not. A
        # child whose restriction did not reach disk would reopen as a
        # never-teamed session, so it does not start at all.
        raise TeamLaunchError(
            "could not record this child's paused team launches in its session "
            "directory; not starting it"
        )
    # Birth metadata must be durable before publication, without its fsync
    # blocking the parent or other children sharing this event loop.
    transcript = await asyncio.to_thread(Transcript, session_dir)
    minimal_system = bool(surface is not None and surface.minimal_system_prompt)
    effective_include_resources_catalog = (
        False
        if minimal_system
        else bool(getattr(parent_session, "_include_resources_catalog", True))
    )
    # The operator's standing instructions are machine-wide, so a delegated
    # slice inherits them for the same reason it inherits the goal: the parent
    # authoring a task prompt is not a reliable channel for a preference the
    # operator meant to apply everywhere. Re-read here rather than plumbed off
    # the parent — children are built outside the factory, and this keeps the
    # one source of truth in one function. Harness-launched minimal checks
    # (e.g. completion verification) intentionally skip personal-assistant
    # instructions and interactive language lines.
    user_instructions = "" if minimal_system else load_user_instructions()
    # Same read-once discipline as the instructions above, and for the same
    # reason: the language line rides the child's STABLE head block, so it is
    # resolved at spawn, never per turn. The operator's preference is
    # machine-wide, so a child inherits it by resolving the same chain.
    language_line = "" if minimal_system else preferred_language_line()
    cwd = parent_session._cwd
    request_approval = parent_session._request_approval
    # A child of a Team-Bridge-latched parent is latched for life: the task
    # prompt the parent writes can carry the hostile text. Read through the
    # fail-closed property; a parent without one is a host that does not track
    # taint. A parent that latches LATER is handled by the link below.
    inherited_bridge_taint = bool(getattr(parent_session, "bridge_latched", False))
    # Whether this child runs on a role allowlist. Decided HERE, before the
    # ToolContext closes over the resolver, because the MCP surface is built
    # from it: a restricted child gets the read half (inherit + discover) and
    # not the activation half, which cannot be retrofitted by filtering
    # already-minted schemas afterwards. ``agent == "scout"`` is the no-profile
    # fallback path and is restricted for the same reason the allowlist below
    # applies to it.
    #
    # The third term makes the denial STICKY DOWNWARD, and it is load-bearing
    # rather than defensive. A delegating restricted role (the packaged
    # ``manager`` is exactly this: an allowlist AND ``delegate: yes``) keeps
    # ``task`` and, since restricted roles now receive an MCP surface, is handed
    # the parent's live manager below. Computing this from the child's own
    # profile alone left a one-hop escape: the manager's child rebuilt with
    # ``profile=None``, counted as unrestricted, and activated freely into that
    # shared manager — so a manager refused ``delete_issue`` could spawn a plain
    # child and have IT enable the tool, an ``approval_tier="exec"`` write
    # obtained one hop below the boundary that had just refused it. A delegator
    # cannot grant what it does not itself hold, so the denial propagates to
    # every descendant regardless of their own profiles.
    # The fourth term is the RESUME carry (see the parameter's note): a resumed
    # child is rebuilt against the comms-owning root rather than its real
    # parent, so the third term reads an unrestricted session and only the
    # persisted record can supply the fact. OR-ed, never assigned, so a resume
    # can only ever preserve a denial and never clear one the live computation
    # would have found.
    generic_bound = target is not None and inherits_bound_team_authority(agent, target)
    inherited_names = (
        frozenset(tool.name for tool in parent_session._tools) if generic_bound else None
    )
    restricted = (
        restricted
        or generic_bound
        or (profile is not None and bool(profile.tools))
        or agent == "scout"
        or bool(getattr(parent_session, MCP_DENIED_ATTR, False))
    )
    effective_include_intent = (
        bool(getattr(parent_session, "_include_tool_intent", True))
        if include_tool_intent is None
        else bool(include_tool_intent)
    )
    mcp = _child_mcp_wiring(
        parent_session,
        restricted=restricted,
        include_tool_intent=effective_include_intent,
        tool_gate=surface.tool_gate if surface is not None else None,
    )
    parent_resolver = parent_session._skill_resolver

    def resolve_internal_url(url: str) -> str | None:
        # MCP FIRST, and the order is load-bearing: the parent's resolver
        # chains guide:// then skill:// then its OWN mcp:// link, and that last
        # link activates into the PARENT's inventory — a child reading
        # ``mcp://linear/list_issues`` through it would enable the tool on the
        # wrong session and see nothing appear in its own. Asking the child's
        # resolver first fixes that without having to decompose the parent's
        # chain, because ``make_mcp_resolver`` returns None for every URL that
        # is not ``mcp://`` — guide:// and skill:// fall through untouched.
        if mcp is not None:
            handled = mcp.resolve(url)
            if handled is not None:
                return handled
        # The parent's resolver also ends in its OWN MCP resolver, which
        # activates into the PARENT's inventory. Falling through to it for any
        # ``mcp://`` URL the child's resolver did not answer would therefore
        # enable a tool on the wrong session — and for a restricted child it
        # would additionally route around the activation denial above. Reject
        # only this namespace here so guide:// and skill:// stay inherited.
        if url.startswith("mcp://"):
            return None
        return parent_resolver(url) if parent_resolver is not None else None

    # The child context carries no subagent_launcher, jobs or wake scheduler,
    # so create_tools advertises none of task/wait/jobs/wake here. That is no
    # longer sufficient on its own — Session.__init__ re-derives them from the
    # session's own context — so the merge is undone after construction.
    #
    # ``subagent_comms`` is the PARENT's instance and is why ``hub`` survives
    # the prune below. Not because the object here is the one that lives: the
    # merge in ``Session.__init__`` REPLACES it with a tool built from the
    # child's own context (verified: the constructed AgentTool is not the one
    # in ``child._tools`` afterwards). The NAME is what spares it — the prune
    # removes what the merge ADDED, and ``hub`` was already present.
    #
    # So the load-bearing invariant is not this line but the merge-time
    # context: ``Session._build_tool_context`` passes ``job_id`` and
    # ``may_delegate``. ``is_child(job_id)`` without ``may_delegate`` is what
    # makes the replacement the CHILD shape (message your parent); a child
    # that holds ``task`` gets the parent shape scoped to its own subtree
    # (BEN-7-D5, rebuilt after the prune below). If ``job_id`` ever stopped
    # reaching that context, a child would silently be handed its parent's
    # UNSCOPED tool.
    # Decided BEFORE the construction context, because ``build_bash_tool``
    # reads ``shell_write_root`` there to describe the sandbox and set the
    # ``read`` approval tier, and the child ``Session`` below must carry the
    # SAME root so the executor wraps what the schema promised.
    readonly_shell, shell_write_root = await _readonly_shell_root(
        agent=agent,
        profile=profile,
        parent_session=parent_session,
        session_dir=session_dir,
        surface=surface,
    )
    tool_context = ToolContext(
        team_id=target.team_lineage[-1] if target and target.team_lineage else "",
        memory_config_dir=str(parent_session._config_dir),
        cwd=cwd,
        session_id=transcript.directory.name,
        agent_id=parent_session.agent_id,
        job_id=job_id,
        # The child's own name for display surfaces that must not render a
        # fleet of children identically (browser tab groups today). Set on the
        # CONSTRUCTION context for the same defensive-parity reason
        # ``variables`` is: what actually reaches an executing tool is the
        # child ``Session``'s per-turn rebuild, which receives it via the
        # ``job_label=`` argument below.
        job_label=label,
        has_ui=parent_session._has_ui,
        request_approval=request_approval,
        inherited_bridge_taint=inherited_bridge_taint,
        # The parent's variable store. DEFENSIVE PARITY, not a bug fix: no
        # current ``TOOL_BUILDERS`` entry reads ``context.variables`` at
        # construction time (the variables readers are all execute-time, and
        # the child ``Session`` below receives ``variables=`` directly, which
        # is what ``_build_tool_context`` re-derives on every turn). Kept so
        # this construction context matches the session factory's shape
        # (session_factory.py builds one store and hands it to both contexts)
        # and any future createIf gate that does read it sees the same store
        # the executing tools will.
        variables=getattr(parent_session, "_variables", None),
        resolve_internal_url=resolve_internal_url,
        subagent_comms=getattr(parent_session, "subagent_comms", None),
        # The child can work with roles too (look one up, or record what it
        # learned about a bad one), and role resolution for its OWN launches
        # needs the same registry the parent used.
        agent_registry=getattr(parent_session, "agent_registry", None),
        team_registry=getattr(parent_session, "team_registry", None),
        project_registry=getattr(parent_session, "project_registry", None),
        web_search_settings=ConfigManager(config_dir()).get_config_value("web_search", None),
        web_fetch_settings=ConfigManager(config_dir()).get_config_value("web_fetch", None),
        shell_write_root=shell_write_root,
        guard_system1=getattr(parent_session, "_guard_system1", None),
    )
    # ``restricted`` also carries a sticky MCP-activation denial inherited by
    # plain descendants; that is not a role allowlist and must not shrink their
    # ordinary builtin inventory. Keep tool construction keyed to actual role
    # policy (plus scout's explicit read-only fallback), not the MCP boundary.
    role_limited = (profile is not None and bool(profile.tools)) or agent == "scout"
    #: The names this child's ALLOWLIST actually named — the deferral pins below
    #: read this and not ``profile.tools``, because an allowlist is not always a
    #: profile: the scout fallback restricts through ``READ_ONLY_TOOLS`` with no
    #: profile at all (CI round 3). Empty for a freely-inventoried child, which
    #: must pay the deferral like any other session.
    allowlist_names: frozenset[str] = frozenset()
    intent_kwargs: dict[str, Any] = (
        {"include_intent": False} if not effective_include_intent else {}
    )
    if role_limited:
        # The prior full-inventory-then-filter path exposed tools in registry
        # order; select that same order up front so createIf builders run only
        # for schemas this role can receive. Match the old filter's order:
        # allowlisted tools in registry order, then omitted network-floor tools
        # in registry order, then the child-only hub capability. Keeping the
        # floor appended matters for profiles that explicitly list one network
        # tool but not the other; moving it ahead of the allowlist changes the
        # provider-visible order even though the capability set is unchanged.
        allowed_names = set(profile.tools or ()) if profile is not None else set()
        if agent == "scout" and (profile is None or not profile.tools):
            allowed_names.update(SCOUT_TOOL_ALLOWLIST)
        if readonly_shell:
            # Build (and pin) ``bash`` only when the floor below will keep it;
            # never build it for a confined child that may not have a shell.
            allowed_names = set(
                readonly_shell_floor_names(allowed_names, shell_root=shell_write_root)
            )
        allowlist_names = frozenset(allowed_names)
        builtin_names = [name for name in DEFAULT_TOOL_NAMES if name in allowed_names]
        for name in DEFAULT_TOOL_NAMES:
            if name in READ_ONLY_NETWORK_TOOLS and name not in builtin_names:
                builtin_names.append(name)
        if "hub" not in builtin_names:
            builtin_names.append("hub")
        if surface is not None and surface.ceiling is not None:
            builtin_names = [name for name in builtin_names if name in surface.ceiling]
        tools = create_tools(tool_context, enabled=builtin_names, **intent_kwargs)
    elif inherited_names is not None:
        # Rebuilding default tools is not inheritance when the parent actually
        # has a different inventory. Carry only the reach it currently holds.
        enabled_names = (
            [n for n in DEFAULT_TOOL_NAMES if n in inherited_names and n in surface.ceiling]
            if surface is not None and surface.ceiling is not None
            else [n for n in DEFAULT_TOOL_NAMES if n in inherited_names]
        )
        tools = create_tools(
            tool_context,
            enabled=enabled_names,
            **intent_kwargs,
        )
    elif surface is not None and surface.ceiling is not None:
        # Harness-bounded child (e.g. Independent Finisher): build only the
        # builtin tools permitted by ``surface.ceiling`` up front so excluded
        # tool schemas and ``createIf`` builders never run needlessly.
        tools = create_tools(
            tool_context,
            enabled=[n for n in DEFAULT_TOOL_NAMES if n in surface.ceiling],
            **intent_kwargs,
        )
    else:
        # Unrestricted/freeform children retain the full default inventory,
        # even when sticky MCP denial is inherited from a restricted ancestor.
        tools = create_tools(tool_context, **intent_kwargs)
    # A role's tool allowlist is a capability boundary, not advice: a reviewer
    # that cannot call ``edit`` cannot "helpfully" fix what it was asked to
    # review and thereby end up reviewing its own patch. ``restricted`` itself
    # was decided above, because the MCP surface is built from it.
    #
    # Captured BEFORE the allowlist filter: a restricted child must keep the
    # ability to ANSWER its parent even when its role allowlist does not name
    # ``hub`` (the installed reviewer profile is read/glob/grep/bash/todo).
    # Without this, every ``hub op='ask'`` to such a child timed out BY
    # DESIGN — the child saw the question, tried to answer with the one tool
    # it knew for talking to the parent, got "Tool not found", and the parent
    # burned its whole budget waiting for a reply that could never be sent.
    # ``hub`` is a messaging surface, not a capability: it cannot edit, write
    # or execute anything the allowlist denies, so sparing it weakens no
    # boundary.
    hub_tool = next((tool for tool in tools if tool.name == "hub"), None)
    available_tools = tools
    if profile is not None and profile.tools:
        tools = _with_network_floor(filter_tools(tools, profile), tools)
    elif agent == "scout":
        # Fallback for a scout with no resolvable profile — the read-only
        # promise must not depend on a seed file being present.
        tools = [tool for tool in tools if tool.name in SCOUT_TOOL_ALLOWLIST]
    if readonly_shell:
        # After the allowlist, on both paths above: adds the sandboxed shell an
        # old installed row omits, or strips one the host cannot sandbox.
        tools = _with_readonly_shell_floor(tools, available_tools, shell_root=shell_write_root)
    if restricted and hub_tool is not None and not any(tool.name == "hub" for tool in tools):
        tools = list(tools) + [hub_tool]
    # Same post-allowlist spare shape as ``hub``, for the receipt a reader is
    # REQUIRED to file: a reviewer's allowlist has no write/edit, and a shell
    # redirect into the repo reads as the reroute a careful auditor refuses, so
    # without this it had no sanctioned way to put its own receipt where the
    # repository mandates (session 4e70660bd1bf). Added AFTER the allowlist so
    # no seed or registry row has to name it, and only here, so its schema
    # costs nothing anywhere else.
    # It binds to the brief's verified worktree; it does not sandbox ``bash``.
    evidence_root = await asyncio.to_thread(
        reader_evidence_root, agent, profile.name if profile is not None else None, prompt
    )
    if evidence_root is not None and not any(tool.name == "evidence" for tool in tools):
        from local_operator.tools.evidence_tool import build_evidence_tool

        tools = list(tools) + [build_evidence_tool(evidence_root)]
    # A restricted role receives the MCP tools its PARENT had already enabled
    # (see :func:`_child_mcp_wiring` for why inheriting is the honest line and
    # activation is not): withholding them cost a reviewer or scout the reads
    # its role is made of, while the parent that chose those tools for this
    # task remains accountable for them. It cannot widen the set — its
    # resolver refuses to activate anything new.
    if mcp is not None:
        tools = tools + mcp.tools
    attached_host_tool_names: frozenset[str] = frozenset()
    if surface is not None and surface.host_tools:
        # Last, after every allowlist and spare above: these are the embedder's
        # own tools for this one child (see ``ChildSurface``), and the declaration
        # below names them so no later inventory write drops them.
        present_names = {tool.name for tool in tools}
        host_tools = [
            t if effective_include_intent else _with_intent_mode(t, include_intent=False)
            for t in surface.host_tools
            if t.name not in present_names
        ]
        attached_host_tool_names = frozenset(t.name for t in host_tools)
        tools = list(tools) + host_tools
    # Structurally restrict ``ungated_host_tools`` to actually-attached host
    # tools (subset of ``surface.host_tool_names``) so no caller can accidentally
    # ungate a child's non-host local tools (e.g. ``bash`` or ``read``).
    ungated_host_tools = (
        frozenset(surface.ungated_host_tools) & surface.host_tool_names & attached_host_tool_names
        if surface is not None and surface.ungated_host_tools
        else frozenset()
    )
    if surface is not None and surface.tool_gate is not None:
        # After every addition above, so no own tool escapes the gate; host
        # tools gate themselves (via ``counted_host_tools``) and any explicitly
        # ungated host tools (such as Critic v5's terminal ``submit_verdict``)
        # must never be refused on the final answer turn.
        exempt_names = attached_host_tool_names | ungated_host_tools
        tools = [
            tool if tool.name in exempt_names else _gated_tool(tool, surface.tool_gate)
            for tool in tools
        ]

    parent_provider = getattr(parent_session, "_system_blocks_provider", None)
    if minimal_system:
        repo_guidance = ""
        injected_guidance: Any = ()
        parent_hooks = None
        knowledge = ""
    else:
        repo_guidance = getattr(parent_provider, "repo_guidance", "")
        injected_guidance = getattr(parent_provider, "injected_guidance", ())
        parent_hooks = getattr(parent_provider, "knowledge_hooks", None)
        if not effective_include_resources_catalog:
            knowledge = ""
        else:
            # A bounded directory of already-selected knowledge costs far less than
            # rediscovering the same guides in every child. These are names/links and
            # descriptions, not the parent's conversation or full skill documents.
            knowledge = getattr(parent_hooks, "frozen_block", "") or ""
            if not knowledge:
                # A skill-tree change invalidates the parent's frozen block and parks the
                # previous render in ``superseded_block``; the NEXT parent message re-renders
                # it. This closure is synchronous — it cannot wait for that render — so a child
                # spawned inside that window inherits yesterday's directory, which is strictly
                # better than an empty one. Same bound as before, applied to the block we
                # actually ship.
                knowledge = getattr(parent_hooks, "superseded_block", "") or ""
            # Slim BEFORE the size bound below, so the bound's budget is spent on names
            # rather than on furniture already removed. The gate exists for the accuracy
            # case: an operator can hand children the parent's block verbatim when a
            # task genuinely needs the full descriptions (``subagents.slim_child_knowledge``).
            if read_slim_child_knowledge():
                knowledge = _slim_child_knowledge(knowledge, drop_catalogue=mcp is not None)
            if len(knowledge) > _CHILD_KNOWLEDGE_MAX_CHARS:
                knowledge = knowledge[:_CHILD_KNOWLEDGE_MAX_CHARS].rsplit("\n", 1)[0]

    # Same construction-time freeze as the session provider's: this child's block 0
    # also starts a persisted prefix epoch when it changes, and this host probe
    # answers from the desktop app's heartbeat (see
    # ``prompts_api.host_capability_probes``). One child render is cheap; a child
    # that re-anchors mid-run is not, and a subagent's work is exactly the case
    # where a mid-run prefix loss costs the most.
    from local_operator.prompts_api import host_capability_probes

    host_has_browser, host_has_console = host_capability_probes()

    #: The child's ``GoalState``, filled in once the child Session exists (the
    #: provider is built before it). Empty means "not built yet": the parent's
    #: reading answers until then.
    child_holder: list[Any] = []

    if minimal_system:
        role_instructions = (
            profile.instructions.strip()
            if profile is not None and profile.instructions.strip()
            else "You are a focused read-only verification agent. Follow the user prompt directly."
        )

        def system_blocks_provider(model_label: str = "") -> list[str]:
            # Compact 3-block prefix for harness-launched checks (e.g.
            # ``Session.verify_completion``):
            # - Block 0: role instructions alone (no interactive ``system.md``)
            # - Block 1: compact tool inventory (no browser/console absence notes)
            # - Block 2: minimal env block (date, workspace lines only if local
            #   file/shell tools are held, and model label)
            # Keeping 3 blocks preserves ``STABLE_HEAD_BLOCK_COUNT`` (blocks 0..1)
            # and ``append_only_state`` caching across turns 2..N while omitting
            # the 4th tail block (``<guides>``/``<skills>``/memory/interactivity).
            live_probe = getattr(system_blocks_provider, "live_tools", None)
            current_tools: list[AgentTool] = (
                list(cast("Iterable[AgentTool]", live_probe())) if callable(live_probe) else tools
            )
            inventory = render_tool_inventory_block(current_tools, include_absence_notes=False)
            env_parts = [f"Today is {datetime.now().strftime('%Y-%m-%d')}."]
            env_details = _env_details(cwd, "", [tool.name for tool in current_tools])
            if env_details:
                env_parts.append(env_details)
            if model_label.strip():
                env_parts.append(f"Model: {model_label.strip()}")
            return [role_instructions, inventory, "\n\n".join(env_parts)]

        setattr(system_blocks_provider, "include_absence_notes", False)
    else:

        def system_blocks_provider(model_label: str = "") -> list[str]:
            # ``model_label`` is passed by the child Session each turn (its own
            # ``model_label``), which for a subagent is the resolved effort-tier
            # override or the parent's model. Surfacing it lets a delegated
            # reviewer/designer name the model it actually ran on in its byline
            # instead of guessing.
            #
            # Standard block layout. The lazy-knowledge tail carries the MCP
            # catalogue and nothing else: re-running semantic skill selection per
            # one-shot child would add cost without giving the parent a new durable
            # capability, but the catalogue is a bounded list of server names the
            # parent has ALREADY discovered, and without it the child has no way to
            # learn that ``read mcp://<server>`` is a thing to try.
            #
            # The goal rides the same tail. ``/goal`` is a standing constraint the
            # operator set on the whole session ("don't touch prod"), and a
            # delegated slice of that session is exactly where an unstated
            # constraint gets violated — the parent authoring the task prompt is
            # not a reliable channel for a rule the operator meant to apply to
            # everything. Read once per call off the parent's live holder, so a
            # ``/goal`` edit reaches children spawned after it.
            store = getattr(parent_session, "_variables", None)
            names = (
                store.credential_names()
                if store is not None and hasattr(store, "credential_names")
                else []
            )
            # The CHILD's live tool set once its Session installed the probe (see
            # ``session_tool_membership`` below), else the construction list. The
            # closure's ``tools`` is a construction snapshot: anything the child
            # Session rebinds afterwards (``refresh_tools``, an ask hook, a host
            # narrowing) never reaches it, so block zero's tool-gated prose
            # (``TOOL_GATED_PROSE_FLAGS``) described tools the child did not hold.
            # Same probe the top-level factory provider got in #4318 (review R2).
            live_probe = getattr(system_blocks_provider, "live_tools", None)
            current_tools: list[AgentTool] = (
                list(cast("Iterable[AgentTool]", live_probe())) if callable(live_probe) else tools
            )
            mcp_cat = mcp.catalogue(prompt) if mcp is not None else ""
            if not effective_include_resources_catalog and not (
                parent_hooks is not None and getattr(parent_hooks, "deferred_mcp_server_names", ())
            ):
                mcp_cat = ""
            resource_catalog_kwargs: dict[str, Any] = (
                {"include_resources_catalog": False}
                if not effective_include_resources_catalog
                else {}
            )
            effective_include_absence_notes = bool(
                effective_include_resources_catalog
                or any(tool.name == "ask" for tool in current_tools)
            )
            setattr(
                system_blocks_provider,
                "include_absence_notes",
                effective_include_absence_notes,
            )
            return build_system_blocks(
                current_tools,
                "\n\n".join(filter(None, (knowledge, mcp_cat))),
                # The CHILD's own id, the same field the ToolContext above carries
                # (``transcript.directory.name``), so a child can recognise its own
                # row in ``sessions(op='list')`` too. A child is ~93% of sessions —
                # the figure ``.github/workflows/ci.yml`` records as the reason the
                # subagent context budget has its own ratchet — and it holds
                # ``sessions`` itself; leaving this call id-less would make the
                # commonest session shape the one that cannot tell itself apart from
                # a peer, and the listing marker would be the only half of the fix it
                # ever saw.
                # Gated on the child's live membership like the parent's head
                # (``_env_details``): a child without ``sessions``/``send``/``tags``
                # has no use for its id, nor one without file/shell tools for cwd.
                _env_details(cwd, transcript.directory.name, [tool.name for tool in current_tools]),
                datetime.now().strftime("%Y-%m-%d"),
                goal=parent_session.goal,
                # ...and its LIFECYCLE STATE, so a goal the parent has already
                # settled is not handed to the child as standing work. Read off the
                # live holder for the same reason the text is.
                goal_status=getattr(parent_session, "goal_status", ""),
                user_instructions=user_instructions,
                repo_guidance=repo_guidance,
                language_line=language_line,
                credentials=names,
                model_label=model_label,
                # THE PARENT'S ANSWER, read live off the parent's holder for the same
                # reason ``goal=`` above is: a child cannot answer this itself (no
                # control socket, no registrant), and whether an interface is attached
                # is a fact about the PARENT's session — the surface the operator is
                # attached to. ``interactivity()`` rather than ``is_interactive()``:
                # a parent with no runtime probe answers "unmeasured", and a child of
                # one must render nothing rather than inherit the fail-open default.
                #
                # ``CHANNEL_HUB`` is stated HERE rather than derived, because only this
                # call site knows it is a child: a top-level session also holds ``hub``
                # (it is how ITS children reach it), so inventory membership cannot tell
                # the two apart, and the child's hub is the one that reaches the
                # operator — one hop out, through the parent. The alternative the
                # builder would infer (``ask``) is a tool no child has
                # (``build_ask_tool`` refuses without a hook), which is exactly what the
                # round-1 reviews found this child being told to use (BLOCKER).
                #
                # Read through the CHILD's own holder once it exists: that holder
                # carries the parent's probe OBJECT (installed below) and latches it
                # at the child's own turn boundary (``GoalState.latch_interactivity``),
                # so a transient detach inside a child turn publishes nothing. Reading
                # ``parent_session.interactivity()`` instead would serve the PARENT's
                # snapshot, frozen at the parent's turn start for the whole child run.
                interactive=(
                    child_holder[0].interactivity()
                    if child_holder
                    else parent_session.interactivity()
                ),
                channel=CHANNEL_HUB,
                coordinator=bool(
                    (target and target.is_team_launch)
                    or (profile and profile.name.casefold() in COORDINATOR_ROLES)
                ),
                host_has_browser=host_has_browser,
                host_has_console=host_has_console,
                include_absence_notes=effective_include_absence_notes,
                **resource_catalog_kwargs,
            )

        setattr(
            system_blocks_provider,
            "include_absence_notes",
            bool(effective_include_resources_catalog or any(tool.name == "ask" for tool in tools)),
        )

    setattr(system_blocks_provider, "append_only_state", True)
    # Same ``build_system_blocks`` composition as a main session, so a child
    # shares the parent's cached tools+persona head across cwds and days
    # (see ``prompts_api.STABLE_HEAD_BLOCK_COUNT``).
    setattr(system_blocks_provider, "stable_head_blocks", STABLE_HEAD_BLOCK_COUNT)
    # Asks the child Session to install ``live_tools`` (read in the provider).
    setattr(system_blocks_provider, "session_tool_membership", True)
    # The goal comes from the verified live parent; these instructions are
    # captured independently for the child and must also be covered locally.
    setattr(system_blocks_provider, "standing_instructions", user_instructions)
    setattr(system_blocks_provider, "repo_guidance", repo_guidance)
    setattr(system_blocks_provider, "injected_guidance", injected_guidance)
    setattr(system_blocks_provider, "knowledge_hooks", parent_hooks)
    setattr(system_blocks_provider, "host_has_browser", host_has_browser)
    setattr(system_blocks_provider, "host_has_console", host_has_console)
    parent_stream = parent_session._stream_fn
    fork_stream = getattr(parent_stream, "fork", None)
    # Transport pooling is shared infrastructure; routing, callbacks, effort,
    # usage attribution and cache identity belong to this conversation.
    # Inherit-model children (no explicit launch pin, running parent's primary
    # model) receive a snapshot copy of parent's sticky failover route state so
    # spawned workers never cold-hit a dead primary or benched intermediate hop.
    effective_child_model = model_spec if model_spec is not None else parent_session.model
    same_provider = effective_child_model.provider == parent_session.model.provider
    inherit_route = not pin_model and (
        same_provider and effective_child_model.model_id == parent_session.model.model_id
    )
    child_cache_lineage: str | None = None
    if surface is not None and surface.prompt_cache_key:
        child_cache_lineage = surface.prompt_cache_key
    elif not pin_model and same_provider and surface is not None and surface.share_provider_lineage:
        lineage = getattr(parent_stream, "_cache_lineage_id", None)
        if isinstance(lineage, str) and lineage:
            child_cache_lineage = lineage
    child_primary_selector = f"{effective_child_model.provider}/{effective_child_model.model_id}"
    child_stream: Any
    if callable(fork_stream):
        try:
            fork_kwargs: dict[str, Any] = {
                "inherit_route_state": inherit_route,
                "primary_selector": child_primary_selector,
            }
            if child_cache_lineage is not None:
                fork_kwargs["cache_lineage_id"] = child_cache_lineage
            child_stream = fork_stream(
                transcript.directory.name,
                **fork_kwargs,
            )
        except TypeError:
            try:
                child_stream = fork_stream(
                    transcript.directory.name,
                    inherit_route_state=inherit_route,
                    primary_selector=child_primary_selector,
                )
            except TypeError:
                child_stream = fork_stream(transcript.directory.name)
    else:
        child_stream = parent_stream
    subagent_budget: Any | None = None
    uninstall_subagent_budget: Callable[[], None] | None = None
    parent_subagent_max = getattr(parent_session, "_subagent_max_requests", None)
    if child_stream is not parent_stream:
        # Register before Session.__init__, which can itself fail. close() is
        # idempotent: this fallback also runs if a later child dispose hook fails.
        cleanup.push_async_callback(child_stream.close)
        # Minimal-prompt harness children (e.g. cold adversarial verifier) with
        # an explicit reasoning_effort must not have interactive auto_effort
        # clobber their chosen effort tier on the child stream.
        if (
            surface is not None
            and surface.minimal_system_prompt
            and model_spec is not None
            and model_spec.reasoning_effort
            and hasattr(child_stream, "_use_auto_effort")
        ):
            child_stream._use_auto_effort = False
        # Bind the child stream's request-observation IDENTITY from the fields
        # this construction already carries: a record for a request the child
        # makes must name the job and role it belongs to, and these are the
        # only identity a subagent has (the same ``job_id``/``agent_type`` the
        # Session constructor receives below). Guarded by the same
        # ``is not parent_stream`` check as the model pin: binding the PARENT
        # stream would mislabel the parent's own requests.
        bind_actor = getattr(child_stream, "bind_request_actor", None)
        if callable(bind_actor):
            bind_actor(job_id=job_id, actor_role=agent)
        # Opt-in subtree request allowance for bounded workloads: bound inside
        # this fork guard so parent_stream is never mutated, inherited by
        # grandchildren through ``fork()``, and cleaned up on cancellation via
        # both ``cleanup`` (construction failure) and ``child.add_dispose_hook``
        # (normal lifetime). Harness-launched surfaces (e.g. verifier) keep
        # their own ``VerifierLimits`` and pass ``apply_subagent_budget=False``.
        existing_subagent_budget = next(
            (
                budget
                for budget in (getattr(child_stream, "_scoped_request_budgets", ()) or ())
                if getattr(budget, "scope", None) == "subagent"
            ),
            None,
        )
        if existing_subagent_budget is not None:
            subagent_budget = existing_subagent_budget
        elif (
            apply_subagent_budget
            and isinstance(parent_subagent_max, int)
            and not isinstance(parent_subagent_max, bool)
            and parent_subagent_max >= 1
        ):
            install_budget = getattr(child_stream, "install_scoped_request_budget", None)
            if callable(install_budget):
                from local_operator.harness.request_admission import ScopedRequestBudget

                subagent_budget = ScopedRequestBudget(parent_subagent_max, scope="subagent")
                uninstall_raw = install_budget(subagent_budget)
                if callable(uninstall_raw):
                    uninstall_subagent_budget = cast("Callable[[], None]", uninstall_raw)
                    cleanup.callback(uninstall_subagent_budget)
        if model_spec is not None and pin_model:
            # PIN the child's routing to the model the launch resolved (a role
            # tier, or a resumed child's recorded tier). Marked on the CHILD's
            # stream only — inside this guard, never on ``parent_stream``,
            # whose routing must stay untouched — and only when the launch
            # resolved an explicit pin: an inherit-child (including an effort-
            # downgraded verifier on the parent's model) runs with no launch
            # pin so normal parent failover semantics apply (see
            # ``local_operator/providers/failover.py``).
            mark_pin = getattr(child_stream, "mark_launch_pin", None)
            if callable(mark_pin):
                mark_pin(f"{model_spec.provider}/{model_spec.model_id}")
    # Team slot outranks profile, then the child inherits its parent's live
    # decision. The session's explicit slash choice always outranks this pin.
    from local_operator.saver.command import saver_on
    from local_operator.teams import find_member

    slot_name = team_slot_name(agent, bool(target and target.is_team_launch)) or (
        target.role if target else agent
    )
    slot = find_member(getattr(getattr(target, "roster", None), "members", None), slot_name)
    agent_pin = getattr(slot, "saver", None)
    if agent_pin is None and profile is not None:
        agent_pin = profile.saver
    # PROFILE AUTHORITY rides down only as the host's own seam plus the taint
    # snapshot of the whole ancestor chain at THIS moment (operator ruling
    # 2026-11: a clean local agent edits its own agents/teams; a lineage that
    # read untrusted input proposes). A parent whose seam is a host callback,
    # or no seam, hands its child none: unknown hosts fail closed.
    # ``profile_lineage`` is the DISPATCH-time snapshot (``_make_runner``); a
    # caller that did not take one gets a snapshot now.
    inherits_seam, spawn_untrusted = (
        profile_lineage
        if profile_lineage is not None
        else _snapshot_profile_lineage(parent_session)
    )
    child = Session(
        owner_prompt_consent=inherits_seam,
        spawn_untrusted=spawn_untrusted,
        model=model_spec if model_spec is not None else parent_session.model,
        # A child's model was chosen HERE (tier or parent), never by the
        # ``hosting``/``model_name`` keys, so a later edit to those must not
        # switch it — ``_job_id`` already guards that path, this makes the
        # provenance honest too.
        model_source="child",
        stream_fn=child_stream,
        tools=tools,
        transcript=transcript,
        agent_id=parent_session.agent_id,
        system_blocks_provider=system_blocks_provider,
        # The FLAG is never inherited, and that buys less than it sounds like:
        # ``Session._build_tool_context`` passes no gate at all when ``_yolo``
        # is set, so all this prevents is the child skipping the gate OBJECT.
        # The parent's approval MODE still applies, because the mode lives in
        # the handler below, not in this flag. Stated, not assumed: see the
        # module docstring.
        yolo=False,
        has_ui=parent_session._has_ui,
        cwd=cwd,
        # The parent's confinement, when it has one: a child runs the same
        # local tools against the same host, so a child that was NOT confined
        # would be the bypass the boundary must not have (`task` is in the
        # default surface). Copied at construction because the child rebuilds
        # its tool context per turn and never re-reads the parent.
        confinement_root=getattr(parent_session, "_confinement_root", None),
        # The write-confined shell root (scout, and sticky for its
        # descendants): the same value the construction context above carried,
        # so the executor wraps every command the ``read``-tier schema admitted.
        shell_write_root=shell_write_root,
        guard_system1=getattr(parent_session, "_guard_system1", None),
        request_approval=request_approval,
        inherited_bridge_taint=inherited_bridge_taint,
        include_tool_intent=effective_include_intent,
        include_resources_catalog=effective_include_resources_catalog,
        # Which job the child's approvals belong to, so a host can scope a
        # denial to the work that provoked it. Reaches the executor through
        # ``Session._build_tool_context``; the construction-time context above
        # only feeds createIf.
        job_id=job_id,
        # The label the operator launched this child under, and a resolver for
        # the PARENT's display name. Together they are the only identity a
        # subagent has: naming runs in the TUI host and the owned-session
        # runtime, so a one-shot child never generates a title of its own and
        # every display surface asking "which session is this?" had nothing to
        # answer with.
        #
        # Display-only on both counts: a child is authorized by its own
        # ``session_id``, never by a name it borrowed from its parent.
        job_label=label,
        # Hooks report it as ``agent_type``, as Claude Code does.
        agent_type=agent,
        parent_display_name=_parent_display_name_resolver(parent_session),
        # The parent LINK, for the channel ledger: a child's live channel
        # records are relayed into the parent's children block as they land
        # (design §5.1 — the parent total includes a child's records once), and
        # the id stamps every journal and analytics row so a tree can be rolled
        # up by parent. The object is held weakly by the child; both are
        # best-effort and neither can fail the launch.
        parent_session=parent_session,
        parent_session_id=str(getattr(parent_session, "session_id", "") or ""),
        # The PARENT's comms instance, so the child's every-turn tool context
        # rebuild keeps pointing at the agent that delegated to it instead of
        # minting a private one nobody is listening to.
        subagent_comms=getattr(parent_session, "subagent_comms", None),
        # The parent's variable store: same cwd, same config overrides, so a
        # child reading a variable must see exactly what its parent would.
        variables=parent_session._variables,
        # The same registry the parent resolves roles against, so a child that
        # delegates (a manager) or inspects a role sees the operator's profiles
        # rather than falling back to the packaged starters.
        agent_registry=getattr(parent_session, "agent_registry", None),
        team_registry=getattr(parent_session, "team_registry", None),
        project_registry=getattr(parent_session, "project_registry", None),
        skill_resolver=resolve_internal_url,
        # How the transcript renders into LLM messages. Today every host uses
        # the default, so this changes nothing; it is plumbed because a host
        # that DOES override it would otherwise have its children silently
        # rendering their history by different rules than their parent.
        convert_to_llm=parent_session._convert_to_llm,
        # The parent's compaction budget. A one-shot child was assumed to be
        # too short to need compaction, but a real review child ran 48
        # requests / 1.5M tokens before its default (then 600k-cap) threshold
        # ever fired — the CAP the parent's operator set must bound the child
        # too, or a delegated task silently bypasses the very knob that keeps
        # long sessions alive. Defensively COPIED so the child can never
        # mutate the parent's settings (they are logically separate).
        compaction_settings=(
            parent_session._compaction_settings.model_copy()
            if parent_session._compaction_settings is not None
            else None
        ),
    )
    if surface is not None and surface.transform_context is not None:
        child._surface_transform_context = surface.transform_context
    cleanup.push_async_callback(child.dispose)
    # Link the two latches for the child's life (review R1, S-67): a parent
    # that latches after this spawn can still write into the child (``hub``
    # send/steer are read-tier), and whatever a latched child reports reaches
    # the parent. Unlinked at dispose so a settled child is not kept alive by
    # the parent's callback list. See ``bridge_egress.link_latches``.
    _parent_latch = getattr(parent_session, "bridge_taint_latch", None)
    _child_latch = getattr(child, "bridge_taint_latch", None)
    if _parent_latch is not None and _child_latch is not None:
        from local_operator.harness.bridge_egress import link_latches

        _unlink_latches = link_latches(_parent_latch, _child_latch)
        # Both stacks: the rollback stack for a launch that fails after this
        # line, the child's own dispose hooks for its normal lifetime.
        cleanup.callback(_unlink_latches)
        child.add_dispose_hook(_unlink_latches)
    # The LIVE half of the same link: an event this child records for an opened or
    # acted-on code request is propagated to the parent's transcript as it happens, so
    # the operator's conversation shows the PR its subagent opened without waiting for
    # a scan of the child's directory. Best-effort; a session without the handle simply
    # propagates nothing (the scanner still finds the child's own rows).
    from local_operator.code_requests.hook import attach_parent

    attach_parent(child, parent_session)
    # THE CHILD CANNOT ANSWER THIS ITSELF, so its own holder gets the PROBE
    # OBJECT rather than a copied value: the child holds no control socket and no
    # registrant, and its only channel to a human is ``hub`` -> parent, so "is an
    # interface attached" is a fact about the PARENT's session. Installing the
    # object (exactly as ``goal=`` reads the parent live) keeps the child's answer
    # live per turn, and keeps it in agreement with the browser text the child
    # renders (``ToolContext.attached_probe`` reads the same holder).
    #
    # The parent's HOLDER is deliberately NOT shared. ``GoalState`` also carries
    # ``team_brief`` and ``agent_brief``; a child that inherited those through the
    # holder would silently start rendering the parent's ``<team>`` block, which
    # is an instruction-precedence bug rather than an inheritance.
    parent_probe = parent_session.interactivity_probe
    if parent_probe is not None:
        child._goal_state.interactive_probe = parent_probe
        # Only when the parent HAS a probe: a child of an unmeasured parent keeps
        # reading ``parent_session.interactivity()`` (``None``), never a holder
        # with no probe, which would read the same but by accident.
        child_holder.append(child._goal_state)
    if child_stream is not parent_stream:
        child.add_dispose_hook(child_stream.close)
    # Undo ``Session.__init__``'s capability merge, DEPTH-AWARE. The set is
    # DERIVED, not a copy of ``session.SESSION_CAPABILITY_TOOLS``: nothing links
    # a copy to that tuple, so the next session-gated tool added to it would be
    # handed to every child silently — the exact rot the module docstring says
    # this prune exists to stop. The merge only appends new names or replaces
    # same-named entries, so whatever the constructor ADDED to the list we passed
    # in is precisely the set of tools gated on session capabilities.
    #
    # WHO MAY DELEGATE IS THE ROLE'S DECISION, NOT THE DEPTH'S (operator,
    # 2026-09-18: "if it is allowed the task tool, then it should use it; if
    # not allowed, then that agent is not allowed to create subagents and must
    # work on things itself"). The capability therefore follows the ALLOWANCE
    # down the lineage instead of stopping at one level: a child whose role
    # says ``delegate: yes`` (a manager) keeps ``task``/``wait``/``jobs`` at any
    # depth, and the tree it grows is navigable — the TUI re-scopes its roster
    # to the open page's direct children and the desktop UI walks the same
    # comms edges, both recursively. A role-less child owns no allowance and
    # inherits its parent's, so a parent that held ``task`` may hand it down
    # and a parent that did not hands down nothing.
    #
    # What still never crosses any boundary: ``wake`` and ``monitor``, for
    # every child — a child session ends after one prompt, so a wake or a
    # monitor armed there would be silently lost. Scouts lose the whole set: a
    # read-only agent that delegates autonomous work is not read-only. And a
    # role that does not delegate (a reviewer, a coder) loses it at every
    # depth, including as a grandchild of a manager: it does the work itself,
    # which is what the harness's own refusal message tells it.
    #
    # ``refresh_tools`` rather than touching ``_tools``: it is the committed
    # hook and it keeps the loop's ``context.tools`` in step.
    # DEFERRED SCHEMAS (``tools/deferral.py``): a role that NAMES a tool in its
    # allowlist keeps its schema published — the allowlist above already decided
    # what the child HOLDS; this decides only what its request array carries.
    # The set itself is the same one every session uses (see that module for why
    # a child-only set was measured and dropped).
    #
    # ``allowlist_names``, NOT ``profile.tools``, and the difference is a real
    # child: the scout fallback restricts through ``READ_ONLY_TOOLS`` with no
    # profile, so reading the profile pinned nothing and withheld two schemas
    # from a role whose read-only allowlist names both (``list_variables``,
    # ``read_variable``) — the exact rule this comment states, broken on the one
    # path that reaches an allowlist without a profile (CI round 3).
    if inherited_names is not None:
        # Keep the ceiling through later capability and declaration refreshes
        # without pinning every tool just to limit its execution.
        child._team_generic_tool_ceiling = inherited_names
        child._team_generic_pin_ceiling = frozenset(parent_session._deferral_pins) & inherited_names
        child._deferral_pins &= child._team_generic_pin_ceiling
        child.refresh_tools(child._tools)
    set_deferral = getattr(child, "set_tool_deferral", None)
    if callable(set_deferral):
        set_deferral(pins=allowlist_names)
    merged_in = {tool.name for tool in child._tools} - {tool.name for tool in tools}
    if profile is not None:
        may_delegate = profile.may_delegate
    else:
        may_delegate = any(
            tool.name == "task" for tool in (getattr(parent_session, "_tools", None) or ())
        )
    if agent == "scout" or not may_delegate:
        drop = merged_in
    else:
        drop = {name for name in merged_in if name in ("wake", "monitor")}
    # ``jobs`` is the OBSERVE/CONTROL surface over this child's OWN background
    # jobs (peek at output, cancel) — it spawns nothing (that's ``task``) and
    # dies with the child's job manager, so it crosses no boundary the prune
    # protects. Meanwhile the ``bash`` tool's ``background=true`` receipt tells
    # the model to "follow it with jobs(op='peek')". When the branch above
    # dropped the whole ``merged_in`` set (non-delegating role, grandchild),
    # that advice pointed at a tool that no longer existed, so a child that
    # backgrounded a long command (a coder polling a 10-min pyright) spun
    # forever emitting ``Tool not found: jobs``. Invariant, encoded here rather
    # than as two edits that can silently drift: a child keeps ``jobs`` IFF it
    # can still produce a background job (its ``bash`` retains ``background``).
    # Un-pruning ``jobs`` (not stripping ``bash``'s ``background``) preserves a
    # real capability — a child genuinely benefits from backgrounding a long
    # build and polling it — while killing the loop; stripping the schema
    # per-session would be more invasive and would remove that capability.
    # ``task``/``wait``/``wake`` keep their treatment: ``jobs`` polling is
    # non-blocking and is the advertised path, so sparing ``jobs`` alone is the
    # minimal correct fix, and a child that must not fan out still cannot.
    #
    # ``wait`` rides the SAME invariant, for the reason ``jobs`` alone did not
    # cover: ``jobs`` can observe a background job but cannot BLOCK on one, so a
    # child that backgrounded a long command had only two ways to await it —
    # re-peek in a loop, or a foreground ``sleep N; tail log``. The second is
    # what child f7318cc06bdd did for hours (2026-09-24), and a foreground bash
    # is not a tool boundary, so each of its parent's hub notes waited out a
    # 15-30 min sleep. ``wait`` is the blocking primitive that is NOT deaf: it
    # returns on the job settling, on a hub note (``queue_aside`` marks the
    # peer-arrival event it parks on) and on a steer. It spawns nothing, and it
    # is scoped to THIS child's own job manager: an id that resolves through the
    # shared comms registry to a sibling is not in ``child.jobs`` and is refused
    # as ``unknown job`` (pinned in tests/unit/session/test_child_wait.py).
    # Precisely what it promises about a note, because the two cases differ: a
    # note arriving WHILE the wait is parked interrupts it at once (that is the
    # wake above), while one already queued before the wait parks has been
    # counted by the peer snapshot the wait takes before parking — it is
    # delivered at the next boundary, not lost, but it does NOT shorten this
    # park.
    # ``wake`` stays pruned: a child's session ends after one prompt, so a wake
    # it armed would be silently lost.
    if _can_background(tools):
        drop = drop - BACKGROUND_OBSERVER_TOOLS
    child.refresh_tools([tool for tool in child._tools if tool.name not in drop])
    if any(tool.name == "task" for tool in child._tools):
        # A child that KEPT ``task`` (a pod lead) rebuilds ``hub`` now that its
        # inventory says it may delegate: ``build_hub_tool`` hands it the
        # parent shape, scoped to its own subtree (BEN-7-D5). The constructor's
        # merge ran before the prune, while no ``task`` was held yet, so it
        # built the message-only shape. ``hub`` alone, so nothing pruned above
        # comes back.
        child._merge_capability_tools(("hub",))
    # A DECLARED parent inventory carries down, or a bounded session could reach
    # an excluded tool by delegating to a child that never heard of the bound.
    # One hop is enough to make the declaration meaningful and is also all the
    # grandchild level needs: this stamps the child, and the child stamps its own
    # children off the same attribute. The child's own role allow-list has already
    # narrowed its candidate set above, so the two intersect rather than either
    # winning — a caller who declares a set that cannot reach what the delegated
    # role needs has declared that; the alternative, letting the child's role
    # widen the parent, is the leak this exists to stop.
    #
    # ``unattended`` rides along for the same reason the bound does: a child that
    # inherited a reach but not the approval for it would be a session whose every
    # permitted call is refused by a gate nobody is present to answer.
    #
    # Read through ``getattr`` because not every session shape is a real
    # ``Session`` (reduced test doubles and the resume path construct children
    # around hosts that predate this attribute).
    #
    # THE OP SCOPE RIDES ALONG WITH THE NAMES, and it is not an optional extra:
    # a declaration's reach is the names AND the ops a scoped name is cut down
    # to, so passing the names alone would hand a child the whole of a tool its
    # parent was declared not to have in full — ``agent sync`` and ``agent
    # reset`` behind a parent that may only author, which is the sentence above
    # ("a declared session cannot reach an excluded tool one hop down") being
    # false one hop down. Read the same way, and ``None`` for a parent that
    # declared no scope means "every op", exactly as it does on the parent.
    declared = getattr(parent_session, "_declared_tools", None)
    # Stamped UNCONDITIONALLY and BEFORE ``set_tool_inventory`` below: this
    # child's MCP reach is whatever ``_child_mcp_wiring`` built from the parent,
    # so neither its declaration's grant step nor the first-turn readiness gate
    # may add to it (see ``Session._mcp_reach_inherited``). Before the stamp the
    # gate's grant handed a child its parent's ``ownTurnOnly`` episode tool.
    child._mcp_reach_inherited = True
    if surface is not None:
        # The harness bound narrows (never widens) whatever the parent declared,
        # and is this child's FIRST declaration, so ``set_tool_inventory``'s
        # one-way rule then holds it for the child's life (``ChildSurface``).
        bounded = surface.declaration(declared)
        declared = tuple(sorted(bounded)) if bounded is not None else None
    if declared is not None and hasattr(child, "set_tool_inventory"):
        # Carry ``_declared_tools_respect_deferral`` down so a broad security
        # allowlist on the parent does not un-defer ``DEFERRED_TOOLS`` (such as
        # ``team``) on every child unless the child's own role allowlist pinned
        # them above.
        inv_kwargs: dict[str, Any] = {
            "unattended": bool(getattr(parent_session, "_declared_tools_unattended", False)),
            "ops": getattr(parent_session, "_declared_tool_ops", None),
        }
        if getattr(parent_session, "_declared_tools_respect_deferral", False):
            inv_kwargs["respect_deferral"] = True
        child.set_tool_inventory(declared, **inv_kwargs)
    # Record the denial on the child so its OWN children inherit it (see the
    # ``restricted`` computation above). Set UNCONDITIONALLY, outside the
    # ``mcp is not None`` branch below: a child built with no MCP surface --
    # because this session had no manager wired yet -- can still delegate, and
    # its child resolves the manager off the session at that later point. Making
    # the stamp depend on whether MCP happened to be wired here would let the
    # boundary evaporate on exactly the path that reintroduces the surface.
    setattr(child, MCP_DENIED_ATTR, restricted)
    if readonly_shell:
        # A confined child with NO shell root (no sandbox here) is still a
        # read-only shell session: marked so its own later inventory writes
        # keep ``bash`` out (``Session._filter_declared``) and its descendants
        # stay confined (:func:`_readonly_shell_root`'s sticky arm).
        child._readonly_shell = True
    if target is not None:
        # A team selector runs its resolved manager. Only a plain ``task``
        # launch is anonymous, even when it inherits a team from its parent.
        if target.is_team_launch or target.role != "task":
            child._subagent_role = target.role
        # Stamped facts, beside the denial and for the same reason: they are
        # properties of the LINEAGE that the child's own role cannot express,
        # and its grandchildren resolve their team and depth off them
        # (BEN-7-D1). ``active_team`` is set directly, never via
        # ``attach_team``: that writes ``team_brief`` into the child's system
        # tail and journals a sidecar per child (D1 (a), (c)).
        child.active_team = target.team
        child._team_authority = target.authority
        child._team_lineage = tuple(target.team_lineage)
        child._delegation_depth = target.depth
    # Carried down so this child's own launches and resumes keep team launches
    # paused (``detached_team_name``): it runs under a session whose team
    # authority is withheld, and must not regain it from the live registry one
    # level down. Set unconditionally: the value is what the marker above now
    # says, which is also what ``Session.__init__`` read back.
    child._detached_team = detached
    if mcp is not None:
        mcp.attach(child)
        # Diagnostics only, and BORROWED: unlike attach_mcp_dispose this adds no
        # disconnect hook, because the child does not own the servers.
        child.mcp_manager = parent_session.mcp_manager
        child.mcp_startup = parent_session.mcp_startup
    # Follow ``config.yml`` like the parent does (``session_factory
    # .attach_config_watch``). The ``model_copy`` of the parent's compaction
    # settings above is the correct INITIAL value; this subscription is what
    # keeps it current, so a threshold lowered while a long review child runs
    # bounds the child too. Same process and loop as the parent, so no extra
    # poller and no extra wake — one more listener on the process watcher.
    # Unsubscribed by ``_dispose_child`` through the dispose hook, exactly as
    # the parent's is. Degrades silently: a child that cannot follow config is
    # a child built the way every child was before this seam.
    #
    # What a child does NOT follow, by design (``Session._apply_config_change``
    # guards each on ``_job_id``): a ``hosting``/``model_name`` edit (its spec
    # was picked above and a mid-task switch costs its cache prefix), and the
    # ``web_*.enabled`` INVENTORY reconcile (re-adding would re-run the
    # allowlist and network-floor filtering for a short-lived run). The web
    # tools' per-call gate still refuses inside the child after a disable, and
    # the approval MODE reaches it through the parent's gate closure.
    try:
        from local_operator.config_watch import process_watcher

        watcher = process_watcher(config_dir())
        watcher.start(asyncio.get_running_loop())
        child.add_dispose_hook(watcher.subscribe(child._apply_config_change))
    except Exception:  # noqa: BLE001 — a child must build without the watcher
        logger.warning("config watcher could not be attached to the child", exc_info=True)
    child._saver_agent_pin_value = agent_pin
    if surface is not None and surface.stop_when is not None:
        child._loop_stop_when = surface.stop_when
    if surface is not None and surface.send_name_only:
        child._loop_send_name_only = True
    if surface is not None and surface.tool_gate is not None:
        # Stashed alongside ``_loop_stop_when`` / ``_loop_ungated_tools`` so
        # ``Session`` can compose ``ChildSurface.tool_gate`` into pre-execution
        # ``LoopConfig.tool_gate`` (running BEFORE approvals/guardrails/hooks),
        # while ``_gated_tool`` remains defense-in-depth on every tool wrapper.
        setattr(child, "_loop_surface_tool_gate", surface.tool_gate)
    if ungated_host_tools:
        child._loop_ungated_tools = ungated_host_tools
    if subagent_budget is not None:
        child._subagent_request_budget = subagent_budget
    if uninstall_subagent_budget is not None:
        child.add_dispose_hook(uninstall_subagent_budget)
    if parent_subagent_max is not None and apply_subagent_budget:
        child._subagent_max_requests = parent_subagent_max
    if child_stream is not parent_stream:
        child_stream._saver_parent_value = saver_on(parent_session)
    await child.async_init()
    return child
