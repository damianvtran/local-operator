"""The ``agent`` tool: discover, create, and refine reusable agent profiles.

WHY A TOOL RATHER THAN A FIXED TABLE
====================================

Roles (reviewer, coder, architect, manager, ...) are not harness constants.
Which roles exist, what they are told, and when they apply differ per operator
and per repository, and the guidance only improves if whoever notices it was
wrong can change it — including an agent, mid-session, right after the bad
delegation that revealed the gap.

So the profiles live in the user's own agent registry
(:mod:`local_operator.agents`), the harness ships a handful of starter profiles
as ordinary editable markdown (:mod:`local_operator.agent_profiles`), and this
tool is how an agent works with them:

- ``list`` / ``show`` — what roles exist and what they say.
- ``search`` — which existing role fits a task, by meaning rather than by
  exact name, over the same local embedding index that routes skills.
- ``install`` — pull a packaged starter into the registry on first need, so a
  fresh machine can delegate to a ``reviewer`` without the operator having
  authored one.
- ``reset`` — put the packaged starter back over an installed role that was
  edited into a bad state, printing the text it replaced.
- ``sync`` — pull the latest for installed starters and hub-pulled agents:
  unedited copies update in place (echoing what they replaced), edited ones
  are reported and only replaced with ``force``.
- ``create`` / ``update`` — author a new role, or fix one whose instructions
  produced a bad run. ``when_to_use`` is stored as the routing description, so
  a role written today is discoverable by ``search`` tomorrow.

INSTALL IS NOT A RESET, AND THAT SEPARATION IS DELIBERATE
=========================================================

``install`` is idempotent: an already-installed role is returned untouched, so
a concurrent second launch of the same role cannot clobber operator edits. That
guarantee holds only because ``install`` is something the harness does FOR the
caller, incidentally, at delegation time — it must never be able to overwrite.
``reset`` is the opposite: an explicit act by someone who has decided they want
the shipped guidance back. It is a separate verb rather than a flag on
``install`` precisely so the safe-by-default op stays safe, and it echoes the
text it replaced so the overwrite is recoverable by copy-paste.

CONTEXT DISCIPLINE
==================

The registry is NEVER enumerated into the prompt: it can be large and its
descriptions are private user content. ``list`` returns one line per profile
and only when called; ``show`` is the only op that returns a full instruction
body. This mirrors how skills are handled — semantic routing decides what is
relevant, and the body loads on demand.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import logging
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from local_operator.agent_profiles import (
    MAX_INSTRUCTIONS_CHARS,
    SEED_ORIGIN_PREFIX,
    SEED_SHA256_PREFIX,
    SEED_VERSION_PREFIX,
    AgentProfile,
    NameTakenError,
    install_seed,
    is_role,
    is_specialist,
    list_seeds,
    load_seed,
    matches_seed_text,
    profile_from_agent,
    seed_divergence,
    seed_origin,
    seed_tags,
)
from local_operator.definition_transaction import DefinitionTransactionConflict
from local_operator.harness.subagent import (
    configured_effort_tiers,
    describe_effort_tiers,
    is_inherit_tier_sentinel,
    model_may_choose_tier,
)
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    DurableWriteIntent,
    ToolContext,
    ToolResult,
)
from local_operator.hub_sync.definition import DefinitionRevisionMismatch
from local_operator.profile_scope import Scope
from local_operator.profile_text_edits import TextEdit
from local_operator.projects import truncate_row
from local_operator.tools.builtin import (
    INHERIT_EFFORT,
    _advertise_effort_tiers,
    _error,
    _guard,
    _text,
    _validate_effort_tier,
    _validation_error,
    _with_advertised_effort,
    effort_validation_context,
    identifier_text,
    spill_truncate,
)

logger = logging.getLogger(__name__)


class AgentParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Per-op semantics moved to the tool:// doc's ops table (slimming wave,
    # audit item 2): this description rode every request while being read once,
    # and `read tool://agent` renders the same blurbs on demand. The enum
    # literals stay, so the op set is still learnable from the wire.
    op: Literal[
        "list",
        "show",
        "search",
        "install",
        "reset",
        "create",
        "update",
        "sync",
        "delete",
        "promote",
        "revert",
        "org_list",
        "org_pull",
        "org_subscribe",
    ] = Field(description="Op.")
    # The no-spaces guidance is a modularity contract, not registry law: the
    # registry itself accepts any string, but a role/specialist name is also a
    # `/agent <name> <message>` argument parsed at the first whitespace, so a
    # spaced name authors a profile the user cannot invoke from that surface.
    name: str | None = Field(
        default=None,
        description="Profile name (no spaces).",
    )
    label: str | None = Field(
        default=None,
        description="Display label ('' resets).",
    )
    query: str | None = Field(default=None, description="search query.")
    description: str | None = Field(
        default=None,
        description="When to use.",
    )
    instructions: str | None = Field(
        default=None,
        description="System instructions.",
    )
    tools: list[str] | None = Field(
        default=None,
        description="Role tool allowlist.",
    )
    # A free string rather than a Literal for the same reason as the ``task``
    # tool's field: a role can only be pinned to a tier the operator has
    # configured, and that set is live config, not something to freeze at
    # import. ``_advertise_effort_tiers`` rewrites the schema to ``inherit``
    # plus the configured tiers; ``_effort_is_configured`` refuses the rest.
    effort: str | None = Field(
        default=None,
        description="Role model tier ('inherit' clears).",
    )

    suggested_model: str | None = Field(
        default=None,
        description="Default <provider>/<id> ('inherit' clears).",
    )
    suggested_effort: str | None = Field(
        default=None,
        description="Reasoning effort ('inherit' clears).",
    )

    @field_validator("suggested_model", "suggested_effort")
    @classmethod
    def _suggestion_fields(cls, value: str | None, info: ValidationInfo) -> str | None:
        from local_operator.model.effort import TIER_EFFORTS
        from local_operator.model.suggestion import (
            CLEAR_ROLE_SUGGESTION,
            role_suggestion_selector,
        )

        if value is None or value.strip().lower() == CLEAR_ROLE_SUGGESTION:
            return None if value is None else CLEAR_ROLE_SUGGESTION
        if info.field_name == "suggested_model":
            return role_suggestion_selector(value)
        level = value.strip().lower()
        if level not in TIER_EFFORTS:
            raise ValueError(f"suggested_effort must be {'|'.join(TIER_EFFORTS)} or 'inherit'")
        return level

    saver: Literal["on", "off", "inherit"] | None = Field(
        default=None,
        description="Saver pin ('inherit' clears).",
    )
    edits: list[TextEdit] | None = Field(
        default=None,
        description="update: text edits.",
    )
    field: Literal["instructions", "description"] | None = Field(
        default=None, description="show: field."
    )
    part: int | None = Field(default=None, ge=1, description="show: page.")
    base_revision: str | None = Field(
        default=None,
        description="show/update: CAS revision.",
    )
    replace: bool = Field(
        default=False,
        description="update: allow line drops.",
    )

    @field_validator("effort", mode="before")
    @classmethod
    def _legacy_empty_effort(cls, value: Any) -> Any:
        """Keep pre-sentinel callers working without advertising invalid schema.

        Empty enum strings are rejected by Gemini function declarations. Older
        callers may still send ``""`` to clear a pin, so normalize that legacy
        wire value before the tier check validates while exposing the
        explicit ``inherit`` spelling to models and providers.
        """

        return INHERIT_EFFORT if value == "" else value

    @field_validator("effort")
    @classmethod
    def _effort_is_configured(cls, value: str | None, info: ValidationInfo) -> str | None:
        """A pin must name a tier a launch could honour TODAY.

        Before this, any of ``lo|med|hi`` was accepted and stored, and the pin
        then failed at every launch of the role once the strict path refused
        the unconfigured tier. Refusing here keeps a stale pin from ever being
        written; the launch path still catches one that went stale later.

        ``info`` carries what the schema advertised, which is what decides
        whether a refusal is the model's fault or the operator's — see
        :func:`_validate_effort_tier`. ``pin=True`` selects the refusal wording
        for a role pin, which is a different act from choosing a running
        child's model: it says what to do with the pin, not how to relaunch.

        The sentinel never reaches the gate: ``inherit`` is the way a model
        says "no pin", and it is ACCEPTED in both modes — the operator owning
        the tier choice means the operator owns the value too, and a pin-clearing
        call must not become impossible to make.

        **The INHERIT SENTINEL is refused here, and it is refused by name.**
        ``default`` is the harness's marker for "the launching session's
        model"; a role that pins it always runs on the session's model, and
        that pin is absolute. A model able to set it could pin a REVIEWER to
        the parent's own model and call the result an independent review, so
        the state is reachable only from a packaged seed (or the operator's own
        registry edit) and never from this tool. The generic tier refusal
        would have covered it too, but it says "not a configured tier", which
        reads as a misconfiguration to fix — and the fix here is "do not set
        it", not "configure a tier called default".
        """
        if value == INHERIT_EFFORT:
            return value
        if is_inherit_tier_sentinel(value):
            raise ValueError(
                "'default' is not a tier you can pin: it is the harness's inherit "
                "marker, and a role that pins it always runs on the launching "
                "session's model. A pin that collapses an independent review "
                "into a self-review is not a pin this tool may write. Use "
                "'inherit' to clear a pin."
            )
        return _validate_effort_tier(value, info, pin=True)

    delegate: bool | None = Field(
        default=None,
        description="Role: allow delegation.",
    )
    action_class: Literal["reactive", "proactive"] | None = Field(
        default=None,
        description="reactive|proactive.",
    )
    kind: Literal["role", "specialist"] | None = Field(
        default=None,
        description="create: role|specialist.",
    )
    scope: Literal["global", "session"] | None = Field(
        default=None,
        description="session|global.",
    )
    # ``as`` is a Python keyword, so the field carrying the design's ``[as=Y]`` is
    # spelled ``as_name`` on the wire too: one spelling everywhere beats a wire
    # name this module then has to translate.
    as_name: str | None = Field(default=None, description="promote: new name.")
    backup_id: str | None = Field(
        default=None,
        description="revert: backup id.",
    )
    # ONE field, not ``replace`` + ``confirm_replace``: on this op the flag IS the
    # confirmation (the desktop body and the TUI's typed ``yes`` carry the same
    # answer), so a model cannot ask to overwrite and then omit the part that made
    # it the user's decision.
    confirm_replace: bool = Field(
        default=False,
        description="promote: user-confirmed overwrite.",
    )
    # A plain string with an empty-string "unset", NOT ``Literal["", ...]`` and not
    # ``Literal[...] | None``: an empty-string enum member is rejected by the
    # Gemini-family providers (``tests/unit/tools/test_registry.py`` pins that no
    # built-in schema emits one), and the optional form costs an ``anyOf`` null
    # branch on EVERY session's tools array while ``scripts/bench_context_budget.py``
    # gates the schema's size. The accepted values are validated in ``_op_sync``.
    # ``""`` is "no decision": the merge runs and a genuine conflict is left for the
    # user. There is no ``replace`` here on purpose — a model must never be able to
    # discard the user's copy of a role.
    resolve: str = Field(
        default="",
        description="sync: local|remote.",
    )
    # Private hub parameters and ops exist on the wire ONLY for a Radient Team account:
    # ``build_agent_tool`` deletes them from the schema when the cached gate is
    # closed (operator constraint: never advertise the private hub outside
    # Radient Team), and ``execute_agent`` refuses the ops there anyway. Plain
    # strings, not Literals/``| None`` (same budget/Gemini reasons as
    # ``resolve``); values are validated in the executor.
    org: str = Field(default="", description="org_*: org id.")
    # Comma-separated, not ``list[str] | None``: the optional list costs an
    # ``anyOf`` null branch on every eligible session's schema.
    kinds: str = Field(default="", description="org_*: kinds CSV.")
    on_conflict: str = Field(default="", description="org_pull: conflict mode.")
    uninstalled_only: StrictBool = Field(default=False, description="org_list: absent teams only.")


#: Cap on one rendered row. Two lines at 80 columns: enough for a role to say
#: what it is for, short enough that six of them stay scannable in a 24-row
#: terminal. It was 400, which let the enriched retrieval text render six roles
#: as 22 physical lines with no indent to mark where one ended.
_ROW_CAP = 160

#: Cap on a STARTER's row in the ``list`` body: one line at 80 columns. The
#: packaged set is a discovery list, not the reader's working set, and it grows
#: with the product (six seeds became nine when the design-review family
#: landed), so it is the section whose length must not scale at the installed
#: two-line density: nine starters at ``_ROW_CAP`` spend 18 of a 24-row
#: terminal on roles nobody has installed yet. Name, tool surface and the
#: opening of the purpose survive the cut; ``show`` and ``search`` carry the
#: rest. Installed and search rows keep the two-line budget — they are the
#: reader's own set, and a smaller one.
_STARTER_ROW_CAP = 80

#: Hybrid score at or above which a search result is worded as a match rather
#: than as a nearest neighbour. Not a cut: everything is still returned, ranked.
#: Measured true-positive floor 0.118, false-positive ceiling ~0.106.
_STRONG_MATCH = 0.115


def _name_taken_message(
    name: str, *, installing: bool = False, context: ToolContext | None = None
) -> str:
    """One wording for the same condition, wherever it is detected.

    `install` and `create`/`update` used to phrase this differently, and only
    one of them stated the no-op guarantee and named the escape route.
    """

    lead = (
        f"an agent named {identifier_text(context, repr(name))} already exists "
        "and is not a role, so nothing was installed."
        if installing
        else f"an agent named {identifier_text(context, repr(name))} already exists "
        "and is not a role."
    )
    return f"{lead} Rename that agent, or use a different name for the role."


def _profile_line(
    profile: AgentProfile,
    *,
    installed: bool,
    compact: bool = False,
    context: ToolContext | None = None,
    session_scope: bool = False,
) -> str:
    """One scannable row: name, where it came from, and what it is for.

    Identifier fields: the role name and its human label are marked spans —
    the row names the string a later ``install``/``update`` must pass.

    ``compact`` caps the row at one 80-column line and is used for the
    starters section (see ``_STARTER_ROW_CAP``); installed roles and search
    rows keep the two-line budget.
    """

    marks: list[str] = [] if installed else ["starter"]
    # ALWAYS say something about the tool surface. Emitting `[7 tools]` only
    # when an allowlist exists inverted the signal it is supposed to carry:
    # `None` means the FULL inventory, so the unrestricted roles (coder,
    # designer — which can edit, write and run anything) rendered as a bare
    # `[starter]` while read-only `scout` showed `[5 tools]` and looked
    # heavier. Tool restriction is the one attribute the guide calls "a
    # capability boundary, not advice", so the row must not communicate its
    # absence by saying nothing. `show` already spells this out; this matches.
    if not profile.tools:
        marks.append("all tools")
    else:
        count = len(profile.tools)
        marks.append(f"{count} tool" if count == 1 else f"{count} tools")
    if profile.effort:
        marks.append(profile.effort)
    # THE STORE, ON THE ONE ROW SHAPE THAT HAS NO GROUP HEADING (round 3,
    # U11): `list` groups under `roles in this conversation`, but a search hit
    # is a flat row, so the fact rides the existing bracket marks rather than a
    # second line the compact cap would cost.
    if session_scope:
        marks.append("this conversation")
    suffix = f" [{', '.join(marks)}]" if marks else ""
    # DISPLAY prefers the short ``description``; RETRIEVAL (in ``_op_search``)
    # prefers the long ``when_to_use``. The two texts exist for different
    # readers, and drawing both from the same field is what made the list 69%
    # taller at 80 columns once the trigger text was enriched for search. An
    # INSTALLED role collapses to one registry column (the routing text, so
    # search keeps working across install), which is why the row cap does the
    # remaining work rather than this preference alone. ``show`` is where a
    # role's full applicability is read.
    summary = (profile.description or profile.when_to_use or "").strip()
    if not summary:
        # A role with no description is invisible to `search`, which matches on
        # exactly this text. Saying so is more useful than a dangling colon.
        summary = "(no description — not searchable; add one with op='update')"
    # The shared display rule's material, composed for ADDRESSING (D2). This
    # row is the model's install/address menu -- it names the string a later
    # ``install``/``update`` must pass as ``name`` -- so the KEY leads and the
    # human label follows in parentheses. ``display_form`` alone cannot be used
    # verbatim here: for a canonical label it paints the label WITHOUT the key
    # (``UX Reviewer``), which is right on a human listing and wrong on the one
    # surface where the reader has to reproduce the exact install name.
    if profile.label and profile.label.casefold() != profile.name.casefold():
        display = (
            f"{identifier_text(context, profile.name)} "
            f"({identifier_text(context, profile.label)})"
        )
    else:
        display = identifier_text(context, profile.name)
    row = f"- {display}{suffix}: {summary}"
    # Ellipsis when the cut fires: a bare slice ends mid-word, and the reader
    # cannot tell an author's fragment from text we dropped.
    cap = _STARTER_ROW_CAP if compact else _ROW_CAP
    return truncate_row(row, cap=cap)


def _format_field(value: Any, *, absent: str = "(unset)") -> str:
    """One spelling for a role field in prose, so two readers cannot disagree.

    ``absent`` is overridable because "(unset)" reads as a literal value for a
    field whose values are words: `packaged effort: (unset)` invites the reader
    to parse `(unset)` as a tier.
    """

    if value is None or value == () or value == "":
        return absent
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, tuple):
        return ", ".join(str(item) for item in value)
    return str(value)


def _field_rows(profile: AgentProfile, seed: AgentProfile) -> list[tuple[str, str, str]]:
    """``(field, mine, packaged)`` for the non-prose fields a seed writes.

    Built from one list so the divergence report and the reset echo cannot
    describe different sets of fields.
    """

    no_tier = "not set by the starter"
    return [
        # `description` is the routing text `search` embeds, so replacing it
        # without saying so quietly breaks how the user finds this role.
        (
            "description",
            _format_field(profile.description or profile.when_to_use),
            _format_field(seed.when_to_use or seed.description),
        ),
        ("tools", _format_field(profile.tools), _format_field(seed.tools)),
        (
            "effort",
            _format_field(profile.effort, absent="not set"),
            _format_field(seed.effort, absent=no_tier),
        ),
        ("delegate", _format_field(profile.may_delegate), _format_field(seed.may_delegate)),
        (
            "class",
            _class_label(profile.action_class),
            _class_label(seed.action_class),
        ),
    ]


def _class_label(value: object) -> str:
    """The class as the human reader meets it (``proactive`` ⇒ "proactive
    (may message unprompted)"). One spelling for ``show``'s header and the
    divergence rows, so a reader cannot get two names for the same field.
    """
    from local_operator.action_class import PROACTIVE, normalize

    resolved = normalize(value)
    if resolved == PROACTIVE:
        return "proactive (may message unprompted)"
    return "reactive"


def _instruction_diff(
    mine: str, packaged: str, *, fromfile: str = "yours", tofile: str = "packaged"
) -> tuple[str, bool]:
    """``(rendered, is_diff)`` for two instruction bodies.

    The flag is returned rather than inferred by the caller so the heading can
    say which of the two it actually produced: labelling a full body "a diff"
    is a small lie that costs a reader real time.

    Printing both bodies whole was two undelineated ~32-line walls in which a
    reader had to spot a one-line difference by eye, and it is billed to the
    context of whoever asked. ``difflib`` is stdlib, so the common case (a role
    edited in one or two places) collapses to a couple of lines.

    Falls back to the full packaged body when the diff is not actually smaller
    — a wholly rewritten role diffs to something longer than the text itself,
    and a "diff" that exceeds its own input helps nobody.
    """

    packaged_lines = packaged.strip().splitlines()
    diff_lines = list(
        difflib.unified_diff(
            (mine or "").strip().splitlines(),
            packaged_lines,
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
            n=1,
        )
    )
    if not diff_lines or len(diff_lines) >= len(packaged_lines):
        return (packaged.strip() or "(none)"), False
    return "\n".join(diff_lines), True


def _may_overwrite(agent: Any, profile: AgentProfile, seed: AgentProfile) -> bool:
    """Whether ``reset`` is allowed to write the seed over this row.

    Two independent ways to establish that the row is a harness copy rather
    than someone's work: an explicit ``seed:`` marker, or prose that is still
    byte-identical to the packaged text. One predicate so ``show`` and
    ``reset`` cannot drift on the question.
    """

    return seed_origin(agent) == seed.name or matches_seed_text(profile, seed)


def _seed_provenance(
    registry: Any, profile: AgentProfile
) -> tuple[AgentProfile, Literal["installed", "unrecorded"]] | None:
    """The packaged seed behind a role, and whether reset may overwrite it.

    Returns None for a role that is not installed (the seed IS what is being
    shown) and for a role with no packaged counterpart. Otherwise it returns
    the seed plus a PROVENANCE verdict, because "which seed is this?" and "may
    reset overwrite it?" are different questions and only ``reset`` needs the
    second one. ``show`` reading the row is not destructive, so gating the
    READ path on provenance is what left a pre-upgrade user at the exact #141
    dead end this tool exists to close.

    The verdict is three-state:

    - ``"installed"`` — the row carries a ``seed:`` marker, or its prose is
      still byte-identical to the packaged text (see
      :func:`matches_seed_text`). Reset may overwrite.
    - ``"unrecorded"`` — a role that predates the marker, or one authored
      under a starter's name. Indistinguishable from each other by
      construction, which is precisely why the caller must NOT claim to know
      which it is. Reset refuses; show still reads.
    """

    if not profile.agent_id:
        return None
    seed = load_seed(profile.name)
    if seed is None:
        return None
    if registry is None:
        return None
    try:
        agent = registry.get_agent_by_name(profile.name)
    except Exception:  # noqa: BLE001 - an unreadable row is not a restore target
        return None
    if agent is None:
        return None
    if _may_overwrite(agent, profile, seed):
        return seed, "installed"
    return seed, "unrecorded"


def _divergent_seed(
    registry: Any, profile: AgentProfile
) -> tuple[AgentProfile, tuple[str, ...], Literal["installed", "unrecorded"]] | None:
    """``(seed, diverged_fields, provenance)`` for a role that no longer matches.

    Divergence itself is decided by :func:`seed_divergence`, the ONE definition
    ``show`` and ``reset`` share. Two independent comparisons is how ``show``
    came to render nothing while a widened allowlist sat in the row.

    Deliberately answers for an ``unrecorded`` row as well. Reading a role is
    not destructive, so the provenance guard has nothing to protect on this
    path — and staying silent here is what left every pre-upgrade user unable
    to see the packaged text, which is the whole of #141. The verdict rides
    along so the caller can offer ``reset`` only where it would actually work.
    """

    found = _seed_provenance(registry, profile)
    if found is None:
        return None
    seed, provenance = found
    diverged = seed_divergence(profile, seed)
    if not diverged:
        return None
    return seed, diverged, provenance


def _registry(context: ToolContext | None) -> Any:
    return getattr(context, "agent_registry", None) if context else None


def _registered_profiles(registry: Any) -> list[AgentProfile]:
    """Registry rows that carry a role, newest listing order aside.

    Only profiles tagged ``role`` are returned. A registry also holds ordinary
    conversational agents and autosave rows, and listing those as delegation
    targets would be noise at best and a privacy leak at worst.
    """

    from local_operator.agent_profiles import profile_from_agent

    try:
        agents = registry.list_agents()
    except Exception:  # noqa: BLE001 - registry problems degrade to "no roles"
        logger.warning("agent registry listing failed")
        return []
    profiles: list[AgentProfile] = []
    for agent in agents:
        # One shared predicate with role RESOLUTION: two readers that disagree
        # about what a role is are how listing came to hide a row that
        # ``task(agent=...)`` would still have run.
        if not is_role(agent):
            continue
        try:
            profiles.append(profile_from_agent(registry, agent))
        except Exception:  # noqa: BLE001
            continue
    return sorted(profiles, key=lambda profile: profile.name.lower())


async def _op_list(context: ToolContext | None, tool_call_id: str) -> ToolResult:
    registry = _registry(context)
    installed = _registered_profiles(registry) if registry is not None else []
    installed_names = {profile.name.lower() for profile in installed}
    # GROUP BY STORE (AC13, agent/QA round 1, U1). A model that lists roles to
    # pick one must be able to tell a hat that exists for this turn from one
    # saved for every conversation: the two have different lifetimes, and the
    # conversation-local one will not be there tomorrow. The scope comes from the
    # row the profile was built from; a plain registry has only the account.
    from local_operator.profile_scope import row_scope

    here: list[str] = []
    everywhere: list[str] = []
    for profile in installed:
        line = _profile_line(profile, installed=True, context=context)
        scope = "global"
        try:
            row = registry.get_agent_by_name(profile.name) if registry is not None else None
            if row is not None:
                scope = row_scope(registry, row)
        except Exception:  # noqa: BLE001 — a listing must not fail on one row
            scope = "global"
        (here if scope == "session" else everywhere).append(line)
    specialists: list[Any] = []
    if registry is not None:
        try:
            specialists = sorted(
                (agent for agent in registry.list_agents() if is_specialist(agent)),
                key=lambda agent: str(agent.name).lower(),
            )
        except Exception:  # noqa: BLE001 — listing is optional enrichment
            specialists = []
    starters = [
        profile
        for profile in (load_seed(name) for name in list_seeds())
        if profile is not None and profile.name.lower() not in installed_names
    ]
    body = ""
    if here:
        body += "roles in this conversation:\n" + "\n".join(here)
    if everywhere:
        if body:
            body += "\n\n"
        body += "roles saved everywhere (your account):\n" + "\n".join(everywhere)
    if specialists:
        if body:
            body += "\n\n"
        specialist_lines = []
        for agent in specialists:
            summary = (agent.description or "").strip() or "(no description)"
            specialist_lines.append(
                f"- {identifier_text(context, str(agent.name))} [specialist]: {summary}"
            )
        body += "registered specialists:\n" + "\n".join(specialist_lines)
    if starters:
        if body:
            body += "\n\n"
        body += (
            "installable starters (packaged, not yet in your registry — op='install'):\n"
        ) + "\n".join(
            _profile_line(profile, installed=False, compact=True, context=context)
            for profile in starters
        )
    if not body:
        body = "no roles registered and no starters packaged."
    text, spill = spill_truncate(body, "agent", context)
    return _text(tool_call_id, "agent", text, details=spill or None)


def _paged_field(
    tool_call_id: str,
    values: dict[str, str],
    revision: str,
    field: str,
    part: int | None,
    base_revision: str | None,
) -> ToolResult:
    """One page of a long field (``profile_text_edits`` rule 1)."""
    from local_operator.profile_text_edits import TextEditRefusal, render_field_page

    try:
        page = render_field_page(
            field, values.get(field) or "", part or 1, revision, base_revision=base_revision
        )
    except TextEditRefusal as exc:
        return _error(tool_call_id, "agent", str(exc))
    return _text(tool_call_id, "agent", page, details={"complete": True, "field": field})


def _inline_or_pointer(field: str, value: str, used: int) -> tuple[str, bool]:
    """``(rendered, paged)``: the field whole while the result stays replay-safe."""
    from local_operator.profile_text_edits import (
        SHOW_RESULT_BUDGET_CHARS,
        field_pointer,
    )

    if used + len(value) + 200 <= SHOW_RESULT_BUDGET_CHARS:
        return value, False
    return field_pointer(field, value), True


def _suggestion_fields_text(profile: Any) -> str:
    from local_operator.model.suggestion import ROLE_SUGGESTION_FIELDS

    return "".join(
        f"{field}: {value}\n"
        for field in ROLE_SUGGESTION_FIELDS
        if (value := getattr(profile, field, ""))
    )


async def _op_show(
    context: ToolContext | None,
    tool_call_id: str,
    name: str,
    *,
    field: str | None = None,
    part: int | None = None,
    base_revision: str | None = None,
) -> ToolResult:
    from local_operator.agent_profiles import resolve_profile

    registry = _registry(context)
    profile = resolve_profile(name, registry=registry)
    if profile is None and registry is not None:
        try:
            specialist = registry.get_agent_by_name(name)
        except Exception:  # noqa: BLE001
            specialist = None
        if specialist is not None and is_specialist(specialist):
            stored = registry.get_agent_system_prompt(specialist.id) or ""
            from local_operator.profile_scope import row_scope, scope_words

            revision = _agent_revision(registry, specialist)
            if field is not None:
                return _paged_field(
                    tool_call_id,
                    {"instructions": stored, "description": specialist.description or ""},
                    revision,
                    field,
                    part,
                    base_revision,
                )
            head = (
                f"{identifier_text(context, specialist.name)} — registered specialist\n"
                f"scope: {scope_words(row_scope(registry, specialist))}\n"
                f"revision: {revision}\n"
                f"when to use: {specialist.description or '(unstated)'}\n"
                "tools: full inventory\n"
            )
            head += _suggestion_fields_text(specialist)
            head += "\n"
            # Lossless authoring read (``profile_text_edits`` rule 1): whole
            # while replay-safe, else a pointer to its pages -- never clipped.
            rendered, paged = _inline_or_pointer("instructions", stored, len(head))
            body = (
                head
                + (f"instructions:\n{rendered or '(none)'}" if not paged else rendered)
                + f"\n\nlaunch with --agent {identifier_text(context, specialist.name)}, "
                "or add it to a team roster."
            )
            return _text(tool_call_id, "agent", body, details={"complete": not paged})
    if profile is None:
        return _error(
            tool_call_id,
            "agent",
            f"no role or specialist named {identifier_text(context, repr(name))} in this "
            "conversation or your account (try op='list'). A definition can be "
            "conversation-local, so one created in another conversation is not visible "
            "here; a fork of this conversation starts with a copy of its roles.",
        )
    origin = "registered" if profile.agent_id else "packaged starter (not installed)"
    scope_line = ""
    row_revision: str | None = None
    stored_instructions: str | None = None
    if profile.agent_id and registry is not None:
        from local_operator.profile_scope import row_scope, scope_words

        try:
            row = registry.get_agent(profile.agent_id)
            scope_line = f"scope: {scope_words(row_scope(registry, row))}\n"
            # The CAS token an intentional rewrite echoes (``profile_text_edits``).
            row_revision = _agent_revision(registry, row)
            scope_line += f"revision: {row_revision}\n"
            # Page the SAME text ``edits`` patch (``_resolve_text_edits``).
            stored_instructions = str(
                registry.definition_revision_fields(str(row.id)).get("instructions") or ""
            )
        except Exception:  # noqa: BLE001 — the scope line is enrichment only
            scope_line = ""
    # Identifier fields: the role name and label head the body; both are
    # marked spans so redaction leaves the delegation name readable.
    header = [f"{identifier_text(context, profile.name)} — {origin}"]
    if scope_line:
        header.append(scope_line.rstrip("\n"))
    header.extend(
        [
            f"when to use: {profile.when_to_use or profile.description or '(unstated)'}",
            f"tools: {', '.join(profile.tools) if profile.tools else 'full inventory'}",
            f"class: {_class_label(profile.action_class)}",
        ]
    )
    if profile.effort:
        header.append(f"effort: {profile.effort}")
    header.extend(_suggestion_fields_text(profile).splitlines())
    if field is not None:
        if row_revision is None:
            # A packaged starter (not installed) has no registry revision; its
            # text is fixed by the release, so its digest pins the pages.
            from local_operator.profile_text_edits import field_digest

            row_revision = f"packaged:{field_digest(profile.instructions or '')}"
        return _paged_field(
            tool_call_id,
            {
                "instructions": (
                    stored_instructions
                    if stored_instructions is not None
                    else profile.instructions or ""
                ),
                "description": profile.when_to_use or profile.description or "",
            },
            row_revision,
            field,
            part,
            base_revision,
        )
    head = "\n".join(header) + "\n\n"
    rendered, instructions_paged = _inline_or_pointer(
        "instructions", profile.instructions or "", len(head)
    )
    body = head + (rendered if instructions_paged else "instructions:\n" + (rendered or "(none)"))
    # Once a packaged role is installed and edited, the SHIPPED guidance is
    # unreachable through every other op: `show` renders the registry copy and
    # `update` asks the reader to retype text they can no longer read. So when
    # the two diverge, print both — the reader's actual complaint is "I cannot
    # see what I lost", and a diff they can copy from answers it without
    # touching their edits. Only the instruction BODY is compared: `when_to_use`
    # is deliberately rewritten on install (the routing text), so comparing the
    # whole profile would call every installed role diverged.
    divergence = _divergent_seed(registry, profile)
    if divergence is not None:
        seed, diverged_fields, _provenance = divergence
        body += "\n\nthis role differs from the packaged starter of the same name ("
        body += ", ".join(diverged_fields) + " differ"
        body += "s" if len(diverged_fields) == 1 else ""
        body += ")."
        if "instructions" in diverged_fields:
            # WHAT the reader is told to do decides what they are shown. On a
            # resettable row `reset` does the applying, so a diff is the useful
            # rendering: it answers "what changed?" in a couple of lines. On an
            # unrecorded row the closing line asks them to apply the values
            # THEMSELVES, and a diff is not appliable — it carries only the
            # changed lines, so the instruction and the output disagreed and
            # the op that prints the full body was the one they were steered
            # away from. Print what they are being asked to copy.
            if _provenance == "installed":
                rendered, is_diff = _instruction_diff(profile.instructions or "", seed.instructions)
                label = (
                    "packaged instructions, as a diff against yours"
                    if is_diff
                    else "packaged instructions in full (too different to diff usefully)"
                )
            else:
                rendered = seed.instructions.strip() or "(none)"
                label = "packaged instructions in full"
            body += f"\n{label}:\n{rendered}"
        for field, mine, packaged in _field_rows(profile, seed):
            if field in diverged_fields:
                body += f"\npackaged {field}: {packaged}  (yours: {mine})"
    # The highest-intent moment in the flow: someone has just read a role's
    # guidance and decided they want it. Every other op ends by naming the next
    # command; this one used to stop at "not installed" and leave them there.
    body += f"\n\nlaunch with task(agent={identifier_text(context, repr(profile.name))})"
    if not profile.agent_id:
        body += f", or op='install' name={identifier_text(context, repr(profile.name))} to edit it"
    elif divergence is not None and divergence[2] == "installed":
        body += (
            f", or op='reset' name={identifier_text(context, repr(profile.name))} "
            "to restore the packaged version"
        )
    elif divergence is not None:
        # An unrecorded row cannot be reset (reset will not overwrite what it
        # cannot prove the harness wrote), so offering the verb here would be
        # the same dead end #141 was filed about. Name the op that DOES work
        # on the values printed above, which is what makes them copy-pasteable.
        body += (
            f", or op='update' name={identifier_text(context, repr(profile.name))} "
            "to apply the packaged values yourself"
        )
    body += "."
    # LOSSLESS, never the generic head+tail preview: ``show`` is the read an
    # ``update`` is written from, and a clipped middle read back as the whole
    # text silently deletes it (``profile_text_edits``). Instructions too long
    # for one replay-safe result were printed as a pointer to their pages
    # above, and ``complete`` says which case this is.
    return _text(tool_call_id, "agent", body, details={"complete": not instructions_paged})


def _agent_revision(registry: Any, row: Any) -> str:
    """The row's definition revision -- the same value ``_plan_account_save``
    binds an account save to, so show/CAS/consent agree on one token."""
    from local_operator.hub_sync.definition import definition_revision

    fields = dict(registry.definition_revision_fields(str(row.id)))
    fields["saver"] = profile_from_agent(registry, row).saver
    return definition_revision("agent", str(row.id), fields)


def _resolve_text_edits(registry: Any, existing: Any, params: AgentParams) -> AgentParams | str:
    """Apply ``edits``/``base_revision``/``replace`` (``profile_text_edits``).

    Returns ``params`` with ``instructions`` set to the resolved WHOLE value, so
    the plan, proposal, backup and receipt all describe one before/after pair;
    or the refusal sentence. Runs for every tool update, either store.
    """
    from local_operator.profile_text_edits import resolve_text_fields

    try:
        # The same source ``_plan_account_save`` diffs against.
        fields = registry.definition_revision_fields(str(existing.id))
        stored = str(fields.get("instructions") or "")
        current = _agent_revision(registry, existing)
    except Exception as error:  # noqa: BLE001 — an unreadable row is a refusal
        return f"could not read {existing.name!r}: {error}"
    resolved = resolve_text_fields(
        {"instructions": stored},
        whole={"instructions": params.instructions},
        edits=params.edits,
        base_revision=params.base_revision,
        current_revision=current,
        replace=params.replace,
    )
    if isinstance(resolved, str):
        return resolved
    return params.model_copy(update={**resolved, "edits": None})


async def _ranked_names(index: Any, query: str) -> tuple[list[str], float]:
    """Role names ordered by SCORE (best first), and the best score.

    ``SkillIndex.select`` returns its picks sorted by NAME so that two turns
    selecting the same set render byte-identically for the prompt cache. That
    is right for the knowledge block and wrong here: printing an alphabetical
    list under the words "best first" would be a claim the reader cannot check.
    This recomputes the ranking from the same hybrid score the selection used.

    The score comes back too so the caller can HEDGE its wording: with no
    absolute threshold, an unrelated query still returns three roles, and
    nothing in a bare list distinguishes a 0.65 hit from 0.03 noise.

    Best-effort: any failure returns an empty list and the caller keeps
    ``select``'s own order AND drops its "best first" claim, because an
    unranked answer beats no answer but a false claim about it does not.

    KNOWN COUPLING (accepted, not overlooked): this reaches two private names,
    ``skills.index._hybrid_scores`` and ``index._scores``, to recompute a
    ranking ``_select_with_backend`` already computes and then discards by
    sorting on name. It also passes ``cwd=None``, opting out of the glob boosts
    ``select`` applies — inert today because agent-profile rows carry no globs,
    but it is the seam where the two rankings could diverge. The clean fix is
    for ``select`` to grow an ordering option (or return scores) so the ranking
    has ONE owner; that is a change to shared knowledge-routing code and does
    not belong in this PR. The fallback above is what bounds the blast radius
    until then.
    """

    try:
        from local_operator.skills.index import _hybrid_scores

        query_vector = (await index.backend.embed([query]))[0]
        scores = _hybrid_scores(query, index.skills, index._scores(query_vector), None)
    except Exception:  # noqa: BLE001 - ordering is a nicety, never a failure
        # LOGGED, unlike a bare degrade: the caller cannot tell a working
        # ranking from a broken one by looking at the output, so silence here
        # would make a signature drift in the private helpers below invisible
        # in both the result and the logs.
        logger.warning("role ranking unavailable; falling back to unordered", exc_info=True)
        return [], 0.0
    ranked = sorted(range(len(index.skills)), key=lambda position: -scores[position])
    best = float(scores[ranked[0]]) if ranked else 0.0
    return [index.skills[position].name for position in ranked], best


async def _op_search(context: ToolContext | None, tool_call_id: str, query: str) -> ToolResult:
    """Rank roles against a task description.

    Uses the offline :class:`LocalEmbedder` over the same index used for
    skills, so a role added a minute ago is searchable without a rebuild step
    and no registry text ever leaves the machine.
    """

    from local_operator.skills.discovery import Skill
    from local_operator.skills.embeddings import LocalEmbedder
    from local_operator.skills.index import SkillIndex

    registry = _registry(context)
    candidates = _registered_profiles(registry) if registry is not None else []
    known = {profile.name.lower() for profile in candidates}
    candidates += [
        profile
        for profile in (load_seed(name) for name in list_seeds())
        if profile is not None and profile.name.lower() not in known
    ]
    if not candidates:
        return _text(tool_call_id, "agent", "no roles available to search.")

    rows = [
        Skill(
            name=profile.name,
            description=(profile.when_to_use or profile.description or profile.name)[:512],
            file_path=Path(f"{profile.name}.md"),
            base_dir=Path("."),
            source="agent-profile",
            resource_type="agent_hint",
        )
        for profile in candidates
    ]
    by_name = {profile.name: profile for profile in candidates}
    try:
        index = SkillIndex(rows, LocalEmbedder())
        await index.build()
        # threshold=0 and RANKED, deliberately, on both counts.
        #
        # The shared index default (0.19) is calibrated for full skill bodies;
        # a role description is one sentence, so correct matches score
        # 0.118-0.177 and were being cut. Measured against a query set, the
        # true best role ranked first 10/10 while unrelated queries ("order me
        # a pizza") topped out at 0.106 — so the RANKING is trustworthy while
        # the absolute scores sit either side of a knife-edge cut. Showing a
        # ranked shortlist is therefore both more useful and more honest than
        # "no role matched": the caller is an agent choosing among six options,
        # and the copy says these are the closest rather than that they fit.
        #
        # `select` sorts its result by NAME (for prompt-cache stability), which
        # would silently present an alphabetical list as if it were ranked, so
        # the ordering is recovered here from the scores themselves.
        picked = await index.select(query, k=3, threshold=0.0)
        ranking, best_score = await _ranked_names(index, query)
        order = {name: position for position, name in enumerate(ranking)}
        picked = sorted(picked, key=lambda row: order.get(row.name, len(order)))
    except Exception as exc:  # noqa: BLE001 - degrade to listing, never fail
        logger.warning("role search failed: %s", exc)
        picked = rows[:3]
        best_score = 0.0
        ranking = []
    if not picked:
        return _text(
            tool_call_id,
            "agent",
            "no roles available to search; use op='list'.",
        )
    # Which candidates live in THIS conversation, resolved once for the shortlist.
    session_scoped: set[str] = set()
    if registry is not None and hasattr(registry, "list_agents"):
        from local_operator.agent_profiles import is_role as _is_role
        from local_operator.agent_profiles import is_specialist as _is_specialist
        from local_operator.profile_scope import row_scope as _row_scope

        try:
            for agent in registry.list_agents():
                if not (_is_role(agent) or _is_specialist(agent)):
                    continue
                if _row_scope(registry, agent) == "session":
                    session_scoped.add(str(getattr(agent, "name", "") or "").lower())
        except Exception:  # noqa: BLE001 — a row without scope still lists
            session_scoped = set()
    lines = []
    for row in picked:
        profile = by_name.get(row.name)
        if profile is None:
            continue
        lines.append(
            _profile_line(
                profile,
                installed=bool(profile.agent_id),
                context=context,
                session_scope=profile.name.lower() in session_scoped,
            )
        )
    # Measured on a query set: true matches score 0.118 and up, while
    # unrelated queries ("order me a pizza") top out near 0.10. The margin is
    # too thin to CUT on (that was the old behaviour, and it hid roles whose
    # own text promised the query), but wide enough to change the wording, so a
    # weak result reads as a nearest neighbour rather than a recommendation.
    # "(best first)" is claimed ONLY when the ranking actually succeeded. With
    # `ranking` empty the rows keep `select`'s NAME order, so the phrase would
    # be a claim the reader cannot check — the exact hazard `_ranked_names`'
    # docstring names, reintroduced by its own fallback.
    if not ranking:
        header = "closest roles:"
    elif best_score >= _STRONG_MATCH:
        header = "closest roles (best first):"
    else:
        header = "nothing scored strongly; the closest roles are:"
    return _text(
        tool_call_id,
        "agent",
        header
        + "\n"
        + "\n".join(lines)
        + "\n\nlaunch with task(agent='<name>'), or op='list' to see them all.",
    )


async def _op_install(
    context: ToolContext | None, tool_call_id: str, name: str, *, scope: Scope | None
) -> ToolResult:
    registry = _registry(context)
    if registry is None:
        return _error(
            tool_call_id, "agent", "no agent registry attached to this session; cannot install."
        )
    requested = scope
    from local_operator.profile_scope import needs_durable_consent, tool_write_scope

    scope = tool_write_scope(registry, requested)
    if load_seed(name) is None:
        return _error(
            tool_call_id,
            "agent",
            f"no packaged starter named {identifier_text(context, repr(name))}; "
            f"starters: {', '.join(list_seeds())}",
        )
    # THE CALLER'S SCOPE, NEVER SILENTLY DOWNGRADED (agent review round 1, M2).
    # On a scoped host the default (no scope) is the conversation; an explicit
    # 'global' is a model-initiated account write and needs the same consent as
    # any other. A host with NO conversation store keeps pre-S2 behaviour: its
    # omitted-scope install lands in the account store without a consent ask.
    if scope == "global" and context is not None and needs_durable_consent(registry, requested):
        from local_operator.profile_scope import (
            durable_write_decision,
            durable_write_refusal,
        )

        intent = DurableWriteIntent(kind="agent", operation="install", name=name)
        authorized, reason = await durable_write_decision(context, intent)
        if authorized is None:
            return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))
    try:
        installed = install_seed(name, registry=registry, scope=scope)
    except NameTakenError:
        return _error(
            tool_call_id,
            "agent",
            _name_taken_message(name, installing=True, context=context),
        )
    except ValueError as error:
        # ``scope_store`` refuses a session write on a host with no conversation
        # store ("never silently global"); a shadowed name is refused by the
        # composite. Both are actionable sentences, not tool faults.
        return _error(tool_call_id, "agent", str(error))
    if installed is None:
        return _error(
            tool_call_id,
            "agent",
            f"could not install starter {identifier_text(context, repr(name))}",
        )
    profile, already_installed = installed
    shown_name = identifier_text(context, repr(profile.name))
    if already_installed:
        # Say the no-op out loud. `install` is the only verb here that sounds
        # like "put the shipped one back", so answering "installed" to a
        # deliberate skip leaves an operator believing they restored the
        # packaged guidance while their own edited prompt is what the next
        # delegation runs. Same failure shape C4 fixed on the non-role branch.
        # Offer `reset` ONLY where it would work. Advertising it on a row reset
        # will refuse is the same dead end #141 was filed about, relocated into
        # a second message: `show` was gated on provenance and this was not, so
        # a legacy edited row was still sent to a verb that declines. One
        # predicate decides it everywhere.
        found = _seed_provenance(registry, profile)
        resettable = found is not None and found[1] == "installed"
        restore = (
            f"op='reset' name={shown_name} to put the packaged version back, or "
            if resettable
            else ""
        )
        return _text(
            tool_call_id,
            "agent",
            f"role {shown_name} is already installed and was left as-is "
            f"(your edits are kept): op='show' name={shown_name} to read it "
            "(it prints the packaged version too when yours has diverged), "
            f"{restore}op='update' name={shown_name} to change it.",
        )
    from local_operator.profile_scope import scope_words

    return _text(
        tool_call_id,
        "agent",
        f"installed role {shown_name} in {scope_words(scope)}: launch with "
        f"task(agent={shown_name}), or change what it is told with op='update' "
        f"name={shown_name}.",
    )


async def _op_reset(
    context: ToolContext | None, tool_call_id: str, name: str, *, scope: Scope | None
) -> ToolResult:
    """Restore a packaged seed over an installed role, echoing what it replaced.

    Separate from ``install`` on purpose. ``install`` runs incidentally (a
    delegation asking for a role the operator has never created materializes
    it), so it must be unable to overwrite: its idempotence is what stops a
    concurrent second launch from clobbering operator edits. ``reset`` is only
    ever reached because a caller typed the word, which is the consent
    ``install`` cannot infer. The one property the two share is that neither
    may destroy work silently, so this prints the replaced instructions back:
    the overwrite stays recoverable by copy-paste even though the registry now
    holds the packaged text.
    """

    registry = _registry(context)
    if registry is None:
        return _error(
            tool_call_id, "agent", "no agent registry attached to this session; cannot reset."
        )
    requested = scope
    from local_operator.profile_scope import needs_durable_consent, tool_write_scope

    scope = tool_write_scope(registry, requested)
    seed = load_seed(name)
    if seed is None:
        # A role with no packaged counterpart has nothing to be restored TO, so
        # resetting it could only mean deleting it, which is never what the word
        # means here. Name the command that DOES work for each of the two ways a
        # reader lands here: an existing role of theirs (edit it) versus a name
        # that is simply not a starter (list what is). Sending them to op='list'
        # alone was a second dead end for the first group.
        registered = ""
        try:
            if registry.get_agent_by_name(name) is not None:
                registered = (
                    f" You do have a role named {identifier_text(context, repr(name))}: "
                    "it was authored here rather than installed, so edit it with "
                    f"op='update' name={identifier_text(context, repr(name))}."
                )
        except Exception:  # noqa: BLE001 - enrichment only; the refusal still stands
            registered = ""
        return _error(
            tool_call_id,
            "agent",
            f"no packaged starter named {identifier_text(context, repr(name))}, "
            "so there is nothing to reset it to; "
            f"nothing was changed.{registered} Starters that can be reset: "
            f"{', '.join(list_seeds())}.",
        )

    try:
        existing = registry.get_agent_by_name(seed.name)
    except Exception:  # noqa: BLE001 - a lookup failure must not overwrite blindly
        logger.warning("agent registry lookup failed for %r", seed.name)
        existing = None
    # `install_seed(overwrite=True)` skips its own non-role guard, by design:
    # the kwarg means "the caller has decided". That makes checking here
    # load-bearing rather than defensive — without it, resetting a name that
    # happens to belong to an ordinary conversational agent would rewrite that
    # agent's system prompt with role guidance.
    if existing is not None and not is_role(existing):
        return _error(
            tool_call_id,
            "agent",
            # Name the escape that actually RUNS. This used to say "install the
            # starter under a different name", which cannot work — `install`
            # only accepts packaged names and nothing renames — leaving a
            # history-destroying shell delete as the only route on the one path
            # that has a safe in-tool answer. `show` renders the packaged body
            # even when the name is occupied, and `create` accepts any name, so
            # read-then-author is the recovery, and the destructive option is
            # mentioned last with its cost.
            f"an agent named {seed.name!r} already exists and is not a role, so nothing was "
            f"reset. To get the packaged guidance under a name you can use: op='show' "
            f"name={seed.name!r} to read it, then op='create' name='my-{seed.name}' with those "
            f"instructions. To free the name itself, `local-operator agents delete --name "
            f"{seed.name}` at the shell deletes that agent and its conversation history; this "
            "tool cannot delete or rename agents.",
        )

    # RESET WRITES WHERE THE ROW ALREADY LIVES. A conversation row is reset in
    # place (no consent: the model may reshape its own conversation's rows). A
    # row in the ACCOUNT store is a model-initiated mutation of shared state, so
    # it needs the same host consent as any other account write — reset is a
    # WRITE, not a read, exactly like update/delete.
    from local_operator.profile_scope import (
        durable_write_decision,
        durable_write_refusal,
        row_scope,
    )

    target: Scope = row_scope(registry, existing) if existing is not None else scope
    if context is not None and target == "global" and needs_durable_consent(registry, requested):
        # RESET IS A WRITE, not a read (routing note from the manager): a model
        # reset of an account row is account mutation and needs the same consent.
        intent = DurableWriteIntent(kind="agent", operation="reset", name=seed.name)
        authorized, reason = await durable_write_decision(context, intent)
        if authorized is None:
            return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))

    previous = profile_from_agent(registry, existing) if existing is not None else None
    diverged = seed_divergence(previous, seed) if previous is not None else ()
    # PROVENANCE, not name collision. A role the operator authored under a
    # starter's name has a seed but is not a copy OF it, so restoring "the
    # packaged version" over it would delete work the harness never wrote —
    # while the name-only check that used to guard this reported success.
    #
    # The marker is only one of two ways to establish that. A row whose prose
    # still matches the seed byte-for-byte holds nobody's words, so it unlocks
    # even without a marker; without that escape hatch every role installed by
    # an earlier release would be permanently refused, which turned a safety
    # guard into the very #141 dead end this tool exists to close.
    if (
        existing is not None
        and previous is not None
        and not _may_overwrite(existing, previous, seed)
    ):
        # Do NOT assert authorship. Absence of a marker is not evidence that a
        # human wrote this: a pre-marker install and a hand-authored role are
        # indistinguishable here BY CONSTRUCTION, so claiming the second is a
        # positive statement about history the tool cannot support and the
        # reader cannot falsify. Say what is actually known — there is no
        # install record — and hand over the packaged values so the reader can
        # apply them through an op that exists.
        lead = (
            f"role {seed.name!r} has no record of being installed from the packaged starter, "
            f"so reset will not overwrite it and nothing was changed. Rows created before this "
            f"record existed look the same as a role you wrote yourself under a starter's name."
        )
        # U8 is answered by the unlock rather than by wording here: a row that
        # already matches the seed has matching prose by definition, so it is
        # treated as installed and takes the ordinary "already matches" path
        # above. Reaching this point therefore always means real divergence,
        # and a "nothing to change" arm here would be unreachable.
        body = lead + "\n\nthe packaged values, to apply yourself:"
        if "instructions" in diverged:
            body += f"\n\npackaged instructions:\n{seed.instructions.strip()}\n"
        for field, mine, packaged in _field_rows(previous, seed):
            if field in diverged:
                body += f"\npackaged {field}: {packaged}  (yours: {mine})"
        body += (
            f"\n\nop='update' name={seed.name!r} to apply them, or op='show' "
            f"name={seed.name!r} to read the whole role first."
        )
        text, spill = spill_truncate(body, "agent", context)
        return _text(tool_call_id, "agent", text, details=spill or None)
    if previous is not None and not diverged:
        # Reporting a restore for a no-op is the exact misreport `install`'s
        # message was fixed for; the answer to "did it change?" has to be no.
        # This compares EVERY field the seed writes, via the same predicate
        # `show` uses: comparing instructions alone made the restore
        # unreachable for a role whose allowlist had been widened but whose
        # prose was untouched, so the one case the overwrite fix exists for
        # returned "nothing was changed" and kept the widened tool surface.
        return _text(
            tool_call_id,
            "agent",
            f"role {seed.name!r} already matches the packaged version; nothing was changed.",
        )

    try:
        installed = install_seed(seed.name, registry=registry, scope=target, overwrite=True)
    except NameTakenError:  # pragma: no cover - guarded above, kept for safety
        return _error(
            tool_call_id,
            "agent",
            _name_taken_message(seed.name, installing=True, context=context),
        )
    if installed is None:
        return _error(tool_call_id, "agent", f"could not reset role {seed.name!r}")
    profile, _ = installed
    shown_name = identifier_text(context, repr(profile.name))

    if previous is None:
        # Reset on a starter that was never installed is not an error: the end
        # state the caller asked for (registry holds the packaged text) is the
        # one they got. Saying which of the two happened keeps the report true.
        from local_operator.profile_scope import scope_words

        body = (
            f"role {shown_name} was not installed; installed the packaged "
            f"version in {scope_words(target)}. launch with task(agent={shown_name})."
        )
        return _text(tool_call_id, "agent", body)
    # Echo EVERY field that was replaced, not just the prose. The restore is
    # only "recoverable by copy-paste" for what it prints, and a role someone
    # had deliberately NARROWED to `read` used to lose that restriction with no
    # record at all — while the closing line pointed them at op='update' for the
    # instructions, the one thing that HAD been echoed. Now that non-prose
    # divergence actually reaches the overwrite, silence here would start
    # discarding tool restrictions the old short-circuit happened to leave
    # alone, so the report has to widen with the fix.
    from local_operator.profile_scope import scope_words

    body = f"reset role {shown_name} to the packaged version in {scope_words(target)} ("
    body += ", ".join(diverged) + " replaced).\n"
    if "instructions" in diverged:
        body += f"\nyour instructions were:\n{(previous.instructions or '(none)').strip()}\n"
    for field, mine, _packaged in _field_rows(previous, seed):
        if field in diverged:
            body += f"\nyour {field}: {mine}"
    body += (
        f"\n\nlaunch with task(agent={shown_name}), or op='update' "
        f"name={shown_name} to put your own settings back."
    )
    text, spill = spill_truncate(body, "agent", context)
    return _text(tool_call_id, "agent", text, details=spill or None)


async def _op_sync(
    context: ToolContext | None, tool_call_id: str, name: str | None, resolve: str | None
) -> ToolResult:
    """Pull the latest for installed starters and hub-pulled agents.

    Read-tier and refusal-first, like its siblings: the seed arm applies only
    rows the install fingerprint proves were not edited (a local edit refuses
    without ``force``), and the hub arm applies the same policy on its own
    recorded baseline — so an agent can never silently overwrite a role a
    person wrote in.

    The hub arm needs a Radient credential and network access; without either
    it degrades to ``unavailable`` per row while the local seed updates still
    run (design §9.2). The seed arm is no longer boot-idle as of #2060: the
    startup seam classifies every launch (``agent_profiles
    .startup_seed_update_pass``) and auto-applies the rows the revision ledger
    proves unedited, so a clean starter can move without anyone typing
    ``sync`` — but an EDITED starter is only ever changed by an explicit call,
    and never by this tool (it cannot force).
    """

    side = (resolve or "").strip().lower()
    if side not in ("", "local", "remote"):
        return _error(
            tool_call_id,
            "agent",
            f"resolve must be 'local' or 'remote' (got {resolve!r}); "
            "leave it out to let conflicts wait for the user.",
        )
    registry = _registry(context)
    if registry is None:
        return _error(
            tool_call_id, "agent", "no agent registry attached to this session; cannot sync."
        )
    from local_operator.agent_sync import SyncReport
    from local_operator.hub_sync import service as svc
    from local_operator.hub_sync.report import render_report

    names = [name] if name and name.strip() else None
    config_dir = getattr(registry, "config_dir", None)

    # THE ACCOUNT ARM IS A WRITE (agent review round 1, R-B1). Syncing installed
    # starters rewrites the rows the install fingerprint proves unedited, and on
    # a composite the seed arm reaches BOTH stores: session rows are this
    # conversation's own, account rows are shared state. Classify first (the
    # ``apply=False`` mode writes nothing), and require the host's consent when
    # any row that WOULD be rewritten lives in the account. The hub arm is
    # account-only, so it runs only under that same consent.
    from local_operator.agent_profiles import sync_installed_seeds
    from local_operator.profile_scope import (
        durable_write_decision,
        durable_write_refusal,
        row_scope,
    )

    def _global_updates() -> list[str]:
        """Account rows the apply would rewrite, classified PER ROW.

        The dry verdicts are keyed by seed NAME, and on a composite
        ``get_agent_by_name`` resolves the session row first — so a session row
        shadowing an account row of the same seed made an account rewrite look
        conversation-local (review round 2, MAJOR). Walk the actual rows the
        apply will touch (``is_role`` + a seed origin), classify EACH, and gate
        on any row that lives in the account.
        """
        from local_operator.agent_profiles import is_role, seed_origin

        dry = sync_installed_seeds(registry, names=names, force=False, apply=False)
        outdated = {
            str(verdict.name).strip().lower()
            for verdict in dry
            if verdict.verdict == "outdated-clean"
        }
        found: list[str] = []
        for row in registry.list_agents():
            if not is_role(row):
                continue
            origin = seed_origin(row)
            if origin is None or str(origin).strip().lower() not in outdated:
                continue
            if row_scope(registry, row) == "global":
                found.append(str(getattr(row, "name", "") or origin))
        return found

    global_updates = await asyncio.to_thread(_global_updates)
    authorized_by: str | None = None
    # The HUB arm is account-only and cannot be classified before it runs (it
    # reads the marketplace), so its availability also needs consent: with a
    # config dir present it would write account rows. The refusal is OUTRIGHT
    # only when a seed update would rewrite an account row; otherwise an
    # unconsented run proceeds with the session arm and SKIPS the hub arm.
    # A host with NO conversation store keeps pre-S2 behaviour here too: its
    # sync wrote account rows before this slice, and there is no session store
    # for the gate to protect.
    scoped_host = getattr(registry, "session_registry", None) is not None
    needs_consent = scoped_host and (bool(global_updates) or config_dir is not None)
    if needs_consent and context is not None:
        intent = DurableWriteIntent(
            kind="agent",
            operation="sync",
            name=", ".join(global_updates) or (name or "installed starters"),
        )
        authorized_by, reason = await durable_write_decision(context, intent)
        if authorized_by is None and global_updates:
            return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))

    def run() -> str:
        # The registry and the hub both do blocking I/O; this whole body runs off
        # the loop so a slow marketplace listing cannot stall the session.
        seed = SyncReport(entries=tuple(sync_installed_seeds(registry, names=names, force=False)))
        if config_dir is None:
            return seed.render()
        if needs_consent and authorized_by is None:
            # NO CONSENT => NO ACCOUNT ARM. The hub rows are account rows by
            # definition; skipping them (and saying so) is the only honest
            # outcome, and it keeps the tool's promise that a session can never
            # write the account on its own. A host with NO conversation store
            # (``needs_consent`` False) keeps pre-S2 behaviour and runs the arm.
            return seed.render() + (
                # No CLI command for the user (the people this reaches are
                # often non-technical): org_pull files the consent ask itself.
                "\n\nHub updates were not applied: they change items saved in the "
                "user's account, which needs their confirmation. Use op='org_pull' "
                "to update them; it asks the user when needed."
            )
        from local_operator.config import ConfigManager

        # ``resolve`` is the model's ONLY conflict lever, and it maps to ``prefer`` --
        # never to ``replace``. An agent must not be able to discard the user's copy;
        # that stays a CLI/UI decision (design B5.4).
        try:
            ctx = svc.sync_context(ConfigManager(config_dir))
        except Exception:  # noqa: BLE001 - hub arm only; local updates still run
            logger.warning("hub credential resolution failed; syncing local starters only")
            return seed.render()
        ctx.agent_registry = registry
        try:
            hub = svc.apply_items(
                ctx,
                kind="agent",
                names=names,
                prefer="local" if side == "local" else "remote" if side == "remote" else "none",
            )
        except svc.HubBusy as busy:
            # Another process is mid-update: report it beside the local starters
            # rather than failing the whole sync.
            return seed.render() + f"\n\nHub updates not run: {busy}"
        hub_names = {r.name.lower() for r in hub.reports}
        seed_only = SyncReport(
            entries=tuple(
                v
                for v in seed.entries
                if not (v.verdict == "not-installed" and v.name.lower() in hub_names)
            )
        )
        parts = [seed_only.render()] if seed_only.entries else []
        if hub.reports:
            parts.append(render_report(hub, style="tool"))
        if names and not parts:
            return seed.render()
        return "\n".join(parts) if parts else seed.render()

    rendered = await asyncio.to_thread(run)
    if "differs from the packaged starter" in rendered:
        # The seed arm's refusal sentence is shared with the CLI (where the
        # remedy it names is ``lop agents sync --name X --replace --yes``). A
        # model has no force (it must never be able to discard a user's
        # edits), so point it at the explicit, echoing path instead.
        rendered += (
            "\n\nThis tool cannot overwrite an edited starter. To take the packaged text, "
            "ask the user, then use op='reset' name=<role> (it prints what it replaced)."
        )
    text, spill = spill_truncate(rendered, "agent", context)
    return _text(tool_call_id, "agent", text, details=spill or None)


def write_profile(
    registry: Any,
    params: AgentParams,
    *,
    creating: bool,
    scope: "Scope",
    authorized_by: str | None = None,
    expected_definition_revision: str | None = None,
    context: ToolContext | None = None,
    consent_checked: bool = False,
    before_write: Callable[[], None] | None = None,
    after_write: Callable[[], None] | None = None,
    user_prose_editor: Literal["desktop", "tui"] | None = None,
) -> tuple[str, str, str]:
    """Keep CAS, metadata, instructions and backup within one authored edit.

    The raw registry writers share this cross-process boundary. Journaling and
    rollback prevent a prompt-write fault from silently leaving new metadata
    beside old instructions; no provider/approval kind is enabled by this API.
    """
    from local_operator.definition_transaction import (
        agent_image,
        atomic_edit,
        definition_lock,
        restore_agent_image,
    )
    from local_operator.profile_scope import _ScopedAgentWrites, row_scope, scope_store

    if registry is None:
        raise ValueError("no agent registry attached to this session; cannot save roles.")
    with definition_lock(Path(registry.config_dir)):
        # Composite reads can be interval-cached. Refresh both owners before
        # choosing the row/store and before CAS or a backup callback runs.
        for store in (
            getattr(registry, "global_registry", registry),
            getattr(registry, "session_registry", None),
        ):
            if store is not None:
                store._refresh_agents_metadata()
        name = str(params.name or "").strip()
        existing = registry.get_agent_by_name(name)
        if expected_definition_revision is not None:
            from local_operator.hub_sync.definition import definition_revision

            if existing is None or expected_definition_revision != definition_revision(
                "agent", str(existing.id), registry.definition_revision_fields(str(existing.id))
            ):
                raise DefinitionRevisionMismatch("the definition changed since it was read")
        target = row_scope(registry, existing) if existing is not None else scope
        adapter = scope_store(registry, target)
        # Only the known composite adapter is unwrapped: a similarly named
        # attribute on an arbitrary SDK registry is not a definition owner.
        store = adapter._store if isinstance(adapter, _ScopedAgentWrites) else adapter
        # THE CHANGE'S OWN IDENTITY names the journal, so a retry of THIS save
        # cannot become a second write and a dead attempt cannot be replayed as
        # a fresh grant. It is derived from the host's authorization string,
        # which is per-grant and never anything a model can choose.
        # HTTP editors/session-local writes have no tool grant; independent
        # edits must not all collide on the empty string. A real tool grant is
        # also bound to the exact proposal and base, not just a name mention.
        save_identity = (
            hashlib.sha256(
                (
                    f"save|{authorized_by}|{name}|{target}|{expected_definition_revision}|"
                    + params.model_dump_json(exclude_unset=True)
                ).encode("utf-8")
            ).hexdigest()[:32]
            if authorized_by
            else None
        )
        transaction_id = "save-" + save_identity if save_identity else None
        completed_binding = None
        prose_only = False
        if (
            user_prose_editor is not None
            and not creating
            and target == "global"
            and existing is not None
            and context is None
            and authorized_by is None
            and params.model_fields_set <= {"op", "name", "description", "instructions"}
            and (
                user_prose_editor == "desktop"
                or (expected_definition_revision is not None and is_role(existing))
            )
        ):
            from uuid import uuid4

            from local_operator.profile_proposals import user_editor_prose_binding

            # Preserve pre-prose Desktop journals; TUI is a separate writer.
            family = "desktop-instructions" if user_prose_editor == "desktop" else "tui-prose"
            transaction_id = family + "-" + uuid4().hex
            completed_binding = partial(user_editor_prose_binding, actor=user_prose_editor)
            prose_only = True
        elif (
            not creating
            and target == "global"
            and existing is not None
            and is_role(existing)
            and expected_definition_revision is not None
            and before_write is not None
            and context is not None
            and context.session_dir
        ):
            from local_operator.profile_proposals import (
                account_prose_actor,
                account_prose_binding,
            )

            # This is the host-authorized account CAS path, not the model's
            # requested scope or a user-supplied annotation. Receipt eligibility
            # is decided separately on the actual before/after canonical images.
            actor = account_prose_actor(authorized_by, Path(context.session_dir).name)
            if actor is not None:
                # Use the same narrow write path as Desktop. Otherwise a
                # wording-only save can normalize a legacy role's categories
                # and lose its own proof of being a pure prose revision.
                prose_only = all(
                    getattr(params, field) is None
                    for field, _ in _SAVE_FIELDS
                    if field not in {"description", "instructions"}
                )
                if prose_only:
                    completed_binding = partial(account_prose_binding, actor=actor)
        with atomic_edit(
            Path(store.config_dir),
            owner=store,
            read=lambda: agent_image(store, name),
            restore=lambda image: restore_agent_image(store, name, image),
            backup=(lambda image: before_write()) if before_write is not None else None,
            transaction_id=transaction_id,
            completed_binding=completed_binding,
        ):
            result = _write_profile_locked(
                registry,
                params,
                creating=creating,
                scope=scope,
                authorized_by=authorized_by,
                expected_definition_revision=expected_definition_revision,
                context=context,
                consent_checked=consent_checked,
                prose_only=prose_only,
            )
            if after_write is not None:
                after_write()
            return result


def _write_profile_locked(
    registry: Any,
    params: AgentParams,
    *,
    creating: bool,
    scope: "Scope",
    authorized_by: str | None = None,
    expected_definition_revision: str | None = None,
    context: ToolContext | None = None,
    consent_checked: bool = False,
    preview: Callable[[dict[str, Any]], None] | None = None,
    prose_only: bool = False,
) -> tuple[str, str, str]:
    """Shared tool/HTTP mutation; preserve omitted policy fields and provenance.

    ``expected_definition_revision`` is the optional definition-CAS token an
    editor round-trips. It is enforced by ``AgentRegistry.update_agent``'s
    precondition under that registry's definition lock, so the check judges the
    row the write actually replaces rather than a snapshot taken earlier.
    Returning structured identity keeps transport adapters out of tool prose.
    The registry remains the only storage authority.

    ``scope`` is REQUIRED, and never defaulted inside here: a tool create lands
    where its caller chose (the tool's default is ``session``) while every user
    adapter — the desktop route, the TUI form — passes ``global`` because the
    user IS the actor. An update follows the row's OWNER (S1 dispatches by id),
    so editing a conversation row can never rewrite the account's row of that
    name.

    ``authorized_by`` is the host consent seam's AUDIT origin, not authority.
    ``consent_checked`` is the tool layer saying it has ALREADY run the decision
    for this write: either it holds an origin, or the host has no conversation
    store and this global create is its pre-S2 behaviour. Every user adapter
    leaves it False and passes no context, so the re-check below only ever fires
    for a caller that skipped the ask.
    The async ask happens in the tool layer (this function is sync and runs in a
    worker); this is where the rule is ENFORCED, because it is the one place the
    target's owner is known under the write lock. A tool-issued write (any call
    with a ``context``) that would land in the account store without an origin is
    refused: create is refused by ``scope='session'`` shadowing instead, and an
    update/reset/delete of an account row needs the user's answer.
    """
    from local_operator.profile_scope import (
        durable_write_refusal,
        row_scope,
        scope_store,
    )

    if scope not in ("session", "global"):
        raise ValueError(f"unknown scope {scope!r}; use 'session' or 'global'.")
    from local_operator.agents import (
        HUB_ORIGIN_PREFIX,
        HUB_SHA256_PREFIX,
        AgentEditFields,
    )

    if registry is None:
        raise ValueError("no agent registry attached to this session; cannot save roles.")
    name = (params.name or "").strip()
    if not name or (creating and any(char.isspace() or char in "/\\" for char in name)):
        raise ValueError("Profile names cannot contain spaces or path separators")
    try:
        existing = registry.get_agent_by_name(name)
    except Exception:  # noqa: BLE001
        existing = None

    # Kind is chosen at CREATE and then frozen. An update that names the other
    # kind is refused rather than converting the row: an ordinary specialist
    # silently acquiring a role's tags (or a role losing them) is a surprising
    # way to lose an agent, which is the fail-open hijack the role tag exists
    # to stop.
    if creating:
        kind = params.kind or "role"
        if existing is not None:
            if kind == "role" and not is_role(existing):
                raise ValueError(_name_taken_message(name, context=context))
            raise ValueError(
                f"{'role' if is_role(existing) else 'agent'} "
                f"{identifier_text(context, repr(name))} already "
                "exists; use op='update' to change it."
            )
    else:
        if existing is None:
            raise ValueError(
                f"no registered profile named {identifier_text(context, repr(name))} " "to update."
            )
        if is_role(existing):
            kind = "role"
            if params.kind == "specialist":
                raise ValueError(
                    f"{identifier_text(context, repr(name))} is a role; do not pass "
                    "kind='specialist' to update it."
                )
        elif is_specialist(existing):
            kind = "specialist"
            if params.kind == "role":
                raise ValueError(_name_taken_message(name, context=context))
        else:
            # An ordinary conversational agent is neither a role nor a
            # specialist we authored. Converting it is the fail-open hijack
            # the role tag exists to stop.
            raise ValueError(_name_taken_message(name, context=context))

    # A SPECIALIST ROW CARRIES NO ROLE FIELDS, and until now the tool accepted
    # them anyway: ``tools``/``effort``/``delegate`` were merged and built into
    # the profile below, then dropped at the ``seed_tags`` gate
    # (``tags = list(seed_tags(profile)) if kind == "role" else []``) while the
    # receipt reported a successful write — so an operator pinning tiers across
    # a roster believed the pins existed (#2509). Refusing is the only honest
    # answer while nothing can read them: ``resolve_profile`` honours an
    # ``effort:`` tag only for a role, so a specialist has no reader for any of
    # the three. No surface is named as their home: a per-team override on a
    # roster is a follow-up, and pointing at one today would send the caller to
    # a field ``TeamMember`` does not have.
    #
    # ONLY A FIELD THAT ASKS FOR SOMETHING IS REFUSED, which is what keeps an
    # ordinary specialist save working. The desktop editor sends these keys only
    # when the operator changed the control, but the values it starts them at
    # are legal payloads a caller may still send: ``tools: []`` is the wire's
    # "every tool" and a specialist's surface is unrestricted anyway,
    # ``'inherit'`` is the no-pin sentinel, and ``delegate: false`` asks for the
    # state a specialist is already in. Each is a no-op, not a request to store
    # a role field, so each is accepted.
    #
    # EACH REFUSED FIELD CARRIES ITS OWN REASON. The launch-only-honours-a-role's-
    # pin clause is true of ``effort`` alone; a non-empty allowlist and a
    # ``delegate: true`` have their own honest explanation, and one clause
    # borrowed from the tier machinery described neither of them.
    if kind != "role":
        # The sentinel is not a pin: 'inherit' is how a caller says "no tier",
        # and it takes the same no-op path as an omitted field (above).
        asked_effort = params.effort is not None and params.effort != INHERIT_EFFORT
        asked_for = [
            f"{field!r} ({reason})"
            for field, reason, requested in (
                ("effort", "a launch honours only a role's tier pin", asked_effort),
                ("tools", "a specialist's tool surface is unrestricted", bool(params.tools)),
                ("delegate", "a specialist cannot delegate", params.delegate is True),
            )
            if requested
        ]
        if asked_for:
            listed = asked_for[0]
            if len(asked_for) > 1:
                listed = ", ".join(asked_for[:-1]) + " and " + asked_for[-1]
            raise ValueError(
                f"specialists carry no role fields: {listed} cannot be set on one. "
                "Update a role instead, or drop the field."
            )

    instructions = (params.instructions or "").strip()
    if creating and not instructions:
        raise ValueError("create needs 'instructions' — the profile's guidance.")
    if len(instructions) > MAX_INSTRUCTIONS_CHARS:
        raise ValueError(
            f"instructions exceed {MAX_INSTRUCTIONS_CHARS} chars; they ride in front of every "
            "run of this profile, so they must stay short."
        )

    from local_operator.model.suggestion import (
        CLEAR_ROLE_SUGGESTION,
        ROLE_SUGGESTION_FIELDS,
    )

    # Routing fields are independent of the profile's tier and startup model.
    # Omission (including null) is a patch no-op; the explicit sentinel clears.
    suggestion_patch = {
        field: "" if value == CLEAR_ROLE_SUGGESTION else value
        for field in ROLE_SUGGESTION_FIELDS
        if (value := getattr(params, field)) is not None
    }

    # An UPDATE merges onto the stored profile; only a CREATE starts from
    # nothing. Rebuilding the tags from this call's params alone silently
    # stripped whatever it did not mention — so refining a reviewer's wording
    # (the very operation this tool advertises) dropped its `tools:` allowlist
    # and handed the role the full write inventory, failing OPEN and reporting
    # success. An omitted field means "leave it alone", never "clear it";
    # clearing is done by naming the field with an empty value.
    current = profile_from_agent(registry, existing) if existing is not None else None

    if params.tools is not None:
        tools = tuple(params.tools) or None
    else:
        tools = current.tools if current is not None else None

    if params.effort == INHERIT_EFFORT:
        # The inherit pin is ABSOLUTE, and ``inherit`` is the same value that
        # clears an ordinary tier — so on a row carrying the sentinel this
        # call would delete the pin and hand the role back to every layer it
        # exists to outrank (launch tier, explicit model pick, roster slot).
        # Startup seed reconciliation restores the packaged pin at the next
        # launch, which is exactly what makes the hole quiet: after any OTHER
        # edit the row classifies up-to-date and the pin stays gone for the
        # rest of the running process, so a role can be un-pinned and used
        # before anything notices. Refused rather than silently ignored, since
        # a no-op receipt would read as "pin cleared". The operator keeps a way
        # out — an explicit tier REPLACES the sentinel — so the refusal names
        # that path instead of the ``inherit`` spelling it rejects.
        if current is not None and is_inherit_tier_sentinel(current.effort):
            raise ValueError(
                f"role {name!r} pins the launching session's model "
                "(effort: default), and that pin is absolute: it outranks a launch "
                "tier, an explicit model pick and a roster slot. 'inherit' cannot "
                "clear it, because clearing would leave the role on whichever tier "
                "the next caller asked for. Set an explicit tier to replace the pin."
            )
        effort = None
    elif params.effort is not None:
        effort = params.effort
    else:
        # Omission and JSON null both mean "leave unchanged"; only the explicit
        # sentinel may remove a stored pin, so a model cannot clear configuration
        # merely by filling an optional nullable field with its default.
        effort = current.effort if current is not None else None

    if params.delegate is not None:
        may_delegate = params.delegate
    else:
        may_delegate = current.may_delegate if current is not None else False

    # The class merges the same way (an omitted field never clears): R37's
    # creation default is reactive because ABSENT means reactive everywhere
    # downstream, and an explicit ``proactive`` is the only way to get the
    # proactive surface — a deliberate act, guided by the field description.
    if params.action_class is not None:
        action_class = str(params.action_class).strip().lower()
    else:
        action_class = current.action_class if current is not None else "reactive"

    description = (params.description or "").strip()
    if not description and current is not None:
        description = current.description

    profile = AgentProfile(
        name=name,
        description=description,
        when_to_use=description,
        instructions=instructions,
        tools=tools,
        effort=effort,
        saver=(
            None
            if params.saver == "inherit"
            else (
                params.saver == "on"
                if params.saver is not None
                else current.saver if current is not None else None
            )
        ),
        # Settable, and preserved when not set, for the same reason as the
        # allowlist: a role that coordinates must not stop coordinating
        # because someone fixed a typo in its guidance — but a role authored
        # here must also be ABLE to coordinate, which previously required
        # hand-editing the tags.
        may_delegate=may_delegate,
        action_class=action_class,
    )
    tags = list(seed_tags(profile)) if kind == "role" else []
    # SPECIALISTS have no seed_tags (their rows carry no role fields), but the
    # class is a platform mechanism for any agent — so encode/decode it here
    # too, preserving an existing class when this call did not name one. The
    # class itself is written explicitly for BOTH values (``class:reactive``
    # included), so an edit can never strip a deliberate switch back into the
    # "never classified" state a pre-class install is in — a role gets that from
    # ``seed_tags``, and this branch is what gives it to a specialist row.
    if kind != "role":
        from local_operator.action_class import with_class_tag

        tags = list(with_class_tag(tags, action_class))
    # PRESERVE provenance across an edit. `seed_tags` encodes the profile's own
    # fields and knows nothing about where the row came from, so rebuilding from
    # it alone silently un-marks an installed role the moment anyone edits it —
    # which would make `reset` refuse to restore exactly the roles it exists for
    # (an edited install is its entire motivating case). An edit changes what a
    # role SAYS, never where it came from.
    if kind == "role" and existing is not None:
        origin = seed_origin(existing)
        if origin:
            tags.append(f"{SEED_ORIGIN_PREFIX}{origin}")
        # The sync baseline rides along for the same reason, and the failure
        # without it is concrete: `seed_sha256:`/`hub_sha256:` is the fingerprint
        # `sync` compares against, so a tool-side edit that dropped it would make
        # an UNMOVED starter read as "differs from the packaged starter"
        # (divergence plus no install record) instead of "no update to pull". Copying it is
        # exactly as truthful as `seed:` is: it records what was installed, not
        # what the row now says, and the comparison is what detects the edit.
        for marker_prefix in (
            SEED_VERSION_PREFIX,
            SEED_SHA256_PREFIX,
            HUB_ORIGIN_PREFIX,
            HUB_SHA256_PREFIX,
        ):
            for tag in existing.tags or []:
                text = str(tag).strip()
                if text.lower().startswith(marker_prefix):
                    tags.append(text)
                    break
    # Wording edits must not reorder or normalize unrelated policy tags.
    if existing is not None and all(
        getattr(params, field) is None
        for field in ("tools", "effort", "delegate", "action_class", "saver")
    ):
        tags = list(existing.tags or [])
    categories = ["role"] if kind == "role" else ["specialist"]

    # Every field is spelled out (``AgentEditFields`` is validated in strict
    # mode, and every other caller in the tree does the same): a profile inherits
    # the session's model and sampling settings rather than pinning any.
    def _fields(**overrides: Any) -> AgentEditFields:
        base: dict[str, Any] = dict(
            name=None,
            label=None,
            description=None,
            tags=None,
            categories=None,
            security_prompt=None,
            hosting=None,
            model=None,
            last_message=None,
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=None,
        )
        base.update(overrides)
        return AgentEditFields(**base)

    def _definition_precondition(
        expected: str,
    ) -> Any:
        """A precondition that refuses a stale editor token under the lock."""
        from local_operator.hub_sync.definition import (
            DefinitionRevisionMismatch,
            definition_revision,
        )

        def check(current: Any) -> None:
            if expected != definition_revision(
                "agent", str(current.id), registry.definition_revision_fields(str(current.id))
            ):
                raise DefinitionRevisionMismatch("the definition changed since it was read")

        return check

    # WHERE THIS WRITE LANDS. A create goes where the caller asked; an update
    # goes to the row's owner. The export layer and the TUI both rely on this
    # being the same answer the composite's update uses.
    target: Scope = row_scope(registry, existing) if existing is not None else scope
    if (
        context is not None
        and not authorized_by
        and (suggestion_patch or (target == "global" and not consent_checked))
    ):
        # THE TOOL-ISSUED ACCOUNT WRITE. Applies to update AND create: a create
        # only lands global when the caller passed scope='global', which the
        # tool layer has already asked the user about; an update lands global
        # because the row is the user's. Normal session writes need no consent;
        # a provider preference requires an explicit decision in either scope.
        intent = DurableWriteIntent(
            kind="agent",
            operation="update" if existing is not None else "create",
            name=name,
            operator_only=bool(suggestion_patch),
            scope=target,
        )
        raise ValueError(durable_write_refusal(intent))

    if preview is not None:
        from local_operator.display_labels import default_label, normalize_label

        preview(
            {
                "id": str(existing.id) if existing is not None else "pending",
                "name": name,
                "label": (
                    (normalize_label(params.label) or default_label(name))
                    if params.label is not None
                    else (str(existing.label) if existing is not None else default_label(name))
                ),
                "description": profile.description,
                "tags": tags,
                "categories": categories,
                "model": existing.model if existing is not None else "",
                **{
                    key: suggestion_patch.get(key, getattr(existing, key, ""))
                    for key in ROLE_SUGGESTION_FIELDS
                },
                "instructions": instructions
                or (registry.get_agent_system_prompt(existing.id) if existing is not None else ""),
            }
        )
        return name, kind, action_class

    if existing is None:
        agent = scope_store(registry, scope).create_agent(
            _fields(
                name=name,
                description=profile.description,
                tags=tags,
                categories=categories,
                # An omitted label (None) means "derive" on the create path
                # ("" is the reset spelling); a provided one is validated by
                # ``create_agent`` against the shared rule.
                label=params.label,
                **suggestion_patch,
            )
        )
    elif prose_only:
        # The authorized edit named only prose. In particular,
        # don't normalize a legacy role's categories or rebuild its tags as a
        # side effect. CAS was already checked under the enclosing lock.
        agent = existing
        if description != agent.description:
            registry.update_agent(agent.id, _fields(description=description))
    else:
        agent = existing
        # An update carries only what changed: passing a None description here
        # would blank the routing text a previous create had set.
        overrides: dict[str, Any] = {
            "tags": tags,
            "categories": categories,
            "label": params.label,
            **suggestion_patch,
        }
        if profile.description:
            overrides["description"] = profile.description
        registry.update_agent(
            agent.id,
            _fields(**overrides),
            precondition=(
                None
                if expected_definition_revision is None
                else _definition_precondition(expected_definition_revision)
            ),
        )
    if instructions:
        registry.set_agent_system_prompt(agent.id, instructions)
    return name, kind, action_class


#: The fields an account save can change, in the tool's own vocabulary, and the
#: definition-revision key each one is read back from (``None``: not a
#: definition field, so the diff can only say it was set).
_SAVE_FIELDS: tuple[tuple[str, str | None], ...] = (
    ("label", "label"),
    ("description", "description"),
    ("instructions", "instructions"),
    ("effort", "effort"),
    ("suggested_model", "suggested_model"),
    ("suggested_effort", "suggested_effort"),
    ("tools", "tools"),
    ("delegate", "delegate"),
    ("action_class", "action_class"),
    ("saver", "saver"),
)


@dataclass
class _AccountSave:
    """What one tool-issued ACCOUNT save proposes, computed before consent.

    The same value feeds the approval card (``DurableWriteIntent.changes`` /
    ``summary``), the CAS-bound write (``base_revision``) and the receipt, so
    what the person approved, what is written and what is reported cannot
    drift apart.
    """

    agent_id: str | None
    changes: tuple[str, ...]
    summary: str
    base_revision: str | None
    before: dict[str, Any]
    backup_id: str | None = None
    backup_payload: dict[str, Any] | None = None
    after_image: dict[str, Any] | None = None
    post_revision: str | None = None
    routing_summary: tuple[str, ...] = ()

    @property
    def full_summary(self) -> str:
        return "\n".join(part for part in (*self.routing_summary, self.summary) if part)


#: How an agent should put a filed proposal to the user. WHY: an agent once
#: pasted a whole proposed team brief into ``ask``; the card then filled the
#: conversation and hid its own options. The diff is reviewed in Agents.
PROPOSAL_ASK_GUIDANCE = (
    "Keep any summary to 1-3 lines (what changes, which profile, lines added/removed) "
    "plus {pid}; never paste the full instructions — review diffs in Agents or the card. "
    "Never use the ask tool for proposal consent. Point to Agents → Waiting for your "
    "approval (Approve all / Deny all syncs chat automatically, no chat reply needed) "
    "or call profile_proposal op=apply ids=[...] once for one review card."
)


def _not_restored_note(fields: list[str]) -> str:
    """The sentence naming what a revert leaves alone, or ``""``."""
    from local_operator.profile_scope import profile_field_label

    if not fields:
        return ""
    names = ", ".join(profile_field_label(field) for field in fields)
    keeps = "it keeps its current value" if len(fields) == 1 else "they keep their current values"
    return f" Not restored: {names}; {keeps}."


def _proposed_profile_receipt(
    tool_call_id: str, tool_name: str, proposed: Any, *, note: str = ""
) -> ToolResult:
    """The receipt for a write the host filed as a proposal instead of applying.

    TOKEN-LEAN AND POINTS AT AGENTS, NEVER MESH: the person reviews proposals in
    the desktop Agents section (Agents → <name>), or says yes in the
    conversation and the agent applies it with ``profile_proposal``. The text
    offers only the routes the filing host supports. A workstream can file
    for review, but cannot apply a proposal in the conversation.
    """
    from local_operator.profile_scope import profile_diff_summary

    fields = ", ".join(proposed.changes) or "no fields"
    pid = proposed.proposal_id
    state = getattr(proposed, "state", "pending")
    if state == "pending":
        text = (
            f"Proposed {proposed.profile_kind} {proposed.profile_name!r} change ({fields}) as "
            f"{pid}; nothing changed yet. Tell the user to review it in Agents → "
            f"{proposed.profile_name}"
        )
        if getattr(proposed, "review_only", False):
            text += "."
        else:
            text += (
                " (Approve all / Deny all there syncs chat automatically, no chat reply needed), "
                f"or call profile_proposal op=apply ids=[{pid}] once for one batched review card. "
                "Never use the ask tool to ask permission for profile proposals."
            )
        # Dismissing a draft never writes a profile, so the filer can always
        # take it back itself (e.g. the user declines in chat) instead of
        # sending the owner to Agents to click Reject.
        text += (
            " You can withdraw it yourself without owner approval (profile unchanged): "
            f"profile_proposal op=withdraw id={pid}."
        )
    else:
        # An identical idea that was already decided (or lapsed) is reported
        # as such: it is never revived, and claiming "proposed" would send the
        # user to an Agents entry that is not pending.
        text = (
            f"This exact {proposed.profile_kind} {proposed.profile_name!r} change ({fields}) "
            f"was already proposed as {pid} and is {state}; nothing changed and it was not "
            "re-opened. Ask the user before proposing it again with different content."
        )
    if getattr(proposed, "summary", ()):
        text += "\n" + "\n".join(proposed.summary)
    elif proposed.diff:
        text += "\n" + profile_diff_summary("\n".join(proposed.diff))
    if note:
        text += "\n" + note.strip()
    if state == "pending" and not getattr(proposed, "review_only", False):
        # Producer-side summary guidance for a card in chat (never on a
        # review-only draft a workstream cannot apply itself).
        text += f"\n{PROPOSAL_ASK_GUIDANCE.format(pid=pid)}"
    return _text(
        tool_call_id,
        tool_name,
        text,
        details={
            "status": "proposed" if state == "pending" else state,
            "proposal_id": pid,
            "profile_kind": proposed.profile_kind,
            "profile_name": proposed.profile_name,
            "scope": "global",
            "fields": list(proposed.changes),
            "diff": list(proposed.diff),
        },
    )


#: Old name, kept so an out-of-tree import keeps resolving for one release.
_queued_profile_receipt = _proposed_profile_receipt


def _agent_proposal(
    registry: Any, params: AgentParams, creating: bool, scope: Any
) -> dict[str, Any]:
    import uuid

    from local_operator.profile_approval import AgentImage

    before_row = registry.get_agent_by_name(str(params.name))
    before = None
    if before_row is not None:
        raw = before_row.model_dump(mode="json")
        before = {key: raw[key] for key in AgentImage.model_fields if key != "instructions"}
        before["instructions"] = registry.get_agent_system_prompt(before_row.id)
    images = []
    _write_profile_locked(registry, params, creating=creating, scope=scope, preview=images.append)
    after = images[0]
    if before is None:
        after["id"] = str(uuid.uuid4())
    return {
        "profile_kind": "agent",
        "operation": "create" if creating else "update",
        "target_id": after["id"],
        "name": after["name"],
        "before": AgentImage.model_validate(before).model_dump(mode="json") if before else None,
        "after": AgentImage.model_validate(after).model_dump(mode="json"),
    }


def _routing_change_line(field: str, before: Any, after: Any) -> str:
    from local_operator.model.suggestion import (
        CLEAR_ROLE_SUGGESTION,
        role_suggestion_label,
    )

    def display(value: Any) -> str:
        if not value or value == CLEAR_ROLE_SUGGESTION:
            return "(unset)"
        # Typed edits are bounded already, but the before side came from disk.
        if field == "suggested_model":
            return role_suggestion_label(str(value))
        from local_operator.model.effort import TIER_EFFORTS

        return value if value in TIER_EFFORTS else "(invalid depth)"

    return f"{field}: {display(before)} -> {display(after)}"


def _plan_account_save(registry: Any, existing: Any, params: AgentParams) -> _AccountSave:
    """Diff the proposed fields against the stored row (``existing`` may be None)."""
    from local_operator.hub_sync.definition import definition_revision
    from local_operator.model.suggestion import ROLE_SUGGESTION_FIELDS

    before: dict[str, Any] = {}
    base_revision: str | None = None
    agent_id = str(existing.id) if existing is not None else None
    if existing is not None:
        before = dict(registry.definition_revision_fields(str(existing.id)))
        before["saver"] = profile_from_agent(registry, existing).saver
        base_revision = definition_revision("agent", str(existing.id), before)
    changes = tuple(field for field, _key in _SAVE_FIELDS if getattr(params, field) is not None)
    lines: list[str] = []
    routing_summary: list[str] = []
    instruction_section = ""
    for field, key in _SAVE_FIELDS:
        new = getattr(params, field)
        if new is None:
            continue
        if field in ROLE_SUGGESTION_FIELDS:
            routing_summary.append(_routing_change_line(field, before.get(field), new))
            continue
        if field == "instructions":
            from local_operator.profile_text_edits import stats_heading

            old_text = str(before.get("instructions") or "")
            rendered, _is_diff = _instruction_diff(
                old_text, str(new or ""), fromfile="before", tofile="after"
            )
            # Canonical whole-field counts in the heading, and the section is
            # appended LAST (below) so ``profile_diff_summary`` never counts
            # the body's own ``-`` bullets as removed lines.
            instruction_section = f"{stats_heading('instructions', old_text, str(new or ''))}:\n"
            instruction_section += rendered
            continue
        old = before.get(key) if key is not None else None
        # THE POLICY FIELDS ARE NAMED EXPLICITLY (operator requirement): a
        # change to the model/effort pin, the tool allowlist or the class must
        # never hide inside a generic "fields changed" line.
        label = {
            "effort": "model/effort",
            "tools": "tools",
            "action_class": "class",
        }.get(field, field)
        lines.append(f"{label}: {_format_field(old)} -> {_format_field(new)}")
    if instruction_section:
        lines.append(instruction_section)
    return _AccountSave(
        agent_id=agent_id,
        changes=changes,
        summary="\n".join(lines),
        base_revision=base_revision,
        before=before,
        routing_summary=tuple(routing_summary),
    )


def _take_backup(
    context: ToolContext | None,
    registry: Any,
    existing: Any,
    plan: _AccountSave,
    authorized_by: str | None,
) -> str | None:
    """Snapshot the row the approved save will replace; a refusal string or None.

    Read, then re-checked against the APPROVED revision: if the row moved
    between the card and here, nothing is written and the backup is not kept.
    The write itself is CAS-bound to the same revision, so a move after this
    point refuses the write instead. Mutates nothing but the backup file.
    """
    from local_operator.hub_sync.definition import definition_revision
    from local_operator.profile_scope import save_profile_backup

    agent_id = str(existing.id)
    row = registry.get_agent(agent_id)
    instructions = registry.get_agent_system_prompt(agent_id) or ""
    current = definition_revision("agent", agent_id, registry.definition_revision_fields(agent_id))
    if current != plan.base_revision:
        return (
            f"{existing.name!r} changed after this save was approved, so nothing was "
            "written. Show the user the current profile and propose the change again."
        )
    dump = getattr(row, "model_dump", None)
    payload = {
        "kind": "agent",
        "name": str(existing.name),
        "id": agent_id,
        "scope": "global",
        "row": dump(mode="json") if callable(dump) else dict(vars(row)),
        "instructions": instructions,
        "definition_fields": plan.before,
        "base_revision": plan.base_revision,
        "authorized_by": authorized_by,
    }
    session_dir = getattr(context, "session_dir", None) if context is not None else None
    backup_id = save_profile_backup(
        session_dir, payload, on_saved=lambda body: setattr(plan, "backup_payload", body)
    )
    plan.backup_id = backup_id
    return None


def _capture_saved_profile(registry: Any, plan: _AccountSave) -> None:
    """Called under the shared write lock, before a later writer can land."""
    from local_operator.hub_sync.definition import definition_revision
    from local_operator.profile_approval import snapshot

    if plan.agent_id is not None:
        plan.after_image = snapshot(Path(registry.config_dir), "agent", plan.agent_id)
        plan.post_revision = definition_revision(
            "agent", plan.agent_id, registry.definition_revision_fields(plan.agent_id)
        )


def _backups_present(context: ToolContext | None) -> bool:
    """Whether this session still has a backup folder to revert from.

    Retention collects session directories independently of the config-root
    journals a save is keyed on, so the two can legitimately disagree; the
    refusal says which one is gone rather than calling an aged-out folder a
    conflict.
    """
    from local_operator.profile_scope import PROFILE_BACKUPS_DIRNAME

    session_dir = getattr(context, "session_dir", None) if context is not None else None
    if not session_dir:
        return False
    return Path(session_dir, PROFILE_BACKUPS_DIRNAME).is_dir()


def _require_backup(context: Any, registry: Any, existing: Any, plan: Any, origin: Any) -> None:
    refusal = _take_backup(context, registry, existing, plan, origin)
    if refusal is not None:
        raise DefinitionRevisionMismatch(refusal)


def _account_save_receipt(
    context: ToolContext | None,
    registry: Any,
    name: str,
    plan: _AccountSave,
    details: dict[str, Any],
    tool_call_id: str = "",
) -> str:
    """Fill the receipt card's details and return the text's revert sentence.

    The card the operator asked for: profile, changed fields, a diff summary,
    explicit policy-field lines, the backup and the exact revert call. No UI
    button is claimed — the surfaces render ``details.revert`` as text today.
    """
    from local_operator.hub_sync.definition import definition_revision
    from local_operator.profile_scope import profile_diff_summary, update_profile_backup

    details["fields"] = list(plan.changes)
    details["diff"] = plan.full_summary.splitlines()
    revision: str | None = plan.post_revision
    try:
        row = registry.get_agent_by_name(name)
        if row is not None and revision is None:
            revision = definition_revision(
                "agent", str(row.id), registry.definition_revision_fields(str(row.id))
            )
    except Exception:  # noqa: BLE001 — the receipt is best effort after a landed save
        logger.debug("post-save revision read failed", exc_info=True)
    details["revision"] = revision
    details["backup_id"] = plan.backup_id
    if not plan.backup_id:
        return "\n" + profile_diff_summary(plan.full_summary)
    session_dir = getattr(context, "session_dir", None) if context is not None else None
    update_profile_backup(session_dir, plan.backup_id, saved_revision=revision)
    details["revert"] = {"op": "revert", "backup_id": plan.backup_id}
    register = getattr(context, "register_profile_action", None)
    if (
        register is not None
        and session_dir is not None
        and plan.backup_payload is not None
        and plan.after_image is not None
    ):
        from local_operator.definition_transaction import commitment
        from local_operator.profile_approval import AgentImage

        raw = plan.backup_payload["row"]
        inverse = {key: raw[key] for key in AgentImage.model_fields if key != "instructions"}
        inverse["instructions"] = plan.backup_payload["instructions"]
        inverse = AgentImage.model_validate(inverse).model_dump(mode="json")
        body = dict(plan.backup_payload, saved_revision=revision)
        descriptor = register(
            root=Path(registry.config_dir),
            profile_kind="agent",
            profile_name=name,
            target_id=str(raw["id"]),
            tool_call_id=tool_call_id,
            receipt_id=plan.backup_id,
            before=inverse,
            after=plan.after_image,
            backup_path=Path(session_dir) / "profile-backups" / (plan.backup_id + ".json"),
            backup_commitment=commitment(body),
        )
        details["profile_action"] = descriptor

    return (
        "\n"
        + profile_diff_summary(plan.full_summary)
        + f"\nRevert with agent(op='revert', backup_id='{plan.backup_id}')."
    )


async def _op_revert(context: ToolContext | None, tool_call_id: str, backup_id: str) -> ToolResult:
    """Restore an account row from the backup a granted save took.

    REFUSES TO CLOBBER: the row must still be at the revision recorded right
    after that save, so a later edit (by anyone, on any surface) is never
    silently undone. Goes through the same consent seam as the save — the user
    asking "revert the reviewer" is the owner-prompt path because it names the
    profile; anything else is the approval card.
    """
    from local_operator.hub_sync.definition import definition_revision
    from local_operator.profile_scope import (
        durable_write_decision,
        durable_write_refusal,
        find_profile_backup,
    )

    registry = _registry(context)
    session_dir = getattr(context, "session_dir", None) if context is not None else None
    record = find_profile_backup(session_dir, getattr(registry, "config_dir", None), backup_id)
    if registry is None or record is None or record.get("kind") != "agent":
        return _error(tool_call_id, "agent", f"no agent backup {backup_id!r} in this conversation.")
    agent_id = str(record.get("id") or "")
    name = str(record.get("name") or "")
    saved = record.get("saved_revision")
    try:
        fields = registry.definition_revision_fields(agent_id)
    except Exception:  # noqa: BLE001 — a deleted row cannot be reverted in place
        return _error(tool_call_id, "agent", f"{name!r} no longer exists; nothing to revert.")
    if str(fields.get("name") or "") != name:
        return _error(
            tool_call_id,
            "agent",
            "backup identity does not match the target agent; nothing was written.",
        )
    if not saved or definition_revision("agent", agent_id, fields) != saved:
        return _error(
            tool_call_id,
            "agent",
            f"{name!r} was edited after that save, so reverting would undo the later "
            "change too; nothing was written. Show the user the current profile instead.",
        )
    row = dict(record.get("row") or {})
    if str(row.get("id") or "") != agent_id or str(row.get("name") or "") != name:
        return _error(
            tool_call_id,
            "agent",
            "backup identity does not match the target agent; nothing was written.",
        )
    fields["saver"] = profile_from_agent(registry, registry.get_agent(agent_id)).saver
    before = dict(record.get("definition_fields") or {})
    if not before or before.get("name") != name:
        return _error(
            tool_call_id,
            "agent",
            "backup definition does not match the target agent; nothing was written.",
        )
    changes = tuple(
        key for key, _ in _SAVE_FIELDS if key in before and before[key] != fields.get(key)
    )
    from local_operator.model.suggestion import ROLE_SUGGESTION_FIELDS
    from local_operator.profile_scope import profile_field_label
    from local_operator.profile_text_edits import stats_heading

    summary_lines: list[str] = []
    routing_summary: list[str] = []
    instruction_section = ""
    for key in changes:
        if key in ROLE_SUGGESTION_FIELDS:
            routing_summary.append(_routing_change_line(key, fields.get(key), before.get(key)))
        elif key == "instructions":
            old_text, new_text = str(fields.get(key) or ""), str(before.get(key) or "")
            rendered, _ = _instruction_diff(old_text, new_text, fromfile="before", tofile="after")
            # Canonical counts, section last (see ``profile_diff_summary``).
            instruction_section = f"{stats_heading('instructions', old_text, new_text)}:\n"
            instruction_section += rendered
        else:
            summary_lines.append(
                f"{profile_field_label(key)}: {_format_field(fields.get(key))} -> "
                f"{_format_field(before.get(key))}"
            )
    from local_operator.profile_actions import agent_row_fields, restore_bound_profile
    from local_operator.profile_approval import AgentImage

    # A mirror update replaces more than the signed image carries (the provider and the
    # sampling settings). Those come back from the stored row, shown and compared like
    # every other field; one the backup does not hold is named instead of passed over.
    beyond_image = [
        key for key in record.get("replaced_fields") or () if key not in AgentImage.model_fields
    ]
    not_restored = [key for key in beyond_image if key not in row]
    fields_now = agent_row_fields(
        registry, agent_id, [key for key in beyond_image if key not in not_restored]
    )
    fields_then = {key: row[key] for key in fields_now}
    moved = tuple(key for key in fields_now if fields_now[key] != fields_then[key])
    moved_lines = [
        f"{profile_field_label(key)}: {_format_field(fields_now[key])} -> "
        f"{_format_field(fields_then[key])}"
        for key in moved
    ]
    changes += moved
    summary_lines.extend(moved_lines)
    if instruction_section:
        summary_lines.append(instruction_section)

    before_image = {
        key: registry.get_agent(agent_id).model_dump(mode="json")[key]
        for key in AgentImage.model_fields
        if key != "instructions"
    }
    before_image["instructions"] = registry.get_agent_system_prompt(agent_id)
    after_image = {key: row[key] for key in AgentImage.model_fields if key in row}
    after_image["instructions"] = str(record.get("instructions") or "")
    before_image = AgentImage.model_validate(before_image).model_dump(mode="json")
    after_image = AgentImage.model_validate(after_image).model_dump(mode="json")
    intent = DurableWriteIntent(
        kind="agent",
        operation="revert",
        name=str(fields["name"]),
        changes=changes,
        summary="\n".join(summary_lines),
        routing_summary=tuple(routing_summary),
        base_revision=str(saved),
        operator_only=any(
            before_image.get(key) != after_image.get(key) for key in ROLE_SUGGESTION_FIELDS
        ),
        proposal={
            "profile_kind": "agent",
            "operation": "revert",
            "target_id": agent_id,
            "name": name,
            "before": before_image,
            "after": after_image,
        },
        tool_call_id=tool_call_id,
    )
    authorized_by, reason = await durable_write_decision(context, intent)
    if reason == "proposed":
        # A filed proposal is the signed image alone, so it cannot carry these.
        filed = replace(
            authorized_by,
            changes=tuple(key for key in authorized_by.changes if key not in moved),
            diff=tuple(line for line in authorized_by.diff if line not in moved_lines),
        )
        return _proposed_profile_receipt(
            tool_call_id, "agent", filed, note=_not_restored_note([*moved, *not_restored])
        )
    if authorized_by is None:
        return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))

    # Both the typed receipt gesture and this already-authorized tool path use
    # the same exact inverse/CAS transaction, not a second metadata/prompt write.
    try:
        restore_bound_profile(
            Path(registry.config_dir),
            "agent",
            agent_id,
            before_image,
            after_image,
            row_fields=(fields_now, fields_then) if moved else None,
        )
    except DefinitionRevisionMismatch:
        return _error(
            tool_call_id,
            "agent",
            f"{name!r} was edited after that save; nothing was written.",
        )
    return _text(
        tool_call_id,
        "agent",
        f"reverted agent {identifier_text(context, repr(name))} in your account to its state "
        f"before backup {backup_id}.{_not_restored_note(not_restored)}",
        details={
            "name": name,
            "scope": "global",
            "authorized_by": authorized_by,
            "reverted_backup_id": backup_id,
            "fields": list(changes),
            "diff": [*routing_summary, *"\n".join(summary_lines).splitlines()],
        },
    )


#: The org-hub surface on this tool's schema: removed whole when the gate is closed.
_ORG_OPS = ("org_list", "org_pull", "org_subscribe")
_ORG_PROPERTIES = ("org", "kinds", "on_conflict", "uninstalled_only")
_ORG_ROW_CAP = 40


def _org_config_dir(context: ToolContext | None) -> Path | None:
    # Fail closed on anything that is not a path: registries vary by host (a
    # conversation-scoped composite, test doubles), and the schema build must
    # never raise over the org gate.
    registry = _registry(context)
    root = getattr(registry, "config_dir", None) if registry is not None else None
    if root is None:
        root = getattr(getattr(registry, "global_registry", None), "config_dir", None)
    return Path(root) if isinstance(root, (str, Path)) else None


def _org_eligible(config_dir: Path | None) -> bool:
    """The cached, network-free Radient Team gate; any failure reads as closed."""
    if config_dir is None:
        return False
    try:
        from local_operator.hub_org.eligibility import is_eligible

        return is_eligible(config_dir)
    except Exception:  # noqa: BLE001 - fail closed
        return False


def _org_schema(parameters: dict[str, Any], eligible: bool) -> dict[str, Any]:
    """Drop the org ops and their properties from an ineligible schema.

    Zero tokens for everyone outside Radient Team, and nothing on the wire that
    could advertise the private hub (operator constraint). Mutates and returns.
    """
    if eligible:
        return parameters
    props = parameters.get("properties") or {}
    op = props.get("op") or {}
    if isinstance(op.get("enum"), list):
        op["enum"] = [value for value in op["enum"] if value not in _ORG_OPS]
    for name in _ORG_PROPERTIES:
        props.pop(name, None)
    return parameters


async def _op_org_subscription(
    context: ToolContext | None,
    tool_call_id: str,
    root: Path,
    tenant: str,
    org_name: str,
) -> ToolResult:
    from local_operator.hub_org import eligibility as el
    from local_operator.hub_org.enrol import prompt_team_sync
    from local_operator.hub_org.team_catalogue import (
        resolve_subscription,
        subscription_is_current,
    )
    from local_operator.profile_scope import durable_write_decision

    selected = await asyncio.to_thread(resolve_subscription, root, tenant)
    if selected is None:
        return _error(
            tool_call_id,
            "agent",
            "A signed-in Radient Team member is required for this organization.",
        )
    pref, client = selected
    if await asyncio.to_thread(pref.enabled, root):
        return _text(
            tool_call_id, "agent", f"Automatic import of new teams from {org_name} is already on."
        )
    intent = DurableWriteIntent(
        kind="team",
        operation="org_subscribe",
        name=org_name,
        operator_only=True,
        plan={"tenant": tenant, "org_name": org_name, "binding": pref.binding_key()},
        tool_call_id=tool_call_id,
    )
    receipt, reason = await durable_write_decision(context, intent)
    if reason == "ask_queued":
        ask_id = str(getattr(receipt, "ask_id", "") or "")
        return _text(
            tool_call_id,
            "agent",
            "I asked the user to confirm team auto-import. End the turn; "
            "retry this exact call on the answer.",
            details={"status": "ask_queued", "ask_id": ask_id, "tenant": tenant},
        )
    if reason == "declined":
        return _text(
            tool_call_id,
            "agent",
            "The local user declined team auto-import. No subscription changed.",
            details={"status": "declined", "tenant": tenant},
        )
    if reason != "granted" or not str(receipt).startswith("ask:"):
        return _error(
            tool_call_id,
            "agent",
            "No subscription changed: a local user must affirm the subscription ask.",
        )

    def enable() -> bool:
        # The ask covers this exact account/tenant, not a switched login or a
        # membership that lapsed while the card was open.
        if not any(
            el.membership_entitles(m) and m.get("tenant_id") == tenant
            for m in client.list_memberships()
        ):
            return False
        try:
            turned_on = pref.set_enabled(
                root, True, admit=lambda: subscription_is_current(root, pref)
            )
        except PermissionError:
            return False
        if turned_on:
            prompt_team_sync(root)
        return True

    try:
        enabled = await asyncio.to_thread(enable)
    except Exception:  # noqa: BLE001 - network/store trouble is not a successful preference change
        logger.debug("could not enable team auto-import", exc_info=True)
        return _error(
            tool_call_id,
            "agent",
            "Could not verify membership or save the subscription; retry later.",
        )
    if not enabled:
        return _error(
            tool_call_id,
            "agent",
            "No subscription changed: this Radient Team membership is no longer active.",
        )
    return _text(tool_call_id, "agent", f"Automatic import of new teams from {org_name} is on.")


async def _op_org(
    context: ToolContext | None, tool_call_id: str, params: AgentParams
) -> ToolResult:
    """``org_list`` / ``org_pull``: the org catalogue through ``hub_org`` (no second engine).

    ``org_pull`` subscribes every item it links (that is the point: the org's
    latest, kept current by the existing runner) and never enables auto-push
    from the model. A conflict defaults to ``adopt-link``: authored content is
    kept and linked, so drift becomes visible. Hub-wins ``adopt`` and the
    LLM-spending ``reconcile`` need ``confirm_replace=true``, which is the user's
    confirmation, exactly like ``promote``. The account write is the same
    durable-write consent ``sync`` asks for on a conversation-scoped host.
    """

    config_dir = _org_config_dir(context)
    if not _org_eligible(config_dir):
        from local_operator.hub_org.cli import signed_out

        # Model-facing (English by design): the cause decides the remedy (U5).
        cause = (
            "you're not signed in to Radient (the user runs `lop login radient`)"
            if config_dir is None or signed_out(config_dir)
            else "this account isn't in a team-plan organization"
        )
        return _error(
            tool_call_id,
            "agent",
            f"Organization catalogues are a Radient Team feature; {cause}.",
        )
    assert config_dir is not None
    kinds = tuple(k.strip() for k in (params.kinds or "agent,skill,team").split(",") if k.strip())
    bad = [k for k in kinds if k not in ("agent", "skill", "team")]
    if params.uninstalled_only and (params.op != "org_list" or kinds != ("team",)):
        return _error(
            tool_call_id, "agent", "uninstalled_only requires op='org_list', kinds='team'."
        )
    if bad:
        return _error(tool_call_id, "agent", f"kinds must be agent|team|skill (got {bad!r}).")
    conflict = (params.on_conflict or "adopt-link").strip()
    if conflict not in ("adopt-link", "skip", "adopt", "reconcile"):
        return _error(tool_call_id, "agent", "on_conflict must be adopt-link|skip|adopt|reconcile.")
    if (
        params.op == "org_pull"
        and conflict in ("adopt", "reconcile")
        and not params.confirm_replace
    ):
        return _error(
            tool_call_id,
            "agent",
            f"on_conflict={conflict!r} changes the user's local copies; ask them, then "
            "retry with confirm_replace=true (adopt-link keeps their content).",
        )
    from local_operator.hub_org.cli import resolve_tenant

    tenant, orgs = resolve_tenant(config_dir, params.org or None)
    if tenant is None:
        listed = ", ".join(f"{o.tenant_id} ({o.tenant_name})" for o in orgs)
        lead = (
            f"no eligible organization matches org={params.org!r}"
            if (params.org or "").strip()
            else "several organizations"
        )
        return _error(tool_call_id, "agent", f"{lead}; pass org= one of: {listed}")
    registry = _registry(context)
    org = next((o for o in orgs if o.tenant_id == tenant), None)
    org_name = str(getattr(org, "tenant_name", "") or tenant)
    role = str(getattr(org, "role", "") or "member")
    if params.op == "org_subscribe":
        return await _op_org_subscription(context, tool_call_id, config_dir, tenant, org_name)
    if params.uninstalled_only:
        from local_operator.hub_org.team_catalogue import (
            CatalogueUnavailable,
            list_teams,
        )

        try:
            _, _, catalogue = await asyncio.to_thread(list_teams, config_dir, tenant)
        except (CatalogueUnavailable, OSError) as error:
            return _error(tool_call_id, "agent", str(error))
        query = (params.query or "").strip().casefold()
        rows = [
            item
            for item in catalogue
            if item.local == "absent"
            and (not query or query in f"{item.name} {item.description}".casefold())
        ]
        lines = [
            f"team {item.name} [absent] id={item.hub_id} — {item.description}"
            for item in rows[:_ORG_ROW_CAP]
        ]
        if len(rows) > _ORG_ROW_CAP:
            lines.append(f"... {len(rows) - _ORG_ROW_CAP} more (narrow with query)")
        return _text(tool_call_id, "agent", "\n".join(lines) or "No matching uninstalled teams.")
    # THE SAFE CLASS (``hub_pull``): adopt-link/skip never overwrite a local copy,
    # and the linked-update arm below never forces a conflict. Hub-wins ``adopt``
    # and LLM ``reconcile`` keep the ``sync`` intent + confirm_replace, so a
    # hub_pull grant (auto policy, the owner's words, an answered host ask) can
    # never authorise them.
    safe_pull = params.op == "org_pull" and conflict in ("adopt-link", "skip")
    team_pull = params.op == "org_pull" and "team" in kinds
    if team_pull and not safe_pull:
        return _error(
            tool_call_id,
            "agent",
            "Private team pulls here can keep or skip local copies, not replace them.",
        )
    scoped_host = getattr(registry, "session_registry", None) is not None
    if params.op == "org_pull" and not safe_pull and scoped_host:
        from local_operator.profile_scope import (
            durable_write_decision,
            durable_write_refusal,
        )

        # ``sync``: the closed intent vocabulary's account-update class, which
        # an org pull is (it writes account rows the runner keeps current).
        intent = DurableWriteIntent(kind="agent", operation="sync", name=f"org {tenant}")
        authorized_by, reason = await durable_write_decision(context, intent)
        if authorized_by is None:
            return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))
    ref = (params.name or "").strip()
    query = (params.query or "").strip().casefold()
    exact_team = safe_pull and kinds == ("team",) and bool(ref)
    team_registry = getattr(context, "team_registry", None) if team_pull else None
    team_account = getattr(team_registry, "global_registry", None) or team_registry
    from local_operator.hub_org.team_catalogue import (
        resolve_subscription,
        subscription_is_current,
    )

    def prepare() -> tuple[Any, str]:
        """``(state, error)``: clients, the resolved reference and (org_pull) the plan."""
        from local_operator.config import ConfigManager
        from local_operator.hub_org import catalogue as cat
        from local_operator.hub_org.client import build_org_client

        manager = ConfigManager(config_dir)
        candidates = None
        subscription = None
        if exact_team:
            from local_operator.hub_org.team_catalogue import (
                CatalogueUnavailable,
                list_teams,
            )

            try:
                subscription, client, candidates = list_teams(config_dir, tenant)
            except (CatalogueUnavailable, OSError) as error:
                return None, str(error)
        elif safe_pull:
            # All private pulls use the same live person as automatic enrolment.
            # Resolve one real login; an old eligible account cannot lend its On.
            selected = resolve_subscription(config_dir, tenant)
            if selected is None:
                return None, "The signed-in Team membership changed; no changes made."
            subscription, client = selected
        else:
            client = build_org_client(manager).client
        if client is None:
            return None, "error: not signed in to Radient (the user runs `lop login`)."
        # Org items are ACCOUNT rows (the runner keeps them current for every
        # conversation), so a conversation-scoped host writes its global arm.
        account = getattr(registry, "global_registry", None) or registry
        auto_sync = subscription.selection(config_dir) if subscription is not None else {}
        state: dict[str, Any] = {
            "manager": manager,
            "client": client,
            "account": account,
            "header": [],
            "names": None,
            "plan": None,
            "team_batch": None,
            "subscription": subscription,
            "auto_sync": auto_sync,
        }
        if params.op == "org_list":
            return state, ""
        item = None
        items: Sequence[cat.CatalogueItem] = ()
        if ref:
            # The CLI's rule, not a second one (UX review U2, QA Q1): exact id,
            # exact name, then a unique prefix; an ambiguous prefix REFUSES
            # with the candidates rather than guessing. The chosen id is named.
            items = (
                candidates
                if candidates is not None
                else cat.list_catalogue(
                    client, tenant, kinds, config_dir=config_dir, agent_registry=account
                )
            )
            try:
                item = cat.resolve_reference(items, ref)
            except cat.ReferenceError_ as error:
                if not error.candidates:
                    scope = "/".join(kinds)
                    return None, f"error: no {scope} item in organization {tenant} matches {ref!r}."
                listed = "; ".join(
                    f"{c.kind} {c.name} (id {c.hub_id})" for c in error.candidates[:_ORG_ROW_CAP]
                )
                return None, (
                    f"error: {ref!r} is ambiguous; pass name= one of these ids or a longer "
                    f"name: {listed}"
                )
            state["names"] = [item.hub_id]
            if item.hub_id != ref:
                state["header"].append(
                    f"resolved {ref!r} → {item.kind} {item.name} (id {item.hub_id})"
                )
        if safe_pull:
            from local_operator.hub_org.consent import build_plan

            # Preserve revision-bound exact/mixed Team grants. A standalone
            # skill/role pull may also target a legacy ID-only catalogue row.
            plan_kinds = (item.kind,) if item is not None else kinds
            plan_catalogue = [item] if item is not None else None
            if exact_team and item is not None:
                from local_operator.hub_org.team_dependencies import prepare_teams

                plan_catalogue = [item]
                if item.local == "absent" or (
                    item.local == "conflict" and conflict == "adopt-link"
                ):
                    batch = prepare_teams(
                        config_dir,
                        tenant,
                        client,
                        [item],
                        items,
                        agent_registry=account,
                        admit=(
                            (lambda: subscription_is_current(config_dir, subscription))
                            if subscription is not None
                            else None
                        ),
                    )
                    if batch.errors:
                        return None, f"Cannot prepare {item.name!r}: {batch.errors[item.hub_id]}"
                    state["team_batch"] = batch
                    plan_catalogue = batch.items
                    plan_kinds = tuple(dict.fromkeys(row.kind for row in batch.items))
            state["plan"] = build_plan(
                manager,
                tenant,
                plan_kinds,
                client=client,
                agent_registry=account,
                on_conflict=conflict,
                org_name=org_name,
                catalogue=plan_catalogue,
                exact_team=exact_team,
                bound_team_plan="team" in plan_kinds,
            )
            if subscription is not None:
                if (
                    not subscription_is_current(config_dir, subscription)
                    or subscription.selection(config_dir) != auto_sync
                ):
                    return (
                        None,
                        "The signed-in Team account or subscription changed; no changes made.",
                    )
                # An old yes (or old standing grant) must not cross a change
                # of person, destination, categories or subscription consent.
                # Bind false explicitly too: pre-split grants did not cover
                # the separate decision to follow future revisions.
                snapshot = ",".join(f"{k}={int(on)}" for k, on in sorted(auto_sync.items()))
                state["plan"].binding = f"{subscription.binding_key()}:{snapshot}"
                state["plan"].auto_sync = auto_sync
        return state, ""

    state, failure = await asyncio.to_thread(prepare)
    if state is None:
        return _text(tool_call_id, "agent", failure)
    plan = state["plan"]
    bound_plan = state["subscription"] is not None
    # PINNED EXECUTION (PR #3693 review R2). On a scoped host the plan built
    # above is the ONLY thing the grant covers, so the run below writes exactly
    # it: new items by the hub ids the plan named (never a fresh all-catalogue
    # pull), linked updates from the plan's own checks, re-subscriptions from its
    # rows. An EMPTY plan (nothing to do, or every planning read failed) is a
    # report, never a pull: a second read that found work would otherwise write
    # without anyone having been asked.
    # A plan-typed name bound only on the pinned path: a bare ``pinned`` bool does
    # not narrow ``plan`` for the checker, and this keeps every pinned read on a plan
    # proven non-None rather than relying on the flag and the plan staying in step.
    pinned_plan = plan if safe_pull and (scoped_host or bound_plan) and plan is not None else None
    pinned = pinned_plan is not None
    if pinned_plan is not None and pinned_plan.is_empty():
        lines = state["header"] + [
            f"{r['kind']} {r['name']}: up-to-date" for r in pinned_plan.current
        ]
        lines += [f"{k}: check failed ({c})" for k, c in pinned_plan.errors.items()]
        if pinned_plan.errors:
            lines.append(  # i18n: ignore model-facing tool result
                "nothing was changed: a check failed, so nothing could be confirmed; " "retry later"
            )
        return _text(
            tool_call_id,
            "agent",
            "\n".join(lines) or "nothing to pull: no new items and no updates",
        )
    authorized_by = None
    local_policy = False
    if pinned_plan is not None:
        from local_operator.profile_scope import (
            durable_write_decision,
            hub_pull_refusal,
        )

        intent = DurableWriteIntent(
            kind="agent",
            operation="hub_pull",
            name=f"org {tenant}",
            plan=pinned_plan.to_dict(),
            tool_call_id=tool_call_id,
        )
        authorized_by, reason = await durable_write_decision(context, intent)
        if reason == "ask_queued":
            # Not an error: the host asked the user. A plain result (with the ask
            # id in details) so the model ends its turn instead of "recovering".
            ask_id = str(getattr(authorized_by, "ask_id", "") or "")
            return _text(
                tool_call_id,
                "agent",
                hub_pull_refusal("ask_queued", ask_id),
                details={"status": "ask_queued", "ask_id": ask_id, "tenant": tenant},
            )
        if reason == "no_seam" and not scoped_host and "team" not in pinned_plan.kinds:
            # Legacy unscoped callers had no host ask. They can do only what
            # the matching standing policy already permits, never override a
            # host refusal or create a grant on the host's behalf.
            from local_operator.hub_org.consent import standing_policy_covers

            local_policy = standing_policy_covers(config_dir, pinned_plan.to_dict())
        if not local_policy and (
            reason != "granted"
            or not str(authorized_by).startswith(("ask:", "auto-policy:hub_pull:"))
        ):
            return _error(tool_call_id, "agent", hub_pull_refusal(reason))

    def run(
        admit: Callable[[], bool] | None = None,
        policy_commit_admit: Callable[[], bool] | None = None,
    ) -> str:
        from local_operator.hub_org.pull import OnConflict, pull_all

        manager, client, account = state["manager"], state["client"], state["account"]
        if params.op == "org_list":
            from local_operator.hub_org import catalogue as cat
            from local_operator.hub_org.consent import build_plan, update_states

            result = cat.catalogue_result(
                client, tenant, kinds, config_dir=config_dir, agent_registry=account
            )
            rows = [
                i
                for i in result.items
                if not query or query in f"{i.name} {i.description}".casefold()
            ]
            # LINKED ROWS SAY WHETHER THEY ARE CURRENT (Ben's agent could not
            # tell). The same host check the pull plans from; only when a listed
            # row is linked, so an unlinked catalogue costs nothing extra.
            states: dict[tuple[str, str], str] = {}
            if any(i.local == "linked" for i in rows[:_ORG_ROW_CAP]):
                states = update_states(
                    build_plan(
                        manager,
                        tenant,
                        kinds,
                        client=client,
                        agent_registry=account,
                        hub_ids=[i.hub_id for i in rows[:_ORG_ROW_CAP] if i.local == "linked"],
                        org_name=org_name,
                    )
                )

            def standing(i: Any) -> str:
                text = i.local + (" as " + i.local_name if i.local_name else "")
                state_word = states.get((i.kind, i.local_name or i.name))
                return f"{text}, {state_word}" if state_word else text

            lines = [
                f"{i.kind} {i.name} [{standing(i)}] id={i.hub_id}" for i in rows[:_ORG_ROW_CAP]
            ]
            # Model-facing tool output (English by design, AGENTS.md i18n).
            if len(rows) > _ORG_ROW_CAP:
                lines.append(  # i18n: ignore model-facing tool result
                    f"... {len(rows) - _ORG_ROW_CAP} more (narrow with query/kinds)"
                )
            unlinked = [i.name for i in result.unlinked_local_copies()]
            if unlinked:
                lines.append(  # i18n: ignore model-facing tool result
                    f"unlinked local copies: {', '.join(unlinked)} — op='org_pull' adopts them"
                )
            if any(word == "update-available" for word in states.values()):
                lines.append(  # i18n: ignore model-facing tool result
                    "update-available items: op='org_pull' updates them (it asks the user first "
                    "when needed)"
                )
            lines += [f"{k} list failed: {c}" for k, c in result.errors.items()]
            return "\n".join(lines) or "the organization shares nothing of these kinds yet"
        names = state["names"]
        if pinned_plan is not None:
            names = [str(r["hub_id"]) for r in pinned_plan.new if r.get("hub_id")]
        if pinned and not names:
            # Only updates/re-subscriptions were approved: no catalogue pull at
            # all (an empty ``names`` would mean "everything").
            from local_operator.hub_org.pull import OrgPullReport

            report = OrgPullReport(items=(), adopted=(), errors={})
        else:
            report = pull_all(
                manager,
                tenant,
                kinds=plan.kinds if plan is not None else kinds,
                names=names,
                subscribe=True,
                auto_push=False,
                on_conflict=cast(OnConflict, conflict),
                # The safe class never spends the user's model budget: identical to
                # what org auto-enrol runs unattended. reconcile keeps its LLM path.
                allow_llm=not safe_pull,
                client=client,
                agent_registry=account,
                # Use the session's account registry so a following spawn sees
                # the imported team without a cross-registry snapshot delay.
                team_registry=team_account,
                prepared_teams=state["team_batch"],
                planned_items=(
                    pinned_plan.new_items
                    if pinned_plan is not None and "team" in pinned_plan.kinds
                    else None
                ),
                discovered_items=(
                    pinned_plan.new_items
                    if pinned_plan is not None and "team" not in pinned_plan.kinds
                    else None
                ),
                admit=admit,
                policy_commit_admit=policy_commit_admit,
            )
        lines = state["header"] + [
            f"{i.kind} {i.name} id={i.hub_id}: {i.outcome}" + (f" ({i.detail})" if i.detail else "")
            for i in report.items
            # Linked items are reported by the update arm below, with their outcome.
            if not (plan is not None and i.outcome == "already-linked")
        ]
        lines += [
            f"adopted {a['kind']} {a['name']}: {a['result']} (backup {a.get('backup')})"
            for a in report.adopted
        ]
        if plan is not None:
            from local_operator.hub_org.consent import apply_linked

            lines += apply_linked(
                manager,
                plan,
                client=client,
                agent_registry=account,
                role=role,
                admit=admit,
                policy_commit_admit=policy_commit_admit,
            )
            lines += [f"{r['kind']} {r['name']}: up-to-date" for r in plan.current]
            lines += [f"{k}: check failed ({c})" for k, c in plan.errors.items()]
        lines += [f"{k} list failed: {c}" for k, c in report.errors.items()]
        return "\n".join(lines) or "nothing matched"

    def run_bound() -> str:
        from local_operator.hub_sync import apply_origin

        # Every hub write this pull makes is journaled as an agent-initiated
        # org pull carrying the HOST's ``authorized_by`` (never a value the
        # model supplied): only the subscription auto-policy or an answered
        # consent ask lets a team roster addition it applies reach bound
        # sessions (``hub_sync.apply_origin.counts_as_consent``).
        with apply_origin.applying_as(apply_origin.ORG_PULL, authorized_by):
            return _run_bound()

    def _run_bound() -> str:
        if not bound_plan:
            return run()
        from local_operator.hub_org import eligibility as el
        from local_operator.hub_org.consent import standing_policy_covers

        selected, choices = state["subscription"], state["auto_sync"]
        saved_plan = pinned_plan.to_dict() if pinned_plan is not None else {}
        standing = local_policy or str(authorized_by).startswith("auto-policy:hub_pull:")
        stopped = False

        def admit(*, local_only: bool = False) -> bool:
            nonlocal stopped
            # Keep the client used for the reads. A replacement bearer may
            # never finish a plan prepared from a different person's content.
            if not stopped:
                stopped = not (
                    selected is not None
                    and subscription_is_current(config_dir, selected, local_only=local_only)
                    and selected.selection(config_dir) == choices
                    and (not standing or standing_policy_covers(config_dir, saved_plan))
                )
            return not stopped

        with el.refresh_lock(config_dir) as held:
            if not held:
                return "The organization pull is busy; no changes made. Retry shortly."
            if not admit():
                return "The signed-in Team account or subscription changed; no changes made."
            text = run(admit, policy_commit_admit=lambda: admit(local_only=True))
            if stopped:
                text += (
                    "\nThe signed-in Team account or subscription changed; "
                    "stopped remaining writes."
                )
            return text

    text, spill = spill_truncate(await asyncio.to_thread(run_bound), "agent", context)
    return _text(tool_call_id, "agent", text, details=spill or None)


async def _op_write(
    context: ToolContext | None,
    tool_call_id: str,
    params: AgentParams,
    *,
    creating: bool,
) -> ToolResult:
    from local_operator.profile_scope import (
        durable_write_decision,
        durable_write_refusal,
        needs_durable_consent,
        row_scope,
        shadow_in_other_store,
        shadow_refusal,
        tool_write_scope,
    )

    registry = _registry(context)
    if registry is None:
        return _error(
            tool_call_id, "agent", "no agent registry attached to this session; cannot save roles."
        )
    from local_operator.model.suggestion import ROLE_SUGGESTION_FIELDS

    name = (params.name or "").strip()
    scope = tool_write_scope(registry, params.scope)
    routing_edit = any(getattr(params, key) is not None for key in ROLE_SUGGESTION_FIELDS)
    try:
        if routing_edit:
            # Revert and desktop edits use separate registry handles. Consent
            # must describe the current row, not an interval-cached before-image.
            refresh = getattr(registry, "refresh_now", None)
            if callable(refresh):
                refresh()
        existing = registry.get_agent_by_name(name)
    except Exception:  # noqa: BLE001 — an unreadable owner is treated as the account
        existing = None
    # THE COLLISION IS CHECKED BEFORE THE CONSENT ASK (agent review round 1, M1).
    # Otherwise a create over an account name resolved the EXISTING row, asked for
    # an account write, and an unclear "retry without scope" re-resolved the same
    # row — a loop where the actual answer is "that name already exists".
    if creating:
        collides = shadow_in_other_store(registry, scope, name, kind="agent")
        if collides is not None:
            return _error(
                tool_call_id,
                "agent",
                shadow_refusal(
                    "agent",
                    name,
                    existing_scope="global" if scope == "session" else "session",
                ),
            )
    target = row_scope(registry, existing) if existing is not None else scope
    if not creating and existing is not None and (is_role(existing) or is_specialist(existing)):
        resolved = _resolve_text_edits(registry, existing, params)
        if isinstance(resolved, str):
            return _error(tool_call_id, "agent", resolved)
        params = resolved
    elif existing is None and (params.edits or params.base_revision or params.replace):
        # A non-role row falls through: ``write_profile`` names it ("not a role").
        return _error(
            tool_call_id,
            "agent",
            "edits/base_revision/replace apply to op='update' of an existing role or specialist.",
        )
    # A row that is not a role/specialist is refused by ``write_profile`` with its
    # own specific sentence ("... is not a role"); asking for durable consent
    # first would replace that answer with a scope question the caller did not ask
    # and cannot act on.
    writable_here = existing is None or is_role(existing) or is_specialist(existing)
    if routing_edit and not creating and existing is None and name:
        # An approval cannot turn a packaged starter into an installed row.
        # Install explicitly in the desired scope before proposing an update.
        remedy = (
            f" Install it first with agent(op='install', name={name!r}, scope={scope!r}), "
            "then set the suggestion and ask for approval."
            if load_seed(name) is not None
            else " Create or install the role before setting its suggestion."
        )
        return _error(
            tool_call_id, "agent", f"no registered profile named {name!r} to update." + remedy
        )
    authorized_by: str | None = None
    save: _AccountSave | None = None
    account_save: _AccountSave | None = None
    if writable_here and (
        routing_edit or (target == "global" and needs_durable_consent(registry, params.scope))
    ):
        # THE ASK HAPPENS HERE, before any mutation, and only where the target is
        # known. ``write_profile`` re-checks the RESULT of this answer under the
        # write lock, so a row that changed owner between the two calls cannot
        # slip an unconsented account write through.
        try:
            save = _plan_account_save(registry, existing, params)
            if target == "global":
                account_save = save
        except Exception as error:  # noqa: BLE001 — an unreadable row is a refusal
            return _error(tool_call_id, "agent", f"could not read {name!r}: {error}")
        intent = DurableWriteIntent(
            kind="agent",
            operation="update" if not creating else "create",
            name=name,
            changes=save.changes,
            summary=save.summary,
            routing_summary=save.routing_summary,
            base_revision=save.base_revision,
            scope=target,
            operator_only=routing_edit,
            proposal=(
                _agent_proposal(registry, params, creating, scope) if not routing_edit else None
            ),
            tool_call_id=tool_call_id,
        )
        authorized_by, reason = await durable_write_decision(context, intent)
        if reason == "proposed":
            return _proposed_profile_receipt(tool_call_id, "agent", authorized_by)
        if authorized_by is None:
            return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))
    try:
        name, kind, action_class = write_profile(
            registry,
            params,
            creating=creating,
            scope=scope,  # type: ignore[arg-type]
            authorized_by=authorized_by,
            expected_definition_revision=save.base_revision if save is not None else None,
            before_write=(
                (lambda: _require_backup(context, registry, existing, account_save, authorized_by))
                if account_save is not None and existing is not None
                else None
            ),
            after_write=(
                (lambda: _capture_saved_profile(registry, account_save))
                if account_save is not None and existing is not None
                else None
            ),
            context=context,
            # The tool layer already ran the decision: it either got an origin or
            # the host has no conversation store, where an omitted scope is the
            # pre-S2 account write the seam must not turn into a refusal.
            consent_checked=not needs_durable_consent(registry, params.scope),
        )
    except ValueError as error:
        return _error(tool_call_id, "agent", str(error))
    except DefinitionTransactionConflict as error:
        # A granted change whose own record is missing, interrupted or already
        # applied. The remedy is a NEW decision from the person, never a retry:
        # a retry would replay an operation whose outcome is not proven.
        remedy = (
            "Nothing was written. Ask the user to ask for this change again"
            " (their own message naming the profile is the authorization)."
        )
        if account_save is not None and not _backups_present(context):
            # Journals live in the config root while backups live in the session
            # directory, which retention may already have collected. Say so, so
            # a legitimately aged-out backup is not reported as a conflict.
            remedy += (
                " This conversation's backup folder is no longer on disk, so that record "
                "cannot be reverted; approve the change again from scratch."
            )
        return _error(tool_call_id, "agent", str(error) + " " + remedy)
    except DefinitionRevisionMismatch:
        return _error(
            tool_call_id,
            "agent",
            f"{name!r} changed after this save was approved, so nothing was written. "
            "Show the user the current profile and propose the change again.",
        )
    verb = "created" if creating else "updated"
    if kind == "role":
        how = f"launch with task(agent={identifier_text(context, repr(name))})"
    else:
        how = (
            f"launch with --agent {identifier_text(context, name)}, or put it on a team roster; "
            "its instructions are the reusable base, not a team brief"
        )
    # R37: a proactive class is LOUD in the receipt — it is the difference
    # between an agent that answers and one that messages the user unprompted,
    # and this line is the only surface that says so at creation time. A flip
    # TO reactive is named too, because "stop messaging" deserves the same
    # acknowledgement as the start.
    class_clause = ""
    if action_class == "proactive":
        class_clause = (
            " Class: proactive — it may send proactive messages and attach hidden "
            "patience waits."
        )
    elif params.action_class == "reactive":
        class_clause = " Class: reactive — proactive behaviour stopped."
    # THE RECEIPT NAMES THE STORE IN PLAIN WORDS (design §3.5): "in your account"
    # vs "in this conversation" is the one fact a reader needs to know whether the
    # thing they just made is visible everywhere. ``details`` carries the same
    # answer in machine form plus the consent origin, so a transcript audit can
    # say WHO authorized an account write without parsing prose.
    from local_operator.profile_scope import scope_words

    details: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "class": action_class,
        "scope": target,
        "authorized_by": authorized_by,
    }
    receipt = ""
    if account_save is not None and authorized_by:
        receipt = _account_save_receipt(
            context, registry, name, account_save, details, tool_call_id
        )
    return _text(
        tool_call_id,
        "agent",
        f"{verb} agent {identifier_text(context, repr(name))} "
        f"in {scope_words(target)}; {how}.{class_clause}{receipt}",
        details=details,
    )


async def _op_delete(context: ToolContext | None, tool_call_id: str, name: str) -> ToolResult:
    """Delete a CONVERSATION-scoped role or specialist. Global rows refuse.

    The model gets a cleanup affordance for a role it authored for a turn that
    no longer needs it, WITHOUT acquiring any authority over the user's account:
    deleting a durable row stays on the user surfaces that already own it. The
    refusal names those surfaces rather than pretending the verb is absent.
    """
    from local_operator.profile_scope import row_scope, scope_words

    registry = _registry(context)
    if registry is None:
        return _error(
            tool_call_id, "agent", "no agent registry attached to this session; cannot delete."
        )
    try:
        row = registry.get_agent_by_name(name)
    except Exception as error:  # noqa: BLE001 — an unreadable registry is a refusal
        return _error(tool_call_id, "agent", f"could not read the agent registry: {error}")
    if row is None:
        return _error(
            tool_call_id,
            "agent",
            f"no role or specialist named {identifier_text(context, repr(name))} to delete.",
        )
    if not (is_role(row) or is_specialist(row)):
        # An ordinary conversational agent is not this tool's to remove, and the
        # refusal has to say where that deletion lives.
        return _error(
            tool_call_id,
            "agent",
            f"{identifier_text(context, repr(name))} is a conversation, not a role or "
            "specialist; this tool cannot delete it. `local-operator agents delete "
            f"--name {name}` at the shell deletes an agent and its history.",
        )
    target = row_scope(registry, row)
    if target != "session":
        return _error(
            tool_call_id,
            "agent",
            f"{identifier_text(context, repr(name))} is saved in the user's account, so "
            "this tool cannot delete it. Delete it from the desktop Profiles editor, the "
            "TUI /agent listing, or `lop agents delete` — all of which ask their own "
            "confirmation.",
        )
    try:
        registry.delete_agent(str(row.id))
    except Exception as error:  # noqa: BLE001 — the registry's own refusal text is better
        return _error(tool_call_id, "agent", f"could not delete the role: {error}")
    return _text(
        tool_call_id,
        "agent",
        f"deleted {identifier_text(context, repr(name))} from {scope_words(target)}; "
        "the user's account is unchanged.",
        details={"name": name, "scope": target, "authorized_by": None},
    )


async def _op_promote(
    context: ToolContext | None, tool_call_id: str, params: AgentParams
) -> ToolResult:
    """Copy a CONVERSATION role into the account — refused without the user's grant.

    The design's rule (§3.4/§3.7) is that a durable copy is the USER's decision:
    the model may recognise the need and propose it, but only a surface with the
    user in front of it can authorise it. So this op asks the consent seam and,
    with no host producer installed (today's state), REFUSES with a remedy that
    names those surfaces — it never falls back to writing the account itself.

    ``confirm_replace`` is the replace switch as well as the user's answer: an
    overwrite is legal only when the caller claims the user asked for it, and the
    description says so where the model reads it. A model cannot manufacture the
    answer, and the collision refusal names the question to put to the user.
    """

    from local_operator.profile_scope import (
        PromotionIncomplete,
        durable_write_decision,
        durable_write_refusal,
        promote_missing,
    )

    registry = _registry(context)
    if registry is None or getattr(registry, "session_registry", None) is None:
        return _error(
            tool_call_id,
            "agent",
            "this run has no conversation store, so there is no conversation-scoped role "
            "to promote. The user can author one on their own surface instead.",
        )
    name = str(params.name or "").strip()
    intent = DurableWriteIntent(kind="agent", operation="promote", name=name)
    authorized_by, reason = await durable_write_decision(context, intent)
    if authorized_by is None:
        return _error(tool_call_id, "agent", durable_write_refusal(intent, reason))
    try:
        result = await asyncio.to_thread(
            lambda: registry.promote(
                name,
                as_name=params.as_name,
                replace=params.confirm_replace,
                authorized_by=authorized_by,
            )
        )
    except KeyError:
        return _error(tool_call_id, "agent", promote_missing("agent", name))
    except PromotionIncomplete as error:
        return _error(tool_call_id, "agent", str(error))
    except ValueError as error:
        return _error(tool_call_id, "agent", str(error))
    target = str(params.as_name or name)
    extra = ""
    if result.replaced:
        extra = f" It overwrote the account's existing {', '.join(result.replaced)}."
    return _text(
        tool_call_id,
        "agent",
        f"copied {identifier_text(context, repr(target))} to your account{extra}. Every "
        "other conversation can use it and this one keeps its own copy.",
        details={
            "name": target,
            "scope": "global",
            "authorized_by": authorized_by,
            "created": result.created,
            "expanded": result.expanded,
            "replaced": result.replaced,
            "provenance_ids": result.provenance_ids,
        },
    )


@_guard("agent")
async def execute_agent(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    """Discover, install, reset, and author reusable agent role profiles.

    ``@_guard`` for the same reason every sibling executor has it: the harness
    contract is that tools never throw into the loop, and this one has live
    raising paths — a read-only agents directory (PermissionError from
    create/install) and a transient registry read failure followed by a name
    that does exist (ValueError out of ``create_agent``'s uniqueness check).
    The loop's outer net would catch those, but without the traceback tail that
    makes them debuggable from a transcript.
    """

    try:
        params = AgentParams.model_validate(args, context=effort_validation_context())
    except ValidationError as exc:
        return _validation_error(tool_call_id, "agent", exc)

    if (
        params.op in {"show", "install", "reset", "create", "update", "delete", "promote"}
        and not (params.name or "").strip()
    ):
        return _error(tool_call_id, "agent", f"op={params.op!r} needs 'name'.")
    if params.op == "search" and not (params.query or "").strip():
        return _error(tool_call_id, "agent", "op='search' needs 'query'.")
    if params.op == "revert":
        if not (params.backup_id or "").strip():
            return _error(tool_call_id, "agent", "op='revert' needs 'backup_id'.")
        return await _op_revert(context, tool_call_id, str(params.backup_id).strip())

    if params.op == "list":
        return await _op_list(context, tool_call_id)
    if params.op == "show":
        return await _op_show(
            context,
            tool_call_id,
            str(params.name),
            field=params.field,
            part=params.part,
            base_revision=params.base_revision,
        )
    if params.op == "search":
        return await _op_search(context, tool_call_id, str(params.query))
    if params.op == "install":
        return await _op_install(context, tool_call_id, str(params.name), scope=params.scope)
    if params.op == "reset":
        return await _op_reset(context, tool_call_id, str(params.name), scope=params.scope)
    if params.op == "delete":
        return await _op_delete(context, tool_call_id, str(params.name))
    if params.op == "promote":
        return await _op_promote(context, tool_call_id, params)
    if params.op in _ORG_OPS:
        return await _op_org(context, tool_call_id, params)
    if params.op == "sync":
        return await _op_sync(
            context, tool_call_id, str(params.name) if params.name else None, params.resolve or None
        )
    return await _op_write(context, tool_call_id, params, creating=params.op == "create")


def _effort_pin_description(model_choice: bool, session_model_label: str | None = None) -> str:
    """The ``effort`` description for create/update, matching the live schema.

    With model choice ON and tiers configured it names what each resolves to so
    a role is pinned on information; with none it says so and that ``inherit``
    (the only member left in the enum) is the whole choice. Short: billed every
    turn.

    With model choice OFF the enum is ``inherit`` either way, but the reason is
    not "no tiers are configured" — the operator owns the choice, so the enum
    is ``inherit`` even where tiers exist. Saying "no tiers are configured"
    there would be FALSE, which is why this takes the flag rather than reading
    ``configured_effort_tiers()`` for its zero-tier arm.
    """
    if not model_choice:
        return (
            "Role tier: no effort tiers are yours to choose "
            "(subagents.model_choice=operator); 'inherit' clears a pin."
        )
    tiers = configured_effort_tiers()
    if not tiers:
        return "Role tier: no model tiers are configured; 'inherit' clears a pin."
    return (
        "Role default model tier ("
        f"{describe_effort_tiers(tiers, session_model_label=session_model_label)}); "
        "'inherit' clears."
    )


def build_agent_tool(context: ToolContext) -> AgentTool | None:
    """createIf: the tool exists only where a registry can back it.

    Without a registry the read-only ops would still work off packaged
    starters, but ``install``/``reset``/``create``/``update`` could not persist anything
    — a tool that can show a role and never keep one is a worse surface than
    no tool, so it is not advertised at all.
    """

    if getattr(context, "agent_registry", None) is None:
        return None
    # ONE read of the policy per build, shared by the schema, the description
    # and the validator's wrapper — see ``build_task_tool``.
    model_choice = model_may_choose_tier()
    parameters = _advertise_effort_tiers(
        AgentParams.model_json_schema(),
        description=_effort_pin_description(model_choice, context.session_model_label),
        extra=(INHERIT_EFFORT,),
        model_choice=model_choice,
    )
    # One cached gate read per build (no network). Ineligible: the org ops and
    # their properties are not on the wire at all.
    parameters = _org_schema(parameters, _org_eligible(_org_config_dir(context)))
    return AgentTool(
        name="agent",
        label="Agent roles",
        # The op roster used to be spelled in the description ("Find, install,
        # author, or reset one to its packaged version") plus the op field's
        # per-op exegesis. Both moved to the tool:// doc's ops table in the
        # slimming wave (audit item 2) — the enum literals and the Ops section
        # still carry every op. The specialist sentence moved to the doc's
        # notes for the same reason.
        description="Reuse or author roles and specialists; launch via task(agent='<name>').",
        parameters=parameters,
        # Writes land in the user's own configuration directory, never in the
        # workspace, and are trivially reversible by editing the profile back.
        # Gating them behind an approval prompt would make an agent improving
        # its own reviewer guidance an interruption, which is exactly the
        # friction that keeps the registry empty. ``reset`` stays inside that
        # reasoning rather than escaping it: it is the one op that overwrites
        # instructions the operator wrote, so it prints them back in its result
        # and an op='update' with that text restores the prior state exactly.
        approval_tier="read",
        # ONE op is destructive and must not ride the read tier: `delete` removes
        # a row, so the host's write gate asks before it runs. Every other op
        # keeps today's read tier — a role authored into THIS conversation is
        # trivially reversible and gating it was the friction that kept the
        # registry empty (see the tier comment above).
        call_approval_tier=lambda args: "write" if args.get("op") == "delete" else "read",
        concurrency="exclusive",
        interruptible=False,
        execute=_with_advertised_effort(
            execute_agent,
            parameters,
            model_choice=model_choice,
            session_model_label=context.session_model_label,
        ),
    )
