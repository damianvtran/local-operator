"""Session-scoped agent and team definitions (LOH-9).

WHY THIS EXISTS
===============

A role or team authored for ONE conversation must be usable by that conversation
— including its subagents, across turns, restarts and resumes — without entering
the user's global agent/team pickers. The global registry is both the delegation
authority and the picker vocabulary, so "ephemeral" cannot be a flag on a global
row: every reader would have to remember to filter it, and the first reader that
forgets leaks the row.

The scope is therefore a SEPARATE STORE on the same session filesystem:
``<session>/roles/agents`` and ``<session>/roles/teams``, in the same on-disk
formats as the global stores. A global reader that walks ``<config>/agents``
physically cannot see them; a session picker sees them because this module hands
the session a COMPOSITE that reads both stores.

S1 CONTRACT (merge-safety)
==========================

Writes delegate to the global store exactly as they did before this module
existed, so landing the read seam alone changes no behaviour. The composite does
route an ``update``/``delete``/``save`` to the store that OWNS the row id, which
is what lets a session row (placed by S2, or by a test) be edited without
touching an identically named global row. S2 moves ``create`` to the session
store and adds the explicit scope parameter at the call sites.

Identity is unchanged: ``AgentData`` and ``Team`` gain no field. Scope is
answered out-of-band by :meth:`ScopedAgentRegistry.scope_of` and the payloads'
additive ``scope`` key, so stored YAML, exports and mesh rows are untouched.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from local_operator import role_provenance

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # the host-facing consent type; importing it here would be heavy
    from local_operator.harness.types import DurableWriteIntent

#: Directory under a session that holds its scoped definitions.
SESSION_ROLES_DIRNAME = "roles"

Scope = Literal["global", "session"]

#: Every scope, in the order a message names them.
SCOPES: tuple[Scope, ...] = ("session", "global")


def scope_dir_for(session_dir: str | Path) -> Path:
    """``<session>/roles`` — the root both scoped registries point at."""
    return Path(session_dir) / SESSION_ROLES_DIRNAME


def scope_words(scope: Scope) -> str:
    """The PLAIN WORDS a receipt or a refusal uses for one store.

    Receipts say where a write landed, so the two scopes must never be named by
    their identifiers: a user reading a transcript sees "in your account" or
    "in this conversation", never ``global``/``session`` (design §3.5).
    """
    return "your account" if scope == "global" else "this conversation"


def row_scope(registry: Any, row: Any) -> Scope:
    """Which store owns ``row``. A registry with no scopes owns everything.

    The fallback is ``global`` on purpose: a plain ``AgentRegistry`` is the
    account's store, and treating an unknown owner as session-scoped would let
    a tool delete a durable row through a host whose registry it cannot
    inspect. Only the composite, which can answer ``scope_of``, may say
    ``session``.
    """
    scope_of: Callable[[Any], Scope] | None = getattr(registry, "scope_of", None)
    return scope_of(row) if callable(scope_of) else "global"


def scope_store(registry: Any, scope: Scope) -> Any:
    """The store a write at ``scope`` must go through. NEVER a silent default.

    Both write entry points (``tools.agent_tool.write_profile`` and
    ``tools.team_tool._op_write``) call this with the scope the CALLER chose, so
    a missed adapter is a visible refusal rather than a write that lands in the
    wrong store. On a composite it returns that scope's write adapter (which
    takes the composite's create lock); on a plain registry ``global`` returns
    the registry itself.

    ``session`` on a plain registry is REFUSED, not downgraded to global: a host
    with no persistent session directory has no conversation scope (design
    §3.2), and writing the row account-wide while the caller asked for
    conversation-only is the exact leak this module exists to prevent.
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; use 'session' or 'global'.")
    store_for = getattr(registry, "store_for", None)
    if callable(store_for):
        return store_for(scope)
    if scope == "global":
        return registry
    raise ValueError(
        "this run has no conversation store, so a role or team cannot be kept for "
        "this conversation only. Save it for every conversation instead "
        "(scope='global'), or create it in "
        "the desktop Profiles editor, the TUI /agent or /team form, or `lop agents` "
        "or `lop teams`."
    )


def tool_write_scope(registry: Any, requested: "Scope | None") -> Scope:
    """The store a TOOL write lands in when the caller named none.

    A host WITH a conversation store defaults to ``session`` (design §3.4: the
    agent-authored default is ephemeral). A host WITHOUT one — an embedder, a
    bare ``--agent`` run, a test rig with a plain global registry — keeps the
    behaviour it had before this slice: the omission writes the ACCOUNT store,
    because there is no conversation scope to default into. That is not a
    silent downgrade of a request; nothing was requested. An EXPLICIT
    ``scope='session'`` on such a host is still refused by :func:`scope_store`.
    """
    if requested is not None:
        return requested
    return "session" if getattr(registry, "session_registry", None) is not None else "global"


def needs_durable_consent(registry: Any, requested: "Scope | None") -> bool:
    """Whether this tool call must ask the host before it mutates the account.

    Two cases, both model-initiated account writes: an EXPLICIT ``scope='global'``
    on any host, and any write that lands on an account row of a SCOPED host
    (create defaulting global cannot happen there, but update/delete of an
    existing account row can). A host with NO conversation store has no seam and
    no alternative store — its tool writes are the pre-S2 behaviour and are not
    gated, or every role-management tool on an embedder would become read-only.
    """
    if requested is not None:
        return True
    return getattr(registry, "session_registry", None) is not None


#: How long a role/team write waits for the cross-store lock before refusing.
#: A create checks the OTHER store and then writes, so the two steps must be one
#: critical section; a holder that dies or blocks forever must not freeze the
#: tool that is waiting (the team tool has the same bound for the same reason).
WRITE_LOCK_TIMEOUT_S = 10.0


@contextmanager
def _write_section(owner: Any) -> Iterator[None]:
    """Take the composite's write lock with a BOUND, or refuse in words.

    The tool entry points call the registry synchronously from an async tool
    body, so an unbounded wait would block the session's event loop with no
    output. A timeout is a clear refusal the caller can act on ("retry"), and the
    measured contention this lock exists for (two subagents creating one name) is
    a sub-millisecond critical section, so a 10 s wait is already pathological.
    """
    from local_operator.definition_transaction import definition_lock

    # Global definition boundary first, then composite/local registry locks:
    # reversing that order lets a profile transaction deadlock with a sibling
    # composite writer waiting for the same cross-process boundary.
    with definition_lock(Path(owner.config_dir), timeout=WRITE_LOCK_TIMEOUT_S):
        lock = owner.write_lock
        if not lock.acquire(timeout=WRITE_LOCK_TIMEOUT_S):
            raise TimeoutError("timed out waiting for the role write lock; retry later")
        try:
            yield
        finally:
            lock.release()


def shadow_refusal(kind: str, name: str, *, existing_scope: Scope) -> str:
    """Refuse a create whose name already resolves in the OTHER store.

    A session row SHADOWS the account's row with the same name, so allowing one
    would silently change what `task(agent=<name>)` or `/team <name>` launches in
    this conversation — the reuse-first ladder inverted. The reverse is just as
    confusing: an account row created while this conversation already has one is
    unreachable HERE. Each case names the one action that resolves it.
    """
    article = "an" if kind == "agent" else "a"
    if existing_scope == "global":
        launch = f"/team {name}" if kind == "team" else f"task(agent={name!r})"
        return (
            f"{article} {kind} named {name!r} already exists in your account, and this "
            f"conversation uses it: launch it as it is ({launch}). Choose a different "
            "name for the conversation-only version."
        )
    delete = "team_delete" if kind == "team" else "the agent tool's op='delete'"
    return (
        f"this conversation already has {article} {kind} named {name!r}, so an account row of "
        "that name would be hidden here. Delete the conversation one first "
        f"({delete}), or choose another name."
    )


def shadow_in_other_store(registry: Any, scope: Scope, name: str, *, kind: str) -> Any | None:
    """The row in the OTHER store that ``name`` would collide with, or ``None``.

    Case-insensitive, and for teams ALIASES count: ``/team release`` resolves an
    alias, so a session team named "release" shadows an account team that answers
    to that key exactly as a name collision would. A plain registry has one store,
    so nothing can collide across scopes.
    """
    other = getattr(registry, "session_registry" if scope == "global" else "global_registry", None)
    if other is None:
        return None
    wanted = name.strip().casefold()
    if not wanted:
        return None
    if kind == "team":
        for team in other.list_teams():
            keys = [str(getattr(team, "name", "") or "")]
            keys.extend(str(alias) for alias in (getattr(team, "aliases", ()) or ()))
            if any(key.strip().casefold() == wanted for key in keys if key):
                return team
        return None
    from local_operator.agent_profiles import is_role, is_specialist

    for agent in other.list_agents():
        # ONLY the rows a create would shadow as a ROLE. An ordinary
        # conversational agent of the same name is refused by ``write_profile``'s
        # own "not a role" sentence, which is the more useful answer (it says the
        # name is taken by something that is not a role at all).
        if not (is_role(agent) or is_specialist(agent)):
            continue
        if str(getattr(agent, "name", "") or "").strip().casefold() == wanted:
            return agent
    return None


class WriteReason(str):
    """A seam reason that can still name the fault behind an ``error``.

    ``str``, not a record: every caller keeps its ``reason == "queued"`` /
    ``"declined"`` comparison exactly as written, and the VALUE stays the
    contract. ``fault`` is the extra: for an unexpected internal failure the
    refusal sentence can name WHAT broke (and the log line carries the same),
    which is the difference tonight's incident could not show. A model told only
    "the confirmation channel failed" cannot tell "nobody to ask" from "this
    build broke", and it answered by asking the user to retry a file that never
    happened.
    """

    fault: str = ""

    def __new__(cls, value: str, fault: str = "") -> "WriteReason":
        made = super().__new__(cls, value)
        made.fault = fault
        return made


async def durable_write_decision(
    context: Any, intent: "DurableWriteIntent"
) -> tuple[Any, WriteReason]:
    """Ask the HOST to approve a write into the account's shared store.

    THE ONE CONSENT SEAM (LOH-9 S2). The decision is the host's: a model must not
    be able to stamp its own provenance, so there is no grant field on any tool
    parameter and no value in this module authorizes anything. A non-empty string
    is the host's AUDIT origin for a write it approved, recorded and never re-read
    as authority. A seam that raises is a refusal: an ask that could not be
    delivered is not a yes, and failing open here would let a broken host silently
    grant account-wide writes.

    Only ``granted`` authorizes a write. A draft is ``proposed``. No applicable
    host callback means ``no_seam``; a callback without an approval surface is
    ``unavailable`` rather than ``declined`` (the person actually said no).
    The distinction is the refusal's subject: "this run cannot ask" and "the user
    declined" are different facts, and conflating them told the model to re-ask a
    question the user had already answered.
    """
    from local_operator.harness.approval import ApprovalUnavailableError
    from local_operator.harness.types import ProposedProfileWrite, QueuedHubPull
    from local_operator.network.types import MeshRefusal

    callback = getattr(context, "authorize_durable_write", None)
    try:
        if callback is None:
            # A proposal-only host can never grant, even if its callback misbehaves.
            # Check at dispatch: a local steer may have joined an in-flight turn.
            propose = getattr(context, "propose_profile_write", None)
            draft = propose(intent) if propose is not None else None
            if isinstance(draft, ProposedProfileWrite):
                return draft, WriteReason("proposed")
            return None, WriteReason("no_seam")
        origin = await callback(intent)
    except ApprovalUnavailableError:
        # Nobody could be asked (headless, no tty, no attached surface). Named
        # apart from "error": the remedy is the user's own message, not a retry.
        return None, WriteReason("unavailable")
    except MeshRefusal as exc:
        # A refusal whose CODE says this host has no authority to file rejects
        # the request before it exists: no card can be presented, so "nobody to
        # ask" is the honest class, and its remedy sentence (the user's own
        # message) is the right one. EVERY other refusal keeps ``error`` with its
        # code named — a refusal that names a real cause must never be silently
        # reclassified as "no surface".
        logger.warning(
            "durable-write consent seam refused: %s (%s); refusing",
            type(exc).__name__,
            exc.code,
            exc_info=True,
        )
        return None, WriteReason("error", fault=f"{type(exc).__name__}({exc.code})")
    except Exception as exc:  # noqa: BLE001 — an unavailable consent seam is a refusal
        # The TYPE rides both the log line and the refusal sentence: an
        # operator diagnosing this later must see WHAT broke, and the model must
        # not read a masked fault as "this host cannot ask".
        logger.warning(
            "durable-write consent seam failed: %s; refusing", type(exc).__name__, exc_info=True
        )
        return None, WriteReason("error", fault=type(exc).__name__)
    if isinstance(origin, ProposedProfileWrite):
        # Filed for review in Agents; not a grant and not a refusal.
        return origin, WriteReason("proposed")
    if isinstance(origin, QueuedHubPull):
        # Not a grant: the host filed ONE consent ask. The caller reports it and
        # the model retries the same call once the person's answer arrives.
        return origin, WriteReason("ask_queued")
    return (str(origin), WriteReason("granted")) if origin else (None, WriteReason("declined"))


def profile_field_label(field: str) -> str:
    """One vocabulary shared by approval, receipt and diff."""
    return {"effort": "model/effort", "action_class": "class", "hosting": "provider"}.get(
        field, field
    )


def profile_diff_summary(summary: str) -> str:
    """One line per changed field, keeping the revert line out of long prose."""
    from local_operator.profile_text_edits import parse_stats_heading

    lines: list[str] = []
    instruction_lines: list[str] = []
    #: Inside a section whose heading already carries canonical counts
    #: (``profile_text_edits.stats_heading``): its body is display text, and
    #: counting its ``-`` bullets as removed lines was the receipt-vs-proposal
    #: disagreement. Those counts are final and the body is skipped. Renderers
    #: put such sections LAST, so everything after the first one is either its
    #: body or another counted heading -- a body line that reads like
    #: ``field: value`` can never be mistaken for a row.
    counted = False
    for line in summary.splitlines():
        stats = parse_stats_heading(line)
        if stats is not None:
            field, added, removed = stats
            lines.append(f"{field}: +{added}/-{removed} lines")
            counted = True
            continue
        if counted:
            continue
        if line.startswith("instructions"):
            instruction_lines = []
            lines.append("instructions: updated")
        elif line.startswith(("---", "+++", "@@")):
            continue
        elif line.startswith(("+", "-")):
            instruction_lines.append(line)
        elif ": " in line and not line.startswith(" "):
            lines.append(line)
    if instruction_lines:
        added = sum(line.startswith("+") for line in instruction_lines)
        removed = sum(line.startswith("-") for line in instruction_lines)
        lines = [
            f"instructions: +{added}/-{removed} lines" if line == "instructions: updated" else line
            for line in lines
        ]
    return "\n".join(lines)


def owner_text_requests_profile_edit(
    text: str, names: Iterable[str], *, operation: str, fields: tuple[str, ...]
) -> bool:
    """A conservative explicit-edit grammar, never a semantic intent guess.

    Merely mentioning a profile ("ask reviewer to look" / "what does reviewer
    do?") is not consent. Only a direct imperative naming the profile AND the
    changed definition fields qualifies. Other valid phrasings safely reach the
    approval card; widening this grammar cannot be inferred by a model.
    Revert must itself be the explicit imperative and name the target.
    """
    import re

    for raw in names:
        name = str(raw or "").strip()
        if not name:
            continue
        target = re.escape(name)
        prefix = r"^\s*(?:please\s+)?"
        if operation == "revert":
            pattern = (
                prefix
                + rf"revert\s+(?:(?:the|that)\s+)?{target}(?![\w-])"
                + r"(?:\s+(?:change|update|edit))?[.!]?\s*$"
            )
            if re.fullmatch(pattern, text, flags=re.IGNORECASE):
                return True
            continue
        # Require the entire field list before the replacement delimiter; an
        # instruction body mentioning an unrelated field is never permission
        # to edit that field too.
        pattern = (
            prefix + rf"(?:update|change|edit|revise|rewrite|replace)\s+(?:the\s+)?{target}"
            r"(?:'s)?\s+(?:profile\s+)?"
            r"(?P<fields>(?:instructions|description|label)"
            + r"(?:(?:\s*(?:,|and|&)\s*)(?:instructions|description|label))*)"
            r"\s*(?:to\b|:|=)"
        )
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match:
            requested = set(re.findall(r"instructions|description|label", match["fields"].lower()))
            if set(fields) <= requested:
                return True
    return False


#: Leading clauses that do not change who is asking: interjections, politeness
#: and "let's"/"I'd like you to" framings, any number of them in a row
#: ("Hey, could you please …"). Anchored at the start of the owner's own text,
#: so a quoted, reported or questioned phrasing ("tell me how to create …",
#: '"create a team" he said') still does not match. The SAFETY of a direct
#: write is the host's input witness (clean, top-level, owner-typed run), not
#: this grammar; the grammar only separates "do it" from "talk about it".
_OWNER_LEAD = (
    r"^\s*(?:(?:hey|hi|hello|ok|okay|so|alright|right|now|please|kindly|"
    r"can you|could you|would you|will you|can we|could we|"
    r"let'?s|let us|go ahead and|"
    r"i want you to|i'?d like you to|i would like you to|i need you to)"
    r"[\s,!.:-]+)*"
)


def _normalize_owner_text(text: str) -> str:
    # Typographic apostrophes ("Let’s") come from macOS/phone keyboards.
    return text.replace("\u2019", "'").replace("\u2018", "'")


def owner_text_requests_profile_change(text: str, names: Iterable[str]) -> bool:
    """An actual edit imperative naming the target, not a mere name mention.

    Accepts natural requests such as “make lopdev's manager more concise” or
    “Can you please make marketer more concise?”, and covers policy fields.
    Anchoring at the (optionally introduced) imperative excludes “tell me how to
    change reviewer”, quotations and negations.
    """
    import re

    prefix = (
        _OWNER_LEAD
        + r"(?:update|change|edit|make|set|add|remove|rewrite|replace|create|revert|restore|"
        r"shorten|expand|revise|tighten|simplify|improve|tweak|adjust|refine|fix|rename|"
        r"set\s+up|tune)\s+"
        r"(?:(?:the|that|this|a|an|your|my|our)\s+)?"
        r"(?:(?:agent|team|skill|role|profile)\s+)?"
    )
    text = _normalize_owner_text(text)
    return any(
        re.match(prefix + re.escape(str(name)) + r"(?![\w-])", text, re.IGNORECASE)
        for name in names
        if name
    )


def owner_text_requests_profile_creation(text: str, kind: str) -> bool:
    """Explicit creation may let the model choose a new name, never an update.

    Limited to a creation request naming the kind (“Set up a team for
    launches”, “I need a new team marketing”, “Hey, make me a launch team”).
    An unrelated profile name mention, or a request about HOW to create one,
    cannot grant.
    """
    import re

    noun = {"agent": "(?:agent|role|specialist)", "team": "team", "skill": "skill"}[kind]
    return bool(
        re.match(
            _OWNER_LEAD + r"(?:create|make|build|add|set\s*up|spin\s+up|stand\s+up|put\s+together|"
            r"(?:i|we)\s+(?:need|want|'d like|would like))\s+"
            r"(?:(?:me|us|a|an|new|another|reusable|fresh)\s+)*"
            + r"(?:[\w-]+\s+){0,3}"
            + noun
            + r"\b",
            _normalize_owner_text(text),
            re.IGNORECASE,
        )
    )


def owner_text_assents(text: str) -> bool:
    """Whether an owner's short reply is plain assent ("ok", "lgtm, apply it").

    Used ONLY together with a binding to the proposal that was displayed before
    the text arrived (``Session.decide_profile_proposal``): assent alone names
    nothing. Hedges, negations, questions and counter-instructions are not
    assent, so "yes but change the tone" or "no, don't apply" never apply.
    """
    import re

    text = _normalize_owner_text(text).strip()
    if not text or len(text) > 120 or "?" in text:
        return False
    if re.search(
        r"\b(?:no|nope|not|don'?t|do not|never|wait|hold|stop|cancel|reject|but|however|"
        r"instead|except|without|rather|later)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return bool(
        re.match(
            r"^(?:yes|yep|yeah|yup|sure|ok|okay|k|approved?|accept(?:ed)?|confirm(?:ed)?|"
            r"go ahead|go for it|apply|do it|ship it|lgtm|looks good|sounds good|"
            r"perfect|great|please apply|please do)\b",
            text,
            re.IGNORECASE,
        )
    )


def owner_text_names_profile(text: str, names: Iterable[str]) -> bool:
    """Whether the user's own words name one of ``names`` as a whole word.

    A DETERMINISTIC NARROWING, not a judgement of intent: the owner-prompt path
    grants an account save only when the person's typed message mentions the
    profile, so an unrelated request ("fix the TUI bug") can never authorize an
    edit to a profile the user never spoke of. Failing it never refuses the
    write outright — it routes the call to the approval card instead.
    Case-insensitive; a hyphen or underscore inside a name is part of the word.
    """
    import re

    haystack = str(text or "")
    for raw in names:
        name = str(raw or "").strip()
        if not name:
            continue
        pattern = r"(?<![\w-])" + re.escape(name) + r"(?![\w-])"
        if re.search(pattern, haystack, flags=re.IGNORECASE):
            return True
    return False


#: Where a granted account save keeps the prior row, under the SESSION directory:
#: the backup belongs to the conversation that made the change, and the revert
#: call it advertises is only meaningful there.
PROFILE_BACKUPS_DIRNAME = "profile-backups"


def save_profile_backup(
    session_dir: str | None, payload: dict[str, Any], *, on_saved: Any = None
) -> str | None:
    """Persist ``payload`` (the prior row) and return its backup id.

    ``None`` when this session has no directory (an SDK host without a
    transcript): the save still lands, the receipt just cannot offer a revert.
    Written atomically so a crash never leaves a half backup a revert would trust.
    """
    import time
    from pathlib import Path

    if not session_dir:
        return None
    directory = Path(session_dir) / PROFILE_BACKUPS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    backup_id = f"{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
    body = dict(payload, backup_id=backup_id, created_at=time.time())
    _write_backup(directory / f"{backup_id}.json", body)
    if on_saved is not None:
        on_saved(body)
    return backup_id


def _write_backup(path: Any, body: dict[str, Any]) -> None:
    """Replace ``path`` atomically, readable by this user only (``mkstemp``'s 0600).

    One writer for the save and the later update: a plain ``write_text`` in the update
    took the umask's mode and left the prior row readable by other accounts.
    """
    import json
    import os
    import tempfile
    from pathlib import Path

    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=".backup-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(body, stream, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def update_profile_backup(session_dir: str | None, backup_id: str, **fields: Any) -> None:
    """Record the post-save revision on an existing backup (best effort)."""
    from pathlib import Path

    record = load_profile_backup(session_dir, backup_id)
    if record is None or not session_dir:
        return
    record.update(fields)
    _write_backup(Path(session_dir) / PROFILE_BACKUPS_DIRNAME / f"{backup_id}.json", record)


def load_profile_backup(session_dir: str | None, backup_id: str) -> dict[str, Any] | None:
    """The backup record, or ``None`` for an unknown/unreadable id.

    The id is a bare file stem: anything with a path separator or a dot prefix
    is refused, so a revert can only ever read this session's backups.
    """
    import json
    from pathlib import Path

    token = str(backup_id or "").strip()
    if not session_dir or not token or "/" in token or "\\" in token or token.startswith("."):
        return None
    path = Path(session_dir) / PROFILE_BACKUPS_DIRNAME / f"{token}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def mesh_backup_home(config_dir: Any) -> str:
    """The directory a MESH-replaced definition's backup lives under.

    A mirror update runs in the relay, which belongs to no conversation, so there
    is no session directory to keep the prior row in. It uses the same
    :func:`save_profile_backup` format one level up, beside the provenance index.
    """
    from pathlib import Path

    return str(Path(config_dir) / "network")


def find_profile_backup(
    session_dir: str | None, config_dir: Any, backup_id: str
) -> dict[str, Any] | None:
    """The backup a revert names: this conversation's own, else a mesh-replaced one.

    WHY THE SECOND PLACE IS SAFE TO READ: it widens only WHERE a record is found.
    The revert still checks the row's identity and revision against the record and
    still goes through the same consent as any account write.
    """
    record = load_profile_backup(session_dir, backup_id)
    if record is None and config_dir is not None:
        record = load_profile_backup(mesh_backup_home(config_dir), backup_id)
    return record


def definition_backup_payload(
    root: Any, kind: str, target_id: str, *, authorized_by: str
) -> dict[str, Any]:
    """The row on disk now, in the one backup shape ``op=revert`` reads.

    For writers that are not the agent/team tools themselves (an approved
    proposal, a mirror update), so none of them invents a second format.
    """
    if kind == "agent":
        from local_operator.agent_profiles import profile_from_agent
        from local_operator.agents import AgentRegistry
        from local_operator.hub_sync.definition import definition_revision

        registry = AgentRegistry(root, migrate=False)
        row = registry.get_agent(target_id)
        fields = dict(registry.definition_revision_fields(target_id))
        fields["saver"] = profile_from_agent(registry, row).saver
        return {
            "kind": "agent",
            "name": str(row.name),
            "id": target_id,
            "scope": "global",
            "row": row.model_dump(mode="json"),
            "instructions": registry.get_agent_system_prompt(target_id) or "",
            "definition_fields": fields,
            "base_revision": definition_revision("agent", target_id, fields),
            "authorized_by": authorized_by,
        }
    from local_operator.teams import TeamRegistry

    team = TeamRegistry(root).get_team(target_id)
    return {
        "kind": "team",
        "name": team.name,
        "id": target_id,
        "scope": "global",
        "row": team.model_dump(mode="json"),
        "base_revision": team_revision(team),
        "authorized_by": authorized_by,
    }


def definition_revision_on_disk(root: Any, kind: str, target_id: str) -> str:
    """The revision ``op=revert`` compares a backup's ``saved_revision`` with."""
    if kind == "agent":
        from local_operator.agent_profiles import profile_from_agent
        from local_operator.agents import AgentRegistry
        from local_operator.hub_sync.definition import definition_revision

        registry = AgentRegistry(root, migrate=False)
        fields = dict(registry.definition_revision_fields(target_id))
        fields["saver"] = profile_from_agent(registry, registry.get_agent(target_id)).saver
        return definition_revision("agent", target_id, fields)
    from local_operator.teams import TeamRegistry

    return team_revision(TeamRegistry(root).get_team(target_id))


def team_revision(team: Any) -> str:
    """The team row's definition revision (the agent's equivalent is the
    registry's ``definition_revision_fields``).

    The approval card
    and the backup bind to it, and the write/revert re-check it under the team
    registry's lock through ``update_team(precondition=...)``.
    """
    from local_operator.hub_sync.definition import definition_revision

    return definition_revision("team", str(team.id), team.model_dump(mode="json"))


async def durable_write_origin(context: Any, intent: "DurableWriteIntent") -> str | None:
    """The origin-only form of :func:`durable_write_decision` (existing callers)."""
    origin, _reason = await durable_write_decision(context, intent)
    return origin


def hub_pull_refusal(reason: str, ask_id: str = "") -> str:
    """Model-facing outcome of an unconsented org-hub pull (English by design).

    NEVER a CLI command addressed to the user: the people this reaches are often
    non-technical, and the old text sent them to ``lop agents sync``, which does
    not even touch skills. The remedy is always an ask or the user's own words.
    """
    if reason == "ask_queued":
        return (
            f"Asked the user to confirm this hub update (ask {ask_id}); nothing was "
            "changed yet. End your turn now. When their answer arrives, retry the same "
            "org_pull call: a yes lets it through, a 'Not now' means stop. Do not give "
            "them commands to run."
        )
    if reason == "declined":
        return (
            "The user chose not to update from the hub now, so nothing was changed. "
            "Do not retry unless they ask again."
        )
    if reason == "error":
        fault = getattr(reason, "fault", "")
        return (
            "The confirmation step failed before the user could answer"
            + (f" ({fault})" if fault else "")
            + ", so nothing was changed. Tell the user it failed; do not retry unchanged."
        )
    return (
        # No "say 'update my hub items'" hint any more: the owner's wording is
        # not consent (PR #3693 review R1); only an answered host ask is.
        "This run has no way to ask the user, so nothing was changed. Tell them you "
        "need their confirmation and will ask for it in a conversation they can "
        "answer. Do not give them commands to run."
    )


def durable_write_refusal(intent: "DurableWriteIntent", reason: str = "no_seam") -> str:
    """Why a tool-issued account write was refused, and the ONE next action.

    The reason is named rather than folded into "cannot ask": a host without an
    approval channel and a user who declined are different facts, and the second
    must not invite a retry of the same question. The remedy is ONE concrete
    surface for this intent — a menu of three vague ones made the model pick.

    The conversation-only retry is offered ONLY where it can succeed (round 3,
    U7): create and install choose their store, so retrying without scope lands
    in this conversation. Update and reset act on an EXISTING row, whose store
    the retry does not change — offering it there reproduced the same refusal
    byte for byte. Those two name the user-surface action instead. ``sync`` is
    account-only and has no conversation retry either.

    ``promote`` (S4) has no retry of ANY kind: the definition is already in this
    conversation, and what it asks for is a second copy elsewhere. Its remedy is
    the two surfaces that have the user in front of them — the desktop action and
    the TUI verb — so the refusal never implies the agent can do it alone.
    """
    article = "an" if intent.kind == "agent" else "a"
    if intent.operation == "hub_pull":
        return hub_pull_refusal(reason)
    if intent.operator_only:
        # Model-facing: never tell an unattended agent to retry the same
        # provider change in a less privileged-looking conversation scope.
        if reason == "declined":
            return "The operator declined the routing change; nothing was saved. Do not retry it."
        if reason in {"no_seam", "unavailable"}:
            return (
                "Couldn't ask the operator (no approval surface attached); nothing was saved. "
                "Ask on an attached surface."
            )
        return "The approval channel failed before the operator could answer; nothing was saved."
    if reason == "declined":
        return (
            f"the user declined to save this {intent.kind} for every conversation, so "
            "nothing in their account was changed. Do not retry this change."
        )
    if reason == "error":
        opening = (
            "the confirmation channel failed before the user could answer, so nothing "
            "in their account was changed."
        )
        fault = getattr(reason, "fault", "")
        if fault:
            # Named rather than masked: this is a fault in the run, NOT a host
            # that cannot ask, and the two have different next actions. A retry
            # of the same call is not one of them.
            opening += (
                f" The consent seam itself broke ({fault}), which is an internal fault "
                "rather than a refusal to ask: tell the user it failed and do not retry "
                "this call unchanged."
            )
    elif reason == "unavailable":
        fault = getattr(reason, "fault", "")
        # The owner-prompt path (``Session._authorize_account_profile_write``)
        # saves without a card when the user's own message names the profile;
        # that is the remedy worth naming, before the manual surfaces.
        opening = (
            f"this {intent.kind} change was not asked for in the user's own message, and "
            "no one is attached to approve it, so nothing in their account was changed. "
            f"The user can request the edit in their own local message, naming {intent.name!r}, "
            f"or review the proposed change in Agents → {intent.name}."
        )
    elif intent.operation == "promote":
        opening = (
            f"copying this {intent.kind} into the user's account is their decision, and "
            "this run has no way to ask."
        )
    else:
        opening = (
            f"saving {article} {intent.kind} for every conversation needs the user's "
            "confirmation, and this run has no way to ask."
        )
    if intent.operation == "promote":
        # The copy already exists HERE; what is missing is the user's own act on a
        # surface that can show them exactly what will be copied.
        noun = "/agent promote" if intent.kind == "agent" else "/team promote"
        # The remedy names only what exists: the TUI verb. Round 1 (U3) caught the
        # copy naming a desktop action no client draws; round 2 caught the
        # replacement sentence still hedging with "where that client offers one",
        # which is not a surface a user can find. The desktop ROUTE exists, but a
        # route is not an action the person in front of the account can take, and
        # a remedy that has to be qualified is not one.
        return (
            f"{opening} Ask them to run the TUI's `{noun} {intent.name}` verb "
            "themselves: it names exactly what will be copied, and it cannot be run "
            "on their behalf."
        )
    if intent.kind == "team":
        action = "the TUI `/team` form"
    elif intent.operation == "sync":
        action = "`lop agents sync`"
    else:
        action = "the TUI `/agent` form"
    if intent.operation in ("create", "install"):
        return (
            f"{opening} To keep it for THIS conversation only, retry without scope (or with "
            f"scope='session'). To change the user's account, ask them to use {action}."
        )
    return f"{opening} To change the user's account, ask them to use {action}."


class _ScopedAgentWrites:
    """The agent-registry write surface over ONE store.

    Reads are answered by the store it wraps, NOT by the composite on purpose: a
    create's name check has to see the rows of the store the new row will sit in.
    The composite's reads are the picker's view; this is the writer's view, and a
    global-scope write must not be refused because a conversation row happens to
    share the name.

    Writes take the OWNER's ``write_lock``, so a create's uniqueness check and the
    row it writes are one critical section, across both stores (see
    ``ScopedAgentRegistry.__init__``).
    """

    def __init__(self, owner: "ScopedAgentRegistry", scope: Scope) -> None:
        self._owner = owner
        self.scope: Scope = scope
        self._store = owner.session_registry if scope == "session" else owner.global_registry

    # -- reads: the wrapped store only ---------------------------------------
    def list_agents(self) -> list[Any]:
        return self._store.list_agents()

    def get_agent(self, agent_id: str) -> Any:
        return self._store.get_agent(agent_id)

    def get_agent_by_name(self, name: str) -> Any | None:
        return self._store.get_agent_by_name(name)

    def get_agent_system_prompt(self, agent_id: str) -> str:
        return self._store.get_agent_system_prompt(agent_id)

    def definition_revision_fields(self, agent_id: str) -> dict[str, Any]:
        return self._store.definition_revision_fields(agent_id)

    # -- writes --------------------------------------------------------------
    def set_agent_system_prompt(self, agent_id: str, system_prompt: str) -> None:
        with _write_section(self._owner):
            self._store.set_agent_system_prompt(agent_id, system_prompt)

    def create_agent(self, fields: Any) -> Any:
        with _write_section(self._owner):
            if self.scope == "session":
                # A conversation row SHADOWS the account's row of the same name,
                # so this create would silently change what `task(agent=<name>)`
                # launches here. Refuse and say both ways forward (design §3.2
                # "name collisions"); S4's promotion is the copy-in door, not a
                # create that looks like one.
                name = str(getattr(fields, "name", "") or "").strip()
                shadow = self._owner.global_registry.get_agent_by_name(name)
                if shadow is not None:
                    raise ValueError(shadow_refusal("agent", name, existing_scope="global"))
            return self._store.create_agent(fields)

    def save_agent(self, metadata: Any) -> Any:
        with _write_section(self._owner):
            return self._store.save_agent(metadata)

    def update_agent(self, agent_id: str, fields: Any, *, precondition: Any = None) -> Any:
        with _write_section(self._owner):
            return self._store.update_agent(agent_id, fields, precondition=precondition)

    def delete_agent(self, agent_id: str) -> None:
        with _write_section(self._owner):
            self._store.delete_agent(agent_id)

    def clone_agent(self, agent_id: str, new_name: str) -> Any:
        with _write_section(self._owner):
            return self._store.clone_agent(agent_id, new_name)


class _ScopedTeamWrites:
    """The team twin of :class:`_ScopedAgentWrites`."""

    def __init__(self, owner: "ScopedTeamRegistry", scope: Scope) -> None:
        self._owner = owner
        self.scope: Scope = scope
        self._store = owner.session_registry if scope == "session" else owner.global_registry

    def list_teams(self, *, recovery_wait: float | None = None) -> list[Any]:
        return self._store.list_teams(recovery_wait=recovery_wait)

    def get_team(self, team_id: str, *, recovery_wait: float | None = None) -> Any:
        return self._store.get_team(team_id, recovery_wait=recovery_wait)

    def get_team_by_name(self, name: str, *, recovery_wait: float | None = None) -> Any | None:
        return self._store.get_team_by_name(name, recovery_wait=recovery_wait)

    def create_team(self, fields: Any) -> Any:
        with _write_section(self._owner):
            if self.scope == "session":
                name = str(getattr(fields, "name", "") or "").strip()
                shadow = self._owner.global_registry.get_team_by_name(name)
                if shadow is not None:
                    raise ValueError(shadow_refusal("team", name, existing_scope="global"))
            return self._store.create_team(fields)

    def save_team(self, team: Any) -> Any:
        with _write_section(self._owner):
            return self._store.save_team(team)

    def update_team(self, team_id: str, fields: Any, *, precondition: Any = None) -> Any:
        with _write_section(self._owner):
            return self._store.update_team(team_id, fields, precondition=precondition)

    def delete_team(self, team_id: str) -> None:
        with _write_section(self._owner):
            self._store.delete_team(team_id)


class ScopedAgentRegistry:
    """Reads the session's agent store, then the global one; writes by owner.

    Duck-typed on purpose: every consumer already reaches a session's
    ``agent_registry`` through a small method surface (see
    ``local_operator.agent_profiles.resolve_profile`` and the ``agent`` tool).
    This class answers that surface and nothing else, so no caller has to know
    it is composite.
    """

    def __init__(
        self,
        global_registry: Any,
        session_registry: Any,
        *,
        scope_dir: Path,
    ) -> None:
        self.global_registry = global_registry
        self.session_registry = session_registry
        self.scope_dir = Path(scope_dir)
        # ONE create lock for BOTH scopes. Two subagents creating the same name
        # must not both pass the uniqueness check: the stores have their own
        # locks, but a session create also checks the GLOBAL store for a shadow,
        # and that check plus the write is one critical section across stores.
        self._write_lock = threading.RLock()
        self._stores: dict[Scope, _ScopedAgentWrites] = {
            scope: _ScopedAgentWrites(self, scope) for scope in SCOPES
        }

    def store_for(self, scope: Scope) -> "_ScopedAgentWrites":
        """The write adapter for ``scope`` — see :func:`scope_store`."""
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; use 'session' or 'global'.")
        return self._stores[scope]

    @property
    def write_lock(self) -> Any:
        """The cross-store lock every write adapter takes around a mutation."""
        return self._write_lock

    # -- facts existing callers derive from a registry --------------------------
    @property
    def config_dir(self) -> Path:
        """The GLOBAL root. Paths derived from it must stay machine-wide."""
        return Path(self.global_registry.config_dir)

    @property
    def agents_dir(self) -> Path:
        return Path(self.global_registry.agents_dir)

    def scope_of(self, agent: Any) -> Scope:
        """Which store owns ``agent``. Session wins on an id it holds."""
        return "session" if self._session_row(getattr(agent, "id", "")) is not None else "global"

    def agent_dir(self, agent_id: str) -> Path:
        """The directory of ``agent_id`` in the store that owns it."""
        if self._session_row(agent_id) is not None:
            return Path(self.session_registry.agents_dir) / str(agent_id)
        return self.global_registry.agent_dir(agent_id)

    # -- reads ----------------------------------------------------------------
    def list_agents(self) -> list[Any]:
        return list(self.session_registry.list_agents()) + list(self.global_registry.list_agents())

    def get_agent(self, agent_id: str) -> Any:
        row = self._session_row(agent_id)
        if row is not None:
            return row
        return self.global_registry.get_agent(agent_id)

    def get_agent_by_name(self, name: str) -> Any | None:
        row = self.session_registry.get_agent_by_name(name)
        if row is not None:
            return row
        return self.global_registry.get_agent_by_name(name)

    def get_agent_system_prompt(self, agent_id: str) -> str:
        if self._session_row(agent_id) is not None:
            return self.session_registry.get_agent_system_prompt(agent_id)
        return self.global_registry.get_agent_system_prompt(agent_id)

    def set_agent_system_prompt(self, agent_id: str, system_prompt: str) -> None:
        if self._session_row(agent_id) is not None:
            self.session_registry.set_agent_system_prompt(agent_id, system_prompt)
            return
        self.global_registry.set_agent_system_prompt(agent_id, system_prompt)

    def definition_revision_fields(self, agent_id: str) -> dict[str, Any]:
        if self._session_row(agent_id) is not None:
            return self.session_registry.definition_revision_fields(agent_id)
        return self.global_registry.definition_revision_fields(agent_id)

    def require_complete_metadata(self) -> None:
        """Strict on both stores; a scope that never wrote anything is empty.

        ``AgentRegistry.require_complete_metadata`` treats a MISSING agents dir
        as an unreadable registry. For a session scope that is the ordinary
        state of a conversation that never authored a role, so the session arm
        runs only when the directory exists; once it does, a broken row is
        strict like the global store.
        """
        self.global_registry.require_complete_metadata()
        if Path(self.session_registry.agents_dir).exists():
            self.session_registry.require_complete_metadata()

    def refresh_now(self) -> None:
        self.session_registry.refresh_now()
        self.global_registry.refresh_now()

    # -- writes: the SCOPE IS THE CALLER'S, never a default in here -----------
    # A default here would be the silent leak this module exists to prevent: a
    # caller that forgot to choose would write account-wide and look correct.
    def create_agent(self, fields: Any, *, scope: Scope) -> Any:
        return self.store_for(scope).create_agent(fields)

    def save_agent(self, metadata: Any) -> Any:
        with self._write_lock:
            return self._owner_for_id(getattr(metadata, "id", "")).save_agent(metadata)

    def update_agent(self, agent_id: str, fields: Any, *, precondition: Any = None) -> Any:
        with self._write_lock:
            return self._owner_for_id(agent_id).update_agent(
                agent_id, fields, precondition=precondition
            )

    def delete_agent(self, agent_id: str) -> None:
        with self._write_lock:
            self._owner_for_id(agent_id).delete_agent(agent_id)

    def clone_agent(self, agent_id: str, new_name: str) -> Any:
        with self._write_lock:
            return self._owner_for_id(agent_id).clone_agent(agent_id, new_name)

    # -- promotion: copy THIS conversation's role into the account (LOH-9 S4) --
    def promote(
        self,
        name: str,
        *,
        as_name: str | None = None,
        replace: bool = False,
        authorized_by: str | None = None,
        dry_run: bool = False,
    ) -> PromoteResult:
        """Copy the conversation role ``name`` into the account store.

        COPY, NOT MOVE: the conversation row is untouched, so this conversation
        keeps launching its own row (session-first resolution) while every other
        conversation gains the account copy. That is deliberate and the receipt
        says it, because a user who promotes and then chats here still sees the
        original — the copy is for everywhere ELSE.

        ``replace`` is the caller's confirmation that an existing account row of
        the target name may be overwritten. There is no separate confirmation
        flag here: the human answer lives on the surface that has one (the
        desktop body's ``confirm_replace``, the TUI's typed ``yes``, the tool's
        ``confirm_replace``), and faking it at this layer is exactly what the
        consent rule forbids.

        ``dry_run`` runs the SAME preflight (so a rehearsal refuses for the same
        reasons a real call would) and returns the plan with empty ids.

        Raises:
            KeyError: no such definition in this conversation or the account.
            ValueError: any preflight refusal; nothing was written.
            PromotionIncomplete: a write failed AND its rollback did not finish.
        """

        requested = str(name or "").strip()
        target = str(as_name or requested).strip()
        if not authorized_by:
            # Every promotion is attributable: the index row names the surface the
            # user acted on, and an account write with no origin is exactly what
            # the consent rule (and a later audit) cannot answer for.
            raise ValueError(
                "a promotion must name the surface that authorized it "
                "(surface:desktop, surface:tui, or a host consent origin)"
            )
        with _write_section(self):
            plan = self._promote_plan(requested, target, replace)
            source, prompt, existing = plan.source, plan.prompt, plan.existing
            # The index goes LAST, but its writability is a PREFLIGHT: discovering
            # an unwritable config root after creating the row would roll back
            # work that was otherwise fine.
            role_provenance.require_writable(self.config_dir)
            if dry_run:
                planned = {"kind": "agent", "name": target, "id": ""}
                return PromoteResult(
                    created=[] if existing is not None else [planned],
                    expanded=[],
                    replaced=[target] if existing is not None else [],
                    provenance_ids=[],
                    dry_run=True,
                )
            created: list[dict[str, Any]] = []
            replaced: list[str] = []
            undo: list[tuple[dict[str, Any], Callable[[], None]]] = []
            try:
                if existing is not None:
                    row = {"kind": "agent", "name": target, "id": existing.id}
                    # Registered AFTER the overwrite returns: a failed overwrite
                    # has already restored itself and raised, so there would be
                    # nothing here for an outer undo to do.
                    undo.append((row, self._overwrite_agent(existing, source, target, prompt)))
                    replaced.append(target)
                    record_id = str(existing.id)
                else:
                    row_id, step = self._create_agent(source, target, prompt)
                    row = {"kind": "agent", "name": target, "id": row_id}
                    undo.append((row, step))
                    created.append(row)
                    record_id = row_id
                provenance_ids = role_provenance.append_promotions(
                    self.config_dir,
                    [
                        {
                            "kind": "agent",
                            "id": record_id,
                            "name": target,
                            "source_session": _source_session_id(self),
                            "at": _now_iso(),
                            "authorized_by": authorized_by,
                            "replaced": target if existing is not None else None,
                        }
                    ],
                )
            except BaseException as error:
                remaining = _undo_all(undo)
                if remaining:
                    # Only when the OUTER undo left rows: with no outer remainder
                    # the caught exception already names its own stuck row, and
                    # re-wrapping it would replace that precise sentence with the
                    # generic one (MINOR-2 is about not LOSING a remainder, not
                    # about re-wording a complete one).
                    merged = _carried_remaining(error, remaining)
                    raise PromotionIncomplete(
                        _incomplete_message("agent", target, merged), merged
                    ) from None
                raise
            return PromoteResult(
                created=created,
                expanded=[],
                replaced=replaced,
                provenance_ids=provenance_ids,
            )

    def _promote_plan(self, requested: str, target: str, replace: bool) -> "_AgentPromotionPlan":
        """Every refusal a promotion can answer with, BEFORE its first write.

        Runs under the caller's write section: the collision check and the write
        must share one lock, or two promotions of the same name both pass it.
        Callers must therefore hold the AGENT composite's lock — a team promotion
        holds both composites' (see :meth:`ScopedTeamRegistry.promote`), because
        it plans and writes agent rows through this same planner.
        """

        from local_operator.agent_profiles import is_role, is_specialist

        source = self.session_registry.get_agent_by_name(requested)
        if source is None:
            if self.global_registry.get_agent_by_name(requested) is not None:
                raise ValueError(promote_already_available("agent", requested))
            raise KeyError(requested)
        if not (is_role(source) or is_specialist(source)):
            raise ValueError(
                f"an agent named {requested!r} exists in this conversation and is not a "
                "role or specialist, so there is nothing to promote."
            )
        if not target or any(char.isspace() or char in "/\\" for char in target):
            raise ValueError("Profile names cannot contain spaces or path separators")
        if target.casefold() != requested.casefold():
            other = self.session_registry.get_agent_by_name(target)
            if other is not None and other.id != source.id:
                # An account row under a name THIS conversation also holds is the
                # reverse of the S2 shadow rule and just as confusing: the new
                # copy exists everywhere except here.
                raise ValueError(shadow_refusal("agent", target, existing_scope="session"))
        existing = _account_agent_key(self.global_registry, target)
        if existing is not None and not replace:
            raise ValueError(promote_collision("agent", target))
        # Read once, before the first write: a prompt that cannot be read must
        # refuse the promotion rather than produce a copy that runs without it.
        prompt = self.session_registry.get_agent_system_prompt(source.id)
        return _AgentPromotionPlan(source=source, target=target, prompt=prompt, existing=existing)

    def _create_agent(
        self, source: Any, target: str, prompt: str
    ) -> tuple[str, Callable[[], None]]:
        """Write the account copy; a failure after the row landed removes it."""

        saved = self.global_registry.save_agent(_promoted_agent_row(source, target))
        try:
            self.global_registry.set_agent_system_prompt(saved.id, prompt)
        except BaseException as error:
            try:
                self.global_registry.delete_agent(saved.id)
            except Exception as rollback_error:  # noqa: BLE001 — reported below
                raise PromotionIncomplete(
                    f"copying {target!r} into your account wrote the row but not its "
                    f"instructions, and removing the row also failed ({rollback_error}); "
                    f"agent {saved.id} remains in your account.",
                    [
                        {
                            "kind": "agent",
                            "name": target,
                            "id": saved.id,
                            "error": str(rollback_error),
                        }
                    ],
                ) from error
            raise
        return saved.id, lambda: self.global_registry.delete_agent(saved.id)

    def _overwrite_agent(
        self, existing: Any, source: Any, target: str, prompt: str
    ) -> Callable[[], None]:
        """Replace the named account row in place and return its restore step.

        In place, so the row keeps its id — anything already pointing at it (a
        schedule, a roster, a client's open editor) keeps pointing at it. The
        snapshot is taken BEFORE the first write: after a failed prompt write the
        only readable copy of the user's old text is the one taken here.
        """

        old_prompt = self.global_registry.get_agent_system_prompt(existing.id)
        snapshot = _agent_edit_fields(existing)

        def restore() -> None:
            self.global_registry.update_agent(existing.id, snapshot)
            self.global_registry.set_agent_system_prompt(existing.id, old_prompt)

        try:
            self.global_registry.update_agent(existing.id, _agent_edit_fields(source, name=target))
            self.global_registry.set_agent_system_prompt(existing.id, prompt)
        except BaseException as error:
            try:
                restore()
            except Exception as rollback_error:  # noqa: BLE001 — reported below
                raise PromotionIncomplete(
                    f"overwriting agent {target!r} failed and restoring the previous "
                    f"definition also failed ({rollback_error}); agent {existing.id} may "
                    "now hold a mixture of both.",
                    [
                        {
                            "kind": "agent",
                            "name": target,
                            "id": str(existing.id),
                            "error": str(rollback_error),
                        }
                    ],
                ) from error
            raise
        return restore

    # -- helpers --------------------------------------------------------------
    def _session_row(self, agent_id: str) -> Any | None:
        if not agent_id:
            return None
        try:
            return self.session_registry.get_agent(str(agent_id))
        except KeyError:
            return None

    def _owner_for_id(self, agent_id: str) -> Any:
        return (
            self.session_registry
            if self._session_row(str(agent_id)) is not None
            else self.global_registry
        )


class ScopedTeamRegistry:
    """The team twin of :class:`ScopedAgentRegistry`."""

    def __init__(
        self,
        global_registry: Any,
        session_registry: Any,
        *,
        scope_dir: Path,
    ) -> None:
        self.global_registry = global_registry
        self.session_registry = session_registry
        self.scope_dir = Path(scope_dir)
        # See ``ScopedAgentRegistry.__init__``: one lock across both stores,
        # because a session create checks the global store for a shadow.
        self._write_lock = threading.RLock()
        self._stores: dict[Scope, _ScopedTeamWrites] = {
            scope: _ScopedTeamWrites(self, scope) for scope in SCOPES
        }

    def store_for(self, scope: Scope) -> "_ScopedTeamWrites":
        """The write adapter for ``scope`` — see :func:`scope_store`."""
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; use 'session' or 'global'.")
        return self._stores[scope]

    @property
    def write_lock(self) -> Any:
        """The cross-store lock every write adapter takes around a mutation."""
        return self._write_lock

    @property
    def config_dir(self) -> Path:
        return Path(self.global_registry.config_dir)

    @property
    def teams_dir(self) -> Path:
        return Path(self.global_registry.teams_dir)

    def scope_of(self, team: Any) -> Scope:
        return "session" if self._session_row(getattr(team, "id", "")) is not None else "global"

    # -- reads ----------------------------------------------------------------
    def refresh(self, *, recovery_wait: float | None = None) -> None:
        """Re-read both stores now, ignoring the snapshot interval (see
        :meth:`local_operator.teams.TeamRegistry.refresh`)."""
        for registry in (self.global_registry, self.session_registry):
            refresh = getattr(registry, "refresh", None)
            if callable(refresh):
                refresh(recovery_wait=recovery_wait)

    def list_teams(self, *, recovery_wait: float | None = None) -> list[Any]:
        return list(self.session_registry.list_teams(recovery_wait=recovery_wait)) + list(
            self.global_registry.list_teams(recovery_wait=recovery_wait)
        )

    def get_team(self, team_id: str, *, recovery_wait: float | None = None) -> Any:
        row = self._session_row(team_id)
        if row is not None:
            return row
        return self.global_registry.get_team(team_id, recovery_wait=recovery_wait)

    def get_team_by_name(
        self, name: str, *, recovery_wait: float | None = None, require_loaded: bool = False
    ) -> Any | None:
        row = self.session_registry.get_team_by_name(name, recovery_wait=recovery_wait)
        if row is not None:
            if not require_loaded:
                return row
            # An unloaded local shadow is unavailable, not permission to fall
            # back to a same-name account team with different authority.
            loaded = self.session_registry.get_team_by_name(
                name, recovery_wait=recovery_wait, require_loaded=True
            )
            return loaded if loaded is not None and loaded.id == row.id else None
        if not require_loaded:
            return self.global_registry.get_team_by_name(name, recovery_wait=recovery_wait)
        return self.global_registry.get_team_by_name(
            name, recovery_wait=recovery_wait, require_loaded=True
        )

    # -- writes: the SCOPE IS THE CALLER'S, never a default in here -----------
    def create_team(self, fields: Any, *, scope: Scope) -> Any:
        return self.store_for(scope).create_team(fields)

    def save_team(self, team: Any) -> Any:
        with self._write_lock:
            return self._owner_for_id(getattr(team, "id", "")).save_team(team)

    def update_team(self, team_id: str, fields: Any, *, precondition: Any = None) -> Any:
        with self._write_lock:
            return self._owner_for_id(team_id).update_team(
                team_id, fields, precondition=precondition
            )

    def delete_team(self, team_id: str) -> None:
        with self._write_lock:
            self._owner_for_id(team_id).delete_team(team_id)

    # -- promotion: copy THIS conversation's team, closure included (S4) ------
    def promote(
        self,
        name: str,
        *,
        as_name: str | None = None,
        replace: bool = False,
        authorized_by: str | None = None,
        agents: Any = None,
        dry_run: bool = False,
    ) -> PromoteResult:
        """Copy the conversation team ``name`` into the account store.

        A team is not usable from another conversation unless its session-scoped
        MEMBERS are there too: a roster naming a role that exists only in the
        origin conversation resolves here and breaks there. So the roster is
        walked through the LAUNCH resolver and every conversation-scoped member —
        and nested conversation team — is copied in the same call, bounded by
        ``teams.MAX_ORG_DEPTH`` and :data:`MAX_PROMOTION_ROWS`. Account rows and
        packaged starters are REUSED: they already resolve everywhere.

        ``agents`` is the agent composite that overlays the SAME conversation.
        It is required: without it the roster cannot be resolved, and resolving
        it against the account store alone would silently pass a team that breaks
        elsewhere.

        All-or-nothing across the whole set: every write is preflighted first,
        and a failure deletes exactly the rows this call created, in reverse.
        Raises exactly what :meth:`ScopedAgentRegistry.promote` documents.
        """

        if agents is None:
            raise ValueError(
                "promoting a team needs this conversation's agent registry: its roster "
                "members must be resolved, and conversation-scoped ones copied, in the "
                "same call"
            )
        if not authorized_by:
            raise ValueError(
                "a promotion must name the surface that authorized it "
                "(surface:desktop, surface:tui, or a host consent origin)"
            )
        from local_operator.teams import validate_team_name

        requested = str(name or "").strip()
        # BOTH composites' write locks, in the order team -> agent.
        #
        # A team promotion writes AGENT rows (its conversation-scoped members)
        # through the agent composite's private writers, and those deliberately
        # take no lock of their own. Holding only the TEAM lock left the member
        # preflight and an `agent promote` (which takes only the AGENT lock) able
        # to pass the same name as free and both write it; `save_agent` has no
        # uniqueness guard, so the result was two account rows with one name and
        # a resolver that returns whichever it finds first (agent review round
        # 1, MAJOR-1).
        #
        # The ORDER is fixed team -> agent because it is the only path that ever
        # holds both: an agent write takes the agent lock alone and a team write
        # takes the team lock alone, so no caller can hold agent and wait for
        # team. A fixed order is what keeps that true.
        with _write_section(self), _write_section(agents):
            source = self.session_registry.get_team_by_name(requested)
            if source is None:
                if self.global_registry.get_team_by_name(requested) is not None:
                    raise ValueError(promote_already_available("team", requested))
                raise KeyError(requested)
            target = validate_team_name(str(as_name or requested).strip())
            if target.casefold() != requested.casefold():
                other = self.session_registry.get_team_by_name(target)
                if other is not None and other.id != source.id:
                    raise ValueError(shadow_refusal("team", target, existing_scope="session"))
            existing = self.global_registry.get_team_by_name(target)
            if existing is not None and str(existing.name).casefold() != target.casefold():
                # The target resolves only through another team's ALIAS. A replace
                # would RENAME that row out from under the key its own users know,
                # which is not what the confirmation promised. The sentence names
                # the key and its owner: the generic one would claim a team of the
                # target name exists and advise a replace that refuses identically.
                raise ValueError(promote_alias_target_collision(target, str(existing.name)))
            # A SOURCE alias that the account already resolves is not a team of
            # the target name: renaming the target (`as`) or replacing it both
            # leave the carried alias in place and refuse identically. The hit
            # names the alias and its owner so the sentence can offer the one edit
            # that moves the key (agent review round 1, MINOR-2).
            hit = _account_team_key_hit(
                self.global_registry,
                target,
                list(source.aliases or []),
                skip_id=str(existing.id) if existing is not None else None,
            )
            if hit is not None:
                alias, owner = hit
                raise ValueError(
                    promote_source_alias_collision(source.name, alias, str(owner.name))
                )
            if existing is not None and not replace:
                raise ValueError(promote_collision("team", target))

            member_rows, nested_teams = _team_promotion_plan(agents, self, source)
            # Preflight the whole closure BEFORE the first write. The agent
            # composite's own planner answers the collision/shadow/readability
            # questions, so a member is judged by exactly the rule a direct
            # promote of it would be — one rule, one sentence.
            # A MEMBER that collides is answered with THIS team's verb: the
            # generic sentence advises promoting the colliding row directly,
            # which replaces the member and still leaves the team unpromoted
            # (QA round 2, Q-M1).
            agent_plans = []
            for row in member_rows:
                if _account_agent_key(agents.global_registry, row.name) is not None and not replace:
                    raise ValueError(promote_member_collision(source.name, "agent", row.name))
                agent_plans.append(agents._promote_plan(row.name, row.name, replace))
            team_plans: list[tuple[Any, str, Any | None]] = []
            for nested in nested_teams:
                member_target = validate_team_name(str(nested.name))
                member_existing = self.global_registry.get_team_by_name(member_target)
                if member_existing is not None and (
                    str(member_existing.name).casefold() != member_target.casefold()
                ):
                    # This name resolves only through ANOTHER row's alias. A
                    # confirmed replace would RENAME that row out from under the
                    # key its own users know — the hazard the top-level target
                    # refuses, and the nested branch must not be the one path that
                    # performs it (agent review remediation, BLOCKER). Refused on
                    # the rehearsal and the confirmed call alike.
                    raise ValueError(
                        promote_nested_alias_collision(
                            source.name, member_target, member_target, str(member_existing.name)
                        )
                    )
                if member_existing is not None and not replace:
                    raise ValueError(promote_member_collision(source.name, "team", member_target))
                # An alias the account already resolves is NOT a team of this
                # name, and the generic sentence would send the user to replace
                # `inner` — a name-keyed row — which leaves the alias collision
                # untouched and reproduces itself (agent review, MINOR-2). The hit
                # therefore names the KEY: the name key cannot be the one found
                # here, because the branch above either resolved it or skipped
                # the row a confirmed replace is about to overwrite.
                hit = _account_team_key_hit(
                    self.global_registry,
                    member_target,
                    list(nested.aliases or []),
                    skip_id=str(member_existing.id) if member_existing is not None else None,
                )
                if hit is not None:
                    alias, owner = hit
                    raise ValueError(
                        promote_nested_alias_collision(
                            source.name, member_target, alias, str(owner.name)
                        )
                    )
                team_plans.append((nested, member_target, member_existing))
            role_provenance.require_writable(self.config_dir)

            # ``created`` is what the call would CREATE, exactly as the committed
            # result's list is: a row in ``replaced`` is not also a creation, or
            # a rehearsal would tell the user it is making a copy of something it
            # is about to overwrite (agent review round 1, MINOR-3's confirmation
            # quality — the desktop client builds its sentence from this plan).
            planned: list[dict[str, Any]] = [
                {"kind": "agent", "name": plan.target, "id": ""}
                for plan in agent_plans
                if plan.existing is None
            ] + [
                {"kind": "team", "name": plan[1], "id": ""}
                for plan in team_plans
                if plan[2] is None
            ]
            if existing is None:
                planned.append({"kind": "team", "name": target, "id": ""})
            if dry_run:
                return PromoteResult(
                    created=planned,
                    expanded=[
                        row["name"]
                        for row in planned
                        if not (row["kind"] == "team" and row["name"] == target)
                    ],
                    replaced=[
                        *[plan.target for plan in agent_plans if plan.existing is not None],
                        *[plan[1] for plan in team_plans if plan[2] is not None],
                        *([target] if existing is not None else []),
                    ],
                    provenance_ids=[],
                    dry_run=True,
                )

            created: list[dict[str, Any]] = []
            replaced: list[str] = []
            records: list[dict[str, Any]] = []
            undo: list[tuple[dict[str, Any], Callable[[], None]]] = []
            try:
                # Members first: a team row must never be published pointing at a
                # role another conversation cannot resolve yet.
                for plan in agent_plans:
                    member_target = plan.target
                    if plan.existing is not None:
                        row = {"kind": "agent", "name": member_target, "id": plan.existing.id}
                        undo.append(
                            (
                                row,
                                agents._overwrite_agent(
                                    plan.existing, plan.source, member_target, plan.prompt
                                ),
                            )
                        )
                        replaced.append(member_target)
                        row_id = str(plan.existing.id)
                        replaced_name: str | None = member_target
                    else:
                        row_id, step = agents._create_agent(plan.source, member_target, plan.prompt)
                        row = {"kind": "agent", "name": member_target, "id": row_id}
                        undo.append((row, step))
                        created.append(row)
                        replaced_name = None
                    records.append(
                        {
                            "kind": "agent",
                            "id": row_id,
                            "name": member_target,
                            "source_session": _source_session_id(self),
                            "at": _now_iso(),
                            "authorized_by": authorized_by,
                            "replaced": replaced_name,
                        }
                    )
                for nested, member_target, member_existing in team_plans:
                    if member_existing is not None:
                        row = {"kind": "team", "name": member_target, "id": member_existing.id}
                        undo.append(
                            (row, self._overwrite_team(member_existing, nested, member_target))
                        )
                        replaced.append(member_target)
                        row_id = str(member_existing.id)
                        replaced_name = member_target
                    else:
                        saved, step = self._create_team(nested, member_target)
                        row = {"kind": "team", "name": member_target, "id": saved.id}
                        undo.append((row, step))
                        created.append(row)
                        row_id = saved.id
                        replaced_name = None
                    records.append(
                        {
                            "kind": "team",
                            "id": row_id,
                            "name": member_target,
                            "source_session": _source_session_id(self),
                            "at": _now_iso(),
                            "authorized_by": authorized_by,
                            "replaced": replaced_name,
                        }
                    )
                if existing is not None:
                    row = {"kind": "team", "name": target, "id": existing.id}
                    undo.append((row, self._overwrite_team(existing, source, target)))
                    replaced.append(target)
                    root_id = str(existing.id)
                    root_replaced: str | None = target
                else:
                    saved, step = self._create_team(source, target)
                    row = {"kind": "team", "name": target, "id": saved.id}
                    undo.append((row, step))
                    created.append(row)
                    root_id = saved.id
                    root_replaced = None
                records.append(
                    {
                        "kind": "team",
                        "id": root_id,
                        "name": target,
                        "source_session": _source_session_id(self),
                        "at": _now_iso(),
                        "authorized_by": authorized_by,
                        "replaced": root_replaced,
                    }
                )
                provenance_ids = role_provenance.append_promotions(self.config_dir, records)
            except BaseException as error:
                remaining = _undo_all(undo)
                if remaining:
                    # Only when the OUTER undo left rows: with no outer remainder
                    # the caught exception already names its own stuck row, and
                    # re-wrapping it would replace that precise sentence with the
                    # generic one (MINOR-2 is about not LOSING a remainder, not
                    # about re-wording a complete one).
                    merged = _carried_remaining(error, remaining)
                    raise PromotionIncomplete(
                        _incomplete_message("team", target, merged), merged
                    ) from None
                raise
            return PromoteResult(
                created=created,
                expanded=[
                    row["name"]
                    for row in created
                    if not (row["kind"] == "team" and row["name"] == target)
                ],
                replaced=replaced,
                provenance_ids=provenance_ids,
            )

    def _create_team(self, source: Any, target: str) -> tuple[Any, Callable[[], None]]:
        """Write the account copy; a failure after the row landed removes it."""

        saved = self.global_registry.create_team(_team_edit_fields(source, name=target))
        return saved, lambda: self.global_registry.delete_team(saved.id)

    def _overwrite_team(self, existing: Any, source: Any, target: str) -> Callable[[], None]:
        """Replace the named account team in place and return its restore step.

        The snapshot carries BOTH briefs (``get_team_by_name`` hydrates them), and
        it is taken before the first write: ``update_team`` rewrites the fields and
        both brief files in one publication, so a failure inside it can only be
        undone from a copy taken here.
        """

        snapshot = _team_edit_fields(existing, name=existing.name)

        def restore() -> None:
            self.global_registry.update_team(existing.id, snapshot)

        try:
            self.global_registry.update_team(existing.id, _team_edit_fields(source, name=target))
        except BaseException as error:
            try:
                restore()
            except Exception as rollback_error:  # noqa: BLE001 — reported below
                raise PromotionIncomplete(
                    f"overwriting team {target!r} failed and restoring the previous "
                    f"definition also failed ({rollback_error}); team {existing.id} may "
                    "now hold a mixture of both.",
                    [
                        {
                            "kind": "team",
                            "name": target,
                            "id": str(existing.id),
                            "error": str(rollback_error),
                        }
                    ],
                ) from error
            raise
        return restore

    # -- helpers --------------------------------------------------------------
    def _session_row(self, team_id: str) -> Any | None:
        if not team_id:
            return None
        try:
            return self.session_registry.get_team(str(team_id))
        except KeyError:
            return None

    def _owner_for_id(self, team_id: str) -> Any:
        return (
            self.session_registry
            if self._session_row(str(team_id)) is not None
            else self.global_registry
        )


def scope_agent_registry(global_registry: Any, session_dir: str | Path) -> Any:
    """Wrap ``global_registry`` with the session store in ``session_dir``.

    Idempotent: an already-scoped registry is returned unchanged, so a subagent
    that inherits its parent's registry cannot nest a second scope.
    """
    if global_registry is None:
        return None
    if getattr(global_registry, "scope_dir", None) is not None:
        return global_registry

    from local_operator.agents import AgentRegistry

    root = scope_dir_for(session_dir)
    # ``initialize=False``/``migrate=False``: reading a scope must not create
    # directories or run the global store's legacy migrations. ``save_agent``
    # makes the tree on the first real write.
    session_registry = AgentRegistry(root, initialize=False, migrate=False)
    return ScopedAgentRegistry(global_registry, session_registry, scope_dir=root)


def scope_team_registry(global_registry: Any, session_dir: str | Path) -> Any:
    """The team twin of :func:`scope_agent_registry`."""
    if global_registry is None:
        return None
    if getattr(global_registry, "scope_dir", None) is not None:
        return global_registry

    from local_operator.teams import TeamRegistry

    root = scope_dir_for(session_dir)
    # TeamRegistry is already mkdir-free; a missing ``teams/`` is "no teams".
    session_registry = TeamRegistry(root)
    return ScopedTeamRegistry(global_registry, session_registry, scope_dir=root)


def scope_session_registries(
    agent_registry: Any,
    team_registry: Any,
    session_dir: str | Path,
) -> tuple[Any, Any]:
    """Both composites for one session, or the already-scoped pair unchanged."""
    if getattr(agent_registry, "scope_dir", None) is not None:
        return agent_registry, team_registry
    return (
        scope_agent_registry(agent_registry, session_dir),
        scope_team_registry(team_registry, session_dir),
    )


# ---------------------------------------------------------------------------
# Promotion: copy a conversation definition into the account (LOH-9 S4)
# ---------------------------------------------------------------------------

#: The most definitions ONE promotion may create. A team expands into the
#: session-scoped roles and nested session teams its roster needs, so its
#: closure is bounded here as well as by ``teams.MAX_ORG_DEPTH``: depth alone
#: does not bound a WIDE roster of nested teams, each with its own roster.
#: A team row caps its own slots, so 50 is far past any real team and far below
#: anything that would hold the write lock across an unbounded walk.
MAX_PROMOTION_ROWS = 50


@dataclass(frozen=True)
class PromoteResult:
    """What one promotion did — or, with ``dry_run``, would do.

    ``created`` names every row this call wrote, kind by kind. ``expanded`` is
    the subset a TEAM needed (its conversation-scoped members and nested teams),
    which is what a receipt lists so the user knows the copy is not just one row.
    ``replaced`` names the account rows an authorised ``replace`` overwrote —
    exactly what the confirmation promised to overwrite.
    ``provenance_ids`` are the definition ids recorded in the device index, one
    per created or replaced row, so a receipt can be joined to the index.

    A dry run fills the same names with EMPTY ids and no provenance ids: it is
    the rehearsal a surface shows before it asks for confirmation, and it must
    be impossible to mistake for a write.
    """

    created: list[dict[str, Any]]
    expanded: list[str]
    replaced: list[str]
    provenance_ids: list[str]
    dry_run: bool = False


class PromotionIncomplete(ValueError):
    """Some of a promotion's rows could not be rolled back after a failure.

    Raised ONLY when the undo itself failed, and then INSTEAD of the original
    error: the caller must report what is left in the account, because a clean
    failure that left rows behind is exactly the silent partial promotion this
    transaction exists to prevent.
    """

    def __init__(self, message: str, remaining: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.remaining = remaining


@dataclass(frozen=True)
class _AgentPromotionPlan:
    """One role's preflighted copy: what to read, where it lands, what it replaces."""

    source: Any
    target: str
    prompt: str
    existing: Any | None


def promote_missing(kind: str, name: str) -> str:
    """The refusal for a name the conversation does not hold.

    Mirrors the tool's own not-found sentence (``agent_tool._op_show``), because
    a user who mistypes a promote sees the same two-store explanation an ``agent
    show`` would give — and promotion's extra fact, that only the conversation
    that holds a definition can copy it, is what makes the message actionable.
    """

    noun = "role or specialist" if kind == "agent" else "team"
    return (
        f"no {noun} named {name!r} in this conversation or your account. Only the "
        "conversation that holds a definition can promote it, and a definition "
        "created in another conversation is not visible here; a fork of this "
        "conversation starts with a copy of its definitions."
    )


def promote_already_available(kind: str, name: str) -> str:
    """The refusal for a name that resolves only in the account store."""

    return (
        f"{name!r} is already in your account, so every conversation can use it. "
        "There is nothing to promote."
    )


def promote_member_collision(team: str, kind: str, name: str) -> str:
    """The refusal for a member of a team promotion that already exists.

    The generic :func:`promote_collision` sentence tells the user how to promote
    the colliding row directly. During a TEAM promotion that advice is wrong: it
    replaces the member and still leaves the team unpromoted, so following it
    reproduces the same refusal on the next attempt (QA round 2, Q-M1). The
    remedy here is the team's own verb, which replaces the team and its
    colliding members in one confirmed call.

    No alternate-name remedy is offered: ``as_name`` renames the TEAM, not its
    members, and a member's name is the key its rosters and nested teams
    reference. `/team promote pod as pod2` therefore hits this identical refusal
    and writes nothing (agent review, MINOR-1), so suggesting a rename here
    would be a second remedy that cannot happen.
    """

    article = "an" if kind == "agent" else "a"
    return (
        f"promoting team {team!r} needs its {kind} {name!r}, and your account already "
        f"has {article} {kind} named {name!r}, so copying would overwrite it; nothing "
        f"was promoted. Confirm with `/team promote {team} replace` — that replaces "
        "the team and its colliding members together."
    )


def promote_alias_target_collision(name: str, owner: str) -> str:
    """The refusal for a target NAME the account resolves only through an alias.

    :func:`promote_collision` would say the account has a team of that name and
    advise replacing it — both false: no row bears the name, and a replace of it
    finds nothing to overwrite and refuses identically. Renaming the alias-owning
    row is exactly what a confirmation of THIS command cannot authorize, so the
    sentence names the key, its owner, and the one edit that moves it.
    """

    return (
        f"your account has no team named {name!r}; that key is an alias of "
        f"{owner!r}, so promoting would rename {owner!r} out from under the name "
        "its own users know, and nothing was promoted. Rename or drop that alias "
        f"on {owner!r} (`/team edit {owner}`), then promote again."
    )


def promote_source_alias_collision(team: str, alias: str, owner: str) -> str:
    """The refusal for a SOURCE alias the account already resolves.

    :func:`promote_collision` would name the target, which is free: the
    collision is an alias the copy CARRIES, and neither `as` nor `replace`
    drops it, so both advised paths refuse identically. The sentence names the
    alias and the edit that actually moves it.
    """

    return (
        f"promoting team {team!r} would carry its alias {alias!r} into the account, "
        f"but your account's team {owner!r} already answers to {alias!r}; the copy "
        "would make that key ambiguous, and nothing was promoted. Rename or drop "
        f"that alias on either team (`/team edit {team}` or `/team edit {owner}`), "
        "then promote again."
    )


def promote_nested_alias_collision(team: str, member: str, key: str, owner: str) -> str:
    """The refusal for a nested team whose key the account already resolves.

    Two shapes reach it. The nested team may CARRY an alias the account already
    resolves, in which case the generic :func:`promote_collision` sentence names
    the nested team as if the account held it by name and advises replacing that
    name — false, because ``replace`` skips only the row whose NAME matches. Or
    the nested NAME may resolve only through ANOTHER row's alias, in which case a
    confirmed replace would rename that row out from under the key its own users
    know (the top-level path refuses exactly that). Both are refusals, and both
    remedies are an alias edit — the only change that can move the key.
    """

    if key.casefold() == member.casefold():
        detail = (
            f"your account's team {owner!r} already answers to {key!r} as an alias, so "
            f"a copy named {member!r} would leave two rows behind one key"
        )
        remedy = (
            f"Rename or drop that alias on {owner!r} (`/team edit {owner}`), then promote again."
        )
    else:
        detail = (
            f"your account's team {owner!r} already answers to {key!r}, which this "
            f"conversation's team {member!r} carries as an alias; copying would make "
            "that key ambiguous"
        )
        remedy = (
            "Rename or drop that alias on either team "
            f"(`/team edit {member}` or `/team edit {owner}`), then promote again."
        )
    return (
        f"promoting team {team!r} needs its team {member!r}, but {detail}; nothing "
        f"was promoted. {remedy}"
    )


def promote_collision(kind: str, name: str) -> str:
    """The refusal for a target name the account already holds.

    Names the two ways forward rather than only the conflict: overwriting a
    user-owned definition is a decision the user makes, and copying under
    another name is the non-destructive answer when they did not mean THAT row.
    """

    verb = "/agent promote" if kind == "agent" else "/team promote"
    article = "an" if kind == "agent" else "a"
    return (
        f"your account already has {article} {kind} named {name!r}, so promoting would "
        "overwrite it; nothing was copied. Confirm the overwrite (the desktop promote "
        f"request's `confirm_replace`, or `{verb} {name} replace` in the TUI) and "
        "retry, or promote under another name."
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _source_session_id(owner: Any) -> str:
    """The session id whose conversation store a composite overlays.

    ``scope_dir`` is ``<session dir>/roles`` and a session directory is named by
    its id (``session_factory`` builds from ``transcript_dir.name``), so the
    parent's name IS the id — no second field to keep in step.
    """

    return Path(owner.scope_dir).parent.name


def _promoted_agent_row(source: Any, target: str) -> Any:
    """The account row for ``source`` under ``target`` — verbatim, new identity.

    A TRANSPORTED copy rather than a new ``AgentEditFields``: the row's tags are
    the role's kind and policy (``role:``, ``class:``, ``seed:``, ``hub:``,
    ``tools:``, ``effort:``, ``delegate:``), so re-deriving them from a tool
    payload — what ``write_profile`` does for an authored create — would drop
    exactly the policy that makes the copy behave like the original.

    Per-copy identity and CHAT state are the only fields reset: ``id``,
    ``created_date``, and the last-message pair. The conversation that authored
    the source keeps its own row and history; the account copy starts with its
    own empty ones.
    """

    now = datetime.now(timezone.utc)
    return source.model_copy(
        update={
            "id": str(uuid.uuid4()),
            "name": target,
            "created_date": now,
            "last_message": "",
            "last_message_datetime": now,
        }
    )


def _agent_edit_fields(row: Any, *, name: str | None = None) -> Any:
    """Every DEFINITION field of ``row`` as edit fields, for an overwrite.

    ``replace`` has to overwrite a user-owned row in place (its id, and anything
    pointing at it, must survive), so it needs the fields rather than a copied
    ``AgentData``. Nothing is left None: this is a whole-definition replacement,
    and a None would mean "leave the old value", which is the one outcome the
    confirmation did not promise.
    """

    from local_operator.agents import AgentEditFields

    return AgentEditFields(
        name=name or row.name,
        label=row.label or "",
        security_prompt=row.security_prompt,
        hosting=row.hosting,
        model=row.model,
        suggested_model=row.suggested_model,
        suggested_effort=row.suggested_effort,
        description=row.description,
        tags=list(row.tags or []),
        categories=list(row.categories or []),
        # Conversation state, not definition: a `replace` overwrites what the
        # definition IS and leaves the row's own chat state alone.
        last_message=None,
        temperature=row.temperature,
        top_p=row.top_p,
        top_k=row.top_k,
        max_tokens=row.max_tokens,
        stop=list(row.stop) if row.stop is not None else None,
        frequency_penalty=row.frequency_penalty,
        presence_penalty=row.presence_penalty,
        seed=row.seed,
        current_working_directory=row.current_working_directory,
    )


def _team_edit_fields(row: Any, *, name: str) -> Any:
    """Every definition field of ``row`` as edit fields, briefs included.

    ``create_team`` is the only writer that treats supplied briefs as
    authoritative for an id this registry has not loaded (``save_team``'s rule is
    the opposite, deliberately), so a CREATE must go through it — passing a
    transported ``Team`` would publish a row whose briefs are empty.
    """

    from local_operator.teams import TeamEditFields

    return TeamEditFields(
        name=name,
        description=row.description,
        manager=row.manager,
        members=list(row.members),
        label=row.label,
        aliases=list(row.aliases or []),
        instructions=row.instructions,
        project=row.project,
        model_suggestion=row.model_suggestion,
    )


def _account_agent_key(registry: Any, name: str) -> Any | None:
    """The account agent whose name key equals ``name``, if any.

    Casefolded, because that is how the resolver's shadow rule compares names: a
    ``Coder`` in the account and a ``coder`` promoted from a conversation would
    be two rows a picker cannot tell apart.
    """

    wanted = str(name or "").strip().casefold()
    for row in registry.list_agents():
        if str(getattr(row, "name", "") or "").strip().casefold() == wanted:
            return row
    return None


def _account_team_key_hit(
    registry: Any, name: str, aliases: list[str], *, skip_id: str | None = None
) -> tuple[str, Any] | None:
    """The first candidate KEY the account resolves, with the team it reaches.

    A collision refusal must name the exact KEY: a team's alias collision is not
    a team of that name, and a sentence naming the target sends the user to a
    rename or replace that cannot clear an alias another row owns (agent review,
    MINOR-2). ``skip_id`` exempts the row a confirmed ``replace`` is about to
    overwrite: its former keys are replaced by this very write, so it cannot
    collide with itself.
    """

    for key in [name, *aliases]:
        found = registry.get_team_by_name(key)
        if found is not None and str(found.id) != str(skip_id or ""):
            return key, found
    return None


def _carried_remaining(
    error: BaseException, remaining: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The rows BOTH failures left behind, de-duplicated by row identity.

    A nested failure names its own stuck row in ``PromotionIncomplete.remaining``
    (the create's rollback did not finish), and that row is not in the outer undo
    list — the create raised before registering a step — so rebuilding the
    message from the outer list alone silently dropped it (review round 1,
    MINOR-2). Identity is ``(kind, id)``: the same row can only be named once.
    """

    carried = list(getattr(error, "remaining", ()) or ())
    if not carried:
        return remaining
    merged = list(remaining)
    seen = {(str(row.get("kind")), str(row.get("id"))) for row in merged}
    for row in carried:
        key = (str(row.get("kind")), str(row.get("id")))
        if key not in seen:
            merged.append(row)
            seen.add(key)
    return merged


def _undo_all(undo: list[tuple[dict[str, Any], Callable[[], None]]]) -> list[dict[str, Any]]:
    """Run the rollback steps in REVERSE, returning the ones that failed.

    A failing step must not stop the rest: one stuck row is not a reason to
    leave every later row behind. Each entry pairs the ROW it undoes with its
    step, so the returned remainder names what is still in the account rather
    than an index the caller cannot interpret.
    """

    remaining: list[dict[str, Any]] = []
    for row, step in reversed(undo):
        try:
            step()
        except Exception as error:  # noqa: BLE001 — reported, never swallowed silently
            remaining.append({**row, "error": str(error)})
    return remaining


def _incomplete_message(kind: str, name: str, remaining: list[dict[str, Any]]) -> str:
    """Name the rows a failed rollback could not remove.

    A count is not enough: the operator has to find them in the store, so the
    sentence lists them by name and the exception carries the ids in
    ``PromotionIncomplete.remaining``.
    """

    rows = ", ".join(f"{row.get('kind', kind)} {row.get('name', '?')!r}" for row in remaining)
    return (
        f"promoting {kind} {name!r} failed AND its rollback did not finish: {rows} may "
        "still be in your account. Review the account store before retrying; nothing "
        "here reported success."
    )


def _team_promotion_plan(agents: Any, teams: Any, source: Any) -> tuple[list[Any], list[Any]]:
    """The conversation rows a team's copy needs, resolved through the LAUNCH resolver.

    Returns ``(agent_rows, nested_team_rows)``. The walk is exactly the one a
    launch performs (``desktop_profiles.validate_target``): ``profile_detail``
    per manager/member with the same ``MAX_ORG_DEPTH`` bound and the same cycle
    refusal. A preflight that used store membership instead would refuse a
    roster naming a PACKAGED STARTER that simply is not installed yet — a seed is
    resolvable everywhere, so it needs no copy and must not block the promotion.

    A member counts as needing promotion exactly when the resolver says its row
    lives in THIS conversation (``scope == "session"``); everything else — an
    account row, a packaged seed — already resolves in another conversation and
    is reused.
    """

    from local_operator.server.utils.desktop_profiles import profile_detail
    from local_operator.teams import MAX_ORG_DEPTH

    agent_rows: list[Any] = []
    nested_teams: list[Any] = []
    seen_agents: set[str] = set()
    seen_teams: set[str] = set()

    def visit(team: Any, ancestors: tuple[str, ...]) -> None:
        slots = [team.manager, *(m.role for m in team.members if m.kind != "team")]
        for slot in slots:
            try:
                detail = profile_detail(agents, slot, detail=False)
            except KeyError:
                raise ValueError(
                    f"the roster of {team.name!r} names {slot!r}, which does not resolve "
                    "to a role, specialist or packaged starter; the copy would be broken "
                    "in another conversation, so nothing was promoted."
                ) from None
            if detail.get("scope") != "session":
                continue
            row = agents.session_registry.get_agent_by_name(str(detail["name"]))
            if row is None:  # pragma: no cover — the resolver just put it in this store
                continue
            if row.id not in seen_agents:
                seen_agents.add(row.id)
                agent_rows.append(row)
        for member in team.members:
            if member.kind != "team":
                continue
            if member.role in ancestors or len(ancestors) >= MAX_ORG_DEPTH:
                raise ValueError(
                    "the team roster contains a cycle or exceeds the nesting limit "
                    f"({MAX_ORG_DEPTH}), so nothing was promoted."
                )
            nested = teams.get_team_by_name(member.role)
            if nested is None:
                raise ValueError(
                    f"the roster of {team.name!r} nests a team named {member.role!r} which "
                    "does not resolve in this conversation or your account, so nothing "
                    "was promoted."
                )
            if teams.scope_of(nested) != "session":
                continue
            visit(nested, (*ancestors, team.name))
            if nested.id not in seen_teams:
                seen_teams.add(nested.id)
                nested_teams.append(nested)

    visit(source, ())
    if len(agent_rows) + len(nested_teams) + 1 > MAX_PROMOTION_ROWS:
        raise ValueError(
            f"this team expands into {len(agent_rows) + len(nested_teams) + 1} definitions, "
            f"past the {MAX_PROMOTION_ROWS}-definition bound for one promotion; promote "
            "the members it needs first, or copy the team on the desktop after "
            "narrowing its roster."
        )
    return agent_rows, nested_teams


__all__ = [
    "MAX_PROMOTION_ROWS",
    "PromoteResult",
    "PromotionIncomplete",
    "SESSION_ROLES_DIRNAME",
    "ScopedAgentRegistry",
    "ScopedTeamRegistry",
    "promote_missing",
    "scope_agent_registry",
    "scope_dir_for",
    "scope_session_registries",
    "scope_team_registry",
]
