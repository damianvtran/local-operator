"""The ``network`` agent tool — the agent-facing half of R19 (mesh).

The agent drives the mesh through ONE surface: the authenticated ``lop network``
CLI, invoked with ``--json`` and parsed here. That is the design's decision
(``mesh-transport-identity.md`` §12.5, ``mesh-ui.md`` §3.2) and it is what keeps
the config store, the identity key and the relay's control key in one writer —
a tool that opened the store itself would be a second one.

Three rules shape the code below, and they are the reason it is not a thin
subprocess wrapper:

* **The invite token never appears in a result, and the SAS only as the code two
  people compare.** ``invite`` returns the token's *path*; the code a pairing shows
  is returned because the user has to be shown it. It is not a credential, but it
  DOES travel: both devices derive the same digits from the live handshake, and the
  joining device sends its transcription inside a SEALED frame for the inviter to
  compare against its own derivation (``handshake.pair_ready_frame``, compared in
  ``relay.py``'s ``net_pair_ready``). It therefore never appears in cleartext on the
  wire, in a log line or in an error — and its security never rested on secrecy in
  the first place: it rests on a human having read it off the other device's screen.
  The earlier wording here ("never travels") was wrong, and it was the premise this
  tool's own rewrite used to relax the design's invariant (agent review round 1,
  semantic finding 2). The CLI's
  stdout is PARSED, never passed through: a raw blob would put a token in the
  transcript the moment a command printed one (``mesh-ui.md`` §3.2), and every
  payload is scrubbed of secret-shaped keys on the way out as a second line of
  defence.
* **No confirmation, ever — the second phase is the PERSON's, and this tool
  cannot answer a park at all.** Pairing is two people reading a code off each
  other's screens. ``join`` opens the ceremony, parks it and hands back the code
  together with the sentence the user needs; the person then approves it in the app's
  Mesh approvals by typing the code the other device shows (the terminal remains a
  same-user fallback the person may use; this tool never names it to the model), and
  ``_argv_for`` spells no ``--confirm`` anywhere — no field,
  no default, no branch that can produce one. The earlier revision took that code as
  a field on this tool, which is decorative rather than safe: the code both devices
  derive is the SAME digits, so a model holding the code it just printed can echo it
  back and satisfy the very comparison that exists to detect a substitution (agent
  review round 1, semantic finding 1; the operator's ruling was to remove the field,
  not to guard it). ``panic``/``disconnect``/``member rm`` mutate the trust state of
  every device in a network and still take no ``--yes``. So a refusal comes back as
  the CLI's own sentence rather than as an action taken on the user's behalf.
* **Creation cannot be gated.** ``init`` is how the first network comes to
  exist, so the tool exists in every session (``build_network_tool`` never
  returns ``None`` — ``mesh-ui.md`` §3.2's ladder discussion).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator import procstate
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.network.cli import PILOT_ACT_TIMEOUT_S
from local_operator.tools.builtin import (
    _error,
    _guard,
    _text,
    _validation_error,
    spill_truncate,
)

logger = logging.getLogger(__name__)

_TOOL = "network"

#: The CLI's own tier split (``mesh-ui.md`` §3.2): the reads never prompt, and
#: every op that changes a record, the trust state or the epoch does.
READ_ACTIONS = frozenset(
    {
        "status",
        "ls",
        "show",
        "peers",
        "log",
        "doctor",
        # Peer readiness: every fact comes from the peer's own relay (or from this
        # device's records when no relay answers), and the verb writes nothing —
        # the same discipline that keeps the listing reads on this side.
        "ready",
        "credentials",
        "definitions_state",
        # The user-scope MCP server list (``lop network mcp state``): a read of
        # this device's own mcp.json. Push is NOT an action here — the precedent
        # for the definitions push is the same (the tool has no push verb).
        "mcp_state",
        # Its BARE form is a listing, which is why it is on this side of the union the
        # tests assert; ``_approval_tier`` upgrades it per call when the arguments
        # carry a mutation.
        "sessions",
    }
)
WRITE_ACTIONS = frozenset({"init", "invite", "join", "member_rm", "disconnect", "panic", "trust"})

#: The one action whose tier depends on WHICH verb it carries: ``sessions`` presents
#: one peer's session list, which is a read, and can create, engage, stop or delete a
#: session on it, which are not — as can the pilot verbs (``send``/``steer``/``slash``),
#: which start or touch work on another device's runtime. The split is therefore made
#: on the arguments the model actually sent, rather than on a second family of action
#: names it would have to keep in step with its own flags — a ``sessions_create`` that
#: forgot ``peer`` would be the same call under a friendlier name. Tier and argv read
#: this ONE tuple (``_session_verbs``), so a tier that stays silent for a call whose
#: argv spells a mutation cannot be written without failing the tests that pin both.
_SESSION_MUTATIONS = ("create", "engage", "stop", "delete", "send", "steer", "slash")

#: Local reads answer in well under a second; ``doctor`` dials endpoints. The
#: bound exists so a wedged subprocess can never hold a turn open.
_DEFAULT_TIMEOUT_S = 30.0
#: ``join`` performs a real handshake against the far device, which is bounded by
#: that relay's own timers, not by ours.
_JOIN_TIMEOUT_S = 120.0

#: The bound for a PILOT act (``send``/``steer``/``slash``): the CLI bounds the
#: whole act at ``PILOT_ACT_TIMEOUT_S`` and reports its own honest expiry inside
#: that ("took the turn and is still running it", or "session_unreachable … within
#: 540s"), so the tool's bound must sit ABOVE it or this call would pre-empt a
#: report the CLI was about to make — the class of rc=124 the design names. The
#: +60 is the TUI's own derivation (``tui/network_cli.PILOT_CALL_TIMEOUT_S``,
#: from the same constant), kept identical so both front ends grant one act the
#: same room. A test pins the derivation, so a future edit to any of the three
#: CLI budgets cannot leave this number stale.
_PILOT_TIMEOUT_S = PILOT_ACT_TIMEOUT_S + 60.0

#: ``stop`` renders the owner's own ladder, whose SIGTERM rung waits out a drain
#: the receiver owns (the CLI relays it with a 240 s budget); a bound at the
#: socket default would report "nothing happened" about a stop that was working.
_STOP_TIMEOUT_S = 300.0

#: ``create``/``engage``: a spawn plus that device's own registry work, which the
#: CLI relays with a 120 s budget of its own (``--create``'s first-turn admission,
#: ``--engage``'s connect).
_CREATE_ENGAGE_TIMEOUT_S = 180.0

#: How long a parked pairing's FIRST body may take. A dial and a handshake, which the
#: CLI bounds internally — so this is the "the pairing never announced itself" bound,
#: not a patience budget for the person who has to read a code off another screen.
_PARK_READY_TIMEOUT_S = 30.0

#: A refusal sentence is one line; a traceback is not, and neither belongs in a
#: result whole.
_STDERR_CAP = 500

_ANSI = re.compile(r"\x1b\[[0-9;]*m")

#: Key-name fragments dropped from any payload before it reaches a result. The
#: CLI does not print key material today, and a tool result is the most-copied
#: text in the system — so the invariant is enforced here rather than trusted to
#: a future field name.
_SECRET_KEY_MARKERS = ("secret", "token", "password", "key", "material")

_ROW_CAP = 40

#: The tool's action vocabulary, named ONCE. ``NetworkParams.action`` and the argv
#: builder both read it, and a caller that wants to hold a map of actions (the
#: tests, and any future dispatcher) can annotate that map with this rather than
#: restating the list — a second spelling of it is how a valid action stops being
#: type-checked while still working.
NetworkAction = Literal[
    "status",
    "init",
    "invite",
    "join",
    "ls",
    "show",
    "peers",
    "member_rm",
    "disconnect",
    "panic",
    "log",
    "doctor",
    # The readiness report (readiness.py): the install question ``doctor`` does not
    # ask — can a peer COMPLETE work offloaded to it — with the fix for each
    # blocker. A read of the peer's own state, or of this device's records.
    "ready",
    # The session plane's client half (``mesh-session-mobility.md`` §9.3): one peer's
    # sessions, and the four verbs that act on one. Before this the tool could see a
    # peer and drive nothing it held.
    "sessions",
    # Re-admitting a network this device marked untrusted is a WRITE about a record
    # every member's trust rests on, and it is the one command ``panic`` names as its
    # follow-up — a tool that could raise a panic and not clear it left the operator
    # with a terminal step the tool itself pointed at.
    "trust",
    # What this device owns and what it borrows (``lop network credentials``), and the
    # definitions it holds for its peers (``lop network definitions state``): both are
    # reads of this device's own files, and both answer a question an agent asked to
    # get here — "why does the peer resolve this name to the wrong thing".
    "credentials",
    "definitions_state",
    # The third install-wide sync's read (``lop network mcp state``, mcpdefs.py):
    # the user-scope MCP servers a peer would receive, their provenance, and the
    # reference keys a mirror still needs — the question a failed offloaded
    # server is usually the answer to. A read of this device's own mcp.json.
    "mcp_state",
]


class NetworkParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: NetworkAction = Field(
        description=(
            "Which operation to run. Writes: init, invite, join, member_rm, trust, "
            "disconnect, panic, and sessions with a mutating field. Otherwise a read."
        )
    )
    network: str = Field(
        default="",
        description=(
            "A network name or id. Required by show, member_rm and trust; for init, "
            "the new name. Omitted means the one network this device is in."
        ),
    )
    token: str = Field(
        default="",
        description=(
            "For join: the invite token or '@<path>' to a token file. Never echoed "
            "back; kept out of `ps`."
        ),
    )
    expires: str = Field(
        default="",
        description="For invite: how long the token stays open (default 10m).",
    )
    peer: str = Field(
        default="",
        description=(
            "For sessions: the device to ask (a name from `peers`); for ready, the "
            "device to report on."
        ),
    )
    all_peers: bool = Field(default=False, description="For sessions: list every device.")
    # REVIEW ROUND 2, MAJOR-1: the digest tells the reader removed devices are hidden
    # and to look with `--all` — a flag this surface could not spell, because `show`'s
    # argv here is fixed. A pointer to an escape hatch the reader cannot reach is
    # worse than no pointer, so the escape hatch is now part of the tool surface.
    all: bool = Field(
        default=False,
        description="For show: also list devices that were removed from this network.",
    )
    create: bool = Field(default=False, description="For sessions: create a session on `peer`.")
    prompt: str = Field(default="", description="For create: the new session's first turn.")
    engage: str = Field(default="", description="For sessions: a session id on `peer` to warm up.")
    stop: str = Field(default="", description="For sessions: a session id on `peer` to end.")
    delete: str = Field(
        default="",
        description=(
            "For sessions: a session id on `peer` to delete. Always the owner's dry "
            "run — a real delete needs the user's `--yes`, so report no deletion."
        ),
    )
    send: str = Field(
        default="",
        description=(
            "For sessions: deliver a turn to this session on `peer` (an id or name), "
            "and wait for its outcome."
        ),
    )
    steer: str = Field(
        default="",
        description="For sessions: inject into the turn that session is running there.",
    )
    slash: str = Field(
        default="",
        description=(
            "For sessions: run a slash command in that session (e.g. '/rename a " "better name')."
        ),
    )
    text: str = Field(
        default="",
        description=(
            "For send/steer/slash: the words to deliver, taken as the CLI's positional text."
        ),
    )
    trust_state: Literal["active", "untrusted"] = Field(
        default="active",
        description="For trust: 'active' re-admits an untrusted network, 'untrusted' refuses it.",
    )
    role: Literal["read", "drive", "admin"] = Field(
        default="read",
        description=(
            "For invite: what the joiner may do — read (see sessions), drive "
            "(prompt/stop), admin (also membership)."
        ),
    )
    device: str = Field(
        default="",
        description=(
            "For member_rm: the device id to revoke; for invite, a device id to "
            "bind the token to (only it may redeem it; others are refused and the "
            "invite burns)."
        ),
    )
    since: str = Field(
        default="",
        description="For log: how far back to read, as a duration such as 15m or 2h.",
    )


def _withheld_env() -> dict[str, str]:
    """This process's environment minus the harness's own plane credentials."""

    from local_operator.agent_shell import without_daemon_bearer

    env = dict(os.environ)
    without_daemon_bearer(env)
    return env


def _cli_argv() -> list[str]:
    """The argv prefix that runs THIS build's CLI.

    ``sys.executable -m local_operator.cli``, not ``shutil.which("lop")``: the
    ``lop`` on PATH may be a different build (a global install, a generation
    pointer) than the code whose JSON shapes are parsed below, and the two could
    disagree about a flag or a field. The store is reached through the config
    directory either way, so pointing at this build costs nothing and removes the
    skew. The same spelling ``local_operator/update.py`` uses for its child
    processes.
    """
    return [sys.executable, "-m", "local_operator.cli"]


def _strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def _clean(text: str) -> str:
    """One bounded, ANSI-free, whitespace-collapsed message."""
    flat = " ".join(_strip_ansi(text).split())
    if len(flat) <= _STDERR_CAP:
        return flat
    return flat[: _STDERR_CAP - 1].rstrip() + "…"


def _scrub(value: Any) -> Any:
    """Drop secret-shaped keys anywhere in a payload, at every depth."""
    if isinstance(value, dict):
        return {
            str(key): _scrub(item)
            for key, item in value.items()
            if not any(marker in str(key).lower() for marker in _SECRET_KEY_MARKERS)
        }
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    return value


#: The text spellings a model may send for "no". Absent for BOTH readers of the verb
#: set, because the approval tier is not a second opinion: a call tiered ``read`` that
#: still reaches the CLI as a mutation is the defect this constant exists to prevent.
_FALSY_TOKENS: frozenset[str] = frozenset({"", "0", "false", "no", "none", "null"})


def _session_verbs(args: dict[str, Any]) -> dict[str, str]:
    """The mutating verbs this ``sessions`` call really carries, normalised ONCE.

    ONE PREDICATE, TWO READERS — the approval tier and the argv table — because the
    tier claim is "a function of the arguments that reach argv". Review round 1
    (MINOR 4) reproduced the two disagreeing: ``{"stop": "0"}`` was tiered ``read``
    (``"0"`` being the text spelling of "no") while argv still spelled ``--stop 0``,
    so a mutation rode a call that raised no approval. That is latent rather than live
    only because session ids are ``uuid4().hex[:12]`` and none of those literals can
    name one — luck, not safety. ``create`` is a boolean and the rest are
    operands; a falsy spelling is no verb at all.
    """
    verbs: dict[str, str] = {}
    create = args.get("create")
    if create is True or (isinstance(create, str) and create.strip().lower() not in _FALSY_TOKENS):
        verbs["create"] = ""
    for name in _SESSION_MUTATIONS:
        if name == "create":
            continue
        value = args.get(name)
        if isinstance(value, str) and value.strip().lower() not in _FALSY_TOKENS:
            verbs[name] = value.strip()
    return verbs


def _session_mutation(args: dict[str, Any]) -> str:
    """Which mutating verb this ``sessions`` call carries, if any — the TIER's reader."""
    return next(iter(_session_verbs(args)), "")


def _approval_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
    """The tier of ONE call, as the CLI's own split states it (``mesh-ui.md`` §3.2).

    A read never prompts and a write always does, so the answer has to be a function
    of the arguments rather than of the action name alone: ``sessions`` is the one
    action that is both, and choosing its tier by which verb the call carries is what
    keeps a listing silent without making a stop silent too.
    """
    action = str(args.get("action") or "")
    if action == "sessions":
        return "write" if _session_mutation(args) else "read"
    return "read" if action in READ_ACTIONS else "write"


def _argv_for(params: NetworkParams) -> tuple[list[str], str]:
    """``(argv, error)`` — the CLI's argv for this call, or the sentence saying
    what the call is missing.

    Every branch is explicit and every flag is spelled here rather than
    constructed from user text, which is what makes three promises properties of the
    code instead of promises: no ``--yes`` and no ``--force`` is ever spelled, and
    ``--confirm`` is not spelled AT ALL — the human's second phase is not a field on
    this tool, so no argument combination can answer a park (agent review round 1,
    semantic finding 1). ``--json`` is added once, at the end, for the same reason the
    CLI refuses ``--print`` beside it: one of the two must win, and the agent's path
    is the JSON one.
    """
    action = params.action
    network = params.network.strip()

    if params.all and action != "show":
        # REFUSED rather than sent (agent review round 3, MINOR-2): `all` is read only
        # by the `show` branch, so beside any other action the CLI accepts `--all` and
        # silently drops it — the class this file already refuses for `all_peers`
        # ("a flag that is accepted and then quietly dropped is the same class of
        # untruth"). One sentence now, instead of an agent believing it widened a
        # listing that it did not widen.
        return [], (
            f"action='{action}' ignores 'all': it only widens 'show' to devices that "
            "were removed from the network. Drop it, or use action='show'."
        )
    if action == "status":
        argv = ["network", "status"]
    elif action == "ls":
        argv = ["network", "ls"]
    elif action == "show":
        if not network:
            return [], "action='show' needs 'network' (a name or id)."
        argv = ["network", "show", network]
        if params.all:
            argv += ["--all"]
    elif action == "peers":
        argv = ["network", "peers"]
    elif action == "doctor":
        argv = ["network", "doctor"]
    elif action == "ready":
        argv = ["network", "ready"]
        if params.peer.strip():
            argv += ["--peer", params.peer.strip()]
    elif action == "credentials":
        argv = ["network", "credentials"]
    elif action == "definitions_state":
        argv = ["network", "definitions", "state"]
    elif action == "mcp_state":
        argv = ["network", "mcp", "state"]
    elif action == "log":
        argv = ["network", "log"]
        if params.since.strip():
            argv += ["--since", params.since.strip()]
    elif action == "init":
        if not network:
            return [], "action='init' needs 'network': the name of the new network."
        argv = ["network", "init", network]
    elif action == "invite":
        argv = ["network", "invite", "--role", params.role]
        if network:
            argv += ["--network", network]
        if params.expires.strip():
            argv += ["--expires", params.expires.strip()]
        if params.device.strip():
            argv += ["--device", params.device.strip()]
    elif action == "join":
        if not params.token.strip():
            return [], (
                "action='join' needs 'token' (the invite token, or '@<path>' to "
                "the token file the other device minted). It PARKS the pairing and "
                "hands the person their step — this tool has no way to answer one."
            )
        # PHASE ONE parks the ceremony, which is what lets the code be handed to a
        # person: a pairing that only prompted would have nobody to prompt. Phase two
        # is theirs — in the app's Mesh approvals, or the same-user terminal fallback —
        # which is why no branch here spells a confirm.
        argv = ["network", "join", params.token.strip(), "--park"]
    elif action == "sessions":
        # THE SAME PREDICATE THE TIER READS (``_session_verbs``), so argv and the
        # approval decision cannot disagree about whether this call mutates.
        verbs = _session_verbs(params.model_dump())
        mutation = next(iter(verbs), "")
        peer = params.peer.strip()
        # THE PILOT VERBS ARE ONE-ACT-ONLY, in the CLI's own words: they are the
        # only verbs here that open a viewer, and a call that asked for two acts
        # (or for a pilot act AND a create/engage/stop/delete) would run one
        # while silently dropping the other — the class of untruth the CLI
        # refuses its own command lines for (``_cmd_sessions``'s pilot guard),
        # restated here because the tool is a second front door to that parser.
        pilot = [name for name in ("send", "steer", "slash") if name in verbs]
        if len(pilot) > 1:
            return [], (
                "action='sessions' takes one act at a time: name one of "
                "'send'/'steer'/'slash' — each is one act on one session, and they "
                "are not a pipeline."
            )
        pilot_act = pilot[0] if pilot else ""
        if pilot_act:
            clash = next(
                (name for name in ("create", "engage", "stop", "delete") if name in verbs), ""
            )
            if clash:
                return [], (
                    f"action='sessions' with '{pilot_act}' acts on the session you "
                    f"name; '{clash}' would act on another, so this call would do one "
                    "of the two."
                )
        if not pilot_act and params.text.strip():
            # A SILENTLY DROPPED FIELD is the class this branch refuses two
            # guards down for `all_peers`: `text` has exactly three homes
            # (send/steer/slash), so words on a call that named none of them
            # are a misspelled intent — refused with the fix named, never
            # discarded behind a plain listing (round 1, MINOR).
            return [], (
                "action='sessions' carries 'text' only with a pilot act: name one "
                "of 'send'/'steer'/'slash', or drop 'text'."
            )
        if mutation and not peer:
            return [], (
                f"action='sessions' with '{mutation}' needs 'peer': the session lives on "
                "one device, and only its owner may act on it."
            )
        if mutation and params.all_peers:
            # REFUSED rather than sent: ``--all-peers`` is read only on the two listing
            # paths, so beside a mutating verb the CLI accepts the flag and silently
            # drops it — the class the CLI's own ``--force`` guard names ("a flag that
            # is accepted and then quietly dropped is the same class of untruth"), and
            # the agent would be told a stop happened across every device when exactly
            # one was asked for (agent review round 1, MINOR 5).
            return [], (
                f"action='sessions' with '{mutation}' acts on ONE device's session, so "
                "'all_peers' means nothing here and the CLI drops it silently. Send "
                "'peer' instead, or a plain listing with 'all_peers'."
            )
        if not mutation and not peer and not params.all_peers:
            return [], (
                "action='sessions' needs 'peer' (one device you are paired with) or "
                "'all_peers' (every device), or one of create/engage/stop/delete."
            )
        if pilot_act:
            if not params.text.strip():
                # PRE-REFUSED, because the child cannot read one in: ``_run_cli``
                # binds the child's stdin to /dev/null, so the CLI's own
                # stdin-fallback for the text can never fire — its "needs some
                # text" usage error would name a route this tool does not have.
                return [], (
                    f"action='sessions' with '{pilot_act}' needs 'text': the words to "
                    "deliver (this tool cannot pipe a body in)."
                )
            # ``--json`` GOES BEFORE THE ACT, and the text ALWAYS after ``--``:
            # the CLI takes the payload as a REMAINDER from the first non-option
            # token to the end of the line, so a trailing ``--json`` would be
            # delivered to the peer AS TEXT — and the words after ``--`` are
            # DATA, so a payload that opens with a dash-shaped word cannot become
            # a flag (no ``--yes``/``--force`` is spelled anywhere here, and
            # after ``--`` nothing could be read as one either).
            return [
                "network",
                "sessions",
                "--json",
                "--peer",
                peer,
                f"--{pilot_act}",
                verbs[pilot_act],
                "--",
                params.text,
            ], ""
        argv = ["network", "sessions"]
        if "create" in verbs:
            # ``--origin agent``: this is the agent-facing ``network`` tool, and its
            # subprocess carries no agent-shell marker, so without the flag
            # ``network/cli._create_origin`` read the create as the OPERATOR's and
            # the owner forwarded the worker's ``notify`` items to the inbox
            # (operator rule 2026-11-14; ``remote_attention.STARTED_BY_FIELD``).
            argv += ["--create", "--origin", "agent"]
            if params.prompt.strip():
                argv += ["--prompt", params.prompt.strip()]
        if "engage" in verbs:
            argv += ["--engage", verbs["engage"]]
        if "stop" in verbs:
            argv += ["--stop", verbs["stop"]]
        if "delete" in verbs:
            # NEVER with ``--yes``: this verb's real form is the owner's deletion, and
            # the human's confirmation is the point of it, not a formality to skip.
            argv += ["--delete", verbs["delete"]]
        if peer:
            argv += ["--peer", peer]
        if params.all_peers:
            argv += ["--all-peers"]
    elif action == "trust":
        if not network:
            return [], "action='trust' needs 'network' (a name or id)."
        argv = ["network", "trust", network, f"--{params.trust_state}"]
    elif action == "member_rm":
        device = params.device.strip()
        if not network or not device:
            return [], "action='member_rm' needs 'network' and 'device'."
        argv = ["network", "member", "rm", network, device]
    elif action == "disconnect":
        argv = ["network", "disconnect"] + ([network] if network else [])
    elif action == "panic":
        argv = ["network", "panic"] + ([network] if network else [])
    else:  # pragma: no cover — the Literal above is the gate
        return [], f"{action!r} is not a network action."

    return argv + ["--json"], ""


def _timeout_for(params: NetworkParams) -> float:
    """The child's bound for this call, per what the verb will actually do.

    Read beside ``_argv_for`` because it is decided from the SAME verb predicate:
    a call whose argv spells a pilot act must be granted the pilot act's room, or
    the tool would reap a child the CLI was still working inside (the rc=124
    class §3A names). ``join`` keeps its own handshake budget and everything else
    the socket default.
    """
    if params.action == "join":
        return _JOIN_TIMEOUT_S
    if params.action == "sessions":
        verbs = _session_verbs(params.model_dump())
        if any(name in verbs for name in ("send", "steer", "slash")):
            return _PILOT_TIMEOUT_S
        if "stop" in verbs:
            return _STOP_TIMEOUT_S
        if "create" in verbs or "engage" in verbs:
            return _CREATE_ENGAGE_TIMEOUT_S
    return _DEFAULT_TIMEOUT_S


def _describe_approval(args: dict[str, Any], _cwd: str) -> str:
    """What the approval prompt says (``mesh-ui.md`` §3.2's tier split)."""
    action = str(args.get("action") or "")
    target = str(args.get("network") or "").strip()
    detail = {
        "init": "create a network on this device",
        "invite": "mint a single-use invite token",
        "join": "join a network from an invite (a person reads a code off the other device)",
        "member_rm": "revoke a member and rotate the secret",
        "disconnect": "leave the network and delete its local secret",
        "panic": "raise a panic: rotate the secret for every member",
        "trust": "change whether this device trusts the network",
        "sessions": "act on a session that runs on another device",
    }.get(action, action)
    return f"{detail}{f' ({target})' if target else ''}"


async def _run_cli(
    argv: list[str], timeout: float, *, source_session: str | None = None
) -> tuple[int, str, str]:
    """``(returncode, stdout, stderr)`` from one CLI invocation.

    The child's stdin is /dev/null on purpose: the CLI's own human step (``join``)
    refuses a non-TTY rather than reading from whatever the session's stdin
    happens to be. A timed-out child is killed AND reaped — a killed-but-unwaited
    subprocess is how a tool leaves a process behind on the fleet.
    """
    # A child of a model tool call: never hand it the desktop plane bearer
    # (#3022 r2 M2 sweep). Only create needs the owning session's attribution.
    env = _withheld_env()
    if source_session is not None:
        from local_operator.secrets.access import SESSION_ID_ENV

        env[SESSION_ID_ENV] = source_session
    process = await asyncio.create_subprocess_exec(
        *_cli_argv(),
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout)
    except (asyncio.TimeoutError, TimeoutError):
        await _kill_and_wait(process)
        raise
    return (
        int(process.returncode or 0),
        out.decode("utf-8", "replace"),
        err.decode("utf-8", "replace"),
    )


async def _reap(process: asyncio.subprocess.Process, *, grace: float = 5.0) -> None:
    """Wait for it to exit, and kill it if it will not: nothing outlives this call."""
    try:
        await asyncio.wait_for(process.wait(), grace)
    except (asyncio.TimeoutError, TimeoutError):
        await _kill_and_wait(process)


async def _kill_and_wait(process: asyncio.subprocess.Process) -> None:
    # The child can exit between the deadline and the signal. Still wait for it,
    # and let unexpected signal or wait failures propagate.
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    await process.wait()


def _describe_child_exit(status: int) -> str:
    """A wait-status as a named outcome: how the child ENDED, in words.

    WHY THIS EXISTS. The reaper used to call ``os.waitpid(pid, 0)`` and throw the
    status away, so a parked ceremony that died EARLY — the exact failure this file's
    sibling fix addresses — left no trace of HOW it ended: a clean exit, an error
    code and a signal were indistinguishable, and the one fact that would name the
    cause was the one discarded. This turns the status into a sentence the reaper can
    log, so a future death is named rather than silently collected.

    Returns ``""`` when the wait reported neither an exit nor a signal
    (``WIFSTOPPED``/``WIFCONTINUED``), which cannot happen for a reaped child but is
    the honest answer rather than an invented one.
    """
    if os.WIFSIGNALED(status):
        return f"killed by signal {os.WTERMSIG(status)}"
    if os.WIFEXITED(status):
        return f"exited with status {os.WEXITSTATUS(status)}"
    return ""


class _ReapableChild(Protocol):
    """A child the reaper can wait on: anything carrying its pid.

    ``asyncio.subprocess.Process`` and ``subprocess.Popen`` both qualify. Structural,
    not nominal, because the reaper genuinely needs only the pid — but it takes the
    WHOLE OBJECT on purpose; see ``_reap_when_it_exits`` for why the pid alone is the
    bug this protocol's shape prevents.
    """

    pid: int


def _reap_when_it_exits(process: _ReapableChild) -> None:
    """Reap a DETACHED child from a thread, KEEPING THE PROCESS OBJECT until it is reaped.

    The parked ceremony outlives the call that started it by design, and the loop it
    was started under does not: the harness runs each tool call in its own
    ``asyncio.run``, so asyncio's child watcher is dead long before the ceremony ends
    and something has to wait for the child or it stays a zombie for the rest of the
    session's life — one per completed pairing, each holding a pid, which is also what
    made a liveness probe answer "alive" for a process that had finished (agent review
    round 1, code finding 1). A blocking ``os.waitpid`` on ONE pid, in one daemon
    thread, is that waiter: it returns the moment this child exits, whenever that is.

    WHY THE PROCESS OBJECT AND NOT ITS PID — THE RETENTION IS THE FIX, NOT TIDINESS.
    Handing this thread the pid alone left the child's ``asyncio`` subprocess transport
    referenced by nothing but its own reference cycle (transport <->
    ``SubprocessStreamProtocol`` <-> ``StreamReader`` <-> the pipe transport), so a GC
    pass could free it while the parked child was still running. Freeing it runs
    ``BaseSubprocessTransport.__del__`` -> ``close()`` -> ``self._proc.kill()`` — a
    SIGKILL to the very process the person's confirmation has to reach. That is the
    join_park flake: ``test_the_tool_parks_and_the_person_runs_phase_two`` died with
    ``parked pairing child <pid> killed by signal 9``, three times in a row on main,
    because a loaded CI shard runs GC passes constantly in the window between "child
    parked" and "the person confirms". Holding ``process`` here keeps the transport
    reachable for exactly as long as this thread waits, so the GC trigger cannot fire.

    THE PLATFORM SPLIT IS WHY THIS WAS CI-ONLY, AND WHY THE FIX IS NOT OPTIONAL. The
    default child watcher is chosen by ``can_use_pidfd()``: Linux has ``pidfd_open``,
    so ``PidfdChildWatcher`` registers the exit callback on the loop's reader and the
    transport is collectable once ``asyncio.run`` closes that loop; macOS has no
    ``pidfd_open``, so ``ThreadedChildWatcher`` starts a thread whose arguments include
    the transport's bound ``_process_exited``, which PINS the transport and hid the
    defect locally. The defective path is therefore unreachable on darwin and live on
    Linux/CI — an isolation pass here is real but was never proof.

    DO NOT "SIMPLIFY" THIS BACK TO ``_reap_when_it_exits(process.pid)``. The pid is
    all this thread *uses*; the object is what it *holds*, and
    ``tests/unit/network/test_tool.py::test_a_forced_gc_pass_does_not_kill_the_parked_child``
    fails if the retention is removed (the exact CI signature, reproduced).

    THE EXIT STATUS IS KEPT, not discarded (the flaky-sweep fix): a clean exit and an
    early signal are what tell a future reader whether the ceremony finished or died,
    and ``_describe_child_exit`` names which. It is logged rather than stored because
    the durable per-attempt record is the CHILD's own (``store.save_join_attempt``,
    written by the CLI it runs), and a parent that wrote after it would clobber a
    richer record with a poorer one. A non-clean end is a WARNING; a clean one is INFO,
    so an ordinary ceremony does not read as a fault.

    Zombies are POSIX's, but the reference is needed everywhere, so Windows waits too:
    on the ``Popen`` underneath, because ``os.waitpid`` there takes a process HANDLE
    and refused every pid, which ended this thread and let the GC kill the parked
    child. On a host that runs the tool inside a
    LONG-LIVED loop, asyncio's own watcher may win the race instead: this thread then
    gets ``ChildProcessError`` and does nothing, which is the intended outcome either
    way (the child is reaped exactly once).
    """
    import threading

    def wait() -> None:
        # LOAD-BEARING REFERENCE. ``held`` exists to keep the process object — and
        # through it the asyncio transport whose ``__del__`` SIGKILLs the child — alive
        # until ``os.waitpid`` returns. Removing it restores the GC-kill flake; the
        # regression test names this. See this function's docstring.
        held = process
        if procstate.is_windows():
            transport = getattr(held, "_transport", None)
            popen: Any = held if transport is None else transport.get_extra_info("subprocess")
            code = popen.wait() if popen is not None else None
            if code is not None:
                level = logging.WARNING if code else logging.INFO
                logger.log(level, "parked pairing child %d exited with status %d", held.pid, code)
            return
        try:
            _reaped_pid, status = os.waitpid(held.pid, 0)
        except (ChildProcessError, OSError):
            # Somebody else reaped it first (an alive loop's watcher), or it was never
            # ours: either way the process table is already consistent.
            return
        ended = _describe_child_exit(status)
        if not ended:
            return
        clean = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        # Named, never discarded. THE LEVEL IS A JUDGEMENT MARKER, not a guarantee of
        # emission: the tool path installs no handler, so in a tool process this INFO
        # is filtered by the root level (the CLI's REPL pins root to WARNING) and only
        # the WARNING — the load-bearing non-clean arm — is sure to surface. A reader
        # of a log that DOES carry INFO (a host that configured one) still gets the
        # clean-exit fact instead of silence.
        logger.log(
            logging.INFO if clean else logging.WARNING,
            "parked pairing child %d %s",
            held.pid,
            ended,
        )

    threading.Thread(target=wait, name="network-park-reap", daemon=True).start()


async def _start_parked_join(argv: list[str]) -> tuple[int, str, str]:
    """Start a parked pairing, return the FIRST JSON body it prints, leave it running.

    WHY THIS IS NOT ``_run_cli``, and it is the whole point of the two-phase pair: a
    parked ceremony ends when a PERSON answers it — minutes later, and from wherever
    they are — so waiting for the process here would burn the turn and then kill the
    very process the answer has to reach (``_run_cli`` kills a timed-out child). The
    child is therefore started in its own session, its first complete JSON document is
    read off stdout, and it is left holding the socket: the PERSON's answer (the app's
    Mesh approvals card, or their own terminal fallback) is what answers it, and it
    exits by itself at the end of its window.

    Nothing is left unreaped, but NOT because asyncio reaps it: that belief held only
    for a loop that outlives the child, and the harness runs each tool call under its
    own short-lived one — so a parked child that exits minutes later is a ZOMBIE, not a
    reaped process, and a liveness probe reads it as alive forever (agent review round
    1, code finding 1, which caught exactly that: ``state=Z`` for 300 consecutive
    polls). A child left holding the socket is therefore handed to
    ``_reap_when_it_exits``, a waiter of its own. A body that never arrives (the CLI
    refused first, or the dial hung) is a failure, and the child is killed and waited
    for before this returns.
    """
    process = await asyncio.create_subprocess_exec(
        *_cli_argv(),
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        # A child of a model tool call: never hand it the desktop plane bearer
        # (#3022 r2 M2 sweep). `lop network` reaches the mesh, not the desktop plane.
        env=_withheld_env(),
        # Its own session, so a session restart or a killed tool call does not take the
        # ceremony with it mid-handshake.
        start_new_session=True,
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _PARK_READY_TIMEOUT_S
    buffer = ""
    decoder = json.JSONDecoder()
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0 or process.stdout is None:
            break
        try:
            line = await asyncio.wait_for(process.stdout.readline(), remaining)
        except (asyncio.TimeoutError, TimeoutError):
            break
        if not line:
            break
        buffer += line.decode("utf-8", "replace")
        text = _strip_ansi(buffer)
        start = text.find("{")
        if start < 0:
            continue
        try:
            document, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            # An unfinished document: the rest of it is still on its way.
            continue
        if not isinstance(document, dict):
            continue
        if document.get("ok") is False:
            # A refusal: printed, then the process exits. Wait for it, so the caller
            # reports it like any other refusal and nothing is left running.
            await _reap(process)
        else:
            # THE SOCKET IS STILL OPEN, so this child is still ours and will exit long
            # after this loop is gone: hand it a waiter that outlives the call. The
            # PROCESS is handed over, not its pid: the waiter must retain the object or
            # a GC pass here would SIGKILL the parked child (see ``_reap_when_it_exits``).
            _reap_when_it_exits(process)
        return 0, text[start : start + end], ""
    # No body, so nothing is parked and nobody could answer it: the socket goes now
    # rather than at the end of a window nothing is watching.
    await _reap(process)
    err = await process.stderr.read() if process.stderr is not None else b""
    return 1, "", _clean(err.decode("utf-8", "replace"))


def _write_token_file(token: str) -> str:
    """Write a pasted token to a 0600 file and return its path.

    The CLI accepts a token in argv, and argv is readable by every process on the
    machine (``ps``). Since it also accepts ``@path``, a token handed to the tool
    as text goes to a private file first — the same reason ``lop network invite``
    refuses to print one and ``--json`` refuses to carry it.
    """
    handle, path = tempfile.mkstemp(prefix="lop-join-", suffix=".invite")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(token)
    os.chmod(path, 0o600)
    return path


def _networks_block(payload: dict[str, Any]) -> list[str]:
    from local_operator.network.relay import membership_marker

    rows = payload.get("networks") or []
    if not rows:
        return ["no networks on this device"]
    # THE COUNT TRAVELS WITH WHAT IT RESTS ON, through the same function the CLI's `ls`
    # uses: an agent reading this digest and an operator reading the terminal are
    # looking at one rendering of one fact, so neither can be told the member set was
    # checked when it was not (QA round 3, Q-R2-1).
    return [
        f"{row.get('name')}  {row.get('network_id')}  epoch {row.get('epoch')}  "
        f"{row.get('role')}  {row.get('members')} member(s)  {row.get('trust')}"
        + (f"  {row.get('links')} link(s)" if row.get("links") else "")
        + membership_marker(row)
        for row in rows
    ]


def _pilot_receipt_lines(verb: str, payload: dict[str, Any]) -> list[str]:
    """A pilot act's receipt (``send``/``steer``/``slash``) as digest lines.

    The receipt is the OWNER's outcome, reported honestly: ``finished`` carries
    the reply (the answer the whole call was for), and ``running``/``queued``/
    ``failed``/``lost`` are NON-completions that say which — the same rule the
    CLI's own non-zero exit follows, kept readable for a model that branches on
    the structured fields riding ``details``.
    """
    session_id = str(payload.get("session_id") or "")
    peer = str(payload.get("peer") or "")
    lines: list[str] = []
    if verb == "send":
        from local_operator.network.cli import (
            mailbox_receipt_lines,
            prompt_fallback_line,
            queued_behind_turn_lines,
            queued_receipt_lines,
        )

        outcome = str(payload.get("outcome") or "")
        error = str(payload.get("error") or "")
        if outcome in ("delivered", "duplicate"):
            # A MAILBOX delivery (``--send --mailbox``, the ``send peer=`` path).
            lines.extend(mailbox_receipt_lines(payload))
        elif outcome == "queued_for_peer":
            # NOT delivered yet: held on this device for a peer that is not
            # answering, delivered when it does (``network/mailqueue.py``).
            lines.extend(queued_receipt_lines(payload))
        elif outcome == "queued" and payload.get("code") == "queued_behind_turn":
            # NOT delivered: parked behind the owner's running turn (PR #3827 A1).
            lines.extend(queued_behind_turn_lines(session_id, peer))
        elif outcome == "finished":
            lines.append(f"{session_id} on {peer}: the turn finished.")
            reply = str(payload.get("reply") or "")
            if reply:
                lines.append(reply)
        elif outcome == "running":
            lines.append(f"{session_id} on {peer} took the turn and is still running it.")
            lines.append(
                "Its message row is there, so the work is happening — this call stopped "
                f"waiting; open it to watch it: `lop --resume {session_id}`"
            )
        elif outcome == "queued":
            lines.append(f"{peer} is retiring that session's runtime, so no turn ran here.")
            if error:
                lines.append(error)
        elif outcome == "failed":
            lines.append(f"{session_id} on {peer} ran the turn and it failed:")
            lines.append(error or "no error text was reported")
        elif outcome == "lost":
            lines.append(f"the connection to {peer} for {session_id} was lost during the turn:")
            if error:
                lines.append(error)
            lines.append(
                "the turn may still be running there — "
                f"`lop --resume {session_id}` shows how far it got."
            )
        else:
            lines.append(json.dumps(payload, sort_keys=True))
        if payload.get("fallback") == "prompt":
            lines.append(prompt_fallback_line(peer))
    elif verb == "steer":
        because = str(payload.get("receipt") or "").strip() or "accepted"
        lines.append(f"{session_id} on {peer}: {because}")
        lines.append(
            "a steer is delivered at the owner's next tool boundary; it does not "
            "interrupt the step already running."
        )
    else:  # slash
        command = str(payload.get("command") or "")
        said = str(payload.get("text") or "").strip()
        lines.append(f"{session_id} on {peer}: /{command} — {said or 'no receipt'}")
    named = str(payload.get("peer_named") or "")
    if named:
        lines.append(f"you named {named}; {session_id} is held by {peer}, which is where this ran")
    return lines


def _render(action: str, payload: dict[str, Any], *, show_removed: bool = False) -> list[str]:
    """The human-readable digest of one parsed payload.

    Deliberately a summary: the parsed fields ride in ``details`` (which never
    reaches a provider), so the model reads what it needs and no field is
    silently the whole command output.
    """
    if action == "status":
        from local_operator.network.relay import audit_status_words, generation_words

        relay = payload.get("relay") or {}
        # THE SAME THREE CASES THE CLI'S BLOCK HAS, from the same fields (Q-R3-4):
        # ``relay_running`` is a process, ``relay_answering`` is this probe being
        # answered, and only the pair together can describe a relay that is up and
        # silent. Reading the pid alone said "not running" about a running process —
        # and now that the audit line below says "the relay is not answering", the
        # block would have contradicted itself in two adjacent lines.
        if payload.get("relay_running"):
            pid = relay.get("pid") or (payload.get("record") or {}).get("pid")
            relay_line = (
                f"running, pid {pid}"
                if payload.get("relay_answering")
                else (
                    f"running (pid {pid}), NOT answering its control socket "
                    f"(state: {payload.get('relay_state')})"
                )
            )
        else:
            relay_line = "not running"
        lines = [
            f"installed: {'yes' if payload.get('installed') else 'no'}"
            + ("" if payload.get("supported") else "  (no user service supervisor here)"),
            f"identity:  {'present' if payload.get('identity_present') else 'missing'}",
            f"relay:     {relay_line}",
        ]
        # THE RUNNING RELAY'S BUILD, at this register's own column (design round 1,
        # D2): the CLI block's row in the same words (``relay.generation_words``).
        # It matters MOST here: the digest is where "why is my session stuck"
        # arrives, the parsed fields ride ``details`` (which never reaches a
        # provider), and a relay a build behind that the model is never told
        # about is the same silent-state defect one surface out.
        build_words = generation_words(payload) if payload.get("relay_running") else ""
        if build_words:
            lines.append(f"build:     {build_words}")
        # THE SAME WORDS THE CLI AND THE PANEL PRINT, through the one renderer (design
        # round 3, D40), at this register's own column: every value here starts at cell
        # 11 (`installed: `, `identity:  `, `log:       `). It matters more here than on
        # either: this digest is where "why is my session stuck" actually arrives, and
        # the payload's audit fields ride in ``details``, which never reaches a provider
        # — so without this line the model cannot know the distinction exists.
        audit_words = audit_status_words(payload)
        if audit_words:
            lines.append(f"audit:     {audit_words}")
        lines.append(f"log:       {payload.get('log')}")
        return lines + ["  " + line for line in _networks_block(payload)]
    if action == "ls":
        return _networks_block(payload)
    if action == "show":
        from local_operator.network.relay import membership_lines

        lines = [
            f"{payload.get('name')}  {payload.get('network_id')}  epoch "
            f"{payload.get('epoch')}  trust {payload.get('trust')}  "
            f"role {payload.get('role')}"
        ]
        # THIS DEVICE'S OWN STANDING, before the rows: a removed or refused device's
        # member table looks perfectly healthy, and the sentence is the only thing on
        # this surface that says otherwise (QA round 3, Q-R3-2).
        lines.extend(membership_lines(payload))
        # A DEPARTED DEVICE IS A RECORD, NOT A MEMBER (operator decision 2026-10-29 —
        # the same rule the CLI's `show` table now follows): tombstone rows used to sit
        # under the "members" heading here too, so a reader — an agent reading its own
        # digest — counted devices that had left. They are counted out loud rather than
        # dropped, because an agent must be able to tell that the list it is reading is
        # not the whole record; `show --all` and `--json` still return every one.
        departed = 0
        for member in payload.get("members_detail") or []:
            if not member.get("active") and not show_removed:
                departed += 1
                continue
            mark = "active" if member.get("active") else "REMOVED"
            suspect = "  [suspect]" if member.get("suspect") else ""
            lines.append(
                f"  {mark:7} {member.get('device_id')}  {member.get('name')}  "
                f"{member.get('role')}  {', '.join(member.get('capabilities') or [])}{suspect}"
            )
        if departed:
            plural = "" if departed == 1 else "s"
            lines.append(
                f"  {departed} removed device{plural} hidden; set all=true for the full "
                "membership record"
            )
        for invite in payload.get("invites") or []:
            lines.append(
                f"  invite {invite.get('invite_id')}  {invite.get('role')}  "
                f"{invite.get('listed_state') or invite.get('state')}"
            )
        return lines
    if action == "peers":
        rows = payload.get("peers") or []
        if not rows:
            return ["no peers: this device is the only member of its networks"]
        # THE WORDS, NOT THE TOKEN (round 11, R11-0; QA round 25, Q-R25-1). This
        # branch printed the row's raw ``reason`` — a stage word, two endpoint
        # addresses and a Python class name — beside the 34-character device id, on a
        # digest the model reads the way a person reads `lop network peers`. The
        # ``doctor`` branch of this same function was already routed through its own
        # gloss for exactly that reason, and the asymmetry inside one function is what
        # round 11 filed: a sweep that counted the CLI and the TUI and stopped one
        # branch short of the agent's own digest. The gloss is the SHARED one (the
        # member table ``_peer_line`` reads, so a peer is described in one voice on
        # every surface), and the id is replaced by the NAME every other surface
        # addresses a peer by (``resume.UNNAMED_DEVICE`` when it has none, design
        # round 1 D8). Both the token and the id stay in this tool's ``details``, which
        # is the machine register.
        from local_operator.network import readiness as readiness_mod
        from local_operator.resume import UNNAMED_DEVICE, peer_reason_words

        # THE SAME BUILD SEGMENT THE CLI'S OWN ROWS CARRY (design §4), through the one
        # comparison and one spelling (``readiness.compare_builds`` / ``build_suffix``)
        # — a stale peer is exactly the fact an offload decision turns on, and this
        # digest is where the model reads it. Unknown stays silent (the old pinned
        # lines are the A/B rule), and the stamp is read lazily so a listing with no
        # known build pays nothing extra.
        own_stamp: dict[str, str] | None = None
        digest: list[str] = []
        for row in rows:
            line = (
                f"{'reachable' if row.get('reachable') else 'unreachable':11} "
                f"{str(row.get('name') or '').strip() or UNNAMED_DEVICE}"
            )
            if row.get("reachable"):
                build = row.get("build")
                if isinstance(build, dict) and build.get("version"):
                    if own_stamp is None:
                        from local_operator.network import relay as relay_mod

                        own_stamp = relay_mod.build_stamp()
                    line += readiness_mod.build_suffix(
                        readiness_mod.compare_builds(build, own_stamp)
                    )
            else:
                line += f"  {peer_reason_words(str(row.get('reason') or ''))}"
            digest.append(line)
        return digest
    if action == "doctor":
        # THE SAME WORDS THE CLI SHOWS ITS OWN READER, through the same renderer
        # (round 24, Q-R24-2): every string in that field is written for a person
        # here, and the raw codes stay in ``checks[].detail``, which is what this
        # tool's ``details`` carries into the machine register. A doctor row is about
        # one address, which is why this is not ``peer_reason_words``.
        from local_operator.network import readiness as readiness_mod
        from local_operator.resume import doctor_detail_words

        lines = []
        for check in payload.get("checks") or []:
            observed = check.get("observed")
            observed = observed if isinstance(observed, dict) else {}
            if observed.get("out_of_scope"):
                # THE SAME READING THE CLI'S DOCTOR GIVES (F9; design round 1,
                # D3): excluded from the decision, named as out of scope, and
                # the raw dial result does not ride along.
                lines.append(
                    (
                        f"n/a  {check.get('check')} {check.get('device_id', '')} "
                        f"{check.get('endpoint', '')} — {readiness_mod.out_of_scope_clause(check)}"
                    ).rstrip()
                )
                continue
            line = (
                f"{'ok  ' if check.get('ok') else 'FAIL'} {check.get('check')} "
                f"{check.get('device_id', '')} {check.get('endpoint', '')} "
                f"{doctor_detail_words(str(check.get('detail', '')))}"
            )
            clause = readiness_mod.informational_clause(check)
            if clause:
                line += f" — {clause}"
            lines.append(line.rstrip())
        if not lines:
            lines = ["nothing to check: no networks, or no other members yet"]
        if not payload.get("identity_present", True):
            lines.append(
                "this device has no mesh identity: create a network here, or "
                "re-pair with a new invite"
            )
        return lines
    if action == "ready":
        # THE SAME ROWS THE CLI SHOWS ITS OWN READER, through the shared
        # renderer (``readiness.render_check_lines``) — one loop, one register,
        # so the digest and the CLI cannot drift (agent review round 1, NIT-2),
        # and the reachability reading is this verb's own (a REFUSED connection
        # must not read as "nothing answered" in an agent's digest any more than
        # on a person's screen; the raw vocabulary stays in ``details``).
        from local_operator.network import readiness as readiness_mod

        ready_lines = readiness_mod.render_check_lines(payload.get("checks") or [])
        if not ready_lines:
            ready_lines = [readiness_mod.NOTHING_TO_CHECK_LINE]
        if not payload.get("identity_present", True):
            ready_lines.append(readiness_mod.NO_IDENTITY_LINE)
        return ready_lines
    if action == "log":
        records = payload.get("records") or []
        if not records:
            return ["no audit records in that window"]
        return [
            f"{record.get('ts_iso')}  {record.get('event')}  {record.get('outcome')}  "
            f"{record.get('network_id', '')}"
            for record in records[:_ROW_CAP]
        ] + ([f"… {len(records) - _ROW_CAP} more record(s)"] if len(records) > _ROW_CAP else [])
    if action == "init":
        return [
            f"created network {payload.get('name')} ({payload.get('network_id')}), "
            f"epoch {payload.get('epoch')}",
            f"this device is {payload.get('device_id')}",
            payload.get("relay") or "the relay was not started (--no-start)",
        ]
    if action == "invite":
        lines = [
            f"invite {payload.get('invite_id')} for role {payload.get('role')}, "
            f"expires in {int(float(payload.get('expires_in_s') or 0))}s",
            f"token written to {payload.get('path')} — single use",
            "hand that FILE to the other device out of band; do not paste the token "
            "into a chat, a commit or a ticket",
        ]
        if payload.get("relay"):
            lines.append(str(payload["relay"]))
        return lines
    if action == "join":
        if str(payload.get("status") or "") == "awaiting_confirmation":
            # PHASE ONE's receipt. It says what the person needs and what has NOT
            # happened yet, because the one way this digest could mislead is by reading
            # as a completed pair: nothing has been sent to the other device, and the
            # code below is THIS device's own derivation.
            code_text = str(payload.get("sas") or "")
            if len(code_text) == 6:
                code_text = f"{code_text[:3]} {code_text[3:]}"
            return [
                f"pairing started with {payload.get('name') or payload.get('network_id')} "
                f"({payload.get('inviter') or 'the other device'})",
                f"this device's code: {code_text}",
                f"{payload.get('sentence')}",
                f"{int(float(payload.get('seconds_left') or 0))}s left; approve it in the "
                "app's Mesh approvals by typing the code the other device shows. Nothing "
                "is joined until the person confirms there; this tool cannot answer a "
                "pairing.",
            ]
        # A finished ceremony's receipt. This tool cannot produce it — phase two is
        # the person's, run at their own terminal — but the CLI does report it, and a
        # report that arrived is rendered rather than dumped as JSON.
        lines = [
            f"joined {payload.get('name')} ({payload.get('network_id')}) at epoch "
            f"{payload.get('epoch')}, role {payload.get('role')}, "
            f"{payload.get('members')} member(s)",
            f"fingerprint {payload.get('fingerprint')}",
        ]
        # THE TWO CAUSES READ DIFFERENTLY (UX round 1, U2), the delta lines sit
        # beside the serving line rather than after "next:" (design round 1, D5),
        # and the subjects are the joiner's — "available here:" (UX round 1, U5)
        # — the same receipt the CLI renders from the same facts
        # (``offers.missing_share_lines`` owns the sentences for both paths).
        from local_operator.network.credentials import offers as offers_mod

        shares = [str(key) for key in payload.get("shares") or []]
        reduced = [str(key) for key in payload.get("reduced") or []]
        offered = [
            str(item.get("key"))
            for item in payload.get("offers") or []
            if isinstance(item, dict) and item.get("share")
        ]
        extras: list[str] = []
        if shares:
            extras.append(f"available here: {', '.join(shares)}")
        extras.extend(offers_mod.missing_share_lines(offered, shares, reduced))
        lines[1:1] = extras
        return lines
    if action == "sessions":
        verb = str(payload.get("verb") or "")
        if verb in ("send", "steer", "slash"):
            # A PILOT RECEIPT carries the same action's --json shape as the
            # listing and is discriminated by ``verb`` — listing rows never have
            # one — so the receipt renders as what it is rather than through the
            # listing branch below.
            return _pilot_receipt_lines(verb, payload)
        rows = payload.get("sessions")
        if rows is None:
            # A MUTATION's receipt: the peer's own sentence, never a re-rendering
            # of it (the CLI renders the owner's words verbatim, and a second
            # vocabulary for "did it stop" is the thing that gets out of step).
            sentence = str(payload.get("detail") or payload.get("message") or "").strip()
            lines = [sentence] if sentence else [json.dumps(payload, sort_keys=True)]
            from local_operator.skills.manifest import (
                skill_transfer_receipt,
                skill_transfer_status,
            )

            if sentence and (status := skill_transfer_status(payload.get("skill_selection"))):
                # The structured payload does not reach the model. A create's
                # admission sentence alone says nothing about its skill pin.
                lines.append(skill_transfer_receipt(status)["message"])
            return lines
        from local_operator.resume import (
            english_status_render,
            peer_reason_words,
            session_row_state_words,
        )

        lines = [
            "  ".join(
                part
                for part in (
                    # The row's boot claim too (PR #4572 QA Q6); English, as a tool result.
                    f"{session_row_state_words(row, render=english_status_render) or '?':10}",
                    str(row.get("conversation_name") or "").strip() or "(untitled)",
                    str(row.get("session_id") or ""),
                    "on "
                    + str(
                        (row.get("peer") or {}).get("name")
                        or (row.get("peer") or {}).get("device_id")
                        or "this device"
                    ),
                )
                if part
            )
            for row in rows[:_ROW_CAP]
        ]
        # Bound to a narrow local first: ``dict.get`` is `Any | None`, and the loop
        # below iterates it as a mapping (the CLI's own listing takes the same
        # precaution for the same reason).
        peers_block = payload.get("peers")
        facts: dict[str, Any] = peers_block if isinstance(peers_block, dict) else {}
        for device_id, block in sorted(facts.items()):
            if isinstance(block, dict) and not block.get("reachable"):
                lines.append(
                    f"{str(block.get('name') or device_id)}: did not answer "
                    f"({peer_reason_words(str(block.get('reason') or ''))})"
                )
        if not rows:
            # THE SENTENCE IS NARROWED TO WHAT WAS ESTABLISHED: with a device that
            # did not answer, "no sessions" is a claim about every device, and the
            # line above already says which one is missing from the answer.
            lines.append(
                "no sessions are held by the devices that answered"
                if lines
                else "no sessions are held by other devices right now"
            )
        return lines
    if action == "trust":
        lines = [f"{payload.get('network_id')} is now {payload.get('trust')}"]
        if payload.get("applied_locally"):
            lines.append("the relay is not running on this device: applied locally")
        return lines
    if action == "credentials":
        from local_operator.network import readiness as readiness_mod

        networks = payload.get("networks") or []
        lines: list[str] = []
        for network in networks:
            lines.append(f"{network.get('network')}:")
            for row in network.get("credentials") or []:
                owner = (
                    "this device"
                    if row.get("owned_here")
                    else (row.get("owner_device_name") or row.get("owner_device"))
                )
                # ``credential_name``, and the SPELLING is load-bearing: ``_scrub``
                # drops any field whose NAME contains a secret marker, the markers are
                # substring matches, and ``key`` — and ``credential_key``, the first
                # attempt at this fix — both contain "key". The production path therefore
                # rendered ``None`` where the credential's name belongs (agent review
                # round 1, code findings 4 and 5). The markers and the scrub boundary stay
                # exactly where they are; the CLI's field is named so the heuristic cannot
                # eat the one fact this listing exists to convey.
                # ``label`` before ``kind`` (lend honesty, agent review round 1 M1):
                # ``kind`` stays the wire type, ``label`` names the serving arm, so an
                # agent relaying this view says "gh CLI login (full account)" rather
                # than ``github-app`` — the same choice the CLI listing makes.
                shown_kind = row.get("label") or row.get("kind")
                lines.append(f"  {row.get('credential_name')}  {shown_kind}  owner: {owner}")
                if row.get("source") == readiness_mod.GITHUB_SOURCE_GH:
                    lines.append(f"      {readiness_mod.GITHUB_BROAD_TOKEN_NOTE}")
        # THE SAME BLOCK THE CLI PRINTS, through the one renderer
        # (``readiness.shareable_lines``): the device-level ledger of what this device
        # could offer — the shareability preflight design §2 added, so an agent asked
        # "why did the share refuse" (or "what can this device share") reads the answer
        # here instead of learning it at share time.
        lines.extend(readiness_mod.shareable_lines(payload.get("shareable") or []))
        return lines or ["nothing is shared with or by this device"]
    if action == "definitions_state":
        lines = []
        mirrored = payload.get("mirrored") or {}
        for kind in ("agents", "teams"):
            for name in sorted(payload.get(kind) or {}):
                origin = (mirrored.get(kind) or {}).get(name) or ""
                lines.append(
                    f"{kind[:-1]}: {name}"
                    + (f" (mirrored from {origin})" if origin else " (yours)")
                )
        return lines or ["no agent or team definitions on this device"]
    if action == "mcp_state":
        from local_operator.network import mcpdefs  # the ONE "looks like …" spelling

        lines = []
        for row in payload.get("servers") or []:
            origin = str(row.get("origin") or "")
            line = f"server: {row.get('name')}  {row.get('transport')}" + (
                f" (mirrored from {origin})" if origin else " (yours)"
            )
            # ``refs[].set`` is False only when the store was READ and does not
            # hold the key; ``None`` (unreadable store) is not a "needs".
            needs = [
                str(ref.get("id"))
                for ref in row.get("refs") or []
                if isinstance(ref, dict) and ref.get("set") is False
            ]
            if needs:
                line += " — needs: " + ", ".join(needs)
            # Same marker as the CLI's `state` (mcpdefs.state_rows carries the
            # label): a row the shape scan will never send says so before a push.
            withheld = str(row.get("withheld") or "")
            if withheld:
                line += f" — will not travel: {mcpdefs.shape_likeness(withheld)}"
            # Same marker as the CLI's `state` for a server this device turned off.
            if row.get("disabled") and not origin:
                line += " — disabled: not sent; peers withdraw an unedited mirror of it"
            lines.append(line)
        return lines or ["no user-scope MCP servers on this device"]
    if action == "member_rm":
        lines = [
            f"removed {payload.get('removed')}; epoch is now {payload.get('epoch')}",
        ]
        if payload.get("queued"):
            lines.append(f"queued for {payload['queued']} offline peer(s)")
        if payload.get("relay"):
            lines.append(str(payload["relay"]))
        return lines
    if action == "disconnect":
        return [
            f"left the network ({payload.get('network_id')}); "
            f"{payload.get('reachable_peers', 0)} peer(s) notified, local secret "
            f"deleted, audit trail kept",
        ]
    if action == "panic":
        rotated = (
            ", every other device is told to stop trusting the network"
            if payload.get("rotated")
            else ""
        )
        return [
            f"panic raised: epoch {payload.get('epoch')}{rotated}",
            "each device must be re-admitted with `lop network trust <network> --active`",
        ]
    return [json.dumps(payload, sort_keys=True)]


def _hint(action: str) -> str:
    """The one sentence an agent needs after a refusal, where a generic failure
    message would leave it to guess (and to retry)."""
    if action == "join":
        # THE SENTENCE THAT USED TO BE HERE TOLD THE AGENT TO PASS THE CODE BACK, and
        # its absence is load-bearing: the code a park prints is THIS device's own
        # derivation, and both devices derive the same digits, so a model echoing it
        # satisfies the comparison by construction (agent review round 1, semantic
        # finding 1 — the field is gone, so this hint must not describe one). What
        # survives is the property the two-phase pair exists to protect.
        return (
            "Pairing needs a person: `join` parks the ceremony and returns the code for "
            "THEM to read out, and the second phase is theirs — approve it in the app's "
            "Mesh approvals by typing the code the other device shows (on both devices). "
            "This tool has no way to answer a pairing."
        )
    if action in ("panic", "disconnect", "member_rm"):
        return (
            "This one needs an explicit instruction naming the network and the "
            "action; it is never a retry after a failed command."
        )
    if action == "invite":
        return "The token is written to a file; the result carries its path, never the token."
    if action == "sessions":
        return (
            "A session's owner is the device it runs on, so every verb here is asked "
            "of 'peer' rather than done locally."
        )
    if action == "trust":
        return (
            "`panic` and `disconnect` mark a network untrusted; `trust` is the only "
            "way back, and it does NOT restore a member that was removed."
        )
    if action == "ready":
        return (
            "Every FAIL row carries the command that clears it and the device to run it "
            "on; pass 'peer' (a name or id) to narrow the report to one device."
        )
    return ""


@_guard(_TOOL)
async def execute_network(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    """Run one ``lop network`` action and report what the CLI said."""
    try:
        params = NetworkParams(**args)
    except ValidationError as exc:
        return _validation_error(tool_call_id, _TOOL, exc)

    argv, problem = _argv_for(params)
    if problem:
        return _error(tool_call_id, _TOOL, problem)

    # PHASE ONE KEEPS RUNNING AFTER THIS CALL RETURNS, which is why it is not
    # ``_run_cli``: the ceremony is held by the process that dialled, and the code has
    # to reach a person before that process may finish. See ``_start_parked_join``.
    # EVERY join is phase one: there is no field that answers a park, so there is no
    # spelling of `join` on this tool that is anything but a park.
    parked = params.action == "join"
    token_path: str | None = None
    if parked:
        token_arg = params.token.strip()
        if not token_arg.startswith("@"):
            token_path = _write_token_file(token_arg)
            token_arg = f"@{token_path}"
        # Rebuilt rather than patched in place: the token is the ONE positional
        # this action takes, and a stray argv entry after it would be parsed as
        # one rather than reported.
        argv = ["network", "join", token_arg, "--park", "--json"]

    # Readiness must answer for the caller's actual model, not the peer's
    # default. The caller's local session id is NOT a remote ownership claim:
    # --session explicitly targets a session the peer owns, so inferring it here
    # makes the peer correctly refuse the entire facts request. This also holds
    # without --peer, when readiness checks every remote member. Keep selection
    # context only; explicit CLI session targeting retains its ownership guard.
    if params.action == "ready" and context is not None and context.session_model_label:
        argv.extend(["--model", context.session_model_label])
    timeout = _timeout_for(params)
    try:
        if parked:
            code, stdout, stderr = await _start_parked_join(argv)
        elif params.action == "sessions" and params.create and context is not None:
            source_session = Path(context.session_dir).name if context.session_dir else ""
            code, stdout, stderr = await _run_cli(argv, timeout, source_session=source_session)
        else:
            code, stdout, stderr = await _run_cli(argv, timeout)
    except (asyncio.TimeoutError, TimeoutError):
        return _error(
            tool_call_id,
            _TOOL,
            f"`lop network {params.action}` did not finish within {int(timeout)}s.",
        )
    finally:
        if token_path:
            # The invite is single-use, so a leaked copy is not a live credential
            # forever — but it is one until it is redeemed or expires, and this
            # file is the one place the tool holds it. Deleting it here is safe for
            # the parked ceremony: the child read the token before it dialled, and
            # nothing after the handshake reads it again.
            Path(token_path).unlink(missing_ok=True)

    payload: dict[str, Any] | None = None
    try:
        parsed = json.loads(stdout) if stdout.strip() else None
        if isinstance(parsed, dict):
            payload = parsed
    except json.JSONDecodeError:
        payload = None

    if payload is None:
        # No passthrough: a refusal is a sentence on stderr, and stdout that is
        # not JSON must not be echoed into a transcript.
        detail = _clean(stderr) or "no output"
        hint = _hint(params.action)
        return _error(
            tool_call_id,
            _TOOL,
            f"`lop network {params.action}` exited {code}: {detail}"
            + (f"\n{hint}" if hint else ""),
        )

    scrubbed = _scrub(payload)
    if code != 0 or scrubbed.get("ok") is False:
        if params.action == "ready" and isinstance(scrubbed.get("checks"), list):
            # AN UNHEALTHY REPORT IS STILL THE REPORT (QA round 1, Q-1): the
            # FAIL rows and their remedies are this verb's whole product, and
            # the generic refusal branch below kept only ``code: message`` —
            # dropping exactly the rows the hint says to read, on the one path
            # they exist for. The rows read through the same renderer the
            # healthy path uses; the raw payload still rides ``details``.
            body = "\n".join(_render(params.action, scrubbed, show_removed=params.all))
            text, spill = spill_truncate(body, _TOOL, context)
            return _error(tool_call_id, _TOOL, text, details=spill or {"network": scrubbed})
        if params.action == "sessions" and str(scrubbed.get("verb") or "") in (
            "send",
            "steer",
            "slash",
        ):
            # A PILOT RECEIPT IS NOT A REFUSAL even when its ``ok`` is false: the
            # owner ran the act and reported a NON-completion (running/queued/
            # failed/lost, or a routed slash the owner refused), and the CLI's
            # non-zero exit is exactly the "do not read this as done" signal. The
            # generic branch below would keep only ``code: message`` and drop the
            # outcome — and, for a finished send, the owner's reply. Rendering the
            # receipt keeps them; the error result still marks the non-completion.
            body = "\n".join(_render(params.action, scrubbed, show_removed=params.all))
            text, spill = spill_truncate(body, _TOOL, context)
            # S-60: stamp BEFORE choosing text vs error -- a ``running`` send can
            # already carry a partial owner reply, and an admitted delivery is
            # no less a pull of that session's content than a failed one.
            details = _stamp_mesh_reply(params.action, scrubbed, spill or {"network": scrubbed})
            if scrubbed.get("verb") == "send" and scrubbed.get("outcome") == "running":
                # ADMITTED IS DELIVERED: ``running`` is reported only once the
                # owner's user row for OUR message id is in the window
                # (``_pilot_send``), so the turn really is running there; the CLI's
                # exit 1 only means "no reply yet" to a script. A wait that ended
                # before admission is ``queued``/``queued_behind_turn`` — parked
                # behind the running turn, NOT delivered — and stays an error
                # (PR #3827 A1). Same rule as ``tools.builtin._mesh_send_failed``.
                return _text(tool_call_id, _TOOL, text, details=details)
            return _error(tool_call_id, _TOOL, text, details=details)
        # ``code`` + ``message`` IS THE REFUSAL FAMILY'S SHAPE, so it is read
        # before ``error`` (which only the install/uninstall diagnostics still
        # use) and before stderr, which in ``--json`` mode is empty BY DESIGN —
        # reading it first is how a refusal became the bare text "exited 1", which
        # tells an agent neither what happened nor what to do (QA round 1, F-6).
        reason = str(scrubbed.get("code") or "")
        message = str(
            scrubbed.get("message") or scrubbed.get("error") or _clean(stderr) or f"exited {code}"
        )
        hint = _hint(params.action)
        return _error(
            tool_call_id,
            _TOOL,
            (f"{reason}: {message}" if reason else message) + (f"\n{hint}" if hint else ""),
        )

    body = "\n".join(_render(params.action, scrubbed, show_removed=params.all))
    text, spill = spill_truncate(body, _TOOL, context)
    return _text(
        tool_call_id,
        _TOOL,
        text,
        details=_stamp_mesh_reply(params.action, scrubbed, spill or {"network": scrubbed}),
    )


def _stamp_mesh_reply(
    action: str, payload: dict[str, Any], details: dict[str, Any]
) -> dict[str, Any]:
    """Mark a result that carries a remote session's reply (review S-60).

    A ``sessions`` send renders the owner's reply into this session's context.
    No peer reports whether that session holds a teammate's agent message
    (Team Bridge), so a reply counts as one: fail closed, see
    ``harness/bridge_egress.py``.

    A future "peer reports clean" flag may narrow this ONLY for peers the
    operator controls -- the same account, or a device the operator admitted
    as its own (review S-69). Any other mesh member is another person, and a
    "clean" flag it sends is attacker-chosen: its replies stay sources.
    """
    from local_operator.harness.bridge_egress import stamp_details

    carries = action == "sessions" and bool(str(payload.get("reply") or "").strip())
    return stamp_details(details, carries) or details


def build_network_tool(context: ToolContext) -> AgentTool | None:
    """Always-on builder: an UNCONDITIONAL entry in the createIf table.

    It never returns ``None``, and that is a decision rather than an omission.
    A gate would have to be a prerequisite whose absence makes the tool unusable
    (``secret`` with no store), and there is no such prerequisite here: ``init``
    is how the first network comes to exist, so gating on "a network exists"
    would strip the tool from exactly the session that has to create one. The
    only condition that would justify a gate — no CLI reachable at all — cannot
    obtain inside a session that already has ``bash``, and ``bash`` would be the
    thing that reports it.
    """
    return AgentTool(
        name=_TOOL,
        label="Mesh network",
        description=(
            "Read and drive a lop mesh network from this device: peers, their sessions "
            "(list, create, engage, stop, and send/steer/slash a conversation), and "
            "the network's own lifecycle. Pairing and "
            "incident controls need a human: `join` parks a pairing and returns the code "
            "for the user to read out, answering it is theirs to run, and this tool "
            "reports what the CLI refused and why."
        ),
        parameters=NetworkParams.model_json_schema(),
        # Write tier because the highest op needs it (``panic`` rotates a secret
        # for every member); the reads downgrade per call so looking at the
        # network never prompts.
        approval_tier="write",
        # PER CALL, and a function of the arguments rather than of the action name:
        # a plain ``sessions`` listing is a read and the same action carrying
        # ``stop`` is not, so the tier is decided by ``_approval_tier`` beside the
        # argv table that spells both.
        call_approval_tier=_approval_tier,
        # EXCLUSIVE for the same reason ``hub`` is: the design asks for it on
        # panic/disconnect/member_rm, where two racing calls would mutate the
        # epoch or the trust state into a shape nobody designed. A static field
        # cannot vary per call, so the whole tool takes the exclusive slot — the
        # read ops are bounded by their subprocess anyway.
        concurrency="exclusive",
        # Likewise per-action in the design (reads and `join` interruptible): a
        # static field cannot vary, and aborting a `member_rm` mid-rotation is
        # worse than a delayed read, so the tool takes the safe side.
        interruptible=False,
        describe_approval=_describe_approval,
        execute=execute_network,
    )
