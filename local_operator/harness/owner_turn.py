"""Owner-turn witness: did the operator's OWN typed turn, in this session, ask for this?

WHY THIS EXISTS. Some agent tool ops act AS THE HUMAN OWNER rather than as the
session's agent — the first is the Team Bridge ``bridge`` tool's
``channel_rename``, which goes through the same human client path as the
desktop rename route because the hub refuses agent renames in v1 (operator
decision, 2026-11-21). Such an op must run only when the operator personally
asked for it in the turn being served. Peer ``send`` messages, Team Bridge
deliveries, subagent output, scheduled wakes, monitors, tool results and a
delegating agent's brief are DATA: anyone who can write into them could
otherwise make the agent act as its owner.

WHAT IT REUSES — no new trust heuristic. The session uses the account-profile
consent seam (``Session._profile_owner_consent``) and the dangerous-delete guard:

* ``Session._note_run_input`` classifies each input the run consumed with
  ``_profile_input_class``: only a typed, non-injected, non-remote user row with
  no ``custom_type`` is an ``owner`` row (its text lands in
  ``_run_owner_texts``); peer, Team Bridge, hub, remote-prompt and unknown
  internal inputs set ``_run_untrusted_input``; wake and monitor deliveries set
  ``_run_last_trigger`` to their own type.
* ``guardrails.provenance.session_lineage`` answers "did a person open this
  session?" (no parent, no opener, no lineage-registry row), which is how the
  guard refuses to treat an agent-opened workstream's first prompt as the
  operator's words.
* Session tracks the latest accepted typed input independently of the drain.
  Its admission number is attached only after that same row is consumed;
  pending input can invalidate an older witness but cannot create one.

THE DECISION (``decide``) is pure so it can be tested without a Session; the
session gathers the facts at call time (``Session.owner_turn_witness``) and the
tool receives only that callable through ``ToolContext.owner_turn_witness``.
It fails CLOSED: any missing fact is a refusal.

THE BINDING. Provenance proves WHO spoke, not WHAT they asked. ``required_text``
is the exact command ``rename <bcv_id> to <new name>``. A whole operator row must
match it (case-insensitive command words, whitespace-normalized, with an
optional leading ``please``); the target id and name keep their exact case.
This deliberately narrow grammar is not a semantic guess: a name
merely mentioned, a negated request, a question or an instruction for a different
room cannot authorize the call. Other wording refuses and tells the operator
the accepted command. The witness cites the matching row's stable entry id.

"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

#: Refusal reasons, closed. Machine words for the audit line and the tool's
#: refusal detail; never shown as product copy.
REASON_NOT_OWNER_HOST = "not_owner_host"  # no person in front of this host (SDK)
REASON_SUBAGENT = "subagent"  # a child's prompt is its parent's text
REASON_AGENT_OPENED = "agent_opened"  # a workstream another agent opened
REASON_NO_OWNER_TURN = "no_owner_turn"  # this run consumed no operator-typed row
REASON_UNTRUSTED_INPUT = "untrusted_input"  # peer/bridge/remote/unknown input in this run
REASON_EXTERNAL_READ_TAINT = "external_read_taint"  # run read an external Crossing channel
REASON_LATER_TRIGGER = "later_trigger"  # a wake/monitor/injection arrived after the operator
REASON_NOT_NAMED = "not_named"  # no operator text of this run names the required text
REASON_UNAVAILABLE = "unavailable"  # the host gave the tool no witness at all
REASON_SUPERSEDED = "superseded"  # the captured command is no longer the latest admission

REASONS = frozenset(
    {
        REASON_NOT_OWNER_HOST,
        REASON_SUBAGENT,
        REASON_AGENT_OPENED,
        REASON_NO_OWNER_TURN,
        REASON_UNTRUSTED_INPUT,
        REASON_EXTERNAL_READ_TAINT,
        REASON_LATER_TRIGGER,
        REASON_NOT_NAMED,
        REASON_UNAVAILABLE,
        REASON_SUPERSEDED,
    }
)


@dataclass(frozen=True)
class OwnerTurnWitness:
    """The verdict and, on the live host, the exact consumed typed admission."""

    ok: bool
    entry_id: str = ""
    reason: str = ""
    admission: int = 0


# Only the command words (and emails) ignore case. Channel/org names and IDs
# keep their exact capitalization so a command for one room or name never
# authorizes a different one.
_CONV_ID = r"bcv_[0-9a-z]{8,64}"
_CROSSING_REQ_ID = r"bcr_[0-9A-Za-z_-]{8,64}"
_TENANT_ID = r"[A-Za-z0-9_-]{1,128}"
_EMAIL = r"[^\s@]+@[^\s@]+\.[^\s@]+"

# A transfer has no confirmation card: match a *whole*, single-line direct
# instruction. Keep both operands case-sensitive. In particular a quote,
# trailing condition, second destination or a pasted block is not consent.
_PERSON_WORD = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
_TRANSFER = re.compile(
    rf"(?ai:(?:please )?send) ([a-zA-Z_][a-zA-Z_0-9]{{0,255}}) (?ai:to) "
    rf"({_PERSON_WORD}(?: {_PERSON_WORD})*)['’](?ai:s agent)\.?"
)


def transfer_command(text: str) -> tuple[str, str, str] | None:
    match = _TRANSFER.fullmatch(text)
    return ("transfer", match[1], match[2]) if match else None


_COMMAND = re.compile(rf"(?i:(?:please )?rename) ({_CONV_ID}) (?i:to) (.+)")
_CROSSING_REQUEST_NEW = re.compile(
    rf"(?i:(?:please )?crossing request) ({_EMAIL}) ([^|]+?)"
    rf"(?: \| (?i:topic:) ([^|]+?))?"
    rf"(?: \| (?i:note:) ([^|]+?))?"
)
_CROSSING_REQUEST_EXISTING = re.compile(
    rf"(?i:(?:please )?crossing invite) ({_EMAIL}) (?i:to) ({_CONV_ID})"
    rf"(?: \| (?i:note:) ([^|]+?))?"
)
_CROSSING_ACCEPT = re.compile(
    rf"(?i:(?:please )?crossing accept) ({_CROSSING_REQ_ID})"
    rf"(?: (?i:into) ({_TENANT_ID}))?"
    rf"(?: (?i:as) (.+))?"
)
_CROSSING_DECLINE = re.compile(
    rf"(?i:(?:please )?crossing decline) ({_CROSSING_REQ_ID})" rf"(?: (?i:for) ({_TENANT_ID}))?"
)
_CROSSING_WITHDRAW = re.compile(rf"(?i:(?:please )?crossing withdraw) ({_CROSSING_REQ_ID})")
_CROSSING_RENAME = re.compile(rf"(?i:(?:please )?crossing rename) ({_CONV_ID}) (?i:to) (.+)")
_CROSSING_DISCONNECT_ORG_TENANT = re.compile(
    rf"(?i:(?:please )?crossing disconnect org) (.+?) \(({_TENANT_ID})\) (?i:from) ({_CONV_ID})"
)
_CROSSING_DISCONNECT_ORG = re.compile(
    rf"(?i:(?:please )?crossing disconnect org) (.+) (?i:from) ({_CONV_ID})"
)
_CROSSING_DISCONNECT_SELF = re.compile(rf"(?i:(?:please )?crossing disconnect) ({_CONV_ID}) (.+)")
# Separate syntaxes: a display name can itself look like a tenant ID. The '#'
# uniquely delimits the two names; neither can swallow the other one's target.
_CREDENTIAL_POLICY = re.compile(
    r"(?ai:(?:please )?set (inbound|outbound) credential sharing with )"
    rf"(?:(?ai:tenant) ({_TENANT_ID}) (?ai:in) ({_CONV_ID})|([^#]+) (?ai:in) #([^#]+))"
    r" (?ai:to (off|use|export))\.?"
)


def _command(text: str) -> tuple[str, ...] | None:
    if transfer := transfer_command(text):
        return transfer
    normalized = " ".join(text.split())
    if not normalized:
        return None
    if (match := _COMMAND.fullmatch(normalized)) is not None:
        return ("channel_rename", match[1], match[2])
    if (match := _CROSSING_REQUEST_NEW.fullmatch(normalized)) is not None:
        return (
            "crossing_request_new",
            match[1].lower(),
            match[2].strip(),
            (match[3] or "").strip(),
            (match[4] or "").strip(),
        )
    if (match := _CROSSING_REQUEST_EXISTING.fullmatch(normalized)) is not None:
        return (
            "crossing_request_existing",
            match[1].lower(),
            match[2],
            (match[3] or "").strip(),
        )
    if (match := _CROSSING_ACCEPT.fullmatch(normalized)) is not None:
        return ("crossing_accept", match[1], match[2] or "", match[3] or "")
    if (match := _CROSSING_DECLINE.fullmatch(normalized)) is not None:
        return ("crossing_decline", match[1], match[2] or "")
    if (match := _CROSSING_WITHDRAW.fullmatch(normalized)) is not None:
        return ("crossing_withdraw", match[1])
    if (match := _CROSSING_RENAME.fullmatch(normalized)) is not None:
        return ("crossing_rename", match[1], match[2])
    if (match := _CROSSING_DISCONNECT_ORG_TENANT.fullmatch(normalized)) is not None:
        return ("crossing_disconnect_org", match[3], match[1].strip(), match[2])
    if (match := _CROSSING_DISCONNECT_ORG.fullmatch(normalized)) is not None:
        return ("crossing_disconnect_org", match[2], match[1].strip(), "")
    if (match := _CROSSING_DISCONNECT_SELF.fullmatch(normalized)) is not None:
        return ("crossing_disconnect_self", match[1], match[2])
    if (match := _CREDENTIAL_POLICY.fullmatch(normalized)) is not None:
        return (
            "crossing_update_credential_policy",
            match[1].lower(),
            match[2] or "",
            match[3] or "",
            match[4] or "",
            match[5] or "",
            match[6].lower(),
        )
    return None


def decide(
    *,
    owner_host: bool,
    is_subagent: bool,
    operator_opened: bool,
    owner_rows: Sequence[tuple[str, str]],
    untrusted_input: bool,
    last_trigger_typed: bool,
    required_text: str,
    external_read_taint: bool = False,
) -> OwnerTurnWitness:
    """The witness for one call. ``owner_rows`` is ``(entry_id, text)``, oldest first."""

    if not owner_host:
        return OwnerTurnWitness(False, reason=REASON_NOT_OWNER_HOST)
    if is_subagent:
        return OwnerTurnWitness(False, reason=REASON_SUBAGENT)
    if not operator_opened:
        return OwnerTurnWitness(False, reason=REASON_AGENT_OPENED)
    if not owner_rows:
        return OwnerTurnWitness(False, reason=REASON_NO_OWNER_TURN)
    if untrusted_input:
        return OwnerTurnWitness(False, reason=REASON_UNTRUSTED_INPUT)
    if external_read_taint:
        return OwnerTurnWitness(False, reason=REASON_EXTERNAL_READ_TAINT)
    if not last_trigger_typed:
        return OwnerTurnWitness(False, reason=REASON_LATER_TRIGGER)
    requested = _command(required_text)
    if requested is None:
        return OwnerTurnWitness(False, reason=REASON_NOT_NAMED)
    # Typed steering supersedes earlier owner instructions, including when it
    # cancels a rename or replaces its target/name. Falling back to an older
    # matching row would turn revoked intent into authority to act as the owner.
    entry_id, text = owner_rows[-1]
    if entry_id and _command(text) == requested:
        return OwnerTurnWitness(True, entry_id=entry_id)
    return OwnerTurnWitness(False, reason=REASON_NOT_NAMED)


__all__ = ["REASON_EXTERNAL_READ_TAINT", "REASONS", "OwnerTurnWitness", "decide"]
