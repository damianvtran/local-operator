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

TRANSFERS ALSO ACCEPT PLAIN LANGUAGE (``decide_transfer``). The operator asks
"send Ben the OpenAI key", not a rigid command, and a credential transfer has
no confirmation card. The exact ``send NAME to Label's agent`` row is still
accepted first. Otherwise the same latest operator row is bound against a
host snapshot (``TransferSnapshot``: the fresh team directory's display labels
and the store's record names/descriptions, never a value): the row must be a
direct imperative (no negation, condition, quote, relayed speech or second
line), name exactly the chosen recipient in a recipient slot, and single out
exactly the chosen credential. Anything short of that refuses; the model asks
the operator to name the person and credential plainly. Every provenance and
taint gate is ``decide``'s own, unchanged: plain language widens only WHAT the
operator may say, never WHO may say it.

"""

from __future__ import annotations

import re
import unicodedata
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
# Transfer only: the latest row is not the exact command but could be a plain
# request for it; still a refusal until checked against a host snapshot.
REASON_PLAIN_UNVERIFIED = "plain_unverified"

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
        REASON_PLAIN_UNVERIFIED,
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


@dataclass(frozen=True)
class TransferSnapshot:
    """Host-read facts a plain-language transfer row is bound against.

    ``labels`` holds EVERY directory member's display label, one entry per
    member (disabled and invited members included): a homonym anywhere vetoes,
    exactly like ``vault_agent.transfer._recipient``. ``secrets`` holds each
    transferable (non-reserved) record's ``(name, description)``; ``reserved``
    holds the reserved names, which can only veto. Metadata only, never a value.
    """

    name: str
    recipient: str
    labels: tuple[str, ...]
    secrets: tuple[tuple[str, str], ...]
    reserved: tuple[str, ...] = ()


# --- Plain-language transfer binding --------------------------------------
#
# Every rule below can only REFUSE more. Each refusal is the closed reason
# ``not_named``; no part of the typed row is reflected back to the model.

# The row must open with the request itself: optional politeness, then a send
# verb. This is what keeps "he said send ...", "did you send ..." and "should I
# share ..." from reading as the operator's own instruction.
_SEND_VERBS = ("send", "share", "give", "pass", "hand", "transfer", "forward")
_VERB = "(?:" + "|".join(_SEND_VERBS) + ")"
_FILLER = (
    r"(?:please|pls|plz|kindly|hey|hi|ok|okay|yes|yeah|yep|sure|alright|now|also|then"
    r"|and|just|go ahead and)"
)
_MODAL = r"(?:can|could|would|will) (?:you|u)"
_IMPERATIVE = re.compile(rf"(?:(?:{_FILLER}|(?P<modal>{_MODAL}))[ ,.!:;-]+)*{_VERB}(?![\w'-])")
# A slot keyword (or a send verb) is followed by who receives the credential.
# A list continuation ("and", "or", a comma...) is a slot too: "send Ben and
# Ola the key" names two people and must refuse, not quietly pick Ben.
_SLOT = re.compile(rf"(?:(?<![\w'-])(?:to|with|for|and|or|plus|{_VERB}) +|[,&/+] *)@?")
_POSSESSIVE_AGENT = re.compile(r"'s agents?(?![\w'-])")
# Negation, cancellation, condition and deferral: a request that is not plainly
# "do it now" must not move a credential without a card.
_VETO_WORDS = frozenset(
    {
        "not", "no", "never", "nothing", "nobody", "none", "neither", "nor",
        "dont", "doesnt", "didnt", "wont", "cant", "cannot", "shouldnt", "wouldnt",
        "couldnt", "isnt", "arent", "wasnt", "stop", "cancel", "revoke", "undo",
        "unless", "if", "when", "whenever", "once", "until", "till", "whether",
        "without", "instead", "except", "maybe", "hypothetically", "after", "before",
        "later", "tomorrow", "tonight", "eventually",
    }
)  # fmt: skip
# A quoted or code-fenced span is someone else's words, not this request.
_QUOTES = frozenset('"\u201c\u201d\u201e\u00ab\u00bb`')
# Words too generic to single out a credential. Function words and the
# request's own verbs are here so they never match a record's description.
_STOP_TOKENS = frozenset(
    {
        "key", "keys", "api", "apis", "token", "tokens", "secret", "secrets",
        "credential", "credentials", "cred", "creds", "vault", "password",
        "passwords", "passphrase", "login", "access", "account", "value", "the",
        "and", "for", "with", "from", "into", "onto", "over", "via", "this", "that",
        "these", "those", "its", "his", "her", "hers", "him", "she", "they", "them",
        "their", "our", "ours", "your", "yours", "you", "can", "could", "would",
        "will", "please", "pls", "plz", "kindly", "hey", "okay", "sure", "yes",
        "yeah", "yep", "alright", "now", "also", "then", "just", "ahead", "agent",
        "agents", "thanks", "thank", "use", "used", "using", "new", "old", "one",
        "all", "any", "here", "there", "what", "which", "who", "has", "have",
        "had", "was", "were", "are", "but", "too", "out", "off", "own", "team",
        "teammate", "copy", "same", "get", "got", "needs", "need", "wants", "want",
        *_SEND_VERBS,
    }
)  # fmt: skip


def _fold(text: str) -> str:
    """Compare in one space: NFKC, casefold, ASCII apostrophe, single spaces.

    Folding can only merge spellings, and a merge across two members or two
    records is treated as ambiguity, so it vetoes rather than selects.
    """
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(folded.replace("\u2019", "'").replace("\u2018", "'").split())


def _tokens(text: str) -> set[str]:
    return {token for token in re.split(r"[\W_]+", _fold(text)) if len(token) >= 3}


def _bounded(text: str, start: int, end: int) -> bool:
    """Whether ``text[start:end]`` is a whole mention, optionally possessive."""

    def word(char: str) -> bool:
        return char.isalnum() or char in "_-'"

    if start > 0 and word(text[start - 1]):
        return False
    if text[end : end + 1] == "'":
        return text[end : end + 2] == "'s" and not word(text[end + 2 : end + 3] or " ")
    return not word(text[end : end + 1] or " ")


def _imperative(text: str, folded: str) -> bool:
    """One direct, unconditional, single-line request opening with a send verb."""
    if any(char in text.strip() for char in "\r\n") or any(q in folded for q in _QUOTES):
        return False
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", folded)
    if any(w.replace("'", "") in _VETO_WORDS or w.endswith("n't") for w in words):
        return False
    opened = _IMPERATIVE.match(folded)
    if opened is None:
        return False
    # "Can you send Ben the key?" is a request; "send Ben the key?" or a
    # second question inside the row is not.
    asks = folded.count("?")
    return not asks or (asks == 1 and folded.endswith("?") and bool(opened["modal"]))


def _mentioned_members(folded: str, labels: Sequence[str]) -> set[int]:
    """Every member a recipient slot of ``folded`` can refer to.

    A slot follows ``to``/``with``/``for`` or a send verb, or precedes
    ``'s agent``. A slot refers to a member by full display label, or by a
    first name no other member shares. ALL candidates that fit a slot count,
    not just the longest: if "Ben" and "Ben the" are both members, "send Ben the
    key" names two people and refuses, so a teammate cannot capture a transfer
    by choosing a display label that extends a colleague's name into the request.
    """
    candidates: dict[str, set[int]] = {}
    first_names: dict[str, set[int]] = {}
    for index, label in enumerate(labels):
        key = _fold(label)
        if not key:
            continue
        candidates.setdefault(key, set()).add(index)
        first_names.setdefault(key.split(" ")[0], set()).add(index)
    for first, members in first_names.items():
        # Unique across ALL members, counting a single-word label as a first name.
        if len(members) == 1 and len(first) >= 2 and first.isalpha():
            candidates.setdefault(first, set()).update(members)
    mentioned: set[int] = set()
    for slot in _SLOT.finditer(folded):
        start = slot.end()
        for key, members in candidates.items():
            if folded.startswith(key, start) and _bounded(folded, start, start + len(key)):
                mentioned |= members
    for agent in _POSSESSIVE_AGENT.finditer(folded):
        end = agent.start()
        for key, members in candidates.items():
            start = end - len(key)
            if start >= 0 and folded[start:end] == key and _bounded(folded, start, end):
                mentioned |= members
    return mentioned


def _verbatim_name(text: str, folded: str, snapshot: TransferSnapshot) -> tuple[bool, str]:
    """``(named, name)``: whether the row spells stored names, and the one it picks.

    ``name`` is ``""`` when the row names none, or several distinct ones (one
    typed row authorizes one transfer, so two named credentials cannot both be
    honored and neither is guessed). Case variants of one name resolve only by
    an exact-case spelling.
    """
    names = [name for name, _ in snapshot.secrets] + list(snapshot.reserved)

    def spelled(name: str, haystack: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", haystack) is not None

    found = [name for name in names if spelled(_fold(name), folded)]
    if not found:
        return False, ""
    if len({_fold(name) for name in found}) != 1:
        return True, ""
    exact = [name for name in found if spelled(name, unicodedata.normalize("NFKC", text))]
    if len(found) == 1:
        return True, found[0]
    return True, exact[0] if len(exact) == 1 else ""


def _plain_candidate(text: str, recipient: str) -> bool:
    """Local precondition for ``_plain_transfer``, before any directory read.

    Necessary, never sufficient: the request shape holds and a recipient slot
    names the chosen label (or its first word). With the full directory a
    mention of the chosen member is one of these, so a row failing here can
    never pass ``_plain_transfer``. A negated, relayed or unrelated row thus
    refuses without a network call.
    """
    folded = _fold(text)
    return (
        bool(folded)
        and _imperative(text, folded)
        and bool(_mentioned_members(folded, (recipient,)))
    )


def _plain_transfer(text: str, snapshot: TransferSnapshot) -> bool:
    """Whether ONE operator row plainly asks to send ``snapshot.name`` to ``snapshot.recipient``."""
    folded = _fold(text)
    if not folded or not _imperative(text, folded):
        return False
    # Recipient: the slots must name exactly the chosen member, and that
    # member's label must be the exact one the caller passed.
    mentioned = _mentioned_members(folded, snapshot.labels)
    if len(mentioned) != 1 or snapshot.labels[next(iter(mentioned))] != snapshot.recipient:
        return False
    transferable = [name for name, _ in snapshot.secrets]
    if snapshot.name not in transferable or transferable.count(snapshot.name) != 1:
        return False
    # Credential: a stored name spelled in the row is decisive...
    named, name = _verbatim_name(text, folded, snapshot)
    if named:
        return name == snapshot.name
    # ...otherwise one distinctive word must single out exactly this record.
    # People's names are dropped first: they refer to the recipient, and a
    # record mentioning a teammate must not turn the request ambiguous.
    people: set[str] = set()
    for label in snapshot.labels:
        people |= _tokens(label)
    wanted = _tokens(folded) - _STOP_TOKENS - people
    matches = [
        name
        for name, description in snapshot.secrets
        if (_tokens(name) | _tokens(description)) - _STOP_TOKENS & wanted
    ]
    return matches == [snapshot.name]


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


def decide_transfer(
    *,
    owner_host: bool,
    is_subagent: bool,
    operator_opened: bool,
    owner_rows: Sequence[tuple[str, str]],
    untrusted_input: bool,
    last_trigger_typed: bool,
    required_text: str,
    snapshot: TransferSnapshot | None = None,
    external_read_taint: bool = False,
) -> OwnerTurnWitness:
    """The witness for one transfer call: exact command first, then plain language.

    ``decide`` runs unchanged first, so every provenance/taint refusal and the
    exact ``send NAME to Label's agent`` row behave exactly as before. Only its
    ``not_named`` refusal falls through to the plain-language binding, and only
    when the host supplied a snapshot for the SAME name and recipient. It reads
    ``owner_rows[-1]`` alone, for the same reason ``decide`` does: newer typed
    steering supersedes an older request.
    """
    verdict = decide(
        owner_host=owner_host,
        is_subagent=is_subagent,
        operator_opened=operator_opened,
        owner_rows=owner_rows,
        untrusted_input=untrusted_input,
        last_trigger_typed=last_trigger_typed,
        required_text=required_text,
        external_read_taint=external_read_taint,
    )
    requested = transfer_command(required_text)
    if requested is None:
        return verdict if not verdict.ok else OwnerTurnWitness(False, reason=REASON_NOT_NAMED)
    if verdict.ok or verdict.reason != REASON_NOT_NAMED:
        return verdict
    entry_id, text = owner_rows[-1]
    if snapshot is None:
        # Tell the caller a snapshot is worth fetching only when the row could
        # possibly pass; anything else stays a plain ``not_named``.
        if entry_id and _plain_candidate(text, requested[2]):
            return OwnerTurnWitness(False, reason=REASON_PLAIN_UNVERIFIED)
        return verdict
    if (
        not isinstance(snapshot, TransferSnapshot)
        or (
            "transfer",
            snapshot.name,
            snapshot.recipient,
        )
        != requested
    ):
        return OwnerTurnWitness(False, reason=REASON_NOT_NAMED)
    if entry_id and _plain_transfer(text, snapshot):
        return OwnerTurnWitness(True, entry_id=entry_id)
    return OwnerTurnWitness(False, reason=REASON_NOT_NAMED)


__all__ = [
    "REASON_EXTERNAL_READ_TAINT",
    "REASON_PLAIN_UNVERIFIED",
    "REASONS",
    "OwnerTurnWitness",
    "TransferSnapshot",
    "decide",
    "decide_transfer",
]
