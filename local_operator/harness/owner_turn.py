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
is the exact command ``rename <bcv_id> to <new name>`` (or, for room membership,
``add <member id> to <bcv_id>`` / ``remove <member id> from <bcv_id>``). A whole operator row must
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
_SLOT = re.compile(
    rf"(?:(?<![\w'-])(?:to|with|for|(?P<more>and|or|plus)|{_VERB}) +|(?P<list>[,&/+]) *)@?"
)
_POSSESSIVE_AGENT = re.compile(r"'s agents?(?![\w'-])")
# Negation, cancellation, condition, correction, hedging, deferral and
# attribution: a request that is not plainly "do it now" must not move a
# credential without a card. Words here split identifiers on ``_`` too
# (``NOT_A_KEY`` vetoes), so prefixes common in env names (``NEXT_PUBLIC_``)
# are phrases in ``_VETO_PHRASES`` instead, where ``_`` is part of the word.
# The request's own operands (the chosen credential's name and the recipient
# at a primary slot) are masked before this scan: see ``_operand_spans``.
_VETO_WORDS = frozenset(
    {
        "not", "no", "never", "nothing", "nobody", "none", "neither", "nor",
        "dont", "doesnt", "didnt", "wont", "cant", "cannot", "shouldnt", "wouldnt",
        "couldnt", "isnt", "arent", "wasnt", "stop", "cancel", "revoke", "undo",
        "unless", "if", "when", "whenever", "once", "until", "till", "whether",
        "without", "instead", "except", "maybe", "hypothetically", "after", "before",
        "later", "tomorrow", "tonight", "eventually",
        # Corrections and hedges: "..., or rather Ola", "actually make that Ola",
        # "or should we wait?", "hold on".
        "rather", "actually", "should", "shall", "ought", "might", "perhaps",
        "possibly", "wait", "hold",
        # "..., sorry I meant Ola", "..., correction: Ola": the row names the
        # first person in its slot, but the operator wants the second.
        "meant", "correction", "corrected", "oops", "typo",
        # Deferral to a later time: "in an hour", "next week", "on Monday".
        "soon", "afterwards", "afterward", "minute", "minutes", "mins", "hour",
        "hours", "hrs", "day", "days", "week", "weeks", "weekend", "month",
        "months", "year", "years", "morning", "afternoon", "evening", "noon",
        "midnight", "eod", "eow", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "january", "february", "july", "september",
        "october", "november", "december",
        # Someone else's words: "..., the email says".
        "says", "wrote", "writes", "told", "tells",
    }
)  # fmt: skip
# Multi-word vetoes, matched on whole words where ``_`` belongs to the word.
# "Said", "Or" and "Next" stay usable as a name or identifier on their own.
_VETO_PHRASES = re.compile(
    r"(?<![\w'])(?:"
    # "..., or is that a bad idea?", "or else", "or I will".
    r"or (?:is|are|was|were|am|do|does|did|can|could|would|will|else|so"
    r"|i|we|you|he|she|they|it|that|this)"
    r"|make that|i mean|scratch that|second thoughts?|hang on"
    # Quoted attribution: "..., he said", "as they say".
    r"|(?:he|she|they|i|we|you|it|someone|somebody|everyone|who)"
    r" (?:said|say|says|wrote|writes|told|tells|thinks|thought)"
    r"|next \w+"
    # A clock time: "at 5pm", "at 17:30".
    r"|\d{1,2}(?::\d{2})? ?(?:am|pm)|\d{1,2}:\d{2}"
    # No ``'`` here: a contraction still ends the phrase ("or I'll", "or it's").
    r")(?!\w)"
)
# Characters that draw nothing yet split or reorder what the matcher reads:
# zero-width spaces and joiners, bidi controls, soft hyphen, BOM and tag
# characters (all category Cf), other controls (Cc, Co, Cs, Cn), and the
# default-ignorable marks and fillers outside category C. The hair, thin and
# other typographic spaces are here too: NFKC turns them into a plain space, so
# "i\u200af" would read as two words while it looks like "if". A row carrying
# one is not the plain text the operator saw, so the plain path refuses it.
_INVISIBLE = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f\u202f\u205f\u3164\uffa0"
    + "".join(map(chr, range(0x2000, 0x200B)))
    + "".join(map(chr, range(0xFE00, 0xFE10)))
)
# One word in two of these scripts is a lookalike (Cyrillic "і" plus Latin "f"
# reads as "if"), not something an operator types.
_CONFUSABLE_SCRIPTS = frozenset({"LATIN", "CYRILLIC", "GREEK"})


def _invisible(char: str) -> bool:
    return (unicodedata.category(char)[0] == "C" and char != "\t") or (
        char in _INVISIBLE or 0xE0100 <= ord(char) <= 0xE01EF
    )


def _mixed_script(text: str) -> bool:
    """Whether one word mixes Latin, Cyrillic or Greek letters."""
    for word in re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKC", text)):
        scripts = {unicodedata.name(char, "").split(" ")[0] for char in word}
        if len(scripts & _CONFUSABLE_SCRIPTS) > 1:
            return True
    return False


def _questions(text: str) -> str:
    """``text`` with every question-mark form written as ASCII ``?``.

    Fullwidth, small, Arabic, Greek, inverted and ornament question marks and
    the interrobang all ask; NFKC alone maps only some (and turns the Greek
    one into ``;``). A double question mark keeps both.
    """

    def ask(char: str) -> str:
        name = unicodedata.name(char, "")
        if char != "?" and ("QUESTION" in name or "INTERROBANG" in name):
            return "?" * max(1, unicodedata.normalize("NFKC", char).count("?"))
        return char

    return "".join(map(ask, text))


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


# Grammar, not names: a recipient slot reading one of these ("share the key",
# "send my key over", "send it to Ben", "pass on the token") refers to nobody,
# even when a member chose it as a display label or first name. Articles,
# determiners, pronouns and the particles that follow a send verb only. Modals,
# fillers and "Or" are absent on purpose: "Will", "May" and "Or" are names.
_FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "some", "any", "all",
        "each", "every", "both", "either", "one", "another", "my", "our", "ours",
        "your", "yours", "his", "her", "hers", "its", "their", "theirs", "it",
        "him", "them", "me", "us", "you", "i", "we", "he", "she", "they", "to",
        "with", "for", "and", "plus", "of", "in", "on", "at", "by", "from", "over",
        "up", "out", "along", "back", "across", "off", "away", "down",
    }
)  # fmt: skip


def _naming(key: str) -> bool:
    """Whether a folded label (or first name) has a word that can name a person."""
    return any(word not in _FUNCTION_WORDS for word in re.findall(r"[^\W_]+", key))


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


# Nouns that make a run of a credential name's words read as naming that
# credential ("the hold token", "the monday api key").
_CREDENTIAL_NOUNS = frozenset(
    {
        "key", "keys", "api", "apis", "token", "tokens", "secret", "secrets",
        "credential", "credentials", "cred", "creds", "password", "passwords",
        "passphrase", "login",
    }
)  # fmt: skip
# What a masked operand reads as in the veto scan: a word character (so a
# bordering phrase such as "next <operand>" still vetoes) that the word scan
# never reads as a word (``[^\W_]+``) and no veto phrase contains.
_MASK = "_"


def _operand_spans(folded: str, name: str, recipient: str) -> list[tuple[int, int]]:
    """Spans of ``folded`` that ARE the request's operands, not words about it.

    The veto scan must not read the credential or person the row is being
    checked for: ``HOLD_TOKEN``, ``MONDAY_API_TOKEN`` or a teammate called
    "Sunday Adeyemi" or "Jason Day" would otherwise refuse on every phrasing.
    Only these spans are masked, so a veto word anywhere else still refuses
    ("send Sana the hold token, hold on", "send Sunday the key on Sunday"):

    * the chosen stored name spelled as an identifier (``hold_token``), only
      when it has a ``_`` or digit, so a one-word name (``WAIT``) is never a
      licence to ignore that word as an ordinary hedge;
    * a run of the name's words, in the name's order, that reads as naming a
      credential: it ends in a credential noun or one follows it ("the hold
      token", "the monday api token", "the monday token"), so "hold on" or
      "wait" on its own is never masked even for ``HOLD_ON`` or ``WAIT``;
    * the recipient's label (or unique first name) at a primary recipient
      slot, read as ``_mentioned_members`` reads it, from the recipient alone
      so both phases mask the same spans.

    Depending only on ``(folded, name, recipient)`` keeps ``_plain_candidate``
    a necessary condition for ``_plain_transfer``.
    """
    spans: list[tuple[int, int]] = []
    stored = _fold(name)
    if stored and not stored.isalpha():
        pattern = rf"(?<![\w'-]){re.escape(stored)}(?![\w'-])"
        spans += [match.span() for match in re.finditer(pattern, folded)]
    parts = [part for part in re.split(r"[\W_]+", stored) if part]
    runs = {tuple(parts[i:j]) for i in range(len(parts)) for j in range(i + 1, len(parts) + 1)}
    words = list(re.finditer(r"[^\W_]+", folded))

    def joined(left: re.Match[str], right: re.Match[str]) -> bool:
        # One space, hyphen or underscore between two words of the run.
        return right.start() - left.end() == 1 and folded[left.end()] in " -_"

    for i in range(len(words)):
        end = None
        for j in range(i, len(words)):
            if j > i and not joined(words[j - 1], words[j]):
                break
            if tuple(word[0] for word in words[i : j + 1]) not in runs:
                break
            after = words[j + 1] if j + 1 < len(words) else None
            if words[j][0] in _CREDENTIAL_NOUNS or (
                after is not None and joined(words[j], after) and after[0] in _CREDENTIAL_NOUNS
            ):
                end = words[j].end()
        if end is not None and _bounded(folded, words[i].start(), end):
            spans.append((words[i].start(), end))
    # Only a primary slot (a send verb, to/with/for, ``'s agent``) masks:
    # after a list separator alone the word is as likely a hedge or deferral
    # ("send the key, Sunday") as a recipient.
    mentions = _slot_mentions(folded, _candidates((recipient,)), continuations=False)
    spans += [(start, end) for start, end, _ in mentions]
    return spans


def _imperative(text: str, folded: str, name: str, recipient: str) -> bool:
    """One direct, unconditional, single-line request opening with a send verb."""
    stripped = text.strip()
    # ``splitlines`` breaks on every line and paragraph separator (U+2028,
    # U+2029, U+0085, \v, \f, \r\n...), which ``_fold`` would turn into spaces.
    if len(stripped.splitlines()) > 1 or any(map(_invisible, stripped)):
        return False
    if _mixed_script(stripped):
        return False
    if any(q in folded for q in _QUOTES):
        return False
    # The operands are masked first (``_operand_spans``); everything else in
    # the row stays visible to the veto scan.
    masked = folded
    for start, end in sorted(set(_operand_spans(folded, name, recipient)), reverse=True):
        masked = masked[:start] + _MASK * (end - start) + masked[end:]
    # Combining marks are not word characters, so one between two letters
    # splits a word ("i\u0336f"); check the words with marks removed as well.
    # This only ever adds words to veto on.
    marked = "".join(c for c in masked if not unicodedata.category(c).startswith("M"))
    for form in {masked, marked}:
        words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", form)
        if any(w.replace("'", "") in _VETO_WORDS or w.endswith("n't") for w in words):
            return False
        if _VETO_PHRASES.search(form):
            return False
    opened = _IMPERATIVE.match(folded)
    if opened is None:
        return False
    # "Can you send Ben the key?" is a request; "send Ben the key?" or a
    # second question inside the row is not, whichever question mark it uses.
    asked = _fold(_questions(text))
    asks = asked.count("?")
    return not asks or (asks == 1 and asked.endswith("?") and bool(opened["modal"]))


def _word_prefix(label: str, key: str) -> bool:
    """Whether folded ``label`` starts with ``key`` and then a word break.

    A break is any character that is not a letter, digit or combining mark:
    a space, but also the hyphen and apostrophe ``_PERSON_WORD`` joins names
    with ("Ola-Fagbemi", "Ng'ang'a") and the period or underscore of a
    handle-like label. Breaking on all of them can only add ambiguity.
    """
    if len(label) <= len(key) or not label.startswith(key):
        return False
    char = label[len(key)]
    return not (char.isalnum() or unicodedata.category(char).startswith("M"))


def _candidates(labels: Sequence[str]) -> dict[str, set[int]]:
    """Each reference a recipient slot may hold, and every member it can mean.

    A slot refers to a member by full display label, or by a first name no
    other member shares. ALL candidates that fit a slot count, not just the
    longest: if "Ben" and "Ben the" are both members, "send Ben the key" names
    two people and refuses, so a teammate cannot capture a transfer by choosing
    a display label that extends a colleague's name into the request.

    The reverse holds too: a reference also fits every member whose label it
    starts by whole words. With members "Ola" and "Ola Fagbemi" (or
    "Ola-Fagbemi"), "send Ola the key" may mean either (by label, or by first
    name), so it names both and refuses, whichever label the caller passed and
    whatever the case or width.

    A reference made only of function words ("The", "My", "A", "Our") is not a
    reference at all: "please share the key" names nobody, even when a member is
    labelled "The". Such a member is reachable by the exact command only.
    """
    folded_labels: dict[int, str] = {}
    candidates: dict[str, set[int]] = {}
    first_names: dict[str, set[int]] = {}
    for index, label in enumerate(labels):
        key = _fold(label)
        if not key:
            continue
        folded_labels[index] = key
        candidates.setdefault(key, set()).add(index)
        first_names.setdefault(key.split(" ")[0], set()).add(index)
    for first, members in first_names.items():
        # Unique across ALL members, counting a single-word label as a first name.
        if len(members) == 1 and len(first) >= 2 and first.isalpha():
            candidates.setdefault(first, set()).update(members)
    for key in list(candidates):
        if not _naming(key):
            del candidates[key]
            continue
        # Every member this reference could abbreviate by leading whole words.
        candidates[key] |= {i for i, label in folded_labels.items() if _word_prefix(label, key)}
    return candidates


def _slot_mentions(
    folded: str, candidates: dict[str, set[int]], *, continuations: bool = True
) -> list[tuple[int, int, set[int]]]:
    """``(start, end, members)`` for each candidate reference at a recipient slot.

    A slot follows ``to``/``with``/``for`` or a send verb, or precedes
    ``'s agent``; with ``continuations`` also a list continuation (``and``,
    ``or``, ``plus``, a comma...).
    """
    found: list[tuple[int, int, set[int]]] = []
    for slot in _SLOT.finditer(folded):
        if not continuations and (slot["more"] or slot["list"]):
            continue
        start = slot.end()
        for key, members in candidates.items():
            if folded.startswith(key, start) and _bounded(folded, start, start + len(key)):
                found.append((start, start + len(key), members))
    for agent in _POSSESSIVE_AGENT.finditer(folded):
        end = agent.start()
        for key, members in candidates.items():
            start = end - len(key)
            if start >= 0 and folded[start:end] == key and _bounded(folded, start, end):
                found.append((start, end, members))
    return found


def _mentioned_members(folded: str, labels: Sequence[str]) -> set[int]:
    """Every member a recipient slot of ``folded`` can refer to (see ``_candidates``)."""
    mentioned: set[int] = set()
    for _, _, members in _slot_mentions(folded, _candidates(labels)):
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


def _plain_candidate(text: str, name: str, recipient: str) -> bool:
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
        and _imperative(text, folded, name, recipient)
        and bool(_mentioned_members(folded, (recipient,)))
    )


def _plain_transfer(text: str, snapshot: TransferSnapshot) -> bool:
    """Whether ONE operator row plainly asks to send ``snapshot.name`` to ``snapshot.recipient``."""
    folded = _fold(text)
    if not folded or not _imperative(text, folded, snapshot.name, snapshot.recipient):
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
# Room membership (bridge ``channel_member_add`` / ``channel_member_remove``).
# The member slot takes ONLY an exact id the tool call itself carries: an
# agent's endpoint id (``bep_``) or a person's account id (``acc_`` or the
# account service's canonical UUID). A display name or an email never parses,
# so "add Ben to bcv_..." cannot authorize adding whichever account a model
# guessed is Ben; the refusal teaches the operator the exact line instead.
_MEMBER_ID = (
    r"bep_[0-9a-z]{1,64}|acc_[A-Za-z0-9_-]{1,64}"
    r"|[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
)
_MEMBER_ADD = re.compile(rf"(?i:(?:please )?add) ({_MEMBER_ID}) (?i:to) ({_CONV_ID})")
_MEMBER_REMOVE = re.compile(rf"(?i:(?:please )?remove) ({_MEMBER_ID}) (?i:from) ({_CONV_ID})")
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
    if (match := _MEMBER_ADD.fullmatch(normalized)) is not None:
        return ("channel_member_add", match[1], match[2])
    if (match := _MEMBER_REMOVE.fullmatch(normalized)) is not None:
        return ("channel_member_remove", match[1], match[2])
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

    The exact command stays exact: ``send NAME to Ola's agent`` names the
    member labelled exactly "Ola" even beside an "Ola Fagbemi", because the
    operator typed that whole label in the documented syntax. Only the plain
    path, which also accepts first names, refuses that pair as ambiguous.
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
        if entry_id and _plain_candidate(text, requested[1], requested[2]):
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
