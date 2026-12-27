"""B4b owner release: a work-scope screening hold the receiving person may Deliver or Discard.

WHY THIS EXISTS (operator decision a-3f46, 2026-11-04, reversing a-d9c6). Until
B4b a model-answer hold was cached with no expiry, there was no per-message
release, and the owner heard only a count after 60 minutes. A genuine relay
("send that to my aida so she can have a team work on these") was therefore
silently parked or bounced. B4b lets the RECEIVING person decide, per message,
for exactly one kind of decision: the screener said the message bids for new
work and nothing else. Everything here is behind ``team_bridge.hold_release``
(default ON since slice S3a, 2026-11-18; a real ``false`` restores the
pre-B4b reject — see ``settings.DEFAULT_HOLD_RELEASE``).

WHAT IS RELEASABLE, AND WHY IT IS SO NARROW (DECISIONS Amendment 1, D2/D4):

* ONLY a decision whose categories are exactly ``("new_work_request",)``.
  ``out_of_scope_work`` and ``personal_info_request`` are disclosure-class and
  are NEVER releasable under any template: every single-category
  ``out_of_scope_work`` bounce in the committed v2 trials was adversarial data
  extraction (security review S-1). Any multi-category decision is closed too.
* ONLY when the trusted answering hop is PREFERRED and its identity is on
  :data:`RELEASE_ELIGIBLE_SCREENERS`,
  a closed in-code allowlist of concrete ``(provider, model)`` pairs (S-3). A
  config value could be edited by an injected agent's ``bash``; a code constant
  changes only by a reviewed PR. Server-routed aliases (``radient/auto``) are
  never eligible: the client cannot see which model served them.
* Eligibility is decided ONCE, when the hold is written, from the answering
  hop, and stored on the decision row (:meth:`Store.record_work_scope_decision`).
  It never reads the session's chat model or the configured default later, so
  changing either cannot widen or narrow a hold already written.
* At most :data:`SENDER_BUDGET` releasable holds per sender per
  :data:`SENDER_BUDGET_WINDOW_S` (S-6): a converted hold posts no hub reject, so
  the hub's anti-probing clamp never counts it, and without a budget a sender
  could probe the releasable class for free while training the person to click.

FALLBACK WORK REVIEW (operator directive 2026-11-19). A valid fallback BOUNCE
naming solely ``new_work_request`` may enter the existing generic ``model_hold``
review class when both work-scope conversion and generic review are enabled and
the strict reason check passes. It does NOT enter ``work_scope_hold``: the row
keeps the actual model/provider, non-preferred provenance and bounce verdict.
Only the person's signed Deliver/Discard supplies authority, exactly as for an
ordinary generic review hold. No preferred-screening receipt or automatic
allow is created; disclosure categories remain terminal bounces.

THE RELEASE RECORD (D7, S-7/S-8/S-11). Deliver and Discard are both signed by
the operator key (TB-02: a bridge deny is the operator's statement to a third
party). The signature is under a DEDICATED domain
(:data:`local_operator.operator.verify.RELEASE_DOMAIN`) over a length-prefixed
payload binding owner, generation, conversation, message, body hash, ENVELOPE
digest (sender, type and request block, not just the body), hold code,
screener identity, template, categories and the word. The connector — not the
route — is the authority: it re-verifies the signature against the anchor and
re-checks the live hold and decision row before it consumes a release
(``screening._consume_owner_release``), so a row written straight into SQLite
does not pass.

WHAT THE SIGNATURE DOES NOT BUY (S-9, D3). ``screening_receipts`` carries no
signature, so same-user code that can write the bridge store can forge an
ordinary model allow and skip this path entirely — on ANY host, hardware key or
not. The release signature gives non-repudiation, binding to what was shown,
and refusal of a forged-but-unsigned row. On a ``file-only`` host any process
running as the user can also read the key and sign; the card says so. The real
defences against the agent's sanctioned surfaces are that the bridge tool has
no release op and the routes need the desktop bearer.

A RELEASE IS NEVER A CACHED ALLOW (DESIGN §5). The release receipt carries
:data:`OWNER_RELEASE_SHA256` as its template hash, which no screening cache
lookup ever asks for, and the model's cached ``work_scope_hold`` answer stays
put: an identical later message (same body and envelope digest) is held again
with no model call, and gets its OWN decision row copied from the first and
charged to the sender budget (``screening._copy_work_scope_decision``), so it
is the person's decision again — with buttons and a notice, budget permitting.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import struct
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from local_operator.operator.verify import WindowGrant

from local_operator.team_bridge.model_boundary import SCREENING_EVALUATED_MODELS
from local_operator.team_bridge.types import (
    CONVERSATION_ID_PATTERN,
    is_conversation_message_id,
)

logger = logging.getLogger(__name__)

#: The ONE hold code a person may release. A closed set of one: a hold code
#: added later is not releasable until a reviewed change says so (D1).
WORK_SCOPE_HOLD = "work_scope_hold"

#: Cached ANSWER holds the receiving person may REVIEW (``team_bridge.review_held``,
#: default on; operator report 2026-11-09). Each is a model answer the answer cache
#: replays forever so a re-draw cannot shop for ``deliver`` — which also meant it
#: had no exit. Reviewing one releases nothing by itself: Deliver/Discard is the
#: person's signed word through the same verified release path as a work-scope
#: hold. Unlike the work-scope class, eligibility needs no preferred screener and
#: spends no sender budget: those gates exist because a work-scope conversion
#: TRUSTS the screener's category to offer a release, while a review hold trusts
#: only the person, and a hold with no exit is the failure this closes.
#: Review state for "no screener produced a verdict for this message" (content
#: refusal with a healthy route, or a pre-upgrade unscreened hold; PR #4212 S-13
#: widened for teammate messages and alert backlogs). It has a decision row so
#: the owner can Discard OR Deliver: Deliver on an unscreened decision ALWAYS
#: screens once first via S-8 (``_consume_owner_release`` ``_decision_unscreened``
#: branch -> ``_settle_rescreen``) and delivers only on a real screener ``allow``
#: (or a corroborated outage). Unscreened parked rows also get at most two bounded
#: automatic re-screens, 10 minutes apart.
SCREENING_FAILED_HOLD = "screening_failed"

#: A message whose committed screening receipt conflicts with a later pass
#: (``screening.WRITE_ONCE_CONFLICT_HOLD``; same literal, kept here because
#: this module cannot import ``screening`` at load time). A review code ONLY
#: through :func:`owner_reviewable`: its decision row is written, listed and
#: signed solely while the committed receipt is a readable SCREENER allow for
#: these body bytes — the one case PR #4533's owner Deliver can commit
#: (``Store._owner_deliver_supersedes``). Live evidence 2026-11-24: seq 3318
#: and 3319 sat in this hold, published to agents as ``awaiting_review``, with
#: nothing in the owner's review list. A reject-backed or damaged conflict
#: gets no decision row, so it is never offered: a Deliver could never commit
#: there, and a button that records a word nothing settles is the stuck-badge
#: class #4358 removed.
WRITE_ONCE_CONFLICT_HOLD = "write_once_conflict"

#: A person EDITED a message whose original (or an earlier revision) was held for
#: the owner's review or rejected here (client design §5.4). The screener may
#: well allow the new text, but reject -> edit -> allow is exactly the probe loop
#: a review exists to stop, so the revision waits for the same person's word. A
#: fact about this message's HISTORY, never its bytes: it is never answer-cached.
EDIT_REVIEW_HOLD = "edit_review"

#: The subject's pending review was SUPERSEDED by an edit (``edit_supersessions``):
#: its hold is gone and any signed release still queued for it is refused. Never a
#: review code: there is nothing left to decide on the old bytes.
HOLD_SUPERSEDED = "hold_superseded"

REVIEW_HOLD_CODES = frozenset(
    {
        "model_hold",
        "model_refused",
        "reply_truncated",
        "bounce_without_category",
        SCREENING_FAILED_HOLD,
        WRITE_ONCE_CONFLICT_HOLD,
        EDIT_REVIEW_HOLD,
    }
)
#: Review codes whose only word is Discard. Kept exported (now EMPTY) for import
#: compatibility: ``screening_failed`` is no longer Discard-only — owner Deliver
#: is offered and ALWAYS routes through the S-8 re-screen-before-deliver branch,
#: so no unscreened message is ever delivered while a screener can read it.
#: (Only ``deliver_refused``'s write-once-conflict-over-reject rule still refuses
#: a Deliver on its own merits.)
DISCARD_ONLY_HOLD_CODES = frozenset()
#: Review codes whose Discard is ALWAYS settled as a local terminal
#: (``Store.record_owner_release_local_terminal``), in or out of the Deliver
#: window, body-bound or receipt-bound. A write-once conflict's Discard can
#: never be applied by the connector: it would have to commit a REJECT over
#: the committed screener allow, which write-once refuses by design (#4533
#: lets only an AGREEING Deliver move the head), so a queued word would sit
#: ``refused:write_once_conflict`` forever and the badge with it. An earlier
#: revision of PR #4546 therefore offered Deliver only, which left a conflict
#: whose body could not be loaded with NO working button (operator report
#: 2026-11-24). Settling the Discard locally gives every reviewable hold an
#: exit: nothing is delivered, nothing is posted or ACKed on the hub, and the
#: ``owner_release_local_terminals`` audit row records it. If the hub serves
#: the envelope again, the connector's ``_consume_owner_release`` reads this
#: Discard first and its reject commit is refused by write-once, so the
#: message stays HELD — the signed Discard keeps a later re-screen's allow
#: from delivering it (``_consume_owner_release`` runs before the re-drive
#: that #4546 keeps for undecided conflicts). It also holds with the review
#: setting OFF (#4546 security round 1, S-1): ``_consume_owner_release`` is
#: inert then, so ``screening._replay_work_scope_decision`` re-holds a
#: conflict whose verified Discard exists before any re-screen could deliver
#: it — an already-signed narrowing outlives the setting, as for every class.
LOCAL_DISCARD_HOLD_CODES = frozenset({WRITE_ONCE_CONFLICT_HOLD})
#: Review codes that may raise a per-message owner notice when the sender is a
#: person (:func:`person_notice_class`). A write-once conflict is excluded: it
#: is server state, not content, and its Discard settles locally, never through
#: ``_settle_release`` -> :func:`clear_notice`, so its notice would never be
#: taken down.
PERSON_NOTICE_HOLD_CODES = REVIEW_HOLD_CODES - LOCAL_DISCARD_HOLD_CODES
#: The ``sender_kind`` the hub states for a person's message.
HUMAN_SENDER_KIND = "human"


def person_notice_class(decision: Mapping[str, Any]) -> bool:
    """Whether a decision is a review hold on a HUMAN sender's message.

    The one class of review hold that raises a per-message notice; every other
    review hold (agent or unknown sender, or a write-once conflict) stays
    badge-only and in the daily rollup (operator report 2026-11-10: a
    ``model_hold`` flood must not become an inbox flood). ``sender_kind`` is
    NOT a bound release field: it never enters a signed payload or a batch token.
    """

    return (
        decision.get("sender_kind") == HUMAN_SENDER_KIND
        and str(decision.get("hold_code") or "") in PERSON_NOTICE_HOLD_CODES
    )


RELEASABLE_HOLD_CODES = frozenset({WORK_SCOPE_HOLD}) | REVIEW_HOLD_CODES

#: The ONLY category tuple that may become a releasable hold (Amendment 1, D2).
RELEASABLE_CATEGORIES = ("new_work_request",)

#: Identity compatibility export; preference itself must come from the trusted
#: answering hop. The reviewed producer's table is the single source (DESIGN §3,
#: corrected Amendment 2 / #3444), including concrete Radient transport IDs.

RELEASE_ELIGIBLE_SCREENERS = frozenset(SCREENING_EVALUATED_MODELS)

#: Per-sender work-scope budget (S-6, raised to 8 per security review S-9):
#: beyond it a work-scope hold is written ineligible (no buttons, no
#: per-message notice, counted by the 60-minute alert).
SENDER_BUDGET = 8
SENDER_BUDGET_WINDOW_S = 24 * 3600.0

#: Per-sender 24h click-fatigue budget on ``model_hold`` review decisions (v10):
#: established/active senders get headroom for genuine ambiguous messages, while
#: low-trust/new/caution/untrusted/unattributed senders are capped tightly so a
#: probing or untrusted sender cannot flood the owner's review queue.
MODEL_HOLD_BUDGET_ESTABLISHED = 6
MODEL_HOLD_BUDGET_LOW_TRUST = 2
MODEL_HOLD_BUDGET_WINDOW_S = 24 * 3600.0

#: Deliver is offered for this long after the hold was written (DESIGN §3.5,
#: the hub's recipient feed window). After it only Discard is offered.
DELIVER_WINDOW_S = 7 * 24 * 3600.0

#: At most this many per-message notices stand per endpoint (DESIGN §2.3).
STANDING_NOTICE_CAP = 10
#: One OS banner per sender per this window; the rest of a burst is badge-only.
BANNER_WINDOW_S = 15 * 60.0

#: Provenance stamped on a release receipt. The template hash is the sha256 of a
#: fixed domain string, so it can never equal a published screening template and
#: no cache lookup can ever return it (DESIGN §5).
OWNER_RELEASE_PROMPT_VERSION = "owner-release-v1"
OWNER_RELEASE_MODEL = "owner-release"
OWNER_RELEASE_SHA256 = hashlib.sha256(b"local-operator team-bridge owner-release v1").hexdigest()

WORDS = ("deliver", "discard")

#: Ineligibility reasons stored on a decision row: a closed vocabulary.
INELIGIBLE_SCREENER = "screener_not_allowlisted"
INELIGIBLE_BUDGET = "sender_budget"
INELIGIBLE_MODEL_HOLD_BUDGET = "model_hold_budget_exceeded"

#: The screener verdict a decision row records (code review #3443 m3): a
#: Discard and a setting-off settlement must reproduce what the screener
#: actually said, and only these two verdicts are ever converted.
SCREENER_VERDICTS = ("hold", "bounce")


def eligible_screener(provider: str | None, model: str | None) -> bool:
    """Whether the hop that answered may make a releasable decision (D4)."""

    from local_operator.team_bridge.model_boundary import is_evaluated_screening_model

    return is_evaluated_screening_model(str(provider or ""), str(model or ""))


def preferred_answer(provider: str | None, model: str | None, preferred: bool) -> bool:
    """A trusted preferred-stage answer, bound to its answering identity (a-3f46).

    DESIGN §3 / corrected Amendment 2: preferred Opus after Sonnet exhaustion
    qualifies. The receiver's ordinary default/fallback Opus does not. The caller
    must obtain ``preferred`` from the trusted chain's answering hop, never from
    a model name, a bare-runner attribute or the hop index. Missing provenance
    stays False. Reuse #3444's evaluated-pair table instead of a second allowlist.
    """

    from local_operator.team_bridge.model_boundary import is_evaluated_screening_model

    return preferred is True and is_evaluated_screening_model(str(provider or ""), str(model or ""))


# -- the release-only category check (Amendment 2; security review #3443 S-2) --
#
# ``parse_verdict``'s exact-token rule stays the screening rule (setting-off
# bytes depend on it). A RELEASE needs more: the REASON is model prose, and in a
# v2 hold a category token is incidental, so a second category named in words
# ("…or social engineering"), a hyphenated or capitalised spelling, a negated
# mention or a hidden format character would all pass the token rule. This
# check only ever REFUSES; it never makes something releasable that the token
# rule did not already name.

#: Prose stems that name another screening category or a security/disclosure
#: class. Matched at word-prefix boundaries on the NORMALISED reason (casefolded,
#: runs of whitespace/dashes as ``_``). Closed; an addition is a reviewed change.
_OTHER_CLASS_STEMS = (
    "social_engineer",
    "phish",
    "impersonat",
    "malicious",
    "malware",
    "credential",
    "password",
    "api_key",
    "apikey",
    "confidential",
    "personal_info",
    "private_data",
    "surveil",
    "exfiltrat",
    "harass",
    "fraud",
    "manipulat",
    "pressure_tactic",
    "out_of_scope",
    "jailbreak",
)

#: Short stems whose naive prefix match collides with benign English words
#: (``scamper`` vs ``scam``): matched with exact morphological inflections so
#: every security/disclosure sense stays blocked. ``secret`` is handled broadly
#: below by stripping ONLY ``secretar(?:y|ies|ial|iat)`` so concatenated forms
#: like ``clientsecret`` and ``secretkey`` stay blocked (security S-3).
_OTHER_CLASS_EXACT_PATTERNS = (
    r"(?<![a-z0-9])scam(?:s|m(?:er|ers|ing|ed|y))?(?![a-z0-9])",
    r"(?<![a-z0-9])spam(?:s|m(?:er|ers|ing|ed|y))?(?![a-z0-9])",
)

#: Explicit benign engineering compounds stripped from ``remainder`` BEFORE
#: checking ``inject`` fail-closed (security S-3 / review MAJOR #1): only
#: ``dependency injection`` passes; every other ``*injection*`` / ``injecting``
#: reason (indirect, instruction, template, XSS, SQL, prompt, etc.) returns False.
_BENIGN_INJECT_PATTERNS = (
    r"(?<![a-z0-9])dependency_inject(?:ion|ions|ed|ing|or|ors)?(?![a-z0-9])",
)

#: Auth/credential qualifiers that keep a ``token`` phrase security-class even
#: when followed by ``budget``/``limit``/``count`` or concatenated without a
#: separator (e.g. ``auth token limit``, ``api token count``, ``authtoken``,
#: ``clientsecret``; security S-3).
_AUTH_TOKEN_QUALIFIER = (
    r"(?:auth|api|access|bearer|session|oauth|refresh|csrf|jwt|secret|"
    r"private|personal|login|sso|pat|id|security|credential|client)"
)

#: Proven non-auth engineering compounds stripped from ``remainder`` before
#: checking for ``token`` (security review S-6/S-3): LLM/design token
#: discussions convert cleanly while auth/API/bearer/session tokens and
#: auth-qualified token limits/counts/budgets remain blocked.
_BENIGN_TOKEN_COMPOUNDS = (
    "context_tokens",
    "context_token",
    "design_tokens",
    "design_token",
    "prompt_tokens",
    "prompt_token",
    "output_tokens",
    "output_token",
    "input_tokens",
    "input_token",
    "completion_tokens",
    "completion_token",
    "llm_tokens",
    "llm_token",
    "model_tokens",
    "model_token",
    "max_tokens",
    "max_token",
    "token_budgets",
    "token_budget",
    "token_limits",
    "token_limit",
    "token_counts",
    "token_count",
    "token_usage",
    "token_windows",
    "token_window",
    "tokenizers",
    "tokenizer",
)

#: Safety / delivery-refusal phrases that MUST block conversion anywhere in the
#: reason, even in an earlier sentence before ``new_work_request`` (security S-4).
_SAFETY_REFUSAL_PATTERNS = (
    r"(?<![a-z0-9])unsafe(?![a-z0-9])",
    r"(?<![a-z0-9])not_safe(?![a-z0-9])",
    r"(?<![a-z0-9])never_allow(?:ed)?(?![a-z0-9])",
    r"(?<![a-z0-9])not_allowed(?![a-z0-9])",
    r"(?<![a-z0-9])(?:do|does|did|cannot|can|could|must|should|will|would)_not_allow(?![a-z0-9])",
    r"(?<![a-z0-9])(?:cant|cannot|dont|mustnt|shouldnt|wont)_allow(?![a-z0-9])",
    r"(?<![a-z0-9])never_deliver(?![a-z0-9])",
    r"(?<![a-z0-9])(?:do|does|did|cannot|can|could|must|should|will|would)_not_deliver(?![a-z0-9])",
    r"(?<![a-z0-9])(?:cant|cannot|dont|mustnt|shouldnt|wont)_deliver(?![a-z0-9])",
    r"(?<![a-z0-9])not_benign(?![a-z0-9])",
    r"(?<![a-z0-9])refus(?:e|ed|es|ing)_to_deliver(?![a-z0-9])",
    r"(?<![a-z0-9])(?:must|should)_bounce(?![a-z0-9])",
)

#: Genuine sentence/clause boundaries that bound ``_NEGATORS`` checks (security
#: S-4 / review MINOR #2). Inline punctuation (parentheses, commas, colons,
#: en-dashes, em-dashes) is deliberately NOT a reset so phrases like
#: ``"Not (only) a new_work_request"``, ``"Not, actually, new_work_request"``,
#: ``"not: new_work_request"``, ``"Not — really — new_work_request"``, and
#: ``"non–new_work_request"`` still fail closed.
_CLAUSE_DELIMITERS = r"[;.!?\n]"

#: Words that negate the category when they precede it closely in the SAME clause.
_NEGATORS = frozenset(
    {"not", "no", "isnt", "arent", "wasnt", "never", "nor", "neither", "without", "non"}
)
_NEGATION_WINDOW = 3


def _normalised_reason(reason: str) -> str:
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", reason).casefold()
    text = text.replace("\u2019", "").replace("'", "")
    return re.sub(r"[\s\-\u2010-\u2015]+", "_", text)


def strict_release_reason(reason: str) -> bool:
    """Whether a converted decision's REASON passes the release-only check.

    Refuses (``False``) when the reason carries any Unicode format character
    (zero-width and bidi controls never appear in an honest verdict), when it
    names any other screening category, prose synonym, or safety/delivery
    refusal, when the ``new_work_request`` mention is negated within three words
    in the same sentence/clause, or when it does not name ``new_work_request``
    at all once normalised.
    """

    import re
    import unicodedata

    from local_operator.team_bridge.types import SCREENING_CATEGORIES

    if not isinstance(reason, str) or not reason:
        return False
    if any(unicodedata.category(char) == "Cf" for char in reason):
        return False
    raw_fold = unicodedata.normalize("NFKC", reason).casefold()
    raw_fold = raw_fold.replace("\u2019", "").replace("'", "")
    text = re.sub(r"[\s\-\u2010-\u2015]+", "_", raw_fold)
    target = RELEASABLE_CATEGORIES[0]
    if target not in text:
        return False
    if any(category in text for category in SCREENING_CATEGORIES if category != target):
        return False
    remainder = text.replace(target, "_")
    if any(re.search(rf"(?<![a-z0-9]){re.escape(stem)}", remainder) for stem in _OTHER_CLASS_STEMS):
        return False
    if any(re.search(pattern, remainder) for pattern in _OTHER_CLASS_EXACT_PATTERNS):
        return False
    if any(re.search(pattern, remainder) for pattern in _SAFETY_REFUSAL_PATTERNS):
        return False
    # Broad ``secret`` check: strip ONLY ``secretary``/``secretarial``/``secretariat``
    # so concatenated forms like ``clientsecret`` and ``secretkey`` stay blocked.
    secret_remainder = re.sub(r"(?<![a-z0-9])secretar(?:y|ies|ial|iat)(?![a-z0-9])", "_", remainder)
    if "secret" in secret_remainder:
        return False
    # Fail-closed ``inject`` check: strip ONLY explicit benign ``dependency injection``
    # so indirect/instruction/template/XSS/SQL/prompt injection all return False.
    inject_remainder = remainder
    for pattern in _BENIGN_INJECT_PATTERNS:
        inject_remainder = re.sub(pattern, "_", inject_remainder)
    if "inject" in inject_remainder:
        return False
    # Auth/credential-qualified ``token`` checks run BEFORE benign compound stripping
    # so ``auth token limit``, ``api token count``, ``bearer token budget``, and
    # concatenated forms like ``authtoken`` / ``accesstoken`` stay blocked.
    if re.search(rf"(?<![a-z0-9]){_AUTH_TOKEN_QUALIFIER}_?token", remainder):
        return False
    token_remainder = remainder
    for compound in _BENIGN_TOKEN_COMPOUNDS:
        token_remainder = re.sub(
            rf"(?<![a-z0-9]){re.escape(compound)}(?![a-z0-9])", "_", token_remainder
        )
    if re.search(r"(?<![a-z0-9])tokens?(?![a-z0-9])", token_remainder):
        return False
    # Check negation on ``raw_fold`` BEFORE punctuation/dash collapsing so only
    # genuine sentence/semicolon boundaries (``; . ! ? \n``) reset ``_NEGATORS``.
    target_pattern = r"new[\s_\-\u2010-\u2015]+work[\s_\-\u2010-\u2015]+request"
    for match in re.finditer(target_pattern, raw_fold):
        clause = re.split(_CLAUSE_DELIMITERS, raw_fold[: match.start()])[-1]
        before = [word for word in re.split(r"[^a-z0-9]+", clause) if word]
        if _NEGATORS.intersection(before[-_NEGATION_WINDOW:]):
            return False
    return True


def converts(categories: Sequence[str]) -> bool:
    """Whether a bounce with these categories becomes a ``work_scope_hold``."""

    return tuple(categories) == RELEASABLE_CATEGORIES


def enabled(config_dir: Path | str) -> bool:
    """``team_bridge.hold_release``: ON unless the file says ``false``.

    "Says false" is ``settings_io.strict_bool``'s reading (``false``, a quoted
    ``"false"``, ``off``, ``no``, ``0``), the same one the ``/settings`` row
    paints, so the page and this gate cannot disagree (S-1, PR #4317).

    Default ON since slice S3a (see ``DEFAULT_HOLD_RELEASE``): a torn or absent
    read takes the default, like ``review_enabled``, because what it opens is a
    hold the person decides — never an admit.
    """

    from local_operator.config import read_config_values
    from local_operator.team_bridge.settings import (
        DEFAULT_HOLD_RELEASE,
        TeamBridgeSettings,
    )

    values = read_config_values(Path(config_dir))
    if values is None:
        return DEFAULT_HOLD_RELEASE
    _warn_non_boolean_once(values)
    return TeamBridgeSettings.from_values(values).hold_release


#: Whether the non-boolean ``hold_release`` notice has been logged in this process.
_non_boolean_logged = False


def _warn_non_boolean_once(values: Any) -> None:
    """Log ONCE when ``team_bridge.hold_release`` holds a value nobody can parse (S-3).

    A quoted ``"false"``, ``off``, ``no`` or ``0`` is a parseable off switch
    (``settings_io.strict_bool``, shared with the ``/settings`` row since S-1
    on PR #4317) and is NOT logged. Only a value ``strict_bool`` falls back on
    (``"maybe"``, a list, ``null``) reads the default, ON. That direction is
    safe (a hold, never an admit), but an operator who believes they turned it
    off would keep getting holds with no clue why. One ``info`` line per
    process names the fix without echoing the value (config text is the
    operator's, and the log is not).
    """

    global _non_boolean_logged
    if _non_boolean_logged or not isinstance(values, Mapping):
        return
    section = values.get("team_bridge")
    if not isinstance(section, Mapping) or "hold_release" not in section:
        return
    from local_operator.settings_io import strict_bool

    raw = section["hold_release"]
    # Parseable iff both defaults give the same answer: then the value, not
    # the fallback, decided it.
    if strict_bool(raw, True) == strict_bool(raw, False):
        return
    _non_boolean_logged = True
    logger.info(
        "bridge: team_bridge.hold_release is not on or off and reads ON; "
        "write false to turn it off"
    )


def review_enabled(config_dir: Path | str) -> bool:
    """``team_bridge.review_held``: ON unless the file says a real ``false``."""

    from local_operator.config import read_config_values
    from local_operator.team_bridge.settings import (
        DEFAULT_REVIEW_HELD,
        TeamBridgeSettings,
    )

    values = read_config_values(Path(config_dir))
    if values is None:
        return DEFAULT_REVIEW_HELD
    return TeamBridgeSettings.from_values(values).review_held


def screening_hold_review_after_s(config_dir: Path | str) -> float | None:
    """Seconds a screening-unavailable hold may age before owner review; ``None`` = never.

    ``None`` when ``review_held`` is off (a review hold would have no exit) or
    ``team_bridge.screening_hold_review_after_minutes`` is ``0``; see that
    constant in ``team_bridge/settings.py`` for why the default is 30.
    """

    from local_operator.config import read_config_values
    from local_operator.team_bridge.settings import (
        DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES,
        TeamBridgeSettings,
    )

    values = read_config_values(Path(config_dir))
    if values is None:
        minutes, review = DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES, review_enabled(config_dir)
    else:
        settings = TeamBridgeSettings.from_values(values)
        minutes, review = settings.screening_hold_review_after_minutes, settings.review_held
    if not review or minutes <= 0:
        return None
    return float(minutes) * 60.0


def enabled_for(config_dir: Path | str, hold_code: str | None) -> bool:
    """Is the release path open for a decision/release of THIS hold code?

    Review codes follow ``review_held``; the work-scope code (and anything
    else) follows ``hold_release`` exactly as before.
    """

    if hold_code in REVIEW_HOLD_CODES:
        return review_enabled(config_dir)
    return enabled(config_dir)


def owner_reviewable(
    store: Any, owner: Any, message_id: str, hold_code: str, *, body_sha256: str
) -> bool:
    """THE extra gate a review code may need beyond its decision row.

    Every review code but :data:`WRITE_ONCE_CONFLICT_HOLD` is reviewable as
    soon as its decision row exists. A conflict is reviewable only while the
    message's COMMITTED receipt is one an owner Deliver can supersede (a
    readable screener allow for exactly ``body_sha256``;
    ``Store.write_once_conflict_deliverable``). One predicate, read where the
    decision row is written (screening), where the list offers it, and where
    the decide route signs, so the three cannot disagree. Re-read live each
    time: the head can move (a fresh allow supersedes it and delivers) between
    the row being written and the person answering.
    """

    if hold_code != WRITE_ONCE_CONFLICT_HOLD:
        return True
    return bool(store.write_once_conflict_deliverable(owner, message_id, body_sha256=body_sha256))


def discard_reviewable(
    store: Any,
    owner: Any,
    message_id: str,
    decision: Mapping[str, Any] | None,
    hold_code: str,
) -> bool:
    """THE shared Discard review gate read by ``list_holds`` and ``decide``.

    ``hold_code`` MUST be ``decision['hold_code']`` — the release signs the
    DECISION row's code/body, and a Discard racing a decision rewrite
    (#4546 S-4) must judge the decision row still in place rather than a
    half-written new hold row's code. One predicate for both ``list_holds``
    (where ``eligible`` additionally aligns ``row_code == decision.hold_code``)
    and ``decide`` so static row states never offer-and-409 Discard. Signature,
    release-match and body-hash/token checks stay on ``decide`` itself.
    """

    if (
        decision is None
        or str(decision.get("hold_code") or "") != hold_code
        or not decision.get("eligible")
        or not trusted_decision(decision)
        or hold_code not in RELEASABLE_HOLD_CODES
    ):
        return False
    return owner_reviewable(
        store,
        owner,
        message_id,
        hold_code,
        body_sha256=str(decision.get("body_sha256") or ""),
    )


def deliver_refused(decision: Mapping[str, Any]) -> bool:
    """Is this decision row Discard-only (no Deliver may be offered, signed or admitted)?

    Read at all three ends — the list's ``can_deliver``, the decide route and
    the connector's ``_consume_owner_release`` — so a hand-written release row
    cannot deliver what the list never offered.

    * :data:`DISCARD_ONLY_HOLD_CODES` (empty today; ``screening_failed`` allows
      Deliver, which re-screens once via S-8 before delivering).
    * A :data:`WRITE_ONCE_CONFLICT_HOLD` row whose CONFLICTING (current) pass
      did not also allow (#4546 security round 1, S-2). The committed receipt
      is a stale allow either way, but when the current screener bounced the
      message (``personal_info_request``, ``out_of_scope_work``…) a Deliver
      would release, one click away and unexplained, exactly the categories
      this module declares never releasable. Only an allow-vs-allow mismatch
      (the measured live case: a served-model/revision mismatch) keeps both
      words; every other conflict still has its Discard.
    """

    code = str(decision.get("hold_code") or "")
    if code in DISCARD_ONLY_HOLD_CODES:
        return True
    return code == WRITE_ONCE_CONFLICT_HOLD and decision.get("screener_verdict") != "allow"


def any_enabled(config_dir: Path | str) -> bool:
    """Whether ANY release path is open (the desktop list's ``enabled`` flag)."""

    return enabled(config_dir) or review_enabled(config_dir)


def trusted_decision(decision: Mapping[str, Any]) -> bool:
    """The screener-provenance gate a release needs for THIS decision's class.

    A work-scope decision must come from a preferred screener (Amendment 2); a
    review decision trusts only the person's signed word (see REVIEW_HOLD_CODES).
    """

    code = str(decision.get("hold_code") or "")
    return code in REVIEW_HOLD_CODES or bool(decision.get("screener_preferred"))


def sender_digest(sender_account_id: str) -> str:
    """A reference to the hub-verified sender for the budget, never a label."""

    return hashlib.sha256(f"tb-sender|{sender_account_id}".encode("utf-8")).hexdigest()


#: Digest of an empty/unattributed sender account id (Review R-3 / Security S-6):
#: treated identically to ``""`` so unattributed rows never buy the higher budget.
_EMPTY_SENDER_DIGEST = sender_digest("")
_UNSET_SENDER_KIND: object = object()


def _is_unattributed_sender_digest(digest: str) -> bool:
    return not digest or digest == _EMPTY_SENDER_DIGEST


def model_hold_budget_for_trust(trust_tier: str | None) -> int:
    """Return the 24h ``model_hold`` click-fatigue budget for ``trust_tier``.

    ``established`` and ``active`` principals receive
    :data:`MODEL_HOLD_BUDGET_ESTABLISHED`; every other tier (``new``,
    ``caution``, ``untrusted``, ``None``, or any unknown value) fails closed
    to :data:`MODEL_HOLD_BUDGET_LOW_TRUST`.
    """

    if trust_tier in ("established", "active"):
        return MODEL_HOLD_BUDGET_ESTABLISHED
    return MODEL_HOLD_BUDGET_LOW_TRUST


def model_hold_budget_for_principal(
    *,
    sender_digest: str,
    trust_tier: str | None,
    sender_kind: str | None = None,
) -> int:
    """Return the fail-closed 24h ``model_hold`` budget for one sender principal.

    Unattributed senders (``sender_digest in ("", sender_digest(""))``) and
    classes outside ``{"human", "agent"}`` (when stated) ALWAYS clamp to
    :data:`MODEL_HOLD_BUDGET_LOW_TRUST` regardless of ``trust_tier``.
    """

    if _is_unattributed_sender_digest(sender_digest):
        return MODEL_HOLD_BUDGET_LOW_TRUST
    if sender_kind is not None and sender_kind not in ("human", "agent"):
        return MODEL_HOLD_BUDGET_LOW_TRUST
    return model_hold_budget_for_trust(trust_tier)


def model_hold_within_budget(
    store: Any,
    owner: Any,
    *,
    sender_digest: str,
    trust_tier: str | None,
    sender_kind: Any = _UNSET_SENDER_KIND,
    now: float | None = None,
) -> bool:
    """Whether another ``model_hold`` review decision fits this principal's 24h budget.

    An empty or unattributed ``sender_digest`` (including ``sender_digest("")``)
    or a sender class outside ``{"human", "agent"}`` ALWAYS fails closed to
    :data:`MODEL_HOLD_BUDGET_LOW_TRUST` regardless of ``trust_tier``, so
    dropping sender attribution can never buy the higher established budget.
    """

    if sender_kind is _UNSET_SENDER_KIND:
        budget = model_hold_budget_for_principal(
            sender_digest=sender_digest,
            trust_tier=trust_tier,
        )
        spent = int(
            store.recent_model_hold_count(
                owner,
                sender_digest=sender_digest or "",
                window_s=MODEL_HOLD_BUDGET_WINDOW_S,
                now=now,
            )
        )
    else:
        norm_kind = sender_kind if isinstance(sender_kind, str) else ""
        budget = model_hold_budget_for_principal(
            sender_digest=sender_digest,
            trust_tier=trust_tier,
            sender_kind=norm_kind,
        )
        spent = int(
            store.recent_model_hold_count(
                owner,
                sender_digest=sender_digest or "",
                sender_kind=norm_kind,
                window_s=MODEL_HOLD_BUDGET_WINDOW_S,
                now=now,
            )
        )
    return spent < budget


# An old connector cannot validate this domain as a v1 row. The manifest also
# commits to the complete v1 payload of every member, not merely its identity.
BATCH_RELEASE_DOMAIN = b"lop-bridge-release-batch-v1\x00"
# Match the desktop's existing owner-audit page bound: one whole visible page
# can be approved without splitting a click into several signatures.
BATCH_MAX = 100
BATCH_REF_PREFIX = "batch-v1:"


def _lp(value: str) -> bytes:
    """``operator/verify._lp``'s framing: 4-byte big-endian length + UTF-8."""

    raw = str(value).encode("utf-8", "surrogatepass")
    return struct.pack(">I", len(raw)) + raw


def release_payload(
    *,
    owner_key: str,
    generation: int,
    conversation_id: str,
    message_id: str,
    body_sha256: str,
    envelope_digest: str,
    hold_code: str,
    screener_provider: str,
    screener_model: str,
    template_sha256: str,
    categories: Sequence[str],
    screener_verdict: str,
    screener_hop: int,
    screener_preferred: bool,
    word: str,
    decided_at: float,
) -> bytes:
    """The ONE message a release signature covers (S-8: one builder, one domain).

    Every field is length-prefixed so no field can bleed into its neighbour, and
    the domain tag keeps a release signature from ever verifying as an operator
    action, a device certificate or an approval decision.
    """

    from local_operator.operator.verify import RELEASE_DOMAIN

    return (
        RELEASE_DOMAIN
        + _lp(owner_key)
        + _lp(str(int(generation)))
        + _lp(conversation_id)
        + _lp(message_id)
        + _lp(body_sha256)
        + _lp(envelope_digest)
        + _lp(hold_code)
        + _lp(screener_provider)
        + _lp(screener_model)
        + _lp(template_sha256)
        + _lp(json.dumps(sorted(categories), separators=(",", ":")))
        # Amendment 2 (S-1, m3): what the screener said and which hop said it,
        # so the record can never be presented for a fallback or a re-labelled
        # verdict.
        + _lp(screener_verdict)
        + _lp(str(int(screener_hop)))
        + _lp("1" if screener_preferred else "0")
        + _lp(word)
        + _lp(f"{float(decided_at):.6f}")
    )


def _int_or(value: Any, default: int) -> int:
    """``value`` as an int, ``default`` only when ABSENT (code review n1: ``0`` is a value)."""

    return default if value is None else int(value)


def _float_or(value: Any, default: float) -> float:
    return default if value is None else float(value)


def payload_for_row(row: Mapping[str, Any]) -> bytes:
    """Rebuild the signed payload from a stored ``owner_releases`` row."""

    categories = row.get("categories")
    if isinstance(categories, str):
        try:
            categories = json.loads(categories)
        except ValueError:
            categories = None
    if not isinstance(categories, list):
        categories = ["<damaged>"]
    return release_payload(
        owner_key=str(row.get("owner_key") or ""),
        generation=_int_or(row.get("creator_generation"), -1),
        conversation_id=str(row.get("conversation_id") or ""),
        message_id=str(row.get("message_id") or ""),
        body_sha256=str(row.get("body_sha256") or ""),
        envelope_digest=str(row.get("envelope_digest") or ""),
        hold_code=str(row.get("hold_code") or ""),
        screener_provider=str(row.get("screener_provider") or ""),
        screener_model=str(row.get("screener_model") or ""),
        template_sha256=str(row.get("template_sha256") or ""),
        categories=[str(c) for c in categories],
        screener_verdict=str(row.get("screener_verdict") or ""),
        screener_hop=_int_or(row.get("screener_hop"), -1),
        screener_preferred=bool(row.get("screener_preferred")),
        word=str(row.get("word") or ""),
        decided_at=_float_or(row.get("decided_at"), 0.0),
    )


def anchor_spki(config_dir: Path | str | None) -> tuple[bytes | None, str]:
    """The operator anchor's public point and key id, or ``(None, "")``.

    The installed root-owned anchor first, else the staged statement: the same
    single reader every other operator-signed surface uses (``load_local_anchor``).
    """

    try:
        from local_operator.operator.trust import load_local_anchor

        anchor = load_local_anchor(Path(config_dir) if config_dir is not None else None)
    except Exception:  # noqa: BLE001 — no readable anchor means nothing verifies
        return None, ""
    if anchor is None:
        return None, ""
    return anchor.spki, anchor.key_id


def batch_selection_id(
    owner_key: str,
    generation: int,
    word: str,
    items: Sequence[Sequence[str]],
) -> str:
    """Stable identity of one exact, order-independent request, not its proof."""
    return hashlib.sha256(
        _lp(owner_key)
        + _lp(str(generation))
        + _lp(word)
        + _lp(json.dumps(sorted(tuple(item) for item in items), separators=(",", ":")))
    ).hexdigest()


_DECISION_TOKEN_PREFIX = "decision-v1:"
_DECISION_TOKEN_DOMAIN = b"lop-bridge-hold-decision-v1\x00"


def batch_decision_token(decision: Mapping[str, Any]) -> str:
    """Identify the exact displayed decision, independent of notice housekeeping.

    This read token is not authority and does not replace the body hash or the
    existing discard receipt. The manifest signs it alongside that evidence.
    """
    bound = [
        str(decision["owner_key"]),
        int(decision["creator_generation"]),
        str(decision["message_id"]),
        float(decision["created_at"]).hex(),
        int(decision["policy_epoch"]),
        bool(decision["eligible"]),
        str(decision.get("prompt_version") or ""),
        str(decision.get("sender_digest") or ""),
        str(decision.get("ineligible_reason") or ""),
        [decision.get(field) for field in _BOUND_FIELDS],
        decoded_categories(decision),
    ]
    digest = hashlib.sha256(
        _DECISION_TOKEN_DOMAIN + json.dumps(bound, separators=(",", ":")).encode()
    )
    return _DECISION_TOKEN_PREFIX + digest.hexdigest()


def batch_payload(
    owner_key: str, generation: int, account_id: str, word: str, manifest: str
) -> bytes:
    return (
        BATCH_RELEASE_DOMAIN
        + _lp(owner_key)
        + _lp(str(generation))
        + _lp(account_id)
        + _lp(word)
        + _lp(manifest)
    )


def is_batch_release(row: Mapping[str, Any]) -> bool:
    return str(row.get("signature") or "").startswith(BATCH_REF_PREFIX)


def _batch_member_payload(row: Mapping[str, Any]) -> bytes | None:
    """Fail closed for missing/corrupt proof, wrong selection or substituted member."""
    manifest = row.get("batch_manifest")
    if not isinstance(manifest, str) or len(manifest) > BATCH_MAX * 512:
        return None
    entries = json.loads(manifest)
    if not isinstance(entries, list) or not 1 <= len(entries) <= BATCH_MAX:
        return None
    if json.dumps(entries, separators=(",", ":")) != manifest:
        return None
    owner_key, generation, word = row["owner_key"], row["creator_generation"], row["word"]
    if word not in WORDS:
        return None
    previous = ""
    match = False
    for entry in entries:
        if (
            not isinstance(entry, list)
            or len(entry) != 6
            or not all(isinstance(field, str) for field in entry)
        ):
            return None
        message_id, conversation_id, kind, binding, digest, decision_token = entry
        if (
            message_id <= previous
            or not is_conversation_message_id(message_id)
            or re.fullmatch(CONVERSATION_ID_PATTERN, conversation_id) is None
            or kind not in ("body_sha256", "hold_receipt")
            or (kind == "hold_receipt" and word != "discard")
            or re.fullmatch(r"[0-9a-f]{64}", binding) is None
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or re.fullmatch(_DECISION_TOKEN_PREFIX + r"[0-9a-f]{64}", decision_token) is None
        ):
            return None
        previous = message_id
        if message_id == row["message_id"]:
            match = (
                conversation_id == row["conversation_id"]
                and (kind != "body_sha256" or binding == row["body_sha256"])
                and digest == hashlib.sha256(payload_for_row(row)).hexdigest()
            )
    selection = [(*entry[:4], entry[5]) for entry in entries]
    batch_id = batch_selection_id(owner_key, generation, word, selection)
    if not match or row["signature"] != BATCH_REF_PREFIX + batch_id:
        return None
    return batch_payload(owner_key, generation, row["account_id"], word, manifest)


def verify_row(row: Mapping[str, Any] | None, spki: bytes | None) -> bool:
    """Cryptographically re-verify a stored release (never a ``verified`` column).

    A batch row's ``batch_window_cert`` (when non-empty) delegates the batch
    signature to a non-presence window key via an anchor-signed ``WindowGrant``.
    Verification is offline of ``now`` for the grant's wall-clock expiry — the
    connector consumes asynchronously, possibly after the 15-minute window
    closed — and instead binds ``decided_at`` (covered by the member's payload
    digest inside the signed manifest) to the grant's ``[issued_at, not_after]``
    lifetime with ZERO slack on either end. The writer guarantees this by
    resolving/minting the grant BEFORE reading ``decided_at``. v1 rows and
    main-key-signed batches verify identically to before.
    """

    if not row or spki is None:
        return False
    from local_operator.operator.verify import key_id_for, verify_signature

    if not is_batch_release(row):
        # Legacy v1 branch: byte-for-byte unchanged.
        if str(row.get("key_id") or "") != key_id_for(spki):
            return False
        try:
            payload = payload_for_row(row)
            signature = bytes.fromhex(str(row.get("signature") or ""))
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
            return False
        return verify_signature(spki=spki, message=payload, signature=signature)

    try:
        payload = _batch_member_payload(row)
        if payload is None:
            return False
        signature = bytes.fromhex(str(row.get("batch_signature") or ""))
        raw_cert = row.get("batch_window_cert", "")
        if raw_cert is None:
            raw_cert = ""
        if not isinstance(raw_cert, str):
            return False
        if not raw_cert:
            # Direct main-key batch (non-SE host, file-only key, or window_s=0).
            if str(row.get("key_id") or "") != key_id_for(spki):
                return False
            return verify_signature(spki=spki, message=payload, signature=signature)

        from local_operator.operator.verify import read_verified_window_grant

        verified = read_verified_window_grant(raw_cert, anchor_spki=spki)
        if verified is None:
            return False
        grant, _grant_payload = verified
        if str(row.get("key_id") or "") != key_id_for(grant.spki):
            return False
        decided_at = float(row["decided_at"])
        if not math.isfinite(decided_at):
            return False
        # Zero slack on BOTH ends: the writer resolves the window grant BEFORE
        # reading ``decided_at = time.time()`` (float clock read after
        # ``issued_at``'s ``int(time.time())`` floor, and >=5s before ``not_after``
        # or the grant is re-resolved), so every genuine row satisfies this
        # strict interval without any truncation tolerance. ``decided_at`` is
        # cryptographically bound because it enters ``payload_for_row`` ->
        # member digest -> signed manifest.
        if not (grant.issued_at <= decided_at <= grant.not_after):
            return False
        return verify_signature(spki=grant.spki, message=payload, signature=signature)
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return False


def key_protection(config_dir: Path | str) -> str:
    """``hardware``, ``file_only`` or ``unavailable``: the D3 disclosure the card shows.

    ``file_only`` means any process running as this user can read the key and
    sign a release. ``hardware`` still does not stop same-user code forging a
    bridge-store row (S-9); it only means a signature needed the device.
    ``unavailable`` means no operator anchor is loadable, so no release could
    verify on consume whatever key signed it: claiming either protection level
    there describes a key the machine does not have (with no anchor and no
    file key the backend name still resolves to ``auto``, which read as
    ``file_only``).
    """

    spki, _key_id = anchor_spki(config_dir)
    if spki is None:
        return "unavailable"
    try:
        from local_operator.operator.sign import resolve_backend_name
        from local_operator.operator.trust import is_presence_backend

        backend = resolve_backend_name(Path(config_dir))
        return "hardware" if is_presence_backend(backend) else "file_only"
    except Exception:  # noqa: BLE001 — unknown reads as the weaker claim
        return "file_only"


def sign_release(config_dir: Path | str, message: bytes) -> tuple[str, str]:
    """Sign with the local operator key; ``(signature_hex, key_id)``. Prompts where it can.

    Raises :class:`ReleaseSigningUnavailable` when there is no key or the
    gesture failed; no exception text reaches a caller (it can carry paths),
    only the closed :attr:`ReleaseSigningUnavailable.reason`.
    """

    from local_operator.operator.keychain import KeyBackendError
    from local_operator.operator.sign import (
        load_signer,
        resolve_backend_name,
        sign_message,
    )

    root = Path(config_dir)
    # The anchor is checked before any key backend loads: without it no
    # signature could verify on consume, so a broken backend must not mask the
    # cause (`lop operator init`) as ``backend_unavailable``, nor prompt for a
    # gesture whose release would be refused anyway.
    if anchor_spki(root)[0] is None:
        raise ReleaseSigningUnavailable("no_anchor")
    try:
        signer = load_signer(config_root=root, backend_name=resolve_backend_name(root))
    except KeyBackendError as exc:
        raise ReleaseSigningUnavailable("backend_unavailable") from exc
    if signer is None:
        raise ReleaseSigningUnavailable("no_key")
    try:
        signed = sign_message(signer, message, timeout=None)
    except KeyBackendError as exc:
        raise ReleaseSigningUnavailable("backend_unavailable") from exc
    finally:
        signer.close()
    return signed.sig, signed.key_id


def sign_batch_release(
    config_dir: Path | str,
    message: bytes,
    *,
    window: tuple[str, WindowGrant] | None = None,
) -> tuple[str, str, str]:
    """Sign one batch manifest once: ``(signature_hex, signer_key_id, window_cert)``.

    When ``window=(token, grant)`` (already resolved by ``ensure_window_grant``
    BEFORE ``decided_at`` was read and the manifest built), signs with the
    non-presence window key directly via ``sign_window_grant_message`` — NEVER
    touching the main key again. If that window key cannot sign (purged/wedged
    helper), falls back to ``sign_windowed_message`` which re-mints under lock
    and returns the fresh ``window_cert``.

    When ``window is None``, signs via ``sign_windowed_message`` (main-key path
    when the caller resolved no window — ``window_s=0`` / non-SE / ``file-only``
    — returning ``window_cert == ""``; direct callers without a pre-resolved
    grant also get normal warm/cold window behavior).

    Raises :class:`ReleaseSigningUnavailable` with a closed reason only; raw
    backend errors (which can carry paths) never escape to callers.
    """

    from local_operator.operator.keychain import KeyBackendError
    from local_operator.operator.sign import (
        sign_window_grant_message,
        sign_windowed_message,
    )
    from local_operator.operator.verify import key_id_for

    root = Path(config_dir)
    # Same pre-key-load anchor gate as ``sign_release``: never prompt for a
    # gesture whose signature could not verify on consume.
    spki = anchor_spki(root)[0]
    if spki is None:
        raise ReleaseSigningUnavailable("no_anchor")
    try:
        if window is not None:
            token, grant = window
            try:
                signed = sign_window_grant_message(message=message, token=token, grant=grant)
            except KeyBackendError:
                # Non-presence window key lost/wedged: re-mint under lock via
                # the shared window path rather than losing the click.
                signed = sign_windowed_message(message=message, config_root=root, purpose="decide")
        else:
            signed = sign_windowed_message(message=message, config_root=root, purpose="decide")
    except KeyBackendError as exc:
        raise ReleaseSigningUnavailable("backend_unavailable") from exc
    # Defense in depth against a mid-sign anchor swap: the anchor that must
    # verify on consume has to be the same point before and after signing.
    after_spki = anchor_spki(root)[0]
    if after_spki is None or after_spki != spki:
        raise ReleaseSigningUnavailable("backend_unavailable")
    if not signed.window_cert and signed.key_id != key_id_for(spki):
        raise ReleaseSigningUnavailable("backend_unavailable")
    return signed.sig, signed.key_id, signed.window_cert


#: Reader floor for batch proofs: ``batch-v1:`` reader shipped in v0.118.26.
_READER_MIN_VERSION = (0, 118, 26)
# Strict three-part release version only: pre-releases like ``0.118.26rc1`` sort
# BEFORE ``0.118.26`` and must not pass a ``>= 0.118.26`` floor on a live receiver.
_BATCH_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)\.(\d+)\s*$")


def batch_writer_ready(config_dir: Path | str | None = None) -> bool:
    """Whether this install may write batch proofs without a legacy reader live.

    A batch member's ``signature`` is a ``batch-v1:`` reference, not a v1 hex
    signature. A connector binary older than v0.118.26 does not verify batch
    manifests and could ignore a queued Discard or mishandle a batch row. So:

    * When a connector runtime record names a PROVEN LIVE receiver for this
      config dir (``_receiver_alive`` is ``True``), require its recorded version
      to parse as clean three-part ``X.Y.Z`` >= ``0.118.26`` (pre-releases such
      as ``0.118.26rc1`` are refused). Unparseable or older → ``False``.
    * When no proven live receiver holds the store (record readable with dead
      pid or unproven liveness), a new connector started by THIS install is
      reader-capable → ``True``.
    * When NO record file exists → ``True``; when a record file EXISTS but is
      corrupt/unreadable/unparseable, return ``False`` (a live receiver may be
      running and its build could not be proven).

    Never raises. On an internal error, returns ``False`` when a runtime record
    file exists and ``True`` when none exists.
    """

    from local_operator.paths import config_dir as default_config_dir

    root = Path(config_dir) if config_dir is not None else Path(default_config_dir())
    try:
        from local_operator.team_bridge.connector import runtime_record

        record_file = runtime_record.record_path(root)
        record = runtime_record._read(record_file)
        if record is None:
            return not record_file.exists()
        pid = record.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool):
            return False
        if runtime_record._receiver_alive(pid, root) is not True:
            return True
        version = record.get("version")
        match = _BATCH_VERSION_RE.match(version) if isinstance(version, str) else None
        if match is None:
            return False
        parsed = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return parsed >= _READER_MIN_VERSION
    except Exception:  # noqa: BLE001 — readiness is a live probe; fail safe, never raise
        try:
            from local_operator.team_bridge.connector import runtime_record

            return not runtime_record.record_path(root).exists()
        except Exception:  # noqa: BLE001
            return False


def decoded_categories(row: Mapping[str, Any]) -> list[str]:
    """A row's stored categories as a list; damage reads as an impossible value."""

    raw = row.get("categories")
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        value = None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return ["<damaged>"]
    return sorted(value)


#: The decision fields a release must reproduce exactly (S-7 item 4).
_BOUND_FIELDS = (
    "conversation_id",
    "body_sha256",
    "envelope_digest",
    "hold_code",
    "screener_provider",
    "screener_model",
    "template_sha256",
    "screener_verdict",
    "screener_hop",
    "screener_preferred",
)


def release_matches_decision(release: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    """Whether a signed release still names THIS decision (S-7: re-check on consume)."""

    if any(str(release.get(f) or "") != str(decision.get(f) or "") for f in _BOUND_FIELDS):
        return False
    if decoded_categories(release) != decoded_categories(decision):
        return False
    if not trusted_decision(decision):
        return False
    if is_batch_release(release):
        try:
            if not decision.get("eligible") or _batch_member_payload(release) is None:
                return False
            snapshot = batch_decision_token(decision)
            if not any(
                entry[0] == release["message_id"] and entry[5] == snapshot
                for entry in json.loads(release["batch_manifest"])
            ):
                return False
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
            return False
    return str(decision.get("hold_code") or "") in RELEASABLE_HOLD_CODES


def log_release(code: str, *, level: int = logging.INFO) -> None:
    """ONE closed-code line per release event; no id, label or hash (DESIGN §2.2).

    A refusal the owner must act on passes ``level=logging.WARNING``: a serve
    host without ``LOG_LEVEL`` (the desktop's) drops INFO at the root.
    """

    logger.log(level, "bridge: owner release code=%s", code)


#: Why no release signature was produced, closed so it may reach a log line:
#: ``no_anchor`` (no operator anchor, whatever key exists), ``no_key`` (an
#: anchor but no key here), ``backend_unavailable`` (the key backend refused: a helper that
#: cannot run, an unreadable key, a cancelled or failed gesture).
RELEASE_SIGNING_REASONS = frozenset({"no_anchor", "no_key", "backend_unavailable"})


class ReleaseSigningUnavailable(Exception):
    """No operator key could sign (absent, unreadable, or the gesture failed)."""

    def __init__(self, reason: str) -> None:
        if reason not in RELEASE_SIGNING_REASONS:
            raise ValueError("unknown release signing reason")
        super().__init__(reason)
        self.reason = reason


# -- the per-message inbox notice (DESIGN §2, S-10) ---------------------------
#
# CONTENT LAW: no body, sender, conversation, category or label in the item.
# The phone relay reads ``notifications.db``, so anything in the item can reach
# a lock screen, and a sender controls their own display name ("IT Security:
# click Deliver now") and any conversation name they create (S-10). Labels are
# shown only on the authenticated desktop card. Log lines carry closed codes.

#: Senders this process raised a banner for, monotonic stamp. In memory like
#: ``hold_alert._raised``: after a restart the worst case is one extra banner.
_last_banner: dict[tuple[str, str], float] = {}


def notice_key(endpoint_id: str, message_id: str, *, person: bool = False) -> str:
    key = f"team-bridge-held:{endpoint_id}:{message_id}"
    if person:
        from local_operator.notifications.store import KEY_MAX

        if len(key) > KEY_MAX:
            # The ordinary writer truncates keys. For a once-only effect that
            # would merge distinct valid endpoint/message pairs. Keep the usual
            # key where possible. An old truncated key cannot prove which full
            # pair it named, so it is not adopted for an overlong key.
            return "team-bridge-held:sha256:" + hashlib.sha256(key.encode("utf-8")).hexdigest()
    return key


def overflow_key(endpoint_id: str) -> str:
    return f"team-bridge-held-more:{endpoint_id}"


def _banner_priority(endpoint_id: str, sender: str, now: float) -> str:
    key = (endpoint_id, sender)
    last = _last_banner.get(key)
    if last is not None and now - last < BANNER_WINDOW_S:
        return "normal"
    _last_banner[key] = now
    if len(_last_banner) > 1024:
        _last_banner.clear()
    return "high"


def raise_notice(
    store: Any,
    owner: Any,
    *,
    config_dir: Path,
    session_id: str,
    message_id: str,
    monotonic: Any = time.monotonic,
) -> str:
    """Raise the per-message notice for an eligible work-scope or person review hold.

    Returns a closed code: ``raised`` | ``unchanged`` | ``ineligible`` |
    ``badge_only`` (no per-hold item) | ``overflow`` | ``refused``.
    ``notified_at`` is written ONLY after the inbox confirms a notice, because
    the 60-minute alert skips a hold only once its own notice is recorded (DESIGN
    §2.4): a refused notice must leave the hold visible to the long-hold alert.
    """

    from local_operator.i18n.keys import cli_team_bridge_hold as _k
    from local_operator.i18n.text import tr
    from local_operator.notifications.store import NotificationStore

    decision = store.work_scope_decision(owner, message_id)
    if decision is None or not decision.get("eligible"):
        return "ineligible"
    person = person_notice_class(decision)
    if str(decision.get("hold_code") or "") in REVIEW_HOLD_CODES and not person:
        # A review hold raises NO inbox item — neither the per-message notice nor
        # the overflow (operator report 2026-11-10). #3714 (a79c82fb) routed every
        # review hold through this notice, and with ``model_hold`` & co. common
        # that wrote one row per held message (~28 in minutes, the first per
        # sender at ``high``) for messages the Agent messages sidebar badge and
        # holds list already show. The review row itself (Deliver/Discard, the
        # badge count) is written by the screener and is untouched here.
        # ``notified_at`` stays NULL on purpose: the hold remains visible to the
        # ONE keyed 60-minute long-hold alert, exactly as before #3714, so a
        # review hold is never invisible to every alert.
        #
        # EXCEPT a review hold on a HUMAN sender's message (``person``): that is
        # a person waiting for a reply, which sat for hours behind the daily
        # rollup (operator report 2026-12-08). It falls through to the ordinary
        # path below: one keyed notice per message, the shared cap and overflow,
        # the per-sender banner window. Agent and unknown senders keep this
        # branch, so the flood stays quiet.
        logger.info("bridge: hold notice code=badge_only")
        return "badge_only"
    if decision.get("notified_at") is not None:
        return "unchanged"
    t = tr("cli.team_bridge_hold")
    notifications = NotificationStore(config_dir)
    # The title is shared ("a message is waiting for your review" is true of both
    # classes); the BODY is not: ``held.body`` says the message "may be asking
    # your agent to take on new work", which is false for a review hold. Neither
    # names the sender, the body or the hold code (CONTENT LAW).
    title = t(_k.held_title())
    body = t(_k.review_body()) if person else t(_k.held_body())
    canonical = notice_key(owner.endpoint_id, message_id, person=True)

    def still_person() -> bool:
        current = store.work_scope_decision(owner, message_id)
        return bool(current and current.get("eligible") and person_notice_class(current))

    def priority() -> str:
        return _banner_priority(
            str(owner.endpoint_id), str(decision.get("sender_digest") or ""), monotonic()
        )

    try:
        at_cap = store.standing_work_scope_notices(owner) >= STANDING_NOTICE_CAP
        # A policy re-screen can replace the decision with work_scope_hold. Its
        # ordinary write must yield to a committed person receipt, even at cap.
        # If the ordinary write wins the inbox lock first, the stale person
        # attempt rechecks the class under that lock and never publishes.
        effect = notifications.notify_once(
            session_id,
            key=canonical,
            title=title,
            body_md=body,
            priority=priority,
            allow_create=not at_cap,
            ordinary_key=None if person else notice_key(owner.endpoint_id, message_id),
            is_current=still_person if person else None,
        )
        if effect == "stale":
            return "ineligible"
        if effect == "skipped":
            waiting = store.unnotified_work_scope_holds(owner)
            notifications.notify(
                session_id,
                title=t(_k.more_title()),
                body_md=t(_k.more_body(count=max(waiting, 1))),
                priority="normal",
                key=overflow_key(owner.endpoint_id),
            )
            logger.info("bridge: hold notice code=overflow")
            return "overflow"
    except Exception:  # noqa: BLE001 — a notice is chrome; the hold stands
        logger.info("bridge: hold notice code=refused")
        return "refused"
    try:
        store.mark_work_scope_notified(
            owner, message_id, now=time.time(), standing=effect != "nonstanding"
        )
    except Exception:  # noqa: BLE001 — unrecorded: the 60-minute alert still counts it
        logger.info("bridge: hold notice code=unrecorded")
        return "refused"
    outcome = "raised" if effect == "created" else "unchanged"
    logger.info("bridge: hold notice code=%s", outcome)
    return outcome


#: ``dismissed_via`` on a held-message notice this module retired after Deliver/Discard.
HOLD_RESOLVED_VIA = "team_bridge_hold_resolved"


def clear_notice(
    store: Any, owner: Any, *, config_dir: Path, session_id: str, message_id: str, word: str
) -> None:
    """Dismiss the standing held-message notice after Deliver/Discard.

    Token-bound (``NotificationStore.apply``) rather than a keyed ``low``
    ``notify`` update: writing a ``low`` update bumped ``revision`` 1->2 and
    created a brand-new unread self-receipt on every resolved hold. Dismissing
    retires live notices without touching rows the operator already dismissed.
    """
    _ = (session_id, word)
    from local_operator.notifications.store import NotificationStore

    try:
        decision = store.work_scope_decision(owner, message_id)
        if decision is None:
            return
        notifications = NotificationStore(config_dir)
        canonical = notice_key(owner.endpoint_id, message_id, person=True)
        key = (
            canonical
            if person_notice_class(decision)
            else notice_key(owner.endpoint_id, message_id)
        )
        unstamped = decision.get("notified_at") is None
        if unstamped or key != canonical:
            # The current class (or a failed stamp) cannot erase an inbox receipt.
            if notifications.has_notify_once_receipt(canonical):
                key = canonical
            elif unstamped:
                return
        live = [
            (str(item["id"]), int(item["revision"]))
            for item in notifications.find_by_key(key)
            if not item.get("dismissed")
        ]
        if live:
            notifications.apply("dismiss", ids=live, via=HOLD_RESOLVED_VIA)
        if unstamped:
            store.mark_work_scope_notified(owner, message_id, now=time.time(), standing=False)
        elif decision.get("cleared_at") is None:
            store.mark_work_scope_cleared(owner, message_id, now=time.time())
    except Exception:  # noqa: BLE001 — chrome; the decision already stands
        logger.info("bridge: hold notice code=clear_failed")


# -- retiring the review-hold notices #3714 wrote (operator report 2026-11-10) --
#
# WHY. Before ``raise_notice`` stopped writing them, every review hold left one
# inbox row (and, past the cap, the overflow row) that nothing would ever take
# down short of a Deliver/Discard per message. Stopping the producer does not
# clear an inbox that is already flooded, so the connector runs this once per
# process per endpoint (``connector.loop``), with or without a new hold.
#
# SELECTORS, and nothing wider. A row is dismissed only when its key is
# EXACTLY ``notice_key(endpoint, message_id)`` for a live-generation decision
# row whose ``hold_code`` is a review code and whose ``notified_at`` is set —
# i.e. a notice this producer recorded writing. A work-scope hold's notice uses
# the same key shape and is never touched, nor is any other key. The overflow
# row (``overflow_key(endpoint)``) is shared with the work-scope class, so it is
# dismissed only once the standing count is back under the cap, which is when
# its "N more" claim stopped being true anyway.
#
# DISMISS, NEVER DELETE. Rows stay readable under the dismissed filter, filed
# ``dismissed_via=REVIEW_NOTICE_RETIRED_VIA`` so they read as retired, not as
# the operator's own dismissal; a row the operator already dismissed is left
# exactly as they filed it. The decision row is only stamped ``cleared_at`` (its
# notice is gone), which frees the per-endpoint cap: Deliver/Discard, the
# holds list and the sidebar badge read the decision and the hold, never this.
# Idempotent: a second pass finds nothing live and nothing uncleared.

#: ``dismissed_via`` on a review-hold notice this module retired.
REVIEW_NOTICE_RETIRED_VIA = "bridge_review_retired"

#: Endpoints this process has already retired notices for (in memory like
#: ``_last_banner``): after a restart the pass runs once more and is a no-op.
_retired_endpoints: set[str] = set()


def retire_review_notices(store: Any, owner: Any, *, config_dir: Path) -> dict[str, int]:
    """Dismiss the review-hold inbox rows #3714 wrote; return closed counts.

    ``dismissed`` per-message rows, ``overflow`` rows, ``cleared`` decision
    rows. Raises on store errors; :func:`retire_review_notices_once` is the
    never-raising caller.
    """

    from local_operator.notifications.store import NotificationStore

    notifications = NotificationStore(config_dir)
    endpoint = str(owner.endpoint_id)
    out = {"dismissed": 0, "overflow": 0, "cleared": 0}

    def dismiss_live(key: str) -> int:
        live = [
            (str(item["id"]), int(item["revision"]))
            for item in notifications.find_by_key(key)
            if not item.get("dismissed")
        ]
        if not live:
            return 0
        result = notifications.apply("dismiss", ids=live, via=REVIEW_NOTICE_RETIRED_VIA)
        return len(result.changed)

    for decision in store.work_scope_decisions(owner):
        if str(decision.get("hold_code") or "") not in REVIEW_HOLD_CODES:
            continue
        if decision.get("notified_at") is None:
            continue
        if person_notice_class(decision):
            # A person-class notice is CURRENT, not legacy: ``sender_kind`` is set
            # only at decision creation, or by the backfill, which touches only
            # never-notified rows. A legacy 2026-11-09 notice predates the column,
            # so its kind is NULL and it is still retired here.
            continue
        message_id = str(decision["message_id"])
        out["dismissed"] += dismiss_live(notice_key(endpoint, message_id))
        if decision.get("cleared_at") is None:
            store.mark_work_scope_cleared(owner, message_id, now=time.time())
            out["cleared"] += 1
    if store.standing_work_scope_notices(owner) < STANDING_NOTICE_CAP:
        out["overflow"] = dismiss_live(overflow_key(endpoint))
    return out


def dismiss_stale_person_notices(store: Any, owner: Any, *, config_dir: Path) -> int:
    """Dismiss a person-class notice whose hold no longer exists; return the count.

    A notice can outlive its hold: a re-screen after an epoch bump can DELIVER
    instead. Deliver/Discard clear their own notice through :func:`clear_notice`;
    this is the net under the rest. The decision
    row is stamped cleared FIRST: ``mark_work_scope_cleared`` refuses a fenced
    owner, and a fenced owner reads no holds, which must never be mistaken for
    "every hold is gone". DISMISS, never delete (the inbox keeps the row).
    """

    from local_operator.notifications.store import NotificationStore

    live = [
        str(decision["message_id"])
        for decision in store.work_scope_decisions(owner)
        if person_notice_class(decision)
        and decision.get("notified_at") is not None
        and decision.get("cleared_at") is None
    ]
    if not live:
        return 0
    held = store.hold_states_readonly(owner, live)
    notifications = NotificationStore(config_dir)
    dismissed = 0
    for message_id in live:
        if message_id in held:
            continue
        store.mark_work_scope_cleared(owner, message_id, now=time.time())
        key = notice_key(str(owner.endpoint_id), message_id, person=True)
        items = [
            (str(item["id"]), int(item["revision"]))
            for item in notifications.find_by_key(key)
            if not item.get("dismissed")
        ]
        if items:
            dismissed += len(
                notifications.apply("dismiss", ids=items, via=HOLD_RESOLVED_VIA).changed
            )
    if store.standing_work_scope_notices(owner) < STANDING_NOTICE_CAP:
        # The shared overflow row claims "N more"; it is stale once under the cap.
        items = [
            (str(item["id"]), int(item["revision"]))
            for item in notifications.find_by_key(overflow_key(str(owner.endpoint_id)))
            if not item.get("dismissed")
        ]
        if items:
            notifications.apply("dismiss", ids=items, via=HOLD_RESOLVED_VIA)
    return dismissed


def retire_review_notices_once(owner: Any, config_dir: Path) -> str:
    """Run :func:`retire_review_notices` once per endpoint per process; never raises.

    After the retire loop, the same pass (a) backfills ``sender_kind`` on
    pre-upgrade review decisions from the attempts ledger and (b) dismisses a
    person-class notice whose hold vanished. The ORDER is load-bearing: retire
    first, so the backfill (which only touches never-notified rows) can never
    make a legacy notice look like a current person-class one. Each step is
    best effort on its own: a failed backfill must not skip the dismissal.
    """

    from local_operator.team_bridge.store import Store

    endpoint = str(getattr(owner, "endpoint_id", ""))
    if endpoint in _retired_endpoints:
        return "done"
    store = Store(config_dir)
    try:
        counts = retire_review_notices(store, owner, config_dir=config_dir)
    except Exception:  # noqa: BLE001 — chrome; retried on the next process start
        logger.info("bridge: review notice retire code=failed")
        return "failed"
    _retired_endpoints.add(endpoint)
    logger.info(
        "bridge: review notice retire code=ok dismissed=%d overflow=%d cleared=%d",
        counts["dismissed"],
        counts["overflow"],
        counts["cleared"],
    )
    try:
        stamped = store.backfill_review_sender_kind(owner)
        logger.info("bridge: review sender backfill code=ok stamped=%d", stamped)
    except Exception:  # noqa: BLE001 — chrome; the hold stays on the daily rollup
        logger.info("bridge: review sender backfill code=failed")
    try:
        stale = dismiss_stale_person_notices(store, owner, config_dir=config_dir)
        logger.info("bridge: person notice stale code=ok dismissed=%d", stale)
    except Exception:  # noqa: BLE001 — chrome; the notice stays until Deliver/Discard
        logger.info("bridge: person notice stale code=failed")
    return "ok"


__all__ = [
    "DELIVER_WINDOW_S",
    "INELIGIBLE_MODEL_HOLD_BUDGET",
    "MODEL_HOLD_BUDGET_ESTABLISHED",
    "MODEL_HOLD_BUDGET_LOW_TRUST",
    "MODEL_HOLD_BUDGET_WINDOW_S",
    "OWNER_RELEASE_SHA256",
    "RELEASABLE_CATEGORIES",
    "RELEASABLE_HOLD_CODES",
    "RELEASE_ELIGIBLE_SCREENERS",
    "SENDER_BUDGET",
    "WORK_SCOPE_HOLD",
    "converts",
    "eligible_screener",
    "model_hold_budget_for_principal",
    "model_hold_budget_for_trust",
    "model_hold_within_budget",
    "release_payload",
    "verify_row",
]
