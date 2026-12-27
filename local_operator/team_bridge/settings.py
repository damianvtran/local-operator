"""The ``team_bridge.*`` configuration keys, read the way the ``/settings`` registry writes them.

WHY THE DEFAULTS LIVE HERE. ``settings_io`` keeps this package off its import
path (the registry is loaded on every CLI start and on every ``lop serve``
boot), so the registry carries LITERAL defaults and
``tests/unit/test_settings_io.py::_consumer_defaults`` imports THESE constants
to pin that the two cannot drift. The readers sit next to the constants for the
same reason: one place says what "unset" means.

WHY ``get_nested_value``. Every key here is a genuinely nested tuple
(``("team_bridge", "enabled")``); the flat ``ConfigManager`` accessor looks a
dotted string up as ONE literal top-level key (the ``display.*`` exception),
so passing it ``team_bridge.enabled`` would silently read nothing and the
feature would look configured while never following the setting.

SCOPE. These are the LOCAL, per-machine keys. Eligibility, consent and the
endpoint state are SERVER state (``GET /v1/messaging/status`` and
``/settings``); nothing here duplicates them. The master switch is a machine
gate — the composed gate a surface checks is capability × eligible × enabled
(RFC §5.4). Each reader's fallback is deliberate: an ABSENT value reads the
shipped default (OFF for ``enabled`` during the consent hold), while a PRESENT
but unparseable value reads what the shipped default says, never a coerced ON.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from local_operator.team_bridge.consent_versions import (
    CONSENT_VERSION_V2,
    DEFAULT_ON_CONSENT_VERSIONS,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from local_operator.config import ConfigManager

#: ``team_bridge.enabled`` — OFF by default (a consent hold).
#:
#: #2712 shipped the opt-out default ON, but the server still served
#: ``bridge_consent_v1``, whose copy describes the data handling without ever
#: offering an opt-out. A status read could therefore turn an eligible Team
#: plan on and write a consent receipt before the member saw anything that
#: asked them. Until a consent version carrying opt-out copy is served AND
#: accepted, an absent key must mean OFF. This key remains only the LOCAL half
#: of the composed gate — capability × eligible × enabled (RFC §5.4) — so an
#: explicit ``true`` (the settings row, a hand edit) enables only the surfaces on
#: this machine; the server still decides eligibility, consent and launch.
#: Restoring the ON default belongs to the new-consent-version change, not a
#: local flip.
#:
#: DEFAULT-ON UNDER ``bridge_consent_v2``/``v3`` DOES NOT CHANGE THIS CONSTANT. The
#: registry literal and every consumer that reads ``enabled`` from disk (host,
#: read_context, authority, wake, engagement) keep reading an absent key as OFF,
#: so a hub that serves only v1 is byte-identical to the hold. The opt-out
#: default is a COMPOSED gate that needs a fact this module cannot know — the
#: hub's served consent — and so lives in
#: :meth:`TeamBridgeSettings.enabled_given`, used by the status discipline (the
#: only automatic enrolment) and the status route's ``local.enabled``. The
#: automatic enrolment then WRITES ``team_bridge.enabled = true`` once the owner
#: and receipt are committed (:func:`record_local_enabled_if_unset`), which is what makes
#: the offline consumers above agree; an absent key therefore never starts any
#: send/receive/wake work by itself — it only means "eligible to be enrolled".
DEFAULT_TEAM_BRIDGE_ENABLED = False

#: The consent versions whose copy discloses the opt-out default are
#: :data:`local_operator.team_bridge.consent_versions.DEFAULT_ON_CONSENT_VERSIONS`
#: (a leaf the pure reconcile planner may import too).

#: ``team_bridge.onboarding`` — the one-time dialog's shown-flag (RFC §5.3:
#: client-local in v1, deliberately never a server row). ``""`` means "not
#: dismissed yet"; :data:`ONBOARDING_SEEN` means the dialog was dismissed on
#: this machine. An unknown value normalises to ``""`` — for a UX flag the
#: safe direction is to allow the one-time notice to show again, never to
#: suppress it forever.
DEFAULT_TEAM_BRIDGE_ONBOARDING = ""
ONBOARDING_SEEN = "seen"

#: ``team_bridge.default_enrollment`` — internal state (deliberately NOT a
#: registry row, exactly like ``onboarding``): a mapping of ACCOUNT id to
#: ``"done"`` recording the consent write an earlier opt-out default ran for
#: that member. PER ACCOUNT on purpose: it was a per-member product rule, so
#: account A enrolling did not suppress account B on the same machine.
#:
#: WHO WRITES IT. Under ``bridge_consent_v1`` nothing does (consent hold,
#: #2712: a status read must never enrol). Under a default-on consent
#: (``bridge_consent_v2``/``v3``, ``consent_versions.DEFAULT_ON_CONSENT_VERSIONS``) two
#: places do, and both mean "never enrol this account from this machine again":
#: the gated automatic enrolment (``StatusDiscipline._default_enroll``) after the
#: server created the endpoint, and the one-click turn-off (a successful
#: ``state=disabled`` write). It is MEMORY that suppresses a repeat, never
#: authority: no write is ever performed BECAUSE this key says so, and a missing
#: key never proves anything either (the server's own no-op-when-an-endpoint-
#: exists rule is the authoritative stickiness).
#:
#: ``pending:<endpoint_id>:<head>:<consent_version>`` (D1, review R3/R2-1; the
#: version since #3225, see :func:`parse_pending_default_enrollment`) is the one other
#: value: THIS machine's default-on POST created ``endpoint_id`` but the local
#: owner commit failed or was vetoed. Without it the account was marked
#: ``done`` from the hub's answer alone, the surface then read state C, and no
#: path ever bound the device ("on, but deaf"). The status discipline retries
#: ONLY the local commit against that exact endpoint — never a second POST —
#: seeded at ``head``, the feed head read BEFORE the original POST (``0`` when
#: there was none, a brand-new endpoint), so a message that arrived while the
#: device could not receive is never skipped. It still suppresses a repeat
#: POST exactly like ``done``; an explicit OFF or a Turn off overwrites it
#: with ``done``.
DEFAULT_TEAM_BRIDGE_ENROLLMENT: Mapping[str, str] = {}
DEFAULT_ENROLLMENT_DONE = "done"
DEFAULT_ENROLLMENT_PENDING_PREFIX = "pending:"


def pending_default_enrollment(endpoint_id: str, head: int | None, consent_version: str) -> str:
    """The ``pending:<endpoint_id>:<head>:<consent_version>`` marker value (see above).

    ``consent_version`` is the version the default-on POST ECHOED — the text the
    member was shown — so the commit-only recovery can refuse a hub record that
    names any other version (review m1 / QA Q2 on #3225).
    """

    if consent_version not in DEFAULT_ON_CONSENT_VERSIONS:
        raise ValueError("a pending marker records a default-on consent version")
    head_part = head if head is not None else 0
    return f"{DEFAULT_ENROLLMENT_PENDING_PREFIX}{endpoint_id}:{head_part}:{consent_version}"


def parse_pending_default_enrollment(value: Any) -> tuple[str, int, str] | None:
    """``(endpoint_id, pre-POST head, echoed consent version)`` from a pending marker.

    Anything malformed reads as "no pending commit" (``None``): the retry is a
    recovery, and a hand-edited value must never point it at an endpoint or a
    cursor. A trailing version outside :data:`DEFAULT_ON_CONSENT_VERSIONS` is
    malformed too (exact membership, never ordering).

    LEGACY MARKERS. A marker written before #3225 is ``pending:<endpoint>:<head>``
    with no version. It reads as ``bridge_consent_v2`` — not a guess: that build's
    ``enroll_default_on`` hardcoded the v2 echo, so v2 is provably what was shown.
    Recovery therefore still binds a pre-#3225 machine whose hub record cites v2,
    and refuses one citing anything else. Reading it as "commit nothing" was the
    alternative; it would strand exactly those machines "on, but deaf" (the D1
    defect the marker exists to repair) for no consent gain.
    """

    if not isinstance(value, str) or not value.startswith(DEFAULT_ENROLLMENT_PENDING_PREFIX):
        return None
    rest = value[len(DEFAULT_ENROLLMENT_PENDING_PREFIX) :]
    prefix, sep, last = rest.rpartition(":")
    if sep and last in DEFAULT_ON_CONSENT_VERSIONS:
        rest, version = prefix, last
    elif last.isdigit():
        version = CONSENT_VERSION_V2
    else:
        return None
    endpoint_id, sep, head = rest.rpartition(":")
    if not sep or not endpoint_id or not head.isdigit() or (len(head) > 1 and head[0] == "0"):
        return None
    return endpoint_id, int(head), version


#: ``team_bridge.session`` — the designated CoS session id (RFC §5.6/§13.6).
#: The connector wakes ONE session per account, and the designation is the
#: consent for it to start a runtime; there is deliberately no list here,
#: because "which sessions may be woken" is not a user-tunable policy in v1
#: and a list would imply one. Empty = no destination; arrivals badge only and
#: never wake a session.
DEFAULT_TEAM_BRIDGE_SESSION = ""

#: ``team_bridge.hold_alert_after_minutes`` — how long a conversation message may
#: sit held (in screening, or admitted and awaiting delivery) before the owner
#: gets ONE local notification (see ``hold_alert.py``). ``0`` turns the alert
#: off; the valid range is 0..10080 (one week).
#:
#: DELIBERATELY NO ``/settings`` REGISTRY ROW. A row would change ``wire.settings``
#: copy, and that edit changes the English source hash of the namespace and
#: un-ships every locale's audited ledger row for it. The key is read from the
#: config file like any other (a hand edit works); a settings row is a later,
#: separately-translated change.
DEFAULT_HOLD_ALERT_AFTER_MINUTES = 60
HOLD_ALERT_MAX_MINUTES = 10080

#: ``team_bridge.hold_release`` — B4b owner release (operator decision a-3f46,
#: reversing a-d9c6): a screening hold whose decision is EXACTLY one work-scope
#: category is surfaced to the receiving person per message, with Deliver and
#: Discard, instead of sitting cached forever behind a count-only alert.
#:
#: ON BY DEFAULT (slice S3a, operator ask relayed 2026-11-18). The screening
#: templates (v2-v5) define ``new_work_request`` as a bid to start, build,
#: schedule, spend on or DECIDE new work, so a teammate's agent asking the
#: operator to decide on access, spend or a prod change was answered with a hub
#: REJECT: the sender was refused a decision that was never the screener's to
#: make. An operator-decision request must be HELD for the person, not
#: rejected. With this on, such a bounce becomes a ``work_scope_hold`` and the
#: per-message Deliver/Discard notice reaches the designated session's inbox.
#: The narrowing that made the conversion safe is unchanged and lives in code,
#: not here: ONLY exactly ``("new_work_request",)`` from a preferred, allowlisted
#: screener converts (``hold_release.converts``/``preferred_answer``);
#: injection, social engineering, ``out_of_scope_work``,
#: ``personal_info_request`` and every multi-category answer still reject.
#:
#: ``false`` restores the pre-B4b behaviour exactly (the bounce is a reject;
#: the desktop routes refuse every write with ``hold_release_off``). The value
#: is read through ``settings_io.strict_bool`` (see :func:`_hold_release`), the
#: SAME reader the ``/settings`` row uses, so a hand-edited ``"false"``/``off``/
#: ``no``/``0`` turns it off on both sides; absent or unparseable reads ON,
#: because the outcome it opens is a HOLD a person controls, never an admit:
#: nothing is delivered without the operator's signed Deliver.
#:
#: Registered as the ``team_bridge.hold_release`` ``/settings`` row (BOOL,
#: default ``True``), whose literal ``_team_bridge_consumer_defaults()`` in
#: tests/unit/test_settings_io.py pins to this constant. The row's copy carries
#: ``wire.settings`` keys, which is why it arrived separately from S3a: new
#: copy keeps a locale shipping only once that locale's ledger has a passed
#: independent audit at the new source hashes (``i18n/data/shipped.json`` is
#: generated from it, measured on 2026-11-18 to drop to ``["en"]`` without). The
#: config-file form documented in the Team Bridge guide (``hold_release:
#: false`` under ``values:`` > ``team_bridge:``) is the same key.
DEFAULT_HOLD_RELEASE = True

#: ``team_bridge.review_held`` — the owner-review EXIT for a cached screening
#: ANSWER hold (``hold_release.REVIEW_HOLD_CODES``: ``model_hold``,
#: ``model_refused``, ``reply_truncated``, ``bounce_without_category``).
#:
#: WHY ON BY DEFAULT (operator report 2026-11-09). Such a hold is the model's
#: answer, cached so a re-draw cannot shop for a ``deliver``; before this it
#: had no exit at all. All 29 held messages on the operator's machine had sat
#: up to 9.2 days with nothing re-screening them and the sender told only
#: "waiting to be screened". With this on, the hold raises the per-message
#: notice with Deliver/Discard (the B4b signed-release path) the moment it is
#: written, so every held message ends delivered or not-delivered by a person.
#: Unlike ``hold_release`` it releases nothing on its own: the screener said
#: "unsure", and only the receiving person's signed word moves it.
#:
#: Turning it OFF restores the old behaviour exactly (cached hold, count-only
#: 60-minute alert). Only a real ``false`` turns it off; absent/garbled is ON,
#: because the safe default for a hold is an exit a person controls. No
#: ``/settings`` row, for the same i18n-ledger reason as ``hold_release``.
DEFAULT_REVIEW_HELD = True

#: ``team_bridge.screening_hold_review_after_minutes`` — how long a message may
#: sit in a SCREENING-UNAVAILABLE hold (``provider_error``, ``breaker_open``,
#: ``policy_stale``, ``model_identity_unknown`` and the rest of
#: ``store._HOLD_CLASS_SCREENING_UNAVAILABLE``) before it becomes the owner's
#: review (``model_hold`` + a review decision row: Deliver/Discard). ``0`` turns
#: the escalation off (the old retry-forever ladder); valid range 0..10080.
#:
#: WHY (operator report 2026-11-17). Those holds had no age limit and no exit:
#: only an empty/unparsable reply escalated (``UNUSABLE_PASSES_BEFORE_REVIEW``),
#: every other code re-held on the connector's ladder (gap capped at 1 h)
#: forever while the sender read "temporarily unavailable" — five production
#: messages sat for hours and were later admitted ``allow``. The age is the
#: hold row's DURABLE ``created_at`` (``Store.screening_hold_first_held_at``),
#: never the loop's in-memory ``_RETRY_ATTEMPTS``, so a restart cannot reset it.
#:
#: WHY 30. The ladder (``connector/loop.py``: 60 s doubling) re-screens at
#: ~+1, +3, +7, +15 and +31 min, and the account breaker's longest rung is
#: 900 s (``Store.BREAKER_BACKOFF_S``), so 30 minutes gives the full screening
#: chain (preferred model, then every fallback hop) four to five complete passes
#: and outlasts any single breaker window before a person is asked. It never
#: delivers anything: escalation only hands the decision to the owner, so
#: moderation stays fail-closed. Gated by ``review_held`` like every review
#: hold. No ``/settings`` row, for the same i18n-ledger reason as
#: ``hold_alert_after_minutes``.
DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES = 30

#: ``team_bridge.share_typing`` — whether this person's composers tell the other
#: members of a conversation "X is typing" (typing-indicators design §7).
#:
#: ON BY DEFAULT, like Slack and Discord (neither documents a user toggle);
#: Zulip and Signal offer one, so the person can turn it off. Sender-side only,
#: NOT symmetric: turning it off stops this machine reporting typing and never
#: hides anyone else's indicator. The renderer reads it to skip the heartbeat,
#: and the desktop ``PUT .../typing`` route reads it again (defence in depth)
#: and answers ``{shared: false}`` without contacting the hub.
#:
#: Like ``hold_release`` it has NO ``/settings`` registry row (a row would
#: change ``wire.settings`` copy and un-ship every locale's audited ledger
#: row); the desktop Team Bridge settings routes read and write it, and a hand
#: edit works. An ABSENT key reads ON; a PRESENT key shares only on a real
#: ``true`` — a value somebody wrote that is not ``true`` (``false``, ``null``,
#: a typo) reads OFF, because that writer was trying to change the default and
#: a privacy switch must not reopen on a value it cannot parse.
DEFAULT_TEAM_BRIDGE_SHARE_TYPING = True

#: ``team_bridge.ambient_wake_dwell_seconds`` — how long a NON-urgent woken channel
#: message (today: a reply in a thread this agent follows) waits for neighbours before
#: its card goes out, so a burst becomes ONE turn (operator, 2026-11-21: "see if there
#: are multiple messages arriving at a time or in close proximity, if we can batch
#: those"; chosen window 15-20 s). Measured baseline for that choice: 50.4% of channel
#: messages land <=30 s after the previous one. A DM, a mention, a directly addressed
#: or owner-sent message never waits (and pulls a waiting group forward). ``0`` is the
#: pre-dwell behaviour. Whole seconds 0..60; anything else reads as the default.
#:
#: No ``/settings`` row for the same i18n-ledger reason as ``hold_alert_after_minutes``:
#: a hand edit of the config file works, and the connector reads it per message.
DEFAULT_AMBIENT_WAKE_DWELL_SECONDS = 15
AMBIENT_WAKE_DWELL_MAX_SECONDS = 60

#: ``team_bridge.ambient_triage`` — the deterministic channel-wake triage
#: (``connector/conversation.py:classify_wake``). ``on`` defers unaddressed channel
#: traffic instead of waking a turn per message (measured: 80.4% of channel messages
#: are unaddressed, ~420 ambient turns/day for the CoS); ``shadow`` computes and LOGS
#: the class it would choose but behaves exactly as ``off``; ``off`` is the pre-triage
#: behaviour (every admitted message wakes). Anything else reads as ``on``. Config-file
#: only, like the dwell above. Quoting is NOT required: YAML 1.1 reads a bare ``off`` /
#: ``on`` as a boolean, so ``false`` means ``off`` and ``true`` means ``on`` (review r1
#: R4: the rollback switch must not fail toward ``on``).
AMBIENT_TRIAGE_MODES = ("on", "shadow", "off")
DEFAULT_AMBIENT_TRIAGE = "on"

#: ``team_bridge.allowed_integration_senders`` — server-verified integration
#: app accounts (``iap_<32 hex>``) whose messages this machine admits without a
#: model call, optionally scoped to one conversation as ``<iap_…>:<bcv_…>``.
#: DEFAULT OFF (empty). Config-file only (no ``/settings`` registry row, no
#: ``TeamBridgeSettings`` field): a ``/settings`` row would move ``wire.settings``
#: copy and invalidate every locale's audited ledger row — the documented local
#: key precedent of ``hold_alert_after_minutes`` and ``ambient_triage`` above.
#: Read live via :func:`allowed_integration_senders` on every call so an edit
#: applies on the next poll without a restart. Only an exact app id, never a
#: display label, human or agent account, ever matches.
DEFAULT_ALLOWED_INTEGRATION_SENDERS: tuple[str, ...] = ()
ALLOWED_INTEGRATION_SENDERS_MAX = 64
ALLOWED_INTEGRATION_SENDERS_PATH = ("team_bridge", "allowed_integration_senders")
_ALLOWED_INTEGRATION_SENDER_RE = re.compile(r"^iap_[0-9a-f]{32}(?::bcv_[0-9a-f]{32})?$")
_allowed_integration_warned = False


def allowed_integration_senders(config_dir: Path | str) -> tuple[str, ...]:
    """The live ``team_bridge.allowed_integration_senders`` entries, validated.

    Fail-closed and never raising: an absent key, a torn read (``None`` from
    ``read_config_values``), a non-mapping ``team_bridge`` section, or a
    non-list value answers ``()``. Malformed entries are skipped (and never
    echoed — ids/labels stay out of logs); when any were skipped, ONE ``info``
    line is logged per process naming the format, never the entry. Valid
    entries are order-preserving deduplicated and capped at
    :data:`ALLOWED_INTEGRATION_SENDERS_MAX`.
    """

    global _allowed_integration_warned
    from local_operator.config import read_config_values

    try:
        values = read_config_values(Path(config_dir))
    except Exception:  # noqa: BLE001 — config read must never break screening
        return ()
    if not isinstance(values, Mapping):
        return ()
    section = values.get("team_bridge")
    if not isinstance(section, Mapping):
        return ()
    raw = section.get("allowed_integration_senders")
    if raw is None:
        return ()
    skipped = False
    if not isinstance(raw, (list, tuple)):
        skipped = True
        out: list[str] = []
    else:
        out = []
        seen: set[str] = set()
        for item in raw:
            cleaned = item.strip() if isinstance(item, str) else ""
            if not cleaned or _ALLOWED_INTEGRATION_SENDER_RE.fullmatch(cleaned) is None:
                skipped = True
                continue
            if cleaned in seen:
                continue
            seen.add(cleaned)
            if len(out) < ALLOWED_INTEGRATION_SENDERS_MAX:
                out.append(cleaned)
    if skipped and not _allowed_integration_warned:
        _allowed_integration_warned = True
        logger.warning(
            "bridge: skipped malformed team_bridge.allowed_integration_senders entries "
            '(expected "iap_<32 lowercase hex>" optionally ":bcv_<32 lowercase hex>")'
        )
    return tuple(out)


def is_allowlisted_integration_sender(
    *,
    sender_account: str,
    sender_kind: str,
    prompt_sender_kind: str,
    conversation_id: str,
    is_external: bool = False,
    sender_tenant_id: str | None = None,
    owner_tenant_id: str | None = None,
    entries: Iterable[str],
) -> bool:
    """Pure matcher: is this hub-verified sender an allowlisted integration?

    Triple gate, never bypassed by a display label or body text:
    ``sender_kind == ""`` (not a hub-stated human/agent participant),
    ``prompt_sender_kind == "integration"`` (set ONLY by ``validate_envelope``
    from server-stated ``sender_class == "integration"`` with ``sender_kind == ""``),
    and ``sender_account`` matching an ``iap_…`` entry's exact app id (and its
    ``:bcv_…`` channel scope when the entry carries one).

    Also refuses external/cross-tenant provenance and a stated ``sender_tenant_id``
    that differs from ``owner_tenant_id``. An empty ``entries`` never matches.
    """

    if not entries or not isinstance(sender_account, str) or not sender_account:
        return False
    if sender_kind != "" or prompt_sender_kind != "integration" or is_external:
        return False
    if sender_tenant_id:
        if not owner_tenant_id or sender_tenant_id != owner_tenant_id:
            return False
    for raw in entries:
        if not isinstance(raw, str):
            continue
        entry = raw.strip()
        if _ALLOWED_INTEGRATION_SENDER_RE.fullmatch(entry) is None:
            continue
        account, sep, channel = entry.partition(":")
        if account != sender_account:
            continue
        if sep and channel != conversation_id:
            continue
        return True
    return False


#: ``team_bridge.urgent_failover_seconds`` — for an URGENT ambient message (a human's
#: channel post, ``@everyone``, a question) one agent wakes at once and the others
#: stand by: the agent ranked ``k`` for that message wakes ``k`` x this many seconds
#: later, and only if nobody else has replied in the thread by then; every rank >= 3
#: shares the last delay (3 x this), so a non-receiving member holding a slot costs
#: latency, never the message (the operator: a lost urgent message is worse than a
#: duplicate answer). MEASURED BEFORE CAPPED (2026-11-21, this machine, read-only): the first
#: channel post after each card in the same conversation (``reply_guard.posts`` vs
#: ``body_reservations.card_posted_at``, ~24 h, cutoff 1800 s) had n=181, p50 25.3 s,
#: p90 312.0 s, max 1753.6 s (censored by the cutoff); 89.5% answered within 300 s.
#: The default sits just above that p90 so a failover agent rarely wakes while the
#: first one is still mid-turn. Whole seconds 0..600 (0 = every ranked agent wakes
#: together); anything else reads as the default.
DEFAULT_URGENT_FAILOVER_SECONDS = 330
URGENT_FAILOVER_MAX_SECONDS = 600

#: ``team_bridge.multi_frame_turns`` — serve several admitted bodies as ONE turn
#: (``pending_turn.PendingTurnBatch``): the drain's next woken rows of the same
#: conversation ride as companion frames, plus a bounded ambient digest of
#: deferred posts. MEASURED (2026-11-21, this machine): 50.4% of inbound bridge
#: messages arrive <=30 s after the previous one, bursts reach 35-47, and each
#: body was its own full-context turn (~$0.17 at 260k-400k context), so a 5-post
#: burst cost 5 consecutive turns that mostly ended in no_reply. ``off`` is the
#: one-body-per-turn behaviour exactly. Config-file only, like the triage keys;
#: a YAML boolean reads as the mode it spells (``off`` -> ``False``); anything
#: else reads ON.
DEFAULT_MULTI_FRAME_TURNS = True

#: ``team_bridge.screening.*`` — the rolling-hour ceilings on SCREENING SPEND,
#: now CONFIGURABLE. They were fixed class constants on ``Store`` (40/30/35/20,
#: "the frozen §8 budget"); these are the 10x replacements and the shipped
#: defaults of four ``/settings`` rows.
#:
#: WHY THEY MOVED — MEASURED IN BUDGET UNITS, NOT ROWS. The cap counts DISTINCT
#: ``COALESCE(batch_id, attempt_id)`` per kind, so a RAW ROW count double-counts
#: one screen (a logical row plus an http row, plus shared batch rows). Measured
#: against the live store (``~/.local-operator/team_bridge/state.sqlite3``,
#: read-only, 2026-11-05) in that unit: peak LOGICAL units in one hour = 40 —
#: exactly the old ceiling, reached in four separate hours (2026-10-31 05Z, 07Z,
#: 10Z and 2026-11-05 18Z), with peak HTTP units also 40; the last 24 hours spent
#: 248 logical units against a 40/hour cap. A ceiling that ordinary use touches
#: exactly, in four different hours, is binding — the room spent the hour and the
#: owner's own DM then waited for a refill.
#:
#: HONESTLY: part of that spend was REPEAT screening, not unique demand. 416
#: distinct messages produced 1,044 logical units (2.5 screens per message), 41
#: messages were screened more than twice, 191 logical attempts belong to
#: messages that never got a receipt, and one message was screened 155 times
#: over 54 hours. So the old number was too low for real demand AND was being
#: spent on retries; the raise fixes the first, and the repeat behaviour is worth
#: its own look rather than being hidden by a constant that hid it before.
#:
#: THE TIER RELATIONSHIPS ARE PRESERVED EXACTLY, not rescaled one at a time:
#: ambient 300 of 400 is the old three quarters (30 of 40); unaddressed 350 is
#: the old 35 (everything but a person addressing this agent); sender 200 is
#: half the account ceiling, the old 20-of-40 share, so one sender still cannot
#: monopolise the window however its messages batch. Every reserve is CARVED
#: OUT of the account ceiling, never added to it.
#:
#: A BIGGER CEILING IS NOT A WEAKER SAFETY STORY. The two bounds on a runaway
#: are untouched by these numbers and read none of them: the screening breaker
#: opens on provider FAILURE (its own threshold), and the owner is notified
#: ONCE PER EXHAUSTION EPISODE at whatever the ceiling is. What these keys bound
#: is spend — and an operator who wants it lower can now say so in config, in
#: the running receiver, instead of waiting for a release.
DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR = 400
DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR = 300
DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR = 350
DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR = 200

ENABLED_PATH = ("team_bridge", "enabled")
ONBOARDING_PATH = ("team_bridge", "onboarding")
DEFAULT_ENROLLMENT_PATH = ("team_bridge", "default_enrollment")
SESSION_PATH = ("team_bridge", "session")
HOLD_ALERT_AFTER_PATH = ("team_bridge", "hold_alert_after_minutes")
AMBIENT_WAKE_DWELL_PATH = ("team_bridge", "ambient_wake_dwell_seconds")
AMBIENT_TRIAGE_PATH = ("team_bridge", "ambient_triage")
URGENT_FAILOVER_PATH = ("team_bridge", "urgent_failover_seconds")
MULTI_FRAME_TURNS_PATH = ("team_bridge", "multi_frame_turns")
HOLD_RELEASE_PATH = ("team_bridge", "hold_release")
REVIEW_HELD_PATH = ("team_bridge", "review_held")
SCREENING_HOLD_REVIEW_AFTER_PATH = ("team_bridge", "screening_hold_review_after_minutes")
SHARE_TYPING_PATH = ("team_bridge", "share_typing")
#: The SUBTREE the four screening ceilings live under. Readers take this tuple,
#: so no consumer re-spells "where screening lives" and drifts from the writer.
SCREENING_SUBTREE = ("team_bridge", "screening")
#: Leaf names inside :data:`SCREENING_SUBTREE`; :class:`ScreeningBudget` reads
#: exactly these, and the registry's own ``path`` literals spell them (it cannot
#: import this module — see the module docstring).
SCREENING_BUDGET_LEAF = "budget_per_hour"
SCREENING_AMBIENT_BUDGET_LEAF = "ambient_budget_per_hour"
SCREENING_UNADDRESSED_BUDGET_LEAF = "unaddressed_budget_per_hour"
SCREENING_SENDER_BUDGET_LEAF = "sender_budget_per_hour"
#: The stored "Screening model" PREFERENCE, a leaf of the same subtree. THE ONE
#: SCREENING KEY THAT IS NOT A CEILING: it says which evaluated screener to try
#: FIRST, never whether screening runs (that is the admission-gate invariant the
#: registry test pins). Its value is one ``provider/model_id`` pair from
#: ``model_boundary.SCREENING_EVALUATED_MODELS``, spelled with ONE separator so a
#: hand edit, a CLI argument and the settings page all agree:
#: ``anthropic/claude-sonnet-5-5``, ``radient/anthropic/claude-sonnet-5.5``.
#: ``""`` (the shipped default) means "no preference": the chain keeps its own
#: evaluated order, which is exactly what a machine did before this key existed.
SCREENING_MODEL_LEAF = "model"
#: The full path the reader and every writer share, so no consumer re-spells it.
SCREENING_MODEL_PATH = SCREENING_SUBTREE + (SCREENING_MODEL_LEAF,)
#: The shipped "no preference": the chain's own order, today's behaviour exactly.
DEFAULT_TEAM_BRIDGE_SCREENING_MODEL = ""
#: The largest ceiling the READ path will adopt. It mirrors the ``maximum`` of
#: the four ``/settings`` rows, which this module cannot import (the registry
#: stays off this package's import path — see the module docstring), so
#: ``tests/unit/test_settings_io.py::_consumer_defaults`` pins the two together.
#: The read path clamps DOWN only: an above-maximum hand edit reads as the
#: maximum with a warning rather than as a number no surface could show, edit
#: back or refund.
SCREENING_BUDGET_MAX_READ = 100_000


#: Distinguishes "the key is absent" (the shipped default) from "the key is
#: present and unreadable" (fail closed). ``None`` cannot carry that difference:
#: a hand-edited ``team_bridge: {enabled: null}`` must not read as absent.
_MISSING = object()


def _enabled(value: Any) -> bool:
    """The shipped default, with a present-but-unreadable value reading OFF.

    WHY THIS IS NOT ``_bool(value, DEFAULT)``. ``None`` cannot tell an absent
    key from a hand-edited ``enabled: null``; only an ABSENT key may read the
    shipped default. A real bool is itself, and anything else fails closed —
    the same direction ``read_context`` already takes for a torn read.
    """

    if value is _MISSING:
        return DEFAULT_TEAM_BRIDGE_ENABLED
    return value if isinstance(value, bool) else False


def _hold_release(value: Any) -> bool:
    """``team_bridge.hold_release`` read EXACTLY as the ``/settings`` row reads it.

    WHY ``strict_bool`` AND NOT ``is not False`` (security round 1, S-1 on PR
    #4317). The row's ``read_setting`` normalises every BOOL through
    ``settings_io.strict_bool``, which maps a hand-edited ``"false"``, ``off``,
    ``no``, ``"0"`` or ``0`` to False. The receiver used to read those as ON, so
    the page painted "off" while work requests (and the #4308 fallback-review
    entry, which also needs this flag) kept arriving as Deliver-able holds — an
    operator who believed the surface closed was still being asked to click.
    One reader on both sides removes the split; the parsed-false direction is
    the conservative one (the bounce stays a reject, no new hold surface).
    Anything ``strict_bool`` cannot parse still reads the shipped default, ON,
    because what ON opens is a person-controlled hold, never an admit.

    Imported lazily, like the other ``strict_bool`` consumers
    (``supplements/policy.py``, ``monitors/spec.py``), so importing this light
    module never drags the whole settings registry in with it.
    """

    from local_operator.settings_io import strict_bool

    return strict_bool(value, DEFAULT_HOLD_RELEASE)


def _onboarding(value: Any) -> str:
    return ONBOARDING_SEEN if value == ONBOARDING_SEEN else DEFAULT_TEAM_BRIDGE_ONBOARDING


def _default_enrollment(value: Any) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {
        account: state
        for account, state in value.items()
        if isinstance(account, str)
        and account.strip()
        and (
            state == DEFAULT_ENROLLMENT_DONE or parse_pending_default_enrollment(state) is not None
        )
    }


def _session(value: Any) -> str:
    """One designated session id; anything else reads as "none designated".

    A non-string, or a list left over from an early hand-edit of this key's
    draft shape, reads as unset rather than being coerced: wrongly naming a
    wake destination is worse than naming none (badge-only is the safe state).
    """

    if isinstance(value, str):
        return value.strip()
    return DEFAULT_TEAM_BRIDGE_SESSION


def _screening_ceiling(value: Any, default: int) -> int:
    """A usable ceiling: a real positive int, else the shipped default.

    See :class:`ScreeningBudget` for the whole rule and why nothing here raises.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value if value >= 1 else default


def _screening_model(value: Any) -> tuple[str, str] | None:
    """The stored preference as a ``(provider, model_id)`` pair, or ``None``.

    SHAPE ONLY, DELIBERATELY. Whether the pair is on the evaluated table is
    enforced where the table lives (``model_boundary.resolve_screening_chain``,
    which re-orders to a listed pair and leaves an unlisted one out): this module
    is stdlib-only by contract, and re-listing the table here would be the second
    copy that drifts from the first. So an off-table value survives this parse
    and is IGNORED one layer up — the same outcome as an unparseable one, which
    is what "an unusable choice keeps today's chain" means.

    THE SPLIT IS ON THE FIRST ``/``, not the last: a Radient id carries its own
    slash (``radient/anthropic/claude-sonnet-5.5``), and splitting from the right
    would read a provider nobody can serve. A value with no separator, an empty
    side or a non-string reads as "no preference" rather than being coerced into
    a pair nobody wrote — a screening preference must never be guessed from a
    typo, because guessing WRONG changes which model reads someone's mail.
    """

    if not isinstance(value, str):
        return None
    provider, separator, model_id = value.partition("/")
    if not separator:
        return None
    provider = provider.strip()
    model_id = model_id.strip()
    if not provider or not model_id:
        return None
    return provider, model_id


def screening_model_from_values(values: Any) -> tuple[str, str] | None:
    """The preference inside a whole config ``values`` mapping, or ``None``.

    The document twin of :func:`read_screening_model`, for a caller that already
    holds the parsed document (the desktop status route reads one snapshot and
    answers every local key from it, so it must not read the file twice).
    """

    return _screening_model(_walk_subtree(values, SCREENING_MODEL_PATH))


def read_screening_model(config_dir: "Path") -> tuple[str, str] | None:
    """This machine's stored screening preference, or ``None`` for "no choice".

    THE PRODUCTION READER, and the only one that touches the file. It goes
    through ``config.read_config_values`` for the reason
    ``store.screening_budget_from_config`` documents at length: that reader never
    writes, moves or reports, so a receiver polling it cannot catch an editor's
    non-atomic save mid-write and set the user's whole config aside.

    NEVER RAISES, and every unusable state reads as "no preference": a receiver
    that stopped on a mistyped key would stop screening altogether, which is
    strictly worse than screening in the chain's evaluated order. A torn read
    (``None`` from the reader) also reads as "no preference" — the next turn
    re-reads and picks the choice up.
    """

    from local_operator.config import read_config_values

    try:
        values = read_config_values(Path(config_dir))
    except Exception:  # noqa: BLE001 — the contract above is "never raises"
        return None
    if values is None:
        return None
    return screening_model_from_values(values)


def write_screening_model_choice(config_dir: "Path", value: str) -> None:
    """Persist the Screening model choice on this machine (``""`` clears it).

    Why a stored choice can never leave a machine unable to screen: the
    preference only REORDERS the evaluated pairs. Stage 2 of
    ``resolve_screening_chain`` (the receiver's own default and its fallback
    chains) is appended no matter what is stored here, so an empty, off-table or
    stale value costs a re-ordered first hop and nothing more — the operator
    directive of 2026-11-04 (the pin must never block a receiver without an
    Anthropic account) depends on that.
    """

    if not isinstance(value, str):
        raise ValueError("screening model choice must be a string")
    _store_internal(config_dir, SCREENING_MODEL_PATH, value.strip())


def _walk_subtree(values: Any, path: tuple[str, ...]) -> Any:
    """``values``' node at ``path``, or :data:`_MISSING` when a step is absent.

    The whole-document twin of ``ConfigManager.get_nested_value``: the reader
    that starts from ``config.read_config_values`` has no manager to ask, and a
    step that is not a mapping (a hand-edited ``team_bridge: off``) is an absent
    subtree rather than an error.
    """

    node = values
    for step in path:
        if not isinstance(node, Mapping) or step not in node:
            return _MISSING
        node = node[step]
    return node


def _hold_alert_after_minutes(value: Any) -> int:
    """Whole minutes in 0..10080, else the default.

    A bool is an ``int`` to Python, so ``true`` must be refused by name; a float,
    a string, a negative number or anything past a week reads as the default
    rather than being coerced into a threshold nobody wrote.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        return DEFAULT_HOLD_ALERT_AFTER_MINUTES
    if not 0 <= value <= HOLD_ALERT_MAX_MINUTES:
        return DEFAULT_HOLD_ALERT_AFTER_MINUTES
    return value


def _bounded_whole_seconds(value: Any, *, default: int, maximum: int) -> int:
    """Whole seconds in ``0..maximum``, else ``default`` (same rule as the alert).

    A bool is an ``int`` to Python, so ``true`` is refused by name; a float, a
    string or an out-of-range number reads as the default rather than being
    coerced into a timing nobody wrote.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value if 0 <= value <= maximum else default


def _ambient_triage(value: Any) -> str:
    """One of :data:`AMBIENT_TRIAGE_MODES`; anything else is the default (``on``).

    A YAML boolean is the unquoted spelling of a mode (``off`` → ``False``), so it
    maps back to that mode rather than to the default.
    """

    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str) and value.strip().lower() in AMBIENT_TRIAGE_MODES:
        return value.strip().lower()
    return DEFAULT_AMBIENT_TRIAGE


def _multi_frame_turns(value: Any) -> bool:
    """ON unless the file says off (``false``/``"off"``); junk reads the default."""

    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("off", "false"):
        return False
    return DEFAULT_MULTI_FRAME_TURNS


def _screening_hold_review_after_minutes(value: Any) -> int:
    """Whole minutes in 0..10080, else the default (same rule as the alert)."""

    if isinstance(value, bool) or not isinstance(value, int):
        return DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES
    if not 0 <= value <= HOLD_ALERT_MAX_MINUTES:
        return DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES
    return value


@dataclass(frozen=True)
class ScreeningClamp:
    """One configured ceiling the read path held down, and what it reads as.

    The pair is what makes the read's clamp defensible to a person staring at
    the file: the warning says which key, what it said, what is in force, and
    the rule that made the difference — never just "ignored".
    """

    leaf: str
    configured: int
    in_force: int
    rule: str

    def describe(self) -> str:
        """One clause for the read path's single warning line."""

        return (
            f"{self.leaf}: {self.configured} configured, " f"{self.in_force} in force ({self.rule})"
        )


@dataclass(frozen=True)
class ScreeningBudget:
    """The four rolling-hour screening ceilings, as configured or as shipped.

    ``account`` bounds every unit of screening spend. ``ambient`` bounds agent
    chatter in a shared room (tier 0). ``unaddressed`` bounds everything that is
    not a PERSON addressing this agent (tiers 0-2), so the units above it are
    reachable only by the owner's — or another person's — DM or mention.
    ``sender`` bounds ONE verified sender inside the account's window.

    THE INVARIANT IS A NESTING, and the two boundaries answer a contradiction in
    OPPOSITE directions — deliberately, because their duties are opposite:

    * the WRITE path REFUSES a write that would create one (``settings_io
      .validate`` / ``_SCREENING_BUDGET_RULES``), naming the rule while the user
      is still looking at the command that caused it — so "lower the total" is
      answered with which sibling has to come down first, in the same breath;
    * the READ path (a hand-edited YAML, an older config, a file written before
      a rule existed) CLAMPS DOWN, never up: :meth:`clamped` holds each tier to
      the ceiling it is carved out of and adopts the rest of the set exactly as
      written.

    WHY THE READ CLAMPS RATHER THAN DISCARDING THE SET (review round 1, S-2 /
    Q-1). The first version dropped all four to the shipped defaults on any
    contradiction, so the single most likely tightening edit —
    ``budget_per_hour: 10`` written above its siblings — made the receiver spend
    10x what the page showed. Clamping down spends LESS than the file states at
    worst and never more, and :meth:`clamped` returns what it held so the one
    warning can name each key and the value actually in force.

    PER-FIELD RULE (the module's ordinary convention for a present-but-unusable
    value): a value that is missing, not an ``int``, or below 1 reads the SHIPPED
    default for THAT field only. ``bool`` is excluded by name: it is an ``int``
    to Python, so ``true`` would otherwise read as the tightest possible ceiling
    (1) from a value nobody meant as a number.

    THE READ'S UPPER BOUND is :data:`SCREENING_BUDGET_MAX_READ`, the registry's
    own maximum for these rows, and it is the only clamp that is not about the
    nesting: the settings page can show and edit 1..100_000, so a hand edit
    above it would otherwise put the receiver somewhere no surface in the product
    can reach to lower again.
    """

    account: int = DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR
    ambient: int = DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR
    unaddressed: int = DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR
    sender: int = DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR

    def __post_init__(self) -> None:
        # The per-field rule applies to EVERY construction path, not only
        # ``from_values``: a caller that builds one from arithmetic must not be
        # able to hand the store a non-int. The CROSS-field rules are NOT
        # enforced here: the WRITE boundary refuses on them (``settings_io
        # .validate``) and the READ boundary holds them down (``clamped``), so
        # neither has to accept a constructor that rewrites a number nobody
        # asked it to rewrite.
        object.__setattr__(
            self,
            "account",
            _screening_ceiling(self.account, DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR),
        )
        object.__setattr__(
            self,
            "ambient",
            _screening_ceiling(self.ambient, DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR),
        )
        object.__setattr__(
            self,
            "unaddressed",
            _screening_ceiling(
                self.unaddressed, DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR
            ),
        )
        object.__setattr__(
            self,
            "sender",
            _screening_ceiling(self.sender, DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR),
        )

    def clamped(self) -> "tuple[ScreeningBudget, tuple[ScreeningClamp, ...]]":
        """This set held to its nesting — DOWNWARD only — and what was held.

        In containment order (account → unaddressed → ambient, with sender a
        share of the account), and each step compares against the value its
        parent has ALREADY been held to, so a chain of over-large hand edits
        lands on the ceiling the file can actually mean rather than on an
        intermediate its own parent would still refuse.
        """

        held: list[ScreeningClamp] = []
        account = self.account
        if account > SCREENING_BUDGET_MAX_READ:
            held.append(
                ScreeningClamp(
                    SCREENING_BUDGET_LEAF,
                    account,
                    SCREENING_BUDGET_MAX_READ,
                    f"account <= {SCREENING_BUDGET_MAX_READ}",
                )
            )
            account = SCREENING_BUDGET_MAX_READ
        unaddressed = self.unaddressed
        if unaddressed > account:
            held.append(
                ScreeningClamp(
                    SCREENING_UNADDRESSED_BUDGET_LEAF,
                    unaddressed,
                    account,
                    "unaddressed <= account",
                )
            )
            unaddressed = account
        ambient = self.ambient
        if ambient > unaddressed:
            held.append(
                ScreeningClamp(
                    SCREENING_AMBIENT_BUDGET_LEAF,
                    ambient,
                    unaddressed,
                    "ambient <= unaddressed",
                )
            )
            ambient = unaddressed
        sender = self.sender
        if sender > account:
            held.append(
                ScreeningClamp(SCREENING_SENDER_BUDGET_LEAF, sender, account, "sender <= account")
            )
            sender = account
        if not held:
            return self, ()
        return (
            ScreeningBudget(
                account=account, ambient=ambient, unaddressed=unaddressed, sender=sender
            ),
            tuple(held),
        )

    @classmethod
    def read_from_document(
        cls, values: Any
    ) -> "tuple[ScreeningBudget, tuple[ScreeningClamp, ...]]":
        """The ceilings IN FORCE for a whole ``config.yml`` ``values`` mapping.

        The read path's one entry point: it locates :data:`SCREENING_SUBTREE`
        itself (no reader re-spells where screening lives), applies the
        per-field rule and then :meth:`clamped`, so a caller cannot adopt a
        configured set the receiver would refuse to run.
        """

        node = _walk_subtree(values, SCREENING_SUBTREE)
        return cls.from_values({} if node is _MISSING else node).clamped()

    @classmethod
    def from_values(cls, values: Any) -> "ScreeningBudget":
        """The ``team_bridge.screening`` subtree, per-field defaulted.

        Takes the SUBTREE — what ``SCREENING_SUBTREE`` names — not the whole
        document, so a caller cannot pass a shape this reader never sees and
        silently get the shipped ceilings. Anything that is not a mapping (a
        hand-edited ``screening: off``) reads as the shipped ones. The
        CROSS-FIELD action belongs to :meth:`clamped`; a reader that wants the
        set it may run asks :meth:`read_from_document`.
        """

        node = values if isinstance(values, Mapping) else {}
        return cls(
            account=node.get(SCREENING_BUDGET_LEAF, _MISSING),
            ambient=node.get(SCREENING_AMBIENT_BUDGET_LEAF, _MISSING),
            unaddressed=node.get(SCREENING_UNADDRESSED_BUDGET_LEAF, _MISSING),
            sender=node.get(SCREENING_SENDER_BUDGET_LEAF, _MISSING),
        )


@dataclass(frozen=True)
class TeamBridgeSettings:
    """The local keys, defaulted and normalised.

    Five: ``enabled`` and ``session`` are the registry's editable rows, and
    ``onboarding`` (the one-time dialog's shown-flag, §5.3) is internal state —
    deliberately NOT a registry row: it is UI bookkeeping, not a knob, and a
    public row would dress session-format state as configuration.
    ``default_enrollment`` is the same kind of internal state: the receipt that
    an earlier opt-out default consented once, not a user preference; under the
    consent hold nothing writes it and it drives no consent. SCREENING AS A GATE
    IS NOT HERE: it is the admission gate (§8, §13.9), an invariant the
    implementation enforces — not a setting any write can turn off. What IS here
    is ``screening_model``, and the distinction is the whole point: it chooses
    which evaluated screener is tried FIRST and cannot express "off". Stage 2 of
    ``resolve_screening_chain`` runs whatever is stored here, so no value of this
    key leaves a machine unable to screen.
    """

    enabled: bool = DEFAULT_TEAM_BRIDGE_ENABLED
    onboarding: str = DEFAULT_TEAM_BRIDGE_ONBOARDING
    session: str = DEFAULT_TEAM_BRIDGE_SESSION
    default_enrollment: Mapping[str, str] = field(default_factory=dict)
    #: Minutes a held conversation message ages before the owner is told; 0 = off.
    hold_alert_after_minutes: int = DEFAULT_HOLD_ALERT_AFTER_MINUTES
    #: B4b owner release (``hold_release.py``); ON unless a real ``false``.
    hold_release: bool = DEFAULT_HOLD_RELEASE
    #: Channel-wake triage and batching (see the ``DEFAULT_*`` docs above).
    ambient_wake_dwell_seconds: int = DEFAULT_AMBIENT_WAKE_DWELL_SECONDS
    ambient_triage: str = DEFAULT_AMBIENT_TRIAGE
    urgent_failover_seconds: int = DEFAULT_URGENT_FAILOVER_SECONDS
    #: Several admitted bodies per turn (see ``DEFAULT_MULTI_FRAME_TURNS``).
    multi_frame_turns: bool = DEFAULT_MULTI_FRAME_TURNS
    #: The stored "Screening model" preference as a ``(provider, model_id)``
    #: pair, or ``None`` for "no preference" (the shipped default). Shape-parsed
    #: by :func:`_screening_model`; the evaluated-table check happens in
    #: ``resolve_screening_chain``, which ignores an unlisted pair.
    screening_model: tuple[str, str] | None = None
    #: Owner review of cached answer holds (``hold_release.REVIEW_HOLD_CODES``);
    #: ON unless the file says a real ``false``.
    review_held: bool = DEFAULT_REVIEW_HELD
    #: Minutes a screening-unavailable hold may age before it becomes the
    #: owner's review; ``0`` = never (see the constant).
    screening_hold_review_after_minutes: int = DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES
    #: Whether this person's composers report "is typing" (sender-side only).
    share_typing: bool = DEFAULT_TEAM_BRIDGE_SHARE_TYPING
    #: Whether ``team_bridge.enabled`` was PRESENT in the document (any value,
    #: including a hand-edited ``null``, which reads OFF). It is what separates
    #: "the user said so" from "nobody said anything", the one distinction the
    #: default-on gate needs: an explicit value always wins over a default.
    enabled_is_set: bool = False

    def enabled_given(self, default_on_in_force: bool) -> bool:
        """The composed local switch: explicit value, else the served default.

        An explicit ``true`` or ``false`` (or an unreadable present value, which
        reads OFF) is returned as is. Only an ABSENT key consults the hub: it
        reads ON while ``default_on_in_force`` (the hub serves a member of
        ``consent_versions.DEFAULT_ON_CONSENT_VERSIONS`` and lists it as
        accepted) and OFF otherwise, so a
        v1-only hub sees exactly what :attr:`enabled` says today. ON here means
        "eligible to be enrolled", never "authorised": every send, receive and
        wake path still needs the committed owner and a current receipt.
        """

        if self.enabled_is_set:
            return self.enabled
        return bool(default_on_in_force)

    @staticmethod
    def from_config(cm: "ConfigManager") -> "TeamBridgeSettings":
        return TeamBridgeSettings._derive(cm.get_nested_value)

    @staticmethod
    def from_values(values: Mapping[str, Any]) -> "TeamBridgeSettings":
        """Same derivation over a bare ``values`` mapping (a config document)."""

        def get(path: tuple[str, ...], default: Any) -> Any:
            node: Any = values
            for step in path:
                if not isinstance(node, Mapping) or step not in node:
                    return default
                node = node[step]
            return node

        return TeamBridgeSettings._derive(get)

    @staticmethod
    def _derive(get: Callable[..., Any]) -> "TeamBridgeSettings":
        """The one place that says how the keys are typed and defaulted."""

        raw_enabled = get(ENABLED_PATH, _MISSING)
        return TeamBridgeSettings(
            enabled=_enabled(raw_enabled),
            enabled_is_set=raw_enabled is not _MISSING,
            onboarding=_onboarding(get(ONBOARDING_PATH, DEFAULT_TEAM_BRIDGE_ONBOARDING)),
            session=_session(get(SESSION_PATH, DEFAULT_TEAM_BRIDGE_SESSION)),
            default_enrollment=_default_enrollment(
                get(DEFAULT_ENROLLMENT_PATH, DEFAULT_TEAM_BRIDGE_ENROLLMENT)
            ),
            hold_alert_after_minutes=_hold_alert_after_minutes(
                get(HOLD_ALERT_AFTER_PATH, DEFAULT_HOLD_ALERT_AFTER_MINUTES)
            ),
            hold_release=_hold_release(get(HOLD_RELEASE_PATH, DEFAULT_HOLD_RELEASE)),
            ambient_wake_dwell_seconds=_bounded_whole_seconds(
                get(AMBIENT_WAKE_DWELL_PATH, DEFAULT_AMBIENT_WAKE_DWELL_SECONDS),
                default=DEFAULT_AMBIENT_WAKE_DWELL_SECONDS,
                maximum=AMBIENT_WAKE_DWELL_MAX_SECONDS,
            ),
            ambient_triage=_ambient_triage(get(AMBIENT_TRIAGE_PATH, DEFAULT_AMBIENT_TRIAGE)),
            urgent_failover_seconds=_bounded_whole_seconds(
                get(URGENT_FAILOVER_PATH, DEFAULT_URGENT_FAILOVER_SECONDS),
                default=DEFAULT_URGENT_FAILOVER_SECONDS,
                maximum=URGENT_FAILOVER_MAX_SECONDS,
            ),
            multi_frame_turns=_multi_frame_turns(
                get(MULTI_FRAME_TURNS_PATH, DEFAULT_MULTI_FRAME_TURNS)
            ),
            screening_model=_screening_model(
                get(SCREENING_MODEL_PATH, DEFAULT_TEAM_BRIDGE_SCREENING_MODEL)
            ),
            review_held=get(REVIEW_HELD_PATH, DEFAULT_REVIEW_HELD) is not False,
            screening_hold_review_after_minutes=_screening_hold_review_after_minutes(
                get(SCREENING_HOLD_REVIEW_AFTER_PATH, DEFAULT_SCREENING_HOLD_REVIEW_AFTER_MINUTES)
            ),
            share_typing=_share_typing(get(SHARE_TYPING_PATH, _MISSING)),
        )


def record_default_enrollment(
    config_dir: "Path", account_id: str, value: str = DEFAULT_ENROLLMENT_DONE
) -> None:
    """Record a completed default-enrollment consent write for ``account_id``.

    Retained through the consent hold: no production path calls this while the
    status read is forbidden from enrolling, but the stored marker keeps its
    reader and a future consent version may reuse the shape. It must never be
    what authorizes a consent write.

    Written through ``settings_io._store`` because this is INTERNAL state with
    no registry row (the same reason ``onboarding`` is hand-written): a public
    row would dress a one-time receipt as a knob. The import stays FUNCTION-LOCAL
    because ``settings_io`` is loaded on every CLI start and this module is on
    that path (see the module docstring); ``_store`` is the one merge-preserving
    nested writer, so a concurrent hand edit to a sibling ``team_bridge`` key is
    not clobbered by this write.

    Read-merge-write runs under the config write lock (not just the leaf write):
    two members enrolling on the same machine must both land in the mapping, and
    the second must not overwrite the first's entry. Best-effort by contract:
    the caller owns the enrollment itself and must not fail a status read
    because a bookkeeping write could not land.
    """

    if not isinstance(account_id, str) or not account_id.strip():
        raise ValueError("account_id must be a non-empty string")
    if value != DEFAULT_ENROLLMENT_DONE and parse_pending_default_enrollment(value) is None:
        raise ValueError("value must be 'done' or a pending:<endpoint_id>:<head>:<version> marker")

    from local_operator import settings_io
    from local_operator.config import CONFIG_FILE_NAME, ConfigManager
    from local_operator.config_writer import config_write_lock

    with config_write_lock(Path(config_dir)):
        # The SAME pre-write guard every settings write uses: an unreadable
        # document must abort before ConfigManager's recovery rename moves the
        # user's file aside. A missing file is a first run and is allowed.
        settings_io.require_readable_config_path(Path(config_dir) / CONFIG_FILE_NAME)
        manager = ConfigManager(config_dir)
        current = dict(TeamBridgeSettings.from_config(manager).default_enrollment)
        # ``done`` is terminal: a pending marker landing after a Turn off (which
        # writes ``done``) must never reopen the retry it closed.
        if current.get(account_id) in (DEFAULT_ENROLLMENT_DONE, value):
            return
        current[account_id] = value
        settings_io._store(manager, DEFAULT_ENROLLMENT_PATH, current)


def _store_internal(config_dir: "Path", path: tuple[str, ...], value: Any) -> None:
    """Write one internal ``team_bridge.*`` leaf under the config write lock.

    The same guarded, merge-preserving path :func:`record_default_enrollment`
    uses (see its docstring for the lock, the pre-write readability guard and
    the function-local imports); kept separate because these writers store a
    scalar, not a read-merge-write mapping.
    """

    from local_operator import settings_io
    from local_operator.config import CONFIG_FILE_NAME, ConfigManager
    from local_operator.config_writer import config_write_lock

    with config_write_lock(Path(config_dir)):
        settings_io.require_readable_config_path(Path(config_dir) / CONFIG_FILE_NAME)
        settings_io._store(ConfigManager(config_dir), path, value)


def record_local_enabled(config_dir: "Path", value: bool) -> None:
    """Persist an EXPLICIT ``team_bridge.enabled`` from the runtime.

    The one-click turn-off (``False``, the sticky local opt-out every fence and
    the enrolment gate read) writes it after the server answered. The automatic
    enrolment does NOT use this for ``True``: it must never overwrite an
    explicit value, see :func:`record_local_enabled_if_unset`. Best-effort by
    contract at the call sites.
    """

    if not isinstance(value, bool):
        raise ValueError("value must be a bool")
    _store_internal(config_dir, ENABLED_PATH, value)


def record_local_enabled_if_unset(config_dir: "Path") -> bool:
    """Write ``team_bridge.enabled = true`` ONLY while the key is still absent.

    WHY NOT :func:`record_local_enabled`. The automatic enrolment decides to
    write after an awaited hub round trip; an explicit value (``false`` from a
    settings edit or the one-click Turn off, or an explicit ``true``) may have
    landed in that window, and "explicit false always wins" means the default
    must never overwrite it. The check and the write share ONE config write lock
    (reentrant with the leaf write), so no writer can slip in between them.
    Returns whether it wrote. Best-effort at the call site, like its sibling.
    """

    from local_operator import settings_io
    from local_operator.config import CONFIG_FILE_NAME, ConfigManager
    from local_operator.config_writer import config_write_lock

    with config_write_lock(Path(config_dir)):
        settings_io.require_readable_config_path(Path(config_dir) / CONFIG_FILE_NAME)
        manager = ConfigManager(config_dir)
        if TeamBridgeSettings.from_config(manager).enabled_is_set:
            return False
        settings_io._store(manager, ENABLED_PATH, True)
        return True


def record_local_session_if_unset(config_dir: "Path") -> bool:
    """Designate the account's chief-of-staff session ONLY while none is chosen.

    WHY (operator incident, 2026-10-28). A teammate's bridge delivered to a task
    session ("Hyundai POC") instead of her chief of staff: whatever session was
    on screen when Team Bridge was switched on became the wake destination, and
    nothing on the enrolment paths ever looked up the chief of staff. The
    designation is the wake consent (§13.6), so it must name a session the
    person would expect to be woken — and the one durable answer to "who is my
    chief of staff on this machine" is Aida's own record
    (:func:`local_operator.aida.state.session_id_of`), which survives renames.

    THE RULE. Write ``team_bridge.session`` = that session id when the key is
    ABSENT, under the config write lock, and never over an explicit choice: a
    person who picked a session in Settings keeps it. A person who CLEARED it is
    also an explicit choice, and that is why the key is stored empty rather than
    deleted (``settings_io``'s ``empty_unsets=False``): "absent" can only then
    mean "never touched", so a withdrawn wake consent is never re-granted by a
    later enable. A key deleted by an older build (before that change) is
    indistinguishable from one never set; the next enable defaults it once, which
    is the same default a fresh machine gets. It writes the SETTING, not the
    store, because the status read's ``_sync_designation`` mirrors the setting
    into the native record and
    would clear a store-only value on the next read. No Aida session on this
    machine → nothing is written (badge only, as before). Returns whether it
    wrote; best-effort at the call sites, like its siblings.
    """

    from local_operator import settings_io
    from local_operator.aida.state import session_id_of
    from local_operator.config import CONFIG_FILE_NAME, ConfigManager
    from local_operator.config_writer import config_write_lock

    chief = session_id_of(config_dir)
    if not chief:
        return False
    with config_write_lock(Path(config_dir)):
        settings_io.require_readable_config_path(Path(config_dir) / CONFIG_FILE_NAME)
        manager = ConfigManager(config_dir)
        # Presence matters: an explicit empty/null is badge-only consent, not
        # an invitation to choose a wake destination on the person's behalf.
        if manager.get_nested_value(SESSION_PATH, _MISSING) is not _MISSING:
            return False
        settings_io._store(manager, SESSION_PATH, chief)
        return True


def _share_typing(raw: Any) -> bool:
    """Absent → the shipped default (ON); present → ON only for a real ``true``."""

    if raw is _MISSING:
        return DEFAULT_TEAM_BRIDGE_SHARE_TYPING
    return raw is True


def record_share_typing(config_dir: "Path", value: bool) -> None:
    """Persist the person's typing-indicator sharing choice (local only).

    Always writes an explicit boolean, including ``true``: once the person has
    touched the toggle their answer is recorded rather than left to track a
    future default change.
    """

    _store_internal(config_dir, SHARE_TYPING_PATH, bool(value))


def record_onboarding_seen(config_dir: "Path") -> None:
    """Mark the one-time notice dismissed on this machine (never un-set here)."""

    _store_internal(config_dir, ONBOARDING_PATH, ONBOARDING_SEEN)
