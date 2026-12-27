"""The push payload the machine sends, and the two keys that dedupe its emits.

Push/ack-sync S3 of ADR 0006 (``damianvtran/local-operator-mobile`` @
``b03aeb15f``, §3.2's machine-side literals and §3.4's key table, **plus the
lane's ruling of 2026-10-01 adding the third type** — the coalesced catch-up,
which the freeze had left unstated and which was settled as a VISIBLE alert
rather than the silent attention form). S3 is the
FREEZE: this module is the one place the core spells the payloads and the keys,
and ``tests/fixtures/push/`` carries the same shapes as data, so the mobile app
and the cloud build against one written contract instead of against prose.

Three decisions shape this module, and each avoids a named trap:

- **The alert text is the desktop composer's, the rest of the payload is
  this module's.** Until 2026-11-14 the alert was house constants only (the
  lane's ruling of 2026-10-01), deliberately bypassing
  ``notifications/compose.py``. The operator then asked for the push to say
  which session finished and preview what it said, "similar to the UI
  notifications", so :func:`completion_alert` now renders through that same
  composer — one formatter, and the phone says what the desktop says. The
  ``kind``, keys and every other field are still spelled here. WHETHER the
  composer is asked at all is a two-switch consent rule, below.

- **``kind`` is the STORE's vocabulary, not the composer's.** The composer's set
  lists ``retired`` and the gate kinds but NOT ``closed``, so a builder keyed to
  it would silently drop a real outcome. The store's five —
  ``complete``, ``error``, ``interrupted``, ``closed``, ``retired`` — are the same
  five the mobile client's ``types.ts`` renders, and :func:`completion_payload`
  refuses anything outside them rather than emitting a kind the app cannot show.

- **The attention form is not the completion form with a flag.** A tap on an
  attention push must not deep-link anywhere: it is a badge correction, so it
  carries no conversation handle, no completion token and no kind. What it does
  carry is the devices to exclude — and ``exclude`` is OPTIONAL, because a
  tick-detected change never knows who acknowledged ("absent means exclude
  nobody").

- **The digest is a THIRD form, and it is visible on purpose.** A coalesced
  catch-up spans conversations, so it can carry none of the completion form's
  record fields and cannot be keyed on any one record's content; it is a "look at
  the app" nudge whose body is the set's house state (no count), and the type is
  what tells the cloud to compose an ALERT from it rather than the silent
  ``content-available`` wake the attention form means. Collapsing it per COMPUTER
  (rather than per conversation) is what keeps a burst to one banner on a phone
  that already has several queued.

What this module deliberately does NOT build is the APNs/FCM envelope
(``aps``). The machine sends the ``alert`` the user reads and the ``data``
object, and stops: the cloud delivers that text verbatim (it never renders,
edits or rewords it for any type) and wraps it in the envelope its fan-out owns.
The machine also never sends a badge — ``aps.badge`` is rejected by §1.5 — and
``tests/fixtures/push/payload-forbidden-fields.json`` names it as forbidden so a later edit
cannot add it here without failing a test.

**The alert text carries conversation content only when BOTH switches allow it,
and that is a privacy decision, not a formatting one** (operator decision,
2026-11-14, PR #3990 comment 6881635039: previews ON by default, "follow the
precedent" of ChatGPT and Claude on mobile, with off switches for those who
care). The session's name and a line of the model's reply (or, for ``error``,
the provider's failure line) leave the machine only when:

1. every LIVE phone of this computer resolves ``preferences.previews`` to true
   (``push_devices.PREFERENCE_KEYS``; missing means true). It is "every", not
   "any", because the cloud fans a completion out to all of the computer's
   devices and has no per-device ``exclude`` for that form (§3.2): one phone
   that turned previews off can only be honoured by a generic banner for all.
   The push worker resolves this and passes ``previews``; and
2. the desktop's ``display.notification_session_name`` is on — the composer
   reads it on every call and fails CLOSED when it cannot.

Either switch off: ``APP_NAME`` over the house sentence, byte for byte the
pre-2026-11-14 generic banner minus the count line, and no name, snippet or
error text anywhere in the emit. When allowed, the text transits Radient's
cloud (agent-server ``session_push_emits`` keeps the alert for 14 days) and
Apple's or Google's push service, so it is credential-scrubbed
(``redaction_shapes.scrub_secrets``), stripped of bidi/zero-width spoofing
characters and clamped to the cloud's 1–200 code-point bound
(:data:`ALERT_TEXT_MAX_CHARS`) first. The digest stays generic: it spans
conversations, so it names none.

The keys are frozen here too, and they are deliberately different in kind
(§3.4). A **completion** emit is keyed on the record's CONTENT, so a heal mints a
different key and idempotency cannot swallow the correction; an **attention** emit
is keyed on the machine's monotone emit sequence, because an acknowledgement is
not a heal and there is nothing to correct. A **digest** is keyed on the id the
machine minted for it WHEN THE WINDOW CLOSED, because a set has no content to
re-derive from and a key minted at retry time would give one batch a new identity
per attempt — the cloud could not dedupe a delivery whose ``202`` was lost. All
three ride one ``Idempotency-Key`` header on one route.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

#: The credential report block's row key (ADR §3.2 #2), IMPORTED from the module
#: that owns the block rather than spelled a second time here — one wire key, one
#: home (review round 1, M3). S4c's ``push_credentials`` mints the rows and names
#: this key; :func:`emit_body` only attaches the finished block to a payload, so
#: naming the block's key is the one thing this module should not do for itself.
#:
#: Re-exported deliberately: a caller building an emit body should not have to
#: reach into the block's producer to name the block's key, and this module's tests
#: assert the imported value against the filed fixtures' literal.
from local_operator.i18n.keys import wire_push_alert as _k
from local_operator.i18n.text import tr
from local_operator.mobile.push_credentials import REPORT_DEVICES_FIELD
from local_operator.notifications.catalog_view import PUSH_STEM_RE
from local_operator.notifications.sound import (
    DEFAULT_SOUND_ID,
    SYSTEM_SOUND_ID,
    builtin,
    configured,
)
from local_operator.tui import notify as _notify
from local_operator.tui.notify import (
    APP_NAME,
    BODIES,
    digest_subtitle,
    sanitize_text,
    scrub_banner_text,
)

# ``BODY_COMPLETE`` is read as ``_notify.BODY_COMPLETE`` at call time, not
# imported by value: ``tui.notify._reload_copy`` rebinds it on a live language
# switch, and a by-value import would keep the import-time language on the
# unknown-kind fallback path (``BODIES`` itself is updated in place).

#: Resolves per call (the active locale is read on every call), so a push composed
#: after a language change speaks the new language with no refresh registration.
_t = tr("wire.push_alert")

#: The alert object: the user-visible text the machine composes and the cloud
#: delivers verbatim. Its two keys are named here because the deny list is
#: scanned by key name and ``title``/``body`` are forbidden as PAYLOAD fields —
#: this object is the one place they may appear, holding what
#: :func:`completion_alert` / :func:`digest_alert` compose and nothing else.
ALERT_FIELD = "alert"
ALERT_TITLE_FIELD = "title"
ALERT_BODY_FIELD = "body"

#: The payload version every emit body carries (ADR §3.2). It is a wire field
#: rather than a constant on the client because the cloud's contract is
#: ``extra="forbid"``: a reader that does not know ``v`` must refuse the body
#: rather than guess at its shape.
PAYLOAD_VERSION = 1

#: The two emit types. ``type`` exists so a tap can tell a completion (deep-link
#: to the conversation) from an attention push (correct the badge, go nowhere)
#: and from a digest (a whole burst, so it names no conversation either — but it
#: is a VISIBLE alert, which is what its own type carries).
TYPE_COMPLETION = "completion"
TYPE_ATTENTION = "attention"
TYPE_DIGEST = "digest"

#: The kinds a completion emit may carry: the store's five outcomes plus the
#: three high-priority Needs-you kinds (``approval``, ``ask``, ``urgent``).
PUSH_KINDS = (
    "complete",
    "error",
    "interrupted",
    "closed",
    "retired",
    "approval",
    "ask",
    "urgent",
)

#: Optional urgency tier on visible single-conversation emits (``completion``).
#: OMITTED on baseline completions so default payloads stay byte-identical for
#: older servers and contract pins; set to :data:`URGENCY_HIGH` for Needs-you
#: pushes (blocking gates, asks, urgent agent notices, errors).
URGENCY_FIELD = "urgency"
URGENCY_HIGH = "high"
URGENCY_NORMAL = "normal"
URGENCY_VALUES = (URGENCY_NORMAL, URGENCY_HIGH)

#: Notification kinds emitted via :func:`notification_payload`.
NOTIFICATION_PUSH_KINDS = ("approval", "ask", "urgent")

#: The one machine→cloud emit route (ADR §3.2 #2 — there is no second
#: spelling, and the ``devices`` report block rides this body rather than a call
#: of its own). ``{tunnel_id}`` is the connector's tunnel identity.
EMIT_ROUTE = "/v1/tunnels/{tunnel_id}/push/events"

#: The header carrying :func:`completion_emit_key` / :func:`attention_emit_key`
#: on that route. Named here so the emitter and its tests cannot diverge on the
#: casing of a header the cloud dedupes by.
IDEMPOTENCY_HEADER = "Idempotency-Key"

#: The sound the phone plays with a VISIBLE push (notification-sounds design
#: §3.6, ADR 0006 amendment): a built-in id, :data:`SOUND_DEFAULT` or
#: :data:`SOUND_NONE`. The cloud MAPS it (iOS ``aps.sound = "<id with - → _>.wav"``,
#: the bundled file name, since Android ``res/raw`` names allow no hyphen;
#: ``android.channel_id = "sound.<id>"``) and never composes from it, so P2
#: holds. ADR 0006 (amendment 2026-11-04) adds the optional
#: :data:`SOUND_CUSTOM_FIELD` beside it and a per-device ``sound_custom_ready``
#: in the report block (``push_credentials.with_sound_readiness``); both are
#: sent from notification-sounds C5, when a custom sound is selected.
#: It rides completion and digest only: the attention form is a silent
#: wake, so a sound on it would have nothing to accompany (design §6 C3:
#: "``sound`` absent on attention, which is silent by definition").
SOUND_FIELD = "sound"
#: The computer's CUSTOM sound, by content: ``"c_" + sha256(stored_wav)[:16]``
#: (``catalog_view.push_stem``). Optional, on completion and digest only, and
#: present only when sound is on and a custom sound is selected; ``sound`` still
#: carries the ``soft-pulse`` fallback beside it, which is what the cloud maps for
#: every device whose ``sound_custom_ready`` is not true (ADR 0006 §3.2's
#: ``sound_custom`` row). The name is a hash, never the user's sound name, so P2
#: holds; the underscore makes it the phone's file stem (``c_<sha16>.wav``).
SOUND_CUSTOM_FIELD = "sound_custom"
#: The computer's ``system`` choice: "play the platform's own sound", which on
#: the phone is the OS default notification sound.
SOUND_DEFAULT = "default"
#: Sounds turned off on the computer: the phone posts the banner silently.
SOUND_NONE = "none"

#: The prefix that keeps the two key spaces disjoint by SHAPE. A completion key
#: is 64 lowercase hex characters, so ``attention-<n>`` can never be mistaken for
#: one however the counters move (the S6 exit criterion: the attention key never
#: collides with a completion key).
ATTENTION_KEY_PREFIX = "attention-"

#: Prefix for ``notifications.db`` idempotency keys, keeping them disjoint from
#: completion and digest recipes before SHA-256 hashing.
NOTIFICATION_KEY_PREFIX = "lo-push-v1:notification:"

#: Prefix for the push-on-raise key of one queued ask (``asks/``), disjoint from
#: every other recipe the same way :data:`NOTIFICATION_KEY_PREFIX` is.
ASK_KEY_PREFIX = "lo-push-v1:ask:"

#: The ``completion_token`` an ask-raise emit carries: ``ask:<ask_id>``. The
#: token is the one opaque string the completion wire shape already has for "what
#: this push is about", and ``notif:<item_id>:r<revision>`` set the precedent for
#: a non-completion subject riding it. A NEW payload field was the alternative and
#: is not available: the cloud validates the body with ``extra="forbid"``, so a
#: field it does not know is a refused emit. An app that predates this prefix
#: treats the token as opaque and opens the conversation, which is the correct
#: fallback; a newer app reads the prefix and opens that ask.
ASK_TOKEN_PREFIX = "ask:"


def completion_emit_key(completion_token: str, anchor_id: str, kind: str) -> str:
    """§3.4's completion key: ``sha256(completion_token ‖ anchor_id ‖ kind)``.

    ``‖`` is read as plain CONCATENATION — the three parts in that order, no
    separator and no salt — which is what the recipe notation means. The reading
    is recorded with worked digests in
    ``tests/fixtures/push/emit-idempotency-keys.json``, because the cloud must
    derive byte-identical keys and a separator invented on one side is the one
    way this contract can split without either side noticing.

    The key is the record's CONTENT, which is exactly what the store's supersede
    rewrites, so a heal (``interrupted`` corrected to ``complete``) mints a
    DIFFERENT key: the correction is a new delivery, and idempotency cannot
    swallow it (§3.4, §3.3). That is also why the anchor is part of the recipe —
    a token alone would key two different outcomes of one turn alike.
    """
    recipe = f"{completion_token}{anchor_id}{kind}"
    return hashlib.sha256(recipe.encode("utf-8")).hexdigest()


#: The literal the digest key recipe starts with (ADR §3.4 as ruled
#: 2026-10-01): ``sha256("digest" ‖ emit_id ‖ computer)``. Spelled once, here,
#: because the cloud must derive a byte-identical key and a second spelling
#: is how the two sides split without noticing.
DIGEST_KEY_LITERAL = "digest"


def digest_emit_key(emit_id: str, computer: str) -> str:
    """A digest emit's key: ``sha256("digest" ‖ emit_id ‖ computer)``.

    ``‖`` is concatenation again — the literal, then the id the machine minted
    when the coalescing window closed, then the computer handle, with no
    separator and no salt — and the reading is recorded with a worked digest in
    ``tests/fixtures/push/emit-idempotency-keys.json`` so both sides derive it the same
    way.

    THE ID IS THE IDENTITY, which is why the recipe uses it rather than the
    ``count`` or the member set: a set has no stable content to re-derive from
    (the members are resolved when the batch is accepted, and the count moves
    with every other conversation on the machine), while an id minted once at
    window-close is exactly what makes a retry the same emit. Minting at retry
    time instead would hand one batch a new key per attempt — the defect review
    round 1 found.
    """
    recipe = f"{DIGEST_KEY_LITERAL}{emit_id}{computer}"
    return hashlib.sha256(recipe.encode("utf-8")).hexdigest()


def attention_emit_key(sequence: int) -> str:
    """§3.4's attention key: the machine's monotone emit SEQUENCE, not a digest.

    An acknowledgement is not a heal, so there is nothing to correct and nothing
    to key on beyond "this emit, once": the sequence is the machine's own counter,
    persisted with the cursor that produced it, and the cloud dedupes on it. The
    prefix is what makes the two key spaces disjoint by shape — see
    :data:`ATTENTION_KEY_PREFIX`.
    """
    return f"{ATTENTION_KEY_PREFIX}{sequence}"


def notification_emit_key(item_id: str, revision: int) -> str:
    """Idempotency key for one ``notifications.db`` item revision.

    ``sha256("lo-push-v1:notification:<item_id>:<revision>")`` — 64 lowercase
    hex characters, disjoint from completion and digest recipes and within the
    cloud's 128-char ``Idempotency-Key`` grammar.
    """
    recipe = f"{NOTIFICATION_KEY_PREFIX}{item_id}:{int(revision)}"
    return hashlib.sha256(recipe.encode("utf-8")).hexdigest()


def ask_emit_key(session_id: str, ask_id: str) -> str:
    """Idempotency key for the push-on-raise of one queued ask.

    ``sha256("lo-push-v1:ask:<session_id>:<ask_id>")``, 64 lowercase hex
    characters. Keyed on the ask's identity and nothing else, so a restart that
    re-derives the emit wears the same key and the cloud turns the replay into a
    duplicate ``202``. The session id is part of the recipe because ask ids are
    minted per session (``asks.store.new_ask_id``) and two sessions can hold the
    same id.
    """
    recipe = f"{ASK_KEY_PREFIX}{session_id}:{ask_id}"
    return hashlib.sha256(recipe.encode("utf-8")).hexdigest()


def count_phrase(count: int) -> str:
    """The count term: ``1 conversation needs you`` / ``5 conversations need you``.

    No longer printed in the push alert since 2026-11-14 (operator request: the
    banner now names the session and previews the turn); kept, translated and
    tested for any surface that wants the sentence.

    THE NOUN MATCHES WHAT THE COUNT IS. ``count`` is the machine's unread
    CONVERSATION count at composition time (§3.2's field table), the same number
    S1's badge is built from, so the sentence says "conversations" and never
    "updates" — a word that would invite a reader to guess at what changed.

    The singular is a plural FORM of one keyed message (``wire.push_alert``)
    rather than left to the template: a count of one is the COMMON case for a
    completion push, and "1 conversations need you" is prose no surface should
    ship. The lane's ruling fixes the noun and the count; the catalogue carries
    the one shape of it that reads correctly at both ends, in the language the
    computer is set to (the cloud relays the string; it never composes it).
    """
    # ``total`` selects the plural form and ``count`` is PRINTED as a plain digit
    # string: an ICU number slot would group "9,999" where this phrase has always
    # printed raw digits (the split ``tui.chrome.banners.digest_title`` records).
    return _t(_k.attention_count(total=count, count=str(count)))


def wire_count(count: int | None) -> int:
    """The ``count`` field's value for a count the machine may not know.

    ``None`` is the listing's DEGRADED read (``SessionTable.unread_snapshot``
    with no ``count``): the machine could not read its unread number. The wire
    field still has to be a non-negative integer — agent-server refuses an emit
    without one (``internal/sessionpush/wire.go``, ``non_negative_int``) — and no
    client reads it as a fact: the app takes its badge from the daemon (ADR
    §1.5) and its payload parser reads only ``conversation``/``computer``
    (local-operator-mobile ``src/notifications/payload.ts``). So an unknown count
    travels as ``0``. The banner TEXT never carries a count at all (operator,
    2026-11-14: a descriptive banner, no "N conversations need you" line), so
    this field is the only place the number travels.
    """
    return 0 if count is None else count


#: The cloud's bound on each alert string, in Unicode code points: agent-server
#: ``internal/sessionpush/wire.go`` ``validateAlert`` refuses a title or body
#: whose ``len([]rune(v))`` is outside 1–200, and a refused emit is a push that
#: never arrives. Python's ``len(str)`` counts the same unit, so the clamp below
#: measures exactly what the cloud measures.
ALERT_TEXT_MAX_CHARS = 200

#: What a clamped alert string ends with: one code point, so the budget it
#: costs is known exactly.
_ELLIPSIS = "\u2026"


def _bounded_alert_text(text: str, fallback: str) -> str:
    """``text`` made safe to leave the machine and fit the cloud's 1–200 rule.

    SCRUBBED FIRST (security review r1, S-2): this text is copied to Radient's
    cloud for 14 days and through APNs/FCM, so a reply that quotes an API key or
    a ``Bearer`` header must not carry it verbatim. ``scrub_secrets`` is the
    repo's central credential-shape pass; it runs before the empty-check and the
    clamp so a fully redacted string still falls back and THIS clamp can never
    cut a value open. The fallback (house text) is scrubbed too, for
    uniformity — it is a catalogue string today.

    A SECOND LAYER, not the first: compose clamps the title (80) and snippet
    (120) itself, and a credential straddling that cut loses the length its
    shape needs, so scrubbing here alone leaked prefixes (security review r2,
    S-6). Compose therefore scrubs its session-derived text BEFORE its own
    clamp (``notifications.compose._scrubbed``); this pass stays for text that
    reaches the push some other way, and so that a change to compose cannot
    silently drop the only scrub on text leaving the machine.

    NEVER EMPTY: an empty (or whitespace-only) string is replaced by
    ``fallback``, the house sentence, because the cloud refuses an empty alert
    string outright and a refused emit is a banner that silently never shows.

    CUT ON A GRAPHEME BOUNDARY, via :func:`rich.cells.split_graphemes` (the
    splitter ``cli._clamp_reason_cell`` already uses): a code-point cut can split
    a family emoji or a letter from its combining accent, which renders as a
    replacement box on a lock screen. The prefix also never ends on a zero-width
    joiner, for the same reason. Today compose's own budgets (80-char title,
    120-char snippet) keep its output well inside 200, so this is the guard
    against a future budget change rather than a path the common case takes.
    """
    from rich.cells import split_graphemes

    def _clean(value: str) -> str:
        # Re-sanitised even though compose already did it: this text now leaves
        # the machine, and control characters are never wanted on a lock screen.
        # ``scrub_banner_text`` strips the invisible format characters BEFORE it
        # scrubs (security review r3, S-8: the reverse order rejoined a token the
        # scrubber had only seen in pieces), and both run before
        # ``sanitize_text`` so it collapses any whitespace the removal leaves.
        value = scrub_banner_text(value)
        return sanitize_text(value, len(value))

    cleaned = _clean(text)
    if not cleaned:
        cleaned = _clean(fallback) or APP_NAME
    if len(cleaned) <= ALERT_TEXT_MAX_CHARS:
        return cleaned
    budget = ALERT_TEXT_MAX_CHARS - len(_ELLIPSIS)
    spans, _cells = split_graphemes(cleaned)
    cut = ""
    for _start, end, _width in spans:
        if end > budget:
            break
        cut = cleaned[:end]
    while cut.endswith("\u200d"):
        cut = cut[:-1]
    cut = cut.rstrip()
    return f"{cut}{_ELLIPSIS}" if cut else _ELLIPSIS


def _names_allowed() -> bool:
    """Read ``display.notification_session_name``, failing closed on any error."""
    try:
        return _notify.session_names_in_notifications()
    except Exception:  # noqa: BLE001 — fail closed so private text never leaks
        return False


def _private_body(kind: str) -> str:
    """Privacy-safe house body when previews or session names are disabled."""
    if kind == "urgent":
        return _t(_k.body_urgent_private())
    return BODIES.get(kind, _notify.BODY_COMPLETE)


def _clean_detail(detail: str) -> str:
    cleaned = scrub_banner_text(detail)
    return sanitize_text(cleaned, len(cleaned))


def _needs_you_body(kind: str, detail: str) -> str:
    """Distinct previews-ON lock-screen body for high-priority Needs-you pushes.

    Scrubs and deduplicates leading prefixes (e.g. if ``detail`` already begins
    with ``Error:`` or ``Urgent:``) so the body never reads ``Error: Error: …``.
    """
    cleaned = _clean_detail(detail)
    empty_builders = {
        "approval": _k.body_approval_empty,
        "ask": _k.body_ask_empty,
        "urgent": _k.body_urgent_empty,
        "error": _k.body_error_empty,
    }
    detail_builders = {
        "approval": _k.body_approval_detail,
        "ask": _k.body_ask_detail,
        "urgent": _k.body_urgent_detail,
        "error": _k.body_error_detail,
    }
    if not cleaned:
        empty_fn = empty_builders.get(kind)
        return _t(empty_fn()) if empty_fn is not None else _private_body(kind)
    detail_fn = detail_builders.get(kind)
    if detail_fn is None:
        return cleaned
    prefix = _t(detail_fn(detail="")).strip()
    lowered = cleaned.lower()
    if prefix and lowered.startswith(prefix.lower()):
        return cleaned
    stem = prefix.rstrip(":：").strip().lower()
    if stem and lowered.startswith(stem):
        tail = cleaned[len(stem) :].lstrip()
        if tail and tail[0] in (":", "：", "-", "—", "–"):
            return cleaned
    return _t(detail_fn(detail=cleaned))


def completion_alert(
    kind: str,
    *,
    session_dir: Path | None = None,
    previews: bool = False,
    detail: str = "",
    session_name: str = "",
    allow_transcript_snippet: bool = True,
) -> dict[str, str]:
    """The alert for one single-conversation push: session name over preview or urgent detail.

    WHY THIS CHANGED (operator, 2026-11-14): "the notification should be more
    descriptive" — "It should say which session completed, with a preview of the
    completed information similar to the UI notifications". Needs-you kinds
    (``approval``, ``ask``, ``urgent``, ``error``) carry distinct actionable
    phrasing when both privacy switches allow previews, while baseline
    ``complete`` keeps its calm summary with no urgent prefix.

    CONTENT LEAVES THE MACHINE ONLY WITH BOTH CONSENTS (module docstring;
    operator decision 2026-11-14). ``previews`` is the phones' half: the push
    worker passes ``True`` only when every live device resolves
    ``preferences.previews`` to true. It DEFAULTS FALSE so a caller that forgets
    it sends the generic banner rather than a name. With ``previews`` false (or
    ``display.notification_session_name`` off) the alert is ``APP_NAME`` over
    the privacy-safe house sentence, with no name, snippet, detail or failure
    text anywhere in the emit.
    """
    house_body = _private_body(kind)
    if not previews:
        return {
            ALERT_TITLE_FIELD: _bounded_alert_text(APP_NAME, APP_NAME),
            ALERT_BODY_FIELD: _bounded_alert_text(house_body, house_body),
        }
    if kind in ("approval", "ask", "urgent", "error"):
        if not _names_allowed():
            return {
                ALERT_TITLE_FIELD: _bounded_alert_text(APP_NAME, APP_NAME),
                ALERT_BODY_FIELD: _bounded_alert_text(house_body, house_body),
            }
        try:
            from local_operator import notifications

            compose_kind = "ask" if kind == "urgent" else kind
            composed = notifications.compose(
                compose_kind,  # type: ignore[arg-type]
                session_dir=session_dir,
                session_name=session_name,
            )
            title = composed.title if composed.title_is_session_name else APP_NAME
            detail_text = detail
            if not detail_text and kind == "error" and composed.body_is_failure:
                detail_text = composed.body
            elif (
                allow_transcript_snippet
                and not detail_text
                and kind == "ask"
                and session_dir is not None
            ):
                # A turn ending on a non-blocking ask (needs_user=True) can
                # carry its assistant question snippet when previews are on.
                # Parked ``notifications.db`` gates pass
                # ``allow_transcript_snippet=False`` so an intentionally
                # redacted secret prompt (``detail=""``) never leaks unrelated
                # assistant prose from ``transcript.jsonl``.
                snippet_composed = notifications.compose(
                    "complete", session_dir=session_dir, session_name=session_name
                )
                if snippet_composed.body_is_snippet:
                    detail_text = snippet_composed.body
            body = _needs_you_body(kind, detail_text)
        except (
            Exception
        ):  # noqa: BLE001 — compose promises not to raise; a push still must not fail
            title, body = APP_NAME, house_body
        return {
            ALERT_TITLE_FIELD: _bounded_alert_text(title, APP_NAME),
            ALERT_BODY_FIELD: _bounded_alert_text(body, house_body),
        }
    try:
        # Through the PACKAGE, as ``notification_payload`` does, so a test or a
        # wrapper that patches ``notifications.compose`` patches this path too.
        from local_operator import notifications

        composed = notifications.compose(
            kind,  # type: ignore[arg-type]
            session_dir=session_dir,
            session_name=session_name,
        )
        title, body = composed.title, composed.body
    except Exception:  # noqa: BLE001 — compose promises not to raise; a push still must not fail
        title, body = APP_NAME, house_body
    return {
        ALERT_TITLE_FIELD: _bounded_alert_text(title, APP_NAME),
        ALERT_BODY_FIELD: _bounded_alert_text(body, house_body),
    }


def digest_alert(kinds: Sequence[str]) -> dict[str, str]:
    """The alert for a coalesced catch-up: the product name over the SET's state.

    GENERIC ON PURPOSE. A digest stands for several conversations, so no one
    session's name or snippet can title it, and compose has no multi-conversation
    form to reuse (the TUI's digest banner prints a count and points at a
    terminal key binding, neither of which belongs on a phone). So the body is the
    house's set vocabulary, :func:`digest_subtitle`: a uniform set's real state
    ("Complete", "Needs attention"), "Mixed outcomes" for a mixed one — never a
    fixed "Task complete", which would announce a batch of failures as done (the
    TUI's design round 2, D8).

    The "N conversations need you" phrase was dropped here too (operator,
    2026-11-14) — ``count`` still rides the payload. A batch whose kinds could not
    be read makes no claim about outcomes; it gets
    ``BACKGROUND_FALLBACK_TITLE`` ("A session finished"), which is true of any
    digest, since a digest only exists because sessions finished.
    """
    fallback = _notify.BACKGROUND_FALLBACK_TITLE
    state = digest_subtitle(kinds)
    return {
        ALERT_TITLE_FIELD: APP_NAME,
        ALERT_BODY_FIELD: _bounded_alert_text(state, fallback),
    }


def push_sound(values: Mapping[str, Any] | None) -> str:
    """The ``data.sound`` value for the computer's sound settings ``values``.

    ``values`` is the ``config.yml`` values mapping (``read_config_values``);
    ``None`` (no file yet) means every default, so the phone plays Soft pulse.

    Read from the SETTINGS rather than from ``sound.resolve()``'s plan on purpose.
    The plan answers "what does THIS machine play", and two of its silent
    reasons are not the user's phone preference: ``LOCAL_OPERATOR_NO_SOUND`` is a
    rig/CI mute for local speakers, and volume 0 is the computer's slider, which
    design §3.6 says does not apply on the phone (the phone plays at its own
    notification volume). Only ``enabled: false`` turns the phone silent.

    Any id that is not a built-in — a custom sound (C2), or a hand-edited typo —
    sends :data:`~local_operator.notifications.sound.DEFAULT_SOUND_ID`: a phone
    may not hold a custom file (:data:`SOUND_CUSTOM_FIELD` names it for a
    device that does), and it has no file to play for any other
    name. ``data.sound`` is the value every not-ready device plays.
    ``system`` maps to :data:`SOUND_DEFAULT`.
    """
    # ``configured`` is the computer's own reader of the three keys (the one
    # ``resolve`` and ``lop sound`` use), so the phone and the computer can never
    # disagree about whether sound is on or which id is stored.
    stored = configured(values or {})
    if not stored.enabled:
        return SOUND_NONE
    if stored.sound_id == SYSTEM_SOUND_ID:
        return SOUND_DEFAULT
    if builtin(stored.sound_id) is not None:
        return stored.sound_id
    return DEFAULT_SOUND_ID


def _checked_sound(sound: str) -> str:
    """``sound`` if the phone can play it, else ``ValueError``.

    Validated for the reason ``kind`` is: the cloud maps the value straight to a
    bundled file and a channel id, so an unknown one is a push the phone has no
    sound (or, on Android, no channel) for.
    """
    if sound in (SOUND_DEFAULT, SOUND_NONE) or builtin(sound) is not None:
        return sound
    raise ValueError(f"unknown push sound: {sound!r}")


def _checked_sound_custom(sound_custom: str, sound: str) -> str:
    """``sound_custom`` if it is the frozen ``c_<sha16>`` form, else ``ValueError``.

    Refused beside ``sound == "none"`` as well: a custom name is only meaningful
    when sound is on, and a body carrying both would ask the cloud to play a file
    for a banner the user silenced.
    """
    if not isinstance(sound_custom, str) or PUSH_STEM_RE.fullmatch(sound_custom) is None:
        raise ValueError(f"unknown custom push sound: {sound_custom!r}")
    if sound == SOUND_NONE:
        raise ValueError("a custom push sound cannot ride a silenced banner")
    return sound_custom


def completion_payload(
    *,
    computer: str,
    conversation: str,
    completion_token: str,
    kind: str,
    emit_id: str,
    count: int | None,
    sound: str,
    sound_custom: str | None = None,
    session_dir: Path | None = None,
    previews: bool = False,
    urgency: str | None = None,
    detail: str = "",
    session_name: str = "",
    allow_transcript_snippet: bool = True,
) -> dict[str, Any]:
    """One completion emit's payload — the ``data`` object of ADR §3.2 #2.

    ``computer`` and ``conversation`` are the machine's OPAQUE handles (a
    per-account computer handle and the per-machine conversation handle S2
    mints), never an account id and never a session id: the handle is what makes
    the push's collapse key per conversation without naming the conversation to
    the cloud. ``count`` is the machine's unread count at composition time, the
    one aggregate the ADR discloses on purpose.

    ``kind`` is validated against :data:`PUSH_KINDS`. ``urgency`` is optional
    and OMITTED on baseline completions so default payloads stay byte-identical
    for contract pins; Needs-you pushes set ``urgency="high"``.

    ``sound`` is :func:`push_sound`'s answer, required rather than defaulted so a
    caller cannot forget the user's setting and silently send Soft pulse.
    ``sound_custom`` (:data:`SOUND_CUSTOM_FIELD`) is OMITTED when ``None`` — the
    repo's absence rule, so a built-in selection's body is byte-for-byte the
    pre-C5 shape.

    ``session_dir`` is the conversation's directory, read by
    :func:`completion_alert` for the session's name and a preview of the turn
    when ``previews`` (every live phone allows previews) is true and the
    desktop's notification privacy switch is on. Neither is ever a payload
    field. ``previews`` defaults False — the generic banner — so a caller has to
    claim the phones' consent explicitly.
    """
    if kind not in PUSH_KINDS:
        raise ValueError(f"unknown completion kind: {kind!r}")
    if urgency is not None and urgency not in URGENCY_VALUES:
        raise ValueError(f"unknown push urgency: {urgency!r}")
    sound = _checked_sound(sound)
    payload: dict[str, Any] = {
        "v": PAYLOAD_VERSION,
        "type": TYPE_COMPLETION,
        "computer": computer,
        "conversation": conversation,
        "completion_token": completion_token,
        "kind": kind,
        "emit_id": emit_id,
        "count": wire_count(count),
        ALERT_FIELD: completion_alert(
            kind,
            session_dir=session_dir,
            previews=previews,
            detail=detail,
            session_name=session_name,
            allow_transcript_snippet=allow_transcript_snippet,
        ),
        SOUND_FIELD: sound,
    }
    if urgency is not None:
        payload[URGENCY_FIELD] = urgency
    if sound_custom is not None:
        payload[SOUND_CUSTOM_FIELD] = _checked_sound_custom(sound_custom, sound)
    return payload


def notification_payload(
    *,
    computer: str,
    conversation: str,
    item_id: str,
    revision: int,
    kind: str,
    emit_id: str,
    count: int | None,
    sound: str,
    sound_custom: str | None = None,
    session_dir: Path | None = None,
    session_name: str = "",
    detail: str = "",
    previews: bool = False,
) -> dict[str, Any]:
    """High-priority Needs-you push payload for a ``notifications.db`` item.

    Reuses the ``completion`` wire shape with ``completion_token =
    "notif:<item_id>:r<revision>"``, ``urgency = "high"``, and
    ``kind in ("approval", "ask", "urgent")`` so taps deep-link to the owning
    conversation while APNs/FCM deliver it on the high-priority channel.
    """
    if kind not in NOTIFICATION_PUSH_KINDS:
        raise ValueError(f"unknown notification push kind: {kind!r}")
    return completion_payload(
        computer=computer,
        conversation=conversation,
        completion_token=f"notif:{item_id}:r{int(revision)}",
        kind=kind,
        emit_id=emit_id,
        count=count,
        sound=sound,
        sound_custom=sound_custom,
        session_dir=session_dir,
        session_name=session_name,
        detail=detail,
        previews=previews,
        urgency=URGENCY_HIGH,
        # Parked gates clear ``detail`` intentionally for secret prompts; never
        # fall back to assistant prose from ``transcript.jsonl`` on this path.
        allow_transcript_snippet=False,
    )


def ask_payload(
    *,
    computer: str,
    conversation: str,
    ask_id: str,
    emit_id: str,
    count: int | None,
    sound: str,
    sound_custom: str | None = None,
    session_dir: Path | None = None,
    session_name: str = "",
    detail: str = "",
    previews: bool = False,
) -> dict[str, Any]:
    """The push for one ask the moment it is raised (not at the end of the run).

    The ``completion`` wire shape with ``kind="ask"``, ``urgency="high"`` and
    ``completion_token = "ask:<ask_id>"`` (see :data:`ASK_TOKEN_PREFIX`), so it
    adds no field the cloud does not already accept. ``detail`` is the first
    question's text; the alert shows it only under the same two consents every
    other previewed alert needs, and the caller passes ``""`` for a secret
    question so a lock screen never names the credential being asked for.
    """
    return completion_payload(
        computer=computer,
        conversation=conversation,
        completion_token=f"{ASK_TOKEN_PREFIX}{ask_id}",
        kind="ask",
        emit_id=emit_id,
        count=count,
        sound=sound,
        sound_custom=sound_custom,
        session_dir=session_dir,
        session_name=session_name,
        detail=detail,
        previews=previews,
        urgency=URGENCY_HIGH,
        # The detail IS the question; never fall back to assistant prose from
        # ``transcript.jsonl`` when it is empty (a redacted secret prompt).
        allow_transcript_snippet=False,
    )


def location_emit_key(session_id: str, request_id: str) -> str:
    """Idempotency key for one location-request push emit (sibling of ask_emit_key)."""
    recipe = f"lo-push-v1:location:{session_id}:{request_id}"
    return hashlib.sha256(recipe.encode("utf-8")).hexdigest()


def location_request_payload(
    *,
    session_id: str,
    request_id: str,
    computer: str = "",
    conversation: str = "",
    emit_id: str = "",
    sound: str = "default",
) -> dict[str, Any]:
    """Generic background nudge for a pending location request.

    Carries ONLY opaque ids and static copy: never query text, place names,
    coordinates, or transcripts. Tap opens the session screen and re-pulls state
    (``location_prompt`` in ``FrontendSessionState``), never silent background GPS.
    Kept outside ``PUSH_KINDS`` so the completion-kind contract fixture is unchanged.
    """
    alert = {
        "title": "Location requested",
        "body": "Approve sharing your location for your Local Operator session",
    }
    payload: dict[str, Any] = {
        "v": PAYLOAD_VERSION,
        "type": TYPE_COMPLETION,
        "kind": "location_request",
        "session_id": str(session_id),
        "request_id": str(request_id),
        "completion_token": f"location:{request_id}",
        "emit_id": emit_id or location_emit_key(session_id, request_id),
        "title": alert["title"],
        "body": alert["body"],
        ALERT_FIELD: alert,
        SOUND_FIELD: _checked_sound(sound),
    }
    if computer:
        payload["computer"] = computer
    if conversation:
        payload["conversation"] = conversation
    return payload


def attention_payload(
    *,
    computer: str,
    count: int | None,
    emit_id: str,
    exclude: Sequence[str] | None = None,
) -> dict[str, Any]:
    """One attention emit's payload — the badge correction of ADR §3.2.

    No ``conversation``, no ``completion_token`` and no ``kind``: the type exists
    precisely so a tap goes nowhere, and a field the app must not read is a field
    that should not be sent. No ``sound`` either: the form is a silent wake with
    no banner for a sound to ride (design §6 C3).

    ``exclude`` is the devices that must NOT be woken by this correction — the
    device that just acknowledged, on the nudge path — and it is OMITTED when the
    caller does not know ("absent means exclude nobody"), rather than sent empty:
    the repo's absence rule, so the cloud reads one spelling of "no exclusions"
    and not two.
    """
    payload: dict[str, Any] = {
        "v": PAYLOAD_VERSION,
        "type": TYPE_ATTENTION,
        "computer": computer,
        "count": wire_count(count),
        "emit_id": emit_id,
    }
    if exclude is not None:
        payload["exclude"] = list(exclude)
    return payload


def digest_payload(
    *,
    computer: str,
    count: int | None,
    emit_id: str,
    kinds: Sequence[str],
    sound: str,
    exclude: Sequence[str] | None = None,
    sound_custom: str | None = None,
) -> dict[str, Any]:
    """One digest emit's payload — the coalesced catch-up of ADR §2.1's burst rule.

    The same field set as the attention form, and that is not a coincidence: both
    stand for a set rather than for a record, so both carry the machine's count
    and nothing a tap could deep-link to. What differs is the TYPE, and it is
    load-bearing — §3.2 fixes the attention form's envelope as a silent,
    best-effort wake, so a burst that rode it would arrive with no banner at all.
    ``type: "digest"`` is what tells the cloud to compose an alert: a house
    state for the set, never a name, a snippet or an error line.

    ``exclude`` is permitted here with the attention form's meaning and is NEVER
    REQUIRED (§3.2 at ``5da35710``): the required case belongs to the attention
    emit alone, because what makes it required is an ACK, and the nudge an ack
    produces emits the per-conversation correction, never a catch-up digest. A
    digest that happens to follow an ack in time is not the same thing as one
    triggered by it. So this builder treats the field as optional in both
    directions — the tick-detected path has no device to exclude and omits it,
    which is the one spelling of "exclude nobody".

    ``sound`` is :func:`push_sound`'s answer, as on the completion form: the
    digest is the other VISIBLE type, so its banner plays the user's sound, and
    ``sound_custom`` rides it on the same terms.
    """
    payload: dict[str, Any] = {
        "v": PAYLOAD_VERSION,
        "type": TYPE_DIGEST,
        "computer": computer,
        "count": wire_count(count),
        "emit_id": emit_id,
        ALERT_FIELD: digest_alert(kinds),
        SOUND_FIELD: _checked_sound(sound),
    }
    if sound_custom is not None:
        payload[SOUND_CUSTOM_FIELD] = _checked_sound_custom(sound_custom, payload[SOUND_FIELD])
    if exclude is not None:
        payload["exclude"] = list(exclude)
    return payload


def emit_body(payload: Mapping[str, Any], devices: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The §3.2 emit body: one payload plus the credential report block.

    The block is NEW on a call that already exists — the emit — so this helper
    adds it and nothing else. Its rows are built where their facts are (S4c's
    coalescer), never re-spelled here: two spellings of one wire block is the
    drift a freeze exists to prevent.
    """
    return {**payload, REPORT_DEVICES_FIELD: [dict(row) for row in devices]}
