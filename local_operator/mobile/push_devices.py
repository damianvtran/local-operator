"""The push device registry: the phones this computer knows to push to.

Push/ack-sync S4 of ADR 0006 (``damianvtran/local-operator-mobile`` PR #14 @
22e2cce2, §3.1/§4). Three relay routes read and write this store — ``POST
/api/push/register``, ``GET /api/push/devices``, ``DELETE
/api/push/devices/{device_id}`` — and nothing else does; the store's own rules
(field validation, the idempotent upsert, atomic private writes) live here so
the daemon's handlers stay request-shaped, the way ``mobile_projects`` splits
it.

Two decisions look odd until the reasons are on the table:

- **No push token is ever stored.** The register request carries one because
  the request contract is the app's, but the machine keeps only what a Settings
  list renders. ADR §4's recommended split is device registry in the cloud —
  the machine holds no token at all — and §3.1 puts registration on the relay
  because the relay is the only party with a credential on both sides. The
  forward step (S7) does not exist yet; until it does, the token is validated
  and dropped, and ``token`` must appear NOWHERE in a stored record (a test
  asserts the string never reaches the file). What IS kept is an equality-only
  SHA-256 of it (:data:`PUSH_HANDLE_FIELD`), because the token is the one fact
  that tells two rows apart as one installation when the app's ``install_id``
  forks — see :func:`_supersede_locked`.
- **The register payload is DECLARATIVE.** Re-registering for the same
  ``(install_id, platform)`` REPLACES the record's metadata — ``environment``,
  ``app_version``, and the optional ``name`` label (an omitted ``name`` clears
  a stored one, so the app owns its label's whole lifecycle) — and keeps the
  ``device_id``, so a device that rotates its push token nightly cannot
  accumulate rows. ``install_id`` is validated as a UUID (ADR §3.1) and stored
  in canonical form; matching is by PARSED identity, because a record may hold
  any spelling a writer stored (this store never rewrites on read) and one
  phone must not fork into two rows. An unknown body key refuses the request —
  the same strictness the stored records get.

The store is one JSON object under the config root, beside the daemon's other
owner-private state (``mobile-seen.json``), written 0600 and atomically: temp
file in the same directory, chmod before the replace, the same discipline as
``SeenStore._persist_locked``.

The registry is BOUNDED (``MAX_DEVICE_ENTRIES``, the same discipline as
``SeenStore._bound_locked``): overflow drops the least-recently-seen records,
so a caller-side bug that mints a fresh ``install_id`` per launch cannot grow
the store or the Settings payload without limit.

``device_id`` is machine-minted and **provisional**. ADR §3.1/§4 assign the id
to the cloud's registry ("the relay keeps the cloud's ``device_id``"), but the
S7 forward that would create that registry does not exist yet, so this build
mints a local ``uuid4``. DELETE acts on whatever id the registry currently
holds; when S7 lands, the cloud's id becomes authoritative and supersedes the
local one inside this module, and an app still holding a pre-S7 id keeps
getting the documented idempotent ``{"ok": true}``.

A store that cannot be parsed or fails validation is REFUSED, not repaired:
every operation raises :class:`PushRegistryCorrupt` and the file is left
byte-for-byte alone. The tempting alternatives — starting fresh, dropping the
bad record, rewriting it into shape — are all silent data loss for the devices
it names, and a caller has to be able to tell "no devices" from "cannot read
the devices". The registry is self-contained: it never reads or writes the
attention store (``attention.db``) and is never an authority for unread state.

The device LIFECYCLE (push/ack-sync S4a) lives here too, and it is one
vocabulary with one resolver. ADR §4 gives a device exactly one of five states —
**live**, **expired** (``expired_at``), **unpaired** (``unpaired_at``),
**revoked** (``revoked_at``) and **absent** (no row) — and the precedence
``revoked > unpaired > expired`` decides which one a row carrying several markers
is in. :func:`device_state` is that precedence, and the register route, ``list``
and the delivery gate the emit worker will read (S5/S4c) all call it, so no two
surfaces can read one row as two different states. ``PRECEDENCE`` is rendered
from the same table the resolver walks, so the sentence the wire carries cannot
drift away from the code that answers. **The emit worker reads a state and never
writes a marker** (ADR §4 rule 2): the relay's routes are the only writers. A
re-register is the one act that clears ``expired_at`` — and it is refused on a
``revoked_at`` or ``unpaired_at`` row, which is what makes those two stick
against the device's own next launch.

Two things this build mints, and they are deliberately different:

- **``device_key``** — one secret per device, minted and returned by every
  ``register`` call and stored machine-side. It is what a later request moves its
  own device's state with (ADR §4 rule 2's ``m3``: ``X-Lop-Device`` alone is a
  claim, the key is the proof); :func:`device_key_matches` is the comparison and
  :func:`note_credential` is its one caller. It is returned ONCE per call, is
  never rendered by ``list``, and never reaches a log.
- **``operator_key``** — one per machine, stored in this file beside the records
  and never given to any device. It is how the daemon's operators-only route
  (``.../unrevoke``) knows a caller is the machine's own surface rather than a
  phone: the phone's requests arrive through the tunnel gateway, which rebuilds
  the request headers from a fixed allowlist of presentation headers
  (``local_operator/tunnels/gateway.py``) and so cannot carry a header of our
  choosing at all — and a phone that somehow did carry one still would not have
  the value. **The honest limit, stated rather than implied:** this is not a
  boundary against another process on THIS machine. Such a process can read the
  key, and it could equally rewrite the store file directly; what the key adds is
  that the one direction a device must never be able to take — restoring its own
  revoked state — is closed by a secret the device does not have, instead of by
  a claim about who the caller is.

A record may carry the markers and the credential fields ABSENT: an earlier
build wrote neither, and an upgrade must not refuse a store the previous version
produced. Absence is the truth for those rows — ``list`` omits a credential
field it does not have rather than inventing a value for it (the repo's absence
rule) — and the next ``register`` fills them in.

**The credential fields, and who may write them** (push/ack-sync S4c; ADR §4
rule 2). Three of the record's optional fields exist for one question — *may the
cloud deliver to this device?* — and the answer is the relay's to compute,
because the relay is the only component that sees the ``lop_mobile`` cookie:

- ``credential_expires_at`` — the instant the cookie the device last PRESENTED
dies (``auth.cookie_expiry``). Written at ``register`` time, because the
registering row is the device that presented it and the relay's ``/login`` route
knows no device (round 7 Q-F15 / R8-m1). This is the field the lapse is DERIVED
from; on the Radient route the gateway mints a fresh cookie per request, so no
cookie there is ever old and that route's lock is the cloud's grant, not this
clock.
- ``credential_live`` and ``last_authenticated_at`` — the flag and the stamp.
Written ONLY by :func:`note_credential`, on an authenticated request that names
its device with the key minted for it, which is what makes the write
attributable (a register on its own cannot attribute the computer's cookie to one
device: review round 1 R4).
- :func:`credential_live_at` is the ONE derivation — the stored flag, the
Settings list and the credential report all answer "live?" through it, so no two
readers can disagree about what the word means.

**Who writes a MARKER, and the direction that matters.** The relay's routes write
markers: ``register`` clears ``expired_at`` (the restore path), :func:`rotate_credentials`
sets ``expired_at`` on every row when the relay password rotates, and
:func:`note_credential` sets it when a request arrives carrying a stale cookie.
The EMIT side writes nothing at all: :func:`credential_facts` is its only input
and is read-only, which is what makes "the emit worker writes no marker" a
structural fact rather than a promise. And the asymmetry the whole design rests
on is that a device's own report can only PAUSE its delivery, never restore it —
:func:`note_credential` never clears a marker, so accepting a self-reported
lapse is safe (§4 rule 2).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: The store file, directly under ``config_dir()`` beside the other
#: owner-private state (``mobile-seen.json``).
PUSH_DEVICES_STORE_NAME = "mobile-push-devices.json"

#: The enums the register contract allows (ADR §3.1).
PLATFORMS = ("ios", "android")
ENVIRONMENTS = ("sandbox", "production")

#: The device states (ADR §4), spelled once. The fifth state, ABSENT, is the
#: absence of a row rather than a value a row can hold, which is why it is not
#: in this tuple — a reader asking "which state is this device in" has already
#: answered ABSENT by finding no row.
STATE_LIVE = "live"
STATE_EXPIRED = "expired"
STATE_UNPAIRED = "unpaired"
STATE_REVOKED = "revoked"
DEVICE_STATES = (STATE_LIVE, STATE_EXPIRED, STATE_UNPAIRED, STATE_REVOKED)

#: State -> the marker field that puts a row in it, **highest precedence first**.
#: This tuple is the ONE definition of ADR §4's ``revoked > unpaired > expired``:
#: :func:`device_state` walks it, and ``PRECEDENCE`` — the string the wire carries
#: — is rendered from it, so the sentence and the resolver cannot drift apart.
_STATE_MARKERS: tuple[tuple[str, str], ...] = (
    (STATE_REVOKED, "revoked_at"),
    (STATE_UNPAIRED, "unpaired_at"),
    (STATE_EXPIRED, "expired_at"),
)

#: The precedence, rendered: ``"revoked > unpaired > expired"``.
PRECEDENCE = " > ".join(state for state, _marker in _STATE_MARKERS)

#: The state VOCABULARY, described once. The descriptions are the product's own
#: words for each state — the CLI's legend renders them and the app's Settings
#: will mirror them — so they live here rather than in a renderer, for the same
#: reason the refusal sentences do: two surfaces that spell the same state two
#: ways is the defect the single resolver exists to prevent, one layer up.
#:
#: ``absent`` is in the vocabulary but not in ``DEVICE_STATES``: no row can hold
#: it (it IS the absence of a row), and ``list`` never renders it as a ``state``.
#: It is here because the CLI shows it — a verb whose read-back finds the row
#: gone, or a row an operator asks about after a 60-day drop — and the one word
#: that needs explaining must not be the one word that is not explained.
STATE_ABSENT = "absent"
#:
#: Each is a whole SENTENCE (capitalised, full stop): the app's Settings renders
#: it on its own line under the device's name, where a lowercase fragment read as
#: broken copy (operator report, 2026-11-16). The CLI legend prints it after the
#: state word, where a sentence reads as well.
STATE_DESCRIPTIONS: dict[str, str] = {
    # Not "notifications are delivered": neither this registry nor the phone
    # observes delivery (APNs/FCM do), so the live state claims only what is
    # known here (review R1-2 / D1).
    STATE_LIVE: "Registered with this computer.",
    STATE_EXPIRED: "Notifications are paused for this device until you sign in again.",
    STATE_UNPAIRED: "This computer is no longer paired.",
    STATE_REVOKED: "This device was revoked on this computer.",
    STATE_ABSENT: "Not in this computer's registry; it may register again.",
}
#: The order the descriptions are rendered in: the four row states by precedence
#: (weakest first, so the legend reads bottom-up as the escalation it is), then
#: ``absent``, which is not a row state at all.
DESCRIBED_STATES = (STATE_LIVE, STATE_EXPIRED, STATE_UNPAIRED, STATE_REVOKED, STATE_ABSENT)

#: What the precedence MEANS, in one sentence, rendered from ``PRECEDENCE`` so
#: the explanation and the rule cannot drift. A bare ``revoked > unpaired >
#: expired`` is the wire's notation for a rule about one row carrying two
#: markers; this is the same fact said to a person.
PRECEDENCE_SENTENCE = (
    "a device can carry more than one marker; the strongest is shown " f"({PRECEDENCE})"
)

#: The refusal codes and sentences of the register route (ADR §3.1). Spelled as
#: constants because the same three sentences are the CLI's and, later, the
#: app's copy: a router and a renderer that spell them separately will drift.
DEVICE_REVOKED_CODE = "device_revoked"
DEVICE_REVOKED_MESSAGE = "this device was revoked on this computer"
DEVICE_UNPAIRED_CODE = "device_unpaired"
DEVICE_UNPAIRED_MESSAGE = "this computer is no longer paired"
DEVICE_ABSENT_CODE = "device_absent"
MACHINE_ONLY_CODE = "machine_only"
MACHINE_ONLY_MESSAGE = "a device cannot restore itself — use the computer or your account"
#: A device-scoped write (``PUT /api/notification-sounds/cached``) without the
#: device's own key, or with a key no row holds.
DEVICE_KEY_REQUIRED_CODE = "device_key_required"
DEVICE_KEY_REQUIRED_MESSAGE = "this request needs this device's push key"

#: The header an operator surface presents to the unrevoke route, and the store's
#: field holding the key it must match. Both spelled here so the daemon, the CLI
#: and the tests name one string each.
OPERATOR_KEY_HEADER = "X-Lop-Operator-Key"
OPERATOR_KEY_FIELD = "operator_key"

#: The two headers a relay request presents to move ITS OWN device's credential
#: state (ADR §4 rule 2's ``m3``; the names are S3's settled ones). ``X-Lop-Device``
#: names the ``install_id`` — attribution only, a CLAIM — and ``X-Lop-Device-Key``
#: carries the per-device key minted at registration, which is what makes the
#: claim a proof. A request without the key moves NO device's state: the key is
#: IDENTITY, never permission, which is why a valid key for a tombstoned row is
#: still refused by the state rules (:func:`note_credential`).
#:
#: Both are HEADERS and never query parameters, and both are spelled here rather
#: than in the daemon for the same reason the refusal sentences are: the header
#: the phone sends and the header the relay reads must be one string each.
DEVICE_HEADER = "X-Lop-Device"
DEVICE_KEY_HEADER = "X-Lop-Device-Key"

#: The CLOUD's idle-drop threshold, in days (ADR §2.2): a device with no
#: authenticated request for this long has its row deleted cloud-side, with no
#: marker. It is defined here, once, because the CLI renders a sentence that
#: quotes it — and it is deliberately NOT a local state: **the machine cannot see
#: that drop**, so no row ever reads as "dropped" and no local timer derives from
#: this number. A local lapse is ``expired``; the drop is the cloud's own row
#: deletion, and conflating the two would tell the user their device was removed
#: when the machine has no way to know that.
CLOUD_IDLE_DROP_DAYS = 60

#: The most custom-sound stems one device may report cached (notification-sounds
#: addendum 2 §2.3). The phone keeps the selected sound plus up to four previous
#: ones, so 5 is its real ceiling; 16 leaves room for a future cache policy
#: while still bounding what one request can write into a row.
MAX_SOUND_CACHED = 16

#: Bound on every free-text field, the token included. Generous on purpose:
#: the token is opaque, and an over-tight bound would refuse a future
#: platform's longer token. The point is only that a malformed caller cannot
#: grow the store without limit.
MAX_FIELD_CHARS = 1024

#: Bound on registered devices (the ``SeenStore._bound_locked`` discipline). A
#: computer's devices are physical — a handful for any real user — so 256 is an
#: order of magnitude past anything a healthy app produces, while still bounding
#: both the file and the Settings payload. Overflow drops the least-recently-seen
#: records: firing at all means a caller is minting identities it should not
#: (the bug review round 1's M1 names), and the bound is a backstop, not a limit
#: a healthy fleet approaches.
MAX_DEVICE_ENTRIES = 256

#: The stored stand-in for the push token: ``sha256(PUSH_HANDLE_LABEL + token)``.
#:
#: WHY THE REGISTRY NEEDS ONE. ``install_id`` is the app's claim about which
#: installation it is, and the registry trusts that claim for identity — so a
#: client that loses or fails to read its install record forks into a new row on
#: every registration. That is not hypothetical: on 2026-11-15 one iPhone
#: produced 33 rows in bursts of up to six a second, because the app read
#: "keystore unavailable" as "never minted" (local-operator-mobile
#: ``install-id.ts``). Every one of those rows was forwarded to the cloud as its
#: own device with the SAME token, so the phone was 33 push targets. The token
#: is the one fact in the request the client cannot fork by accident: APNs/FCM
#: issue it per app installation on a device, so two rows presenting the same
#: token on one platform are one installation, whatever ``install_id`` says.
#:
#: WHY A DIGEST AND NOT THE TOKEN. ADR §4 keeps the token out of this machine's
#: files (the cloud's registry is its custody), and that rule stands: an APNs/FCM
#: token is high-entropy, so its SHA-256 identifies nothing offline and cannot be
#: turned back into a deliverable address. It is only ever compared for equality.
PUSH_HANDLE_LABEL = "lop-push-handle-v1:"
PUSH_HANDLE_FIELD = "push_handle_digest"

#: The marker on a row another registration of the SAME installation replaced
#: (same push handle, newer ``install_id``) or a pre-digest ghost the upgrade
#: sweep retired. Such a row also carries ``expired_at`` — that, not this field,
#: is what stops delivery, because ``expired_at`` is the marker the emit gate,
#: :func:`credential_live_at` and the credential report already honour, so the
#: cloud is told "not live" through the path it already reads. This field only
#: hides the row from the Settings list (it is a dead identity of a device that
#: is listed under its live one) and dates its eventual removal.
SUPERSEDED_AT_FIELD = "superseded_at"

#: One lock over the store's read-modify-write cycle. The routes run their
#: store calls on worker threads (``asyncio.to_thread``), so two concurrent
#: registrations could otherwise interleave load/save and lose one. In-process
#: is sufficient and deliberate: exactly one daemon process writes this store
#: (a restart's predecessor is gone before its successor serves requests).
_LOCK = threading.Lock()

#: The record's canonical shape. ``name`` is optional because the register body
#: does not define it — see the module docstring and the PR notes — so pre-name
#: records and nameless devices both round-trip.
_REQUIRED_RECORD_FIELDS = frozenset(
    {
        "device_id",
        "platform",
        "environment",
        "app_version",
        "install_id",
        "registered_at",
        "last_seen_at",
    }
)
#: Written by THIS build, and ABSENT in a record an earlier build wrote (the
#: module docstring's upgrade rule) — so absence is accepted on read and every
#: one of these refuses only when present-but-invalid. ``device_key``,
#: ``credential_live`` and ``last_authenticated_at`` are ADR §2.2's per-device
#: **Credential record**, kept in the device's own row because this store's
#: reader is one route and one CLI; the three ``*_at`` markers are §4's states.
_OPTIONAL_RECORD_FIELDS = frozenset(
    {
        "name",
        "device_key",
        "credential_live",
        "credential_expires_at",
        "last_authenticated_at",
        "expired_at",
        "unpaired_at",
        # Pairing design v2 §2.4 (push link): the OPERATOR device id this push row
        # belongs to, set only when the register request proved it with that
        # device's operator-signed certificate. Removing the paired phone then
        # tombstones this row too, instead of leaving a phone that can no longer
        # approve still receiving approval notifications.
        "operator_device_id",
        "revoked_at",
        "sound_cached",
        # Per-device push preferences (Settings → Notifications). Absent on
        # every row an earlier build wrote, and absent means "all on" — see
        # :data:`PREFERENCE_KEYS`.
        "preferences",
        # One-installation dedupe (:data:`PUSH_HANDLE_FIELD`). Absent on every
        # row a pre-dedupe build wrote; that absence is what the upgrade sweep
        # in :func:`_supersede_locked` keys on.
        PUSH_HANDLE_FIELD,
        SUPERSEDED_AT_FIELD,
    }
)
_RECORD_FIELDS = _REQUIRED_RECORD_FIELDS | _OPTIONAL_RECORD_FIELDS

#: The store's own two top-level keys. Anything else refuses (the store is
#: written by this module or not at all), which is what keeps a hand-edited or
#: future-version file from being silently rewritten into this build's shape.
_STORE_FIELDS = frozenset({"devices", OPERATOR_KEY_FIELD})

#: The register body's canonical keys; an unknown key refuses (below).
_REGISTER_FIELDS = frozenset(
    {
        "platform",
        "token",
        "environment",
        "app_version",
        "install_id",
        "name",
        # The optional push link (design v2 §2.4): all four or none. The certificate
        # proves the operator issued the id; the signature and its timestamp prove the
        # caller HOLDS that device's key (round-1 R4/Q2). An id alone is never accepted.
        "operator_device_id",
        "operator_cert",
        "operator_link_sig",
        "operator_link_at",
        # Per-device push preferences (Settings → Notifications); see
        # :data:`PREFERENCE_KEYS`.
        "preferences",
    }
)

#: The domain label of the push link's device-key signature. Its own label, distinct
#: from ``pair_requests.WITHDRAW_LABEL`` (neither is a prefix of the other), so a
#: withdraw signature can never be replayed as a link and vice versa.
LINK_LABEL = b"lop-push-link-v1"

#: How far ``operator_link_at`` may sit from this computer's clock, either way.
#: MEASURE-BEFORE-CAP: no new number — this is the relay's existing phone-clock
#: allowance (``mobile.auth._SKEW_S``, 60 s, the drift it already tolerates on cookie
#: expiry from the same phones). It bounds how long a captured register body could be
#: replayed; the replay could only re-link the SAME install to the SAME device anyway,
#: because the message binds both (``link_message``).
LINK_SKEW_S = 60


def link_message(
    *, at: int, operator_device_id: str, install_id: str, platform: str, token: str
) -> bytes:
    """The exact bytes the phone signs to link a push row to its operator device.

    ``LINK_LABEL || "\\n" || at || "\\n" || device_id || "\\n" || install_id || "\\n"
    || platform || "\\n" || sha256_hex(token)``. Newline-joined because no field can hold
    one (decimal, hex, canonical lowercase UUID, a closed platform set, a hex digest);
    the token is hashed so its arbitrary bytes never need escaping. ``install_id`` is
    the CANONICAL spelling (lowercase, hyphenated) the store records, so a client that
    sent an uppercase UUID must sign the lowercase form. The PWA's ``pushLinkFields``
    and the native app build the same bytes.
    """
    import hashlib

    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    parts = (str(at), operator_device_id, install_id, platform, digest)
    return LINK_LABEL + b"\n" + "\n".join(parts).encode("ascii")


#: The per-device push preference switches, and the ONLY keys a ``preferences``
#: object may carry (register body and stored row alike).
#:
#: Why they exist, in the operator's words: "there should be notification
#: preferences in the settings, I have no way to turn off notifications or turn
#: off certain types of notifications so now I just have to deal with
#: notification spam until this setting is available". iOS cannot filter a
#: remote push on the device, so the filter has to live where the emit is
#: DECIDED — this daemon's push worker (``push_worker._preference_gate``).
#:
#: - ``enabled`` — the master switch: ``False`` silences every push type for
#:   that device, the silent attention correction included.
#: - ``completions`` — run endings: ``complete`` and ``retired``, and also
#:   ``interrupted`` and ``closed`` (a run that stopped without an error is
#:   the same "your run is done" signal to the reader, so it rides this switch
#:   rather than growing a fourth one the app does not render). Since #3989
#:   (the push worker's ``_desktop_would_announce`` gates on
#:   ``desktop_sessions.BRIDGE_NOTIFIABLE_KINDS``) ``interrupted`` and ``closed``
#:   are no longer push candidates at all; they stay mapped here so a kind the
#:   worker starts pushing again lands on a defined switch.
#: - ``errors`` — runs that ended in ``error``.
#: - ``previews`` — whether a completion banner may show the session's name and
#:   a preview of the turn (or an error's failure line) instead of the generic
#:   house text. ON by default (operator decision, 2026-11-14, PR #3990 comment
#:   6881635039: "follow the precedent" of ChatGPT and Claude on mobile). Unlike
#:   the three above it gates CONTENT, not delivery, and it is honoured per
#:   COMPUTER: the cloud fans a completion out to every device with no
#:   per-device ``exclude``, so one live phone with previews off makes the
#:   banner generic for all of them (``push_worker._previews_allowed``). The
#:   text it allows is kept by Radient's cloud (agent-server
#:   ``session_push_emits``) for 14 days.
#:
#: A missing ``preferences`` object, or a missing key inside one, means
#: ``True``: a phone that never sent preferences, and every row an earlier
#: build wrote, keeps exactly the behaviour it had. The app only sends the
#: field to a daemon advertising the ``push_preferences`` capability, because
#: this register body refuses unknown fields and an older daemon would refuse
#: the whole registration — and, for the same reason, sends ``previews`` only
#: to a daemon that also advertises ``push_previews`` (a ``push_preferences``-
#: only daemon refuses the key). The one deliberate exception to "keeps the
#: behaviour it had" is ``previews`` itself: an older row resolves it to true,
#: so banners become descriptive on upgrade, which is the operator's decision.
#:
#: ADR 0009 (mobile repo ``docs/adr/0009-notification-routing-by-origin.md``
#: §3 core edit 5, §4) adds two ENUM keys, so the model is no longer boolean-only:
#:
#: - ``completions_scope`` — ``phone`` (default): a completion pushes only when
#:   the run's origin is ``mobile`` (the operator: "if started on mobile it
#:   should notify on mobile"); ``all``: every completion is a candidate, under
#:   ADR 0008's desk hold. "Off" stays ``completions: false``.
#: - ``attention`` — ``away`` (default): a run that ended on an ask it opened
#:   (``needs_user``) of non-mobile origin is held while the desk is active and
#:   released when it goes away; ``always``: pushed at once; ``never``: not
#:   pushed. Independent of ``completions``: turning "Agent finished" off must
#:   never mute a question.
#:
#: Both absent-default to the operator's policy rather than to "on" (ADR 0009
#: §4: "the defaults are the operator's policy, not opt-in"), and the app sends
#: them only to a daemon advertising the ``push_routing`` capability.
PREFERENCE_KEYS = (
    "enabled",
    "completions",
    "errors",
    "previews",
    "completions_scope",
    "attention",
)

#: Per enum key: its allowed values, first is the absent-default.
ENUM_PREFERENCES: dict[str, tuple[str, ...]] = {
    "completions_scope": ("phone", "all"),
    "attention": ("away", "always", "never"),
}

#: Every key's absent-default: ``True`` for the boolean switches (a row written
#: before preferences keeps the behaviour it had), the policy default for enums.
PREFERENCE_DEFAULTS: dict[str, Any] = {
    key: (ENUM_PREFERENCES[key][0] if key in ENUM_PREFERENCES else True) for key in PREFERENCE_KEYS
}


def _valid_preference(key: str, value: object) -> bool:
    if key in ENUM_PREFERENCES:
        return isinstance(value, str) and value in ENUM_PREFERENCES[key]
    return isinstance(value, bool)


class PushDeviceRefusal(Exception):
    """One register payload this build cannot accept, written for the reader.

    ``message`` is the sentence the daemon's 422 JSON body carries — the same
    refusal shape ``api_session_seen`` answers a bad ``completion_token`` with.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class PushDeviceStateRefusal(PushDeviceRefusal):
    """A refusal that carries a machine-readable code and its own status.

    ADR §3.1 spells three of these for the register route (``device_revoked``,
    ``device_unpaired``, both 403) and one for the operators-only route
    (``machine_only``). They are a subclass rather than a sibling so a caller
    that only knows the payload refusal still refuses these correctly; the
    daemon's handler catches this class FIRST, because that is what chooses the
    status and adds the ``code`` field.
    """

    def __init__(self, code: str, message: str, *, status_code: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class PushDeviceAbsent(PushDeviceStateRefusal):
    """No row for the ``device_id`` an operator asked about.

    Only the operator's ``unrevoke`` raises this, and only there: ``revoke`` is
    idempotent by contract (the app retries it on sign-out, and a retry after a
    successful revoke must not read as a failure — ADR §3.1), while "there is no
    such device" is information the operator's command needs, not a retry.
    """

    def __init__(self, device_id: str) -> None:
        super().__init__(
            DEVICE_ABSENT_CODE,
            f"no device {device_id} in this computer's push registry",
            status_code=404,
        )
        self.device_id = device_id


class PushRegistryCorrupt(RuntimeError):
    """The stored registry cannot be used, and must not be rewritten.

    Raised for an unreadable file, invalid JSON, or a record this build cannot
    round-trip. Every registry operation refuses while it stands and the file
    is left untouched by the raiser; the daemon answers it as an internal fault
    (500) whose message names the problem.
    """


def store_path(config_dir: Path) -> Path:
    """The registry file's path under one config root.

    Public because the daemon's refusal log names it (``_push_call``): "which
    file" is the first question a reader of that log line asks.
    """
    return config_dir / PUSH_DEVICES_STORE_NAME


def device_state(record: Mapping[str, Any]) -> str:
    """THE resolver of ADR §4's precedence: ``revoked > unpaired > expired``.

    One row can carry several markers (a device revoked, and then its computer
    unpaired), and this is the only place that decides which one wins. The
    register route calls it before it writes, ``list`` calls it to render, and the
    emit side reads it through :func:`credential_facts` — so no two consumers can
    read one row as two different states, which is the invariant ADR §4 states and
    this function IS.

    A row with no marker is ``live`` — including a row an earlier build wrote,
    which is the truth for it rather than a fallback: nothing marked it, so
    nothing has stopped it. ``absent`` is not a return value; a caller asking
    about a device that has no row at all has already answered that by looking.

    Where its consumers are, for the next reader who greps for them: all of them
    are inside this module (the register route, the per-device evaluation, ``list``
    and the emit-side read, :func:`credential_facts`), and nothing outside
    ``local_operator/mobile`` calls it yet — the daemon and the CLI read the
    rendered ``state`` from those answers rather than resolving a row themselves.
    """
    for state, marker in _STATE_MARKERS:
        if record.get(marker):
            return state
    return STATE_LIVE


def credential_live_at(record: Mapping[str, Any], now: float) -> bool:
    """THE lapse rule for one device at one instant (ADR §4 rule 2).

    A device's credential is live while the cookie it last presented has not
    died: ``credential_expires_at > now``. The instant is the COOKIE'S OWN and
    not a timer and not a last-request stamp (round 7 Q-F15: the cookie is signed
    once at login and never renewed, so ``last_authenticated_at`` + TTL would
    over-report — a phone silent since day 29 would look alive until day 59 while
    its cookie really died on day 30).

    Two inputs, in this order, and the order is the design:

    1. an ``expired_at`` marker answers NOT live, outright. It is the one fact a
       rotation writes that no clock can infer (a rotation kills every cookie
       while each `credential_expires_at` is still days in the future), so the
       marker has to outrank the arithmetic or a rotated device would report
       live until its dead cookie's nominal expiry.
    2. ``credential_expires_at`` when the row carries one — the derivation, read
       fresh. This is what makes a lapse observable with NO request at all (the
       heartbeat case an app that was shut all week produces), which is why the
       report recomputes through here rather than reading the stored flag.
    3. the stored ``credential_live`` otherwise, for a row an earlier build wrote
       before the expiry was recorded. Absent on all three is NOT live: a device
       no request has ever named has no credential fact, and inventing one would
       tell the cloud it may deliver on evidence the machine does not hold.

    It is one function and not a rule restated per caller so that every reader —
    the Settings list, the credential report, the recompute itself — answers
    "live?" the same way, and the only thing that can differ between them is the
    instant they ask about. The stored flag is an INPUT to it (point 3), never a
    second answer beside it (review round 1, AR-1).
    """
    if "expired_at" in record:
        return False
    expires = record.get("credential_expires_at")
    if isinstance(expires, int) and not isinstance(expires, bool):
        return expires > now
    return bool(record.get("credential_live"))


def device_key_matches(record: Mapping[str, Any], presented: object) -> bool:
    """Whether ``presented`` is this device's key (ADR §4 rule 2's ``m3``).

    Constant-time, and False for every absence: a record with no key, a key that
    is not a string, an empty presentation. This is the check that makes
    ``X-Lop-Device: <install_id>`` a proof rather than a claim — a request that
    moves a device's state must present the key minted for that device at
    registration, so a stolen cookie cannot vouch for a sibling device. Its one
    caller is :func:`note_credential`, which is why the comparison lives here
    rather than on that route.
    """
    stored = record.get("device_key")
    if not isinstance(stored, str) or not stored:
        return False
    if not isinstance(presented, str) or not presented:
        return False
    return hmac.compare_digest(stored.encode(), presented.encode())


def operator_key(config_dir: Path) -> str | None:
    """This machine's operator key, or ``None`` when the store holds none yet.

    The key is the second half of "only the operator surface may unrevoke"
    (module docstring): the tunnel gateway cannot forward a header of our
    choosing, and a device that somehow did would still not have this value.

    READ-ONLY, AND THAT IS THE POINT (review round 1, R5). Exactly one process
    writes this store — the daemon — and the key is minted inside
    :func:`register`, under that same lock, as part of a write the daemon was
    making anyway. An earlier revision let the CLI mint here when the store had
    none, which made a second process a writer for exactly the case the branch
    existed for (a store written before this build): the CLI's read-modify-write
    could interleave with a registration and lose one of the two, since
    ``_LOCK`` and the atomic replace protect the file's integrity, not the
    update. A caller with no key gets ``None`` and says so — an honest "not yet"
    beats a write that can drop a device.

    The consequence, stated rather than discovered: on a store written before
    this build, the key does not exist until some device registers again, so
    ``unrevoke`` is unavailable until then. That is the trade R5 asked for, and
    it is one app launch wide.
    """
    with _LOCK:
        store = _load_store(config_dir)
    key = store.get(OPERATOR_KEY_FIELD)
    return key if isinstance(key, str) and key else None


def verify_operator_key(config_dir: Path, presented: object) -> bool:
    """Whether a request presented THIS machine's operator key.

    Never mints (a verifier that minted would hand the first caller the key it
    just failed to present) and never swallows a store it cannot read: a
    corrupt store raises, and the daemon answers its usual 500 — "the device may
    not restore itself" would be a false sentence for a machine whose registry
    is unreadable.
    """
    if not isinstance(presented, str) or not presented:
        return False
    with _LOCK:
        store = _load_store(config_dir)
        stored = store.get(OPERATOR_KEY_FIELD)
    if not isinstance(stored, str) or not stored:
        return False
    return hmac.compare_digest(stored.encode(), presented.encode())


def register(
    config_dir: Path,
    body: object,
    *,
    credential_expires_at: int | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """``POST /api/push/register`` — record one device, idempotent on identity.

    The upsert IS the idempotency (module docstring): a re-register with a
    rotated token keeps ``device_id`` and ``registered_at`` — that is what "the
    same device" means — replaces the declarative metadata, and bumps
    ``last_seen_at`` to now. The response carries the RECORD's ``registered_at``
    rather than the request's clock: the app re-registers on every launch and a
    value that moved under it would make "registered" un-anchorable.

    ``token`` is validated and deliberately dropped. No cloud call happens here
    — the forward is future work (S7) — and when it lands the machine still
    stores nothing, per ADR §4: the interface is the register contract, and its
    custody is the cloud's.

    REFUSED before anything is written when this ``install_id``'s row is
    ``revoked`` or ``unpaired`` (ADR §3.1): silence would be worse than either
    sentence, because the app would show a registered device that never receives
    anything. The two refusals are the states' own sentences and codes, resolved
    by :func:`device_state` — the same resolver ``list`` renders from, so a row
    carrying both markers refuses as the same state ``list`` reports. An
    ``expired`` row is NOT refused: authenticating and re-registering IS the act
    that clears ``expired_at`` (that is why it is a different marker from
    ``revoked_at``). A fresh ``install_id`` is refused only when its push handle
    is a REVOKED row's (the same installation under a forked id, so the revoke
    still binds it — :data:`PUSH_HANDLE_FIELD`), and a successful register
    retires the other rows of its own installation (:func:`_supersede_locked`),
    so one installation is one listed, deliverable row.

    A successful call also mints this device's per-device key (ADR §3.1) —
    returned ONCE, in this response only — and stores it in the device's own row.

    It does NOT write ``credential_live`` or ``last_authenticated_at``, and that
    is a correction rather than an omission (review round 1, R4 / ADR §4 rule 2,
    QA round 4 Q-F2). The flag is a PER-DEVICE fact, and this route cannot
    attribute the request to the device: on the direct route the app holds the
    machine's cookie (one cookie for every device of this computer), and on the
    Radient route the edge STRIPS it and the gateway injects it on every request,
    so "cannot tell device A from device B". A successful register therefore
    proves an authenticated connection, not this device's live credential — and
    the relay's per-device reading is where §4 rule 2 puts it: a request that
    NAMES its device (``X-Lop-Device`` + the key minted here) is
    :func:`note_credential`'s route, and that is where those two fields are
    written. Until then ``list`` omits them rather than over-claiming a flag the
    ADR has the cloud enforce against.

    ``credential_expires_at`` IS written here, and the difference from the two
    fields above is the whole of ADR §4 rule 2's round 7 Q-F15 / R8-m1: the
    expiry is not a claim about this device, it is the instant the cookie the
    request PRESENTED dies, and the registering row is the device that presented
    it — so the caller reads it off the cookie (``auth.cookie_expiry``) and hands
    it in. The relay's ``/login`` route cannot write it: it knows no device, and
    on a first install there is no row to write it to. The value is the DIRECT
    route's lapse rule (``credential_live_at`` compares it against now); on the
    RADIENT route the gateway mints a fresh cookie on every request
    (``tunnels/gateway.py``'s ``sign_cookie`` call), so no cookie there is ever
    old and a device's liveness on that route is the CLOUD's grant, not this
    clock (ADR §4 rule 2).
    """
    fields = _checked_registration(body, config_dir, now=now)
    with _LOCK:
        store = _load_store(config_dir)
        records = store["devices"]
        stamp = int(time.time() if now is None else now)
        record = _find(records, fields["install_id"], fields["platform"])
        if record is not None:
            state = device_state(record)
            if state == STATE_REVOKED:
                raise PushDeviceStateRefusal(DEVICE_REVOKED_CODE, DEVICE_REVOKED_MESSAGE)
            if state == STATE_UNPAIRED:
                raise PushDeviceStateRefusal(DEVICE_UNPAIRED_CODE, DEVICE_UNPAIRED_MESSAGE)
        # A revoke binds the INSTALLATION, not just the install id it was issued
        # under: a phone that lost (or failed to read) its install record and
        # comes back under a fresh id still presents the same push handle, and
        # without this check that fresh id would register "on nothing at all"
        # and quietly undo the operator's revoke. A reinstall gets a new token
        # from the OS, so it is a new installation and is not caught here.
        # A SUPERSEDED row is skipped: it is a dead identity of a device whose
        # live row speaks for it. ``revoke_linked`` tombstones those hidden rows
        # too, but ``unrevoke`` (driven from the list, which hides them) only
        # clears the live row — counting the hidden tombstone here would keep an
        # un-revoked phone refused until the supersede aged out (review R1-1).
        digest = fields[PUSH_HANDLE_FIELD]
        for other in records:
            if (
                other is not record
                and not other.get(SUPERSEDED_AT_FIELD)
                and other["platform"] == fields["platform"]
                and other.get(PUSH_HANDLE_FIELD) == digest
                and device_state(other) == STATE_REVOKED
            ):
                raise PushDeviceStateRefusal(DEVICE_REVOKED_CODE, DEVICE_REVOKED_MESSAGE)
        # Minted per call (ADR §3.1: "the relay mints that device's per-device
        # key here"), so a re-register replaces the key as it replaces the
        # metadata — the app that just registered is the only holder of the
        # current one, and a stale key from a previous installation buys nothing.
        device_key = secrets.token_urlsafe(32)
        if record is None:
            record = {
                # Machine-minted and provisional: the cloud's id supersedes it
                # once the S7 forward exists (module docstring).
                "device_id": uuid.uuid4().hex,
                "platform": fields["platform"],
                "environment": fields["environment"],
                "app_version": fields["app_version"],
                "install_id": fields["install_id"],
                "registered_at": stamp,
                "last_seen_at": stamp,
            }
            records.append(record)
        else:
            record["environment"] = fields["environment"]
            record["app_version"] = fields["app_version"]
            record["last_seen_at"] = stamp
        # Rewritten on every register, so a rotated token moves the handle with
        # the row it belongs to (the row is keyed by install id, never by this).
        record[PUSH_HANDLE_FIELD] = digest
        # This installation is registering under this id right now, so the row
        # is nobody's ghost: lift a supersede (``expired_at`` goes just below,
        # with the ordinary lapse).
        record.pop(SUPERSEDED_AT_FIELD, None)
        if fields.get("operator_device_id"):
            record["operator_device_id"] = fields["operator_device_id"]
        if fields["name"] is not None:
            record["name"] = fields["name"]
        else:
            record.pop("name", None)
        # DECLARATIVE like ``name``: a re-register REPLACES the stored switches,
        # and a body without ``preferences`` clears them back to absent (= all
        # on). The app sends its whole Settings state on every register, so
        # the latest register is the device's current choice.
        if fields["preferences"] is not None:
            record["preferences"] = fields["preferences"]
        else:
            record.pop("preferences", None)
        # The re-register clears the credential LAPSE and nothing else: this is
        # ADR §3.1's "expired_at does NOT refuse", implemented where it matters.
        # The two refusal markers are untouched — a row that reaches here has
        # neither, and clearing one would undo a decision no request made.
        record.pop("expired_at", None)
        # The presented cookie's own expiry (the parameter's docstring above):
        # refreshed on every register, so the direct route's lapse rule tracks
        # the cookie the app is actually holding. A caller that presents no
        # cookie fact (a non-browser client, a probe) leaves whatever the row
        # already carries alone rather than clearing a real one.
        if credential_expires_at is not None:
            record["credential_expires_at"] = int(credential_expires_at)
        record["device_key"] = device_key
        # The machine's operator key is minted WITH the first device, inside this
        # daemon-side write rather than lazily by the CLI: exactly one process
        # writes this file, so the normal path never has two writers (R5), and
        # the conditional means a re-register costs a branch rather than a
        # CSPRNG call (N3 — ``dict.setdefault`` would evaluate its default
        # eagerly, minting 32 random bytes per registration and discarding
        # them).
        if not store.get(OPERATOR_KEY_FIELD):
            store[OPERATOR_KEY_FIELD] = secrets.token_urlsafe(32)
        records = _supersede_locked(records, record, stamp)
        store["devices"] = _prune_locked(records)
        _save(config_dir, store)
        return {
            "ok": True,
            "device_id": record["device_id"],
            "device_key": device_key,
            "registered_at": record["registered_at"],
        }


def note_credential(
    config_dir: Path,
    *,
    install_id: object,
    device_key: object,
    credential_expires_at: object,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Apply ONE authenticated request's credential evidence to ITS device.

    This is ADR §4 rule 2's evaluation, and it is the relay's because the relay
    is the only component that sees the ``lop_mobile`` cookie. It runs on an
    authenticated request that NAMES a device — ``X-Lop-Device: <install_id>``
    plus ``X-Lop-Device-Key: <device_key>`` — and recomputes that device's
    ``credential_live`` and ``last_authenticated_at`` from the expiry the request
    presented (``auth.cookie_expiry`` on the cookie, which is what makes the
    instant the COOKIE'S and not ``now``).

    The three refusals that make it safe, each of which is a test:

    * **no key, or a wrong one, moves NO device's state.** Attribution is bound,
      not asserted (``m3``): ``X-Lop-Device`` is a claim anyone holding the
      computer's cookie can make, so without the per-device key there is no
      proof and this function returns ``None`` without so much as reading the
      store's answer into a write. A request naming a device that is not in the
      registry is the same case — there is nothing to attribute to.
    * **a valid key for a TOMBSTONED row moves nothing.** The key proves
      IDENTITY, never PERMISSION (``push_devices``' header constants say so):
      the state rules still win, so a revoked or unpaired device cannot write a
      credential fact that would restore it. Checked BEFORE the recompute, so
      there is no intermediate state to observe.
    * **it can only PAUSE, never restore.** A lapsed cookie writes ``expired_at``;
      nothing here ever CLEARS a marker. That asymmetry is the whole reason a
      device's own report is safe to accept (ADR §4 rule 2: "every self-reported
      action here can only *pause* its own delivery, never restore it"). The way
      back is the register that follows an authenticated login, which clears
      ``expired_at`` because the credential that earned it was live.

    **What it writes, exactly — and a claim this docstring used to get wrong**
    (review round 1, AR-5). It rewrites the row once per ATTRIBUTABLE request,
    and that is the semantics rather than an accident: ``last_authenticated_at``
    IS the fact such a request updates, so the row changes whenever the request
    crosses an integer second. The ``before == after`` guard below therefore
    suppresses a rewrite only inside the same second (a retry, a burst); an
    earlier draft claimed it left a phone polling every 2 s as a non-writer,
    which was false of the code. The fix is the claim, not the write — "when did
    this device last authenticate" is a question whose whole point is that it
    moves, and the ADR's list shape renders it. What the guard does buy is that a
    same-second burst does not touch the file, so the store's mtime stays a signal
    a reader can use rather than noise.

    The return value is ``None`` for "no state moved" and otherwise the moved
    facts, which is what lets a caller (or a test) tell an evaluation apart from
    a no-op without reading the store behind it.
    """
    stamp = int(time.time() if now is None else now)
    if not isinstance(credential_expires_at, int) or isinstance(credential_expires_at, bool):
        return None
    if not isinstance(install_id, str) or not install_id:
        return None
    with _LOCK:
        store = _load_store(config_dir)
        record = next(
            (
                candidate
                for candidate in store["devices"]
                if candidate.get("install_id") == install_id
                and device_key_matches(candidate, device_key)
            ),
            None,
        )
        if record is None:
            return None
        if device_state(record) in (STATE_REVOKED, STATE_UNPAIRED):
            # Refused rather than written-and-ignored: the marker is the machine's
            # answer, and a credential fact written underneath it would be a
            # second one.
            return None
        # The recompute. ``credential_live_at`` is asked about the row with the
        # presented expiry in place, so a marker a rotation wrote still outranks
        # the arithmetic — this request may not be the first evidence since it.
        presented_live = credential_expires_at > stamp
        live = credential_live_at({**record, "credential_expires_at": credential_expires_at}, stamp)
        before = {
            "credential_live": record.get("credential_live"),
            "credential_expires_at": record.get("credential_expires_at"),
            "last_authenticated_at": record.get("last_authenticated_at"),
            "expired_at": record.get("expired_at"),
        }
        record["credential_expires_at"] = credential_expires_at
        record["credential_live"] = live
        record["last_authenticated_at"] = stamp
        if not presented_live:
            # Written from the COOKIE's own death, not this request's clock: the
            # phone may arrive up to the cookie skew late, and the marker is meant
            # to say when the credential lapsed. Guarded on the presented cookie
            # rather than on the derived flag because a live cookie must never
            # stamp a FUTURE instant into a marker — a row a rotation expired, and
            # whose device has since logged in again, keeps the rotation's
            # instant until the register that clears it (this function may not
            # restore delivery; ADR §4 rule 2's "one writer" says the register is
            # where ``expired_at`` goes).
            record["expired_at"] = credential_expires_at
        after = {
            "credential_live": record.get("credential_live"),
            "credential_expires_at": record.get("credential_expires_at"),
            "last_authenticated_at": record.get("last_authenticated_at"),
            "expired_at": record.get("expired_at"),
        }
        if after == before:
            return None
        _save(config_dir, store)
        return {
            "device_id": record["device_id"],
            "state": device_state(record),
            **after,
        }


def verify_device_key(config_dir: Path, *, install_id: str, device_key: str) -> bool:
    """Pure, read-only proof that ``device_key`` belongs to live ``install_id``.

    Never writes the registry and never mutates state; compares via
    ``hmac.compare_digest`` (``device_key_matches``) and refuses revoked or
    unpaired rows (matching ``note_sound_cache`` eligibility — an expired push
    cookie alone does not revoke device custody). Returns False on any store
    corruption or IO error (fail closed).
    """
    if (
        not isinstance(install_id, str)
        or not install_id.strip()
        or not isinstance(device_key, str)
        or not device_key
    ):
        return False
    try:
        with _LOCK:
            store = _load_store(config_dir)
        for record in store.get("devices") or []:
            if not isinstance(record, dict):
                continue
            if record.get("install_id") != install_id:
                continue
            if not device_key_matches(record, device_key):
                continue
            if device_state(record) in (STATE_REVOKED, STATE_UNPAIRED):
                return False
            return True
        return False
    except Exception:  # noqa: BLE001 — fail closed on unreadable/corrupt registry
        return False


_CUSTODY_ENROLL_FIELDS = frozenset({"install_id", "platform", "name", "app_version"})


def enroll_location_custody(
    config_dir: Path,
    body: object,
    *,
    credential_expires_at: int | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Mint or rotate ``device_key`` without requiring an Expo push ``token``.

    Push-declined phones still share location (Mobile R2-1): they hold a paired
    session cookie but never called ``/api/push/register``. This writes the exact
    same stored-record schema as ``register`` (minus ``push_handle_digest``, which
    is optional and omitted when no push handle exists), rotates ``device_key``
    using the same field ``device_key_matches`` checks, and PRESERVES any existing
    push handle digest, push preferences, operator link, and ``registered_at``.
    NEVER writes a raw token field (the store schema forbids ``token``), NEVER
    supersedes other rows, and NEVER logs or forwards the plaintext key anywhere
    except the returned response dict.
    """
    if not isinstance(body, dict):
        raise PushDeviceRefusal("a JSON object body is required")
    unknown = sorted(set(body) - _CUSTODY_ENROLL_FIELDS)
    if unknown:
        names = ", ".join(unknown)[:MAX_FIELD_CHARS]
        raise PushDeviceRefusal(f"unknown field(s): {names}")
    platform = body.get("platform")
    if platform not in PLATFORMS:
        raise PushDeviceRefusal('platform must be "ios" or "android"')
    install_id = _install_id(body.get("install_id"))
    raw_av = body.get("app_version")
    app_version: str | None = None
    if raw_av is not None:
        app_version = _checked_text(raw_av, "app_version")
    raw_name = body.get("name")
    name: str | None = None
    if raw_name is not None:
        if not isinstance(raw_name, str):
            raise PushDeviceRefusal("name must be a string when provided")
        name = _bounded(raw_name.strip(), "name") if raw_name.strip() else None

    with _LOCK:
        store = _load_store(config_dir)
        records: list[dict[str, Any]] = store["devices"]
        stamp = int(time.time() if now is None else now)
        record = _find(records, install_id, platform)
        if record is not None:
            state = device_state(record)
            if state == STATE_REVOKED:
                raise PushDeviceStateRefusal(DEVICE_REVOKED_CODE, DEVICE_REVOKED_MESSAGE)
            if state == STATE_UNPAIRED:
                raise PushDeviceStateRefusal(DEVICE_UNPAIRED_CODE, DEVICE_UNPAIRED_MESSAGE)
            device_key = secrets.token_urlsafe(32)
            record["last_seen_at"] = stamp
            if app_version is not None:
                record["app_version"] = app_version
            if name is not None:
                record["name"] = name
            record.pop("expired_at", None)
            record.pop(SUPERSEDED_AT_FIELD, None)
            if credential_expires_at is not None:
                record["credential_expires_at"] = int(credential_expires_at)
            record["device_key"] = device_key
        else:
            device_key = secrets.token_urlsafe(32)
            record = {
                "device_id": uuid.uuid4().hex,
                "platform": platform,
                "environment": "production",
                "app_version": app_version or "unknown",
                "install_id": install_id,
                "registered_at": stamp,
                "last_seen_at": stamp,
                "device_key": device_key,
            }
            if name is not None:
                record["name"] = name
            if credential_expires_at is not None:
                record["credential_expires_at"] = int(credential_expires_at)
            records.append(record)
        records = _prune_locked(records)
        store["devices"] = records
        _save(config_dir, store)
        return {
            "ok": True,
            "device_id": record["device_id"],
            "install_id": record["install_id"],
            "device_key": device_key,
            "registered_at": record["registered_at"],
        }


def push_token_device_ids(config_dir: Path) -> set[str]:
    """Read-only set of local ``device_id`` rows that actually hold a push handle.

    Custody-only rows (enrolled via ``enroll_location_custody`` with no push
    token) have no ``push_handle_digest`` and are never valid push send targets.
    """
    with _LOCK:
        store = _load_store(config_dir)
    return {
        str(r["device_id"])
        for r in store.get("devices") or []
        if isinstance(r, dict) and r.get("device_id") and r.get(PUSH_HANDLE_FIELD)
    }


def note_sound_cache(
    config_dir: Path,
    *,
    install_id: object,
    device_key: object,
    stems: object,
    now: float | None = None,
) -> dict[str, Any]:
    """Record the custom notification sounds ONE device holds (``PUT .../cached``).

    WHY PER DEVICE, AND WHY THE KEY (notification-sounds addendum 2 §2.2-2.3).
    The cloud plays the computer's custom sound on a device only when that
    device's ``sound_custom_ready`` is true, because a push naming a file the
    phone does not hold plays the OS default (iOS) or FCM's default channel
    (Android), neither of which is the fallback. Readiness is therefore a fact
    about one device, and the paired cookie cannot attribute a request to one
    device (it is the computer's, shared by every phone). ``X-Lop-Device`` +
    ``X-Lop-Device-Key`` can: the same proof :func:`note_credential` requires,
    compared in constant time by :func:`device_key_matches`.

    ``stems`` is the phone's WHOLE cache, replacing what was stored (the phone
    re-PUTs after every cache change, including evictions), so a sound it
    evicted stops counting as ready on the next emit. Each entry is the wire
    form ``c_<sha256[:16]>``; anything else refuses the request rather than
    being dropped, so a client bug is a visible 422 and not a silently
    never-ready device.

    Refuses (typed, for the route) a missing/wrong key, and a revoked or
    unpaired device: a device the machine has refused may not write state.
    Returns ``{"ok", "device_id", "sound_cached"}``.
    """
    cached = _checked_sound_cache(stems)
    if not isinstance(install_id, str) or not install_id or not isinstance(device_key, str):
        raise PushDeviceStateRefusal(
            DEVICE_KEY_REQUIRED_CODE, DEVICE_KEY_REQUIRED_MESSAGE, status_code=401
        )
    del now  # accepted for signature parity with the other writers; no stamp is kept
    with _LOCK:
        store = _load_store(config_dir)
        record = next(
            (
                candidate
                for candidate in store["devices"]
                if candidate.get("install_id") == install_id
                and device_key_matches(candidate, device_key)
            ),
            None,
        )
        if record is None:
            # One answer for "no such device" and "wrong key": distinguishing
            # them would tell a caller which install ids exist.
            raise PushDeviceStateRefusal(
                DEVICE_KEY_REQUIRED_CODE, DEVICE_KEY_REQUIRED_MESSAGE, status_code=401
            )
        state = device_state(record)
        if state == STATE_REVOKED:
            raise PushDeviceStateRefusal(DEVICE_REVOKED_CODE, DEVICE_REVOKED_MESSAGE)
        if state == STATE_UNPAIRED:
            raise PushDeviceStateRefusal(DEVICE_UNPAIRED_CODE, DEVICE_UNPAIRED_MESSAGE)
        if record.get("sound_cached") != cached:
            record["sound_cached"] = cached
            _save(config_dir, store)
        return {"ok": True, "device_id": record["device_id"], "sound_cached": list(cached)}


#: ``c_<sha256[:16]>`` — the one spelling a cached stem may have (ADR 0006,
#: amendment 2026-11-04). Mirrored from ``notifications.catalog_view`` rather
#: than imported so this store stays free of the sound stack at import.
_SOUND_STEM_RE = re.compile(r"^c_[0-9a-f]{16}$")


def _valid_sound_cached(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) <= MAX_SOUND_CACHED
        and all(isinstance(item, str) and _SOUND_STEM_RE.fullmatch(item) for item in value)
        and len(set(value)) == len(value)
    )


def _checked_sound_cache(stems: object) -> list[str]:
    """The request's stem list, de-duplicated in order, or a 422 refusal."""
    if not isinstance(stems, list):
        raise PushDeviceRefusal("shas must be a list of c_<sha16> sound names")
    if len(stems) > MAX_SOUND_CACHED:
        raise PushDeviceRefusal(f"at most {MAX_SOUND_CACHED} cached sounds may be reported")
    cached: list[str] = []
    for item in stems:
        if not isinstance(item, str) or _SOUND_STEM_RE.fullmatch(item) is None:
            raise PushDeviceRefusal("shas must be a list of c_<sha16> sound names")
        if item not in cached:
            cached.append(item)
    return cached


def resolved_preferences(record: Mapping[str, Any]) -> dict[str, Any]:
    """One row's push switches, with absence resolved to ``True``.

    A row written before preferences existed carries no ``preferences`` key,
    and a stored object may name only some keys; both mean "on" (see
    :data:`PREFERENCE_KEYS`), so every reader resolves through here rather
    than spelling the default twice.
    """
    stored = record.get("preferences")
    stored = stored if isinstance(stored, Mapping) else {}
    resolved: dict[str, Any] = {}
    for key in PREFERENCE_KEYS:
        value = stored.get(key, PREFERENCE_DEFAULTS[key])
        if key in ENUM_PREFERENCES:
            # An unknown stored value resolves to the key's DEFAULT, never to
            # "on": a value this build cannot read must not widen what pushes.
            resolved[key] = value if _valid_preference(key, value) else PREFERENCE_DEFAULTS[key]
        else:
            resolved[key] = bool(value)
    return resolved


def device_preferences(config_dir: Path) -> dict[str, dict[str, Any]]:
    """READ-ONLY ``{device_id: resolved preferences}`` for the emit gate.

    A sibling of :func:`credential_facts` rather than more fields on it: those
    facts feed the credential report block the cloud decodes strictly, and the
    preferences must never reach any cloud body (the cloud's register and emit
    bodies are ``extra="forbid"``). A duplicate ``device_id`` (only a foreign
    file can hold one) keeps its first row, as :func:`_by_id` does.
    """
    with _LOCK:
        records = _load(config_dir)
    preferences: dict[str, dict[str, Any]] = {}
    for record in records:
        preferences.setdefault(record["device_id"], resolved_preferences(record))
    return preferences


def preview_snapshot(
    config_dir: Path, *, now: float | None = None
) -> tuple[list[str], dict[str, bool]]:
    """READ-ONLY ``(live device ids, {device_id: previews})`` from ONE load.

    The preview gate (``push_worker._previews_allowed``) needs two facts about
    the same devices — which are live, and what each one's ``previews`` switch
    says — and reading them through :func:`credential_facts` and
    :func:`device_preferences` loaded the registry twice. A phone that
    registered with ``previews: false`` between those loads appeared live with
    no switch on record, and fell back to "on" (security review r2, N-1). One
    load answers both, so in production a live device always has its row.

    "Live" is spelled exactly as gate 4 spells it
    (``push_worker._live_device_ids``): ``STATE_LIVE`` and a credential live at
    ``now``. ``previews`` is resolved through :func:`resolved_preferences`, so a
    row WITHOUT the key is still on — the operator's default-on rule for rows an
    older app wrote — while a device with no row at all is simply absent from
    the map, which the gate reads as OFF.
    """
    stamp = float(time.time() if now is None else now)
    with _LOCK:
        records = _load(config_dir)
    live: list[str] = []
    previews: dict[str, bool] = {}
    for record in records:
        device = str(record["device_id"])
        if device in previews:
            # A duplicate id (only a foreign file can hold one) keeps its first
            # row, as :func:`device_preferences` and :func:`_by_id` do.
            continue
        previews[device] = resolved_preferences(record)["previews"]
        if device_state(record) == STATE_LIVE and credential_live_at(record, stamp):
            live.append(device)
    return live, previews


def credential_facts(config_dir: Path, *, now: float | None = None) -> list[dict[str, Any]]:
    """READ-ONLY per-device credential facts — the emit path's only input.

    The counterweight to :func:`note_credential` and the reason the "one writer"
    rule is structural rather than a convention: this function cannot write,
    because the only mutation in this module runs under ``_LOCK`` inside the
    functions that spell ``_save``, and an emitter that went through here
    physically has no call to make (ADR §4 rule 2: "the emit worker writes no
    marker at all: it reads the flag and the markers, skips a device, and emits
    the event"). A test asserts the read leaves the store's bytes and mtime
    untouched, so the invariant fails loudly if a future edit reaches for a write.

    ``credential_live`` is the derived value at ``now`` (:func:`credential_live_at`)
    rather than the stored flag — that is what lets an app that has been shut for
    a week be reported not-live at the next heartbeat with no request involved.
    ``expired_at``/``unpaired_at``/``revoked_at`` ride along because the emitting
    side must skip a device the machine has marked; the wire block built from
    this keeps only the four fields the ADR names.
    """
    stamp = float(time.time() if now is None else now)
    facts: list[dict[str, Any]] = []
    with _LOCK:
        records = _load(config_dir)
    for record in records:
        fact: dict[str, Any] = {
            "device_id": record["device_id"],
            "state": device_state(record),
            "credential_live": credential_live_at(record, stamp),
        }
        for field in ("credential_expires_at", "last_authenticated_at", "expired_at"):
            if field in record:
                fact[field] = record[field]
        # The custom-sound stems this device reported holding: what the emit side
        # derives ``sound_custom_ready`` from. Read-only like the rest of this row.
        if "sound_cached" in record:
            fact["sound_cached"] = list(record["sound_cached"])
        facts.append(fact)
    return facts


def rotate_credentials(config_dir: Path, *, now: float | None = None) -> list[str]:
    """A relay-password rotation: every device's cookie dies at once.

    The machine-side half of ADR §4 path 3, and it is ONE action for the whole
    registry because the cookie key is derived from the password — rotating it
    invalidates every device's ``lop_mobile`` cookie simultaneously
    (``auth``'s module docstring). It writes ``expired_at`` and NEVER
    ``revoked_at``, which is the distinction §4 turns on: a rotation is not a
    decision about any device, the tokens are kept, and every device is welcome
    back the moment it authenticates (the register that follows a fresh login
    clears the marker).

    Every row gets the marker, including one already carrying a stronger one: the
    truth it records — this cookie died here — is true of all of them, and
    precedence (``revoked`` > ``unpaired`` > ``expired``) is what keeps each row's
    ANSWER stable. The returned ids are what the caller hands to the credential
    report, which is where §4 rule 2's "one credential-change event per rotation"
    is enforced — one event naming every device, never one per device.

    On the RADIENT route this is an outage rather than a lever (§4 path 3): the
    gateway signs with the password it read at construction, so until the
    connector restarts it signs with a STALE one and every device of that
    computer stops, a restart healing all of them. The account side is the lever
    there; this marker is still the honest machine-side record of what happened.
    """
    stamp = int(time.time() if now is None else now)
    with _LOCK:
        store = _load_store(config_dir)
        rotated: list[str] = []
        changed = False
        for record in store["devices"]:
            rotated.append(record["device_id"])
            if record.get("expired_at") == stamp:
                # Idempotent: a second rotation at the same instant writes nothing.
                continue
            # The marker ALONE, and no ``credential_live`` beside it. An earlier
            # revision also wrote the flag here, to stop the Settings list
            # rendering "live" beside an ``expired`` state — which was treating a
            # derived answer as a second stored fact, the exact drift review
            # round 1's AR-1 found between two renderers. ``credential_live_at``
            # answers False for a row carrying this marker (it outranks the
            # arithmetic), so the marker is the whole write and the stored flag
            # keeps meaning one thing: what the relay computed when it last saw
            # this device's cookie.
            record["expired_at"] = stamp
            changed = True
        if changed:
            _save(config_dir, store)
    return rotated


def list_devices(config_dir: Path, *, now: float | None = None) -> dict[str, Any]:
    """``GET /api/push/devices`` — the Settings list.

    Exactly the fields the ADR's shape names, ``environment`` and
    ``install_id`` excluded on purpose: the phone renders them nowhere, and the
    wire is a contract, not the store's dump. ``name`` is omitted when unknown
    (the repo's absence rule — a null would be a client-visible claim it must
    special-case; absence is the truth), and so are ``credential_live`` and
    ``last_authenticated_at`` on a row an earlier build wrote: this store will
    not invent a credential fact it does not hold.

    ``credential_live`` is the DERIVED answer (:func:`credential_live_at`), not
    the flag the record happens to hold (review round 1, AR-1 / QA Q-F1). The
    stored flag is what the relay computed when it last SAW the cookie, and the
    two part company exactly when it matters — a cookie that died with no keyed
    request since leaves ``credential_live: true`` on the row while the machine
    has stopped delivering, which is the case the ADR's heartbeat exists for. One
    reader rendering the stored value while the credential report derived would be
    one row read two ways, so both go through the one rule. The presence guard is
    widened to either credential field rather than to the flag alone: a row with an
    expiry and no stored flag still has a fact to report, and a row with NEITHER is
    an earlier build's and keeps omitting the key.

    That makes this function's answer a function of the CLOCK, which is the
    intent rather than a side effect: a lapse is derived from the cookie's own
    death, so the same store can render differently across a cookie's lifetime
    without anything having written to it. ``now`` is injectable for the same
    reason every other function here takes one.

    ``state`` and the response's ``precedence`` are ADR §4's one vocabulary: the
    state is :func:`device_state`'s answer on this row, and the precedence string
    is rendered from the same table the resolver walks. **No secret leaves here**
    — not the push token (never stored), not the per-device ``device_key`` (the
    response that mints it is the only place it appears), not the machine's
    operator key.

    Registration order, and a re-register updates in place, so a device's
    position does not move under a token rotation. READ-ONLY: nothing is
    written, so opening Settings cannot bump anything.
    """
    stamp = float(time.time() if now is None else now)
    with _LOCK:
        records = _load(config_dir)
    devices: list[dict[str, Any]] = []
    for record in records:
        # A superseded row is a dead identity of a device listed under its live
        # row (:func:`_supersede_locked`); rendering it is the 33-identical-rows
        # defect this marker exists to end.
        if record.get(SUPERSEDED_AT_FIELD):
            continue
        entry: dict[str, Any] = {
            "device_id": record["device_id"],
            "platform": record["platform"],
            "app_version": record["app_version"],
            "registered_at": record["registered_at"],
            "last_seen_at": record["last_seen_at"],
            "state": device_state(record),
        }
        if "name" in record:
            entry["name"] = record["name"]
        if "credential_live" in record or "credential_expires_at" in record:
            entry["credential_live"] = credential_live_at(record, stamp)
        if "last_authenticated_at" in record:
            entry["last_authenticated_at"] = record["last_authenticated_at"]
        if "operator_device_id" in record:
            entry["operator_device_id"] = record["operator_device_id"]
        # Always rendered, RESOLVED: unlike a credential fact, "absent" has a
        # defined answer here (all on), so the resolved switches are the truth
        # rather than an invented value.
        entry["preferences"] = resolved_preferences(record)
        devices.append(entry)
    return {"devices": devices, "precedence": PRECEDENCE}


def revoke(config_dir: Path, device_id: str, *, now: float | None = None) -> dict[str, Any]:
    """``DELETE /api/push/devices/{device_id}`` — REVOKE one device.

    A TOMBSTONE, not a row removal (ADR §4 rule 1): ``revoked_at`` is set and the
    row stays, which is what makes the revoke stick for the same ``install_id``
    instead of being undone by the app's next launch — the register route refuses
    a row carrying it. The cloud drops the token; **no token is stored here to
    drop** (module docstring), and nothing else in the record is touched, because
    the metadata is what the operator's Settings list renders while deciding
    whether to unrevoke.

    Idempotent in both directions an idempotent route needs to be: an id the
    registry does not hold stays ``{"ok": true}`` and nothing is written (the app
    retries this on sign-out, and a retry after a successful revoke must not read
    as a failure), and a second call for a row already tombstoned leaves the
    first tombstone's timestamp alone — the revoke happened once.

    Deliberately NOT scoped to "the caller's own device" — the relay's cookie is
    one operator for the whole computer, and the stolen-phone case (ADR §4) needs
    one device to be able to revoke another. SELF-TARGETING IS SAFE ON THIS ROUTE
    AND ONLY ON THIS ONE: a device that revokes itself can only reduce its own
    access, which is why the way BACK lives on a different route that this one
    cannot reach (:func:`unrevoke`).

    Refuses (raises) on a store it cannot read, even when the id is absent:
    "not in a store I cannot read" is not an answer this store is willing to
    give.
    """
    with _LOCK:
        store = _load_store(config_dir)
        record = _by_id(store["devices"], device_id)
        if record is not None and "revoked_at" not in record:
            record["revoked_at"] = int(time.time() if now is None else now)
            _save(config_dir, store)
    return {"ok": True}


def revoke_linked(
    config_dir: Path, operator_device_id: str, *, now: float | None = None
) -> list[str]:
    """Tombstone every push row linked to ``operator_device_id``; returns their ids.

    The unified revoke's second phase (design v2 §2.4), deliberately BEFORE the
    privileged anchor write: notifications stop the moment the person removes the
    phone, whether or not they finish the OS prompt. Same tombstone as :func:`revoke`.
    """
    stamp = int(time.time() if now is None else now)
    revoked: list[str] = []
    with _LOCK:
        store = _load_store(config_dir)
        for record in store["devices"]:
            if record.get("operator_device_id") == operator_device_id:
                if "revoked_at" not in record:
                    record["revoked_at"] = stamp
                revoked.append(str(record["device_id"]))
        if revoked:
            _save(config_dir, store)
    return revoked


def live_linked(config_dir: Path, operator_device_id: str) -> bool:
    """Whether any push row linked to ``operator_device_id`` is not tombstoned."""
    try:
        with _LOCK:
            records = _load(config_dir)
    except Exception:  # noqa: BLE001 - an unreadable store answers "unknown" as live
        return True
    return any(
        record.get("operator_device_id") == operator_device_id and "revoked_at" not in record
        for record in records
    )


def unrevoke(config_dir: Path, device_id: str, *, now: float | None = None) -> dict[str, Any]:
    """``POST /api/push/devices/{device_id}/unrevoke`` — the way back, operator only.

    THE ROUTE THAT CONSUMES THIS FUNCTION IS THE MACHINE'S, AND THAT IS THE
    POINT: a revoked phone holding a live cookie must not be able to clear its
    own tombstone (ADR §4's named worst failure), so the daemon refuses any
    caller that cannot present this machine's operator key before it gets here.
    This function is what the operator's surface calls once that gate has passed.

    It clears every RESTORABLE marker the row carries — ``revoked_at`` and/or
    ``unpaired_at``, the two different states with the two different refusals —
    and **restores no token and no credential**: ``credential_live`` and
    ``last_authenticated_at`` are left exactly as the last authenticated request
    wrote them, because the device must register again, and registering needs a
    live credential. A row carrying BOTH is restored in one act rather than left
    in a state nobody asked for: the operator's intent is "this device is welcome
    back", and stopping at the stronger marker would refuse its next
    registration under the weaker one, for a reason no one chose. A row with no
    restorable marker is a no-op that still answers ``ok``: there is nothing to
    restore, and the caller can read the state back from ``list``.

    ``expired_at`` is deliberately NOT among them, and the word "restorable" is
    doing real work above: a lapse is not a decision about this device, and its
    way back is the one every lapse has — sign in and register again, which is
    what clears that marker (ADR §4 rule 2). This route is the operator's lever
    over the two markers that ARE decisions, and widening it to the third would
    make it a lever over authentication it cannot perform.

    The CLI's result line names the STRONGEST marker the pre-verb state implies
    (``device_state``) — ``revoked`` → ``unrevoked …``, ``unpaired`` → ``cleared
    the unpaired marker on …``, ``expired`` → ``nothing to clear on …`` plus "it
    is expired, not revoked — signing in again is what resumes push", and no
    marker → ``nothing to clear on …`` — and its ``state:`` clause reports the
    outcome the read-back found. The line deliberately does NOT enumerate every
    marker it cleared: the strongest marker is what the row *was*, one row is one
    line, and a sentence listing two markers would describe it in two
    vocabularies at once (the mobile lane's round-1 note, decided as "the loop is
    right, the prose was not").

    Raises :class:`PushDeviceAbsent` for an id the registry does not hold. That is
    deliberately the opposite of :func:`revoke`'s leniency: "no such device" is
    something an operator command must be able to report, while a retried revoke
    must not report a failure it did not have.
    """
    with _LOCK:
        store = _load_store(config_dir)
        record = _by_id(store["devices"], device_id)
        if record is None:
            raise PushDeviceAbsent(device_id)
        cleared = False
        for marker in ("revoked_at", "unpaired_at"):
            if marker in record:
                del record[marker]
                cleared = True
        if cleared:
            _save(config_dir, store)
    return {"ok": True, "device_id": device_id}


# -- payload validation ---------------------------------------------------------


def _checked_registration(
    body: object, config_dir: Path | None = None, *, now: float | None = None
) -> dict[str, Any]:
    """One register body, field by field, strictly — or a refusal sentence.

    ``config_dir`` is the root whose issued certificates and revocations the push
    link is checked against; ``None`` (a caller with no root) refuses any link.
    """
    if not isinstance(body, dict):
        raise PushDeviceRefusal("a JSON object body is required")
    # Unknown keys refuse in BOTH directions — the register body like a stored
    # record, matching the projects routes' ``_selected`` (whose models are
    # ``extra="forbid"``): a typing slip in an identity field ("installID")
    # must read as a refusal, not as "admitted".
    unknown = sorted(set(body) - _REGISTER_FIELDS)
    if unknown:
        # The echo is BOUNDED (review round 2's N1, QA's Q2): the names are
        # caller-chosen, and an unbounded refusal body is a caller-controlled
        # surface — capped at the same width as every field on this route.
        names = ", ".join(unknown)[:MAX_FIELD_CHARS]
        raise PushDeviceRefusal(f"unknown field(s): {names}")
    platform = body.get("platform")
    if platform not in PLATFORMS:
        raise PushDeviceRefusal('platform must be "ios" or "android"')
    environment = body.get("environment")
    if environment not in ENVIRONMENTS:
        raise PushDeviceRefusal('environment must be "sandbox" or "production"')
    # Validated, then dropped — never persisted (module docstring, ADR §4). The
    # two failure modes stay distinct: an over-long token is not a missing one.
    token = body.get("token")
    if not isinstance(token, str) or not token.strip():
        raise PushDeviceRefusal("token is required")
    if len(token) > MAX_FIELD_CHARS:
        raise PushDeviceRefusal("token is too long")
    app_version = _checked_text(body.get("app_version"), "app_version")
    install_id = _install_id(body.get("install_id"))
    # ``name`` is device-local metadata only (a user-editable label): never used
    # for routing or matching, and it must never drift into carrying
    # conversation/machine session content. Blank means "no label given", which
    # the store records as absent.
    name = body.get("name")
    if name is None or (isinstance(name, str) and not name.strip()):
        name = None
    elif isinstance(name, str):
        name = _bounded(name.strip(), "name")
    else:
        raise PushDeviceRefusal("name must be a string when provided")
    preferences = body.get("preferences")
    if preferences is not None:
        preferences = _checked_preferences(preferences)
    return {
        "platform": platform,
        "environment": environment,
        "app_version": app_version,
        "install_id": install_id,
        "name": name,
        "operator_device_id": _checked_operator_link(
            body,
            install_id=install_id,
            platform=platform,
            token=token,
            config_dir=config_dir,
            now=time.time() if now is None else now,
        ),
        "preferences": preferences,
        PUSH_HANDLE_FIELD: push_handle_digest(token),
    }


def push_handle_digest(token: str) -> str:
    """The stored, equality-only stand-in for a push token (:data:`PUSH_HANDLE_FIELD`)."""
    return hashlib.sha256((PUSH_HANDLE_LABEL + token).encode("utf-8")).hexdigest()


def _supersede_locked(
    records: list[dict[str, Any]], current: dict[str, Any], stamp: int
) -> list[dict[str, Any]]:
    """Retire every OTHER row that is this installation under a stale id.

    One installation must be one row: Settings lists it once, and the cloud —
    which fans a computer's push out to every device it was told about —
    delivers to it once. ``current`` has just registered with its push handle;
    two kinds of row are retired against it, both on the same platform and
    both only when live or expired (a ``revoked``/``unpaired`` row is an
    operator's or the pairing's decision and is never rewritten here):

    1. a row carrying the SAME handle under another ``install_id`` — the same
       installation, which forked its id (:data:`PUSH_HANDLE_FIELD`);
    2. a row a pre-dedupe build wrote (no handle at all) whose device key was
       never presented (no ``last_authenticated_at``). That is the measured
       ghost: a client that could not read its install record could not have
       stored the key its registration minted either, so the key was never
       seen again. The sweep runs on the first register after the upgrade and
       then finds nothing, because every row written since carries a handle.
       Its one false positive is self-healing: a genuine other phone of the
       same platform that registered pre-upgrade and never presented its key
       is paused, and its next launch's register finds its own row by
       ``install_id`` and lifts both markers.

    Retiring sets ``expired_at`` (the marker delivery already honours, so the
    credential report tells the cloud "not live") plus
    :data:`SUPERSEDED_AT_FIELD` (hidden from ``list``). Retired rows are kept
    until :data:`CLOUD_IDLE_DROP_DAYS` after retirement — long enough for the
    report to have carried the change — and then dropped here.
    """
    platform = current["platform"]
    digest = current[PUSH_HANDLE_FIELD]
    for other in records:
        if other is current or other["platform"] != platform:
            continue
        if other.get(SUPERSEDED_AT_FIELD) or device_state(other) not in (
            STATE_LIVE,
            STATE_EXPIRED,
        ):
            continue
        handle = other.get(PUSH_HANDLE_FIELD)
        same_installation = handle == digest
        legacy_ghost = handle is None and "last_authenticated_at" not in other
        if same_installation or legacy_ghost:
            other[SUPERSEDED_AT_FIELD] = stamp
            other.setdefault("expired_at", stamp)
    horizon = stamp - CLOUD_IDLE_DROP_DAYS * 86400
    return [
        record
        for record in records
        if not (record.get(SUPERSEDED_AT_FIELD) and record[SUPERSEDED_AT_FIELD] < horizon)
    ]


_LINK_FIELDS = ("operator_device_id", "operator_cert", "operator_link_sig", "operator_link_at")


def _checked_operator_link(
    body: Mapping[str, Any],
    *,
    install_id: str,
    platform: str,
    token: str,
    config_dir: Path | None,
    now: float,
) -> str | None:
    """The proven operator device id for a push row, or ``None`` when none was offered.

    WHAT THE LINK PROVES, AND WHAT IT DOES NOT (round-1 R4/Q2/Q1). Four checks, all
    required, so a push row is tied to a paired phone only by the phone itself:

    1. ``operator_cert`` verifies under this computer's installed anchor and names
       exactly ``operator_device_id``. Certificates are PUBLIC (``GET
       /api/pair/{device_id}`` serves them), so this alone proves only that the
       operator once issued that id -- never that the caller is that phone.
    2. ``operator_link_sig`` is the DEVICE KEY's signature (DER P-256, the withdraw's
       pattern) over :func:`link_message` -- the id, this install, this platform and
       this token's hash -- under the certificate's own ``spki``. That is the proof of
       possession: another phone holding a fetched certificate cannot produce it.
    3. ``operator_link_at`` is within ``LINK_SKEW_S`` of now, so a captured body
       cannot be replayed later (e.g. after a revoke) to re-link.
    4. The id is one THIS computer issued (its certificate is still stored here) and
       is not revoked (``devices.is_revoked``: the local record or the anchor). A
       revoked phone keeps a certificate that still verifies, so without this a
       re-register on launch would flip its row from ``revoked`` back to ``removing``.

    A link offered without a valid proof refuses the registration rather than silently
    registering unlinked, so the app learns its link did not take.
    """
    offered = [field for field in _LINK_FIELDS if body.get(field) is not None]
    if not offered:
        return None
    device_id = body.get("operator_device_id")
    certificate = body.get("operator_cert")
    signature_hex = body.get("operator_link_sig")
    at = body.get("operator_link_at")
    if (
        not isinstance(device_id, str)
        or not isinstance(certificate, str)
        or not isinstance(signature_hex, str)
        or isinstance(at, bool)
        or not isinstance(at, int)
    ):
        raise PushDeviceRefusal(
            "operator_device_id needs operator_cert, operator_link_sig and operator_link_at"
        )
    if abs(now - at) > LINK_SKEW_S:
        raise PushDeviceRefusal("operator_link_at is outside the accepted clock window")
    from local_operator.operator import devices
    from local_operator.operator.trust import load_anchor
    from local_operator.operator.verify import (
        read_device_cert,
        verify_device_cert,
        verify_signature,
    )

    refused = "operator_cert does not prove operator_device_id on this computer"
    parsed = read_device_cert(certificate)
    loaded = load_anchor()
    if (
        parsed is None
        or parsed.device_id != device_id
        or not loaded.usable
        or loaded.anchor is None
        or verify_device_cert(
            certificate, operator_spki=loaded.anchor.spki, now=int(now), parsed=parsed
        )
        is None
    ):
        raise PushDeviceRefusal(refused)
    if (
        config_dir is None
        or devices.read_device(config_dir, device_id) is None
        or devices.is_revoked(config_dir, device_id)
    ):
        raise PushDeviceRefusal("operator_device_id is not a phone paired with this computer")
    try:
        signature = bytes.fromhex(signature_hex) if len(signature_hex) <= 512 else b""
    except ValueError:
        signature = b""
    message = link_message(
        at=at,
        operator_device_id=device_id,
        install_id=install_id,
        platform=platform,
        token=token,
    )
    if not signature or not verify_signature(
        spki=parsed.spki, message=message, signature=signature
    ):
        raise PushDeviceRefusal("operator_link_sig is not this device's signature")
    return device_id


def _checked_preferences(value: object) -> dict[str, Any]:
    """The register body's ``preferences``: an object of known bool switches.

    Strict like the body around it: a non-object, an unknown key (echoed
    BOUNDED, the same rule as the body's own unknown-field refusal) or a
    non-bool value refuses the whole register. A BOOLEAN key the app left out
    is stored resolved to ``True``, so the row always holds every switch.

    An ENUM key (ADR 0009) is stored only when the app SENT it (review round 1,
    m3): absent already resolves to its default (:func:`resolved_preferences`),
    and writing the default would put a key a pre-1b build does not know into
    every row, which that build's ``_validated_record`` refuses wholesale on a
    rollback, taking every registry route down with it.
    """
    if not isinstance(value, dict):
        raise PushDeviceRefusal("preferences must be an object when provided")
    unknown = sorted(str(key) for key in set(value) - set(PREFERENCE_KEYS))
    if unknown:
        names = ", ".join(unknown)[:MAX_FIELD_CHARS]
        raise PushDeviceRefusal(f"unknown preferences field(s): {names}")
    for key, flag in value.items():
        if _valid_preference(key, flag):
            continue
        if key in ENUM_PREFERENCES:
            # ADR 0009: per key, so an enum outside its set is refused (422)
            # rather than stored as something the worker would have to guess at.
            allowed = ", ".join(ENUM_PREFERENCES[key])
            raise PushDeviceRefusal(f"preferences.{key} must be one of: {allowed}")
        raise PushDeviceRefusal(f"preferences.{key} must be true or false")
    return {
        key: value.get(key, PREFERENCE_DEFAULTS[key])
        for key in PREFERENCE_KEYS
        if key not in ENUM_PREFERENCES or key in value
    }


def _install_id(value: object) -> str:
    """The register body's ``install_id``: a UUID, canonicalised.

    ADR §3.1 spells the field "<uuid, minted once and kept in the keystore>".
    Parsed rather than pattern-matched, and re-spelled canonically (lowercase,
    hyphenated) so a case variant of the same UUID — iOS spells them uppercase
    by default — cannot fork one device into two ``(install_id, platform)``
    identities; such a fork would defeat the idempotency this slice rests on.
    """
    if not isinstance(value, str) or not value.strip():
        raise PushDeviceRefusal("install_id is required")
    if len(value.strip()) > MAX_FIELD_CHARS:
        raise PushDeviceRefusal("install_id is too long")
    try:
        return str(uuid.UUID(value.strip()))
    except ValueError as exc:
        raise PushDeviceRefusal("install_id must be a UUID") from exc


def _checked_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PushDeviceRefusal(f"{field} is required")
    return _bounded(value.strip(), field)


def _bounded(value: str, field: str) -> str:
    if len(value) > MAX_FIELD_CHARS:
        raise PushDeviceRefusal(f"{field} is too long")
    return value


def _find(records: list[dict[str, Any]], install_id: str, platform: str) -> dict[str, Any] | None:
    """The record this registration identifies, if any — the idempotency key.

    Matched on the PARSED UUID, not the stored spelling (review round 2's M1,
    QA's Q1): ``_validated_record`` accepts any spelling a writer could have
    stored — this store never rewrites on read — and a build before the
    canonicalisation landed stored the caller's spelling verbatim, so an
    uppercase record is a shape that exists on disk. Comparing strings there
    forked one phone into two rows on the next launch; identities cannot fork.
    Both sides are guaranteed parseable: the incoming value by ``_install_id``,
    the stored one by ``_validated_record``.
    """
    identity = uuid.UUID(install_id)
    for record in records:
        if record["platform"] == platform and uuid.UUID(record["install_id"]) == identity:
            return record
    return None


def _by_id(records: list[dict[str, Any]], device_id: str) -> dict[str, Any] | None:
    """The row this ``device_id`` names, or None. First match wins.

    A duplicate id is a shape only a foreign or hand-edited file can produce
    (this store never mints one twice), and the operators' routes act on the row
    they can see first rather than refusing the whole command over it.
    """
    for record in records:
        if record["device_id"] == device_id:
            return record
    return None


def _prune_locked(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the least-recently-seen records past ``MAX_DEVICE_ENTRIES``.

    ``SeenStore._bound_locked``'s discipline: prune on the write path, so a
    caller-side bug that mints a fresh ``install_id`` per launch cannot grow
    the store or the Settings payload without limit. The ranking is
    ``last_seen_at`` (``registered_at`` breaks ties): every healthy
    re-register refreshes its record, so a recently-active device is the LAST
    thing this can touch, and ghosts from a broken caller age out as newer
    registrations push in. Firing at all already means something upstream is
    wrong — no bound can drop rows otherwise — so least-harm is the most this
    can do, and it beats growth. The caller holds ``_LOCK``.
    """
    excess = len(records) - MAX_DEVICE_ENTRIES
    if excess <= 0:
        return records
    ranked = sorted(records, key=lambda record: (record["last_seen_at"], record["registered_at"]))
    # Exactly `excess` RECORDS leave, selected by position — never by
    # `device_id` VALUE: duplicate ids (only a foreign or hand-edited file can
    # produce them; this store never mints one twice) would otherwise cost
    # BOTH twin rows for one slot, over-pruning past the bound. `SeenStore`'s
    # bound pops `ranked[:excess]` off unique dict keys; a list has no such
    # key, so object identity is the selector that cannot collapse
    # equal-looking records, and the survivors keep their original order.
    doomed = {id(record) for record in ranked[:excess]}
    return [record for record in records if id(record) not in doomed]


# -- the file -------------------------------------------------------------------


def _load(config_dir: Path) -> list[dict[str, Any]]:
    """The stored records, validated; ``[]`` when the store does not exist yet.

    The record list alone, for a reader that has no business with the store's
    other key — :func:`_load_store` is the whole file, and it owns the refusal
    rule both callers share.
    """
    return _load_store(config_dir)["devices"]


def _load_store(config_dir: Path) -> dict[str, Any]:
    """The whole store, validated: ``{"devices": [...], "operator_key": ...}``.

    Everything else — an unreadable file, JSON that does not parse, a shape
    this build does not know — refuses with :class:`PushRegistryCorrupt` rather
    than degrading, per the module docstring. There is no "best effort" read:
    an empty answer for a file that exists and cannot be read is the one answer
    that silently loses devices.

    ``operator_key`` is present only when the store holds one (a store this
    build wrote, or one it has since minted for; an older store simply has
    none). The returned dict is what a writer mutates and hands to :func:`_save`,
    so the key survives every rewrite — which is what makes "minted once" true.
    """
    path = store_path(config_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"devices": []}
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PushRegistryCorrupt(
            f"push device registry cannot be read ({exc}); refusing to treat it as empty"
        ) from exc
    if (
        not isinstance(raw, dict)
        or "devices" not in raw
        or not set(raw) <= _STORE_FIELDS
        or not isinstance(raw["devices"], list)
    ):
        raise PushRegistryCorrupt(
            "push device registry has an unexpected shape; refusing to rewrite it"
        )
    store: dict[str, Any] = {
        "devices": [_validated_record(entry, index) for index, entry in enumerate(raw["devices"])]
    }
    if OPERATOR_KEY_FIELD in raw:
        key = raw[OPERATOR_KEY_FIELD]
        if not isinstance(key, str) or not key or len(key) > MAX_FIELD_CHARS:
            raise PushRegistryCorrupt(
                "push device registry has an invalid operator key; refusing to rewrite it"
            )
        store[OPERATOR_KEY_FIELD] = key
    return store


def _validated_record(entry: object, index: int) -> dict[str, Any]:
    """One stored record, validated strictly in both directions.

    A record MISSING a required field cannot answer idempotency; a record
    carrying a field this build does not know would be silently DROPPED by the
    next save — the silent repair this store refuses. So the canonical shape is
    the only shape that round-trips, and anything else refuses the store.
    """
    if not isinstance(entry, dict):
        raise PushRegistryCorrupt(
            f"push device registry record {index} is not an object; refusing to rewrite it"
        )
    unknown = sorted(set(entry) - _RECORD_FIELDS)
    missing = sorted(_REQUIRED_RECORD_FIELDS - set(entry))
    if unknown or missing:
        raise PushRegistryCorrupt(
            f"push device registry record {index} is not a record this build wrote"
            f" (missing {missing}, unknown {unknown}); refusing to rewrite it"
        )
    if entry["platform"] not in PLATFORMS:
        raise PushRegistryCorrupt(
            f"push device registry record {index} has an invalid platform; refusing to rewrite it"
        )
    if entry["environment"] not in ENVIRONMENTS:
        raise PushRegistryCorrupt(
            f"push device registry record {index} has an invalid environment;"
            " refusing to rewrite it"
        )
    for field in (
        "device_id",
        "app_version",
        "install_id",
        "name",
        "device_key",
        "operator_device_id",
        PUSH_HANDLE_FIELD,
    ):
        if field not in entry:
            continue
        value = entry[field]
        if not isinstance(value, str) or not value or len(value) > MAX_FIELD_CHARS:
            raise PushRegistryCorrupt(
                f"push device registry record {index} has an invalid {field};"
                " refusing to rewrite it"
            )
    # The identity is a UUID by contract (ADR §3.1). Any stored spelling is
    # accepted — normalising on read would be a rewrite, which this store never
    # does — but a non-UUID install_id is not a record this build can produce.
    try:
        uuid.UUID(entry["install_id"])
    except ValueError as exc:
        raise PushRegistryCorrupt(
            f"push device registry record {index} has an invalid install_id;"
            " refusing to rewrite it"
        ) from exc
    for field in ("registered_at", "last_seen_at"):
        value = entry[field]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise PushRegistryCorrupt(
                f"push device registry record {index} has an invalid {field};"
                " refusing to rewrite it"
            )
    # The three state markers and the credential's own timestamp are written by
    # THIS build, so they are optional (an earlier build's record has none) and
    # validated only when present. A bool is refused alongside a non-int: it is
    # an ``int`` to Python and it is not a timestamp anybody wrote.
    for field in (
        "expired_at",
        "unpaired_at",
        "revoked_at",
        "last_authenticated_at",
        "credential_expires_at",
        SUPERSEDED_AT_FIELD,
    ):
        if field not in entry:
            continue
        value = entry[field]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise PushRegistryCorrupt(
                f"push device registry record {index} has an invalid {field};"
                " refusing to rewrite it"
            )
    if "sound_cached" in entry and not _valid_sound_cached(entry["sound_cached"]):
        raise PushRegistryCorrupt(
            f"push device registry record {index} has an invalid sound_cached;"
            " refusing to rewrite it"
        )
    if "preferences" in entry:
        stored = entry["preferences"]
        # An enum key holding a STRING this build does not know is readable,
        # not corrupt (review round 1, m3): a later build may have added the
        # value before a rollback, and ``resolved_preferences`` resolves it to
        # the key's default. Refusing it would refuse every registry route.
        if (
            not isinstance(stored, dict)
            or set(stored) - set(PREFERENCE_KEYS)
            or not all(
                isinstance(flag, str) if key in ENUM_PREFERENCES else _valid_preference(key, flag)
                for key, flag in stored.items()
            )
        ):
            raise PushRegistryCorrupt(
                f"push device registry record {index} has invalid preferences;"
                " refusing to rewrite it"
            )
    if "credential_live" in entry and not isinstance(entry["credential_live"], bool):
        raise PushRegistryCorrupt(
            f"push device registry record {index} has an invalid credential_live;"
            " refusing to rewrite it"
        )
    return dict(entry)


def _save(config_dir: Path, store: dict[str, Any]) -> None:
    """Atomic 0600 write of the whole store: temp file in the same directory, then replace.

    The replace guarantees a reader sees the old file or the new one, never a
    half-written one, and the chmod lands BEFORE the replace so the store is
    never briefly world-readable. Failures propagate: unlike the seen store,
    whose verdicts stay correct in memory, a register/revoke verdict must
    not be reported as accepted when the disk never got it.

    The WHOLE store is written, not just the records, on purpose: the machine's
    operator key lives in this file, so a rewrite that took only the device list
    would drop the key the operators-only route checks.
    """
    path = store_path(config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{PUSH_DEVICES_STORE_NAME}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(store, handle, separators=(",", ":"))
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
