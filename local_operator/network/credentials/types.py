"""The credential broker's vocabulary: keys, grants, refusals, placement rows.

STDLIB ONLY AT IMPORT (``network/credentials/__init__.py`` states the rule): the
relay imports the credentials package at construction, and nothing on that path
may pull the provider auth store. Everything here is a name or a plain data
holder, so the whole broker protocol can be reasoned about — and tested — without
an ``auth.db`` in sight.

THREE FACTS THIS MODULE EXISTS TO PIN, each a decision rather than a spelling:

* **A credential KEY is not a provider name.** A provider login keys on the
  provider (``openai``); an MCP grant keys on the server URL (``mcp:<url>``),
  because one provider row per MCP server is what ``mcp/auth.py`` already stores
  (``provider='mcp-oauth'``, ``identity_key=<server_url>``). Collapsing those into
  one namespace would let an MCP server's placement shadow a provider's, which is
  the kind of collision that serves the wrong account rather than refusing.
* **A brokered credential has a SYNTHETIC id, and it is NEGATIVE.** The session
  path calls about twenty ``AuthStore`` methods, many keyed by ``credential_id``
  (build plan §0 finding 5 — the design's three-protocol wrapper was too narrow
  for the real call sites). A borrowed credential has no row on the borrower, so
  it needs an id that is stable for a turn, usable as a dict/list key, and
  **impossible for a real row to have**: SQLite's ``INTEGER PRIMARY KEY`` assigns
  from 1 upward, so every negative integer is unreachable by construction. That is
  the whole safety argument for the synthetic id, and
  :func:`synthetic_credential_id` is its only home.
* **The refusal codes are CLOSED and carry the requester's behaviour.** The design
  keys the requester's reaction on the code and never on the sentence (§3.2), so
  the code set and its cache TTLs live together in one table below: a code added
  without a TTL would make the borrower guess, which is how a refusal storm starts.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
import zlib
from collections.abc import Mapping
from typing import Any, Literal

from local_operator.providers.account_selection_trace import SelectionExplanation

# ---------------------------------------------------------------------------
# Op names and the two legs
# ---------------------------------------------------------------------------

#: Leg 1 (runtime → its own relay), control-socket ops. Named ``credential_*``
#: rather than ``net_*``: the ``net_*`` names are the peer-scope vocabulary, and
#: the rule (``relay.py``'s control-handler comment) is that a reader can tell
#: from the frame alone which boundary it crossed. These are declared in P0's
#: ``types.LOCAL_OPS`` and registered here.
LOCAL_CREDENTIAL_OPS: tuple[str, ...] = (
    "credential_grant",
    "credential_catalogue",
    "credential_report",
    # One frame of a git or merge request operation, for the device that runs it
    # (``credentials/forge``). Local: the link to that device lives in the relay.
    "credential_forge",
    "credential_placement",
    # The revoke half of the mint-revoke contract (github adapter, F4): the CLI
    # asks THIS device's relay to DELETE the outstanding GitHub tokens for one
    # ``(key, holder)`` immediately. A local op for the usual reason — the
    # broker (and its in-memory mint registry) lives in the relay process, and
    # the CLI that ran ``credential revoke`` is a different process.
    "credential_revoke",
    # The member-side repair pull (mesh-mcp-credentials.md §4): the CLI asks
    # THIS device's relay to pull one copy from its owner NOW, and answers
    # ``{ok, state, code}``. Local for the same reason as the rest of the
    # family — the pull needs a link, and the link lives in the relay.
    "credential_sync_pull",
    # The share push (``share_push``): ``credential share`` asks THIS device's relay
    # to hand the row it just wrote to the new holder over the relay's own link.
    "credential_share_push",
    # The renewal claim (mesh-credential-renewal §B.3 R3): an owner PROCESS about to
    # present a lent login's refresh token asks THIS device's relay to ask the
    # renewing node first; and, after it renewed, to push the new pair to that node.
    "credential_claim",
    "credential_lend_push",
)

#: Leg 2 (relay → owner relay). ONE peer op with a ``kind`` discriminator, as the
#: transport document reserves it: the capability model authorises per op, so four
#: peer ops would mean four capability rows for one authority.
PEER_BROKER_OP = "net_broker"

#: The capability the transport's chokepoint requires for :data:`PEER_BROKER_OP`
#: (``types.OP_CAPABILITY``). Restated here so the broker's own refusal sentence
#: can name what the peer is missing without importing the relay.
BROKER_CAPABILITY = "broker_credential"

#: Advertised in hello/welcome ``caps``. A peer that does not advertise it answers
#: ``unknown op``, which the client maps to ``unsupported`` rather than retrying.
BROKER_CAP_STRING = "credential-broker-v1"

#: Advertised BESIDE :data:`BROKER_CAP_STRING`, and it is an ADVERTISEMENT, never
#: an authorisation (design §3.7b). It exists for one reason: an owner on the
#: pre-delegation build answers an unknown kind with ``internal``
#: (``owner.on_broker``'s else-branch), which the client classifies as
#: *transient* — so a node that sent ``refresh_take`` blind would retry it forever
#: and look like a flaky network. The client gates the whole feature on this
#: string instead and never parses the reply to find out.
REFRESH_CAP_STRING = "credential-refresh-v1"

#: The ``kind`` discriminator on a :data:`PEER_BROKER_OP` frame.
#:
#: ``refresh_take`` (node → owner) asks for the material under a signed
#: delegation; ``refresh_return`` (node → owner, three frames) is the handback.
#: Two kinds, no new op and no new capability row (§7.10's rule, unchanged).
BrokerKind = Literal[
    "grant",
    "report",
    "placement",
    "refresh_take",
    "refresh_return",
    "renewal_claim",
    "renewal_push",
    "forge_describe",
    "forge_start",
    "forge_poll",
    "forge_chunk_put",
    "forge_chunk_get",
    "forge_cancel",
]
#: ``renewal_claim`` / ``renewal_push`` (owner -> renewing node, design
#: mesh-credential-renewal §B.3 R3): "are you renewing?" and "here is the pair I just
#: renewed". Gated on ``renewal.RENEWAL_CAP_STRING`` by the sender.
#: The borrower → owner kinds of the forge workers (``forge/``). They run an operation on
#: the owner and return its result; no reply ever carries a credential.
FORGE_KINDS: frozenset[str] = frozenset(
    {
        "forge_describe",
        "forge_start",
        "forge_poll",
        "forge_chunk_put",
        "forge_chunk_get",
        "forge_cancel",
    }
)
BROKER_KINDS: frozenset[str] = FORGE_KINDS | frozenset(
    {
        "grant",
        "report",
        "placement",
        "refresh_take",
        "refresh_return",
        "renewal_claim",
        "renewal_push",
    }
)

#: The three ``sub`` messages of the ordered handback (design §3.3 Rule A).
#: Each is safe to lose: an intent carries no material, an ack is the owner's
#: promise not to POST, and the last frame is the only one that moves the token —
#: sent AFTER the node has wiped its own copy (wipe-then-send, never the reverse).
REFRESH_RETURN_ACTS: tuple[str, ...] = ("intent", "ack", "done")

# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

MCP_KEY_PREFIX = "mcp:"


def credential_key_for_provider(provider: str) -> str:
    """The placement key for a provider login. Identity, so it is spelled once."""
    return provider


def credential_key_for_mcp(server_url: str) -> str:
    return f"{MCP_KEY_PREFIX}{server_url}"


def is_mcp_key(key: str) -> bool:
    return key.startswith(MCP_KEY_PREFIX)


def mcp_url_from_key(key: str) -> str:
    """The server URL inside an ``mcp:<url>`` key. Raises on a non-MCP key.

    Raising rather than returning ``""``: a caller that asked for the URL of a
    provider key has a bug, and an empty string would send it on to fetch a
    credential for the empty URL.
    """
    if not is_mcp_key(key):
        raise ValueError(f"{key!r} is not an mcp:<url> placement key")
    return key[len(MCP_KEY_PREFIX) :]


#: The placement-key namespace for the ENCRYPTED SECRET STORE (design class 2):
#: ``secret:<NAME>``, one key per ``lop secret`` row. Prefixed for the same reason
#: ``mcp:<url>`` is (module docstring): a store secret named ``openai`` must not
#: collide with the provider placement ``openai`` — one placement entry per key,
#: and a collision would serve the wrong thing rather than refusing.
SECRET_KEY_PREFIX = "secret:"

#: The placement ``kind`` for a class-2 secret (design ``mesh-consent-provisioning``
#: §2.1 row 2). Spelled without the provider classes' ``-static``/``-rotating``
#: suffix on purpose: this class's copy policy is per KEY (the needs-list ∪
#: ``sync`` marks, §4.2), not a per-kind default.
SECRET_KIND = "store-secret"


def credential_key_for_secret(name: str) -> str:
    """The placement key for an encrypted-store secret. Identity, spelled once."""
    return f"{SECRET_KEY_PREFIX}{name}"


def is_secret_key(key: str) -> bool:
    return key.startswith(SECRET_KEY_PREFIX)


def secret_name_from_key(key: str) -> str:
    """The secret NAME inside a ``secret:<name>`` key. Raises on a non-secret key.

    Raising rather than returning ``""`` for the reason the MCP sibling states in
    this module: a caller that asked for the name of a provider key has a bug, and
    an empty string would march it on to look up the empty secret.
    """
    if not is_secret_key(key):
        raise ValueError(f"{key!r} is not a secret:<name> placement key")
    return key[len(SECRET_KEY_PREFIX) :]


#: ``forge:<worker>``: the switch for one configured forge worker (``forge/workers.py``).
#: Its holder rows are the whole authority; nothing is lent under it.
FORGE_KEY_PREFIX = "forge:"
FORGE_KIND = "forge-worker"


def credential_key_for_forge(name: str) -> str:
    """The placement key for a forge worker. Identity, spelled once."""
    return f"{FORGE_KEY_PREFIX}{name}"


def is_forge_key(key: str) -> bool:
    return key.startswith(FORGE_KEY_PREFIX)


def forge_name_from_key(key: str) -> str:
    """The worker name inside a ``forge:<name>`` key. Raises on any other key."""
    if not is_forge_key(key):
        raise ValueError(f"{key!r} is not a forge:<worker> placement key")
    return key[len(FORGE_KEY_PREFIX) :]


def lent_forge_key(key: str, owner_device: str) -> str:
    """Where a borrower keeps ANOTHER device's row for ``key``.

    Worker names are chosen on each lending device, so two devices can use the same one. By
    name alone the first to send a row would shut the other out.
    """
    return f"{key}@{owner_device}"


def split_lent_forge_key(key: str) -> tuple[str, str]:
    """``(key as its owner knows it, owner device)``; the device is ``""`` for an own key."""
    own, _, device = key.partition("@")
    return own, device


def is_device_scoped_key(key: str) -> bool:
    """Whether ``key`` can only be shared with a whole device, never with one session.

    True for the GitHub credential and every forge worker: neither has a session identity
    the owner could check, so a session-scoped row would claim a limit nobody enforces.
    """
    from local_operator.network.credentials.github import is_github_key

    return is_github_key(key) or is_forge_key(key)


# ---------------------------------------------------------------------------
# Device-bound providers
# ---------------------------------------------------------------------------

#: Providers whose grants are bound to the DEVICE that made them, and can
#: therefore never be brokered (build plan §0 finding 7; cut line unsafe item 1).
#:
#: Kimi signs every inference call with the local device fingerprint
#: (``providers/clients.py`` → ``kimi_common_headers()`` →
#: ``oauth/kimi.py get_or_create_device_id``). A borrower replaying the owner's
#: access token presents it with ITS OWN fingerprint, which is a different
#: device's token being used by this one — the case the design itself calls
#: never. Refused by NAME rather than by a heuristic, because a heuristic that
#: missed would broker it silently.
#:
#: Bedrock is refused for a different reason with the same consequence: its
#: stored "key" is a connection DESCRIPTOR (``bedrock://profile?name=dev``,
#: ``bedrock://access-key?ref=BEDROCK_SECRET_...``) that only means something
#: on this device — it names a local ~/.aws profile, a local encrypted-store
#: ref or this host's ambient AWS role. Lending it would hand a borrower a
#: string that resolves to nothing (or, worse, to the BORROWER's own AWS
#: identity under the owner's label).
#: Google AI Ultra's refresh token is bound to the enrolled DPoP key. Neither
#: proof key nor bearer may be exported through the mesh; sign in on that device.
DEVICE_BOUND_PROVIDERS: frozenset[str] = frozenset({"kimi", "bedrock", "google-ai-ultra"})


def is_device_bound_provider(provider: str) -> bool:
    """Whether ``provider`` resolves to a login that must never be brokered.

    A login flavour is not a new credential security domain: ``kimi-wechat``
    aliases the same non-portable ``kimi`` row, so comparing the requested raw
    id would let an authorized broker lend exactly what ``kimi`` refuses. The
    registry import is local because this module is the relay's stdlib-only
    import boundary; MCP URLs and secret names are not provider ids and never
    reach that registry.
    """
    if not provider or provider.startswith((MCP_KEY_PREFIX, SECRET_KEY_PREFIX, FORGE_KEY_PREFIX)):
        return False
    if provider.startswith("plugin:"):
        # Built-in plugin OAuth accounts (Google Workspace, Microsoft 365) are
        # user-account grants bound to the device that signed in and must never
        # be offered or brokered over mesh credential pairing. Checked before
        # importing the provider registry to preserve the stdlib-only boundary.
        return True
    from local_operator.providers.registry import credential_provider_id

    return credential_provider_id(provider) in DEVICE_BOUND_PROVIDERS


def device_bound_refusal(provider: str) -> str:
    """The sentence for a device-bound refusal, naming the local remedy."""
    return (
        f"{provider} logins are bound to the device that made them, so this one "
        f"cannot be lent to another device; run 'lop login {provider}' on the "
        "device that needs it"
    )


# ---------------------------------------------------------------------------
# Numbers that arrive from a peer
# ---------------------------------------------------------------------------

#: The longest a PEER's number may make this device wait before asking again (ms).
#: It is the longest refusal TTL this module chooses for itself (``revoked``,
#: ``not_a_holder`` …), so no peer can hold a borrower silent for longer than the
#: borrower's own worst case — a 10**18 "retry after" was otherwise a refusal cached
#: for the life of the process.
MAX_PEER_RETRY_AFTER_MS = 300_000


#: The largest number a peer may send for ANY field (``2**53``): the biggest integer a
#: JSON number keeps exactly in every implementation, and far above any real value
#: here (a millisecond timestamp is ~1.8e12). A value above it is not one this
#: protocol produces, so it is treated as over the cap rather than trusted.
PEER_NUMBER_CEILING = 2**53


def peer_number(value: Any, *, default: float = 0, maximum: float | None = None) -> float:
    """A number a PEER sent, or ``default`` — total for anything JSON can decode.

    NOT PYTHON-TOTAL (review round 5, NIT 1): an ``int`` SUBCLASS with a raising
    ``__lt__``/``__gt__`` propagates out of the comparisons below. ``json.loads``
    cannot build one, so every peer byte this function exists to validate is covered;
    the narrower claim is written down rather than the broad one, because an overstated
    contract is how the next reader stops checking.

    WHY THIS EXISTS (QA round 2, and review round 2 m1 before it): every numeric field
    on a broker frame, a grant, a refusal or a pulled placement document was read with
    a bare ``int(...)``/``float(...)``, so one ``"abc"`` from a peer (or a build that
    spells a field differently) raised ``ValueError`` in the handler — the reply came
    back ``null`` and the borrower read a crash as "owner offline". The boundary is
    where a value stops being the peer's claim and becomes this device's input, so it
    is validated HERE, once, for every field.

    AN ``int`` NEVER GOES THROUGH ``float`` (review round 4, R4-M1 and R4-n1).
    ``json.loads`` turns a 309-digit number into an ``int``, and ``float()`` of that
    raises ``OverflowError`` — which is not ``ValueError``, so it escaped every caller
    and brought the ``null`` reply back. Comparing ints as ints also keeps them exact:
    the float round-trip turned ``2**53 + 1`` into ``2**53``.

    Accepted: a finite ``int``/``float`` or a numeric string in ``[0, 2**53]``. A
    ``bool``, a container, ``NaN``, an infinity, a negative number or anything
    unparseable yields ``default``. A value over ``maximum`` — or over
    :data:`PEER_NUMBER_CEILING` — yields ``maximum`` when the field has one (a clamp,
    so an over-long retry becomes the LONGEST allowed, never the shorter default) and
    ``default`` when it has none (every such field's default is its fail-safe: an
    expired grant, the floor revision, epoch 0).
    """
    if isinstance(value, bool) or value is None:
        return default
    number: int | float
    if isinstance(value, (int, float)):
        number = value
    elif isinstance(value, str):
        text = value.strip()
        try:
            # An integer string parses as an int, exactly; only a non-integer string
            # takes the float path (where "1e400" is ``inf`` and refused below).
            number = int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                return default
    else:
        return default
    if isinstance(number, float) and not math.isfinite(number):
        # A NON-FINITE VALUE IS OVER THE CAP, NOT GARBAGE (review round 5, R5-m1).
        # ``1e999`` decodes to ``inf``, and ``nan``/``-inf`` are equally unbounded, so
        # they take the same branch as any other over-cap number — the clamp where the
        # field has one, the fail-safe default where it has none. Falling to the
        # default instead SHORTENED the backoff this cap exists to bound: an ``inf``
        # retry became the 60 s default rather than the 300 s ceiling.
        return maximum if maximum is not None else default
    if number < 0:
        # A real negative is a peer's own typo for a small number, not an unbounded
        # one, so it takes the default. ``-inf`` never reaches here (above).
        return default
    if number > PEER_NUMBER_CEILING or (maximum is not None and number > maximum):
        return maximum if maximum is not None else default
    return number


def peer_int(value: Any, *, default: int = 0, maximum: int | None = None) -> int:
    """:func:`peer_number` for a field the protocol defines as an integer.

    ``int()`` of the result cannot overflow: :func:`peer_number` returns nothing above
    :data:`PEER_NUMBER_CEILING`, and it is already finite.
    """
    return int(peer_number(value, default=default, maximum=maximum))


#: The most row ids one grant ask may hide (``exclude_credential_ids``). ONE
#: definition, read by both legs (``credentials._LocalOps.grant`` and the owner's
#: broker): a device has a handful of logins per provider, so the cap only bounds
#: what a garbled or hostile frame can make the owner iterate.
MAX_EXCLUDED_CREDENTIAL_IDS = 32


def peer_credential_ids(value: Any) -> tuple[int, ...]:
    """A peer's ``exclude_credential_ids``: real positive ints, de-duplicated, capped.

    STRICTER THAN :func:`peer_int` ON PURPOSE (QA round 1, Q4). A row id is an
    identity, not a quantity: ``"1"`` or ``1.9`` is not a spelling of row 1 any
    honest client produces (it sends ``sorted({int})``), so coercing it would only
    let a garbled frame hide a row nobody named. ``bool`` is refused because it is
    an ``int`` in Python. The cap applies AFTER filtering, so junk entries cannot
    crowd real ids out of the first :data:`MAX_EXCLUDED_CREDENTIAL_IDS`. Anything
    dropped costs at most one more 429 — the list only ever narrows what is lent.
    """
    if not isinstance(value, list):
        return ()
    ids = sorted(
        {
            item
            for item in value
            if type(item) is int and 0 < item <= PEER_NUMBER_CEILING  # noqa: E721 — exact int
        }
    )
    return tuple(ids[:MAX_EXCLUDED_CREDENTIAL_IDS])


def peer_affinity(value: Any) -> tuple[int, int] | None:
    """A peer's ``affinity`` anchor: ``(account_id, account_created_at)`` or ``None``.

    The same strictness as :func:`peer_credential_ids`, for the same reason: both
    numbers are an IDENTITY (an owner row and its immutable creation stamp), so a
    coerced ``"1"`` or ``1.0`` is not one an honest borrower sends. Anything
    malformed reads as "no anchor", which is the pre-affinity lend \u2014 the
    anchor is only ever a preference among rows the peer may already be lent.
    """
    if not isinstance(value, dict):
        return None
    account_id = value.get("account_id")
    created_at = value.get("account_created_at")
    if not (
        isinstance(account_id, int)
        and isinstance(created_at, int)
        and not isinstance(account_id, bool)
        and not isinstance(created_at, bool)
        and 0 < account_id <= PEER_NUMBER_CEILING
        and 0 < created_at <= PEER_NUMBER_CEILING
    ):
        return None
    return (account_id, created_at)


#: The largest list one ``Grant.narrowing`` entry may carry across the peer
#: boundary. Equal to ``github.MAX_DESIGNATED_REPOSITORIES`` (a unit test pins
#: them equal): the owner refuses a longer designation, so an honest owner never
#: reaches this bound. 2000 entries of at most 200 characters stay far inside the
#: 8 MiB record ceiling.
MAX_NARROWING_LIST_ENTRIES = 2000


def _wire_lent_source(value: Any) -> str:
    """A peer's ``lent_source``, or ``""`` for anything but the two lendable kinds."""
    from local_operator.network.credentials.github import LENDABLE_SOURCES

    return value if isinstance(value, str) and value in LENDABLE_SOURCES else ""


def _wire_lent_expires(value: Any) -> str:
    """A peer's ``lent_expires`` parsed to our own spelling, so no peer text is printed."""
    from local_operator.network.credentials.github import normalise_expires

    return normalise_expires(value)


def _bounded_narrowing(value: Any) -> dict[str, Any]:
    """A ``Grant.narrowing`` map a peer sent, bounded to shapes this build reads.

    The map is OPEN-ENDED on purpose — one key per provider that needs local
    materialisation at use time (``repositories`` for github today) — so the
    boundary here is structural rather than per-key: names are short strings,
    values are short strings or lists of short strings, and every other shape is
    dropped rather than guessed at. ``{}`` is the total answer, like everything a
    peer sends reads through this module: "no narrowing", never an error.
    """
    if not isinstance(value, dict):
        return {}
    out: dict[str, Any] = {}
    for name, item in value.items():
        if not isinstance(name, str) or not name or len(name) > 64:
            continue
        if isinstance(item, str):
            out[name] = item[:200]
        elif isinstance(item, (list, tuple)):
            # NEVER CUT A LIST: a truncated allow-list is a DIFFERENT designation
            # (it silently drops repos, and a digest delivered beside it cannot
            # verify). Over the bound the entry is dropped whole, which reads as
            # "nothing delivered": the borrower keeps its standing list, the
            # fail-closed direction. This replaced a silent ``[:64]``.
            if len(item) > MAX_NARROWING_LIST_ENTRIES:
                continue
            entries = [entry[:200] for entry in item if isinstance(entry, str) and entry]
            out[name] = entries
    return out


#: Bounds on a credential-lifecycle metadata frame (see :func:`validate_lifecycle_frame`).
MAX_LIFECYCLE_FRAME_BYTES = 16_384
MAX_LIFECYCLE_FRAME_DEPTH = 4
MAX_LIFECYCLE_CONTEXTS = 8

#: Key-name fragments that mark a field as carrying credential material. No shared
#: redaction helper exists in this module, so the list lives with its one consumer.
_LIFECYCLE_SECRET_KEY_FRAGMENTS = (
    "secret",
    "token",
    "password",
    "private_key",
    "bearer",
    "api_key",
)


def validate_lifecycle_frame(frame: Mapping[str, Any]) -> None:
    """Refuse a credential-lifecycle frame that is not small, shallow, plain metadata.

    WHY: a lifecycle frame says that a credential's state changed (granted, revoked,
    rotated) and for which contexts; it is METADATA ONLY and never carries the
    credential. A frame that is oversized, deeply nested, fan-out heavy, ambiguous or
    secret-named is therefore not a frame this protocol produces, and it is REJECTED
    rather than truncated or clamped: trimming a peer's frame would apply a state
    change the peer never sent. This runs BEFORE the frame is applied, so a refusal
    leaves every store untouched.

    Rejected with ``ValueError``: depth above :data:`MAX_LIFECYCLE_FRAME_DEPTH` (the
    top-level mapping is depth 1); a ``context``/``contexts`` list longer than
    :data:`MAX_LIFECYCLE_CONTEXTS`; a non-string key; two keys in one object that
    collide once case and surrounding whitespace are folded (a decoded Python mapping
    has already lost any byte-identical duplicate, so the fold is the ambiguity that
    can still reach here); a key naming secret material; and a compact-JSON encoding
    over :data:`MAX_LIFECYCLE_FRAME_BYTES`. Structure is walked first and depth-bounded,
    so a pathological frame is refused before it is ever serialised.
    """

    def walk(node: Any, depth: int) -> None:
        if isinstance(node, Mapping):
            if depth > MAX_LIFECYCLE_FRAME_DEPTH:
                raise ValueError(f"lifecycle frame nests deeper than {MAX_LIFECYCLE_FRAME_DEPTH}")
            seen: set[str] = set()
            for key, value in node.items():
                if not isinstance(key, str):
                    raise ValueError(f"lifecycle frame key {key!r} is not a string")
                folded = key.strip().lower()
                if folded in seen:
                    raise ValueError(f"lifecycle frame has duplicate key {key!r}")
                seen.add(folded)
                normalised = folded.replace("-", "_")
                if any(fragment in normalised for fragment in _LIFECYCLE_SECRET_KEY_FRAGMENTS):
                    raise ValueError(f"lifecycle frame key {key!r} looks like credential material")
                if folded in ("context", "contexts") and isinstance(value, (list, tuple)):
                    if len(value) > MAX_LIFECYCLE_CONTEXTS:
                        raise ValueError(
                            f"lifecycle frame has more than {MAX_LIFECYCLE_CONTEXTS} contexts"
                        )
                walk(value, depth + 1)
        elif isinstance(node, (list, tuple)):
            if depth > MAX_LIFECYCLE_FRAME_DEPTH:
                raise ValueError(f"lifecycle frame nests deeper than {MAX_LIFECYCLE_FRAME_DEPTH}")
            for item in node:
                walk(item, depth + 1)

    walk(frame, 1)
    try:
        size = len(json.dumps(frame, separators=(",", ":")).encode())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"lifecycle frame is not JSON-serialisable: {exc}") from exc
    if size > MAX_LIFECYCLE_FRAME_BYTES:
        raise ValueError(f"lifecycle frame is {size} bytes, over {MAX_LIFECYCLE_FRAME_BYTES}")


# ---------------------------------------------------------------------------
# Refusal codes: the closed set, and what the requester does with each
# ---------------------------------------------------------------------------

#: Codes that mean "an older peer, or a peer that does not serve this at all".
#: Both are session-scoped: the answer cannot change while the build does not.
NO_RETRY = -1

#: ``code`` → the TTL of the borrower's cached refusal, in milliseconds.
#: ``0`` means "honour the ``retry_after_ms`` the owner sent, defaulting to this
#: table's own fallback"; :data:`NO_RETRY` means "cache for the session".
#:
#: The numbers are the design's §3.2 table, and the two that matter are the
#: extremes: ``owner_offline`` is SHORT (15 s — the owner may come back at any
#: moment, and the borrower's own grant keeps working meanwhile), and
#: ``revoked``/``grant_invalid`` are LONG (300 s — nothing the borrower can do
#: changes them, and a short TTL here is a retry storm aimed at a device that has
#: already said no). ``not_a_holder`` sits between the two at 60 s, which is its own
#: judgement: a re-share on the owner's side IS something the operator can do, so it is
#: worth re-asking sooner than a revocation is (review round 2, NIT-1 — this comment
#: said 300 s while the table said 60 s).
BROKER_ERROR_TTL_MS: dict[str, int] = {
    "no_local_credential": 300_000,
    "owner_offline": 15_000,
    "not_a_holder": 60_000,
    # A device asked a device that does not hold the credential. Its own code rather
    # than `not_a_holder`, because the remedy is different: the requester was told to
    # ask the WRONG device, so re-asking the right one (which the placement names)
    # can succeed immediately.
    "not_owner": 0,
    "revoked": 300_000,
    "epoch_stale": 0,
    "grant_invalid": 300_000,
    # A grant DERIVED from a signed approval (``reconcile``) was refused because the
    # owner's actual login is not what the approval covers (or no longer is). Only a
    # re-login as the approved account, or a new approval, on the OWNER can change
    # it, so it is cached like ``grant_invalid`` rather than re-asked per command.
    "scope_mismatch": 300_000,
    "scope_unknown": 300_000,
    "consent_withdrawn": 300_000,
    # The owner could not READ what the decision needs (auth.db locked, approval store
    # unreadable). Momentary by nature: honour the owner's retry hint, default short.
    "consent_unverifiable": 0,
    "refresh_failed": 0,
    "quota_blocked": 0,
    "interactive_required": 300_000,
    "rate_limited": 0,
    "owner_busy": 0,
    "unsupported": NO_RETRY,
    "device_bound": 300_000,
    "not_authorised": 60_000,
    # The GitHub App adapter's four codes. `device_scope_required` is a DOCUMENT
    # problem (a session-scoped row for a device-scoped key), so a re-share on
    # the owner fixes it and the TTL sits beside `not_a_holder`. The other three
    # are states on the OWNER — no usable App key, no repositories designated,
    # GitHub refused a repository — which no retry from here can change; cache
    # them long so the refusal is not re-asked per command while the operator
    # repairs the owner. An empty `repositories` never widens: see the refusal.
    "device_scope_required": 60_000,
    "github_app_unusable": 300_000,
    "github_repositories_unset": 300_000,
    # A designation larger than one grant can carry (the App mint's 500, the
    # wire's MAX_NARROWING_LIST_ENTRIES): refused rather than cut, and repaired
    # by the operator on the owner (an opt-out or an explicit list).
    "github_repositories_overflow": 300_000,
    "github_repo_refused": 0,
    # The forge ladder's token arms (mesh-consent-provisioning §3.2): a source
    # that RESOLVED but could not be read refuses by arm rather than falling
    # through to a wider one. Owner-side states no retry from the borrower can
    # change, so they cache long like the App's own codes.
    "github_token_unusable": 300_000,
    # Only owners older than the limited-credential rule send this one.
    "github_gh_unusable": 300_000,
    # The owner has nothing it may lend: only a gh login, or a stored token that
    # is not fine-grained. A person repairs it there.
    "github_limited_token_required": 300_000,
    "github_token_not_limited": 300_000,
    # GitHub did not settle what the token is: honour the owner's retry hint.
    "github_token_unverified": 0,
    # The store itself could not be read, so no arm could be resolved — the
    # ladder STOPS rather than serving a wider arm (review round 1, M1).
    "github_store_unreadable": 300_000,
    # The App key stays on the device that holds it and is never shared or copied:
    # a policy answer no retry can change, repaired by sharing the GitHub credential.
    "github_app_not_shareable": 300_000,
    # The frame named a sender other than the device the transport authenticated
    # (review round 1, F1). An honest client never produces it, so it is cached like
    # an authorisation refusal rather than retried.
    "identity_mismatch": 60_000,
    # The copy path's codes (mesh-consent-provisioning §5; review round 1, R2 —
    # every code the copy path emits joins this table, so the next consumer does
    # not meet an unregistered name and silently fall to the default TTL and
    # sentence. ``malformed_*``/``unknown_key`` are build-bug-or-forgery states,
    # cached like an authorisation refusal; ``not_copyable`` and
    # ``member_not_active`` are policy answers no retry can change (`member_not_active`
    # rather than the transport's ``not_a_member``: the transport's code refuses a
    # frame at the door for someone not in the network, this one withholds a copy
    # from a member whose row is no longer active — distinct layers, distinct names);
    # ``no_value`` is the owner's current supply, which a login can change at any
    # moment, so it honours the wire's own retry hint (0); ``unavailable`` means
    # the far side cannot service sync at all (no identity/placement yet).
    "malformed_frame": 60_000,
    "malformed_announce": 60_000,
    "unknown_key": 60_000,
    "not_copyable": 300_000,
    "no_value": 0,
    "member_not_active": 300_000,
    "generation_out_of_range": 60_000,
    "unavailable": 60_000,
    "not_implemented": NO_RETRY,
    "internal": 60_000,
    # S4's two additions, and each caches by what its remedy is. ``local_only``
    # is a policy answer no retry can change (§4.2's kill switch), cached long
    # like the other authorisation refusals. ``copy_stale`` (design §6.1's added
    # code) is self-healing on the owner's next contact — the holder's copy
    # keeps working meanwhile, and a dead value fails at its own use — so it
    # caches short, beside the failure it describes.
    "local_only": 300_000,
    "copy_stale": 60_000,
}

BROKER_ERROR_CODES: frozenset[str] = frozenset(BROKER_ERROR_TTL_MS)

#: The CAUSES a refusal is attributed to, and the reason the set lives HERE rather
#: than in ``healing.py``: the composer of the operator's sentence (``messages.py``)
#: is imported BY the classifier, so it cannot import it back — and a surface that
#: spelled ``"owner_login"`` as a bare string beside the constant defining it is one
#: rename away from silently reading as "no cause" (review round 1, NIT).
#:
#: One cause means one repair, and the four are chosen so each is PROVABLE from a
#: broker code or a durable evidence state:
#:
#: ``owner_login``  the owner has nothing to offer until a PERSON signs in THERE;
#: ``grant``        this device is not (or no longer) permitted to ask — a share or
#:                  approval on the owner is the only fix;
#: ``unreachable``  the owner did not answer, which proves nothing either way;
#: ``unknown``      this build cannot classify the answer, and says so.
CAUSE_OWNER_LOGIN = "owner_login"
CAUSE_GRANT = "grant"
CAUSE_UNREACHABLE = "unreachable"
CAUSE_UNKNOWN = "unknown"

CAUSES: frozenset[str] = frozenset(
    {CAUSE_OWNER_LOGIN, CAUSE_GRANT, CAUSE_UNREACHABLE, CAUSE_UNKNOWN}
)

#: The default when the owner sent no ``retry_after_ms`` for a code that honours
#: one. Deliberately conservative — a retry after a minute is cheap next to a
#: loop that asks a rate-limited owner on every provider call.
DEFAULT_RETRY_AFTER_MS = 60_000

#: Semantic ``BrokerError.reason`` values (anything else reads as absent,
#: apart from the code-bound GitHub presentation provenance defined below).
#:
#: WHY A MARKER (review round 1 on #3108, m1): ``quota_blocked`` with no
#: remainder used to have ONE producer, the owner's holder-exclusion arm, so a
#: borrower read "0 ms" as "your own cooldowns emptied the pool" and rendered
#: those, uncached. A spent pool whose reopening is unproven now also refuses
#: with 0, and that is the OWNER's state. The two arms name themselves; an
#: older owner sends neither, and the borrower keeps today's 0-remainder rule.
QUOTA_REASON_HOLDER_EXCLUDED = "holder_excluded"
QUOTA_REASON_POOL_DEPLETED = "pool_depleted"
BROKER_ERROR_REASONS: frozenset[str] = frozenset(
    {QUOTA_REASON_HOLDER_EXCLUDED, QUOTA_REASON_POOL_DEPLETED, "owner_busy"}
)


# Presentation provenance on the existing optional reason field, bound to CODE.
# Never accept these tags on quota/policy errors: that would change the legacy
# holder-exclusion interpretation. They carry no credential or authority.
GITHUB_RENDERED_REASONS: dict[str, str] = {
    "github_repositories_unset": "github_repositories_unset_rendered",
    "github_repositories_overflow": "github_repositories_overflow_rendered",
}


@dataclasses.dataclass
class BrokerError:
    """A refused grant: the machine ``code`` and the sentence for the person.

    The transport's envelope has no ``code`` field, so this rides inside an
    ``ack``'s ``detail``: a refused grant is a routed request that was ANSWERED,
    not a transport failure, and keeping that distinction matters because the
    transport's own codes (``not_authorised``, ``not_a_member``, ``unknown_op``)
    live in the same namespace and mean something else.
    """

    code: str
    message: str = ""
    key: str = ""
    owner_device: str = ""
    owner_device_name: str = ""
    retry_after_ms: int = 0
    #: Producer semantic reason from :data:`BROKER_ERROR_REASONS`, or code-bound
    #: GitHub presentation provenance (:data:`GITHUB_RENDERED_REASONS`); "" when
    #: the producer did not say. A renderer must preserve a populated semantic
    #: reason. Presentation tags are accepted only for GitHub unset/overflow, never
    #: as quota/policy arms. ``owner_busy`` distinguishes a GitHub owner lookup
    #: timeout from rate limiting without breaking older borrowers' transient-code fence.
    reason: str = ""
    #: ``retry_after_ms`` is a FLOOR, not the owner's reset (#3108 review r2 m1): the
    #: owner stated a longer wait than ``MAX_PEER_RETRY_AFTER_MS``, which the boundary
    #: clamps. The clamp is a safety bound on this device's cache and retry, not a
    #: promise about the owner's account — a proven 3 h reopening would otherwise be
    #: rendered "for another 5 min", and repeated every 5 min. Never on the wire.
    retry_after_is_floor: bool = False

    def as_borrower_error(self) -> BrokerError:
        """Normalize the additive busy reason ONLY at upgraded consumer edges.

        Keep from_detail literal: an older client must still see rate_limited
        and keep its held grant. Re-serialization restores that compatible wire
        code even when an upgraded relay has normalized the in-memory error.
        """
        if self.code == "rate_limited" and self.reason == "owner_busy":
            return dataclasses.replace(self, code="owner_busy")
        return self

    @property
    def is_holder_exclusion(self) -> bool:
        """Did the owner refuse because the HOLDER's exclusions emptied the pool?

        The marked arms answer for themselves. An unmarked ``quota_blocked`` with no
        remainder is an older owner, whose only 0-remainder producer was this arm.
        """
        if self.code != "quota_blocked":
            return False
        if self.reason:
            return self.reason == QUOTA_REASON_HOLDER_EXCLUDED
        return not self.retry_after_ms

    @property
    def cache_ttl_ms(self) -> int:
        """How long the borrower caches this refusal. See :data:`BROKER_ERROR_TTL_MS`."""
        ttl = BROKER_ERROR_TTL_MS.get(self.code, DEFAULT_RETRY_AFTER_MS)
        if ttl == NO_RETRY:
            return NO_RETRY
        if ttl == 0:
            return self.retry_after_ms or DEFAULT_RETRY_AFTER_MS
        return ttl

    def to_detail(self) -> dict[str, Any]:
        """The wire shape (design §3.2's failure reply, inside ``detail``)."""
        detail: dict[str, Any] = {
            "kind": "error",
            "code": "rate_limited" if self.code == "owner_busy" else self.code,
            "message": self.message,
        }
        if self.key:
            detail["key"] = self.key
        if self.owner_device:
            detail["owner_device"] = self.owner_device
        if self.owner_device_name:
            detail["owner_device_name"] = self.owner_device_name
        if self.retry_after_ms:
            detail["retry_after_ms"] = self.retry_after_ms
        if self.code == "owner_busy":
            detail["reason"] = "owner_busy"
        elif self.reason:
            detail["reason"] = self.reason
        return detail

    @classmethod
    def from_detail(cls, detail: dict[str, Any]) -> BrokerError:
        stated = peer_int(detail.get("retry_after_ms"))
        return cls(
            code=str(detail.get("code") or "internal"),
            message=str(detail.get("message") or ""),
            key=str(detail.get("key") or ""),
            owner_device=str(detail.get("owner_device") or ""),
            owner_device_name=str(detail.get("owner_device_name") or ""),
            retry_after_ms=peer_int(detail.get("retry_after_ms"), maximum=MAX_PEER_RETRY_AFTER_MS),
            retry_after_is_floor=stated >= MAX_PEER_RETRY_AFTER_MS,
            reason=(
                str(detail.get("reason"))
                if (
                    str(detail.get("reason") or "") in BROKER_ERROR_REASONS
                    or str(detail.get("reason") or "")
                    == GITHUB_RENDERED_REASONS.get(str(detail.get("code") or ""))
                )
                else ""
            ),
        )


@dataclasses.dataclass
class BorrowTimeout(BrokerError):
    """Local-only diagnostic: no token, wire field, grant or extra authority.

    The normal refusal code still drives every existing held/policy decision.
    Only a timeout that remains refused may explain the missing tool env.
    """

    timeout_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class CredentialRef:
    """Where a granted bearer came from, in the OWNER's own id space."""

    owner_device: str
    owner_device_name: str
    provider: str
    kind: str  # 'oauth' | 'api_key' | 'mcp-oauth' | 'github-app'
    credential_id: int
    #: The owner row's immutable ``created_at`` (ms). With ``credential_id`` it is
    #: the identity a borrower's account-affinity receipt names, so a row deleted
    #: and re-created under a reused id can never be anchored by an old receipt.
    #: ``0`` from an owner that predates it: the borrower then records no receipt
    #: and sends no anchor, which is the pre-affinity behaviour.
    account_created_at: int = 0
    #: The owner's ``account_ref`` for the row behind the grant (``usage`` stamps
    #: it, ``providers/account_provenance.py``). A borrower cannot derive one: the
    #: row id it sees is a synthetic stand-in and the row's store namespace is the
    #: owner's. ``""`` from an owner that predates it or has no durable ref.
    account_ref: str = ""


#: A peer-supplied ``account_ref`` is accepted only in the exact shape the owner
#: mints (16 lowercase hex), so a hostile or garbled value never reaches a ledger.
_WIRE_ACCOUNT_REF = re.compile(r"[0-9a-f]{16}")


def _wire_account_ref(value: object) -> str:
    return value if isinstance(value, str) and _WIRE_ACCOUNT_REF.fullmatch(value) else ""


@dataclasses.dataclass(frozen=True)
class GrantScope:
    """What the delegation is bounded by. ``session`` is the smaller authority."""

    kind: str  # 'session' | 'device'
    session_id: str = ""


@dataclasses.dataclass
class Grant:
    """A borrowed bearer. It lives in memory on the borrower and on no disk.

    ``grant_expires_at_ms`` is ``min(token_expires_at_ms, now + grant_ttl_s)``
    (design §3.3's narrowing rule, enforced in ``owner.py`` rather than here —
    this type only carries the decision). ``token_expires_at_ms`` is ``0`` for a
    token that does not expire (a static API key), which is the same encoding the
    auth store uses for its own ``expires`` field.
    """

    access_token: str
    kind: str  # 'bearer' | 'api_key'
    token_expires_at_ms: int
    grant_expires_at_ms: int
    credential_ref: CredentialRef
    served_by: str
    granted_at: float = dataclasses.field(default_factory=time.time)
    refreshed: bool = False
    scope: GrantScope = dataclasses.field(default_factory=lambda: GrantScope(kind="session"))
    identity: dict[str, str] = dataclasses.field(default_factory=dict)
    latency_ms: int = 0
    grant_id: str = ""
    #: Owner-local audit evidence, deliberately absent from to_detail/from_detail.
    #: Coalesced outcomes carry their own immutable observation; neither grant
    #: equality nor credential/cache identity may depend on diagnostic metadata.
    selection: SelectionExplanation | None = dataclasses.field(
        default=None, compare=False, repr=False, kw_only=True
    )
    #: Per-grant narrowing metadata the OWNER enforced at serve time, for the
    #: borrower to materialise locally where a provider needs it at use time —
    #: github's ``{"repositories": [owner/repo, ...]}`` is the git helper's
    #: allow-list (design §3.4). Empty for every provider that needs none, so the
    #: wire shape is unchanged for them; peer values are bounded in
    #: :func:`_bounded_narrowing`.
    narrowing: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: THIS process served the grant from its own memory because the owner did not
    #: answer (``MeshCredentialClient._held_or``). Never on the wire: ``to_detail``
    #: and ``from_detail`` name their fields explicitly and this is not one of them,
    #: so an owner can never tell a borrower its grant is "held". It only lets
    #: ``effective.note_resolution`` say ``held_offline`` instead of claiming a fresh
    #: owner resolve.
    held_offline: bool = dataclasses.field(default=False, compare=False)
    #: ON THE WIRE, set by the OWNER: the latest moment (epoch ms) the owner allows
    #: this grant to be served from the borrower's memory while the owner cannot be
    #: reached — ``min(token expiry, owner_now + offline_hold_s)``, never below
    #: ``grant_expires_at_ms``. ``0`` = an older owner that states no hold, which
    #: gets NO extension (the hold ends at ``grant_expires_at_ms``, today's bound).
    #: Approved 2026-11-13 (C5); see ``credentials.OFFLINE_HOLD_S``.
    hold_until_ms: int = 0
    #: ON THE WIRE, information only: which kind of GitHub credential this is
    #: (``app`` / ``token``) and when GitHub says a token expires
    #: (``github.normalise_expires``'s spellings). NOT ``token_expires_at_ms``: a
    #: non-zero value there means "an App token GitHub can revoke" to every
    #: borrower (``github.is_installation_grant``). Empty from an older owner.
    lent_source: str = ""
    lent_expires: str = ""
    #: PROCESS-LOCAL receipt stamps, never on the wire (``GrantCache.put`` sets
    #: them once): THIS device's wall clock and sleep-inclusive clock when the grant
    #: arrived. The borrower's own cap on the hold is measured from these, so an
    #: owner clock far ahead, a hostile ``hold_until_ms``, a wall clock stepped back
    #: or a laptop sleeping through the window cannot stretch it (R4-m1, R1-B1).
    received_wall: float = dataclasses.field(default=0.0, compare=False)
    received_boot: float = dataclasses.field(default=0.0, compare=False)
    #: PROCESS-LOCAL: the hold end this serve was licensed under, set only on the
    #: copy ``_held_or`` returns, so ``effective.note_resolution`` publishes the
    #: lapse at the hold end rather than at the (earlier) grant end.
    held_until_ms: int = dataclasses.field(default=0, compare=False)

    def hold_end_ms(self, local_cap_s: float, now_boot: float) -> int:
        """Until when (epoch ms) this grant may be served while the owner is away.

        ``min(owner-stated hold or grant end, token expiry, received_wall + cap)``,
        and ``0`` once ``cap`` has passed on the sleep-inclusive clock. A grant this
        process never stamped on receipt gets no extension: without a borrower-side
        receipt there is nothing to cap the owner's number against.
        """
        end = self.grant_expires_at_ms
        if not (self.received_wall and self.received_boot):
            return end
        if now_boot - self.received_boot >= local_cap_s:
            return 0
        if self.hold_until_ms > end:
            end = self.hold_until_ms
        if self.token_expires_at_ms:
            end = min(end, self.token_expires_at_ms)
        return min(end, int(self.received_wall * 1000 + local_cap_s * 1000))

    def usable_at(self, now_ms: float | None = None) -> bool:
        """Whether this grant may still be handed to a request right now."""
        now = now_ms if now_ms is not None else time.time() * 1000.0
        return now < self.grant_expires_at_ms

    def to_detail(self) -> dict[str, Any]:
        """The wire shape: design §3.2's success reply, inside ``detail``.

        ``access_token`` is the ONE field on this wire that is material, and it is
        the one the audit writer refuses by name (``audit.FORBIDDEN_DETAIL_KEYS``
        holds ``access_token`` and ``token``) — so the token can cross the link and
        can never be recorded in a log, which is the correct asymmetry.
        """
        detail: dict[str, Any] = {
            "kind": "grant",
            "grant_id": self.grant_id,
            "access_token": self.access_token,
            "token_kind": self.kind,
            "token_expires_at_ms": self.token_expires_at_ms,
            "grant_expires_at_ms": self.grant_expires_at_ms,
            "credential_ref": dataclasses.asdict(self.credential_ref),
            "scope": dataclasses.asdict(self.scope),
            "served_by": self.served_by,
            "refreshed": self.refreshed,
            "latency_ms": self.latency_ms,
        }
        if self.identity:
            detail["identity"] = dict(self.identity)
        if self.narrowing:
            detail["narrowing"] = dict(self.narrowing)
        if self.lent_source:
            detail["lent_source"] = self.lent_source
        if self.lent_expires:
            detail["lent_expires"] = self.lent_expires
        if self.hold_until_ms:
            # Only when stated, so the frame to/from an older peer is unchanged.
            detail["hold_until_ms"] = self.hold_until_ms
        return detail

    @classmethod
    def from_detail(cls, detail: dict[str, Any]) -> Grant:
        """Rebuild a grant from the wire shape.

        A missing ``access_token`` yields an EMPTY bearer rather than raising: the
        caller's own emptiness check is what refuses, and an exception here would
        travel out of a provider call as a transport error for what is really a
        protocol mismatch. ``credential_ref`` degrades to a blank ref for the same
        reason — it is not on the path this module's tests would notice, so a
        future field rename must not be able to make a borrow crash.
        """
        ref = detail.get("credential_ref")
        scope = detail.get("scope")
        ref_row = ref if isinstance(ref, dict) else {}
        scope_row = scope if isinstance(scope, dict) else {}
        identity = detail.get("identity")
        from local_operator.network.credentials.github import may_be_gh_login

        grant = cls(
            access_token=str(detail.get("access_token") or ""),
            kind=str(detail.get("token_kind") or "bearer"),
            # A garbled expiry reads as 0 — already expired — so ``GrantCache`` never
            # holds the grant: the failure is a re-ask, not a bearer kept forever.
            token_expires_at_ms=peer_int(detail.get("token_expires_at_ms")),
            grant_expires_at_ms=peer_int(detail.get("grant_expires_at_ms")),
            # Garbled or absent reads as 0 = no hold stated = no extension.
            hold_until_ms=peer_int(detail.get("hold_until_ms")),
            credential_ref=CredentialRef(
                owner_device=str(ref_row.get("owner_device") or ""),
                owner_device_name=str(ref_row.get("owner_device_name") or ""),
                provider=str(ref_row.get("provider") or ""),
                kind=str(ref_row.get("kind") or "oauth"),
                credential_id=peer_int(ref_row.get("credential_id")),
                account_created_at=peer_int(ref_row.get("account_created_at")),
                account_ref=_wire_account_ref(ref_row.get("account_ref")),
            ),
            served_by=str(detail.get("served_by") or ""),
            refreshed=bool(detail.get("refreshed")),
            scope=GrantScope(
                kind=str(scope_row.get("kind") or "session"),
                session_id=str(scope_row.get("session_id") or ""),
            ),
            identity=(
                {str(k): str(v) for k, v in identity.items()} if isinstance(identity, dict) else {}
            ),
            latency_ms=peer_int(detail.get("latency_ms")),
            grant_id=str(detail.get("grant_id") or ""),
            narrowing=_bounded_narrowing(detail.get("narrowing")),
            lent_source=_wire_lent_source(detail.get("lent_source")),
            lent_expires=_wire_lent_expires(detail.get("lent_expires")),
        )
        if may_be_gh_login(grant):
            # No offline hold: it ends with its lease unless the owner renews it under
            # the limited-token rule. Decided here so that a session, a subagent and the
            # relay all read the same grant.
            grant.hold_until_ms = 0
        return grant


# ---------------------------------------------------------------------------
# The placement document
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Holder:
    """One device allowed to borrow one credential. Authorisation, not metadata."""

    device: str
    scope: str = "session"  # 'session' | 'device'
    granted_at: float = 0.0
    granted_by: str = ""


@dataclasses.dataclass
class CredentialPlacementEntry:
    """One credential key's placement: who owns it, who may borrow it.

    ``doc_rev`` is PER ENTRY, not per document, and that is the merge rule the
    design chose: two devices writing different keys must not have one's whole
    document win, and the resolver needs a total order within a key to break a
    tie. ``owner_device`` is the only writer of this row.
    """

    key: str
    provider: str
    kind: str  # 'oauth-rotating' | 'api-key-static' | 'mcp-rotating'
    owner_device: str
    owner_device_name: str = ""
    identity_label: str = ""
    holders: list[Holder] = dataclasses.field(default_factory=list)
    declared_at: float = 0.0
    doc_rev: int = 1
    #: A forge row that came from the device it belongs to (:func:`lent_forge_key`). Local to
    #: this device's file, so it is in neither ``to_json`` nor the digest both ends compare.
    lent: bool = False

    @property
    def slot(self) -> str:
        """The key this row is kept under in a placement document."""
        return lent_forge_key(self.key, self.owner_device) if self.lent else self.key

    def holder(self, device: str) -> Holder | None:
        for row in self.holders:
            if row.device == device:
                return row
        return None

    def is_holder(self, device: str) -> bool:
        return self.holder(device) is not None

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "provider": self.provider,
            "kind": self.kind,
            "owner_device": self.owner_device,
            "owner_device_name": self.owner_device_name,
            "identity_label": self.identity_label,
            "holders": [dataclasses.asdict(row) for row in self.holders],
            "declared_at": self.declared_at,
            "doc_rev": self.doc_rev,
        }

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> CredentialPlacementEntry:
        holders: list[Holder] = []
        for item in row.get("holders") or []:
            if not isinstance(item, dict) or not item.get("device"):
                continue
            holders.append(
                Holder(
                    device=str(item["device"]),
                    scope=str(item.get("scope") or "session"),
                    granted_at=peer_number(item.get("granted_at")),
                    granted_by=str(item.get("granted_by") or ""),
                )
            )
        return cls(
            key=str(row.get("key") or ""),
            provider=str(row.get("provider") or ""),
            kind=str(row.get("kind") or "oauth-rotating"),
            owner_device=str(row.get("owner_device") or ""),
            owner_device_name=str(row.get("owner_device_name") or ""),
            identity_label=str(row.get("identity_label") or ""),
            holders=holders,
            declared_at=peer_number(row.get("declared_at")),
            # A garbled revision reads as the FLOOR, so it can never outrank (and
            # overwrite) a revision this device already holds.
            doc_rev=peer_int(row.get("doc_rev"), default=1),
        )


# ---------------------------------------------------------------------------
# The synthetic credential id
# ---------------------------------------------------------------------------

#: The magnitude the synthetic ids are drawn from. Negative integers only, so no
#: real row can ever collide (see this module's docstring). Kept well inside
#: SQLite's 64-bit range so arithmetic on it in either direction cannot overflow.
SYNTHETIC_ID_CEILING = 1 << 31


def synthetic_credential_id(key: str, owner_device: str) -> int:
    """A stable, NEGATIVE credential id for a brokered credential.

    Deterministic on ``(key, owner_device)`` so the same borrow yields the same
    id for the life of the placement: a session that recorded a verdict against
    one of these under a block, or a caller holding it across two provider calls
    in one turn, must not see the id change underneath it.
    """
    digest = zlib.crc32(f"{key}\x00{owner_device}".encode("utf-8"))
    return -(digest % SYNTHETIC_ID_CEILING) - 1


def is_synthetic_credential_id(credential_id: int) -> bool:
    """Whether an id belongs to the broker rather than to a row."""
    return credential_id < 0
