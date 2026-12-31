"""SQLite credential store + the API-key resolution cascade.

Credentials live in ``~/.local-operator/auth.db`` (0600, WAL, busy
timeout); no OS keychain is used.

The resolution cascade (``get_api_key``) is the no-auth-mode-switch design
First match wins:

1. runtime override (CLI ``--api-key``)
2. config override (``models.yml``/gateway pointer)
3. OAuth credential (auto-refresh + stickiness/round-robin)
4. API key persisted by ``login`` (``source="login"``)
5. env var — the process environment. After PR2a the plaintext
   ``credentials.env`` file is no longer read on this tier (the store's
   provider-class rows are, above), so an export is the only ambient source
6. stored API key without ``source="login"``
7. fallback resolver (custom providers)

Side effect preserved: session stickiness for a provider is cleared as soon
as resolution LEAVES the OAuth tier (before the env tier), so identity
lookups stop attributing OAuth accounts.

Refresh single-flight is a per-process ``asyncio.Lock`` PLUS a cross-process
lease in ``auth_credential_refresh_leases`` (same atomic upsert as
:meth:`UsageCacheStore.try_lease`). Two TUI+runtime processes racing a
rotating OAuth refresh token used to invalidate each other's new token
(PR-24); the loser now waits out the winner's write instead of POSTing a
consumed token. Clients are still per-process — only the refresh is leased.

Three more defences guard the same rotating token against REFRESH-TOKEN REUSE
DETECTION, which revokes the whole token family rather than failing one
request (a Radient grant died twice in ~17 hours on this machine):

* :data:`REFRESH_SEND_UNCONFIRMED_KEY` — a write-ahead marker, armed before
  the POST, recording that this row's refresh token was presented by an
  exchange whose outcome is not settled. A token whose send is unconfirmed is
  never presented again while that lasts: one exchange window
  (:data:`UNCONFIRMED_SEND_TTL_S`) for an outcome that never arrived, one block
  window for an answer that proved nothing, and not at all for a failure httpx
  reports as provably pre-send.
* :data:`AUTH_REFRESH_LEASE_MS` outliving
  :data:`PROVIDER_REFRESH_TOTAL_BUDGET_S` — the wall-clock cap this store puts
  on one exchange, which is NOT the providers' per-operation httpx timeout — so
  a peer's lease cannot expire inside the window where the holder's request may
  still be in flight.
* :data:`GRANT_DEAD_AT_KEY` — the IdP's own refusal, persisted on the row, so
  every row-reading surface says "sign-in expired" instead of "logged in", and
  only an interactive login clears it.

A caller that loses the lease is served the stored row, as it always was: a
peer's refresh is not a verdict about the credential, and the consumers that
must not spend a due bearer refuse it themselves after waiting for the peer.
What a marked row gets instead is a deferred, classified refusal
(:class:`RefreshUnconfirmedError`) rather than a presented token.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import dataclasses
import functools
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import stat
import sys
import threading
import time
import uuid
import weakref
import zlib
from _thread import LockType
from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

from local_operator.paths import config_dir
from local_operator.providers.registry import (
    GetApiKeyFn,
    RefreshFn,
    credential_provider_id,
    get_provider_definition,
    provider_env_key,
)
from local_operator.wakes.lock import _try_lock, _unlock

if TYPE_CHECKING:  # the store path stays an optional, import-guarded argument
    from local_operator.harness.types import ChatRequest
    from local_operator.providers.account_affinity import (
        AccountAffinityStore,
        AccountRequestBoundary,
        CacheAffinityHint,
        EndpointModeResolver,
    )
    from local_operator.providers.account_policy import ResetCandidate
    from local_operator.providers.usage import QuotaHealth, UsageReport
    from local_operator.providers.usage_cache import UsageCacheStore

from local_operator.providers.account_selection_trace import (
    SelectionExplanation,
    capture_selection,
    record_demotion,
    record_order,
    selected_reason,
    selection_active,
)

logger = logging.getLogger("local_operator.providers.auth_store")

#: Keys under which a stored ``auth.db`` credential payload holds a usable secret.
#: Real OAuth rows persist tokens under ``"access"`` / ``"refresh"`` while API-key
#: and legacy/test rows use ``"key"`` / ``"api_key"`` / ``"access_token"`` /
#: ``"refresh_token"`` / ``"token"``. Keeping one shared constant avoids drift
#: across model-tier resolution and System-1 visual route discovery.
CREDENTIAL_SECRET_KEYS: tuple[str, ...] = (
    "key",
    "api_key",
    "access_token",
    "refresh_token",
    "token",
    "access",
    "refresh",
)


def credential_has_secret(data: Mapping[str, Any] | None) -> bool:
    """Return True iff ``data`` contains a non-empty secret string under a known key.

    Strictly in-memory (zero network or refresh I/O) so hot-path tier and route
    probes can inspect local ``auth.db`` rows safely.
    """
    if not isinstance(data, Mapping) or not data:
        return False
    return any(
        isinstance(data.get(k), str) and str(data.get(k)).strip() for k in CREDENTIAL_SECRET_KEYS
    )


#: Registered in-process cleanup callbacks invoked after ``delete_credential``
#: commits row deletion (used by the daemon grant cache without coupling
#: ``providers`` to ``server``).
_CREDENTIAL_DELETE_LISTENERS: list[Callable[[AuthStore, int], None]] = []


def register_credential_delete_listener(listener: Callable[[AuthStore, int], None]) -> None:
    """Subscribe a process-local callback for committed credential deletions."""
    if listener not in _CREDENTIAL_DELETE_LISTENERS:
        _CREDENTIAL_DELETE_LISTENERS.append(listener)


OAUTH_REFRESH_SKEW_MS = 60_000  # pre-emptive refresh trigger
DEFAULT_BLOCK_MS = 60_000  # rate-limit / 401 backoff

#: The per-operation budget a provider's refresh POST runs under. Every refresh
#: in ``providers/oauth/`` passes ``timeout=30.0`` (anthropic, kimi, openai,
#: xai, zai, qwencloud, radient all name the same number), and it is named here
#: rather than inline in each of them because it is the FLOOR for
#: :data:`PROVIDER_REFRESH_TOTAL_BUDGET_S`, and the two drifting apart is the
#: defect that derivation exists to prevent, not a style question.
#:
#: It is PER OPERATION and not a wall-clock budget: httpx applies it to connect,
#: to write and to each socket read separately, so a drippling endpoint can hold
#: one POST open for connect + write + read worth of it. That is not theory — see
#: :data:`PROVIDER_REFRESH_TOTAL_BUDGET_S`, where the measurement is recorded.
PROVIDER_REFRESH_HTTP_TIMEOUT_S = 30.0

#: The WALL-CLOCK budget the store itself imposes on one refresh exchange, the
#: number :data:`AUTH_REFRESH_LEASE_MS` is derived from.
#:
#: Why it has to exist at all: the providers' own ``timeout=30.0`` bounds each
#: OPERATION, not the request, so the pathological single POST is not 30 s. Two
#: measurements on this machine with the production client configuration against
#: an endpoint that stalls once and then dribbles: **41.4 s** (each read gap
#: under the per-op timeout) and **114.5 s** (three gaps). A lease sized from the
#: per-op number therefore does not outlive the request it guards — defect #2,
#: only harder to reach. ``mcp/auth.py`` carries the same lesson with its own
#: figure (a nominal 10 s timeout that produced a 140.7 s POST) and its answer is
#: the same shape: name the phases AND cap the total.
#:
#: 2x the per-op number: enough for connect + write + first read on a slow but
#: honest endpoint (the dripple case above is pathological, not slow), and small
#: enough that a stalled endpoint costs this account seconds rather than minutes.
PROVIDER_REFRESH_TOTAL_BUDGET_S = 60.0

#: How long a process may hold the cross-process refresh lease.
#:
#: The lease MUST outlive the request it guards, plus a margin. It used to be
#: 30 s — exactly the holder's per-operation HTTP timeout — so a peer's lease
#: expired at the same instant the holder's POST would time out, and the peer
#: then took the lease and re-presented the SAME rotating refresh token while the
#: holder's request could still be on the wire. Against a provider that rotates
#: and runs refresh-token reuse detection (Radient), that is the POST that
#: revokes the whole token family: the operator's grant died twice in ~17 hours
#: this way.
#:
#: Derived from :data:`PROVIDER_REFRESH_TOTAL_BUDGET_S` — the number the store
#: actually enforces on the exchange — plus one per-operation timeout of margin
#: for what the holder does around the POST (the row re-read, the guarded UPDATE,
#: the commit: sub-100 ms here, but a process can be descheduled for long
#: stretches on a loaded host). 90 s, not a multiple of the per-op number, which
#: is what the first revision of this change got wrong (review round 1, R4).
#:
#: The CEILING is what a CRASHED holder leaves behind. A peer that loses the
#: lease is handed the stored row — the behaviour every consumer's own join is
#: built on, see ``_served_while_contended`` — so a long TTL costs it a bounded
#: wait rather than a refusal, and 90 s stays inside what a caller already
#: tolerates from ``DEFAULT_BLOCK_MS`` plus one join.
AUTH_REFRESH_LEASE_MS = 90_000

#: Payload key recording that THIS row's refresh token was PRESENTED by an
#: exchange whose outcome is not settled — the request may have reached the IdP
#: and spent the token, and re-presenting a spent token is the reuse-detection
#: POST that revokes the family. Value is ``{"digest": <short digest of the
#: presented token>, "at": <epoch milliseconds>, "shape": <one of the
#: SEND_SHAPE_* constants>}``.
#:
#: Why a DIGEST rather than the token: the marker only ever answers "is the
#: token in this row the one an exchange is unsure about?", and a digest keeps
#: the payload from carrying the same live credential twice. It is not a
#: confidentiality measure — the token itself lives in the same row.
#:
#: Why it is ARMED BEFORE THE POST: a process that dies mid-request takes all
#: its in-memory knowledge with it, and the next boot would present a token that
#: may already be spent. The write-ahead marker is the only channel that
#: survives that death. The price is a false positive in the narrow window
#: between the arm and the wire, which is why the marker EXPIRES — and why the
#: SHAPE it stores decides for how long (:data:`UNCONFIRMED_SEND_TTL_S` for an
#: outcome that never arrived, :data:`ANSWERED_SEND_TTL_S` for one that did and
#: proved nothing).
#:
#: The same defence, for the same reason, already protects MCP OAuth grants
#: (``mcp.auth.GRANT_UNCONFIRMED_SEND_KEY``). Deliberately a DIFFERENT key from
#: MCP's while every other name here is shared: the two subsystems never write
#: the same row, but a marker key that read another subsystem's marker would
#: suppress a refresh on no evidence at all, and this one is cheap to keep
#: distinct.
REFRESH_SEND_UNCONFIRMED_KEY = "refresh_send_unconfirmed"

#: Payload key: the IdP REFUSED this row's grant for good. Value is the epoch
#: milliseconds at which the refusal was recorded.
#:
#: It is persisted rather than merely raised so a row-reading surface — the
#: usage panel, the model picker, the desktop status routes — can say "sign-in
#: expired" from the row alone, with no live refresh attempt to re-earn the
#: verdict. That is what makes the verdict honest on a row whose access token
#: has not expired yet, which is exactly the state the old code reported as a
#: healthy login.
#:
#: Only an INTERACTIVE login clears it: :meth:`AuthStore.upsert_credential`
#: replaces the payload wholesale, so a token minted by a refresh can never
#: resurrect the family this marker says the IdP revoked (a refresh landing
#: after the tombstone is refused, not persisted — see
#: ``AuthStore._ensure_oauth_fresh``).
#:
#: A payload key rather than ``disabled_cause``, deliberately. A
#: ``disabled_cause`` row is FILTERED OUT of :meth:`AuthStore.list_credentials`,
#: which would make the dead login vanish from every panel that has to name the
#: account and offer the remedy — the opposite of what the row is for, and it
#: contradicts the documented rule that a dead grant is REPORTED, never retired
#: (see :class:`CredentialInvalidError` and ``AuthStore.list_oauth_accesses``).
#:
#: Spelled the same as ``mcp.auth.GRANT_DEAD_AT_KEY`` because it is the same
#: concept, and in MILLISECONDS here where MCP stores seconds: each value is
#: written and read by one subsystem only (a row belongs to exactly one of
#: them) and the unit follows its writer's clock helper, ``_now_ms``.
GRANT_DEAD_AT_KEY = "grant_dead_at"

#: Payload key: WHY the grant died, when the IdP said so in a way worth telling
#: the user (e.g. ``callback_server.REAUTH_REASON_SESSION_POLICY`` for Google
#: Cloud session control's ``invalid_rapt``, or Radient org-MFA subtypes
#: ``mfa_enrollment_required`` / ``mfa_reauth_required``). Written with, and
#: cleared with, :data:`GRANT_DEAD_AT_KEY`; it is never a verdict on its own --
#: a row without the tombstone is alive whatever this says.
GRANT_DEAD_REASON_KEY = "grant_dead_reason"

#: Payload key: sanitized organization name supplied by the IdP alongside
#: :data:`GRANT_DEAD_REASON_KEY` (e.g. Radient org-MFA refresh refusal). Written
#: and cleared alongside :data:`GRANT_DEAD_REASON_KEY` so copy can name the
#: enforcing org ("Acme requires two-step verification") without re-posting the
#: dead refresh token. Never stored raw: sanitized at write and read time.
GRANT_DEAD_ORG_NAME_KEY = "grant_dead_org_name"

#: Payload key: an operator-signed delegation is IN FORCE for this login, so this
#: device must not present its refresh token (design §3.2, Fence 1). Written by the
#: owner's mint and cleared by its handback adoption or revoke.
#:
#: A ROW key rather than a process flag, for the reason F2 in
#: ``network/credentials/owner.py`` states: the CLI is another process, and a
#: delegation that one process knows about is one that every other process on this
#: device would POST through. The value is the record named in the design
#: (``device``, ``grant_id``, ``epoch``, ``issued_at``, ``not_after``, ``state``);
#: :meth:`AuthStore._delegated` folds ``not_after`` to ``expired`` on read so a
#: crashed delegation cannot wedge the login forever.
#:
#: The key is spelled here, in the provider store, because this is the only place
#: a POST can happen — the record has to be readable from the seam that decides it,
#: not through a second hop that a future edit could forget to take.
REFRESH_DELEGATE_KEY = "refresh_delegate"

#: Payload key (epoch ms): this row's login is LENT for renewal to a node
#: (``network/credentials/renewal.py``, state ``lent``) and the IdP refused the
#: owner's own refresh token. That is NOT a dead grant while a write-back is still
#: possible — the node may have renewed the family and be about to hand it back
#: (design mesh-credential-renewal §B.4). So the tombstone is withheld, the row
#: refuses to present again (``RefreshDelegatedError``), and the node's write-back
#: clears it. Only a lent row ever carries it.
AWAITING_WRITEBACK_KEY = "awaiting_writeback_at"

#: How long :data:`AWAITING_WRITEBACK_KEY` may hold a lent login (ms). Equal to
#: ``network/credentials/renewal.RETURN_CAP_S`` (a test pins the equality; this
#: module cannot import the network package): past it the node has certainly
#: dropped anything newer, so the refused token was the family's last and the row
#: reads as signed out ("sign in again") instead of waiting for ever (#3955 M2).
AWAITING_WRITEBACK_CAP_MS = 7 * 86_400_000

#: Payload key: this row is a node's CUSTODY of a login another device lent it
#: (``renewal.node_store``), named ``<owner device>:<credential key>``. It gives
#: the row its OWN dedupe identity (:func:`_identity_key_for`), so a lent pair can
#: never land on — and overwrite — the node's own sign-in to the same account
#: (#3955 M4). The node's own login keeps its account identity; the two rows
#: never meet.
MESH_CUSTODY_IDENTITY_KEY = "mesh_custody_identity"

#: Payload key: this login's family has MOVED — a delegated node reported that the
#: family was refreshed somewhere this device cannot see (§3.5). A tombstone with
#: the tombstone's semantics and its own NAME, so a surface can say "being refreshed
#: by <node>" / "sign in here to take the login back" instead of "the provider
#: refused". Value is the epoch milliseconds the report was recorded at, the same
#: unit :data:`GRANT_DEAD_AT_KEY` uses on this row.
REFRESH_FAMILY_MOVED_KEY = "refresh_family_moved"

#: The record states that keep this device out of the POST path. ``recalled`` is
#: the handback's middle state and is deliberately INCLUDED: the promise not to
#: POST is made at message 2, while the token is still on the node.
_REFRESH_DELEGATION_LIVE_STATES = frozenset({"active", "recalled"})

#: How long an IN-DOUBT "presented but unacknowledged" send marker stays live
#: (see :data:`REFRESH_SEND_UNCONFIRMED_KEY` and :data:`SEND_SHAPE_UNKNOWN`).
#:
#: The marker exists to stop us re-presenting a token an exchange may already
#: have spent, so the only window it may cover is the one in which such an
#: exchange could still be running — and that window is already named here: the
#: invariant is *never re-present a token while an exchange may be in flight
#: anywhere*, and :data:`AUTH_REFRESH_LEASE_MS` is the store's own statement of
#: it (the wall-clock cap on one exchange plus a per-operation timeout of margin
#: for the holder's descheduling). DERIVED from those two numbers rather than
#: typed, so this bound cannot drift below the window it must outlive: 90 + 30 =
#: 120 s. The alternative — a per-op timeout of margin on its own — is the
#: arithmetic that produced the lease's own defect, where two constants that had
#: to keep an order drifted apart.
#:
#: SUPERSEDES the deliberate one-hour bound of review round 1, R3, and the thing
#: that bound got wrong is what makes this a defect fix rather than a tuning: an
#: hour is not "at most one sign-in", it is LONGER THAN THE BEARER IT IS ARMED
#: AGAINST. Radient mints ``expires_in = 3600`` minus a 5-minute skew
#: (``providers/oauth/radient.py``) — 55 minutes of usable bearer — and a refresh
#: is triggered exactly when that bearer is due or expired, which is the moment a
#: marker gets armed. So a marker armed then outlives the bearer by construction,
#: and from bearer death to marker expiry there is no usable bearer and no
#: permitted refresh: a guaranteed outage, not the "degraded" state the hour was
#: meant to buy. Measured on the operator's machine: 640 consecutive poll
#: refusals (~1.8 h at the connector's 10 s cadence) on a credential whose bearer
#: had already expired, while every surface reported an expired login.
#:
#: 120 s is strictly inside the bearer's own life, so the worst case after one
#: unconfirmed send is a ~2-minute deferral that clears itself, with two honest
#: exits: the refresh lands (the token was never spent), or the next attempt
#: earns ``invalid_grant``, the tombstone is written and the surfaces say "sign in
#: again" — the same verdict the hour produced, 58 minutes earlier.
#:
#: The two boundaries are pinned by tests so a later edit cannot re-break either:
#: GREATER than :data:`AUTH_REFRESH_LEASE_MS` (a peer that takes the lease the
#: instant it expires arms a marker of its own for the same token, and a bound
#: that lapsed before that peer's exchange could still be on the wire would
#: re-present a token that may already be spent), GREATER than
#: :data:`DEFAULT_BLOCK_MS` (below it, the block ``_resolve`` writes would lift
#: while this marker still suppressed the row), and SHORTER than the 55-minute
#: bearer the marker is armed against.
#:
#: It bounds ONE DEFERRAL, NOT THE STATE, and that distinction matters to every
#: sentence that quotes it: the marker is armed before EVERY POST, so an endpoint
#: that stalls past the budget on each attempt arms a fresh window each time and a
#: repeating stall keeps the row deferred in ~2-minute cycles. The copy therefore
#: carries the escalation for the persisting case rather than an absolute that says
#: nothing else is ever needed.
#:
#: What this costs, stated plainly: the round-1 property "you have an hour to
#: notice and sign in" is gone. What it buys: an outage becomes a deferral.
UNCONFIRMED_SEND_TTL_S = AUTH_REFRESH_LEASE_MS / 1000 + PROVIDER_REFRESH_HTTP_TIMEOUT_S

#: How long an ANSWERED send marker stays live — :data:`SEND_SHAPE_ANSWERED`.
#:
#: An endpoint that ANSWERED (a 5xx, a 429, a non-terminal 4xx) failed to prove
#: anything about our token, so the marker is kept — a provider that commits the
#: rotation and THEN fails the response leaves the row holding a spent token, and
#: re-presenting that is the family-revoking POST. But its evidence is much
#: weaker than the in-doubt shape's: the endpoint was reachable and its own code
#: decided what to say, which is the ordinary "the provider had a bad minute"
#: shape this repo's own merged e2e test calls "not the account's fault: retry,
#: do not re-sign-in". Believing the marker for an hour turned that into a
#: suppressed account until the user signed in again (review round 1, R3).
#:
#: ``DEFAULT_BLOCK_MS`` — the window the cascade ALREADY refuses a credential
#: whose refresh failed for, in every process sharing the DB. So the observable
#: healing cadence for a transient fault is the one it always had: the account
#: is out for a block window, then the next attempt may present the token again.
#: What changes is only that the diagnosis does not re-POST inside that window.
ANSWERED_SEND_TTL_S = DEFAULT_BLOCK_MS / 1000

#: Marker shapes, stored IN the marker so the two bounds above cannot be
#: confused at read time. ``SEND_SHAPE_UNKNOWN`` is the exchange's outcome never
#: arriving; ``SEND_SHAPE_ANSWERED`` is an answer that proves nothing about our
#: token. A THIRD shape — provably never sent — is not stored at all: it is
#: resolved on the spot by clearing the marker (see ``_refresh_request_never_sent``).
SEND_SHAPE_UNKNOWN = "unknown"
SEND_SHAPE_ANSWERED = "answered"

#: Hard ceiling on ANY credential block, whatever computed it (a usage
#: reset estimate, a provider Retry-After header, a caller's block_ms). A
#: block is a cost-avoidance backoff, not a correctness gate -- every message
#: boundary re-probes usage and the cascade re-checks blocked rows -- so no
#: reading, however large or however hostile the header, may strand an
#: account for more than this. An hour outlives a working session's need to
#: stop re-hitting a spent account, and is short enough that a wrong estimate
#: self-heals on the next boundary. Guards the days-long block a raw weekly
#: reset or a Retry-After: 604800 would otherwise write.
MAX_CREDENTIAL_BLOCK_MS = 60 * 60 * 1000  # 1 hour

#: How long a provider-fault demotion keeps a credential at the back of the pool
#: (see ``AuthStore.deprioritize_credential``). Deliberately short: the mark says
#: "this account was failing a moment ago", which stops being useful information
#: quickly, and it cannot expire by being USED -- a demoted row sorts last, so it
#: is not selected, so it never earns the success that would clear it. Two
#: minutes outlives a burst of 529s without outliving the outage that caused it.
DEPRIORITIZE_TTL_MS = 120_000

#: How far (in remaining-quota fraction) an account may trail the least-loaded
#: account and still be treated as EQUALLY good by the first-resolve pick (see
#: ``AuthStore._usage_ranked_order``). Ten points, because the pick's job is
#: to keep the pool from skewing to the extremes observed in the field (three
#: accounts at 65-99% of their 5-hour window while two sat at 6% and 29%),
#: not to chase the single emptiest account: several sessions and subagents
#: start within the same minute, and with a zero-width bucket every one of
#: them would land on the same row and drain it. Within the bucket the
#: existing per-session hash spreads them.
USAGE_PICK_TOLERANCE = 0.10

#: A cached usage report older than this is treated as UNKNOWN by the
#: first-resolve pick rather than trusted -- UNLESS every window it measures
#: still names a reset in the future, in which case it stays trusted at any
#: age (see ``AuthStore._cached_remaining_fraction``). Thirty minutes: the
#: reports come from the message-boundary preflight of whichever sessions
#: are active, so on a busy machine they are minutes old. The exception is
#: what makes the cutoff safe in both directions: usage inside a rolling
#: window only rises until the window resets, so an old report whose windows
#: have not rolled over is a LOWER bound on how full the account is, and
#: discarding it let a 99%-full account with a two-hour-old report rank as
#: neutral and collect most of the new sessions (observed, live). A report
#: whose window HAS since reset says nothing about the account now, and one
#: with no reset timestamps cannot be told apart from it. Longer than the
#: report TTL on purpose -- the cache serves expired rows precisely so a
#: stale-but-recent answer beats no answer.
USAGE_PICK_MAX_REPORT_AGE_MS = 30 * 60_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS auth_credentials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  provider TEXT NOT NULL,
  credential_type TEXT NOT NULL,
  data TEXT NOT NULL,
  disabled_cause TEXT DEFAULT NULL,
  identity_key TEXT DEFAULT NULL,
  login_incarnation TEXT DEFAULT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_auth_provider ON auth_credentials(provider);
CREATE INDEX IF NOT EXISTS idx_auth_provider_identity
  ON auth_credentials(provider, identity_key) WHERE identity_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS auth_credential_blocks (
  credential_id INTEGER NOT NULL,
  provider_key TEXT NOT NULL,
  block_scope TEXT NOT NULL DEFAULT '',
  blocked_until_ms INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (credential_id, provider_key, block_scope)
);
CREATE INDEX IF NOT EXISTS idx_auth_credential_blocks_expires
  ON auth_credential_blocks(blocked_until_ms);

CREATE TABLE IF NOT EXISTS auth_credential_refresh_leases (
  credential_id INTEGER PRIMARY KEY,
  holder TEXT NOT NULL,
  expires_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_store_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""


def failure_block_window(
    retry_after_ms: int | None,
    *,
    usage_limited: bool,
    model_id: str = "",
    floor_ms: int = DEFAULT_BLOCK_MS,
) -> tuple[str, int]:
    """``(block_scope, block_ms)`` for a credential that just failed: the ONE rule.

    WHY THIS IS A FUNCTION: the window a failing credential sits out used to be
    spelled inline in :meth:`AuthStore.rotate_sibling`, so the only credential
    that obeyed it was a LOCAL row. A row borrowed over the mesh answered the same
    ``429 … retry in 24h`` and was asked again on the very next request, because
    nothing on the borrower remembered it (``MeshCredentialClient.report_sync``
    now calls this too). Both sides read the same rule here so they cannot drift.

    The rule itself is unchanged: the provider's advertised wait, floored at
    ``floor_ms`` and capped at :data:`MAX_CREDENTIAL_BLOCK_MS` — the ceiling
    :meth:`AuthStore.block_credential` already applied to every local block, so
    a ``retry in 24h`` rests a row for an hour and is then re-probed once rather
    than stranded for a day on one reading. A usage-limit verdict on a model
    with a parsable family is scoped to that family (see ``rotate_sibling`` for
    why the family is the under-block side that heals); anything else is
    account-wide.
    """
    from local_operator.model.registry import model_family

    family = model_family(model_id) if model_id else ""
    scope = f"model:{family}" if (usage_limited and family) else ""
    if usage_limited and retry_after_ms is not None and 0 < int(retry_after_ms) <= 30_000:
        # Short burst RPM/TPM/concurrency 429s advertise an explicit brief
        # backoff; keep cross-process blocks proportionate instead of flooring
        # a 2-second burst to a full 60-second outage across all sessions.
        window = max(5_000, int(retry_after_ms))
    else:
        window = max(floor_ms, int(retry_after_ms or 0))
    return scope, min(window, MAX_CREDENTIAL_BLOCK_MS)


def block_scope_gates(scope: str, model_id: str) -> bool:
    """Whether a block written with ``scope`` stops a request for ``model_id``.

    The read half of :func:`failure_block_window`, shared for the same reason:
    an account-wide block (``""``) gates every model, a ``model:<slug>`` block
    gates exactly the models whose id contains the slug — the predicate
    :meth:`AuthStore.is_blocked_for_model` applies to its stored rows.
    """
    if not scope:
        return True
    lowered = (model_id or "").lower()
    return bool(lowered) and scope.removeprefix("model:") in lowered


class AuthStoreError(Exception):
    """Credential resolution/refresh failure (never a bare sqlite error)."""


class AuthStoreBusyError(AuthStoreError):
    """Another thread or process held the bootstrap guard past its deadline.

    A TYPE rather than only a sentence because callers act on it differently from
    every other store failure: it is local lock contention (several `lop`
    processes opening the store at once on a loaded machine), it says nothing
    about the login or the network, and it clears as soon as the other opener
    finishes. The tunnel connector retries it briefly and reports it as "local
    credential store busy" instead of blaming Radient; matching the message
    text for that would break on the first copy edit. Still an `AuthStoreError`,
    so every existing `except AuthStoreError` keeps catching it.
    """


# Bootstrap exclusion is private to AuthStore, not a new general locking API.
# SQLite serializes our BEGIN/ALTER, but WAL initialization happens BEFORE that
# transaction and two direct constructors can conflict there (SQLITE_BUSY5).
_AUTH_BOOTSTRAP_TIMEOUT_S = 5.0
_bootstrap_clock = time.monotonic


@dataclasses.dataclass
class _BootstrapEntry:
    mutex: LockType = dataclasses.field(default_factory=threading.Lock)
    users: int = 0  # holders AND waiters; never remove a live waiter's identity
    owner: int | None = None


_BOOTSTRAP_REGISTRY_LOCK = threading.Lock()
_BOOTSTRAP_ENTRIES: dict[str, _BootstrapEntry] = {}
_BOOTSTRAP_FDS: set[int] = set()


def _bootstrap_before_fork() -> None:
    # Opening/registering and closing/removing descriptors share this lock, so
    # a child cannot inherit an unregistered descriptor through a fork gap.
    _BOOTSTRAP_REGISTRY_LOCK.acquire()


def _bootstrap_parent_after_fork() -> None:
    _BOOTSTRAP_REGISTRY_LOCK.release()


def _bootstrap_child_after_fork() -> None:
    global _BOOTSTRAP_REGISTRY_LOCK, _BOOTSTRAP_ENTRIES, _BOOTSTRAP_FDS
    for fd in _BOOTSTRAP_FDS:
        # NEVER LOCK_UN: inherited descriptors share the parent's open-file
        # description. Closing only the child's copy leaves its exclusion live.
        with suppress(OSError):
            os.close(fd)
    _BOOTSTRAP_REGISTRY_LOCK = threading.Lock()
    _BOOTSTRAP_ENTRIES = {}
    _BOOTSTRAP_FDS = set()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_bootstrap_before_fork,
        after_in_parent=_bootstrap_parent_after_fork,
        after_in_child=_bootstrap_child_after_fork,
    )


def _verify_bootstrap_file(
    path: Path, fd: int, owner: int | None, *, require_mode: bool = True
) -> None:
    opened = os.fstat(fd)
    named = path.lstat()
    if (
        not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(named.st_mode)
        or opened.st_nlink != 1
        or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)
    ):
        raise AuthStoreError("AuthStore bootstrap lock is not the original regular file")
    if os.name != "nt" and (
        opened.st_uid != owner or (require_mode and stat.S_IMODE(opened.st_mode) != 0o600)
    ):
        raise AuthStoreError("AuthStore bootstrap lock must have the database owner and mode0600")


def _open_bootstrap_file(path: Path, database: Path) -> int:
    # Keep the capability guard explicit: the portability audit recognizes
    # statement guards, and non-POSIX hosts must never call an absent API.
    uid: int | None = None
    if hasattr(os, "geteuid"):
        uid = os.geteuid()
    database_stat = database.stat() if database.exists() else None
    owner = database_stat.st_uid if database_stat is not None and uid is not None else uid
    if owner != uid and uid != 0:
        raise AuthStoreError("AuthStore bootstrap requires the database owner")
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    # No chmod/chown of pre-existing files. In particular, do not follow a
    # sidecar symlink or 'repair' somebody else's lock into a credential lock.
    with _BOOTSTRAP_REGISTRY_LOCK:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
            created = True
        except FileExistsError:
            prior = path.lstat()
            if not stat.S_ISREG(prior.st_mode):
                raise AuthStoreError("AuthStore bootstrap lock must not be a symlink")
            fd = os.open(path, flags)
            created = False
        _BOOTSTRAP_FDS.add(fd)
    try:
        if created:
            _verify_bootstrap_file(path, fd, uid, require_mode=False)
            if os.name != "nt":
                os.fchmod(fd, 0o600)
            if owner != uid:
                # Root opening an EXISTING user-owned DB must not strand a
                # root-owned sidecar. Only our fresh verified file may change
                # owner; an existing foreign/misowned sidecar is never changed.
                # A transfer still requires root and a real database owner;
                # the optional-UID platform path must fail closed, not supply
                # an invented owner merely to satisfy the integer-only API.
                if owner is None or uid != 0 or database_stat is None or not hasattr(os, "fchown"):
                    raise AuthStoreError("Cannot create a bootstrap lock for this database owner")
                os.fchown(fd, owner, database_stat.st_gid)
        _verify_bootstrap_file(path, fd, owner)
        return fd
    except BaseException:
        with _BOOTSTRAP_REGISTRY_LOCK:
            _BOOTSTRAP_FDS.discard(fd)
            os.close(fd)
        raise


@contextmanager
def _auth_bootstrap_guard(database: Path) -> Iterator[None]:
    """Serialize the WHOLE writable bootstrap on one canonical filesystem DB.

    A single5s deadline covers thread and nonblocking process-lock acquisition;
    SQLite's own5s timeout is unchanged, and no SQL BUSY retry is introduced.
    Persistent0600 sidecars are never unlinked (unlink splits lock identities).
    This coordinates cooperating upgraded writers in the existing trusted
    private-store directory, not hostile same-UID directory replacement or
    hardlink aliases, which do not share a supported SQLite WAL filename.
    """
    if str(database) == ":memory:":
        yield
        return
    database = database.resolve()
    key = str(database)
    pid = os.getpid()
    ident = threading.get_ident()
    deadline = _bootstrap_clock() + _AUTH_BOOTSTRAP_TIMEOUT_S
    with _BOOTSTRAP_REGISTRY_LOCK:
        entry = _BOOTSTRAP_ENTRIES.setdefault(key, _BootstrapEntry())
        if entry.owner == ident:
            raise AuthStoreError("Recursive AuthStore bootstrap on the same database")
        entry.users += 1
    held = False
    locked = False
    fd: int | None = None
    try:
        remaining = deadline - _bootstrap_clock()
        if remaining <= 0 or not entry.mutex.acquire(timeout=remaining):
            raise AuthStoreBusyError("Timed out acquiring AuthStore bootstrap thread guard")
        held = True
        with _BOOTSTRAP_REGISTRY_LOCK:
            entry.owner = ident
        # The sidecar needs its parent first; mkdir is idempotent and no DB or
        # credential byte is opened until both exclusion layers have succeeded.
        database.parent.mkdir(parents=True, exist_ok=True)
        lock_path = database.with_name(database.name + ".bootstrap.lock")
        fd = _open_bootstrap_file(lock_path, database)
        while True:
            if _bootstrap_clock() >= deadline:
                raise AuthStoreBusyError("Timed out acquiring AuthStore bootstrap process guard")
            if _try_lock(fd):
                locked = True
                break
            # Nonblocking OS lock only; this wait spends the SAME deadline.
            threading.Event().wait(min(0.025, max(0.0, deadline - _bootstrap_clock())))
        _verify_bootstrap_file(
            lock_path,
            fd,
            (
                database.stat().st_uid
                if database.exists()
                else (os.geteuid() if hasattr(os, "geteuid") else None)
            ),
        )
        yield
    finally:
        # A child at fork already closed copied fds and reset the registry.
        # Touching an old fd number there could unlock/close a NEW child's file.
        if os.getpid() == pid:
            original_error = sys.exc_info()[1]
            cleanup_error: BaseException | None = None
            try:
                if fd is not None:
                    try:
                        if locked:
                            _unlock(fd)
                    except BaseException as error:
                        cleanup_error = error
                    finally:
                        with _BOOTSTRAP_REGISTRY_LOCK:
                            _BOOTSTRAP_FDS.discard(fd)
                            try:
                                os.close(fd)
                            except BaseException as error:
                                if cleanup_error is None:
                                    cleanup_error = error
            finally:
                # Even an unlock/close failure must not strand thread waiters
                # or keep a dead path entry alive in this process forever.
                with _BOOTSTRAP_REGISTRY_LOCK:
                    if held:
                        entry.owner = None
                        entry.mutex.release()
                    entry.users -= 1
                    if entry.users == 0:
                        _BOOTSTRAP_ENTRIES.pop(key, None)
            if cleanup_error is not None:
                if original_error is not None:
                    original_error.add_note(f"AuthStore guard cleanup: {cleanup_error!r}")
                else:
                    raise cleanup_error


class CredentialInvalidError(AuthStoreError):
    """The row's grant is dead; retrying cannot revive it, only a re-login can.

    The store-level face of
    :class:`~local_operator.providers.oauth.callback_server.InvalidGrantError`.
    It stays a subclass of :class:`AuthStoreError` so every existing handler
    (the cascade rotating to a sibling, ``ensure_oauth_fresh`` swallowing to
    ``None``) behaves exactly as before; callers that must tell a permanent
    failure from an outage -- ``/usage`` is the first -- catch this instead.

    Raising it is a STATEMENT ABOUT THE GRANT, not a routing decision: nothing
    here disables, blocks or deletes the row. The login is still the user's,
    and the panel keeps showing it.
    """


class RefreshUnconfirmedError(AuthStoreError):
    """A refresh was NOT attempted this time because the token is in doubt.

    Raised instead of presenting a refresh token whose LAST exchange is not
    settled — either its outcome never arrived (:data:`SEND_SHAPE_UNKNOWN`) or an
    answer arrived that proved nothing about it (:data:`SEND_SHAPE_ANSWERED`).
    Presenting it again is the reuse-detection POST that revokes the whole token
    family, so it is deferred instead.

    Deliberately NOT a :class:`CredentialInvalidError`: nothing here says the
    credential is bad, and the remedy is not "sign in again" even though that is
    the only way to recover *immediately* — the state also self-heals at the
    marker's expiry (:data:`UNCONFIRMED_SEND_TTL_S` / :data:`ANSWERED_SEND_TTL_S`),
    which is why the message names both. Since
    :data:`UNCONFIRMED_SEND_TTL_S` is bounded by one exchange window rather than
    by an hour, that self-healing exit is now the ordinary one and a sign-in is
    the ESCALATION for a deferral that outlives it: the message says so, and the
    surfaces that render it (``tunnels/gateway.py``'s ``RELAY_DETAIL`` and
    ``tunnels/cli.py``'s status line) say so too, because "your login expired,
    sign in" is what this state used to be reported as and it was wrong twice —
    the check had run, and nothing about the login had changed. A caller that
    switches on the class (``list_oauth_accesses`` does, to log the state rather
    than debug-swallow it) can tell "deferred" from "this credential is
    unusable", which is the same distinction the MCP sibling draws with
    ``McpRefreshContendedError``.

    ``_resolve`` treats it as an ordinary failed refresh — a ``DEFAULT_BLOCK_MS``
    block and move on — and that is deliberate after review round 1. The state it
    describes IS a credential that cannot mint a bearer right now, which is
    exactly what the block is for, and the merged failover test
    (``test_its_credential_read_neither_blocks_nor_repoints_the_turn``) needs an
    ordinary request to still block, or its control stops discriminating. What a
    peer's IN-FLIGHT refresh gets is different and is not this: it is served the
    stored row, because a peer working is not a verdict about anything (see
    ``_served_while_contended``).
    """


class RefreshDelegatedError(AuthStoreError):
    """A refresh was NOT attempted because another device is authorised to do it.

    Raised at the seam immediately before any path that could present this row's
    refresh token, when :data:`REFRESH_DELEGATE_KEY` says an operator-signed
    delegation for this login is in force (design §3.2). This is Fence 1: the
    exclusivity is a STATE, not a race — while the delegation stands, exactly one
    device holds authority to POST, and this one is not it.

    Deliberately NOT a :class:`CredentialInvalidError`, for the same reason
    :class:`RefreshUnconfirmedError` is not: nothing here says the login is bad.
    The bearer this row still holds keeps being served (§3.2: the gate decides
    only against PRESENTING a refresh token, never against serving a working
    bearer), and the state ends by handback, revoke or expiry. The message says
    which device holds it, because "your login is broken" would be false twice —
    the login works, and the operator can take it back.
    """

    def __init__(self, message: str, *, device: str = "", not_after: float = 0.0) -> None:
        super().__init__(message)
        self.device = device
        self.not_after = not_after


class LendClaimPendingError(RefreshDelegatedError):
    """The OWNER did not present a LENT login's refresh token yet (mesh-credential-
    renewal §B.3 R3/R4): the node holding it is being asked, or has not answered.

    A separate class so :meth:`AuthStore.get_api_key` can tell it from a refusal
    that is about the login (#3955 Q2): "checking with <node>" is a question in
    flight, not a broken credential, and the 60 s backoff a real refusal earns
    would keep the login unusable long after the node answered. Nothing was
    presented; the next request re-asks the fence, which is a row read.
    """


@dataclasses.dataclass
class StoredCredential:
    """One row of ``auth_credentials`` with its parsed payload."""

    id: int
    provider: str
    credential_type: str  # 'api_key' | 'oauth'
    data: dict[str, Any]
    disabled_cause: str | None = None
    identity_key: str | None = None
    created_at: int = 0
    updated_at: int = 0


def aggregate_dead_grant_rows(
    rows: Iterable[Any],
    provider: str,
    *,
    row_is_dead: Callable[[Any], bool],
    row_dead_reason: Callable[[Any], Any] | None = None,
) -> tuple[bool, str | None]:
    """Aggregate ENABLED rows without reopening the credential store.

    Readers take the ROW, not its id: failover retains its id-based store
    adapters, while read-only projections can classify the payload they already
    loaded without an N+1 ``get_credential`` call. Callers retain their own
    enabled-row adaptation; exceptions propagate to the callers' fallbacks.
    """
    enabled = list(rows)
    if provider == "google-ai-ultra":
        # Account choice is part of the death verdict: a healthy sibling must
        # not hide a dead explicitly selected account (or vice versa).
        selected = AuthStore.google_ai_ultra_account(enabled)
        enabled = [selected] if selected is not None else []
    if not enabled or not all(
        row.credential_type == "oauth" and row_is_dead(row) for row in enabled
    ):
        return False, None
    reasons: set[str | None] = {None}
    if row_dead_reason is not None:
        reasons = {
            value if isinstance(value, str) else None
            for value in (row_dead_reason(row) for row in enabled)
        }
    return True, (reasons.pop() if len(reasons) == 1 else None)


#: How much of an identity label a surface may show. Long enough for a real
#: email or an org name, short enough that a pathological payload cannot push
#: a row's layout around; the census has published this bound since its first
#: release (``/v1/auth/status``'s ``identity_label``).
IDENTITY_LIMIT = 256


def credential_identity(credential: "StoredCredential | Mapping[str, Any]") -> str | None:
    """The account label a credential carries, or ``None`` when it has none.

    ONE derivation, because it had been spelled inline wherever a human needed
    to tell two accounts apart -- the census's account list, the CLI's status
    listing and its login receipt, and (this change) the provider view that
    puts the label on a ``/logout`` row.

    ``email -> account_id -> org_name``, each truncated to
    :data:`IDENTITY_LIMIT`. The order is the one those call sites already used
    and the one a person recognises: an email names an account where an opaque
    id does not.

    Deliberately NOT ``identity_key``: that column is the DEDUPE key (see
    ``_identity_key_for``), and for an OAuth payload with no IdP identity it is
    the synthetic constant ``oauth:<provider>`` -- a fact about storage, not a
    fact about whose account this is.

    Accepts a bare credential mapping as well as a row, because the login
    receipt derives the label from the payload BEFORE the row exists (the
    fresh grant is stamped and stored in the same breath). Duck-typed on
    ``.data`` for a NON-``StoredCredential`` row shape (the tests' fakes, an
    embedding front end's) rather than falling into the mapping branch and
    raising ``AttributeError``.
    """
    if isinstance(credential, StoredCredential):
        data: Mapping[str, Any] = credential.data
    else:
        data = getattr(credential, "data", credential)
    # An Amazon Bedrock row names itself by its connection label ("dev ·
    # us-east-1"), never by its descriptor ``key`` (design §8): the label is
    # what the operator chose, and the descriptor is storage plumbing.
    bedrock = data.get("bedrock")
    if isinstance(bedrock, Mapping) and bedrock.get("label"):
        return str(bedrock["label"])[:IDENTITY_LIMIT]
    for field in ("email", "account_id", "org_name"):
        value = data.get(field)
        if value:
            return str(value)[:IDENTITY_LIMIT]
    return None


@dataclasses.dataclass(frozen=True)
class RowQuotaFact:
    """One enabled row's quota gates, as :meth:`AuthStore.quota_eligibility` read them.

    Non-secret by construction: an id, two remainders and a verdict word.
    """

    credential_id: int
    #: The persisted block's remainder for the model (``blocked_remaining_ms``); 0 = none.
    blocked_ms: int
    #: The selector's usage verdict: ``healthy``/``reserve``/``depleted``/``unknown``.
    usage_state: str
    #: For a ``depleted`` verdict, ms until a FRESH report proves it reopens;
    #: ``None`` when that is not proven (stale evidence, no stated reset).
    usage_depleted_reopens_ms: int | None = None

    @property
    def quota_limited(self) -> bool:
        """Out of the selection for quota alone — a live block or spent usage."""
        return self.blocked_ms > 0 or self.usage_state == "depleted"

    @property
    def wait_ms(self) -> int | None:
        """When BOTH gates are open again, or ``None`` when that is not proven."""
        if self.usage_state != "depleted":
            return self.blocked_ms
        if self.usage_depleted_reopens_ms is None:
            return None
        return max(self.blocked_ms, self.usage_depleted_reopens_ms)


@dataclasses.dataclass(frozen=True)
class QuotaEligibility:
    """Every candidate row's quota gates, and what they prove about the pool."""

    rows: tuple[RowQuotaFact, ...] = ()

    @property
    def all_quota_limited(self) -> bool:
        """True only when there ARE rows and quota alone excludes every one.

        An ``unknown`` verdict is not a limit (the selector fails open on it),
        so one row with no usable evidence keeps this False — an empty pick
        must then have another cause, and no quota claim is made.
        """
        return bool(self.rows) and all(row.quota_limited for row in self.rows)

    @property
    def retry_after_ms(self) -> int:
        """The earliest PROVEN reopening across the pool, or 0 when none is proven.

        All rows must have a proven reopening: a row whose own reopening is
        unknown could serve sooner than any stated one, so the earliest stated
        time would be a claim the evidence does not support.
        """
        if not self.all_quota_limited:
            return 0
        waits = [row.wait_ms for row in self.rows]
        if any(wait is None for wait in waits):
            return 0
        return min(int(wait) for wait in waits if wait is not None)


@dataclasses.dataclass(frozen=True)
class OAuthAccess:
    """The identity-carrying credential record handed to wire clients.

    ``get_oauth_access()``: everything a provider-specific request
    shaper needs beyond the bare bearer — which account/org pays, and
    whether the token is OAuth (needs provider-specific auth headers/routes)
    or a plain API key.
    """

    access_token: str
    credential_id: int
    account_id: str | None = None
    email: str | None = None
    org_id: str | None = None
    api_endpoint: str | None = None
    kind: str = "oauth"  # 'oauth' | 'api_key'
    #: The full stored credential dict, when this row is OAuth. The wire's
    #: bearer is ``access_token`` (already mapped through the provider's
    #: ``get_api_key``), but some providers split duties across two tokens —
    #: the QwenCloud Token Plan infers on a pasted ``sk-sp-…`` key while quota
    #: needs the OAuth ``access`` — and a usage fetcher must see the raw row
    #: to spend the right one. None for plain API-key rows.
    raw: dict[str, Any] | None = None
    #: True when this row's stored grant was refused as permanently dead, so
    #: no bearer could be minted and none ever will be until the user runs
    #: ``/login <provider>`` again. Carried on the identity record rather than
    #: signalled by omission because omission is exactly what made this state
    #: indistinguishable from a transient outage: the row simply vanished
    #: from the usage fetch and the panel reported stale numbers forever.
    #: ``access_token`` is empty whenever this is set.
    credential_invalid: bool = False
    # Captured from the selected stored row, never inferred from a mutable
    # current-account pointer when a slower request eventually completes.
    account_created_at: int = 0
    #: The opaque, non-secret ``account_ref`` of the stored row this record was
    #: built from (``providers/account_provenance.py``), set by the store that owns
    #: the row. A mesh borrower carries the OWNER's ref here; its own synthetic
    #: credential id must never be hashed into one.
    account_ref: str | None = None
    # Owner-local audit observation, never routing/identity equality evidence.
    selection: SelectionExplanation | None = dataclasses.field(
        default=None, compare=False, repr=False, kw_only=True
    )


def default_db_path() -> Path:
    return config_dir() / "auth.db"


#: Process-level stores handed out by :func:`shared_auth_store`.
#:
#: Keyed on everything that can change an ANSWER, not merely on the file: the
#: resolved ``auth.db`` path, the canonical config ROOT the env tier reads its
#: provider-class store rows from, and the config-derived override tier. Two
#: callers that would resolve a provider's key differently must not be handed
#: one store — see :func:`shared_auth_store`.
#:
#: Ordered, and bounded at :data:`_SHARED_STORES_MAX`. The bound is what keeps
#: this from trading a per-call connection for a per-ROOT one that is never
#: released: a test session reaches the classification leg with a fresh
#: ``tmp_path`` per test, so an unbounded map grows a connection (three file
#: descriptors with WAL sidecars) per test in a worker. That is the exact shape
#: that already hit ``EMFILE`` under the default 256-descriptor limit here — see
#: :meth:`AuthStore._usage_ranked_order`, which closes the usage cache per
#: ranking for this reason. Eight is far above any real process's credential
#: roots (one, plus an isolated or server root) and 24 descriptors at worst.
_SHARED_STORES: (
    "OrderedDict[tuple[str, str, tuple[tuple[str, str], ...], tuple[int, int] | None], AuthStore]"
) = OrderedDict()
_SHARED_STORES_MAX = 8

#: Guards the map, and is held ACROSS the ``AuthStore()`` construction inside
#: :func:`shared_auth_store` — which is the point rather than an accident. The
#: construction is the expensive part (connect + 3 PRAGMAs + schema DDL + 3
#: chmods, measured at ~1.6 ms and up to 9.2 ms under fleet load), so two
#: threads racing for the first store must produce ONE connection, not two.
_SHARED_STORES_LOCK = threading.Lock()

#: The one worker ``AuthStore._rows_in_selection_order`` reads a tier on.
#:
#: WHY A LANE OF OUR OWN. ``asyncio.to_thread`` rides the process-wide default
#: executor (up to 32 threads), so a burst of concurrent resolves -- every open
#: window polls the voice/STT readiness probe, which asks per rung -- fanned the
#: store's ONE serialized SQLite connection out over many threads at once. It
#: also puts the read in the same queue as every transcript parse in flight. A
#: single worker keeps the tier reads serialized exactly as they were on the
#: loop, just off it.
_SELECTION_LANE: ThreadPoolExecutor | None = None
_SELECTION_LANE_LOCK = threading.Lock()


def _prioritize_auth_worker() -> None:
    """Promote ``lop-auth-read`` to user-initiated QoS inside ``lop serve`` (no-op elsewhere).

    Uses ``sys.modules`` so non-serve callers never cold-import ``server.serve_qos``.
    """
    serve_qos = sys.modules.get("local_operator.server.serve_qos")
    promote = getattr(serve_qos, "prioritize_worker_thread", None)
    if callable(promote):
        promote()


def _selection_lane() -> ThreadPoolExecutor:
    global _SELECTION_LANE
    with _SELECTION_LANE_LOCK:
        if _SELECTION_LANE is None:
            _SELECTION_LANE = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="lop-auth-read",
                initializer=_prioritize_auth_worker,
            )
        return _SELECTION_LANE


def shutdown_selection_lane(*, wait: bool = False) -> None:
    """Stop the tier-read lane (``wait=True`` joins its worker); tests use it."""
    global _SELECTION_LANE
    with _SELECTION_LANE_LOCK:
        lane, _SELECTION_LANE = _SELECTION_LANE, None
    if lane is not None:
        lane.shutdown(wait=wait, cancel_futures=True)


def _canonical_config_root(config_root: Path | None) -> Path:
    """The config root a store built with ``config_root`` will actually read.

    ``None`` is NOT a third root. Every consumer of this argument resolves it as
    ``config_dir()`` — ``secrets/keys.secrets_dir`` is literally
    ``(base if base is not None else config_dir())`` — so keying ``None`` apart
    from ``config_dir()`` would open two connections to one root for no
    answer-level reason, which is the duplication this accessor exists to
    remove. Canonicalising is therefore exactly answer-preserving rather than
    merely convenient: the two spellings denote the same directory by
    construction.
    """
    return config_root if config_root is not None else config_dir()


def _file_identity(path: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` for the file at ``path``, or ``None`` if it is absent.

    The accessor keys on this, and it is a CORRECTNESS component rather than
    bookkeeping. A live SQLite connection is bound to the INODE it opened, not
    to the path it was opened by: if ``auth.db`` is deleted and recreated — a
    logout that wipes it, a restored backup, ``VACUUM``, or a test suite that
    recycles a temp directory — a cached connection keeps answering from the
    unlinked old file, and every new row written to the replacement is
    invisible to it. Measured, in the classification suite: two parametrized
    cases sharing a recreated ``tmp_path`` had a fresh connection see the new
    row while the shared connection still answered from the deleted one, which
    surfaced as a credential "stored by login" that the cascade could not find.

    So the identity is part of the key: a replacement moves the key, the next
    acquisition builds a store on the current file, and the stale entry is left
    to the map's bound. On a platform or filesystem that does not fill
    ``st_ino`` this degrades to the path-only behaviour it replaces rather than
    failing.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino)


def shared_auth_store(
    db_path: str | Path | None = None,
    *,
    config_dir: Path | None = None,
    config_overrides: dict[str, str] | None = None,
) -> AuthStore:
    """The process's store for one credential root — reused, not reopened.

    WHY THIS EXISTS. Constructions that only READ through the cascade were
    opening a fresh SQLite connection each: measured on this tree at seven
    connections to one ``auth.db`` per boot (``classification/vendors.py`` x3,
    ``model/configure.py`` x3, ``session_factory.py`` x1) and six per cold
    prompt, each paying connect + three ``PRAGMA`` + the schema
    ``executescript`` + three ``chmod``. They all resolve the same file with the
    same tier configuration, so the connection is shared state that was being
    rebuilt per call.

    WHO MAY USE IT, AND WHO MUST NOT.
    Only a caller whose use is a bounded read through the cascade and which
    does NOT own a close. The distinction is not stylistic — it is the one
    :func:`_release_detached_refresh` and :meth:`AuthStore.detached_refresh`
    record, and the sites that must keep their own store are:

    * The tunnels trio (``tunnels/api.py``, ``tunnels/report.py``), which sit
      inside ``with closing(AuthStore())`` precisely so the connection dies with
      the bounded call. They are the callers whose detached exchange gets its
      OWN store (:meth:`AuthStore.detached_refresh`), which is a correctness
      requirement rather than tidiness.
    * The session's store (``session_factory.py``), which
      :func:`~local_operator.session_factory.attach_auth_dispose` CLOSES on
      ``session.dispose()``. Its key would otherwise be indistinguishable from
      the classification legs' — same file, same root — and disposing one
      session would then close the store under every other reader in the
      process. That is the concrete form of the hazard
      :func:`_release_detached_refresh` warns about, and it is why ownership,
      not just the path, decides what may share.

    CLOSING. Nothing that receives this store may close it; the process's
    teardown is :func:`close_shared_auth_stores`. A caller that closes it
    anyway cannot poison the process, which is the deliberate half of the
    choice: use-after-close raises ``sqlite3.ProgrammingError`` ("Cannot operate
    on a closed database"), so this accessor REOPENS a store it finds closed
    rather than handing the corpse on. The residual window is the one no
    accessor can close — a caller already INSIDE a call when another thread
    closes — and that is why the contract is "never close what you were
    handed" rather than a promise that closing is harmless.

    THREADING. Sharing is what this store was built for, so the consolidation
    makes an existing property real rather than adding one: the connection is
    opened with ``check_same_thread=False`` and every statement goes through
    :class:`_SerializedConnection`'s reentrant mutex (see :meth:`_connect`),
    which exists so a caller on a worker thread gets a correct answer instead of
    a ``ProgrammingError``. The store already holds process-scoped routing state
    shared by every session in the process (``_round_robin``,
    ``_deprioritized``), and its per-process refresh single-flight
    (``_refresh_locks``) is per STORE — so one shared store is strictly better
    covered than three: the three classification legs previously held three
    independent "single-flight" locks for one credential. It holds no per-call
    state that a second caller could corrupt: a cursor is created and consumed
    inside one serialized statement, and every write path commits in the same
    call, so no transaction is left open across calls (checked over all thirteen
    ``commit`` sites).

    ``usage_cache`` is deliberately NOT accepted: it is an injection seam for
    tests, a per-store handle, and a caller that needs its own has no business
    sharing one.

    The map is bounded at :data:`_SHARED_STORES_MAX` roots and evicts by
    dropping its reference, never by closing — see the note there. A process
    with more distinct credential roots than that keeps working; it just stops
    reusing the least recently used ones. An entry is also keyed on the file's
    IDENTITY and not only its path, so a deleted-and-recreated ``auth.db`` is
    never served from the old connection — see :func:`_file_identity`.
    """
    resolved_db = Path(db_path) if db_path is not None else default_db_path()
    base_key = (
        str(resolved_db),
        str(_canonical_config_root(config_dir)),
        tuple(sorted((config_overrides or {}).items())),
    )
    with _SHARED_STORES_LOCK:
        # Stat BEFORE the lookup so a replaced file is a miss rather than a
        # stale hit (see :func:`_file_identity`), and again after construction
        # so the entry is filed under the inode the store actually opened —
        # which for a first call is the one the constructor just created.
        key = (*base_key, _file_identity(resolved_db))
        store = _SHARED_STORES.get(key)
        if store is None or store.closed:
            # Reopen rather than hand back a closed handle (see CLOSING above);
            # a fresh AuthStore also re-arms the lazily-built usage cache, which
            # ``close()`` had dropped.
            store = AuthStore(resolved_db, config_dir=config_dir, config_overrides=config_overrides)
            key = (*base_key, _file_identity(resolved_db))
            _SHARED_STORES[key] = store
        _SHARED_STORES.move_to_end(key)
        while len(_SHARED_STORES) > _SHARED_STORES_MAX:
            evicted_key, evicted = _SHARED_STORES.popitem(last=False)
            if evicted is store:
                # Cannot happen with a max of 2 or more, but a bound of 1 would
                # otherwise evict the store this call is about to return.
                _SHARED_STORES[evicted_key] = evicted
                break
            # DROPPED, never closed, and that is the safe direction: a caller
            # that is mid-call (or awaiting a refresh) still holds a reference,
            # so the store stays alive and valid for it, and only the map's own
            # reference goes away. Closing here would hand that caller the
            # ``ProgrammingError`` this accessor exists to prevent. The
            # descriptors return by refcount once the last holder lets go, which
            # is what bounds the process.
            logger.debug(
                "shared auth store: evicting %s (over %d roots)", evicted_key[0], _SHARED_STORES_MAX
            )
        return store


def close_shared_auth_stores() -> None:
    """Close every process-level store. The only legitimate closer of one.

    Registered with :mod:`atexit` so a process that used a shared store releases
    its file descriptor and WAL sidecars deterministically instead of relying on
    the interpreter to reclaim them. Closing at exit cannot cut short a live
    exchange: the detached refreshes that must outlive their caller own their
    own store and are closed by :func:`_release_detached_refresh`, and atexit
    runs after every non-daemon thread has finished.

    Exceptions are swallowed and the reference is dropped regardless. Shutdown
    is the wrong moment to raise — an already-broken handle must not turn a
    clean exit into a traceback — and dropping the reference is what matters,
    since the process is ending either way.
    """
    with _SHARED_STORES_LOCK:
        stores = list(_SHARED_STORES.values())
        _SHARED_STORES.clear()
    for store in stores:
        try:
            store.close()
        except Exception:  # noqa: BLE001 — a broken handle is not a shutdown failure
            logger.debug("shared auth store: close at teardown failed", exc_info=True)


atexit.register(close_shared_auth_stores)


def _radient_account_identity(credential: Mapping[str, Any]) -> str | None:
    """Storage namespace, not authority to enroll or select an account.

    Org-first dedupe loses account A's credential when B joins the same org.
    Default organization is mutable routing metadata, not account identity.
    Include the exact stored endpoint so an account label on another hub cannot
    replace a pinned row either. Missing endpoint metadata remains missing; this
    helper must not invent the currently configured hub as a legacy binding.
    """
    account = credential.get("account_id")
    if not isinstance(account, str) or not account.strip():
        return None
    endpoint = credential.get("api_endpoint")
    if endpoint is not None and not isinstance(endpoint, str):
        return None
    return "radient-account:" + json.dumps([account, endpoint], separators=(",", ":"))


def _identity_key_for(provider: str, credential: dict[str, Any]) -> str | None:
    """Provider storage identity; Radient default-org changes keep the same row.

    API keys and CLI-stored credentials never dedupe (each key is its own
    row). OAuth payloads dedupe on the account identity when the IdP returns
    one; when it does not (Kimi returns none, xAI/Anthropic only with an
    id_token), a deterministic per-provider constant keeps re-login on ONE
    row — otherwise two logins leave two rows and the older one carries a
    dead rotated refresh token that the cascade keeps selecting.
    """
    if provider == "bedrock":
        # BEFORE the api-key early return: a Bedrock row is an api_key-typed
        # CONNECTION (profile + Region, ambient + Region ...), and re-saving
        # the same connection must replace its row instead of piling up
        # duplicates that rotation would then walk. Raw API keys still never
        # dedupe (``identity_key`` returns None for them).
        from local_operator.providers.bedrock.store import identity_key

        bedrock_identity = identity_key(credential)
        if bedrock_identity is not None:
            return bedrock_identity
    if provider == "google-ai-ultra":
        # Only a verified Google subject can replace a row; email is display
        # data and can change while the same account retains its selection.
        return str(credential["account_id"])
    if provider.startswith("plugin:") and credential.get("type") == "oauth":
        # Plugin accounts (Google Workspace sub, Microsoft 365 tid:oid) MUST
        # dedupe strictly on their JWKS-verified immutable account_id so
        # multiple accounts under one org/domain never overwrite each other.
        account_id = credential.get("account_id")
        if isinstance(account_id, str) and account_id.strip():
            return account_id.strip()
        raise AuthStoreError(
            f"Plugin OAuth credential for '{provider}' requires a verified account_id"
        )
    if credential.get("type") == "api_key" or credential.get("source") == "login":
        return None
    custody = credential.get(MESH_CUSTODY_IDENTITY_KEY)
    if isinstance(custody, str) and custody:
        # A lent pair held for another device: never the node's own account row,
        # whatever email/account fields the owner's payload carries (#3955 M4).
        return f"mesh-custody:{custody}"
    if provider == "radient":
        binding = _radient_account_identity(credential)
        if binding is not None:
            return binding
    for field in ("org_id", "account_id", "email", "project_id"):
        value = credential.get(field)
        if value:
            return str(value)
    # The per-provider constant asks "is this an OAuth credential?", and it used
    # to answer by testing for a refresh token. That is the same blind spot the
    # type derivation above had: an OAuth credential whose token NEVER EXPIRES
    # carries no refresh token by design (Z.AI's coding-plan sign-in mints
    # exactly that), so it fell through to `None` and every re-login left
    # another row. Five sign-ins meant five rows, and `/usage` rendered the one
    # account five times over.
    #
    # A declared type answers the question directly; the refresh/access pair
    # stays as the fallback for the callers that declare nothing, which is how
    # every existing provider reaches this line.
    if credential.get("type") == "oauth" and credential.get("access"):
        return f"oauth:{provider}"
    if credential.get("refresh") and credential.get("access"):
        return f"oauth:{provider}"
    return None


def _send_marker_owner(marker: Any) -> tuple[Any, Any, Any] | None:
    """The identity of the exchange that owns ``marker``, or ``None`` if unreadable.

    ``(holder, at, digest)`` — and deliberately NOT the whole dict. ``shape`` is
    the one field the owning exchange is allowed to rewrite when its send lands,
    so an ownership test that compared whole dicts would refuse the very rebind
    the arm authorised: the marker it wrote comes back carrying a different shape
    and an equal check would stop calling it "its own". The three fields that do
    identify the exchange are the write-ahead stamp, the token it names, and the
    ``pid:uuid`` the lease rows already carry.
    """
    if not isinstance(marker, dict):
        return None
    return (marker.get("holder"), marker.get("at"), marker.get("digest"))


def _refresh_token_digest(refresh_token: str) -> str:
    """Short stable digest of one refresh token, for the send marker.

    Never a credential in its own right: it only ever answers "is the token in
    this row the one an exchange presented?", so keeping the digest rather than
    a second copy of the token keeps the payload from carrying the same live
    secret twice. Truncated, because the question compares a handful of our own
    tokens rather than searching an adversarial keyspace.

    The same helper name exists in ``mcp.auth``, which guards the same
    reuse-detection POST for MCP grants. Not imported from there on purpose:
    that would put the MCP package on the provider store's import path for
    fourteen lines of hashing, and the two markers must stay independently
    evolvable.
    """
    return hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()[:16]


def _send_marker_is_live(marker: Any, refresh_token: str | None, *, now_ms: int) -> bool:
    """Whether a send marker says ``refresh_token`` may already be spent.

    ``True`` only for a WELL-FORMED, UNEXPIRED marker whose digest belongs to
    this token. Every other shape is ``False``, and the caller clears the marker
    on the way past rather than believing it:

    * a marker whose digest belongs to a DIFFERENT token is stale — a peer has
      rotated the row since — and suppressing a healthy, newly rotated token
      because of an unrelated send is a false positive the user pays for with a
      browser visit;
    * expiry is what stops a marker that never resolved from suppressing an
      account's refresh indefinitely, and the BOUND DEPENDS ON THE SHAPE the
      marker stores: a full :data:`UNCONFIRMED_SEND_TTL_S` for an outcome that
      never arrived, :data:`ANSWERED_SEND_TTL_S` for an answer that proved
      nothing (review round 1, R3);
    * a malformed marker — or one whose ``shape`` is not a known value, which can
      only come from a hand-edited or future payload — cannot be judged, so it is
      NOT believed. Unknown has to fall on the side that keeps trying.
    """
    if not isinstance(marker, dict):
        return False
    at = marker.get("at")
    digest = marker.get("digest")
    shape = marker.get("shape")
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return False
    if shape == SEND_SHAPE_ANSWERED:
        ttl_ms = ANSWERED_SEND_TTL_S * 1000
    elif shape == SEND_SHAPE_UNKNOWN:
        ttl_ms = UNCONFIRMED_SEND_TTL_S * 1000
    else:
        return False
    if not 0 <= now_ms - at <= ttl_ms:
        return False
    return bool(refresh_token) and digest == _refresh_token_digest(refresh_token)


def _self_clearing_minutes() -> int:
    """The deferral's own bound in whole minutes, for the sentences that name it.

    Derived from the constant rather than typed into the messages that quote it:
    the reason :data:`UNCONFIRMED_SEND_TTL_S` is derived at all is that a reader
    must be told a window that matches the rule, and a hard-coded "2 minutes" in
    a log line is the same drift in prose. It quotes the LONGEST a single deferral
    can last (the :data:`SEND_SHAPE_ANSWERED` shape clears sooner).

    ONE DEFERRAL, NOT THE STATE, and the first revision of this docstring claimed
    more than the number supports (UX round 1, U1; design round 1, D5): a stalling
    endpoint that again gets no answer after this window expires arms a FRESH
    marker, because the marker is armed before every POST, so a repeating stall
    keeps renewing it. The window is therefore an upper bound on one deferral, and
    every sentence built on it is an upper bound on one deferral — which is why
    the user-facing copy carries the escalation for the case it persists rather
    than an absolute that says nothing else is ever needed.
    """
    return int(UNCONFIRMED_SEND_TTL_S // 60)


#: How the deferral's bound is SPELLED in the sentences that quote it. Words,
#: because every surface a person reads spells it that way ("about two minutes"),
#: and a log line reading "about 2 minutes" beside a terminal reading "about two
#: minutes" is two voices for one fact (design round 1, D5). Past ten the words
#: stop being clearer than the digit, so a bound that large falls back to it.
_SPELLED_MINUTES = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def self_clearing_window() -> str:
    """The deferral's bound as a spelled window (``"two minutes"``).

    The single spelling every message in this module uses, so the surfaces that name
    the window read as one voice, and so a changed bound changes all of them at once.
    Public because the window is quoted OUTSIDE this module too — `tunnels/cli.py`
    for the `Login:` line, when the screen has no other carrier for it — and that
    caller must derive it rather than type it (agent review round 1, R2).
    """
    minutes = _self_clearing_minutes()
    return f"{_SPELLED_MINUTES.get(minutes, minutes)} minutes"


def _refresh_request_never_sent(exc: BaseException) -> bool:
    """Whether an ``httpx`` failure happened BEFORE the request reached the wire.

    The distinction is httpx's own, not a guess, and it is load-bearing here for
    the same reason it is in ``mcp/auth.py``, which owns this rule: a refresh
    token presented to a rotating provider is spent by the REQUEST, so a failure
    that happened before the request was written leaves the token untouched and
    is an ordinary transient retry, while one that happened after may have spent
    it and must not be re-presented without an interactive sign-in.

    Pre-send, per httpx's taxonomy: ``ConnectError`` (refused, DNS, TLS
    handshake), ``ConnectTimeout`` / ``PoolTimeout`` (waiting for a connection or
    a pool slot), ``UnsupportedProtocol`` and ``LocalProtocolError`` (the request
    was never even formatted for a socket). Everything else — ``ReadTimeout``,
    ``ReadError``, ``WriteError``, ``WriteTimeout``, ``RemoteProtocolError``, and
    the builtin ``TimeoutError`` the store's own total budget raises — can have
    been written, so it is treated as suspect. The asymmetry is deliberate and is
    the marker's whole trade: a wrongly-suspect failure costs a bounded wait, a
    wrongly-trusted one costs the whole token family.

    The first revision of this change omitted this rule entirely, which made a
    token endpoint on a CLOSED PORT suppress the account for the marker's whole
    window over a request nothing ever received (review round 1, R2). The annotation is
    ``BaseException`` because the predicate is TOTAL over exceptions by
    construction: it answers "was this demonstrably pre-send?", and anything it
    does not recognise — including ``asyncio.CancelledError`` — answers ``False``,
    i.e. suspect, the conservative answer. That is why the caller needs no special
    case for cancellation: the store's own handler cannot catch a
    ``CancelledError``, so a cancelled send keeps the marker by PROPAGATION, while
    this predicate — were it ever asked — would keep it too. This paragraph must
    not claim a classification the caller never requests: it is the sibling's own
    round-2 correction, mirrored rather than re-derived, because the first draft of
    this docstring copied the wording that correction struck (review round 2, N1).
    """
    import httpx

    return isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
            httpx.UnsupportedProtocol,
            httpx.LocalProtocolError,
        ),
    )


def _caused_by_never_sent(exc: BaseException) -> bool:
    """``_refresh_request_never_sent`` over the whole ``__cause__``/``__context__``
    chain.

    A provider's refresh fn may wrap the transport failure in its own error
    (``LoginError``), and the chain is the only place the httpx type survives.
    Bounded at a handful of links so a self-referential chain cannot spin, and it
    reports ``False`` the moment it cannot see a pre-send cause — the
    conservative direction, matching the predicate it wraps.
    """
    seen: set[int] = set()
    node: BaseException | None = exc
    for _ in range(8):
        if node is None or id(node) in seen:
            return False
        seen.add(id(node))
        if _refresh_request_never_sent(node):
            return True
        node = node.__cause__ or node.__context__
    return False


#: Refresh exchanges a bounded caller has handed off to this module (see
#: :meth:`AuthStore.detached_refresh`).
#:
#: A STRONG reference, and it is load-bearing rather than tidiness: asyncio keeps
#: only a weak reference to a task, so a bare ``create_task`` whose result nobody
#: awaits can be collected mid-await. Here that would cancel an exchange after its
#: marker was armed and before its answer arrived — manufacturing, in the
#: supervisor meant to prevent it, exactly the in-doubt state the marker exists to
#: record. The done-callback drops each task from this set (which is what keeps it
#: bounded) and closes the store the exchange ran on.
_DETACHED_REFRESHES: set[asyncio.Task[dict[str, Any] | None]] = set()


def _release_detached_refresh(task: asyncio.Task[dict[str, Any] | None], store: AuthStore) -> None:
    """Retire a detached exchange: drop the reference, close its own store.

    The store is closed HERE, by the supervisor, and never by the caller: the
    whole point of a detached exchange is that it outlives the call that started
    it, and a caller's ``closing(AuthStore())`` would close the connection under a
    live exchange — losing the marker resolution and the rotation to "cannot
    operate on a closed database".

    The outcome is retrieved because a caller that gave up at its own bound never
    awaits this task, and the loop logs an unretrieved exception on a task nobody
    waits for as "Task exception was never retrieved". Every outcome here is an
    expected one — a deferral, a transport failure, a dead grant — so that line
    would be noise on the ordinary path rather than a signal.
    """
    _DETACHED_REFRESHES.discard(task)
    if not task.cancelled():
        task.exception()
    store.close()


#: Primary result codes meaning "another connection holds the lock", the only
#: reservation failures :meth:`AuthStore._update_payload` may treat as a
#: best-effort skipped write. Compared on the low byte because CPython exposes
#: EXTENDED codes (``SQLITE_BUSY_SNAPSHOT`` is 517, not 5).
_LOCK_CONTENTION_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


def _is_lock_contention(error: sqlite3.Error) -> bool:
    """Whether ``error`` is verified lock contention, never a read failure.

    ``BEGIN IMMEDIATE`` reads the database header and schema before it takes the
    reservation, so it can fail with an I/O or corruption error that means the
    row could not be read. Only contention may be downgraded to "write skipped";
    everything else must propagate (PR #4269 security review, S2).

    The code is authoritative when present. Without it (an error raised by a
    wrapper, or an interpreter that does not set ``sqlite_errorcode``) the two
    messages SQLite itself uses for BUSY and LOCKED are the only remaining
    signal, and anything else is treated as not contention: misclassifying a
    read failure as contention is the failure this guard exists to prevent.
    """
    code = getattr(error, "sqlite_errorcode", None)
    if code is not None:
        primary = code & 0xFF
        return isinstance(error, sqlite3.OperationalError) and primary in _LOCK_CONTENTION_CODES
    if not isinstance(error, sqlite3.OperationalError):
        return False
    text = str(error).lower()
    # SQLite appends the table name to the LOCKED message ("database table is
    # locked: auth_credentials"), so that one is a prefix match.
    return text == "database is locked" or text.startswith("database table is locked")


class _FetchedCursor:
    """A cursor's results, drained while :class:`_SerializedConnection` held its lock.

    Exposes the subset of :class:`sqlite3.Cursor` this store's callers use, so no
    call site changes, and no caller can step a shared statement unlocked.
    """

    __slots__ = ("_rows", "_pos", "description", "lastrowid", "rowcount")

    def __init__(self, cursor: sqlite3.Cursor) -> None:
        # Read every attribute before the caller's lock is released: `rowcount`
        # and `lastrowid` are connection-wide in sqlite and a later statement on
        # another thread would overwrite them.
        self._rows: list[Any] = cursor.fetchall()
        self._pos = 0
        self.description = cursor.description
        self.lastrowid = cursor.lastrowid
        self.rowcount = cursor.rowcount
        cursor.close()

    def fetchone(self) -> Any:
        if self._pos >= len(self._rows):
            return None
        row = self._rows[self._pos]
        self._pos += 1
        return row

    def fetchall(self) -> list[Any]:
        rows = self._rows[self._pos :]
        self._pos = len(self._rows)
        return rows

    def fetchmany(self, size: int = 1) -> list[Any]:
        rows = self._rows[self._pos : self._pos + size]
        self._pos += len(rows)
        return rows

    def __iter__(self) -> Iterator[Any]:
        while (row := self.fetchone()) is not None:
            yield row

    def close(self) -> None:
        self._pos = len(self._rows)


#: Keep ``auth.db-wal`` small (~400 KB instead of SQLite's 4 MB default) so
#: readers never walk ~1,000 WAL frames on a ~110 KB credential store.
_AUTH_WAL_AUTOCHECKPOINT_PAGES = 100
#: Run an explicit non-blocking passive checkpoint every N commits on writable
#: file-backed connections (and once on ``close()``).
_AUTH_CHECKPOINT_COMMIT_INTERVAL = 50

#: Bounded inode memo of ``auth.db`` files already confirmed in WAL mode so
#: repeat opens skip redundant ``PRAGMA journal_mode=WAL`` write-lock probes.
_VERIFIED_WAL_INODES_LOCK = threading.Lock()
_VERIFIED_WAL_INODES_MAX = 64
_VERIFIED_WAL_INODES: OrderedDict[tuple[str, int, int], bool] = OrderedDict()


def _auth_inode_key(path: Path) -> tuple[tuple[str, int, int] | None, bool]:
    try:
        st = os.stat(path)
    except OSError:
        return None, False
    return (os.path.realpath(os.fspath(path)), st.st_dev, st.st_ino), st.st_size > 0


def _auth_wal_verified_get(key: tuple[str, int, int]) -> bool:
    with _VERIFIED_WAL_INODES_LOCK:
        hit = _VERIFIED_WAL_INODES.get(key, False)
        if hit:
            _VERIFIED_WAL_INODES.move_to_end(key)
        return hit


def _auth_wal_verified_set(key: tuple[str, int, int]) -> None:
    with _VERIFIED_WAL_INODES_LOCK:
        _VERIFIED_WAL_INODES[key] = True
        _VERIFIED_WAL_INODES.move_to_end(key)
        while len(_VERIFIED_WAL_INODES) > _VERIFIED_WAL_INODES_MAX:
            _VERIFIED_WAL_INODES.popitem(last=False)


def _auth_wal_verified_discard(key: tuple[str, int, int]) -> None:
    with _VERIFIED_WAL_INODES_LOCK:
        _VERIFIED_WAL_INODES.pop(key, None)


class _SerializedConnection:
    """A sqlite connection whose statements are serialized by a mutex.

    The store's connection is opened with ``check_same_thread=False`` so a
    caller on a worker thread gets a correct answer instead of a
    ``ProgrammingError`` (see :meth:`AuthStore._connect`). sqlite connection
    objects are not internally synchronised, though, so the flag alone would
    swap a loud failure for silently interleaved statements -- an INSERT's
    ``lastrowid`` read after another thread's INSERT, for one.

    Wrapping instead of editing every call site keeps the ~27 existing
    ``self._conn.execute(...)`` uses exactly as they read, and means a
    statement added later is serialized by construction rather than by the
    author remembering a lock. ``execute`` returns a :class:`_FetchedCursor`,
    so ``.fetchall()``, ``.fetchone()``, iteration, ``.rowcount`` and
    ``.lastrowid`` keep working.

    THE ROWS ARE FETCHED UNDER THE LOCK. sqlite3 steps a SELECT lazily: the
    first row is produced by ``execute`` but every later ``fetch*`` steps the
    same underlying statement machinery the connection shares. Locking only the
    ``execute`` call (as this class first did) left ``fetchone()`` racing another
    thread's statement, and a two-thread ``get_credential`` loop on one store
    measured 10,402 ``None`` rows plus 3,865 TypeError/JSONDecodeError/
    InterfaceError per 100k reads (zero with one thread). That surfaced as the
    mesh renewal owner reading a lent login as GONE (``renewal_stale``) or as a
    ``NoneType`` payload while a background claim read the same row. Draining
    the cursor before the lock is released costs a list per statement -- every
    read here is one row or a handful -- and makes a correct read independent
    of which caller-side ``fetch*`` pattern is used.
    """

    def __init__(self, conn: sqlite3.Connection, *, checkpoint_every: int = 0) -> None:
        self._conn = conn
        self._checkpoint_every = max(0, int(checkpoint_every))
        self._commits_since_checkpoint = 0
        # Reentrant: `executescript` runs during construction while the schema
        # is applied, and a future caller holding the lock across a helper that
        # also executes must not deadlock against itself.
        self._lock = threading.RLock()
        # Close the sqlite handle when this wrapper is RELEASED, not when the
        # cyclic GC eventually finds it. CPython's ``sqlite3.Connection`` holds
        # its own statement cache, an ``lru_cache`` wrapped around the
        # connection itself -- a reference cycle -- so a connection that is
        # dropped without ``close()`` keeps ``auth.db`` and both WAL sidecars
        # (three descriptors) open until a generation-2 collection. Plenty of
        # owners drop a store rather than close it: the shared-store map
        # evicts by dropping its reference (see :func:`shared_auth_store`), and
        # one-shot ``AuthStore(...)`` constructions across the tree never call
        # ``close()``. Measured on tests/unit/tools/test_builtin_tools.py run
        # alone: 455 unclosed connections at test end, a 466-fd peak.
        #
        # The wrapper itself is in no cycle, so refcounting releases it the
        # moment its last holder lets go -- the same instant the "descriptors
        # return by refcount" contract in ``shared_auth_store`` promised. The
        # finalizer references only the raw connection, never ``self``, and an
        # explicit :meth:`close` first makes it a no-op (sqlite's ``close`` is
        # idempotent). Closing here cannot cut a live caller short: a caller
        # mid-statement holds the wrapper, so the finalizer cannot have run.
        self._finalizer = weakref.finalize(self, conn.close)
        # Release only: never at interpreter exit. ``finalize`` defaults to
        # ``atexit=True``, and ``weakref._exitfunc`` would then close every live
        # store's handle WITHOUT ``self._lock`` while daemon threads still run
        # -- one mid-``sqlite3_step`` would have the db pulled out from under
        # it. The orderly shutdown closer is ``close_shared_auth_stores``, which
        # goes through :meth:`close` and takes the lock; the OS reclaims the
        # rest at exit. (PR #4539 review finding R1.)
        self._finalizer.atexit = False

    @property
    def lock(self) -> threading.RLock:
        """The statement mutex, for a caller that must hold it across statements.

        :meth:`AuthStore._update_payload` holds it across its read, mutation and
        write so another thread's read-modify-write cannot interleave.
        """
        return self._lock

    def execute(self, *args: Any, **kwargs: Any) -> _FetchedCursor:
        with self._lock:
            return _FetchedCursor(self._conn.execute(*args, **kwargs))

    def executescript(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.executescript(*args, **kwargs)

    def _passive_checkpoint_locked(self) -> None:
        with suppress(sqlite3.Error):
            if self._conn.in_transaction:
                return
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()
            if self._checkpoint_every > 0:
                self._commits_since_checkpoint += 1
                if self._commits_since_checkpoint >= self._checkpoint_every:
                    self._commits_since_checkpoint = 0
                    self._passive_checkpoint_locked()

    @property
    def in_transaction(self) -> bool:
        with self._lock:
            return self._conn.in_transaction

    def rollback(self) -> None:
        # Muse seals first, then writes metadata. A failed metadata statement
        # must leave this connection clean before its sealed key is discarded.
        with self._lock:
            self._conn.rollback()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        # Hold both this connection's lock and the SQLite write reservation:
        # another logout/login must not replace metadata under a compensated
        # Muse deletion. The caller commits within its cross-store guard.
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                # Never leave a lingering open transaction on an early return
                # path; an uncommitted read/write txn pins WAL frames forever.
                if self._conn.in_transaction:
                    self._conn.rollback()

    def close(self) -> None:
        with self._lock:
            if self._checkpoint_every > 0:
                self._passive_checkpoint_locked()
            self._conn.close()


class AuthStore:
    """Credential persistence + the 7-step cascade.

    ``config_dir`` supplies the config ROOT the env tier resolves its
    provider-class store rows under. It no longer feeds a plaintext leg: the env
    tier reads store rows then the process environment, and the legacy
    ``credentials.env`` rung is GONE (PR2a).
    ``config_stored_values`` seeds the config-derived tier. All DB access is
    local and synchronous; async methods only exist where refresh/network
    happens.

    ``config_dir`` is a bare PATH, not a manager: PR2b deleted the
    ``CredentialManager`` that used to carry it, and every caller already has the
    path (``ConfigManager.config_dir``) or can take ``None`` for the HOME default.

    .. note::
        Refresh is single-flight per process (``asyncio.Lock``) and across
        processes (``auth_credential_refresh_leases``, same upsert as usage).
        HTTP clients stay per-process.
    """

    #: The WRITABLE handle, definitely typed. A read-only store never assigns it
    #: (its handle lives in :attr:`_ro_conn`); the annotation keeps the type
    #: non-Optional for every unguarded ``self._conn.x`` on the writable path.
    _conn: _SerializedConnection

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        config_dir: Path | None = None,
        config_overrides: dict[str, str] | None = None,
        usage_cache: "UsageCacheStore | None" = None,
        read_only: bool = False,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else default_db_path()
        #: Metadata-only mode for the paired-phone usage seam. Every open is
        #: ``mode=ro`` over an existing file and constructor performs NO disk
        #: write (no mkdir, no schema DDL, no WAL, no chmod). Read paths
        #: (:meth:`list_credentials`) work; write paths must not be reached.
        self._read_only = read_only
        #: Whether the read-only handle reads the live WAL (both sidecars were
        #: already present) rather than an immutable main-file snapshot. Set by
        #: :meth:`_connect_read_only`; read by :meth:`read_only_sidecar_present`.
        self._ro_sees_wal = False
        self._config_dir = config_dir
        self._config_overrides = dict(config_overrides or {})
        self._runtime_overrides: dict[str, str] = {}
        self._fallback_resolvers: dict[str, Callable[[str], str | None]] = {}
        #: The mesh's PRE-POST fence, or ``None`` (see :meth:`set_refresh_fence`).
        #: ``None`` is every ordinary construction site, and it is what keeps this
        #: module's behaviour unchanged for a device that holds no delegation.
        self._refresh_fence: Callable[[int, dict[str, Any]], str | None] | None = None
        #: The OWNER-side fence for a login lent for renewal (see :meth:`set_lend_fence`).
        self._lend_fence: Any = None
        #: The outcome half of the same seam (see :meth:`set_refresh_fence`).
        self._refresh_watch: Any = None
        self._store_uid: str | None = None
        self._sticky: dict[tuple[str, str], int] = {}
        # Monotonic timestamp of the last clean stream completion per
        # (storage_id, session_id). Provides bounded in-process warm session
        # stickiness (5 min TTL) for providers outside account_affinity._LIFETIMES
        # while still letting cold/idle sessions re-pick via reset-soonest.
        self._sticky_success_at: dict[tuple[str, str], float] = {}
        self._round_robin: dict[str, int] = {}
        # Serializes the selection state the worker lane (``_rows_in_selection_order``)
        # and the loop thread share: the ``_round_robin`` cursor, the
        # ``_deprioritized`` marks and the selection order built from them. One
        # re-entrant lock per store -- a store is independent state, and
        # ``_selection_order`` nests ``_active_demotions`` and
        # ``clear_deprioritized`` on the same thread.
        self._selection_lock = threading.RLock()
        # A successful desktop account read identifies the person shown in the
        # UI. Keep row identity only, separate from anonymous request rotation.
        self._desktop_login: dict[str, tuple[int, int]] = {}
        # Credentials that just failed on a PROVIDER-side fault, which is not
        # their fault and so must not block them (see ``rotate_sibling``). They
        # are merely sorted last, so an attempt moves to a sibling while the
        # deprioritised row stays available as a last resort.
        #
        # Deliberately unpersisted: the condition it describes lasts seconds,
        # and a mark surviving a restart would misroute a session for a fault
        # that had long cleared.
        #
        # Deliberately keyed by PROVIDER rather than by session, and so shared
        # by every session in the process — like ``_round_robin`` above. That is
        # the correct scope for what it records: "this account was failing at
        # this provider a moment ago" is a fact about the provider and the
        # account, not about who observed it, so a sibling session benefits from
        # the discovery instead of paying to repeat it. Nothing here can make a
        # credential unusable, so the worst a stale mark can do is reorder a
        # pool whose members are all equally valid.
        self._deprioritized: dict[str, dict[int, int]] = {}
        self._refresh_locks: dict[int, asyncio.Lock] = {}
        #: Row id -> the provider's own sentence for a refresh it refused before
        #: sending because LOCAL configuration can never work (e.g. a custom
        #: Vertex OAuth client id with no secret). Process-local on purpose: it
        #: is re-earned by the next attempt, cleared by any attempt that gets
        #: past configuration, and read by the failover walk so the user is told
        #: what to configure instead of "wait for the limit to reset".
        self._refresh_config_refusals: dict[int, str] = {}
        #: Identity of this process in lease rows, so a release only frees a
        #: lease THIS process took. Same shape as :class:`UsageCacheStore`.
        self._refresh_holder = f"{os.getpid()}:{uuid.uuid4().hex[:8]}"
        # The first-resolve account pick (``_usage_ranked_order``). ON by
        # default: a store built without a settings mapping (the CLI's login
        # surface, the server's per-job stores) should still spread load, and
        # the opt-out rides in through :meth:`configure_usage_aware_pick` from
        # the one place that reads ``retry.*``. The cache handle is built
        # lazily on first use so a store that never resolves an OAuth row
        # never opens the usage database.
        self._usage_aware_pick = True
        self._usage_pick_tolerance = USAGE_PICK_TOLERANCE
        self._usage_pick_max_age_ms = USAGE_PICK_MAX_REPORT_AGE_MS
        # ``usage_cache`` is an injection seam for tests (a temp store with
        # synthetic reports); production callers leave it ``None`` and the
        # shared ``~/.local-operator/usage_cache.db`` is opened on demand.
        self._usage_cache: "UsageCacheStore | None" = usage_cache
        self._usage_cache_probed = usage_cache is not None
        #: Set by :meth:`close`. Read by :func:`shared_auth_store` to decide
        #: whether the process-level store it is holding is still usable.
        self._closed = False
        if read_only:
            # Construction must WRITE NOTHING: an absent database is simply an
            # empty store, so the read-only handle is allowed to be ``None``
            # instead of raising out of the constructor (the mode=ro open cannot
            # be created, only opened). It lives in its OWN Optional attribute,
            # and the WRITABLE ``self._conn`` is left UNASSIGNED here, so pyright
            # keeps ``self._conn``'s declared type definite -- assigning a
            # possibly-``None`` to it widened the attribute to Optional and made
            # every unguarded ``store._conn.x`` across the tree a pyright error.
            # Read paths branch on ``self._read_only`` and never touch
            # ``self._conn`` on such a store.
            self._ro_conn = self._connect_read_only()
        else:
            self._ro_conn = None
            self._conn = self._connect()

    @classmethod
    def open_read_only(cls, db_path: str | Path | None = None) -> "AuthStore":
        """A metadata-only store that writes nothing on construction or read.

        The paired-phone seam must be able to read persisted credential
        METADATA (which providers/rows exist) without the default store's
        constructor side effects: ``mkdir`` of the config root, ``O_CREAT`` of
        auth.db, the WAL PRAGMA, the schema ``executescript`` and three
        ``chmod`` calls. Building a default store and merely refraining from
        writing would still have performed all of those, so the read-only open
        is a distinct constructor rather than a flag a caller could forget.
        An absent database reads as an empty store.
        """
        store = cls(db_path, read_only=True)
        return store

    def _connect_read_only(self) -> _SerializedConnection | None:
        """The metadata-only handle, or ``None`` when there is nothing to read.

        Two opens, chosen by what is ALREADY on disk, because the no-writes
        promise (#2894: a read never creates a file) and a current answer pull
        in opposite directions:

        * Both ``-wal`` and ``-shm`` exist (any owner with a live writer, i.e.
          practically every running desktop): plain ``mode=ro``. This reads
          the committed WAL, so a busy store answers with its CURRENT rows
          instead of being declared unknown/stale forever. It creates no file
          (both sidecars are there) and never writes ``auth.db`` or ``-wal``;
          like every WAL reader it records its read-mark in the existing
          ``-shm``, which is SQLite's reader coordination, not credential data
          and not a new file (#2894 forbids the latter).
        * ``readonly_shm=1`` is deliberately NOT used, although it would leave
          even the ``-shm`` bytes alone. SQLite keeps ONE wal-index mapping per
          database file per process, and the first connection to map it decides
          whether it is read-only: while such a reader is open, every writable
          ``AuthStore`` opened in the same process fails with "attempt to write
          a readonly database". The relay answers ``ready`` beside the credential
          sync engine and owner broker, and the mobile daemon serves ``/usage``
          beside ``/models``, so that broke real writes (PR #3084 review R1-1:
          26,636 of 26,642 same-process writes failed under readonly_shm, 0 of
          1,263 under plain ``mode=ro``). A read must never break a write.
        * Otherwise ``mode=ro&immutable=1``: no sidecars means the last writer
          checkpointed and closed, so the main file IS the current state. A
          plain ``mode=ro`` here would CREATE ``-wal``/``-shm`` (measured),
          which the promise forbids. A ``-wal`` without ``-shm`` (a crash
          leftover) also lands here and is reported by
          :meth:`read_only_sidecar_present` as possibly stale.

        No mkdir, no O_CREAT of the database, no WAL PRAGMA, no schema DDL, no
        commit, no chmod on either branch; sqlite refuses every row write
        through both handles. A ``-shm`` that is corrupt, truncated or from an
        older WAL generation with no writer alive is rebuilt from the WAL's own
        checksummed frames, so it reads as the recovered truth (what the next
        writer would see), not as unknown; a corrupt ``-wal`` or main file
        still fails to open and reads as unavailable.

        Two residual effects, both accepted rather than hidden:

        * The sidecar check and the open are not atomic. If the last writer
          checkpoints and unlinks both sidecars in between, this open recreates
          them empty (a 0-byte ``-wal`` and a fresh ``-shm``, exactly what the
          next writer would create) and still reads the right rows, which that
          checkpoint has just put in the main file. They are NOT unlinked
          afterwards: by then another process may be using them, and deleting a
          live ``-shm`` is how WAL coordination gets corrupted. No credential
          data is written.
        * A reader open across the last writer's close can make that writer
          skip its close-time checkpoint and leave ``-wal``/``-shm`` behind.
          The next read takes this same branch and is correct; the next writer
          checkpoints them. Read handles here are short-lived.

        Returns ``None`` when there is nothing to read: an ABSENT database
        (legitimately empty) or one that will not open. Callers distinguish the
        two states by :meth:`read_only_unavailable`; returning a bare ``None``
        here is what keeps construction from creating a file to find out.
        """
        if not self._db_path.exists():
            return None
        if self._wal_sidecars_present():
            conn = self._open_read_only_uri("mode=ro")
            if conn is not None:
                self._ro_sees_wal = True
                return conn
        return self._open_read_only_uri("mode=ro&immutable=1")

    def _wal_sidecars_present(self) -> bool:
        """Whether BOTH WAL sidecars already exist, so a WAL read creates no file."""
        try:
            return all(
                self._db_path.with_suffix(self._db_path.suffix + suffix).is_file()
                for suffix in ("-wal", "-shm")
            )
        except OSError:
            return False

    def _open_read_only_uri(self, query: str) -> _SerializedConnection | None:
        """One read-only open with ``query``; ``None`` when it will not open."""
        try:
            conn = sqlite3.connect(
                f"file:{self._db_path}?{query}",
                timeout=5.0,
                uri=True,
                check_same_thread=False,
            )
        except Exception:  # noqa: BLE001 — corrupt/unreadable db = no handle
            logger.debug("auth store: read-only open failed %s", self._db_path, exc_info=True)
            return None
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return _SerializedConnection(conn)
        except Exception:  # noqa: BLE001 — corrupt/unreadable db = no handle
            conn.close()
            logger.debug("auth store: read-only open failed %s", self._db_path, exc_info=True)
            return None

    def read_only_unavailable(self) -> bool:
        """Whether a read-only store could not be read (vs. genuinely empty).

        ``False`` when the database is simply absent — "empty" is a legitimate
        answer, and the seam must be able to say it without creating the file.
        ``True`` when the file exists but cannot yield credentials: it will not
        open (corrupt/locked), OR it opens but lacks the tables/columns this
        store's read path requires. The second case is a foreign or half-built
        database — a valid SQLite file that is NOT a credential store — and
        reporting it as empty would tell the phone "no accounts" when the truth
        is "this is not a store I can read". Only meaningful for a read-only
        store; a writing store always has a live, schema-applied handle.
        """
        if not self._read_only:
            return False
        if not self._db_path.exists():
            return False
        if self._ro_conn is None:
            return True
        return not self._has_required_schema()

    def _has_required_schema(self) -> bool:
        """Whether the required credential table AND its columns are present.

        ``sqlite_master`` alone is not enough: a database can hold a
        ``auth_credentials`` table missing ``identity_key`` (an older or foreign
        build), which then fails at the first SELECT rather than at open. Both
        the table and every column the read path selects are required.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return False
        try:
            cols = {
                str(row[1])
                for row in conn.execute("PRAGMA table_info(auth_credentials)").fetchall()
            }
        except Exception:  # noqa: BLE001 — unreadable schema = unavailable
            return False
        required = {
            "id",
            "provider",
            "credential_type",
            "data",
            "disabled_cause",
            "identity_key",
            "created_at",
            "updated_at",
        }
        return required.issubset(cols)

    def read_only_sidecar_present(self) -> bool:
        """True when this read-only handle may be missing committed WAL frames.

        Only the IMMUTABLE handle can be stale: ``immutable=1`` cannot see an
        uncheckpointed WAL, so a committed DELETE in it is invisible and the
        reader would still see the removed credential row. A non-empty ``-wal``
        beside that handle is the on-disk signal, which callers surface as
        staleness (the phone seam) or unknown (``lop network ready``) so a
        possibly-deleted account is never presented as current. A zero-length
        WAL holds no frames and is not staleness.

        The WAL-reading handle (both sidecars present, see
        :meth:`_connect_read_only`) already reads every committed frame, so it
        is never stale. Answering from the file size alone made every busy
        owner permanently "could not be read": a live writer's ``-wal`` is
        practically never empty, since SQLite reuses it after a checkpoint
        rather than truncating it.

        The name now reads "may be stale", not "a sidecar exists". It is kept
        because :class:`UsageCacheStore` exposes the same probe and the phone
        seam and readiness call it by name on either store, so renaming one
        side would split that shared shape.
        """
        if self._ro_sees_wal:
            return False
        try:
            wal = self._db_path.with_suffix(self._db_path.suffix + "-wal")
            return wal.exists() and wal.stat().st_size > 0
        except OSError:
            return False

    @property
    def db_path(self) -> Path:
        """The SQLite file backing this store.

        Public because a caller about to write a SECRET must be able to check
        the permissions of the file that will hold it, and only the store
        knows which file that is. Resolving it caller-side instead (via
        ``default_db_path()``) gives two sources of truth: a store built on an
        explicit path would have the WRONG file checked, so the check could
        pass while the real store was world-readable.
        """
        return self._db_path

    @property
    def store_uid(self) -> str | None:
        """This store's random namespace id, or ``None`` when it has none.

        Minted once on the first WRITABLE open. A read-only open of an older
        database (no table or no row) reports ``None`` and creates nothing, so
        a row-derived ``account_ref`` is simply unavailable there rather than
        guessed. Only a found value is cached.
        """
        if self._store_uid is not None:
            return self._store_uid
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT value FROM auth_store_meta WHERE key = 'store_uid'"
            ).fetchone()
        except sqlite3.Error:
            return None
        if row and isinstance(row[0], str) and row[0]:
            self._store_uid = row[0]
        return self._store_uid

    def active_block_ids(self, now_ms: int | None = None) -> set[int]:
        """Credential ids with ANY unexpired block row, of any scope or provider key.

        Feeds ``account.json``: a blocked credential makes the cascade serve a
        lower tier until the block expires, and a model-scoped block makes the
        answer depend on the model, so either leaves the account undeterminable.
        Works on a read-only store; an unreadable or missing table yields an
        empty set (nothing known to be blocked).
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return set()
        now = self._now_ms() if now_ms is None else now_ms
        try:
            rows = conn.execute(
                "SELECT DISTINCT credential_id FROM auth_credential_blocks"
                " WHERE blocked_until_ms > ?",
                (now,),
            ).fetchall()
        except sqlite3.Error:
            return set()
        return {int(r[0]) for r in rows}

    def _account_ref_for_row(self, row: StoredCredential) -> str | None:
        """The ``account_ref`` of one stored row, namespaced by this store."""
        from local_operator.providers.account_provenance import account_ref

        data = row.data if isinstance(row.data, Mapping) else {}
        return account_ref(
            row.provider,
            kind="oauth" if row.credential_type == "oauth" else "api_key",
            credential_id=row.id,
            org_id=data.get("org_id"),
            account_id=data.get("account_id"),
            store_uid=self.store_uid,
            created_at=row.created_at,
        )

    # -- connection ----------------------------------------------------------

    def _connect(self) -> _SerializedConnection:
        memory = str(self._db_path) == ":memory:"
        if not memory:
            self._db_path = self._db_path.resolve()
        # A return expression inside `with` is evaluated BEFORE guard exit.
        # Keep raw ownership until exit succeeds: a release error must close
        # the connection even when WAL/schema initialization already succeeded.
        conn: sqlite3.Connection | None = None
        try:
            with _auth_bootstrap_guard(self._db_path):
                if not memory:
                    self._db_path.parent.mkdir(parents=True, exist_ok=True)
                # Create the file 0600 BEFORE sqlite opens it: the plain
                # connect-then-chmod leaves a window where secrets sit 0644 (PR-11).
                if not memory and not self._db_path.exists():
                    fd = os.open(self._db_path, os.O_CREAT | os.O_WRONLY, 0o600)
                    os.close(fd)
                # `check_same_thread=False` + an explicit mutex, rather than sqlite's
                # default thread affinity. The store is built once on whatever thread
                # first asks for it (for the desktop routes, the event loop) and is then
                # shared, so ANY caller reaching it from a worker -- an `asyncio.to_thread`
                # hop, a thread-pool executor, a background scheduler -- raised
                # `ProgrammingError`. That is how a credential-free machine came to
                # report every model as connected (D18): the raise was swallowed by a
                # broad catch and reported as "the store is unreadable", which the model
                # catalogue deliberately degrades to "show everything".
                #
                # Removing the one bad hop fixed that route; this fixes the CLASS, so
                # the next caller to touch the store from another thread gets correct
                # serialized access instead of a plausible-looking wrong answer. The
                # lock is required because sqlite connection objects are not internally
                # synchronised: `check_same_thread=False` alone would trade a loud error
                # for silent interleaving.
                inode_key, non_empty = (None, False) if memory else _auth_inode_key(self._db_path)
                if inode_key is not None and not non_empty:
                    _auth_wal_verified_discard(inode_key)
                wal_cached = (
                    not memory
                    and inode_key is not None
                    and non_empty
                    and _auth_wal_verified_get(inode_key)
                )
                conn = sqlite3.connect(str(self._db_path), timeout=5.0, check_same_thread=False)
                # busy_timeout FIRST so any lock contention on WAL adoption or
                # schema checks honours the full 5 s wait budget.
                conn.execute("PRAGMA busy_timeout=5000")
                wal_verified = wal_cached
                if not wal_cached:
                    wal_row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
                    wal_verified = wal_row is not None and str(wal_row[0]).lower() == "wal"
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA temp_store=MEMORY")
                if not memory:
                    conn.execute(f"PRAGMA wal_autocheckpoint={_AUTH_WAL_AUTOCHECKPOINT_PAGES}")
                conn.executescript(_SCHEMA)
                # The per-store namespace for row-derived ``account_ref``s: a
                # random id minted once, so two auth.db files never share a ref
                # for the same SQLite row id. INSERT OR IGNORE keeps the first
                # writer's value under concurrent startup.
                if (
                    conn.execute("SELECT 1 FROM auth_store_meta WHERE key = 'store_uid'").fetchone()
                    is None
                ):
                    conn.execute(
                        "INSERT OR IGNORE INTO auth_store_meta (key, value)"
                        " VALUES ('store_uid', ?)",
                        (secrets.token_hex(16),),
                    )
                conn.commit()
                # The bootstrap guard still owns schema installation and serializes
                # cooperating migrations. Check the live schema on this connection
                # before competing with credential writers: an up-to-date store needs
                # no SQLite writer lock just to open. Do not cache this check by path;
                # a replaced database must be initialized/migrated on its own merits.
                columns = {row[1] for row in conn.execute("PRAGMA table_info(auth_credentials)")}
                if "login_incarnation" not in columns:
                    # Recheck inside the write transaction before ALTER, including
                    # against any schema writer that doesn't take the bootstrap guard.
                    # Old rows stay unverified until a real login attests an incarnation.
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        columns = {
                            row[1] for row in conn.execute("PRAGMA table_info(auth_credentials)")
                        }
                        if "login_incarnation" not in columns:
                            conn.execute(
                                "ALTER TABLE auth_credentials ADD COLUMN "
                                "login_incarnation TEXT DEFAULT NULL"
                            )
                        conn.commit()
                    except BaseException:
                        with suppress(Exception):
                            conn.rollback()
                        raise
                for path in (
                    ()
                    if memory
                    else (
                        self._db_path,
                        self._db_path.with_suffix(self._db_path.suffix + "-wal"),
                        self._db_path.with_suffix(self._db_path.suffix + "-shm"),
                    )
                ):
                    # WAL sidecars hold the same plaintext; keep them 0600 too.
                    try:
                        os.chmod(path, 0o600)
                    except OSError:
                        pass
                if not memory and wal_verified:
                    verified_key, verified_non_empty = _auth_inode_key(self._db_path)
                    if verified_key is not None and verified_non_empty:
                        _auth_wal_verified_set(verified_key)
            assert conn is not None, "bootstrap completed without a SQLite connection"
            return _SerializedConnection(
                conn, checkpoint_every=(0 if memory else _AUTH_CHECKPOINT_COMMIT_INTERVAL)
            )
        except BaseException:
            # A partially opened constructor has no AuthStore.close yet.
            # Rollback/close must not obscure the genuine bootstrap error.
            if conn is not None:
                with suppress(Exception):
                    conn.rollback()
                with suppress(Exception):
                    conn.close()
            raise

    def close(self) -> None:
        # The flag is set FIRST so a reader that races this close sees either a
        # live store or a closed one, never a store whose connection is already
        # gone but which still claims to be open. It is what
        # :func:`shared_auth_store` consults to decide whether to reopen, and
        # its only consumer: everything else detects a closed connection the way
        # sqlite does, with ``ProgrammingError`` on use.
        self._closed = True
        # A read-only store over an ABSENT database has no handle: closing it
        # must be a safe no-op, not a ``NoneType.close`` raise. The phone route
        # closes whatever it opened, and "there was nothing to open" is the
        # common cold-start case.
        if self._read_only:
            if self._ro_conn is not None:
                self._ro_conn.close()
        else:
            self._conn.close()
        if self._usage_cache is not None:
            # A build without serialized sqlite (``threadsafety < 3``) keeps the
            # routing reader thread-bound to the lane worker that opened it, so
            # closing it from here raises ``ProgrammingError``; releasing an
            # optional evidence reader can never fail a store close.
            try:
                self._usage_cache.close()
            except Exception:  # noqa: BLE001 -- optional reader; close is best-effort
                logger.debug("auth store close: usage cache close failed", exc_info=True)
            self._usage_cache = None

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run. See :func:`shared_auth_store`."""
        return self._closed

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    # -- overrides -----------------------------------------------------------

    def set_runtime_api_key(self, provider: str, api_key: str | None) -> None:
        """Tier 1: CLI ``--api-key``. ``None`` clears."""
        if api_key:
            self._runtime_overrides[provider] = api_key
        else:
            self._runtime_overrides.pop(provider, None)

    def set_config_api_key(self, provider: str, api_key: str | None) -> None:
        """Tier 2: models.yml pointer. Beats OAuth because the user aimed the
        provider at a custom base URL/gateway."""
        if api_key:
            self._config_overrides[provider] = api_key
        else:
            self._config_overrides.pop(provider, None)

    def override_keys(self, provider: str) -> list[str]:
        """The override-tier secrets (runtime, then config) for ``provider``.

        Public accessor for callers that need to know WHICH secrets the
        cascade's tiers 1/2 would resolve without re-implementing the lookup —
        the usage cache folds these into its account fingerprint so two
        sessions on different override keys never share a cache row. Reading
        the private maps from outside worked but pinned this module's field
        names: a rename here would have silently reverted that fingerprint.
        """
        keys: list[str] = []
        for tier in (self._runtime_overrides, self._config_overrides):
            secret = tier.get(provider)
            if secret:
                keys.append(secret)
        return keys

    def set_refresh_fence(
        self,
        fence: Callable[[int, dict[str, Any]], str | None] | None,
        *,
        watch: Any = None,
    ) -> None:
        """Install the PRE-POST fence this store consults before presenting a token.

        THE ONE SEAM THE NODE'S FENCE CAN RUN FROM. ``mesh-refresh-delegation.md``
        §3.4 requires the node to re-evaluate a signed delegation, the network
        deny stamp and the per-key deny watermark *before every POST*, not merely
        when the material arrived — and this module is the only place a POST
        happens. It therefore cannot import the mesh: the credentials package is
        stdlib-only at import and the relay constructs it, so the direction is
        one-way and the check has to be CALLED IN.

        ``fence(credential_id, data)`` returns ``None`` to allow the POST or a
        sentence to refuse it. Unset — every construction site but a node that
        holds a delegated family — costs one attribute read on the refresh path
        and changes nothing: no fence, no added work, byte-identical behaviour.

        A fence that RAISES is a refusal, not a pass: the caller treats any
        exception as "cannot tell", which §3.5 resolves to stop.

        ``watch`` is the OUTCOME half, and it exists because a fence can only say
        "do not POST": the two facts a delegation needs recorded are decided AFTER
        the exchange — that a POST happened (so ``max_refreshes`` is a live bound
        and not a decorative one, review R1-3) and that the provider refused it
        with the node's own current token (the §3.5 stop, review R1-5). It is an
        object with optional ``posted(credential_id, data)`` and
        ``invalid_grant(credential_id, data)`` callables; every call is guarded, so
        a watch fault can never fail a refresh.
        """
        self._refresh_fence = fence
        self._refresh_watch = watch

    def set_lend_fence(self, fence: Any) -> None:
        """Install the owner's fence for LENT logins (mesh-credential-renewal §B.3 R3).

        ``fence(credential_id, data)`` returns ``None`` to allow this OWNER's POST of
        a lent login's refresh token, or a sentence to refuse it; ``fence.posted(
        credential_id, data)`` (optional) runs after a successful POST so the new
        pair reaches the renewing node. Consulted ONLY for a row whose
        :data:`REFRESH_DELEGATE_KEY` record is in state ``lent``: every other row
        is untouched. A lent row with NO fence installed is refused (fail closed) —
        presenting it unasked could burn a family the node already rotated.
        """
        self._lend_fence = fence

    def set_fallback_resolver(
        self, provider: str, resolver: Callable[[str], str | None] | None
    ) -> None:
        """Tier 7: custom-provider hook."""
        if resolver is None:
            self._fallback_resolvers.pop(provider, None)
        else:
            self._fallback_resolvers[provider] = resolver

    def configure_usage_aware_pick(
        self,
        enabled: bool,
        *,
        tolerance: float | None = None,
        max_report_age_ms: int | None = None,
    ) -> None:
        """Switch the usage-ranked first-resolve pick on or off.

        The store defaults to ON so every constructor site spreads load
        without knowing about the setting; the session stream, which is the
        one place that parses ``retry.*``, calls this with
        ``retry.usageAwareAccountPick`` so the operator's opt-out reaches the
        cascade. ``tolerance`` and ``max_report_age_ms`` are exposed for tests
        and diagnostics rather than as user settings: the defaults encode a
        judgement about herding and window rollover (see the module
        constants) that a per-user knob would only let people get wrong.
        """
        self._usage_aware_pick = bool(enabled)
        self._account_selection_policy = "headroom" if enabled else "fair"
        if tolerance is not None:
            self._usage_pick_tolerance = max(0.0, min(1.0, float(tolerance)))
        if max_report_age_ms is not None:
            self._usage_pick_max_age_ms = max(0, int(max_report_age_ms))

    # -- credential CRUD -------------------------------------------------------

    @staticmethod
    def _row_to_credential(row: tuple[Any, ...]) -> StoredCredential:
        return StoredCredential(
            id=row[0],
            provider=row[1],
            credential_type=row[2],
            data=json.loads(row[3]),
            disabled_cause=row[4],
            identity_key=row[5],
            created_at=row[6],
            updated_at=row[7],
        )

    def _oauth_key_fn(self, provider: str) -> GetApiKeyFn | None:
        """The extractor that pulls the WIRE token out of an OAuth row.

        Which field is the bearer is a property of the row, and the row belongs
        to the storage provider — so the storage definition's extractor is the
        authoritative one, and the flavour's own is preferred only where it has
        one. QwenCloud is why this cannot just read ``creds["access"]``: its row
        holds a management token in ``access`` and the ``sk-sp-…`` inference key
        in ``api_key``, and only ``alibaba-token-plan`` (the STORAGE id) carries
        the extractor that knows to prefer the latter. Resolving the ``-oauth``
        flavour by its own definition would authenticate inference with the
        token the inference endpoint rejects.
        """
        if self._storage_id(provider) == "meta-muse":
            from local_operator.providers.meta_muse_credentials import read_key

            # Secret references belong to THIS manager's root, not whichever
            # HOME happens to be inherited by a desktop worker or mesh child.
            return lambda creds: read_key(creds, self._config_dir or self._db_path.parent) or ""
        definition = get_provider_definition(provider)
        if definition is not None and definition.get_api_key is not None:
            return definition.get_api_key
        storage = get_provider_definition(credential_provider_id(provider))
        return storage.get_api_key if storage is not None else None

    @staticmethod
    def _storage_id(provider: str) -> str:
        """The provider id whose ROWS answer a query about ``provider``.

        Login flavours (``xai-oauth``, ``openai-device``,
        ``alibaba-token-plan-oauth``, ``zai-oauth``) deliberately store their
        credential under the base provider's name, so every query here — which
        is exact SQL —
        has to be asked in terms of the storage id or it matches nothing. Doing
        it once, at the boundary of the store, is what keeps the translation
        from having to be remembered at each of the dozen call sites that ask
        this class about a provider; forgetting it does not fail loudly, it
        silently reports the provider as having no credential at all.

        Applied to row lookups, blocks and session stickiness alike: an alias
        and its base are ONE credential, so a backoff earned by a request under
        one name must be honoured under the other, and a session that stuck to
        an account must stay on it across both spellings.
        """
        return credential_provider_id(provider)

    def list_credentials(
        self, provider: str | None = None, include_disabled: bool = False
    ) -> list[StoredCredential]:
        """Enabled credentials (all providers or one), oldest first.

        ``provider`` is resolved through :meth:`_storage_id`, so asking for a
        login flavour returns the rows its login actually wrote.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return []
        if provider is not None:
            provider = self._storage_id(provider)
            rows = conn.execute(
                "SELECT id, provider, credential_type, data, disabled_cause, identity_key,"
                " created_at, updated_at FROM auth_credentials WHERE provider = ? ORDER BY id",
                (provider,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, provider, credential_type, data, disabled_cause, identity_key,"
                " created_at, updated_at FROM auth_credentials ORDER BY id"
            ).fetchall()
        creds = [self._row_to_credential(r) for r in rows]
        if include_disabled:
            return creds
        return [c for c in creds if c.disabled_cause is None]

    def current_credential_ids(self, provider: str) -> frozenset[int] | None:
        """Enabled owner-row ids, or None when inventory is not authoritative.

        A mesh cooldown can name a row that disappeared since the holder saw it.
        Dropping such an exclusion is safe only after a successful CURRENT read:
        list_credentials intentionally maps a missing connection to [], whereas
        policy must distinguish that unknown from a verified empty pool. Read
        metadata only; choosing a cascade needs no decrypted bearer payloads.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None or (self._read_only and self.read_only_sidecar_present()):
            return None
        try:
            rows = conn.execute(
                "SELECT id FROM auth_credentials WHERE provider = ? AND disabled_cause IS NULL",
                (self._storage_id(provider),),
            ).fetchall()
        except sqlite3.Error:
            return None
        return frozenset(int(row[0]) for row in rows)

    def credential_identity_digest(self) -> tuple[tuple[Any, ...], ...] | None:
        """Which credentials exist and whether each can authorize, and nothing else.

        WHY: the phone relay memoises its model sheet under a key that must
        move on a login, a logout or a disable, and must NOT move on the writes
        that share this database without changing who is logged in -- refresh
        leases, blocks, token refreshes (``updated_at``, ``data``). Measured on
        the operator's machine: ``auth.db-wal`` is rewritten several times a
        minute by those writes alone, so a key built from file stats rebuilt
        the sheet on nearly every open (PR #4020 agent review, R1).

        ``login_incarnation`` is minted per login, so re-logging the same
        identity still moves the digest. Secrets (``data``) are never selected.

        ``None`` means "could not tell" (an unreadable database, or a stale
        immutable read-only handle), which a caller must treat as "changed";
        ``()`` is a genuinely empty or absent store. Works on a read-only store.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return None if self.read_only_unavailable() else ()
        if self._read_only and self.read_only_sidecar_present():
            return None
        try:
            rows = conn.execute(
                "SELECT provider, credential_type, identity_key, disabled_cause,"
                " login_incarnation FROM auth_credentials ORDER BY id"
            ).fetchall()
        except sqlite3.Error:
            return None
        return tuple(tuple(row) for row in rows)

    def radient_login_binding(self, api_endpoint: str) -> tuple[int, str, str] | None:
        """Unique OAuth row, owner and login incarnation in ONE metadata snapshot.

        Match the implicit selection rule in tunnels.api.credential_id *before*
        checking the endpoint or grant: a second login must make this ambiguous,
        not silently turn one person's Cloud listing into another's. Never read
        a bearer or use updated_at (which changes during ordinary token refresh).
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None or (self._read_only and self.read_only_sidecar_present()):
            return None
        rows = conn.execute(
            "SELECT id, json_extract(data, '$.account_id'), login_incarnation,"
            " json_extract(data, '$.api_endpoint'), json_type(data, '$.mesh_origin'),"
            " json_extract(data, ?), json_extract(data, ?) FROM auth_credentials"
            " WHERE provider = 'radient' AND credential_type = 'oauth'"
            " AND disabled_cause IS NULL LIMIT 2",
            (f"$.{GRANT_DEAD_AT_KEY}", f"$.{REFRESH_FAMILY_MOVED_KEY}"),
        ).fetchall()
        if len(rows) != 1:
            return None
        row_id, owner, incarnation, endpoint, mesh, dead, moved = rows[0]
        if (
            not isinstance(owner, str)
            or not owner.strip()
            or not incarnation
            or endpoint != api_endpoint
            or mesh is not None
            or dead is not None
            or moved is not None
        ):
            return None
        return row_id, owner, incarnation

    def retained_radient_login_ids(self) -> tuple[int, ...]:
        """Safe status references, never a route back into credential selection.

        Read only identity/state columns: retained bearer payloads and guessed
        labels have no place in the recovery notice, including read-only hosts.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return ()
        rows = conn.execute(
            "SELECT id FROM auth_credentials WHERE provider = 'radient' "
            "AND credential_type = 'oauth' AND disabled_cause = 'identity_unattributed' ORDER BY id"
        ).fetchall()
        return tuple(row[0] for row in rows)

    def active_local_credential(self, provider: str, endpoint: str) -> StoredCredential | None:
        """The last configured token for this endpoint, without reviving history.

        Cloud keys form a rotation pool. A local setup form instead edits ONE
        connection: a replacement token must not alternate with its predecessor.
        Inspect disabled rows too, so clearing/rejecting the latest token does
        not silently fall back to an older token the operator replaced.
        """
        for row in reversed(self.list_credentials(provider, include_disabled=True)):
            if row.credential_type == "api_key" and row.data.get("endpoint") == endpoint:
                return row if row.disabled_cause is None else None
        return None

    def complete_radient_login(self, result: dict[str, Any]) -> StoredCredential:
        """Consume one verified interactive result after host cancellation checks.

        Generic metadata/refresh writes cannot enter this transition. The flow
        receipt rechecks its abort signal and payload before any persistence;
        serialized flags or a copied dictionary carry no admission authority.
        """
        from local_operator.providers.oauth.radient import _consume_for_storage

        if self._read_only:
            raise AuthStoreError("A read-only credential store cannot complete a login")
        payload, transfer_commit = _consume_for_storage(result)
        issued: list[str] = []
        # Defer the existing parked-service notification until quarantine and
        # same-account restoration have reached their final durable state.
        stored = self._upsert_credential_metadata(
            "radient", payload, _notify=False, _issued=issued if transfer_commit else None
        )
        if stored.data != payload:
            raise AuthStoreError("Radient login changed before completion")
        # Fresh authenticated material supersedes automatic identity/token
        # failures for this exact binding, never an unrelated operator disable.
        # No unknown row is rebound to the newly verified account.
        if stored.disabled_cause in {"identity_unattributed", "invalidated-token"}:
            self._conn.execute(
                "UPDATE auth_credentials SET disabled_cause = NULL WHERE id = ? "
                "AND disabled_cause = ? AND data = ?",
                (stored.id, stored.disabled_cause, json.dumps(stored.data)),
            )
            self._conn.commit()
            stored = self._reread_after_write(stored.id)
            self._publish_account_file()
        if stored.disabled_cause is not None:
            return stored
        hub = payload["api_endpoint"]
        for legacy in self.list_credentials("radient"):
            account = legacy.data.get("account_id")
            if (
                legacy.credential_type != "oauth"
                or (isinstance(account, str) and account.strip())
                or legacy.data.get("api_endpoint") not in (None, "", hub)
            ):
                continue
            # Preserve contents/id/key and explicit disabled states. Another
            # login may have attributed this row after the scan; CAS refuses
            # to quarantine that new identity or a concurrently disabled row.
            self._conn.execute(
                "UPDATE auth_credentials SET disabled_cause = ?, updated_at = ? "
                "WHERE id = ? AND data = ? AND disabled_cause IS NULL",
                ("identity_unattributed", self._now_ms(), legacy.id, json.dumps(legacy.data)),
            )
        self._conn.commit()
        # `verified_login`: this is the one write that PROVES an identity, so it
        # alone may re-point the tunnel at itself (`install.heal_pin_after_login`).
        # ONLY FOR THE DEFAULT STORE (agent review round 1, m-1): the heal and its
        # proof read the process-default store and `tunnel/config.json` beside it
        # (`config_dir()`), so `stored.id` names "the row this login just wrote"
        # only when THIS store is that one. A store opened on another
        # `db_path` (a scratch or test store) still gets the plain re-arm.
        verified_here = self._db_path.resolve() == default_db_path().resolve()
        written = self._after_credential_write("radient", stored.id, verified_login=verified_here)
        self._org_hub_boundary("sign-in")
        if (
            transfer_commit is not None
            and written.disabled_cause is None
            and written.data == payload
        ):
            # A failed, disabled or superseded write must never publish a
            # device. Conversely this optional handoff cannot fail login.
            try:
                (incarnation,) = issued
                transfer_commit(written.id, incarnation)
            except Exception:  # noqa: BLE001 - no host or signer diagnostics
                logger.debug("Native transfer handoff unavailable")
        return written

    def _org_hub_config_dir(self) -> Path | None:
        """The config root this store belongs to, or ``None`` for an in-memory store.

        The org-hub gate record lives beside ``auth.db``, so the store's own
        directory — not the process-global ``config_dir()`` — is the root that
        a scratch or test store must touch.
        """
        if str(self._db_path) == ":memory:":
            return None
        return self._db_path.parent

    def _org_hub_boundary(self, boundary: str) -> None:
        """Refresh the org Agent Hub gate (and auto-enrol) after a Radient sign-in.

        WHY HERE. The organization Agent Hub is shown only to a Radient Team
        member, and the gate is a cached record (``hub_org.eligibility``) read
        with zero network. Sign-in is the moment that answer can change, and
        this one completion path is shared by `lop login`, the TUI's `/login`
        and the desktop login route, so hooking it once covers all three.

        AFTER the commit, on a daemon thread, never raising — the same contract
        as :meth:`_rearm_parked_tunnel_login`: a login must never fail or stall
        over a memberships read or a catalogue pull. Lazy import: the hub stack
        does not belong on a credential write's import path. The thread is
        kept so a short-lived host (`lop login`) can wait for the gate answer
        with :meth:`wait_org_hub_gate` before it exits.
        """
        root = self._org_hub_config_dir()
        if root is None:
            return
        try:
            from local_operator.hub_org import enrol

            self._org_hub_thread = enrol.on_boundary(root, boundary, force=True)
        except Exception:  # noqa: BLE001 — a login must not fail over the org hub
            logger.debug("org hub refresh after %s could not start", boundary, exc_info=True)

    def wait_org_hub_gate(self, timeout: float) -> bool:
        """Wait up to ``timeout`` s for the post-sign-in gate refresh; True when done.

        For the CLI login only (agent review R3): the process exits right after
        sign-in and would kill the refresh with it, so `lop hub --help` stayed
        closed until some later boundary. Only the memberships read is awaited;
        the catalogue enrol continues on its daemon thread. A host with an event
        loop (TUI, desktop) never calls this.
        """
        thread = getattr(self, "_org_hub_thread", None)
        event = getattr(thread, "gate_refreshed", None)
        if event is None:
            return True
        return bool(event.wait(timeout))

    def org_hub_signed_out(self) -> None:
        """Close the org Agent Hub gate now: a Radient account left this machine.

        Shared by `lop logout radient` and the desktop's account removal
        (``DELETE /v1/auth/accounts/{id}``, agent review R2) so no org guide,
        hint, setting or tool op outlives the account. The gate record holds no
        token, but its answer belongs to the account that left. If another
        Radient account remains, the next refresh boundary reopens the gate for
        it. Never raises: a logout must not fail over the org hub.
        """
        root = self._org_hub_config_dir()
        if root is None:
            return
        try:
            from local_operator.hub_org import eligibility

            eligibility.clear(root)
        except Exception:  # noqa: BLE001 — a logout must not fail over the org hub
            logger.debug("org hub gate clear after logout failed", exc_info=True)
        # Team Bridge display bodies are third-party text retained for the
        # account that just left (bridge-body design §2: sign-out deletes
        # them). Purging HERE, at the one sign-out hook both logout hosts and
        # the desktop's account removal share, makes it eager rather than "on
        # the next card view" (review R3 / QA Q1). All rows go: a remaining
        # Radient login re-earns its own through the hub backfill.
        try:
            from local_operator.team_bridge.display_bodies import DisplayBodyStore

            DisplayBodyStore(root).purge()
        except Exception:  # noqa: BLE001 — a logout must not fail over display retention
            logger.debug("bridge display purge after logout failed", exc_info=True)

    def _plugin_base(self) -> Path:
        return self._config_dir or self._db_path.parent

    def _unseal_if_plugin(self, provider: str, data: Mapping[str, Any]) -> dict[str, Any]:
        if provider.startswith("plugin:"):
            from local_operator.plugins.token_seal import unseal_plugin_tokens

            return unseal_plugin_tokens(data, self._plugin_base())
        return dict(data)

    def upsert_credential(self, provider: str, credential: dict[str, Any]) -> StoredCredential:
        """Seal device-local secrets before metadata serialization."""
        if self._storage_id(provider) == "google-ai-ultra":
            return self._upsert_google_ai_ultra(credential)
        if self._storage_id(provider) == "bedrock":
            return self._upsert_bedrock_credential(credential)
        storage_id = self._storage_id(provider)
        if storage_id.startswith("plugin:"):
            return self._upsert_plugin_oauth_credential(storage_id, credential)
        if storage_id != "meta-muse":
            return self._upsert_credential_metadata(provider, credential)
        from local_operator.providers.meta_muse_credentials import (
            delete_key,
            seal_credential,
        )

        old_rows = self.list_credentials("meta-muse", include_disabled=True)
        sealed = seal_credential(credential, self._config_dir or self._db_path.parent)
        try:
            row = self._upsert_credential_metadata("meta-muse", sealed)
        except BaseException:
            self._conn.rollback()
            # Post-write hooks can fail AFTER SQL committed. Do not destroy a
            # key that a committed row now owns while surfacing that failure.
            if not any(
                row.data.get("access_secret_ref") == sealed["access_secret_ref"]
                for row in self.list_credentials("meta-muse", include_disabled=True)
            ):
                delete_key(sealed, self._config_dir or self._db_path.parent)
            raise
        for old in old_rows:
            if old.id == row.id:
                delete_key(old.data, self._config_dir or self._db_path.parent)
        return row

    def _upsert_plugin_oauth_credential(
        self, storage_id: str, credential: dict[str, Any]
    ) -> StoredCredential:
        declared = credential.get("type")
        is_oauth = declared == "oauth" or (
            declared is None and bool(credential.get("refresh") and credential.get("access"))
        )
        if not is_oauth:
            with self._conn.transaction():
                stored = self._upsert_credential_metadata(storage_id, credential, _notify=False)
            return self._after_credential_write(storage_id, stored.id)

        from local_operator.plugins.token_seal import (
            REF_FIELD,
            delete_plugin_tokens,
            seal_plugin_tokens,
        )

        base = self._plugin_base()
        sealed = seal_plugin_tokens(credential, base)
        # Preserve the OAuth classification after token fields are stripped so
        # typeless OAuth upserts are never misclassified as api_key rows.
        sealed["type"] = "oauth"
        new_ref = sealed.get(REF_FIELD)
        old_rows: list[StoredCredential] = []
        try:
            # Reserve before the identity lookup, including for explicit plugin
            # reauth. It must not race an add-only onboarding insert.
            with self._conn.transaction():
                old_rows = self.list_credentials(storage_id, include_disabled=True)
                stored = self._upsert_credential_metadata(storage_id, sealed, _notify=False)
        except BaseException:
            if new_ref and not any(
                entry.data.get(REF_FIELD) == new_ref
                for entry in self.list_credentials(storage_id, include_disabled=True)
            ):
                delete_plugin_tokens(sealed, base)
            raise
        # Delete the prior secret only for the row actually replaced in place
        # (never an unreplaced legacy row with identity_key IS NULL).
        for prior in old_rows:
            if prior.id == stored.id and prior.data.get(REF_FIELD) != new_ref:
                delete_plugin_tokens(prior.data, base)
        return self._after_credential_write(storage_id, stored.id)

    def add_plugin_oauth_credential(
        self,
        provider: str,
        credential: dict[str, Any],
        *,
        validate_new: Callable[[], None],
    ) -> tuple[StoredCredential, bool]:
        """Add a verified plugin identity, or return its unchanged row and False."""
        provider = self._storage_id(provider)
        if not provider.startswith("plugin:") or credential.get("type") != "oauth":
            raise AuthStoreError("Add-only credentials require a verified plugin OAuth identity")
        identity = _identity_key_for(provider, credential)
        assert identity is not None
        from local_operator.plugins.token_seal import (
            REF_FIELD,
            delete_plugin_tokens,
            seal_plugin_tokens,
        )

        base = self._plugin_base()
        sealed: dict[str, Any] | None = None
        # The reservation owns both lookup and insert. A disabled row, a revoked
        # grant or a legacy encoding still binds that identity; never run login
        # replacement, default updates or notification on the existing row.
        try:
            with self._conn.transaction():
                rows = self.list_credentials(provider, include_disabled=True)
                for row in rows:
                    if row.identity_key == identity or (
                        row.credential_type == "oauth"
                        and str(row.data.get("account_id") or "").strip() == identity
                    ):
                        self._conn.commit()
                        return row, False
                validate_new()
                payload = {
                    **credential,
                    "is_default": not any(
                        row.credential_type == "oauth"
                        and row.disabled_cause is None
                        and row.data.get("is_default") is True
                        for row in rows
                    ),
                }
                sealed = seal_plugin_tokens(payload, base)
                stored = self._upsert_credential_metadata(provider, sealed, _notify=False)
        except BaseException:
            if sealed is not None:
                new_ref = sealed.get(REF_FIELD)
                if new_ref and not any(
                    entry.data.get(REF_FIELD) == new_ref
                    for entry in self.list_credentials(provider, include_disabled=True)
                ):
                    delete_plugin_tokens(sealed, base)
            raise
        return self._after_credential_write(provider, stored.id), True

    def _upsert_google_ai_ultra(self, credential: dict[str, Any]) -> StoredCredential:
        from local_operator.providers.google_ai_ultra_credentials import (
            REF_FIELD,
            delete_key,
            seal_credential,
        )

        base = self._config_dir or self._db_path.parent
        sealed = seal_credential(credential, base)
        prior = None
        try:
            with self._conn.transaction():
                # Serialize the replacement and the reference lookup. On a
                # same-sub relogin preserve the explicit account choice and
                # delete precisely the prior key, not a sibling's enrollment.
                prior = next(
                    (
                        row
                        for row in self.list_credentials("google-ai-ultra", include_disabled=True)
                        if row.data.get("account_id") == sealed["account_id"]
                    ),
                    None,
                )
                if prior is not None:
                    if prior.data.get("selected") is True:
                        sealed["selected"] = True
                    if isinstance(prior.data.get("allowance_observation"), dict):
                        # The allowance belongs to the Google subject, not its
                        # expiring consent grant or locally rotated proof key.
                        sealed["allowance_observation"] = prior.data["allowance_observation"]
                    # The send watermark, unlike the display, belongs to the
                    # replaced grant. In-flight writes still check its key ref.
                row = self._upsert_credential_metadata("google-ai-ultra", sealed, _notify=False)
        except BaseException:
            if not any(
                entry.data.get(REF_FIELD) == sealed[REF_FIELD]
                for entry in self.list_credentials("google-ai-ultra", include_disabled=True)
            ):
                delete_key(sealed, base)
            raise
        if prior is not None:
            delete_key(prior.data, base)
        return self._after_credential_write("google-ai-ultra", row.id)

    @staticmethod
    def google_ai_ultra_account(rows: Iterable[StoredCredential]) -> StoredCredential | None:
        """Use the explicit choice or the first saved plan account, never a quota pool."""
        first = None
        for row in rows:
            if (
                row.provider != "google-ai-ultra"
                or row.credential_type != "oauth"
                or row.disabled_cause
            ):
                continue
            if isinstance(row.data, dict) and row.data.get("selected") is True:
                return row
            if first is None:
                first = row
        return first

    def select_google_ai_ultra_account(self, credential_id: int) -> bool:
        """Choose the OAuth row, never an ambient/API-key credential."""
        if not 0 < credential_id < 2**63:
            return False
        with self._conn.transaction():
            row = self.get_credential(credential_id)
            if (
                row is None
                or row.provider != "google-ai-ultra"
                or row.credential_type != "oauth"
                or row.disabled_cause is not None
            ):
                self._conn.commit()
                return False
            self._conn.execute(
                "UPDATE auth_credentials SET data = CASE WHEN id = ? "
                "THEN json_set(data, '$.selected', json('true')) "
                "ELSE json_remove(data, '$.selected') END "
                "WHERE provider = 'google-ai-ultra'",
                (row.id,),
            )
            self._conn.commit()
        self._publish_account_file()
        return True

    def remove_google_ai_ultra_account(self, credential_id: int) -> bool:
        if not 0 < credential_id < 2**63:
            return False
        row = self.get_credential(credential_id)
        if row is None or row.provider != "google-ai-ultra" or row.credential_type != "oauth":
            return False
        self.delete_credential(row.id)
        return True

    def _upsert_bedrock_credential(self, credential: dict[str, Any]) -> StoredCredential:
        """Bedrock seal hook: secret -> encrypted store, descriptor -> auth.db.

        Same order and compensation as the Muse branch above: seal first (a
        fresh ref per write, so a failed metadata write never clobbers a
        working connection's secret), write metadata, and on failure delete
        the new ref unless a committed row already owns it. After success the
        REPLACED row's old ref (same identity, same row id) is deleted. A row
        with nothing to seal (profile / ambient / env-bearer descriptors) is
        written as-is.
        """
        from local_operator.providers.bedrock.store import (
            delete_key,
            needs_seal,
            seal_credential,
        )

        base = self._config_dir or self._db_path.parent
        if not needs_seal(credential):
            old_rows = self.list_credentials("bedrock", include_disabled=True)
            row = self._upsert_credential_metadata("bedrock", credential)
            for old in old_rows:
                if old.id == row.id and old.data.get("key") != row.data.get("key"):
                    delete_key(old.data, base)
            return row
        old_rows = self.list_credentials("bedrock", include_disabled=True)
        sealed = seal_credential(credential, base)
        try:
            row = self._upsert_credential_metadata("bedrock", sealed)
        except BaseException:
            self._conn.rollback()
            if not any(
                existing.data.get("key") == sealed["key"]
                for existing in self.list_credentials("bedrock", include_disabled=True)
            ):
                delete_key(sealed, base)
            raise
        for old in old_rows:
            if old.id == row.id and old.data.get("key") != sealed["key"]:
                delete_key(old.data, base)
        return row

    def _upsert_credential_metadata(
        self,
        provider: str,
        credential: dict[str, Any],
        *,
        _notify: bool = True,
        _issued: list[str] | None = None,
    ) -> StoredCredential:
        """Insert or update the provider's same identity; preserve other accounts.

        Non-Radient re-logins revive same-identity soft-deleted rows. Radient
        disabled states require a verified completion, not this dictionary API.
        Retry backoff bookkeeping remains in :meth:`_after_credential_write`.

        The login path already resolves ``store_credentials_as`` before calling
        here, so this normalization is usually a no-op. It is applied anyway
        because the READS now alias unconditionally: a caller that passed a
        flavour id would otherwise write a row under ``xai-oauth`` that no
        lookup for either ``xai-oauth`` or ``xai`` would ever return, which is
        a worse failure than the one being fixed and an invisible one. Writes
        and reads must agree on where a credential lives.
        """
        provider = self._storage_id(provider)
        # An EXPLICIT type wins; the structural guess is the fallback for the
        # callers (and stored rows) that never declared one.
        #
        # The guess reads "has both refresh and access", which cannot see a
        # credential that is OAuth-issued but has no refresh token because it
        # never expires -- Z.AI's coding-plan sign-in mints exactly that. Such a
        # row landed as `api_key` with its secret under `data["access"]`, where
        # nothing can read it: tiers 4 and 6 read `data["key"]`, and tier 3 only
        # walks `oauth`-typed rows. The login reported success and every request
        # afterwards failed with no credential at all.
        declared = credential.get("type")
        credential_type = (
            declared
            if declared in ("oauth", "api_key")
            else ("oauth" if credential.get("refresh") and credential.get("access") else "api_key")
        )
        identity = _identity_key_for(provider, credential)
        payload = dict(credential)
        payload["type"] = credential_type
        # An INTERACTIVE write is the only thing that may clear the two
        # durability markers, and it does so by replacing the payload wholesale.
        # Dropped explicitly rather than left to that replacement: a login flow
        # that seeded its dict from the row it is replacing (a re-login that
        # reuses the stored account/org fields) would otherwise carry a dead
        # grant's tombstone, or another token's unconfirmed-send marker, onto
        # the credential the user just proved is alive.
        # Native provider upserts are new logins; MCP also uses this entrypoint
        # for continuation/marker writes. Its TokenStorage owns that distinction
        # and explicitly clears the tombstone in set_tokens for a NEW grant.
        # Clearing here would erase a just-written MCP tombstone, permitting a
        # later process to replay a rejected token. MCP's send marker uses its
        # own distinct key, so the provider send-marker reset stays unchanged.
        if provider != "mcp-oauth":
            payload.pop(GRANT_DEAD_AT_KEY, None)
            payload.pop(GRANT_DEAD_REASON_KEY, None)
            payload.pop(GRANT_DEAD_ORG_NAME_KEY, None)
        payload.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
        # Unlike updated_at this is a login event, not a refresh timestamp.
        # MCP refresh also uses upsert, so it cannot attest an incarnation yet.
        incarnation = uuid.uuid4().hex if provider != "mcp-oauth" else None
        # Capture the locally minted incarnation, never a caller-supplied
        # value or a later SELECT that might already see a same-row re-login.
        if _issued is not None and incarnation is not None:
            _issued.append(incarnation)
        now = self._now_ms()
        data_json = json.dumps(payload)

        if identity is not None:
            row = self._conn.execute(
                "SELECT id FROM auth_credentials WHERE provider = ? "
                "AND identity_key = ? ORDER BY id",
                (provider, identity),
            ).fetchone()
            if (
                provider == "radient"
                and credential_type == "oauth"
                # A custody row has its own namespace; Radient's account-binding
                # upgrade would otherwise match (and refuse) the node's own login.
                and not payload.get(MESH_CUSTODY_IDENTITY_KEY)
            ):
                binding = _radient_account_identity(payload)
                if row is not None and binding is None:
                    previous = self.get_credential(row[0])
                    if previous is not None and previous.data.get("account_id"):
                        raise AuthStoreError("Unproven Radient login cannot replace an account")
                if binding is not None:
                    # Upgrade only a uniquely matching stored binding. The old
                    # constant/org key is not proof that a row belongs to this
                    # login; rebinding it would invalidate another owner's pin.
                    endpoint = payload.get("api_endpoint")
                    has_hub = isinstance(endpoint, str) and bool(endpoint.strip())
                    candidates = [
                        item
                        for item in self.list_credentials(provider, include_disabled=True)
                        if item.credential_type == "oauth"
                        and _radient_account_identity(item.data) == binding
                        # Missing legacy hub metadata cannot be filled from the
                        # current default. A row already in this new namespace
                        # can still be re-logged-in without adopting history.
                        and (has_hub or item.identity_key == binding)
                    ]
                    if len(candidates) > 1:
                        raise AuthStoreError("Ambiguous stored Radient account binding")
                    if row is not None and (not candidates or candidates[0].id != row[0]):
                        raise AuthStoreError("Stored Radient account namespace mismatch")
                    if row is None and candidates:
                        row = (candidates[0].id,)
                        self._conn.execute(
                            "UPDATE auth_credentials SET identity_key = ? WHERE id = ?",
                            (identity, row[0]),
                        )
            if row is not None:
                self._conn.execute(
                    "UPDATE auth_credentials SET credential_type = ?, data = ?, "
                    # Only a future verified Radient completion may release
                    # a disabled identity. A generic same-key metadata write
                    # must preserve quarantine and explicit operator disables.
                    "disabled_cause = CASE WHEN provider = 'radient' "
                    "THEN disabled_cause ELSE NULL END,"
                    " updated_at = ?, login_incarnation = ? WHERE id = ?",
                    (credential_type, data_json, now, incarnation, row[0]),
                )
                self._conn.commit()
                return (
                    self._after_credential_write(provider, row[0])
                    if _notify
                    else self._reread_after_write(row[0])
                )

        cursor = self._conn.execute(
            "INSERT INTO auth_credentials "
            "(provider, credential_type, data, identity_key, created_at, updated_at,"
            " login_incarnation)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (provider, credential_type, data_json, identity, now, now, incarnation),
        )
        self._conn.commit()
        return (
            self._after_credential_write(provider, cursor.lastrowid)
            if _notify
            else self._reread_after_write(cursor.lastrowid)
        )

    @staticmethod
    def native_lifecycle_snapshot(db_path: Path, provider: str) -> list[tuple[Any, ...]] | None:
        """One coherent committed WAL snapshot, with NO credential material read.

        Lifecycle observation must not construct a writable AuthStore (migrations),
        nor use immutable=1 (which ignores live WAL). mode=ro may create SQLite
        sidecars if absent, but cannot migrate or write credential/database rows.
        Missing/legacy/unreadable is UNKNOWN, not an empty native baseline.
        """
        if not db_path.is_file():
            return None
        conn = None
        try:
            conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            return conn.execute(
                "SELECT id, updated_at, login_incarnation, disabled_cause, credential_type,"
                " json_extract(data, '$.account_id'), json_extract(data, '$.email'),"
                " json_extract(data, '$.org_id'), json_type(data, '$.mesh_origin')"
                " FROM auth_credentials WHERE provider = ? ORDER BY id",
                (provider,),
            ).fetchall()
        except sqlite3.Error:
            return None
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def native_oauth_inventory(
        db_path: Path, *, api_endpoint: str | None = None, exclude_retired: bool = False
    ) -> list[tuple[Any, ...]] | None:
        """``(provider, id, login_incarnation, account, email, org, mesh_origin_type,
        credential_type)`` for every ENABLED row, with NO credential material read and
        no ``updated_at``.

        The mesh consent reconciler asks "which providers could a signed future-login
        approval cover, and did that set change" on a timer. ``list_credentials`` would
        decrypt every row; ``updated_at`` is left out on purpose because it moves on
        every token refresh and the reconciler's memo must not be invalidated by
        rotation. A pinned caller can also veto a changed or missing API hub
        and, for live signers, a dead grant or moved refresh family. These
        markers don't disable the row; reconcilers still need it by default.
        Same read-only WAL snapshot as :meth:`native_lifecycle_snapshot`;
        ``None`` means unknown (missing/legacy/unreadable), never empty.
        """
        if not db_path.is_file():
            return None
        conn = None
        try:
            conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            return conn.execute(
                "SELECT provider, id, login_incarnation, json_extract(data, '$.account_id'),"
                " json_extract(data, '$.email'), json_extract(data, '$.org_id'),"
                " json_type(data, '$.mesh_origin'), credential_type"
                " FROM auth_credentials WHERE disabled_cause IS NULL"
                " AND (? IS NULL OR json_extract(data, '$.api_endpoint') = ?)"
                " AND (NOT ? OR (json_extract(data, ?) IS NULL AND json_extract(data, ?) IS NULL))"
                " ORDER BY provider, id",
                (
                    api_endpoint,
                    api_endpoint,
                    exclude_retired,
                    f"$.{GRANT_DEAD_AT_KEY}",
                    f"$.{REFRESH_FAMILY_MOVED_KEY}",
                ),
            ).fetchall()
        except sqlite3.Error:
            return None
        finally:
            if conn is not None:
                conn.close()

    def native_login_incarnation(self, credential_id: int) -> str | None:
        """Authoritative login identity without loading or deriving from secrets.

        Read-only callers may see a pre-migration database: unknown is not an
        invented genesis. OAuth refresh updates data/updated_at, never this column.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT login_incarnation FROM auth_credentials WHERE id = ?", (credential_id,)
            ).fetchone()
        except sqlite3.Error:
            return None
        return str(row[0]) if row and row[0] else None

    def _after_credential_write(
        self, provider: str, credential_id: int | None, *, verified_login: bool = False
    ) -> StoredCredential:
        """Read the row back, then run what a completed write implies.

        One exit for both the update and the insert path, so a later caller
        cannot land in a branch that skips the re-arm or the un-block.

        A COMPLETED WRITE ALSO SUPERSEDES THE ROW'S BACKOFF BLOCKS, carrying
        ``upsert_credential``'s marker premise over to the blocks table: every
        ``auth_credential_blocks`` row is a verdict about the credential
        material as it was before this write (a refresh that failed, a quota
        reading), so the write is the freshest evidence against it. Left
        standing, the write's own predecessor keeps the credential out of
        rotation for up to its block window — the deferred root of
        local-operator-ui#583: an interactive re-login landing inside the
        previous refusal's ``DEFAULT_BLOCK_MS`` window was answered 502
        ``credential_unavailable`` with zero upstream calls until the window
        passed, and the UI's commissioned re-read could not heal it.

        WHAT THIS DOES NOT WEAKEN. No block writer comes through here —
        ``_resolve``'s failed-refresh arm, ``rotate_sibling``, the usage
        preflight, the mesh owner — and the model OAuth refresh path bypasses
        this method by design (``_ensure_oauth_fresh`` writes the row
        directly), so a landed refresh or a read cannot lift a block. The MCP
        token store also writes through ``upsert_credential`` — its refresh
        leg included — but under ``mcp-oauth``, a namespace no block writer
        accepts, and its own dead-grant marker is a payload key, not a block.
        The clears that carry their own evidence — ``clear_blocks_for_model``
        off a recovery probe, ``clear_block`` from usage-aware fallback — are
        untouched. Lifting a still-true verdict costs one probe, which re-arms
        the block: a block is a cost-avoidance backoff, not a correctness
        gate.
        """
        stored = self._reread_after_write(credential_id)
        # Identity labels in a generic write are not an interactive admission
        # receipt. Quarantine belongs after a verified exchange and the host's
        # cancellation check, never in this shared metadata-write hook.
        self._delete_blocks(stored.id)
        self._rearm_parked_tunnel_login(provider, stored, verified_login=verified_login)
        self._publish_account_file()
        return stored

    def _publish_account_file(self) -> None:
        """Refresh the hosts' ``account.json`` after a credential change.

        Beside ``auth.db``, from the rows this store just committed. Skipped for
        a read-only store (it must write nothing). Never raises, see
        :func:`~local_operator.providers.account_provenance.refresh_account_file`.
        """
        if self._read_only:
            return
        from local_operator.providers.account_provenance import refresh_account_file

        # The rows are read INSIDE the publisher's lock, never before it: a
        # snapshot taken outside could be older than another publisher's and
        # resurrect a logged-out account.
        refresh_account_file(
            self._db_path.parent,
            read_state=lambda: (
                self.list_credentials(include_disabled=True),
                self.active_block_ids(),
            ),
            store_uid=self.store_uid,
        )

    def _rearm_parked_tunnel_login(
        self, provider: str, stored: StoredCredential, *, verified_login: bool = False
    ) -> None:
        """Let a login that fixed a dead grant bring the tunnel connector back.

        The connector cannot notice by itself: parking exits SUCCESSFULLY
        (that is what stops its supervisor retrying it, see
        ``tunnels/service.py``), so the operator's login is the only event that
        can end the park. Called from here because this one write path is shared
        by the TUI's `/login`, `lop login`, and the desktop login route, and
        because the fix has to be durable first — this runs after the commit,
        never before it.

        Unconditional and cheap on purpose: `tunnels.install.rearm_if_parked`
        decides whether the write concerns the tunnel at all, and its first
        guard is the park file, which does not exist in the ordinary case. A
        VERIFIED login (``verified_login``) costs a little more first: the
        same-account heal reads `tunnel/config.json` and, when a tunnel is
        configured with a different pin, opens the store to scan its Radient
        rows — still no network, and still off the loop (below). The
        import is lazy because `tunnels.install` reaches `launchd`, `paths` and
        the tunnels package, none of which belong on the import path of a
        credential write — and because this module is imported BY that package.

        OFF THE EVENT LOOP where there is one (review round 1, m3). The guard
        chain ends in a real `launchctl kickstart` / `systemctl --user start`
        with a 20-second timeout, and this write path is reached from the desktop
        login route and from `/login` in the TUI — both on the loop that also
        serves every other request, so a hung service manager stalled the whole
        server for up to 20 seconds. There is nothing to return here, so the
        cheapest correct thing is to hand the call to a worker thread and let the
        caller proceed: the operator is told the sign-in succeeded, and the
        connector's own state file says the rest.
        """
        try:
            from local_operator.tunnels import install
        except Exception:  # noqa: BLE001 — a login must not fail over a service restart
            logger.warning(
                "could not re-arm a parked tunnel connector for %s after a login",
                provider,
            )
            return
        # The Team Bridge enrollment pins a credential row exactly as the tunnel
        # does, and reads it from THIS store's root (``<root>/auth.db``), so a
        # verified login here is also the bridge's same-account heal trigger.
        bridge_root = self._db_path.parent
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop on this thread. Deliberately the same call rather than a
            # skipped one: a script driving a login still wants its connector
            # back, and there is no loop here to stall.
            self._rearm_off_thread(install, provider, stored.id, verified_login, bridge_root)
            return
        try:
            loop.run_in_executor(
                None,
                self._rearm_off_thread,
                install,
                provider,
                stored.id,
                verified_login,
                bridge_root,
            )
        except RuntimeError:
            # A running loop whose default executor is ALREADY SHUT DOWN — and
            # this is the one line in the guard chain that can fail there, so it
            # carries the guard (review round 2, M3). Measured: with
            # `loop.shutdown_default_executor()` done and the loop still ticking,
            # `run_in_executor` raises `RuntimeError: Executor shutdown has been
            # called`, which propagated out of here through
            # `_after_credential_write` and out of `upsert_credential` — i.e. out
            # of a credential write that had already COMMITTED, reporting a
            # successful sign-in to the operator as a failure (the house pattern
            # for a fire-and-forget dispatch under someone else's verdict is
            # `session/attached.py`'s guarded one).
            #
            # Inline rather than dropped, which is the no-loop branch's own trade
            # and the reason it makes it: the caller is a login, and the point of
            # this hook is that the connector comes back without a second
            # command. Reachability is the teardown window this signature
            # describes — a loop on its way out is not serving anyone, so the
            # blocking call it can no longer hand to a thread costs no request,
            # and `_rearm_off_thread` never raises.
            self._rearm_off_thread(install, provider, stored.id, verified_login, bridge_root)

    @staticmethod
    def _rearm_off_thread(
        install: Any,
        provider: str,
        credential_id: int,
        verified_login: bool = False,
        bridge_root: Path | None = None,
    ) -> None:
        """The re-arm itself, where a blocking call costs nobody a turn.

        Never raises: a re-arm that fails must not fail the login that triggered
        it — and on the executor path an exception would surface only as an
        unretrieved future exception, which is neither a log line nor a shrug.

        A VERIFIED login first tries the same-account re-point
        (``install.heal_pin_after_login``), in THIS thread and BEFORE the re-arm,
        because the two are one decision about one connector: the heal re-points
        a pin the re-arm would decline (``owns != credential_id``) and restarts
        the connector itself, so when it acted the re-arm is skipped rather than
        racing it with a second kickstart from another thread.

        The Team Bridge heal runs FIRST and on its own: it is independent of the
        tunnel's outcome (the tunnel heal's early return must not skip it), and
        ``heal_credential_pin`` never raises. ``fresh_id`` makes the row this
        login just wrote the only acceptable successor.
        """
        if verified_login and provider == "radient" and bridge_root is not None:
            try:
                from local_operator.team_bridge.heal import (
                    TRIGGER_LOGIN,
                    heal_credential_pin,
                )

                bridged = heal_credential_pin(
                    config_dir=bridge_root, trigger=TRIGGER_LOGIN, fresh_id=credential_id
                )
            except Exception:  # noqa: BLE001 — a login must not fail over the bridge
                bridged = ""
            if bridged:
                logger.info("%s", bridged)
        try:
            if verified_login:
                healed = install.heal_pin_after_login(
                    provider=provider, credential_id=credential_id
                )
                if healed:
                    logger.info("%s (provider=%s)", healed, provider)
                    return
            note = install.rearm_if_parked(provider=provider, credential_id=credential_id)
        except Exception:  # noqa: BLE001 — a login must not fail over a service restart
            logger.warning(
                "could not re-arm a parked tunnel connector for %s after a login",
                provider,
            )
            return
        if note:
            logger.info("%s (provider=%s)", note, provider)
        if verified_login:
            # AFTER the heal and re-arm, and only for a VERIFIED sign-in (a token
            # refresh writes this row too, and must never start a setup run): the
            # unattended no-spend setup brings back a tunnel that is merely
            # suspended or half-installed. Skipped when the heal acted (it
            # returned above: the connector is already restarting on the moved
            # pin) and when the re-arm did, for the same reason. Every other
            # guard — phone access wanted, no stop or park, the config switch,
            # real home — is `auto_setup_after_login`'s own; it never raises.
            started = (
                ""
                if note
                else install.auto_setup_after_login(provider=provider, credential_id=credential_id)
            )
            if started:
                logger.info("%s (provider=%s)", started, provider)

    def _reread_after_write(self, credential_id: int | None) -> StoredCredential:
        """Re-read a row this connection just wrote.

        The write and the read share one connection, so a miss is impossible;
        surfacing it as an error beats leaking ``None`` out of a non-optional
        return and failing somewhere further away.
        """
        stored = self.get_credential(credential_id) if credential_id is not None else None
        if stored is None:
            raise AuthStoreError("Credential row could not be read back after write")
        return stored

    def get_credential(self, credential_id: int) -> StoredCredential | None:
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return None
        row = conn.execute(
            "SELECT id, provider, credential_type, data, disabled_cause, identity_key,"
            " created_at, updated_at FROM auth_credentials WHERE id = ?",
            (credential_id,),
        ).fetchone()
        return self._row_to_credential(row) if row else None

    def record_google_ai_ultra_outcome(
        self,
        access: OAuthAccess,
        outcome: Literal["exhausted", "served", "unauthorized"],
        *,
        sent_at_ms: int,
        retry_after_ms: int | None = None,
    ) -> bool:
        """Keep only provider-proven allowance data and never cross enrollment."""
        from local_operator.providers.google_ai_ultra_credentials import REF_FIELD

        ref = (access.raw or {}).get(REF_FIELD)
        if access.kind != "oauth" or not ref:
            return False
        observed_at = self._now_ms()

        def update(data: dict[str, Any]) -> bool:
            if data.get(REF_FIELD) != ref:
                return False  # removed or re-enrolled while the request was in flight
            if outcome == "unauthorized":
                if data.get("access") != access.access_token:
                    return False  # a newer access token arrived while this one was in use
                # Delay renewal until the next actual request, on this same row.
                data["expires"] = min(data.get("expires") or observed_at, observed_at)
                return True
            # Keep ordering even when success leaves no usage to display. At
            # the same millisecond, a serving turn wins over exhaustion: the
            # timestamps cannot prove that the 429 was from a later send.
            last = data.get("allowance_outcome")
            if isinstance(last, dict):
                last_sent = last.get("sent_at")
                if type(last_sent) is int and (
                    sent_at_ms < last_sent
                    or (sent_at_ms == last_sent and (outcome == "exhausted" or last.get("served")))
                ):
                    return False
            data["allowance_outcome"] = {"sent_at": sent_at_ms, "served": outcome == "served"}
            if outcome == "served":
                data.pop("allowance_observation", None)
            else:
                data["allowance_observation"] = {
                    "observed_at": observed_at,
                    "resets_at": (
                        (observed_at + retry_after_ms) if retry_after_ms is not None else None
                    ),
                }
            return True

        return self._update_payload(access.credential_id, update)

    def record_muse_usage(self, access: OAuthAccess, value: object) -> bool:
        """Retain a passive receipt only on the account/key that actually served.

        A snapshot must not reseal an inference key or overwrite a concurrent
        login/logout. Compare-and-swap the metadata row, preserving its other
        fields; a newer request's receipt must also win over a delayed stream.
        """
        from local_operator.providers.meta_muse_credentials import REF_FIELD
        from local_operator.providers.meta_muse_usage import subscription_observation

        if self._read_only or not access.raw:
            return False
        receipt = subscription_observation(value)
        if receipt is None:
            return False
        receipt["source"] = "responses"
        row = self.get_credential(access.credential_id)
        ref = access.raw.get(REF_FIELD)
        if row is None or row.provider != "meta-muse" or not ref or row.data.get(REF_FIELD) != ref:
            return False
        previous = row.data.get("subscription_observation") or {}
        stamp = value.get("observedAtMs") if isinstance(value, dict) else None
        if not isinstance(stamp, int) or isinstance(stamp, bool) or not 0 < stamp <= self._now_ms():
            return False
        receipt["observedAtMs"] = stamp
        if (
            isinstance(previous, dict)
            and previous.get("source") == "responses"
            and previous.get("observedAtMs", 0) >= stamp
        ):
            return False
        # Compare against the exact stored encoding, not a re-serialization:
        # auth rows written by older versions may have different whitespace.
        original = self._conn.execute(
            "SELECT data FROM auth_credentials WHERE id = ?", (row.id,)
        ).fetchone()
        if original is None or json.loads(original[0]) != row.data:
            return False
        data = {**row.data, "subscription_observation": receipt}
        changed = self._conn.execute(
            "UPDATE auth_credentials SET data = ? WHERE id = ? AND data = ?",
            (json.dumps(data), row.id, original[0]),
        ).rowcount
        self._conn.commit()
        return bool(changed)

    def disable_credential(self, credential_id: int, cause: str) -> None:
        """Soft-delete tombstone (keeps history, blocks selection)."""
        self._conn.execute(
            "UPDATE auth_credentials SET disabled_cause = ?, updated_at = ? WHERE id = ?",
            (cause, self._now_ms(), credential_id),
        )
        self._conn.commit()
        self._publish_account_file()

    def delete_credential(self, credential_id: int) -> None:
        """Remove a row entirely (logout)."""
        row = self.get_credential(credential_id)
        if row is not None and row.provider.startswith("plugin:"):
            from local_operator.plugins.token_seal import delete_plugin_tokens

            with self._conn.transaction():
                row = self.get_credential(credential_id)
                if row is None:
                    self._conn.commit()
                    return
                self._conn.execute(
                    "DELETE FROM auth_credential_blocks WHERE credential_id = ?", (credential_id,)
                )
                self._conn.execute("DELETE FROM auth_credentials WHERE id = ?", (credential_id,))
                self._conn.commit()
            # Never erase sealed plugin tokens if the SQLite row deletion fails.
            delete_plugin_tokens(row.data, self._plugin_base())
            self._publish_account_file()
            self._notify_credential_deleted(credential_id)
            return
        if row is not None and row.provider == "google-ai-ultra":
            from local_operator.providers.google_ai_ultra_credentials import delete_key

            with self._conn.transaction():
                row = self.get_credential(credential_id)
                if row is None:
                    self._conn.commit()
                    return
                self._conn.execute(
                    "DELETE FROM auth_credential_blocks WHERE credential_id = ?", (credential_id,)
                )
                self._conn.execute("DELETE FROM auth_credentials WHERE id = ?", (credential_id,))
                self._conn.commit()
            # Never erase a working signing key if the row deletion fails.
            delete_key(row.data, self._config_dir or self._db_path.parent)
            self._publish_account_file()
            self._notify_credential_deleted(credential_id)
            return
        if row is not None and row.provider == "bedrock":
            # Metadata first, then the sealed secret: a failed delete must
            # never leave a row pointing at a ref that no longer exists.
            # (``delete_credentials_for_provider`` loops through here.)
            from local_operator.providers.bedrock.store import delete_key

            self._conn.execute(
                "DELETE FROM auth_credential_blocks WHERE credential_id = ?", (credential_id,)
            )
            self._conn.execute("DELETE FROM auth_credentials WHERE id = ?", (credential_id,))
            self._conn.commit()
            self._publish_account_file()
            self._notify_credential_deleted(credential_id)
            delete_key(row.data, self._config_dir or self._db_path.parent)
            return
        if row is not None and row.provider == "meta-muse":
            from local_operator.providers.meta_muse_credentials import (
                reversible_key_deletion,
            )

            with self._conn.transaction():
                # Re-read after the write reservation, so a concurrent login
                # cannot leave us deleting the former key and the NEW row.
                row = self.get_credential(credential_id)
                if row is None:
                    self._conn.commit()
                    return
                metadata = row.data
                self._conn.execute("SAVEPOINT muse_logout")
                reservation_ready = True
                owned_ref = metadata.get("access_secret_ref")

                def still_recorded() -> bool:
                    # Never read ownership, much less restore, without the
                    # reservation. Mutable account metadata is not key identity.
                    if not reservation_ready or not self._conn.in_transaction:
                        return False
                    current = self.get_credential(credential_id)
                    return (
                        current is not None
                        and current.provider == "meta-muse"
                        and current.data.get("access_secret_ref") == owned_ref
                    )

                with reversible_key_deletion(
                    metadata, self._config_dir or self._db_path.parent, restore_if=still_recorded
                ):
                    try:
                        self._conn.execute(
                            "DELETE FROM auth_credential_blocks WHERE credential_id = ?",
                            (credential_id,),
                        )
                        self._conn.execute(
                            "DELETE FROM auth_credentials WHERE id = ?", (credential_id,)
                        )
                        self._conn.commit()
                    except BaseException:
                        reservation_ready = False
                        try:
                            if self._conn.in_transaction:
                                try:
                                    # Statement-only errors keep the original
                                    # reservation through compensation.
                                    self._conn.execute("ROLLBACK TO SAVEPOINT muse_logout")
                                except sqlite3.Error:
                                    # A lost/unusable savepoint needs the same
                                    # protected ownership check as a lost txn.
                                    self._conn.rollback()
                                    self._conn.execute("BEGIN IMMEDIATE")
                            else:
                                # SQLITE_INTERRUPT/RAISE(ROLLBACK) and a durable
                                # commit can BOTH clear in_transaction. Reacquire
                                # before ANY row read; provider+ref ownership,
                                # not that flag, distinguishes restore vs skip.
                                self._conn.execute("BEGIN IMMEDIATE")
                            reservation_ready = True
                        except Exception as recovery_error:
                            raise AuthStoreError(
                                "Muse logout compensation incomplete: metadata write "
                                "reservation could not be recovered. Sign in again to repair "
                                "the account; no unlocked key restoration was attempted."
                            ) from recovery_error
                        # The outer transaction releases its reservation only
                        # after the sealed-key ownership check/restore finishes.
                        raise
            self._publish_account_file()
            self._notify_credential_deleted(credential_id)
            return
        self._conn.execute(
            "DELETE FROM auth_credential_blocks WHERE credential_id = ?", (credential_id,)
        )
        self._conn.execute("DELETE FROM auth_credentials WHERE id = ?", (credential_id,))
        self._conn.commit()
        self._publish_account_file()
        self._notify_credential_deleted(credential_id)

    def _notify_credential_deleted(self, credential_id: int) -> None:
        for listener in list(_CREDENTIAL_DELETE_LISTENERS):
            try:
                listener(self, credential_id)
            except Exception:  # noqa: BLE001 — logout must not fail on cache hooks
                logger.debug("credential delete listener failed", exc_info=True)

    def delete_credentials_for_provider(
        self, provider: str, disabled_cause: str = "logged-out"
    ) -> int:
        """Logout: wipe every credential stored under ``provider``. Returns count."""
        storage_id = self._storage_id(provider)
        rows = self.list_credentials(
            provider,
            include_disabled=(
                storage_id in ("meta-muse", "google-ai-ultra") or storage_id.startswith("plugin:")
            ),
        )
        for row in rows:
            self.delete_credential(row.id)
        if provider == "radient":
            self.org_hub_signed_out()
        return len(rows)

    # -- blocking --------------------------------------------------------------

    def block_credential(
        self,
        credential_id: int,
        provider: str,
        block_scope: str = "",
        block_ms: int = DEFAULT_BLOCK_MS,
    ) -> None:
        """Record a backoff keyed by ``provider:type`` (storage id)."""
        credential = self.get_credential(credential_id)
        provider = self._storage_id(provider)
        provider_key = f"{provider}:{credential.credential_type if credential else 'api_key'}"
        # Floor keeps a 0/negative block from being a no-op; the ceiling
        # (MAX_CREDENTIAL_BLOCK_MS) guarantees no reading -- a multi-day usage
        # reset, a hostile Retry-After -- can strand an account past the point
        # where re-probing is cheaper than waiting. This is the single choke
        # point every block passes through (preflight AND reactive
        # rotate_sibling AND any future caller), so the cap protects them all
        # from a rogue provider header for free. See the constant's docstring.
        block_ms = max(1000, min(int(block_ms), MAX_CREDENTIAL_BLOCK_MS))
        until = self._now_ms() + block_ms
        self._conn.execute(
            "INSERT INTO auth_credential_blocks (credential_id, provider_key, block_scope,"
            " blocked_until_ms, updated_at) VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(credential_id, provider_key, block_scope)"
            " DO UPDATE SET blocked_until_ms = excluded.blocked_until_ms, "
            "updated_at = excluded.updated_at",
            (credential_id, provider_key, block_scope, until, self._now_ms()),
        )
        self._conn.commit()
        self._publish_account_file()

    def is_blocked(self, credential_id: int, provider: str) -> bool:
        # Read-only stores answer too: the hub's no-network login probe
        # (``radient_oauth_login_usable_since``) must see the same block the
        # resolver's selection skips, from a store that writes nothing.
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return False
        credential = self.get_credential(credential_id)
        provider = self._storage_id(provider)
        provider_key = f"{provider}:{credential.credential_type if credential else 'api_key'}"
        row = conn.execute(
            "SELECT blocked_until_ms FROM auth_credential_blocks"
            " WHERE credential_id = ? AND provider_key = ? AND block_scope = ''",
            (credential_id, provider_key),
        ).fetchone()
        return bool(row and row[0] > self._now_ms())

    def is_blocked_for_model(self, credential_id: int, provider: str, model_id: str) -> bool:
        """Whether ``credential_id`` is out of rotation for ``model_id``.

        The read side of a scoped quota block mirrors the rule the usage
        layer gates caps by: a tier row applies to a model when its slug
        appears in the model id (``fable`` in ``claude-fable-5``, ``grok-4``
        in ``grok-4.6``). A block is therefore visible to exactly the models
        whose cap wrote it, on ANY provider, without the two sides having to
        agree on a family parser — the write stores the usage tier slug, the
        read asks "does that slug gate this model". Account-wide blocks stop
        everything as before; a model no scoped slug matches still sees the
        account (the under-block direction, which heals on the next probe).
        """
        if self.is_blocked(credential_id, provider):
            return True
        lowered = (model_id or "").lower()
        if not lowered:
            return False
        credential = self.get_credential(credential_id)
        provider = self._storage_id(provider)
        provider_key = f"{provider}:{credential.credential_type if credential else 'api_key'}"
        rows = self._conn.execute(
            "SELECT block_scope, blocked_until_ms FROM auth_credential_blocks"
            " WHERE credential_id = ? AND provider_key = ? AND block_scope != ''",
            (credential_id, provider_key),
        ).fetchall()
        now = self._now_ms()
        return any(until > now and block_scope_gates(scope, lowered) for scope, until in rows)

    def blocked_remaining_ms(self, credential_id: int, provider: str, model_id: str) -> int:
        """The ms until ``credential_id`` could serve ``model_id`` again, or ``0``.

        THE SAME PREDICATE :meth:`is_blocked_for_model` ANSWERS AS A BOOL, read as a
        remainder: a live account-wide block gates every model; a scoped block gates
        exactly the models whose id contains its slug; an expired row gates nothing.
        It exists for the broker's ``quota_blocked`` refusal — a remote borrower must
        wait the REAL remainder of a cap it cannot see, and answering "rate-limited"
        without saying for how long invites a retry the block will refuse.
        """
        credential = self.get_credential(credential_id)
        provider = self._storage_id(provider)
        provider_key = f"{provider}:{credential.credential_type if credential else 'api_key'}"
        lowered = (model_id or "").lower()
        rows = self._conn.execute(
            "SELECT block_scope, blocked_until_ms FROM auth_credential_blocks"
            " WHERE credential_id = ? AND provider_key = ?",
            (credential_id, provider_key),
        ).fetchall()
        now = self._now_ms()
        remaining = 0
        for scope, until in rows:
            if until <= now:
                continue
            if scope == "" or (lowered and scope.removeprefix("model:") in lowered):
                # ``max``, not the earliest: each live block is an independent gate,
                # and one of them stays closed for the whole of its own window.
                remaining = max(remaining, int(until) - now)
        return remaining

    def clear_blocks_for_model(self, credential_id: int, provider: str, model_id: str) -> None:
        """Drop the account-wide block and every scoped block gating ``model_id``.

        The recovery-probe counterpart of :meth:`is_blocked_for_model`: a
        fresh verdict that proves the model serviceable supersedes exactly
        the blocks that could have hidden it, and leaves other families'
        scoped blocks standing (a probe that proves opus serviceable says
        nothing about a Fable weekly that is still spent).
        """
        credential = self.get_credential(credential_id)
        provider = self._storage_id(provider)
        provider_key = f"{provider}:{credential.credential_type if credential else 'api_key'}"
        lowered = (model_id or "").lower()
        self._conn.execute(
            "DELETE FROM auth_credential_blocks"
            " WHERE credential_id = ? AND provider_key = ?"
            " AND (block_scope = '' OR (? != '' AND block_scope != ''"
            " AND instr(?, substr(block_scope, 7)) > 0))",
            (credential_id, provider_key, lowered, lowered),
        )
        self._conn.commit()
        self._publish_account_file()

    def _delete_blocks(self, credential_id: int) -> None:
        """Commit the removal of every block row of one credential; publishes nothing."""
        self._conn.execute(
            "DELETE FROM auth_credential_blocks WHERE credential_id = ?", (credential_id,)
        )
        self._conn.commit()

    def clear_blocks(self, credential_id: int) -> None:
        self._delete_blocks(credential_id)
        self._publish_account_file()

    def clear_block(self, credential_id: int, provider: str, block_scope: str = "") -> None:
        """Drop the primary block for ONE credential, leaving other scopes alone.

        ``clear_blocks`` wipes every block the credential carries; usage-aware
        fallback only ever wants to rescind the quota backoff it placed itself,
        and must not disturb a block another mechanism (e.g. an auth failure on
        a different scope) recorded against the same row.
        """
        credential = self.get_credential(credential_id)
        provider = self._storage_id(provider)
        provider_key = f"{provider}:{credential.credential_type if credential else 'api_key'}"
        self._conn.execute(
            "DELETE FROM auth_credential_blocks"
            " WHERE credential_id = ? AND provider_key = ? AND block_scope = ?",
            (credential_id, provider_key, block_scope),
        )
        self._conn.commit()
        self._publish_account_file()

    # -- OAuth refresh -----------------------------------------------------------

    def _refresh_fn(self, provider: str) -> RefreshFn | None:
        """The refresh callable for rows stored under ``provider``.

        Rows live under the STORAGE id, so the definition that owns the refresh
        is frequently not the one named by that id: a row under ``xai`` may have
        been written by ``xai-oauth``'s login, and only the flavour carries a
        ``refresh_token``. Hence the reverse scan — base definition first (a
        provider that refreshes its own rows), then the flavour that aliases
        onto it.
        """
        if provider == "google-ai-ultra":
            from functools import partial

            from local_operator.providers.oauth.google_ai_ultra import (
                refresh_google_ai_ultra,
            )

            return partial(refresh_google_ai_ultra, base=self._config_dir or self._db_path.parent)
        if provider in ("plugin:google-workspace", "plugin:microsoft-365"):
            from functools import partial

            from local_operator.plugins.oauth import refresh_plugin_oauth_credential

            return partial(
                refresh_plugin_oauth_credential,
                provider=provider,
                config_root=self._config_dir or self._db_path.parent,
            )
        definition = get_provider_definition(provider)
        if definition is not None and definition.refresh_token is not None:
            return definition.refresh_token
        # Rows stored under an alias (xai-oauth ⇒ xai): find the origin def.
        from local_operator.providers.registry import PROVIDER_REGISTRY

        for other in PROVIDER_REGISTRY:
            if other.store_credentials_as == provider and other.refresh_token is not None:
                return other.refresh_token
        return None

    def _refresh_lock_for(self, credential_id: int) -> asyncio.Lock:
        lock = self._refresh_locks.get(credential_id)
        if lock is None:
            lock = asyncio.Lock()
            self._refresh_locks[credential_id] = lock
        return lock

    def _try_refresh_lease(self, credential_id: int) -> bool:
        """Take the cross-process refresh lease if it is free (or expired).

        Copied from :meth:`UsageCacheStore.try_lease`: one atomic upsert,
        judged by rowcount, because SELECT-then-INSERT is not atomic even
        inside ``with conn`` (sqlite3 defers BEGIN until the first write).
        True means THIS process POSTs. False means a peer already owns the
        refresh; the caller re-reads the row instead of joining the fan-out.
        A coordination failure returns True — efficiency depends on the lease,
        correctness of a single refresher does not.
        """
        now = self._now_ms()
        expires = now + AUTH_REFRESH_LEASE_MS
        try:
            cursor = self._conn.execute(
                """
                INSERT INTO auth_credential_refresh_leases
                    (credential_id, holder, expires_at_ms)
                VALUES (?, ?, ?)
                ON CONFLICT(credential_id) DO UPDATE SET
                  holder = excluded.holder,
                  expires_at_ms = excluded.expires_at_ms
                WHERE auth_credential_refresh_leases.expires_at_ms <= ?
                """,
                (credential_id, self._refresh_holder, expires, now),
            )
            self._conn.commit()
            return cursor.rowcount > 0
        except sqlite3.Error:
            logger.debug("auth refresh lease failed", exc_info=True)
            return True

    def _release_refresh_lease(self, credential_id: int) -> None:
        """Free the lease if this process holds it (a refresh finished)."""
        try:
            self._conn.execute(
                "DELETE FROM auth_credential_refresh_leases "
                "WHERE credential_id = ? AND holder = ?",
                (credential_id, self._refresh_holder),
            )
            self._conn.commit()
        except sqlite3.Error:
            logger.debug("auth refresh lease release failed", exc_info=True)

    def has_live_refresh_lease(self, credential_id: int) -> bool:
        """Whether any process currently holds an unexpired refresh lease for ``credential_id``."""
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return False
        try:
            row = conn.execute(
                "SELECT expires_at_ms FROM auth_credential_refresh_leases WHERE credential_id = ?",
                (credential_id,),
            ).fetchone()
            return row is not None and int(row[0]) > self._now_ms()
        except sqlite3.Error:
            return False

    # -- durability markers for the refresh path --------------------------------
    #
    # Two pieces of state that must outlive the process that learned them, and
    # that therefore live in the row payload rather than in memory:
    #
    # * :data:`REFRESH_SEND_UNCONFIRMED_KEY` — a token was presented by an
    #   exchange whose outcome never arrived, so it may already be spent and must
    #   not be presented again until it expires;
    # * :data:`GRANT_DEAD_AT_KEY` — the IdP refused the grant for good, so every
    #   surface must say so until the user signs in again.
    #
    # Both are read-modify-written through :meth:`_update_payload` so neither can
    # invent its own staleness rule, and both are cleared the same way: by an
    # interactive login (``upsert_credential``), which replaces the payload.

    @staticmethod
    def _presented_refresh_token(creds: dict[str, Any]) -> str | None:
        """The refresh token a provider's refresh fn would present for ``creds``.

        Read with the same ``refresh``/``refresh_token`` fallback the provider
        refreshes use (``providers/oauth/radient.py`` and its siblings), so the
        digest a marker records is the digest of the token that would actually
        go on the wire. The fallback is why this is a helper rather than a bare
        ``.get("refresh")`` at each of the three call sites.
        """
        token = creds.get("refresh") or creds.get("refresh_token")
        return str(token) if token else None

    @staticmethod
    def _holds_live_bearer(creds: dict[str, Any], *, now_ms: int) -> bool:
        """Whether ``creds`` holds an access token still inside its lifetime.

        ``expires`` is written at MINT time with the provider's own skew already
        subtracted (``EXPIRY_SKEW_MS`` in ``providers/oauth/radient.py`` and
        siblings), so ``expires <= now`` is a token the provider itself treats as
        dead and no second skew belongs here. A payload with no ``expires`` is a
        static token that never expires — the Z.AI coding-plan shape — and is
        live by definition.
        """
        if not creds.get("access"):
            return False
        expires = creds.get("expires")
        if expires is None:
            return True
        try:
            return int(expires) > now_ms
        except (TypeError, ValueError):
            return False

    def _update_payload(
        self,
        credential_id: int,
        mutate: Callable[[dict[str, Any]], bool],
        *,
        moves_write_stamp: bool = False,
        best_effort: bool = True,
    ) -> bool:
        """Read-modify-write one row's payload under ``mutate``.

        The single write primitive for both durability markers. It re-reads the
        row INSIDE the call because each marker is computed from state a peer may
        have changed since the caller last looked, and every caller writes only
        while its own precondition still holds — the same check-then-write
        convention the refresh path's cross-process guard already uses, rather
        than a second one. ``mutate`` returns whether the row still wants the
        write at all.

        ``moves_write_stamp`` is why this is not simply an UPDATE: a SEND marker
        write must NOT move ``auth_credentials.updated_at``, and two memos in this
        codebase are keyed on that stamp with that premise written down —
        ``tunnels/report.py`` :func:`_verdict_key` and
        ``server/routes/desktop_radient._diagnosis_key``, both of which say "a
        FAILED refresh writes nothing, which is what lets a verdict hold across
        the very failures it describes". Arming and clearing a send marker is a
        failed refresh writing something, so bumping the stamp here would
        invalidation-memoise the verdict those caches exist to stop re-earning:
        one extra token-endpoint POST per poll, for a verdict the store had
        already computed. The MCP sibling documents the identical trap from the
        other side (``mcp/manager._grant_marker``: keying on ``updated_at`` "would
        make this session retry on its OWN writes, every tick, forever").
        A tombstone DOES pass ``True``: a grant the IdP has refused for good is a
        change to the credential, and a memo still holding the pre-refusal verdict
        would be holding a fact the row no longer supports. A login or a landed
        rotation moves the stamp through their own writes, as they always did.

        Returns whether the write happened. A row that is GONE (a racing logout)
        is ``False`` and never a re-created row: an explicitly removed credential
        stays removed. Best-effort on a sqlite error while WRITING (the UPDATE,
        the commit), like every other marker write here — losing a marker
        restores the pre-marker behaviour rather than failing the request that
        triggered it. Taking the reservation is best-effort ONLY for verified
        lock contention (``SQLITE_BUSY``/``SQLITE_LOCKED``, see
        :func:`_is_lock_contention`): ``BEGIN IMMEDIATE`` can itself read the
        database header and schema, so a disk I/O or corruption error there is a
        failed READ in disguise and propagates. A sqlite error while READING the
        row propagates too, as it always did: "could not read" is not "no
        marker", and a refresh caller that treated it as one would present a
        token whose send marker it never saw. Every propagated error first rolls
        back a transaction this call opened, with the rollback's own failure
        suppressed so the ORIGINAL error is the one the caller sees.

        ``best_effort=False`` is for a write that must NOT be lost quietly: the
        post-refresh persist in :meth:`_ensure_oauth_fresh`, where the IdP has
        already consumed the presented refresh token, so a skipped write of a
        rotation strands the only live token in memory. There, reservation
        contention and write-phase sqlite errors propagate (after the release)
        exactly as that path's former bare UPDATE did, and a read-only store
        raises instead of reporting ``False``. ``False`` then means only what the
        caller's ``mutate`` decided, or a row that is gone.

        ONE READ-MODIFY-WRITE. The read, ``mutate`` and the write run under the
        connection's statement lock and, when no transaction is already open, a
        ``BEGIN IMMEDIATE`` reservation. Without them this was a lost update:
        the mesh renewal claim (``renewal._record_claim``, thread
        mesh-control-conn) read the lent row, the owner's ``owner_return``
        (thread mesh-slow_0) read it and committed an ADOPTION, then the claim
        committed its stale whole payload over it -- re-opening the
        ``awaiting_writeback_at`` wait the adoption had just closed, while its
        epoch guard had checked the stale read, not the row it overwrote. The
        lock closes that in-process; the reservation closes it against another
        process sharing the database. ``mutate`` must therefore stay a pure
        transform of ``data`` (the lock is reentrant, so a store read inside it
        still works, but a slow callback holds every other statement up).
        """
        if self._read_only:
            # A metadata-only store has no writable connection to reserve.
            if not best_effort:
                raise AuthStoreError("auth store is read-only; the credential cannot be written")
            return False
        conn = self._conn
        with conn.lock:
            # Transaction state is sampled BEFORE BEGIN, not inferred from BEGIN
            # having returned: the wrapped `execute` can open the transaction and
            # still raise afterwards (draining the cursor, reading its
            # attributes), and a flag set only on return would then skip the
            # rollback and leave the reservation held on this shared connection.
            owned = not conn.in_transaction

            def release() -> None:
                if owned and conn.in_transaction:
                    conn.rollback()

            def release_before_raise() -> None:
                # On the way out with an error already in flight, a rollback that
                # fails too must not replace it: the caller needs the error that
                # explains the failure, not a secondary one from the cleanup.
                with suppress(sqlite3.Error):
                    release()

            try:
                if owned:
                    conn.execute("BEGIN IMMEDIATE")
                # else: a caller's transaction is already open; read and write
                # inside it and let our commit below land it, exactly as the
                # pre-reservation code committed within the caller's transaction.
            except sqlite3.Error as exc:
                if not best_effort or not _is_lock_contention(exc):
                    # Not contention: BEGIN IMMEDIATE failed reading the database
                    # itself (I/O, corruption, misuse). That is "could not read",
                    # which the READ phase below already refuses to downgrade. Or a
                    # `best_effort=False` write, whose contention must surface too.
                    release_before_raise()
                    raise
                # Another writer holds the reservation: a write-side failure,
                # best-effort like the UPDATE below.
                release()
                logger.debug("auth payload marker reservation busy", exc_info=True)
                return False
            except BaseException:
                release_before_raise()
                raise
            try:
                # READ phase. A sqlite error here propagates (after cleanup) as it
                # did before the reservation existed: a caller such as the refresh
                # path must not proceed as though the marker were absent when the
                # row simply could not be read.
                row = self.get_credential(credential_id)
                if row is None or not isinstance(row.data, dict):
                    release()
                    return False
                data = dict(row.data)
                if not mutate(data):
                    release()
                    return False
            except BaseException:
                # A raising read or `mutate` must not leave the reservation held:
                # the next statement on this shared connection would run inside it.
                release_before_raise()
                raise
            try:
                # WRITE phase: best-effort on a sqlite error (see docstring).
                if moves_write_stamp:
                    conn.execute(
                        "UPDATE auth_credentials SET data = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(data), self._now_ms(), credential_id),
                    )
                else:
                    conn.execute(
                        "UPDATE auth_credentials SET data = ? WHERE id = ?",
                        (json.dumps(data), credential_id),
                    )
                conn.commit()
            except sqlite3.Error:
                if not best_effort:
                    release_before_raise()
                    raise
                release()
                logger.debug("auth payload marker write failed", exc_info=True)
                return False
            except BaseException:
                release_before_raise()
                raise
        return True

    def update_credential_payload(
        self,
        credential_id: int,
        mutate: Callable[[dict[str, Any]], bool],
        *,
        moves_write_stamp: bool = True,
    ) -> bool:
        """Atomically read-modify-write one credential row's JSON payload.

        Used by plugin account metadata mutations (rename label, toggle default)
        so edits serialize cleanly against concurrent OAuth refreshes without
        clearing durability markers or overwriting rotated tokens.
        """
        return self._update_payload(
            credential_id,
            mutate,
            moves_write_stamp=moves_write_stamp,
            best_effort=False,
        )

    def _arm_send_marker(
        self, credential_id: int, presented_refresh_token: str, shape: str = SEND_SHAPE_UNKNOWN
    ) -> dict[str, Any] | None:
        """Arm the write-ahead marker for a token an exchange is about to present.

        Called while the refresh lock AND the cross-process lease are held, and
        BEFORE the POST: that ordering is the whole point. A process that dies
        between the write and the response takes all in-memory knowledge with it,
        and the next boot would present a token the IdP may already have spent —
        the reuse-detection POST that revokes the family. The marker is the only
        channel that survives that death.

        ``shape`` starts at :data:`SEND_SHAPE_UNKNOWN` — the state a process that
        dies mid-request leaves behind, and the only one there is no way to
        narrow. The exception arms update it to :data:`SEND_SHAPE_ANSWERED`, whose
        bound is much shorter (see :func:`_send_marker_is_live`), and a failure
        proven to be pre-send clears the marker instead of re-arming it.

        RETURNS THE MARKER IT WROTE, and ``None`` when the write failed — that
        return value is the OWNERSHIP TOKEN for everything the exchange does to
        the marker afterwards, not a convenience. A marker is a claim about a
        token ANOTHER PROCESS may still be exchanging: ours can outlive its own
        TTL (a suspended laptop ages the wall clock the marker is stamped on while
        the exchange's own cap runs on asyncio's loop clock, which cannot fire
        while the loop is not running), and the peer that takes the resulting
        expired lease arms a marker of its own for the SAME token. Rewriting that
        peer's marker from here — which the first version of this method permitted
        by checking only that a dict was present — re-bounds an outcome that is
        still unknown from one exchange window to one block window, and a block
        window later the store presents a token the peer's exchange may already
        have spent. That is review round
        2's M1, and the reuse-detection POST this whole change exists to prevent.
        ``holder`` is the same ``pid:uuid`` the lease rows carry, compared the same
        way :meth:`_release_refresh_lease` compares it, so "this marker is mine"
        has one definition in this module rather than two.

        Best-effort: a store failure must not stop the POST, and an exchange that
        could not arm anything simply owns nothing to re-bound or clear.
        """
        marker = {
            "digest": _refresh_token_digest(presented_refresh_token),
            "at": self._now_ms(),
            "shape": shape,
            "holder": self._refresh_holder,
        }

        def write(data: dict[str, Any]) -> bool:
            data[REFRESH_SEND_UNCONFIRMED_KEY] = marker
            return True

        return marker if self._update_payload(credential_id, write) else None

    def _rebound_send_marker(
        self, credential_id: int, armed: dict[str, Any] | None, shape: str
    ) -> bool:
        """Re-bound a marker to ``shape`` after its exchange answered — OURS only.

        The arm happens before the POST, so the marker is always born
        :data:`SEND_SHAPE_UNKNOWN`. The exchange's own failure then says more than
        the arm could: an answer arrived (:data:`SEND_SHAPE_ANSWERED`, a much
        shorter bound) or the request provably never went out (handled by the
        caller, which clears it).

        ``armed`` is what :meth:`_arm_send_marker` returned, and the write happens
        only while the row's marker is STILL THAT EXACT MARKER. A marker a peer has
        armed since — the handoff review round 2 reproduced — is left untouched,
        because re-bounding it would truncate the peer's bound for a token this
        exchange is no longer the one unsure about. An exchange that never armed
        anything (``None``) writes nothing.

        Returns whether the marker was re-bound.
        """
        if armed is None:
            return False
        owner = _send_marker_owner(armed)
        if owner is None:
            return False

        def rebind(data: dict[str, Any]) -> bool:
            if _send_marker_owner(data.get(REFRESH_SEND_UNCONFIRMED_KEY)) != owner:
                return False
            data[REFRESH_SEND_UNCONFIRMED_KEY] = {**armed, "shape": shape}
            return True

        return self._update_payload(credential_id, rebind)

    def _clear_send_marker(self, credential_id: int, armed: dict[str, Any] | None) -> bool:
        """Resolve the send marker THIS exchange armed: a definitive answer landed.

        Called for a 2xx whose rotation was persisted, for an ``invalid_grant``
        refusal, and for a failure PROVEN to have happened before the request
        reached the wire (:func:`_refresh_request_never_sent` — nothing was
        presented, so there is nothing to be unsure about). ``armed`` is what
        :meth:`_arm_send_marker` returned, and the marker is removed only while it
        is STILL THAT MARKER: a peer that took the expired lease mid-exchange owns
        the row's marker now, and this exchange resolving its own send says nothing
        about the peer's (review round 2's M1 carries both halves).

        Deliberately NOT called for the two remaining shapes, which is the whole
        point of the marker:

        * the request was written and no answer arrived — the state the marker
          describes, kept for the full :data:`UNCONFIRMED_SEND_TTL_S`;
        * an answer that proves nothing about our token, such as a ``5xx`` or a
          ``429``. A provider that commits a rotation and THEN fails the response
          leaves the row holding a spent token, so clearing the marker there
          would let the next attempt re-present it: the reuse-detection POST that
          revokes the whole family. That shape is re-BOUND instead
          (:data:`SEND_SHAPE_ANSWERED`), which keeps the token un-presented while
          the failure is fresh and lets the account heal on the window the
          cascade already refuses it for, rather than for the in-doubt shape's
          whole window.

        Returns whether the marker was removed.
        """
        if armed is None:
            return False
        owner = _send_marker_owner(armed)
        if owner is None:
            return False

        def drop(data: dict[str, Any]) -> bool:
            if _send_marker_owner(data.get(REFRESH_SEND_UNCONFIRMED_KEY)) != owner:
                return False
            data.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
            return True

        return self._update_payload(credential_id, drop)

    def _drop_dead_send_marker(self, credential_id: int, target: str | None) -> bool:
        """Remove a marker that can no longer be believed, WHOEVER armed it.

        The ownership condition :meth:`_rebound_send_marker` and
        :meth:`_clear_send_marker` enforce exists so one exchange cannot rewrite
        another's LIVE marker. This is the other side of it: a marker that has
        already stopped meaning anything — expired, or about a token the row no
        longer holds — is inert, so removing it changes no answer for any process,
        and not removing it means re-deciding the same dead marker on every later
        attempt. Re-checked under the write, because the row can move between the
        read that called it dead and the write.

        ``target`` is the token the caller asked about (the row's current one);
        ``None`` means the row holds no refresh token at all. Returns whether a
        marker was removed.
        """

        def drop(data: dict[str, Any]) -> bool:
            marker = data.get(REFRESH_SEND_UNCONFIRMED_KEY)
            if marker is None:
                return False
            if _send_marker_is_live(marker, target, now_ms=self._now_ms()):
                return False
            data.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
            return True

        return self._update_payload(credential_id, drop)

    def send_unconfirmed(self, credential_id: int, refresh_token: str | None = None) -> bool:
        """Whether a LIVE marker says ``refresh_token`` may already be spent.

        ``refresh_token`` defaults to the one stored, which is the question the
        refresh path asks before it POSTs. A marker that is stale — expired, or
        about a different token — is CLEARED on the way past rather than
        believed, because the answer already decided it is not this row's
        business; leaving it in place would re-evaluate (and re-clear) it on
        every later attempt. See :func:`_send_marker_is_live` for the rule, and
        :meth:`_drop_dead_send_marker` for why that one removal is safe for a
        marker this process did not arm.
        """
        row = self.get_credential(credential_id)
        if row is None or not isinstance(row.data, dict):
            return False
        data = self._unseal_if_plugin(row.provider, row.data)
        marker = data.get(REFRESH_SEND_UNCONFIRMED_KEY)
        if marker is None:
            return False
        target = refresh_token if refresh_token is not None else self._presented_refresh_token(data)
        if _send_marker_is_live(marker, target, now_ms=self._now_ms()):
            return True
        self._drop_dead_send_marker(credential_id, target)
        return False

    @staticmethod
    def _grant_dead_at(creds: dict[str, Any]) -> int | None:
        """The epoch-ms a dead-grant tombstone was written, or ``None``.

        Tolerant by design: an absent, non-numeric, boolean or non-positive value
        is NOT a tombstone. An unreadable marker must never suppress a refresh
        that might work, so "unknown" has to fall on the side that keeps trying.
        """
        expiry = creds.get("refresh_expires")
        if creds.get("dpop_secret_ref") and type(expiry) is int and expiry <= AuthStore._now_ms():
            return expiry
        marker = creds.get(GRANT_DEAD_AT_KEY)
        if isinstance(marker, bool) or not isinstance(marker, (int, float)):
            return None
        return int(marker) if marker > 0 else None

    def grant_is_dead(self, credential_id: int) -> bool:
        """Whether this row carries the IdP's own refusal as a persisted verdict.

        The read half of :data:`GRANT_DEAD_AT_KEY`, for surfaces that must state
        the verdict WITHOUT attempting a refresh: a dead grant is a fact about
        the account, and re-earning it with a POST is both a wasted round trip
        and a second chance to present a revoked family's token.
        """
        row = self.get_credential(credential_id)
        return (
            row is not None
            and isinstance(row.data, dict)
            and self._grant_dead_at(row.data) is not None
        )

    def refresh_configuration_error(self, credential_id: int) -> str | None:
        """Why this row's last refresh was refused locally as misconfigured, if it was.

        Set only when a provider refused BEFORE sending because its own
        configuration cannot work (a ``ConfigurationError`` under
        ``RefreshNotSentError``), cleared by the next attempt that gets further.
        The failover walk reads it so a missing client secret is reported as
        what it is, not as a resting quota.
        """
        return self._refresh_config_refusals.get(credential_id)

    def grant_dead_reason(self, credential_id: int) -> str | None:
        """The recorded cause of a dead grant, or ``None`` (alive, or no cause known).

        Read-only, like :meth:`grant_is_dead`, so ``login-status`` and the
        fallback notice can say "your Workspace requires a fresh sign-in" rather
        than a bare "expired" without presenting the token again.
        """
        row = self.get_credential(credential_id)
        if row is None or not isinstance(row.data, dict):
            return None
        if self._grant_dead_at(row.data) is None:
            return None
        reason = row.data.get(GRANT_DEAD_REASON_KEY)
        return reason if isinstance(reason, str) and reason else None

    def grant_dead_org_name(self, credential_id: int) -> str | None:
        """Sanitized org name recorded alongside :data:`GRANT_DEAD_REASON_KEY`, or ``None``.

        Read-only and gated on the tombstone, like :meth:`grant_dead_reason`:
        if the grant is alive, any stale org-name metadata is ignored.
        """
        row = self.get_credential(credential_id)
        if row is None or not isinstance(row.data, dict):
            return None
        if self._grant_dead_at(row.data) is None:
            return None
        from local_operator.providers.oauth.callback_server import sanitize_org_name

        return sanitize_org_name(row.data.get(GRANT_DEAD_ORG_NAME_KEY))

    def _mark_grant_dead(
        self,
        credential_id: int,
        *,
        rejected_refresh_token: str | None,
        reason: str | None = None,
        org_name: str | None = None,
    ) -> bool:
        """Record that this row's refresh token was refused by the IdP for good.

        The tombstone is the OUTCOME of a refusal the caller has already
        classified (an ``invalid_grant`` this store turned into
        :class:`CredentialInvalidError`); it is never the classification itself,
        so the store cannot invent a dead grant out of a transient 5xx.

        ``rejected_refresh_token`` makes the freshness re-read a
        compare-and-skip, and it exists because this is a whole-payload
        read-modify-write: a sibling that persisted a fresh rotation between the
        caller's guard and this write would otherwise have a LIVE token marked
        dead (or erased by a pre-rotation snapshot) and stay suppressed until an
        interactive login. The caller holds the refresh lock and the lease, so
        the remaining gap is against writers that deliberately do not take them —
        an interactive login — which is why the compare is here as well as there.
        A row that no longer holds the token the IdP rejected is left alone.

        Returns whether the tombstone was written.
        """

        def write(data: dict[str, Any]) -> bool:
            if rejected_refresh_token is not None:
                from local_operator.plugins.token_seal import (
                    REF_FIELD,
                    unseal_plugin_tokens,
                )

                stored_view = (
                    unseal_plugin_tokens(data, self._plugin_base()) if REF_FIELD in data else data
                )
                stored = self._presented_refresh_token(stored_view)
                if stored != rejected_refresh_token:
                    logger.warning(
                        "dead-grant marker for %s was NOT written: the row now holds a "
                        "different refresh token (a peer rotated it, or the user signed in "
                        "again), so the refusal this marker records is about a superseded "
                        "token",
                        credential_id,
                    )
                    return False
            record = data.get(REFRESH_DELEGATE_KEY)
            if isinstance(record, dict) and record.get("state") == "lent":
                # A LENT login (renewal.LENT_STATE): the node may hold a newer pair of
                # this family, so the refusal is not yet a verdict. Wait for its
                # write-back instead of tombstoning (§B.4); the read gate below
                # refuses to present the rejected token again meanwhile.
                data[AWAITING_WRITEBACK_KEY] = self._now_ms()
                data.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
                return True
            data[GRANT_DEAD_AT_KEY] = self._now_ms()
            if reason:
                data[GRANT_DEAD_REASON_KEY] = reason
            else:
                data.pop(GRANT_DEAD_REASON_KEY, None)
            # Lazy import: callback_server pulls in OAuth/HTTP deps.
            from local_operator.providers.oauth.callback_server import sanitize_org_name

            clean_org = sanitize_org_name(org_name) if reason else None
            if clean_org:
                data[GRANT_DEAD_ORG_NAME_KEY] = clean_org
            else:
                data.pop(GRANT_DEAD_ORG_NAME_KEY, None)
            # The refusal IS the definitive answer to the send marker: the IdP
            # told us what happened to the presented token, so there is nothing
            # left for the marker to protect. This pop is deliberately NOT
            # ownership-gated like the rebind/clear pair: the row is going DEAD,
            # a dead row is never refreshed again, and the guard above has already
            # established the marker can only be about the token just refused — so
            # removing it costs a peer nothing it was still protecting.
            data.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
            return True

        return self._update_payload(credential_id, write, moves_write_stamp=True)

    # -- the refresh delegation record (mesh-refresh-delegation.md §3.2) -----

    @staticmethod
    def _delegated(creds: dict[str, Any], *, now_ms: int) -> dict[str, Any] | None:
        """The LIVE delegation record on this row, or ``None``.

        Tolerant on the same side as :meth:`_grant_dead_at` but with the opposite
        conclusion, because the two markers are opposites: an unreadable
        tombstone must not suppress a working refresh, while an unreadable
        DELEGATION record must not be read as "no delegation" and re-open a POST
        that a signature closed. So anything present but malformed counts as
        live-until-``not_after``-or-forever, and only a genuinely absent record,
        a non-active state, or a passed ``not_after`` answers ``None``.

        ``not_after`` folds to ``expired`` here rather than being rewritten on
        disk: the fold is a pure read (§3.2's "asks-store discipline"), so a
        crashed delegation cannot wedge the login past its own ceiling and no
        writer has to run for the state to be correct.
        """
        record = creds.get(REFRESH_DELEGATE_KEY)
        if record is None:
            return None
        if not isinstance(record, dict):
            # Presence without a readable record is STILL a delegation: returning
            # None here would let a corrupt write authorise the POST the record
            # exists to prevent.
            return {"device": "", "state": "active", "not_after": 0.0}
        # BOTH LIVE STATES BLOCK THE POST. ``recalled`` is the handback's middle
        # step (§3.3 Rule A, message 2): the owner has written the transition and
        # STILL MUST NOT POST, because the family is on the node until the last
        # frame arrives. Treating only ``active`` as blocking would re-open the POST
        # exactly in the window where the document is moving between machines.
        state = record.get("state")
        if isinstance(state, str) and state not in _REFRESH_DELEGATION_LIVE_STATES:
            return None
        not_after = record.get("not_after")
        if isinstance(not_after, bool) or not isinstance(not_after, (int, float)):
            # An unreadable ceiling is unbounded, not absent — see above. The
            # delegation ends by handback, revoke, or an operator clearing the row.
            return dict(record)
        if int(not_after * 1000.0) <= now_ms:
            return None
        return dict(record)

    def delegated_credential_ids(self) -> list[int] | None:
        """Rows whose provenance says a DELEGATION wrote them, or ``None`` if unknown.

        THE PREDICATE R1-2 NEEDS. A delegation's material is a normal-looking row,
        so the only way to know this device may hold one — when the delegation
        document itself is gone — is the provenance this build stamped on it.
        ``None`` means "this store could not answer", and the installers treat that
        as "install the fence": a fence that refuses costs a refresh, an absent
        fence costs a reused rotating token.

        ``grant_id`` is the discriminator, deliberately: a sync COPY also carries
        ``mesh_origin`` (owner + key) and has its own refresh material, so keying on
        ``mesh_origin`` alone would fence ordinary copies and break them.
        """
        conn = self._ro_conn if self._read_only else self._conn
        if conn is None:
            return None
        try:
            rows = conn.execute(
                "SELECT id FROM auth_credentials "
                "WHERE json_extract(data, '$.mesh_origin.grant_id') IS NOT NULL"
            ).fetchall()
        except sqlite3.Error:
            logger.debug("delegated-row query failed", exc_info=True)
            return None
        return [int(row[0]) for row in rows]

    @staticmethod
    def _ended_delegation(creds: dict[str, Any], *, now_ms: int) -> dict[str, Any] | None:
        """A delegation record that has RUN OUT, or ``None``.

        THE OTHER HALF OF :meth:`_delegated`, and the half that was missing.
        ``_delegated`` answers ``None`` once ``not_after`` passes, which correctly
        ends the *block* — but reading that as "no delegation ever existed" is what
        let the owner present the copy it froze at mint, on a family a node may
        already have rotated. That POST is the reuse-detection exchange §1.1
        records as measured twice in this tree.

        So an ended record is a FACT about the family, not an absence: the caller
        turns it into the family-moved marker and an interactive re-login, which is
        the cost §0 of the design states up front ("if the node is destroyed
        mid-delegation, the recovery is an interactive re-login, not an automatic
        one"). A record in a TERMINAL state (``failed``/``returned``/``refused``)
        is not "ended" — those states are written by paths that already decided
        what happens next, and the handback's own transition is ``returned``.
        """
        record = creds.get(REFRESH_DELEGATE_KEY)
        if not isinstance(record, dict):
            return None
        state = record.get("state")
        if isinstance(state, str) and state not in _REFRESH_DELEGATION_LIVE_STATES:
            return None
        not_after = record.get("not_after")
        if isinstance(not_after, bool) or not isinstance(not_after, (int, float)):
            # No readable ceiling: `_delegated` treats that as unbounded, so it is
            # still live and never "ended" here either.
            return None
        if int(not_after * 1000.0) <= now_ms:
            return dict(record)
        return None

    @staticmethod
    def _family_moved_at(creds: dict[str, Any]) -> int | None:
        """The epoch-ms a family-moved marker was written, or ``None``.

        Read exactly like :meth:`_grant_dead_at` because it is the same kind of
        statement — a terminal verdict about this row's family — and surfaces
        distinguish the two by the KEY, which is the whole reason it has its own
        name.
        """
        marker = creds.get(REFRESH_FAMILY_MOVED_KEY)
        if isinstance(marker, bool) or not isinstance(marker, (int, float)):
            return None
        return int(marker) if marker > 0 else None

    def _end_delegation(self, creds: dict[str, Any], credential_id: int) -> dict[str, Any] | None:
        """Fold an ended delegation to the family-moved marker, and return the record.

        The write is best-effort: if it fails, or a peer wins the race, the marker
        may already be there — and the CALLER still refuses, because the refusal is
        what protects the token. The row read below is the authority, never this
        process's copy of it.
        """
        ended = self._ended_delegation(creds, now_ms=self._now_ms())
        if ended is None:
            return None
        if self._family_moved_at(creds) is None:
            try:
                self.mark_family_moved(credential_id)
            except Exception:  # noqa: BLE001 — the refusal below is the protection
                logger.debug(
                    "family-moved marker for %s could not be written; the refusal stands",
                    credential_id,
                    exc_info=True,
                )
        return ended

    def refresh_delegate_record(self, credential_id: int) -> dict[str, Any] | None:
        """The delegation record in ANY state, for the handback's own protocol.

        ``refresh_delegate_for`` answers only a LIVE record (that is what a surface
        wants to show). The handback needs the record after it has been folded to
        ``recalled`` — refusing to find it there would make message 3 unanswerable
        and strand the family on the node, which is the failure §3.3 exists to
        avoid.
        """
        row = self.get_credential(credential_id)
        if row is None or not isinstance(row.data, dict):
            return None
        record = row.data.get(REFRESH_DELEGATE_KEY)
        return dict(record) if isinstance(record, dict) else None

    def refresh_delegate_for(self, credential_id: int) -> dict[str, Any] | None:
        """The live delegation record for one row, for the owner's own surfaces."""
        row = self.get_credential(credential_id)
        if row is None or not isinstance(row.data, dict):
            return None
        return self._delegated(row.data, now_ms=self._now_ms())

    def set_refresh_delegate(self, credential_id: int, record: dict[str, Any]) -> bool:
        """Write the delegation record onto this row. The owner's mint's last step.

        Under the same read-modify-write primitive the durability markers use, so
        a concurrent rotation cannot be clobbered by a stale snapshot — and so the
        record and the token it freezes are written by ONE code path.
        """

        def write(data: dict[str, Any]) -> bool:
            data[REFRESH_DELEGATE_KEY] = dict(record)
            return True

        return self._update_payload(credential_id, write, moves_write_stamp=True)

    def clear_refresh_delegate(self, credential_id: int) -> bool:
        """Remove the delegation record (handback adopted, or revoked)."""

        def write(data: dict[str, Any]) -> bool:
            data.pop(REFRESH_DELEGATE_KEY, None)
            return True

        return self._update_payload(credential_id, write, moves_write_stamp=True)

    def mark_family_moved(self, credential_id: int) -> bool:
        """Record that this login's family moved outside this device (§3.5).

        Tombstone semantics with its own key: nothing refreshes it again, and the
        surface can say "sign in here to take it back" rather than "the provider
        refused it", which are different causes with the same remedy.
        """

        def write(data: dict[str, Any]) -> bool:
            data[REFRESH_FAMILY_MOVED_KEY] = self._now_ms()
            # The delegation is over by definition: the family it authorised is
            # gone from here, and leaving the record would keep this row refusing
            # to POST for a family that no longer exists.
            data.pop(REFRESH_DELEGATE_KEY, None)
            return True

        return self._update_payload(credential_id, write, moves_write_stamp=True)

    def wipe_delegated_material(self, credential_id: int) -> bool:
        """Remove a delegated row's rotating material and mark the family moved.

        §3.5's local half of the stop: the node must not keep a token it has been
        told is stale, and it must not retry. The row KEEPS its identity fields and
        its delegation provenance so a surface can still say which login this was —
        only the two secrets go, and the family-moved key is what makes the state
        visible without a live attempt to re-earn it.
        """

        def write(data: dict[str, Any]) -> bool:
            data.pop("refresh", None)
            data.pop("refresh_token", None)
            data.pop("access", None)
            data.pop(REFRESH_DELEGATE_KEY, None)
            data[REFRESH_FAMILY_MOVED_KEY] = self._now_ms()
            return True

        return self._update_payload(credential_id, write, moves_write_stamp=True)

    def adopt_refresh_handback(
        self,
        credential_id: int,
        *,
        refresh: Any,
        access: Any,
        expires: Any,
        incarnation: str = "",
    ) -> bool:
        """Adopt the family a delegated node hands back (§3.3 Rule A, message 3).

        Written through the same read-modify-write primitive as the markers, and
        compare-and-set on TWO things because a whole-payload write without them
        would be the way a handback overwrites a live login:

        * the **login incarnation** — a re-login on this device since the
          delegation was minted means the handed-back family is a different
          login's, so the material is NOT adopted (§3.3 Rule B's value, checked
          again at the write);
        * the **tombstone** — a family this device recorded as dead is never
          resurrected by material from a node, exactly as a refresh's rotation is
          never persisted after a tombstone.

        ``refresh``/``access``/``expires`` are each optional: a handback carries
        what the node last persisted, and a field the node could not report is
        left as it was rather than blanked.
        """

        def write(data: dict[str, Any]) -> bool:
            if incarnation and str(data.get("login_incarnation") or "") != incarnation:
                logger.warning(
                    "handback for %s was NOT adopted: the row's login incarnation moved "
                    "(a sign-in happened here), so the material belongs to another family",
                    credential_id,
                )
                return False
            if self._grant_dead_at(data) is not None:
                logger.warning(
                    "handback for %s was NOT adopted: this row's grant is tombstoned, and "
                    "material from a node must not resurrect it",
                    credential_id,
                )
                return False
            if refresh is not None:
                data["refresh"] = refresh
            if access is not None:
                data["access"] = access
            if expires is not None:
                data["expires"] = expires
            # The delegation is over the moment its material is back: the record
            # would otherwise keep this row refusing to POST for its own token.
            data.pop(REFRESH_DELEGATE_KEY, None)
            data.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
            return True

        return self._update_payload(credential_id, write, moves_write_stamp=True)

    def _served_while_contended(
        self, row: StoredCredential, now_data: dict[str, Any]
    ) -> dict[str, Any]:
        """What a caller may be served when it did NOT win the refresh lease.

        THE ANSWER IS THE STORED ROW, and getting this wrong is what the first
        revision of this change did (review round 1, R1, BLOCKER). It refused an
        expired bearer here with a bare :class:`AuthStoreError`, which reads as
        *this credential is bad* one call up: ``_resolve`` blocks the row for
        ``DEFAULT_BLOCK_MS`` in every process sharing the DB, and the stale-bearer
        return that the desktop proxy's bounded join is built on disappeared —
        two merged e2e tests went from 200 to 502 for the whole duration of a
        legitimately refreshing peer. A PEER'S REFRESH IS NOT A VERDICT ABOUT THE
        CREDENTIAL, so it must not be reported as one; the consumers that must not
        spend a due bearer already say so themselves, after waiting for the peer
        (``server/routes/desktop_radient.py``, ``_await_peer_refresh`` and
        ``_is_due``). PR #1340 put that refusal in the CONSUMER, which is where the
        information about whether a stale bearer is usable actually lives.

        What DOES belong here is the one state a return would leak: a grant the
        IdP has refused for good is served nothing, with the same
        :class:`CredentialInvalidError` the row produces with the lease free.

        The send marker is deliberately NOT consulted. A live marker in this
        branch means the PEER's exchange armed it moments ago and is on the wire —
        the mechanism working — so refusing on it would fail every request that
        races a healthy refresh. The marker is consulted where it protects
        something: in the leased branch, by the only writer, before a POST.
        """
        if self._grant_dead_at(now_data) is not None:
            raise CredentialInvalidError(
                f"OAuth grant for '{row.provider}' was refused by the identity provider; "
                f"run /login {row.provider} to sign in again"
            )
        return now_data

    @staticmethod
    def _needs_refresh(creds: dict[str, Any], *, force: bool = False) -> bool:
        if force:
            return True
        access = creds.get("access") or creds.get("access_secret_ref")
        if not access:
            return True
        expires = creds.get("expires")
        if expires is None:  # static token; never expires
            return False
        return int(expires) <= AuthStore._now_ms() + OAUTH_REFRESH_SKEW_MS

    async def _ensure_oauth_fresh(
        self,
        row: StoredCredential,
        *,
        force: bool = False,
        row_guard: Callable[[StoredCredential], None] | None = None,
    ) -> dict[str, Any]:
        """Return usable OAuth data for ``row``, refreshing single-flight.

        Raises :class:`AuthStoreError` when a refresh is required and fails;
        callers treat that row as unusable and rotate. A grant the IdP has
        declared permanently dead raises the :class:`CredentialInvalidError`
        subclass instead, so a caller that can act on the difference (tell the
        user to re-login rather than retry) is able to.

        Org fields are restored from the stored row AFTER the merge (PR-12):
        a refresh function that (mistakenly) returns org_id/org_name/
        authorized_at can never rewrite them — identity is fixed at login.
        """
        if row_guard is not None:
            row_guard(row)
        creds = self._unseal_if_plugin(row.provider, row.data)
        if row.provider == "meta-muse" and force:
            # The account bearer was discarded after mint. A failed static key
            # cannot be refreshed by silently onboarding (or charging) again.
            raise CredentialInvalidError("Muse Code key needs a new sign-in; run /login meta-muse.")
        # The IdP's own refusal, persisted on the row, is honoured BEFORE the
        # freshness check and therefore before any POST. The ordering matters: a
        # tombstoned grant is dead whether or not its access token has expired
        # yet, and a row that still looks fresh is exactly the state that used to
        # be reported as a healthy login. This is where the store CONSUMES a
        # terminal verdict; WHICH refusals are terminal is decided one layer down
        # (``oauth/callback_server.is_terminal_grant_response``, widened for
        # Radient's prose body by #1342) — the store records and honours the
        # verdict rather than re-deriving it.
        if self._grant_dead_at(creds) is not None:
            raise CredentialInvalidError(
                f"OAuth grant for '{row.provider}' was refused by the identity provider; "
                f"run /login {row.provider} to sign in again"
            )
        # FENCE 1, BEFORE `_needs_refresh` (design §3.2/§3.9): the delegation record
        # decides against PRESENTING a refresh token, so it must be read before any
        # path that can reach the POST — and after the served-bearer short-circuit
        # below, so a still-live access token is still served (a different secret,
        # unaffected by the delegation, exactly as the send-marker's rule states).
        moved = self._family_moved_at(creds)
        if moved is not None:
            # The family moved outside this device's knowledge (§3.5). Tombstone
            # semantics with its own name: nothing re-presents or refreshes it, and
            # only an interactive login clears it.
            raise CredentialInvalidError(
                f"OAuth grant for '{row.provider}' was refreshed on another device, so this "
                f"copy is no longer current; run /login {row.provider} to take it back"
            )
        expired = self._end_delegation(creds, row.id)
        if expired is not None and self._needs_refresh(creds, force=force):
            raise CredentialInvalidError(
                f"OAuth grant for '{row.provider}' was delegated to "
                f"{expired.get('device') or 'another device'}, that delegation has ended, and "
                f"the family may have moved with it, so the copy frozen here is not presented "
                f"and cannot be refreshed; run /login {row.provider} to sign in again"
            )
        awaiting = creds.get(AWAITING_WRITEBACK_KEY)
        if awaiting and self._needs_refresh(creds, force=force):
            # The IdP refused this LENT login's token and the node's write-back is
            # still possible (AWAITING_WRITEBACK_KEY): presenting the same token
            # again could only be refused again — or, if the node renewed, burn the
            # family it is about to return.
            try:
                waited_ms = self._now_ms() - int(awaiting)
            except (TypeError, ValueError):
                waited_ms = 0
            if waited_ms >= AWAITING_WRITEBACK_CAP_MS:
                # THE CAP (#3955 M2), a pure read like ``_delegated``'s ceiling: past
                # it no write-back can still arrive, so the refusal was final.
                raise CredentialInvalidError(
                    f"OAuth grant for '{row.provider}' was refused by the provider and "
                    f"the device it was lent to never handed back a newer one; run "
                    f"/login {row.provider} to sign in again"
                )
            record = creds.get(REFRESH_DELEGATE_KEY)
            node = str((record or {}).get("device_name") or (record or {}).get("device") or "")
            # ASK THE NODE (#3955 M2): only its answer ends this wait while it stays
            # connected — a write-back adopts, a "nothing newer" proves the refusal
            # was final. Without this nudge nothing would ask, because the claim
            # fence below is never reached from here. Background, never raising.
            nudge = getattr(self._lend_fence, "nudge", None)
            if nudge is not None:
                try:
                    nudge(row.id, creds)
                except Exception:  # noqa: BLE001 — the wait still stands
                    logger.debug("lend fence nudge failed", exc_info=True)
            raise LendClaimPendingError(
                f"Waiting for {node or 'the node'} to hand back your {row.provider} login. "
                f"It comes back as soon as {node or 'that device'} reconnects. Or sign in "
                f"again here (/login {row.provider}).",
                device=str((record or {}).get("device") or ""),
            )
        delegated = self._delegated(creds, now_ms=self._now_ms())
        if (
            delegated is not None
            and delegated.get("custody")
            and self._needs_refresh(creds, force=force)
        ):
            # A node's CUSTODY of a lent login (renewal B1): plain words, because
            # nothing here was signed by anyone (#3955 Q5).
            owner = str(delegated.get("device") or "the device that lent it")
            raise RefreshDelegatedError(
                f"OAuth refresh for '{row.provider}' was not attempted on this device: "
                f"{owner} lent this login here and renews it itself, so this device "
                "only keeps a copy",
                device=str(delegated.get("device") or ""),
            )
        if delegated is not None and self._needs_refresh(creds, force=force):
            raise RefreshDelegatedError(
                f"OAuth refresh for '{row.provider}' was not attempted: "
                f"{delegated.get('device') or 'a paired device'} is authorised to refresh this "
                "login under an operator-signed delegation, and two devices presenting one "
                "rotating token invalidate the family. This clears when the delegation is "
                "handed back, revoked or expires",
                device=str(delegated.get("device") or ""),
                not_after=float(delegated.get("not_after") or 0.0),
            )
        if not self._needs_refresh(creds, force=force):
            return creds
        refresh = self._refresh_fn(row.provider)
        if refresh is None:
            raise AuthStoreError(f"No refresh capability for provider '{row.provider}'")

        async with self._refresh_lock_for(row.id):
            # Re-read inside the lock: another coroutine may have refreshed.
            current = self.get_credential(row.id)
            if current is None or current.disabled_cause is not None:
                raise AuthStoreError(f"Credential {row.id} disappeared during refresh")
            if row_guard is not None:
                row_guard(current)
            fresh = self._unseal_if_plugin(row.provider, current.data)
            # The same ask as the pre-lock check, repeated under the lock: a
            # sibling may have tombstoned the grant while we waited for it.
            if self._grant_dead_at(fresh) is not None:
                raise CredentialInvalidError(
                    f"OAuth grant for '{row.provider}' was refused by the identity provider; "
                    f"run /login {row.provider} to sign in again"
                )
            if not self._needs_refresh(fresh, force=force):
                return fresh
            # The same ask again under the lock, for the reason the tombstone ask is
            # repeated: this process may have MINTED the delegation for a sibling
            # node while we waited, and the row it just re-read is the only place
            # that fact lives.
            if self._ended_delegation(
                fresh, now_ms=self._now_ms()
            ) is not None and self._needs_refresh(fresh, force=force):
                # The record ran out while we waited for the lock: same ruling, same
                # refusal, and the marker is folded here so the next reader agrees.
                self._end_delegation(fresh, row.id)
                raise CredentialInvalidError(
                    f"OAuth grant for '{row.provider}' was delegated and that delegation has "
                    f"ended, so the copy frozen here is not presented; run /login "
                    f"{row.provider} to sign in again"
                )
            live = self._delegated(fresh, now_ms=self._now_ms())
            if live is not None:
                raise RefreshDelegatedError(
                    f"OAuth refresh for '{row.provider}' was not attempted: "
                    f"{live.get('device') or 'another device'} is authorised to refresh this "
                    "login under an operator-signed delegation",
                    device=str(live.get("device") or ""),
                    not_after=float(live.get("not_after") or 0.0),
                )
            if not self._try_refresh_lease(row.id):
                # A peer holds the lease. Wait out a slice of it and re-read:
                # POSTing the same rotating refresh token is how the loser
                # used to earn a real invalid_grant against a live grant.
                await asyncio.sleep(0.05)
                now_row = self.get_credential(row.id)
                if now_row is None or now_row.disabled_cause is not None:
                    raise AuthStoreError(f"Credential {row.id} disappeared during refresh")
                if row_guard is not None:
                    row_guard(now_row)
                now_data = self._unseal_if_plugin(row.provider, now_row.data)
                if not self._needs_refresh(now_data, force=force):
                    return now_data
                # Peer still in flight or failed without writing. Serve whatever
                # is still HONEST (see ``_served_while_contended``) and re-try the
                # lease only for a caller that has no choice about needing a
                # fresh token (force=True): a non-forced caller does not take a
                # live holder's lease, because a second POST of the same rotating
                # token is the harm the lease exists to prevent.
                if not force:
                    return self._served_while_contended(row, now_data)
                if not self._try_refresh_lease(row.id):
                    return self._served_while_contended(row, now_data)
                # THE RETAKEN LEASE IS HELD OVER A ROW THAT MAY HAVE ROTATED (#3560
                # review R1). ``fresh`` was read BEFORE the wait; the holder we
                # waited out frees its lease only after writing its result, so if
                # it succeeded the row now carries a new refresh token and ``fresh``
                # still carries the one it just SPENT. Presenting that again is a
                # reuse a rotating IdP answers by revoking the whole family — the
                # owner's login, provoked by nothing more than a forced caller (a
                # peer's 401 report, the bridge's 401) landing at expiry, which is
                # exactly when the owner's own sessions refresh. So re-read under
                # the lease: a rotation that happened during the wait IS the new
                # token the force asked for, and is served without a POST; only an
                # unchanged row goes on to the exchange, re-checked for a tombstone
                # the sibling may have written instead.
                #
                # ONE RELEASE FOR EVERY EXIT BUT THE ONE THAT KEEPS THE LEASE (#3560
                # review nit). The three early exits each used to call the release
                # themselves, so an exception from the re-read itself (a locked or
                # corrupt row, a malformed payload in ``_presented_refresh_token``)
                # left the lease held for the whole of AUTH_REFRESH_LEASE_MS and
                # stranded every peer — the same leak the exchange's own ``finally``
                # below exists to prevent. ``keep_lease`` is set only on the path
                # that falls through to that exchange, whose ``finally`` then owns
                # the release.
                keep_lease = False
                try:
                    retaken = self.get_credential(row.id)
                    if retaken is None or retaken.disabled_cause is not None:
                        raise AuthStoreError(f"Credential {row.id} disappeared during refresh")
                    if row_guard is not None:
                        row_guard(retaken)
                    retaken_data = self._unseal_if_plugin(row.provider, retaken.data)
                    if retaken_data.get("access") != fresh.get(
                        "access"
                    ) or self._presented_refresh_token(retaken_data) != (
                        self._presented_refresh_token(fresh)
                    ):
                        return retaken_data
                    if self._grant_dead_at(retaken_data) is not None:
                        raise CredentialInvalidError(
                            f"OAuth grant for '{row.provider}' was refused by the identity "
                            f"provider; run /login {row.provider} to sign in again"
                        )
                    fresh = retaken_data
                    keep_lease = True
                finally:
                    if not keep_lease:
                        self._release_refresh_lease(row.id)
            # Imported here, not at module scope: `callback_server` drags in
            # http.server/ssl/email (~138 ms, 150-odd modules), and three
            # separate comments in this codebase exist to stop anyone
            # re-adding it as a top-level import. This is a refresh path that
            # has already paid for the module, so the cost is zero here.
            from local_operator.providers.oauth.callback_server import (
                ConfigurationError,
                InvalidGrantError,
                LoginError,
                RefreshNotSentError,
            )

            presented = self._presented_refresh_token(fresh)
            # Everything from here to the return runs holding the cross-process
            # lease, and EVERY exit must free it. That used to be six separate
            # release calls, one per exit path, and a leaked lease now strands
            # peers for the whole of AUTH_REFRESH_LEASE_MS — the very window in
            # which they must not take the lease themselves — so the release is a
            # `finally` that no later edit can miss.
            try:
                if presented and self.send_unconfirmed(row.id, presented):
                    # This row's refresh token was presented by an exchange whose
                    # outcome is not settled, so it MAY already be spent, and
                    # re-presenting a spent token is the reuse-detection POST that
                    # revokes the whole family. Defer instead of presenting.
                    #
                    # Unless the row's ACCESS token is still inside its own
                    # lifetime: that is a different secret, unaffected by the
                    # refresh exchange, and refusing it would fail requests that
                    # would have worked. The marker is about the refresh token, so
                    # it only decides against presenting one — never against
                    # serving a bearer that still works.
                    if self._holds_live_bearer(fresh, now_ms=self._now_ms()):
                        return fresh
                    logger.warning(
                        "refresh for credential %s (%s) was NOT attempted: its stored "
                        "refresh token was presented by an exchange whose outcome is not "
                        "settled, and presenting it again may revoke the whole token "
                        "family — this clears by itself within about %s, and needs a "
                        "sign-in only if it persists past that",
                        row.id,
                        row.provider,
                        self_clearing_window(),
                    )
                    raise RefreshUnconfirmedError(
                        f"OAuth refresh for '{row.provider}' was deferred: the stored "
                        "refresh token was presented by an exchange whose outcome is not "
                        "settled, so it is not presented again while that lasts "
                        "(presenting it may revoke the whole token family). This is not a "
                        "verdict about the login and it clears by itself within about "
                        f"{self_clearing_window()}; sign in again only if it persists "
                        "past that"
                    )
                lent = fresh.get(REFRESH_DELEGATE_KEY)
                if presented and isinstance(lent, dict) and lent.get("state") == "lent":
                    # THE OWNER'S CLAIM FENCE (mesh-credential-renewal §B.3 R3): this
                    # login is lent for renewal, so the node that holds it is asked
                    # first. Off the event loop for the same reason as the node fence.
                    lend_fence = self._lend_fence
                    if lend_fence is None:
                        raise LendClaimPendingError(
                            f"OAuth refresh for '{row.provider}' was not attempted: this "
                            "login is lent for renewal and this process cannot ask the "
                            "device holding it first; nothing about the login has changed",
                            device=str(lent.get("device") or ""),
                        )
                    try:
                        lend_refusal = await asyncio.to_thread(lend_fence, row.id, fresh)
                    except Exception as exc:  # noqa: BLE001 — cannot tell = stop
                        lend_refusal = (
                            "the lent login could not be checked with the device holding it "
                            f"({type(exc).__name__}), so it was not presented"
                        )
                    if lend_refusal is not None:
                        raise LendClaimPendingError(
                            str(lend_refusal), device=str(lent.get("device") or "")
                        )
                if presented:
                    # THE NODE'S PRE-POST FENCE (§3.4), and here rather than
                    # earlier on purpose: this is the last statement before the
                    # marker is armed and the token can be on the wire, so a
                    # refusal here has presented nothing. It runs for a delegated
                    # node only (no fence installed = no work), and a fence that
                    # cannot answer stops the POST rather than guessing (§3.5).
                    fence = self._refresh_fence
                    if fence is not None:
                        try:
                            # OFF THE EVENT LOOP: the owner-side fence of a LENT login
                            # may wait (bounded, ``renewal.CLAIM_INLINE_S``) for the
                            # renewing node's claim answer, and that wait must not
                            # stall every other coroutine of this process. The node
                            # fence is a file read either way.
                            refusal = await asyncio.to_thread(fence, row.id, fresh)
                        except Exception as exc:  # noqa: BLE001 — cannot tell = stop
                            refusal = (
                                "the delegated refresh could not be re-checked before "
                                f"presenting the token ({type(exc).__name__}), so it was not "
                                "presented; nothing about the login has changed"
                            )
                        if refusal is not None:
                            raise RefreshDelegatedError(str(refusal))
                if row_guard is not None:
                    # Delegation hooks may await. Recheck the exact row and
                    # caller's authority before arming the durable send marker.
                    latest = self._refreshable_row(row.id)
                    if latest is None:
                        raise AuthStoreError(f"Credential {row.id} disappeared during refresh")
                    row_guard(latest)
                    if (
                        self._presented_refresh_token(
                            self._unseal_if_plugin(row.provider, latest.data)
                        )
                        != presented
                    ):
                        raise AuthStoreError(f"Credential {row.id} changed during refresh")
                armed: dict[str, Any] | None = None
                if presented:
                    # WRITE-AHEAD, and before the request can be on the wire: a
                    # process that dies mid-POST takes all in-memory knowledge
                    # with it, and the next boot would present a token this
                    # exchange may already have spent. What comes back is this
                    # exchange's claim on the marker it wrote: every later write to
                    # it is gated on that identity, because a peer can own the row's
                    # marker by the time our answer arrives (review round 2, M1).
                    armed = self._arm_send_marker(row.id, presented)
                try:
                    # WALL-CLOCK cap on the exchange. The providers pass a
                    # per-OPERATION httpx timeout, which does not bound a request:
                    # connect, write and each read get it separately, so a
                    # stalling endpoint held one POST open for 41.4 s and 114.5 s
                    # in measurements on this machine — which is why the lease is
                    # derived from THIS number and not from the per-op one (review
                    # round 1, R4). A fired cap lands in the generic arm below with
                    # the marker left armed, which is right: the request was handed
                    # over, so the outcome is in doubt.
                    # What the provider was handed, frozen before the call: the
                    # persist below merges only what the refresh CHANGED relative to
                    # this, because the providers return `dict(creds)` plus the new
                    # tokens, so the whole returned dict carries stale copies of every
                    # other field (claims, markers, delegate records) as they stood
                    # before the POST.
                    sent = json.loads(json.dumps(fresh))
                    self._refresh_config_refusals.pop(row.id, None)
                    async with asyncio.timeout(PROVIDER_REFRESH_TOTAL_BUDGET_S):
                        refreshed = await refresh(fresh)
                except AuthStoreError:
                    # The provider's own failure, which cannot say whether the
                    # request was written: keep the marker exactly as it is.
                    # The case where nothing was sent has its own type below.
                    raise
                except RefreshNotSentError as exc:
                    # Nothing was presented: the provider refused before its
                    # first request reached a socket, so the marker armed just
                    # above is a claim this exchange cannot support. Keeping it
                    # would defer the next refresh for the marker's whole bound
                    # and report that deferral in place of this refusal. The
                    # refusal still surfaces as the store's own error type, as
                    # every refresh failure here does.
                    self._clear_send_marker(row.id, armed)
                    if isinstance(exc.__cause__, ConfigurationError):
                        self._refresh_config_refusals[row.id] = str(exc)
                    raise AuthStoreError(
                        f"OAuth refresh for '{row.provider}' was refused before sending: {exc}"
                    ) from exc
                except InvalidGrantError as exc:
                    # RFC 6749 SS5.2 terminal grant error. Re-raised as the store's
                    # own permanent-failure type so nothing above imports the
                    # OAuth flow module to identify it, and so the existing
                    # `except AuthStoreError` handlers still catch it.
                    #
                    # The cross-process rotation race documented on the success
                    # path below reaches HERE FIRST, and is the more dangerous
                    # arrival: with a rotating refresh token (kimi rotates), the
                    # process that loses the race POSTs a token the winner has
                    # already consumed, and the IdP answers `invalid_grant`
                    # legitimately. Declaring the credential permanently dead on
                    # that evidence condemns a LIVE grant -- the winner's token is
                    # in the DB and working -- and before this classification
                    # existed the loser raised a generic AuthStoreError and
                    # self-healed on the next cycle. So the same guard runs first:
                    # if the stored refresh token is no longer the one we sent,
                    # another process refreshed successfully and our rejection is
                    # about a superseded token, not about the account.
                    now_row = self.get_credential(row.id)
                    if now_row is not None:
                        now_unsealed = self._unseal_if_plugin(row.provider, now_row.data)
                        if self._presented_refresh_token(now_unsealed) != presented:
                            logger.warning(
                                "refresh race on %s: our token was already rotated by another "
                                "process; keeping its token rather than declaring the grant dead",
                                row.id,
                            )
                            return now_unsealed
                    # Past the race guard, the refusal IS about the token this row
                    # holds, so the verdict is recorded as DATA before it is
                    # raised: every surface that reads the row (the usage panel,
                    # ``/provider``) can then say "sign-in expired" without a live
                    # refresh attempt to re-earn it, and only an interactive login
                    # clears it. The marker is resolved by the write — the IdP told
                    # us what happened to the presented token.
                    self._mark_grant_dead(
                        row.id,
                        rejected_refresh_token=presented,
                        # ``ReauthRequiredError`` carries the policy cause and
                        # optional enforcing org name; a plain dead grant has none.
                        reason=getattr(exc, "reason", None),
                        org_name=getattr(exc, "org_name", None),
                    )
                    # §3.5's node-side stop (R1-5): past the race guard the token we
                    # presented was this row's OWN current token, so the family moved
                    # outside this device. The watch wipes the delegated material,
                    # fails the delegation and reports — and never retries.
                    watch = self._refresh_watch
                    if watch is not None:
                        try:
                            watch.invalid_grant(row.id, dict(fresh))
                        except Exception:  # noqa: BLE001
                            logger.debug("refresh watch.invalid_grant failed", exc_info=True)
                    raise CredentialInvalidError(
                        f"OAuth grant for '{row.provider}' is no longer valid: {exc}"
                    ) from exc
                except Exception as exc:
                    if _caused_by_never_sent(exc):
                        # PROVABLY PRE-SEND: httpx's own taxonomy says the request
                        # was never written — a refused connection, a DNS failure,
                        # a dead TLS handshake, a pool timeout, a URL it could not
                        # even format — so the token was NOT presented and there is
                        # nothing to be unsure about. Clearing the marker is what
                        # keeps a token endpoint on a closed port from suppressing
                        # the account for the marker's window over a request nothing
                        # ever received, while the message stops asserting that a
                        # presentation happened (review round 1, R2). The sibling
                        # rule (`mcp/auth.py:_refresh_request_never_sent`) is
                        # adopted rather than re-derived, including its asymmetry:
                        # everything it does not recognise stays suspect.
                        self._clear_send_marker(row.id, armed)
                        logger.info(
                            "refresh for credential %s (%s) could not reach the token "
                            "endpoint (%s); the refresh token was never presented",
                            row.id,
                            row.provider,
                            type(exc).__name__,
                        )
                        raise AuthStoreError(
                            f"OAuth refresh for '{row.provider}' could not reach the token "
                            f"endpoint ({type(exc).__name__}); the refresh token was never "
                            "presented, so this is an ordinary transient failure"
                        ) from exc
                    if isinstance(exc, LoginError):
                        # The endpoint ANSWERED and its answer proves nothing about
                        # our token, so the marker is kept but re-bounded: the
                        # failure is fresh evidence of a provider having a bad
                        # minute, not of an exchange whose outcome never arrived.
                        # The shorter bound is what keeps a 5xx from costing the
                        # account the in-doubt shape's window (review round 1, R3).
                        self._rebound_send_marker(row.id, armed, SEND_SHAPE_ANSWERED)
                    # ``{exc}`` alone renders an empty tail for the httpx transport
                    # errors whose str() is empty, which is how a timed-out refresh
                    # came back as "OAuth refresh failed for 'radient': " with no
                    # remedy to read (review round 1, Q-4). The type name is the
                    # part that is always there.
                    detail = str(exc) or type(exc).__name__
                    raise AuthStoreError(
                        f"OAuth refresh failed for '{row.provider}': {detail}"
                    ) from exc
                # The response IS the acknowledgement the marker was waiting for:
                # the exchange ran, so the token it presented is consumed and the
                # row holds its replacement.
                #
                # ONE READ-MODIFY-WRITE through `_update_payload`, never a whole
                # payload built from `fresh`. `fresh` was read before the POST, and
                # anything another writer committed since -- a renewal
                # `_record_claim`, a delegate-record or marker change, from this
                # process or another sharing the database -- was silently written
                # over by the former `UPDATE ... SET data = <fresh + refreshed>`
                # whenever the guards below passed (#4269 round 1, deferred). So the
                # row is re-read INSIDE the reservation, both guards run on THAT
                # read (no guard->write window left for a peer), and only the
                # fields the refresh actually changed are laid onto it.
                #
                # `best_effort=False`: the IdP has already consumed the presented
                # token, so a rotation that is not persisted is a live token that
                # exists only in memory. Contention and write errors raise, as the
                # bare UPDATE did, rather than returning a token the row lacks.
                outcome: dict[str, Any] = {}
                is_plugin = row.provider.startswith("plugin:")
                sealed_tokens: dict[str, Any] | None = None
                plugin_token_source: dict[str, str] = {}
                if is_plugin:
                    from local_operator.plugins.token_seal import seal_plugin_tokens

                    for tok_key in ("access", "refresh", "id_token"):
                        raw_new = refreshed.get(tok_key)
                        if isinstance(raw_new, str) and raw_new.strip():
                            plugin_token_source[tok_key] = raw_new.strip()
                        else:
                            raw_old = fresh.get(tok_key)
                            if isinstance(raw_old, str) and raw_old.strip():
                                plugin_token_source[tok_key] = raw_old.strip()
                    if "refresh" not in plugin_token_source:
                        raw_rt = refreshed.get("refresh_token") or fresh.get("refresh_token")
                        if isinstance(raw_rt, str) and raw_rt.strip():
                            plugin_token_source["refresh"] = raw_rt.strip()
                    sealed_tokens = seal_plugin_tokens(plugin_token_source, self._plugin_base())

                def persist(current: dict[str, Any]) -> bool:
                    # Cross-process guard: the server's job processes each build
                    # their own AuthStore, so the per-process refresh lock does not
                    # cover them. Two processes racing a rotating refresh token both
                    # POST the same token; the IdP rotates and the loser's new token
                    # is dead. If the stored refresh token changed under us (another
                    # process won, or the user signed in again), skip our write --
                    # overwriting would clobber the winner's live token with our
                    # dead one and soft-delete the row.
                    current_view = self._unseal_if_plugin(row.provider, current)
                    if self._presented_refresh_token(current_view) != presented:
                        outcome["raced"] = current_view
                        return False
                    if self._grant_dead_at(current) is not None:
                        # A sibling tombstoned the grant while our POST was in
                        # flight, and the IdP then answered US with a rotation. A
                        # token minted by a refresh belongs to the family the IdP
                        # revoked, so it must not resurrect the login: the rotation
                        # is dropped and the tombstone stands. Checked AFTER the
                        # refresh-race guard because a rotated token is the more
                        # specific explanation of a moved row.
                        outcome["dead"] = True
                        return False
                    # Identity is fixed at login (PR-12): whatever the refresh fn
                    # returns, org fields stay as the stored row has them.
                    identity = {
                        f: current[f]
                        for f in ("org_id", "org_name", "authorized_at")
                        if f in current
                    }
                    if is_plugin and sealed_tokens is not None:
                        outcome["old_ref"] = current.get("tokens_secret_ref")
                        secret_fields = {"access", "refresh", "refresh_token", "id_token"}
                        current.update(
                            {
                                key: value
                                for key, value in refreshed.items()
                                if key not in secret_fields
                                and (key not in sent or sent[key] != value)
                            }
                        )
                        for secret_key in secret_fields:
                            current.pop(secret_key, None)
                        if sealed_tokens.get("tokens_secret_ref"):
                            current["tokens_secret_ref"] = sealed_tokens["tokens_secret_ref"]
                        current["has_refresh"] = bool(sealed_tokens.get("has_refresh") is True)
                    else:
                        current.update(
                            {
                                key: value
                                for key, value in refreshed.items()
                                if key not in sent or sent[key] != value
                            }
                        )
                    for field in ("org_id", "org_name", "authorized_at"):
                        if field in identity:
                            current[field] = identity[field]
                        else:
                            current.pop(field, None)
                    # Not ownership-gated, for the same reason the tombstone's pop
                    # is not: it replaces the very token any marker in this payload
                    # was about, after the guard above has established that token,
                    # so what it drops is dead for every process rather than live
                    # for a peer.
                    current.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
                    # Successful refresh guarantees the row is alive; drop any
                    # orphaned reason/org_name metadata left behind by older writes.
                    current.pop(GRANT_DEAD_REASON_KEY, None)
                    current.pop(GRANT_DEAD_ORG_NAME_KEY, None)
                    outcome["committed"] = True
                    outcome["merged"] = (
                        {**current, **plugin_token_source} if is_plugin else dict(current)
                    )
                    return True

                try:
                    self._update_payload(row.id, persist, moves_write_stamp=True, best_effort=False)
                except BaseException:
                    if is_plugin and sealed_tokens is not None:
                        from local_operator.plugins.token_seal import (
                            REF_FIELD as _PLUGIN_REF_FIELD,
                        )
                        from local_operator.plugins.token_seal import (
                            delete_plugin_tokens as _delete_plugin_tokens,
                        )

                        new_ref = sealed_tokens.get(_PLUGIN_REF_FIELD)
                        if new_ref and not any(
                            entry.data.get(_PLUGIN_REF_FIELD) == new_ref
                            for entry in self.list_credentials(row.provider, include_disabled=True)
                        ):
                            _delete_plugin_tokens(sealed_tokens, self._plugin_base())
                    raise
                if is_plugin and sealed_tokens is not None:
                    from local_operator.plugins.token_seal import (
                        REF_FIELD as _PLUGIN_REF_FIELD,
                    )
                    from local_operator.plugins.token_seal import (
                        delete_plugin_tokens as _delete_plugin_tokens,
                    )

                    new_ref = sealed_tokens.get(_PLUGIN_REF_FIELD)
                    if outcome.get("committed"):
                        old_ref = outcome.get("old_ref")
                        if old_ref and old_ref != new_ref:
                            _delete_plugin_tokens({_PLUGIN_REF_FIELD: old_ref}, self._plugin_base())
                    else:
                        _delete_plugin_tokens(sealed_tokens, self._plugin_base())
                if "raced" in outcome:
                    logger.warning(
                        "refresh race on %s: another process refreshed first; " "keeping its token",
                        row.id,
                    )
                    return outcome["raced"]
                if outcome.get("dead"):
                    logger.warning(
                        "refresh on %s minted a token after the grant was marked dead; "
                        "the tombstone is kept and the rotation is not persisted",
                        row.id,
                    )
                    raise CredentialInvalidError(
                        f"OAuth grant for '{row.provider}' was refused by the identity "
                        f"provider; run /login {row.provider} to sign in again"
                    )
                merged = outcome.get("merged")
                if merged is None:
                    # The row is gone (a racing logout): nothing is re-created, and
                    # the caller still gets the token it paid a POST for, as the
                    # former UPDATE-of-no-row did.
                    merged = dict(fresh)
                    merged.update(refreshed)
                    for field in ("org_id", "org_name", "authorized_at"):
                        if field in fresh:
                            merged[field] = fresh[field]
                        else:
                            merged.pop(field, None)
                    merged.pop(REFRESH_SEND_UNCONFIRMED_KEY, None)
                # The POST is durable: tell the watch so `max_refreshes` counts it
                # (R1-3). Guarded: a watch fault must never fail a refresh that
                # already succeeded, and a lost increment only makes the bound
                # stricter, never looser.
                watch = self._refresh_watch
                if watch is not None:
                    try:
                        watch.posted(row.id, merged)
                    except Exception:  # noqa: BLE001
                        logger.debug("refresh watch.posted failed", exc_info=True)
                lent_now = merged.get(REFRESH_DELEGATE_KEY)
                posted_hook = getattr(self._lend_fence, "posted", None)
                if (
                    posted_hook is not None
                    and isinstance(lent_now, dict)
                    and lent_now.get("state") == "lent"
                ):
                    # The owner renewed a LENT login: bump its epoch and push the new
                    # pair to the node, whose copy is now spent (§B.3 R3).
                    try:
                        posted_hook(row.id, merged)
                    except Exception:  # noqa: BLE001
                        logger.debug("lend fence posted hook failed", exc_info=True)
                return merged
            finally:
                self._release_refresh_lease(row.id)

    def _refreshable_row(self, credential_id: int) -> StoredCredential | None:
        """The row a refresh may act on, or ``None`` when there is no such row.

        Shared by both refresh entry points so their precondition cannot drift: a
        row that is gone, disabled, or not an OAuth credential is not a refresh
        failure in either of them, and only the raising variant can then tell a
        failed refresh from a missing row.
        """
        row = self.get_credential(credential_id)
        if row is None or row.disabled_cause is not None:
            return None
        if row.credential_type != "oauth":
            return None
        return row

    async def ensure_oauth_fresh(self, credential_id: int) -> dict[str, Any] | None:
        """Usable OAuth data for ONE specific credential, refreshed if stale.

        The per-row half of the cascade's refresh step, exposed for callers
        that must read a SPECIFIC account's state — quota recovery probes a
        blocked row's own usage, and asking the cascade would resolve to
        whichever sibling outranks the row instead. Returns ``None`` when the
        row is gone, disabled, not an OAuth credential, or its refresh fails:
        the caller keeps whatever verdict the row already carried. Raises
        nothing; a probe is a read, not a routing decision."""
        row = self._refreshable_row(credential_id)
        if row is None:
            return None
        try:
            return await self._ensure_oauth_fresh(row)
        except AuthStoreError:
            return None

    async def ensure_oauth_fresh_or_raise(
        self,
        credential_id: int,
        *,
        force: bool = False,
        row_guard: Callable[[StoredCredential], None] | None = None,
    ) -> dict[str, Any] | None:
        """`ensure_oauth_fresh`, but a refresh that fails keeps its cause.

        The probe above collapses every unusable state into ``None``, which is
        right for a caller that only needs a verdict and wrong for one that must
        tell an operator WHERE to look: a token endpoint that could not be
        reached and a grant the IdP rejected arrive as the same ``None``, and
        they need different remedies. ``None`` still means the row is gone,
        disabled, or not an OAuth credential; a refresh that failed raises
        :class:`AuthStoreError` with the underlying transport or IdP error
        chained on ``__cause__``, so a caller can classify on it.

        ``force`` skips the expiry pre-check for an authoritative rejection
        the clock cannot see: a pinned request whose bearer the server
        answered 401 to (Team Bridge or ChatGPT usage). It does NOT bypass the
        tombstoned-grant check — a grant the IdP has declared dead is dead
        whatever the caller believes — and it stays refresh-single-flight like
        every other path through ``_ensure_oauth_fresh``.

        A scoped caller may supply a synchronous ``row_guard`` that raises on
        identity or authority drift. Run it against store snapshots, not just
        a client's pre-read: waiting for the refresh lock can change the row.
        """
        row = self._refreshable_row(credential_id)
        if row is None:
            return None
        if row_guard is None:
            return await self._ensure_oauth_fresh(row, force=force)
        return await self._ensure_oauth_fresh(row, force=force, row_guard=row_guard)

    async def renew_rejected_openai_access(self, access: OAuthAccess) -> str | None:
        """Renew only the local login whose ChatGPT usage GET returned 401.

        A subscription change can invalidate a bearer days before its expiry.
        Never ask the routing cascade for a replacement: it might choose a
        sibling, and the new usage would be attributed to the rejected login.
        """
        if access.kind != "oauth" or access.credential_id <= 0 or not access.account_id:
            return None

        class AlreadyRenewed(Exception):
            """A peer rotated this login while the GET or lock was pending."""

        def same_login(data: dict[str, Any]) -> bool:
            return (
                data.get("account_id") == access.account_id
                and data.get("email") == access.email
                and data.get("authorized_at") == (access.raw or {}).get("authorized_at")
            )

        def check_login(row: StoredCredential) -> None:
            if row.provider != "openai" or not same_login(row.data):
                raise AuthStoreError("OpenAI login changed during usage probe")

        def check_rejected(row: StoredCredential) -> None:
            check_login(row)
            if row.data.get("access") != access.access_token:
                raise AlreadyRenewed
            if not row.data.get("refresh"):
                raise AuthStoreError("OpenAI login has no refresh token")

        try:
            data = await self.ensure_oauth_fresh_or_raise(
                access.credential_id, force=True, row_guard=check_rejected
            )
        except AlreadyRenewed:
            # Reuse the winner through the normal grant/delegation checks,
            # not by serving an unchecked database snapshot.
            data = await self.ensure_oauth_fresh_or_raise(
                access.credential_id, row_guard=check_login
            )
        if not data or not same_login(data):
            return None
        token = data.get("access")
        if not isinstance(token, str) or not token or token == access.access_token:
            return None
        # The store can return the minted token even if logout won during
        # the POST. A new request needs an active login, not just that result.
        current = self._refreshable_row(access.credential_id)
        if current is None or current.data.get("access") != token:
            return None
        check_login(current)
        if (
            self._grant_dead_at(current.data) is not None
            or self._family_moved_at(current.data) is not None
        ):
            return None
        return token

    def refresh_deferred(self, credential_id: int) -> bool:
        """Whether an unsettled send is holding this row's refresh off right now.

        READ-ONLY, and deliberately not :meth:`send_unconfirmed` even though the
        two answer the same question: that one CLEARS a marker it finds dead on
        the way past, and a status surface must be able to ask without changing
        anything. It is the exact condition :meth:`_ensure_oauth_fresh` defers
        on — a LIVE marker for the token this row stores, and an access token
        that is no longer inside its own lifetime. A LIVE BEARER IS NOT A
        DEFERRAL: the marker is about the refresh token and proves nothing about
        a bearer that still works, so that case keeps being served (the same
        escape ``_holds_live_bearer`` gives the refresh path). A tombstoned grant
        is not one either — the IdP refused it, which is a verdict about the
        credential rather than a wait.

        It lives here so the surfaces can say "a refresh is in doubt and is being
        retried" from the row, with the rule in the module that owns the marker,
        instead of each surface re-deriving liveness from the marker payload.
        """
        row = self.get_credential(credential_id)
        if row is None or not isinstance(row.data, dict):
            return False
        data = self._unseal_if_plugin(row.provider, row.data)
        if self._grant_dead_at(data) is not None:
            return False
        now_ms = self._now_ms()
        if not _send_marker_is_live(
            data.get(REFRESH_SEND_UNCONFIRMED_KEY),
            self._presented_refresh_token(data),
            now_ms=now_ms,
        ):
            return False
        return not self._holds_live_bearer(data, now_ms=now_ms)

    def detached_refresh(self, credential_id: int) -> asyncio.Task[dict[str, Any] | None]:
        """Start a refresh exchange that OUTLIVES a bounded caller's own wait.

        For a caller whose answer is bounded but whose EXCHANGE must not be
        cancelled — the tunnel status surface, whose verdict a desktop route
        polls on open. ``asyncio.wait_for`` around the exchange itself cancels it
        at the bound, and a ``CancelledError`` is a ``BaseException``: it reaches
        none of ``_ensure_oauth_fresh``'s handlers, so the write-ahead send
        marker stays armed with nothing left to resolve it. On a due bearer that
        is not a degraded state but an outage (see
        :data:`UNCONFIRMED_SEND_TTL_S`), so such a caller stops WAITING instead —
        by bounding its wait with ``asyncio.wait``, which leaves the task alone,
        rather than with a ``wait_for`` around the exchange or around a shield of
        it (both of which are the same defect with different amounts of stdlib
        ceremony). This is the task such a caller hands off.

        HOW LONG THE HAND-OFF LASTS IS THE CALLER'S LOOP, not this module's promise
        (agent review round 1, R1): a caller in a process that keeps running gets
        the full guarantee, while one under ``asyncio.run`` that returns immediately
        (``lop tunnel status``) has its loop torn down at process exit and this task
        cancelled with it — the request dies mid-wire and the marker stays armed for
        the derived bound, which is the accepted consequence rather than a defect
        (design §6.1; a drain here would restore the measured 30.9 s poll latency the
        bound exists to remove).

        The exchange gets its OWN store, and that is a correctness requirement
        rather than tidiness: a bounded caller is inside
        ``with closing(AuthStore())``, so an exchange still running when the
        caller returns would write its marker resolution and its rotation into a
        closed sqlite connection. The new store is built from this one's own
        path and config, so it reads the same database and the row the caller
        already resolved. Single-flight is NOT weakened by the second store:
        :meth:`_try_refresh_lease` is one atomic upsert judged by ``rowcount``
        against the shared database, not a per-process lock, so a second
        exchange — a second caller, or a peer process — loses the lease and is
        served the stored row instead.

        The caller must NOT try to free the lease when it gives up waiting. The call
        that used to be in `report.py` is deleted rather than re-pointed, and the
        precise reason is worth keeping: ``_release_refresh_lease`` is
        HOLDER-SCOPED and this exchange's lease belongs to the supervisor's store,
        so a release from the caller's store is a no-op — a line that reads like a
        safety mechanism while doing nothing. It would be a real hazard the moment
        it became effective (a release keyed on the credential alone, or routed
        through this store), because a freed lease lets a peer take it and re-present
        the token while this POST is on the wire. The exchange's own ``finally`` is
        the only release.
        """
        store = AuthStore(
            self._db_path,
            config_dir=self._config_dir,
            config_overrides=self._config_overrides,
        )
        task = asyncio.create_task(store.ensure_oauth_fresh_or_raise(credential_id))
        _DETACHED_REFRESHES.add(task)
        task.add_done_callback(lambda finished: _release_detached_refresh(finished, store))
        return task

    # -- selection: stickiness + round-robin -------------------------------------

    def deprioritize_credential(self, provider: str, credential_id: int) -> None:
        """Sort ``credential_id`` last for ``provider`` without blocking it.

        The half of ``rotate_sibling`` that applies when the PROVIDER failed
        rather than the credential: a 529 storm must move the next attempt onto
        another account, but blocking would strand a healthy account (and,
        repeated across the pool, strand every one of them).

        The mark EXPIRES on its own after :data:`DEPRIORITIZE_TTL_MS`. Clearing
        it on a successful request is not sufficient by itself, and the reason is
        circular: a demoted credential sorts last, so it is not selected, so it
        never gets the success that would clear it. Without a TTL a single 529
        left an account bottom-of-pool for the life of the process -- the same
        "healthy account effectively out of rotation" outcome this whole change
        exists to prevent, arrived at the slow way.

        Keyed by the STORAGE id, like blocks and stickiness: an alias and its
        base are one credential pool, so a demotion earned under one spelling
        must reorder the other's selection too.
        """
        with self._selection_lock:
            marks = self._deprioritized.setdefault(self._storage_id(provider), {})
            marks[credential_id] = self._now_ms() + DEPRIORITIZE_TTL_MS

    def clear_deprioritized(
        self, provider: str, credential_id: int | Iterable[int] | None = None
    ) -> None:
        """Restore full priority for a credential, several, or all of them.

        Takes an explicit id set rather than always clearing the provider,
        because ``_selection_order`` runs once per cascade TIER with a different
        subset of rows: a one-row tier finding its only row demoted must not
        drop the marks belonging to rows in another tier that it never saw.
        """
        provider = self._storage_id(provider)
        with self._selection_lock:
            marks = self._deprioritized.get(provider)
            if marks is None:
                return
            if credential_id is None:
                self._deprioritized.pop(provider, None)
                return
            ids = (
                {credential_id}
                if isinstance(credential_id, int)
                else {int(i) for i in credential_id}
            )
            for one in ids:
                marks.pop(one, None)
            if not marks:
                self._deprioritized.pop(provider, None)

    def _active_demotions(self, provider: str) -> set[int]:
        """Ids still demoted, dropping any whose TTL has passed.

        Expiry is evaluated on READ rather than by a timer: the marks are only
        consulted here, so a lazy sweep is both sufficient and free of a
        background task that would have to be owned and cancelled.
        """
        from local_operator.providers.account_affinity import current_lend_demotions

        # A peer's 5xx demotions for the lend being resolved (owner side; see
        # ``lend_selection_context``). Unioned on READ and never stored, so they
        # reorder this one resolve exactly as the borrower's own demotion would
        # reorder a local turn, and the owner's marks are untouched: the
        # all-demoted branches only clear marks outside ``read_only``.
        lend = set(current_lend_demotions())
        provider = self._storage_id(provider)
        with self._selection_lock:
            marks = self._deprioritized.get(provider)
            if not marks:
                return lend
            now = self._now_ms()
            # Snapshot before popping: iterating the live dict while removing
            # expired marks works on CPython but is not a contract, and a loop
            # thread may be adding a mark to the same dict right here.
            for cid, until in list(marks.items()):
                if until <= now:
                    marks.pop(cid, None)
            if not marks:
                self._deprioritized.pop(provider, None)
                return lend
            return set(marks) | lend

    def _selection_order(
        self,
        rows: list[StoredCredential],
        provider: str,
        session_id: str | None,
        *,
        read_only: bool = False,
        model_id: str = "",
    ) -> list[StoredCredential]:
        """The selection order for ``rows``, serialized against the worker lane.

        ``_rows_in_selection_order`` runs this on the ``lop-auth-read`` worker
        while loop-thread callers still run it inline, and the body reads then
        writes shared selection state (the ``_round_robin`` cursor, the
        ``_deprioritized`` marks). One re-entrant lock per store owns every
        access to that state, so a concurrent mutate cannot race the read.
        """
        with self._selection_lock:
            return self._selection_order_locked(
                rows, provider, session_id, read_only=read_only, model_id=model_id
            )

    def _selection_order_locked(
        self,
        rows: list[StoredCredential],
        provider: str,
        session_id: str | None,
        *,
        read_only: bool = False,
        model_id: str = "",
    ) -> list[StoredCredential]:
        if not rows:
            return []
        # Same key as ``_set_sticky`` writes: an alias and its base share one
        # credential, so they must share one stickiness and one round-robin
        # cursor, or a session alternating spellings would alternate accounts.
        # Normalized here, ahead of both the demotion marks and the base order,
        # so every keyed structure below sees one spelling.
        provider = self._storage_id(provider)
        ordered = self._base_selection_order(rows, provider, session_id, model_id=model_id)
        # Demotion is applied LAST, to the finished order.
        #
        # It used to run first, which did not work: both orderings below rotate
        # the list (`rows[i:] + rows[:i]`), so a row moved to the back was
        # rotated straight back towards the front. With three credentials and a
        # session whose hash landed on index 1, the account that had just failed
        # was tried SECOND -- the pool was never fully walked, which is the bug
        # the demotion exists to fix. Applying it here cannot be undone by a
        # later step, and because the partition is stable the relative order the
        # sticky/hash/round-robin choice produced is otherwise preserved.
        demoted = self._active_demotions(provider)
        if not demoted:
            return ordered
        # Every row demoted means the pool has been walked once, so the marks
        # describe an outage rather than any one account: they are stale and the
        # rows are equally good again. Only THIS tier's rows are cleared -- the
        # cascade calls this once per credential tier with a different subset,
        # so popping the whole provider would let a one-row tier wipe the marks
        # belonging to rows it never saw. Judged on the RAW mark set, before the
        # sticky exemption below, so "the whole tier is demoted" keeps meaning
        # exactly that and the stale-marks rule is unchanged by stickiness.
        #
        # This branch is NOT the cascade's safety net, and exactly one pass
        # reaches it. On :meth:`_resolve`'s FIRST pass ``_usable_key_rows`` has
        # already dropped demoted rows, so an all-demoted tier arrives empty and
        # returns at the guard above. On the second pass ``ignore_demotions``
        # suppresses that filter, so the rows arrive whole and land here --
        # meaning in practice this branch is reached only by a ``read_only``
        # second pass, because the normal one cleared the marks before
        # recursing and has no demotions left to find.
        #
        # That is precisely why the ``read_only`` gate below is load-bearing
        # rather than dead: it is the last thing standing between an isolated
        # request and a mark it is not entitled to clear. The net that makes a
        # demoted lone row resolvable at all is the ``ignore_demotions`` pass in
        # :meth:`_resolve`; do not reason about cascade-wide all-demoted
        # behaviour from here.
        if all(r.id in demoted for r in ordered):
            # Not under ``read_only``: clearing the marks is a routing DECISION,
            # and an isolated request running beside a user's turn must not be
            # able to move that turn's account. It still gets the same order --
            # all rows demoted means no reordering either way -- so the only
            # difference is that it decides nothing, which is the contract.
            if not read_only:
                self.clear_deprioritized(provider, [r.id for r in ordered])
            return ordered
        # The session's sticky row is exempt from the sort-last: see
        # ``_usable_key_rows`` for why a demotion is a preference for NEW picks
        # and never a reason to move a session off the account it is
        # transacting on. ``_base_selection_order`` already put it first, and
        # the partition is stable, so exempting it keeps it there.
        movable = demoted - {
            self._affinity_credential_id(ordered, provider, session_id, model_id),
            self._tentative_credential_id(ordered, provider, session_id),
        }
        preferred = [r for r in ordered if r.id not in movable]
        return record_demotion(preferred + [r for r in ordered if r.id in movable])

    def configure_account_selection_policy(self, policy: str) -> None:
        from local_operator.providers.account_policy import ACCOUNT_SELECTION_POLICIES

        self._account_selection_policy = (
            policy if policy in ACCOUNT_SELECTION_POLICIES else "reset-soonest"
        )
        self._usage_aware_pick = self._account_selection_policy == "headroom"

    def begin_account_request(
        self, session_id: str | None, request: "ChatRequest"
    ) -> "AccountRequestBoundary | None":
        """Own tentative resolve coherence for one non-isolated request only."""
        if not session_id or request.isolated:
            return None
        from local_operator.providers.account_affinity import (
            AccountRequestBoundary,
            request_compatibility,
        )

        if not hasattr(self, "_account_request_boundaries"):
            self._account_request_boundaries: dict[str, AccountRequestBoundary] = {}
        boundary = AccountRequestBoundary(
            self._storage_id(request.model.provider),
            request.model.model_id,
            request_compatibility(request),
        )
        self._account_request_boundaries[session_id] = boundary
        return boundary

    def update_account_request(
        self,
        session_id: str | None,
        boundary: "AccountRequestBoundary | None",
        request: "ChatRequest",
        *,
        endpoint_mode: "EndpointModeResolver | None" = None,
    ) -> None:
        current = getattr(self, "_account_request_boundaries", {}).get(session_id)
        if current is not None and current is boundary:
            from local_operator.providers.account_affinity import request_compatibility

            # Auto effort, cache lineage and cache-host hints are fitted BEFORE
            # preflight. Never compare its receipt against the earlier draft.
            current.provider = self._storage_id(request.model.provider)
            current.model_id = request.model.model_id
            current.compatibility = request_compatibility(request)
            current.endpoint_mode = endpoint_mode

    def end_account_request(
        self, session_id: str | None, boundary: "AccountRequestBoundary | None"
    ) -> None:
        boundaries = getattr(self, "_account_request_boundaries", {})
        if session_id and boundaries.get(session_id) is boundary:
            boundaries.pop(session_id, None)

    @staticmethod
    def _selection_identity(row: StoredCredential) -> OAuthAccess:
        # Mode decisions need only credential metadata, never a bearer refresh.
        # Carry non-secret routing fields (never tokens/keys) so route-bound
        # affinity resolvers (e.g. Vertex project_id/location) match dispatch.
        raw_meta = {
            key: row.data[key]
            for key in ("project_id", "location", "org_id")
            if row.data.get(key) is not None
        }
        return OAuthAccess(
            access_token="",
            credential_id=row.id,
            kind="oauth" if row.credential_type == "oauth" else "api_key",
            org_id=row.data.get("org_id"),
            api_endpoint=row.data.get("api_endpoint"),
            raw=raw_meta or None,
        )

    def _tentative_credential_id(
        self, rows: list[StoredCredential], provider: str, session_id: str | None
    ) -> int | None:
        from local_operator.providers.account_affinity import (
            current_request_isolated,
            current_selection_endpoint,
        )

        boundary = getattr(self, "_account_request_boundaries", {}).get(session_id)
        selected = boundary.picks.get(self._storage_id(provider)) if boundary is not None else None
        if selected is None and current_request_isolated():
            # Decorative helpers borrow the main pointer read-only; they cannot
            # turn it into evidence for a later MAIN request or move it.
            selected = self.session_credential_id(provider, session_id)
        chosen = next((row for row in rows if row.id == selected), None)
        if chosen is not None and boundary is not None and boundary.endpoint_mode is not None:
            current_mode = current_selection_endpoint()
            if current_mode is not None:
                identity = self._selection_identity(chosen)
                if current_mode(identity) != boundary.endpoint_mode(identity):
                    # A hot API-mode change between preflight and dispatch may
                    # not carry the old endpoint's tentative selection forward.
                    return None
        return selected if chosen is not None else None

    def _account_affinity_store(self) -> "AccountAffinityStore":
        from local_operator.providers.account_affinity import AccountAffinityStore

        store = getattr(self, "_account_affinity", None)
        if store is None:
            # Lazy and rooted in THIS store, without touching auth bootstrap or
            # changing its SQLite schema/locking/credential lifetime.
            store = AccountAffinityStore(self._db_path)
            self._account_affinity = store
        return store

    def _affinity_credential_id(
        self, rows: list[StoredCredential], provider: str, session_id: str | None, model_id: str
    ) -> int | None:
        from local_operator.providers.account_affinity import (
            current_lend_anchor,
            current_selection_endpoint,
            current_selection_signature,
            receipt_endpoint_matches,
        )

        anchor = current_lend_anchor()
        if anchor is not None:
            # A LEND: the receipt lives on the borrower, which validated its
            # lifetime, model, prefix and endpoint before sending this anchor.
            # The owner's half is the half only it can judge — the row must be
            # one of THESE candidates (already past exclusion, blocks and
            # depletion) with the same immutable ``created_at``, so a stale or
            # forged anchor naming a re-created, excluded or spent row anchors
            # nothing and the lend falls back to the policy pick. Returning here
            # gives the anchor every consumer a local receipt has: first place
            # in the order and the demotion exemption.
            account_id, created_at = anchor
            if session_id and any(
                row.id == account_id and row.created_at == created_at for row in rows
            ):
                return account_id
            return None
        signature = current_selection_signature()
        boundary = getattr(self, "_account_request_boundaries", {}).get(session_id)
        if (
            signature is None
            and boundary is not None
            and boundary.provider == self._storage_id(provider)
            and boundary.model_id == model_id
        ):
            signature = boundary.compatibility
        if not session_id or signature is None:
            return None
        receipt = self._account_affinity_store().get(
            session_id, self._storage_id(provider), model_id, signature
        )
        if receipt is not None:
            chosen = next(
                (
                    row
                    for row in rows
                    if row.id == receipt.account_id and row.created_at == receipt.account_created_at
                ),
                None,
            )
            if chosen is None:
                return None
            endpoint = current_selection_endpoint() or (
                boundary.endpoint_mode if boundary is not None else None
            )
            if not receipt_endpoint_matches(receipt, self._selection_identity(chosen), endpoint):
                return None
            return receipt.account_id
        return None

    _WARM_STICKY_TTL_S: float = 300.0

    def record_account_failure(
        self, provider: str, session_id: str | None, access: OAuthAccess | None, sent_at_ms: int
    ) -> None:
        if session_id and access is not None and access.credential_id > 0:
            storage = self._storage_id(provider)
            self._account_affinity_store().invalidate(
                session_id,
                storage,
                account_id=access.credential_id,
                sent_at_ms=sent_at_ms,
            )
            success_at = getattr(self, "_sticky_success_at", None)
            if isinstance(success_at, dict):
                success_at.pop((storage, session_id), None)

    def record_warm_sticky_success(
        self, provider: str, session_id: str | None, credential_id: int | None
    ) -> None:
        """Record a clean completion timestamp for bounded in-process warm stickiness."""
        if not session_id or not credential_id or credential_id <= 0:
            return
        storage = self._storage_id(provider)
        self._sticky[(storage, session_id)] = credential_id
        success_at = getattr(self, "_sticky_success_at", None)
        if not isinstance(success_at, dict):
            success_at = {}
            self._sticky_success_at = success_at
        success_at[(storage, session_id)] = time.monotonic()

    def copy_warm_sticky_seed(self, parent_session_id: str, child_session_id: str) -> None:
        """One-way seed a transcript fork with its parent's warm OAuth credential pins.

        Copies into ``child_session_id``'s own slots (never sharing mutable
        state by reference) so the child starts on the parent's cached account
        while later child rotations or failures cannot disturb the parent.
        """
        if not parent_session_id or not child_session_id or parent_session_id == child_session_id:
            return
        success_at = getattr(self, "_sticky_success_at", None)
        for (storage, sid), cid in list(self._sticky.items()):
            if sid != parent_session_id:
                continue
            if (storage, child_session_id) not in self._sticky:
                self._sticky[(storage, child_session_id)] = cid
                if isinstance(success_at, dict) and (storage, parent_session_id) in success_at:
                    success_at[(storage, child_session_id)] = success_at[
                        (storage, parent_session_id)
                    ]
        # Also copy any live AccountAffinityReceipt entries one-way so
        # wire-affinity providers (Anthropic/OpenAI/Google) hit the parent's
        # prompt cache on the fork's very first turn, even on a cold AuthStore
        # whose on-disk parent receipts have not been warmed into memory yet.
        try:
            self._account_affinity_store().copy_session_receipts(
                parent_session_id, child_session_id
            )
        except Exception:  # noqa: BLE001
            logger.debug("Affinity receipt seed copy failed", exc_info=True)

    @staticmethod
    def _uses_wire_affinity_lifetime(provider: str) -> bool:
        """Whether ``provider`` writes wire-derived ``AccountAffinityReceipt`` leases."""
        normalized = (provider or "").strip().lower()
        return normalized in (
            "anthropic",
            "anthropic-key",
            "openai",
            "openai-key",
            "openai-codex",
            "codex",
            "google",
            "google-key",
            "google-vertex",
            "google-vertex-key",
            "google-vertex-sa",
        )

    def _warm_sticky_credential_id(
        self, rows: list[StoredCredential], provider: str, session_id: str
    ) -> int | None:
        """Return a still-warm in-process sticky row for non-wire-affinity providers."""
        if self._uses_wire_affinity_lifetime(provider):
            return None
        storage = self._storage_id(provider)
        key = (storage, session_id)
        cid = self._sticky.get(key)
        if cid is None:
            return None
        success_at = getattr(self, "_sticky_success_at", None)
        if not isinstance(success_at, dict):
            return None
        ts = success_at.get(key)
        if ts is None or (time.monotonic() - ts) >= self._WARM_STICKY_TTL_S:
            return None
        return cid if any(row.id == cid for row in rows) else None

    def record_account_success(
        self,
        provider: str,
        session_id: str | None,
        access: OAuthAccess | None,
        request: "ChatRequest",
        hint: "CacheAffinityHint",
        sent_at_ms: int,
        sent_monotonic: float,
    ) -> None:
        if not session_id or access is None or access.account_created_at <= 0:
            return
        self._account_affinity_store().record(
            session_id,
            self._storage_id(provider),
            access.credential_id,
            access.account_created_at,
            request.model.model_id,
            hint,
            sent_at_ms=sent_at_ms,
            sent_monotonic=sent_monotonic,
        )
        self.record_warm_sticky_success(provider, session_id, access.credential_id)

    def _base_selection_order(
        self,
        rows: list[StoredCredential],
        provider: str,
        session_id: str | None,
        *,
        model_id: str = "",
    ) -> list[StoredCredential]:
        """Stickiness, then a usage-ranked per-session pick, then round-robin.

        ``provider`` arrives already normalized by :meth:`_selection_order`,
        its only caller. ``model_id`` names the model the request will run so
        the usage ranking can ignore tier caps that do not gate it.
        """
        if not rows:
            return []
        from local_operator.providers.account_policy import reset_ranked_ids

        candidates = self._reset_candidates(rows, provider, model_id)
        by_id = {row.id: row for row in rows}
        allowed = {
            candidate.account_id for candidate in candidates if candidate.state != "depleted"
        }
        rows = [row for row in rows if row.id in allowed]
        if not rows:
            return []
        tie_order = None
        if not session_id:
            # Non-session callers retain round-robin among eligible siblings;
            # a conversation policy cannot repeatedly bind an anonymous caller.
            provider_key = f"{provider}:any"
            start = self._round_robin.get(provider_key, 0) % len(rows)
            self._round_robin[provider_key] = start + 1
            return record_order(rows[start:] + rows[:start], "round_robin")
        eligible_ids = reset_ranked_ids(candidates, session_id, tie_order=tie_order)
        anchored_id = self._affinity_credential_id(rows, provider, session_id, model_id)
        if anchored_id is not None:
            return record_order(
                [by_id[anchored_id], *(row for row in rows if row.id != anchored_id)],
                "affinity",
                fallback_basis="affinity_fallback",
            )
        tentative = self._tentative_credential_id(rows, provider, session_id)
        if tentative is not None:
            return record_order(
                [by_id[tentative], *(row for row in rows if row.id != tentative)],
                "request_pick",
                fallback_basis="request_fallback",
            )
        warm_sticky = self._warm_sticky_credential_id(rows, provider, session_id)
        if warm_sticky is not None:
            return record_order(
                [by_id[warm_sticky], *(row for row in rows if row.id != warm_sticky)],
                "affinity",
                fallback_basis="affinity_fallback",
            )
        # Outside the one-request boundary, a pointer is not successful
        # inference and cannot turn expiry into indefinite account binding.
        from local_operator.providers.account_affinity import current_selection_policy

        policy = current_selection_policy() or getattr(
            self, "_account_selection_policy", "reset-soonest"
        )
        if policy == "reset-soonest":
            return record_order([by_id[cid] for cid in eligible_ids], "reset_rank")
        # Eligibility precedes EVERY preference, including fair spread.
        # Preserve reserve as last resort rather than inventing a hard ban.
        ordered = []
        for states in (("healthy", "unknown"), ("reserve",)):
            ids = {candidate.account_id for candidate in candidates if candidate.state in states}
            group = [row for row in rows if row.id in ids]
            if not group:
                continue
            ordered.extend(
                self._usage_ranked_order(group, provider, session_id, model_id, tie_order=tie_order)
                if policy == "headroom"
                else (
                    sorted(group, key=lambda row: tie_order[row.id])
                    if tie_order is not None
                    else self._hash_order(sorted(group, key=lambda row: row.id), session_id or "")
                )
            )
        return record_order(ordered, "headroom_rank" if policy == "headroom" else "fair_hash")

    def _reset_candidates(
        self, rows: list[StoredCredential], provider: str, model_id: str
    ) -> list["ResetCandidate"]:
        """Each row's cached usage verdict — THE eligibility evidence of the pick.

        One builder for both readers: :meth:`_base_selection_order` drops the
        ``depleted`` rows from inference selection, and :meth:`quota_eligibility`
        explains an empty selection from the very same verdicts, so the reason a
        peer is told can never disagree with the reason the pick came back empty.
        """
        from local_operator.providers.account_policy import (
            ResetCandidate,
            reset_candidate,
        )

        try:
            now_ms = self._now_ms()
            return [
                reset_candidate(
                    row.id,
                    self._cached_usage_report(row, provider),
                    model_id,
                    now_ms,
                    max_age_ms=self._usage_pick_max_age_ms,
                )
                for row in rows
            ]
        except Exception:
            # Cache failure is unknown evidence, not an account outage.
            # Keep the existing fail-open contract for optional readers.
            logger.debug("account pick: cached evidence unavailable", exc_info=True)
            return [ResetCandidate(row.id) for row in rows]
        finally:
            if self._usage_cache is not None:
                try:
                    self._usage_cache.close()
                except Exception:  # noqa: BLE001 -- releasing a handle can never fail a resolve
                    logger.debug("account pick: cache close failed", exc_info=True)

    def quota_eligibility(
        self,
        provider: str,
        model_id: str,
        *,
        exclude_credential_ids: Collection[int] | None = None,
    ) -> "QuotaEligibility":
        """Why each enabled row is (not) servable for ``model_id``, on quota grounds.

        WHY (2026-10-28, remote quota follow-up): the mesh broker explained an
        empty resolve from the persisted SQL blocks alone, but the selector also
        drops rows whose cached usage says ``depleted``. Once one block timer
        lapsed while the usage evidence still said spent, every login was
        unusable for quota and a borrower was told ``no_local_credential`` —
        "nothing is signed in here", cached with a re-login remedy — for a pool
        that heals on its own. This read answers from the SAME two gates the
        selection applies (:meth:`is_blocked_for_model`'s remainder and
        :meth:`_reset_candidates`' verdict), so it adds no quota policy.

        ``exclude_credential_ids`` are the rows the caller's resolve hid (a
        holder's approval scope, its own resting rows): they were never
        candidates, so they neither explain nor contradict the empty answer.
        Read-only: nothing is blocked, demoted, pinned or written.

        THE SAME ROW SOURCE AS THE PICK (#3108 review n1): a local provider resolves
        only its ACTIVE endpoint row (``_usable_key_rows``), so that is the row read
        here; reading every stored row would explain the empty pick from rows the
        pick never considered.
        """
        from local_operator.providers.local import LOCAL_PROVIDER_IDS, resolve_base_url

        hidden = set(exclude_credential_ids or ())
        if provider in LOCAL_PROVIDER_IDS:
            selected = self.active_local_credential(provider, resolve_base_url(provider))
            candidates = [selected] if selected is not None else []
        else:
            candidates = self.list_credentials(provider)
        rows = [row for row in candidates if row.id not in hidden]
        # The storage spelling, as ``_selection_order`` hands the selector: the
        # usage cache is keyed by it, so an alias would read every row as unknown.
        storage = self._storage_id(provider)
        verdicts = {c.account_id: c for c in self._reset_candidates(rows, storage, model_id)}
        now_ms = self._now_ms()
        facts: list[RowQuotaFact] = []
        for row in rows:
            blocked_ms = int(self.blocked_remaining_ms(row.id, provider, model_id))
            verdict = verdicts.get(row.id)
            depleted = verdict is not None and verdict.state == "depleted"
            reopens = verdict.reopens_at_ms if depleted and verdict is not None else None
            facts.append(
                RowQuotaFact(
                    credential_id=row.id,
                    blocked_ms=blocked_ms,
                    usage_state=verdict.state if verdict is not None else "unknown",
                    usage_depleted_reopens_ms=(
                        max(0, reopens - now_ms) if reopens is not None else None
                    ),
                )
            )
        return QuotaEligibility(rows=tuple(facts))

    @staticmethod
    def _hash_order(rows: list[StoredCredential], session_id: str) -> list[StoredCredential]:
        """The per-session rotation: ``crc32(session_id) % len(rows)``.

        Deterministic in the session id so a session that re-resolves before
        it has a sticky account meets the same order, and spread across
        sessions so concurrent starts do not stampede one row.
        """
        if not rows:
            return []
        index = zlib.crc32(session_id.encode("utf-8")) % len(rows)
        return rows[index:] + rows[:index]

    def _usage_cache_store(self) -> "UsageCacheStore | None":
        """The shared usage cache handle; ``None`` when it cannot be built.

        Probed once: a cache that failed to construct once will fail again,
        and a store that re-tried on every resolve would pay the failure on
        each. The same contract as ``ModelConfigurator._usage_cache_store``
        -- a missing cache is a permanent miss, never an error. The handle
        opens its SQLite connection lazily and :meth:`_usage_ranked_order`
        closes it again after each ranking, so between first resolves this
        store holds no file descriptor for it (see that method).
        """
        if not self._usage_cache_probed:
            self._usage_cache_probed = True
            try:
                from local_operator.providers.usage_cache import UsageCacheStore

                # Selection reads cached evidence only. Bind the optional reader
                # to THIS credential root, never an ambient machine's cache, and
                # do not create a DB while merely resolving/inspecting an account.
                # The default auth/cache files are siblings; explicit roots keep
                # the same relationship. A supplied warmer handle remains reused.
                # Immutable display snapshots skip committed WAL and can rank
                # a spent account as healthy. SQL-ro routing must see committed
                # frames; SQLite coordination sidecars remain possible here.
                self._usage_cache = UsageCacheStore(
                    self._db_path.parent / "usage_cache.db", read_only=True, wal_aware=True
                )
            except Exception:  # noqa: BLE001 -- no cache = hash order, never fatal
                logger.debug("usage pick: cache unavailable", exc_info=True)
                self._usage_cache = None
        return self._usage_cache

    def _cached_remaining_fraction(
        self, row: StoredCredential, provider: str, model_id: str, now_ms: int
    ) -> float | None:
        """Numeric view retained for callers; paid balances have no fraction."""
        health = self._cached_quota_health(row, provider, model_id, now_ms)
        return health.remaining_fraction if health is not None else None

    def _cached_usage_report(self, row: StoredCredential, provider: str) -> "UsageReport | None":
        """Cached quota verdict, preserving definite usability without a fraction.

        ``None`` is UNKNOWN, not zero: no report, an unparseable one, one
        older than :data:`USAGE_PICK_MAX_REPORT_AGE_MS`, or a report whose
        windows carry neither a measurable fraction nor definite payable
        capacity. The caller keeps unknown neutral without treating a healthy
        absolute wallet as unknown or fabricating its remaining percentage.

        TWO sources feed this, and the newer report wins. The per-account
        preflight row is keyed exactly as the message-boundary preflight
        builds it (``ModelConfigurator._cached_account_usage``): the storage
        provider id plus the row's email, else account id, else ``cred:<id>``.
        But that row is only ever written while ``retry.usageAwareFallback``
        is on, which is NOT the shipped default -- with the reactive path
        off, the only usage the cache holds is the warmer's per-provider
        payload (``/usage`` and the TUI's background warm), whose reports
        carry ``identity``. Reading only the preflight row made this pick a
        silent no-op on a stock config, so the warmer payload is sliced per
        account too (:meth:`UsageCacheStore.latest_account_report`), matched
        on every label an enumerator might have attached to the row.

        Only OAuth rows carry an identity; an API-key row is keyed by a hash
        of its secret on the preflight side, and re-deriving that here would
        put the secret on a read path that never needed it, so key rows are
        simply unknown. The health reduction is the same one the reactive
        path uses (:func:`usage_health`): shared windows always count, a
        tier-scoped cap counts only when ``model_id`` is in that tier, and an
        enabled extra-usage meter supersedes the plan windows.
        """
        if row.credential_type != "oauth":
            return None
        cache = self._usage_cache_store()
        if cache is None:
            return None
        from local_operator.providers.usage import UsageReport
        from local_operator.providers.usage_cache import account_preflight_key

        data = row.data
        identity = data.get("email") or data.get("account_id") or f"cred:{row.id}"
        candidates: list[UsageReport] = []
        reports = cache.get(account_preflight_key(provider, str(identity)), include_expired=True)
        if reports:
            candidates.append(reports[0])
        # The warmer labels an account by whichever of these its enumerator
        # found first (``list_oauth_accesses`` vs ``list_oauth_identities``
        # differ on the identity_key fallback), so offer every spelling.
        labels = {
            str(value)
            for value in (data.get("email"), data.get("account_id"), row.identity_key)
            if value and not str(value).startswith("oauth:")
        }
        labels.add(f"cred:{row.id}")
        warmed = cache.latest_account_report(provider, labels)
        if warmed is not None:
            candidates.append(warmed)
        # A report that measures nothing cannot describe the account, however
        # fresh it is. The warmer's first failure for a never-seen account
        # (``_mark_account_failure`` with no last-good) is exactly that: a
        # stub stamped ``now`` with an empty ``limits``. Letting it win the
        # recency contest below would mask a slightly older real preflight
        # report and rank a 95%-used account as neutral (review round 2, F7).
        candidates = [
            r
            for r in candidates
            if any(limit.amount.fraction() is not None or limit.paid_usable() for limit in r.limits)
        ]
        if not candidates:
            return None
        report = max(candidates, key=lambda r: r.fetched_at)
        if report.fetched_at <= 0:
            return None
        return report

    def _cached_quota_health(
        self, row: StoredCredential, provider: str, model_id: str, now_ms: int
    ) -> "QuotaHealth | None":
        from local_operator.providers.usage import usage_health

        report = self._cached_usage_report(row, provider)
        if report is None or report.fetched_at > now_ms:
            return None
        if now_ms - report.fetched_at > self._usage_pick_max_age_ms:
            # Past the age cutoff a report is still a lower bound on usage as
            # long as none of its measured windows has rolled over since it
            # was fetched -- and a window that reset between then and now
            # carries a ``resets_at_ms`` in the past, so "every reset is still
            # ahead" is exactly that test. A window with no reset timestamp
            # cannot be vouched for, so it makes the whole report unknown.
            # A paid wallet can change independently of a future plan reset.
            # Never vouch for stale credits with the included window's horizon.
            if any(limit.paid_usable() for limit in report.limits):
                return None
            measured = [limit for limit in report.limits if limit.amount.fraction() is not None]
            if not measured or any(
                limit.resets_at_ms is None or limit.resets_at_ms <= now_ms for limit in measured
            ):
                return None
        health = usage_health(report, model_id, now_ms=now_ms)
        return health if health.state != "unknown" else None

    def _usage_ranked_order(
        self,
        rows: list[StoredCredential],
        provider: str,
        session_id: str | None,
        model_id: str,
        *,
        tie_order: Mapping[int, int] | None = None,
    ) -> list[StoredCredential]:
        """Least-loaded first, ties broken by the per-session hash.

        WHY. Account choice used to be ``crc32(session_id) % n`` alone --
        uniform over sessions, blind to how full each account already is.
        With five OAuth accounts and ~16 concurrent sessions plus their
        subagents, three accounts sat at 65-99% of their 5-hour window while
        two sat at 6% and 29%, and sessions kept being told "All 5 OAuth
        credentials unusable" because the hash kept landing new work on the
        rows that were already spent. The REACTIVE usage-aware path
        (``ModelConfigurator.preflight_usage``) only moves a session once its
        account is at the reserve threshold; by then the skew exists. This is
        the PROACTIVE half: it runs once, at the moment a session first binds
        to an account, and steers that binding toward headroom.

        HOW. Every row's remaining shared fraction is read from the cache
        (:meth:`_cached_quota_health`, no network). The rows within
        ``tolerance`` of the best-known remaining fraction form a bucket of
        "equally good" accounts; unknown rows join the bucket as neutral
        members, since no evidence is not evidence against. The bucket is
        rotated by the session hash -- the same rotation the plain order
        applied to the whole pool -- so a burst of sessions and subagents
        starting together spread across the bucket instead of herding onto
        one row. Rows known to be worse follow, best first.

        STICKINESS is untouched: the caller only reaches here without a
        sticky, and the winner is pinned by ``_resolve`` exactly as before,
        so a session never moves mid-conversation (the provider's prompt
        cache is per account, and moving would rewrite the whole prefix).

        FAIL OPEN. Any exception, a missing cache, or a pool with nothing
        known collapses to the pre-existing hash order, unchanged -- the pick
        may be no worse than it was before this existed.

        The cache connection is CLOSED after every ranking rather than held
        for the store's life. A ranking happens once per session per provider
        (plus a re-pick after a demotion), so reopening costs a few
        milliseconds a handful of times, whereas holding it would add a
        second SQLite connection (three descriptors with WAL sidecars) to
        every ``AuthStore`` -- and the test suite, which builds hundreds of
        stores per worker and does not always close them, hit ``EMFILE``
        under the default 256-descriptor limit the first time it did.
        """
        from local_operator.providers.account_affinity import current_selection_policy

        def spread(group: list[StoredCredential]) -> list[StoredCredential]:
            if tie_order is not None:
                ranks = tie_order
                return sorted(group, key=lambda row: ranks[row.id])
            return self._hash_order(group, session_id or "")

        fallback = spread(rows)
        enabled = current_selection_policy() == "headroom" or self._usage_aware_pick
        if not enabled or len(rows) < 2:
            return fallback
        try:
            now_ms = self._now_ms()
            health = {r.id: self._cached_quota_health(r, provider, model_id, now_ms) for r in rows}
            remaining = {
                cid: h.remaining_fraction if h is not None else None for cid, h in health.items()
            }
            usable = any(
                h is not None and h.state in ("healthy", "reserve") for h in health.values()
            )
            known = [v for v in remaining.values() if v is not None]
            if not known and not usable:
                return fallback
            best = max(known, default=0.0)
            floor = best - self._usage_pick_tolerance
            bucket: list[StoredCredential] = []
            rest: list[StoredCredential] = []
            for r in rows:
                value = remaining[r.id]
                # DELIBERATE: an unknown row outranks a known-worse one. It
                # joins the bucket beside the best-known rows rather than
                # sorting behind a row that is provably 30% full, because a
                # missing report is most often a cold cache or a window that
                # just reset -- and penalising an account for the absence of
                # data is how a fresh login gets starved by its own silence.
                # Absolute paid headroom is definite usability, not a synthetic
                # fraction. Keep unknown neutral, but a known spent row cannot
                # tie with a definitely usable wallet even if all fractions=0.
                verdict = health[r.id]
                depleted = verdict is not None and verdict.state == "depleted"
                (
                    bucket
                    if (not (usable and depleted) and (value is None or value >= floor))
                    else rest
                ).append(r)
            # Stable sort: rows with equal remaining keep the store's row
            # order, which is the order the hash fallback also assumes.
            rest.sort(key=lambda r: -(remaining[r.id] or 0.0))
            ordered = spread(bucket) + rest
            logger.debug(
                "usage pick: %s session=%s model=%s remaining=%s -> %s",
                provider,
                session_id,
                model_id or "-",
                {cid: (None if v is None else round(v, 3)) for cid, v in remaining.items()},
                [r.id for r in ordered],
            )
            return ordered
        except Exception:  # noqa: BLE001 -- a ranking failure must never block a resolve
            logger.debug("usage pick: ranking failed; hash order", exc_info=True)
            return fallback
        finally:
            if self._usage_cache is not None:
                try:
                    self._usage_cache.close()
                except Exception:  # noqa: BLE001 -- releasing a handle can never fail a resolve
                    logger.debug("usage pick: cache close failed", exc_info=True)

    def _set_sticky(self, provider: str, session_id: str | None, credential_id: int | None) -> None:
        if not session_id:
            return
        provider = self._storage_id(provider)
        boundary = getattr(self, "_account_request_boundaries", {}).get(session_id)
        if boundary is not None:
            if credential_id is None:
                boundary.picks.pop(provider, None)
            else:
                boundary.picks[provider] = credential_id
        if credential_id is None:
            self._sticky.pop((provider, session_id), None)
            success_at = getattr(self, "_sticky_success_at", None)
            if isinstance(success_at, dict):
                success_at.pop((provider, session_id), None)
        else:
            self._sticky[(provider, session_id)] = credential_id

    def session_credential_id(self, provider: str, session_id: str | None) -> int | None:
        """The credential ``session_id`` is sticky to for ``provider``, if any.

        The read half of :meth:`pin_session_credential`. The quota preflight
        captures this BEFORE its boundary walk resolves anything, because the
        walk's own resolve pins the session to whatever row it lands on — so
        "is the account under verdict the one this session is transacting
        on?" can only be answered from a reading taken ahead of the walk. Same
        storage-id normalisation as the write, so an alias and its base agree.
        """
        if not session_id:
            return None
        return self._sticky.get((self._storage_id(provider), session_id))

    def release_session_credential(self, provider: str, session_id: str | None) -> None:
        """Release a tentative selection, never invalidate a successful lease.

        The public clear beside :meth:`pin_session_credential`. Needed by the
        quota preflight when it demotes a row the session was only just pinned
        to by the walk's own resolve (a fresh pick, nothing cached on it yet):
        the cascade keeps a demoted STICKY row in service on purpose (see
        ``_usable_key_rows``), so without dropping the pin the re-resolve would
        hand back the very row the walk is trying to move off. A no-op without
        a session id, like the write it mirrors.
        """
        # This is the preflight's tentative-pointer seam, not proof that a
        # previously successful compatible cache lease became invalid.
        self._set_sticky(provider, session_id, None)

    def pin_session_credential(
        self, provider: str, session_id: str | None, credential_id: int
    ) -> None:
        """Point a session's sticky selection at ``credential_id``.

        The public half of :meth:`_set_sticky`, for callers that have just
        PROBED an account inside the active request boundary. The boundary
        keeps that request coherent with its quota verdict; an unscoped
        diagnostic pointer is neither a future request plan nor a cache lease.
        Quota-aware preflight re-checks blocked siblings one by one; without
        pinning, the cascade's round-robin /
        stickiness could hand the request to a different row than the one
        whose usage was just read, and the session would keep failing on an
        account the recovery walk had already judged. A no-op without a
        session id, like the sticky write it wraps."""
        self._set_sticky(provider, session_id, credential_id)

    def _usable_key_rows(
        self,
        provider: str,
        credential_type: str,
        source: str | None,
        *,
        ignore_demotions: bool = False,
        model_id: str = "",
        session_id: str | None = None,
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
    ) -> list[StoredCredential]:
        # ``model_id`` scopes the block filter: an account blocked only for a
        # model family (a spent scoped weekly cap) still serves every other
        # family, so a resolve that names a different model must see the row.
        from local_operator.providers.local import LOCAL_PROVIDER_IDS, resolve_base_url

        if provider in LOCAL_PROVIDER_IDS:
            selected = self.active_local_credential(provider, resolve_base_url(provider))
            candidates = [selected] if selected is not None else []
        else:
            candidates = self.list_credentials(provider)
        rows = [
            r
            for r in candidates
            if r.credential_type == credential_type
            and not self.is_blocked_for_model(r.id, provider, model_id)
        ]
        if source is not None:
            rows = [r for r in rows if r.data.get("source") == source]
        if exclude_keys or exclude_credential_ids:
            # Rows the CALLER already saw rejected are hidden from THIS resolve
            # alone: nothing is blocked, demoted or repointed, so the pick comes
            # back exactly as it went in for every other resolver. This is the
            # read-only half of "an isolated errand may serve ITSELF from a
            # sibling" — the write half (blocking the failing row) belongs to
            # the turn's rotation, not to decoration.
            #
            # BOTH identifiers, because neither alone is sufficient. A bearer
            # string does not survive a refresh: an OAuth row whose token the
            # concurrent turn rotated between the errand's resolve and its retry
            # would escape a key-only exclusion and be served again, which is
            # the whole failure this exclusion exists to prevent. And an id
            # alone cannot cover a store tier that produces a bearer without a
            # row behind it (env/legacy keys resolve with no credential id).
            excluded_ids = set(exclude_credential_ids or ())
            rows = [
                r
                for r in rows
                if r.id not in excluded_ids
                and not any(self._row_matches_key(r, k) for k in (exclude_keys or ()))
            ]
        # Drop demoted rows from the TIER, not merely sort them last, when some
        # other credential is still reachable.
        #
        # Ordering alone is not enough here, because the cascade is a sequence
        # of tiers and a tier is consulted whole: an OAuth row, or an api_key
        # row with `source="login"`, wins its tier before a row in a later tier
        # is ever looked at. So a demoted row that is ALONE in its tier kept
        # winning the cascade -- and `rotate_sibling` kept reporting that a
        # sibling existed, which told the driver rotation was progressing while
        # the same failing bearer came back every time. A healthy credential one
        # tier down never received a single request.
        #
        # Dropping is safe WITHOUT a "is anything else reachable?" guard, and
        # deliberately has none. Such a guard could only count database ROWS,
        # while the cascade also resolves from the env var (tier 5) and the
        # fallback resolver (tier 7), which are not rows: a demoted lone stored
        # row would then never yield, and an exported ANTHROPIC_API_KEY beside a
        # signed-in account became unreachable where it used to be the fallback.
        #
        # The safety net for the resulting empty tier is the second pass at the
        # end of :meth:`_resolve`: if demotions are the ONLY reason the whole
        # cascade came back empty, it resolves once more with
        # ``ignore_demotions``, so a demoted lone row is still served rather
        # than reported as no credential at all. ``_selection_order``'s
        # all-demoted branch cannot be that net: on the first pass this filter
        # runs ahead of it and hands it an empty list, and on the second pass
        # the net has already fired -- that is what suppressed this filter.
        demoted = set() if ignore_demotions else self._active_demotions(provider)
        if demoted:
            # Every row in THIS tier is demoted: yield the tier so the cascade
            # moves on to whatever comes next -- another tier, the env var, or
            # the resolver -- and, if nothing else serves, the second pass at
            # the end of :meth:`_resolve` clears the marks together and
            # re-resolves (the sticky then wins as usual). Judged on the RAW
            # rows, BEFORE the sticky exemption below, and it has to be: run
            # after it, an all-demoted tier with a sticky inside came back as
            # the one sticky row, ``_selection_order`` read that one-row tier
            # as "all demoted" and cleared only the sticky's mark -- an
            # outage's marks then decayed asymmetrically and every other
            # session's fresh pick skewed onto the sticky's account for the
            # rest of the TTL. The stale-marks rule is about the tier, and
            # stickiness must not change what "the whole tier" means.
            if all(r.id in demoted for r in rows):
                return []
            # The session's STICKY row survives the drop (a BLOCKED sticky does
            # not: the block filter above ran first and blocks are verdicts
            # that the account cannot serve). A demotion is a preference about
            # where NEW picks go; it is never a reason to move a session that
            # is already transacting on the account. The provider's prompt
            # cache is per account, so moving a live conversation rewrites its
            # whole prefix (150-500k tokens at cache-write price) to buy
            # nothing — the sibling has never seen it. Measured on this host:
            # 374 such moves in 30h, 102M cache-write tokens, ~38% of every
            # Anthropic cache write, most of them 2-70s after a full cache hit
            # in the same conversation. The marks are process-wide, so this
            # exemption is also what keeps ANOTHER session's demotion of this
            # account from evicting a sibling session mid-conversation on it.
            # A session whose OWN request 529'd still moves: ``rotate_sibling``
            # clears that session's sticky for a server fault before the mark
            # is consulted, so the exemption finds nothing to keep. The
            # reactive quota path already keeps the warm-account promise
            # (``rotate_sibling``: "sticky preserved" on a usage 429); this is
            # the same rule applied to the preference marks.
            #
            # Only a compatible, success-derived lease earns this exemption;
            # a tentative preflight pointer cannot preserve an account forever.
            sticky_id = self._affinity_credential_id(rows, provider, session_id, model_id)
            tentative_id = self._tentative_credential_id(rows, provider, session_id)
            return [r for r in rows if r.id not in demoted or r.id in {sticky_id, tentative_id}]
        return rows

    def oauth_locations_for_default(self, provider: str) -> tuple[str, ...]:
        """Local OAuth evidence for model previews; never refresh or move accounts."""

        def can_refresh_vertex(data: dict[str, Any]) -> bool:
            # Cloud access tokens typically expire between turns. A stored
            # refresh path still identifies the tier; it does not prove the
            # grant will refresh. Dispatch alone can make that decision.
            if provider != "google-vertex":
                return False
            if data.get("auth_mode") == "service_account":
                fields = (data.get("client_email"), data.get("private_key"))
            else:
                fields = (data.get("refresh") or data.get("refresh_token"),)
            return all(isinstance(field, str) and bool(field.strip()) for field in fields)

        if self.override_keys(provider):
            return ()
        return tuple(
            str(row.data.get("location") or "")
            for row in self._usable_key_rows(provider, "oauth", source=None)
            if not self._grant_dead_at(row.data)
            and not self._family_moved_at(row.data)
            and (not self._needs_refresh(row.data) or can_refresh_vertex(row.data))
        )

    # -- the cascade ---------------------------------------------------------

    async def get_api_key(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
        offload_static_key: bool = False,
    ) -> str | None:
        """Resolve the API key for ``provider`` via the 7-step cascade.

        ``read_only`` makes the resolve decide nothing about routing — see
        :meth:`_resolve`. ``model_id`` names the model the request will run,
        so model-family-scoped quota blocks (see
        :meth:`is_blocked_for_model`) only exclude the accounts that cannot
        serve THAT model. ``exclude_keys`` / ``exclude_credential_ids`` hide
        the rows they name from THIS resolve alone — see :meth:`_resolve`.
        """
        key, _row = await self._resolve(
            provider,
            session_id,
            force_refresh=force_refresh,
            read_only=read_only,
            model_id=model_id,
            exclude_keys=exclude_keys,
            exclude_credential_ids=exclude_credential_ids,
            offload_static_key=offload_static_key,
        )
        return key

    async def get_oauth_access(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
        persisted_kinds: frozenset[str] | None = None,
        local_oauth_only: bool = False,
    ) -> OAuthAccess | None:
        """The identity-carrying record for wire clients.

        Returns :class:`OAuthAccess` for whichever credential the cascade
        picks — ``kind == "oauth"`` with account/org identity when an OAuth
        row wins, ``kind == "api_key"`` otherwise. Runtime/config overrides
        deliberately short-circuit to ``None`` (they aim at gateways where
        stored identity does not apply).

        ``read_only`` resolves without blocking a credential or moving session
        stickiness, for a decorative call running beside a live turn — see
        :meth:`_resolve` and
        :attr:`~local_operator.harness.types.ChatRequest.isolated`.
        ``exclude_keys`` / ``exclude_credential_ids`` hide the rows they name
        from THIS resolve alone — see :meth:`_resolve`.
        ``persisted_kinds`` opts into the existing stored-row-only cascade. A
        broker hiding owner rows must reach an eligible stored API key rather
        than stop at an ambient winner that its safety backstop must discard.
        None preserves the ordinary cascade, including override short-circuiting.
        ``local_oauth_only`` is for automatic advisory work: use an already
        fresh local bearer, never refresh it, borrow, or move session routing.
        """
        if persisted_kinds is None and (
            self._runtime_overrides.get(provider) or self._config_overrides.get(provider)
        ):
            return None
        if local_oauth_only:
            if self.override_keys(provider):
                return None  # An explicit gateway is not consent for a public OAuth route.
            persisted_kinds = frozenset({"oauth"})
            read_only = True
        # An inherited ContextVar value is a shared object, not a deep copy.
        # Give EACH getter a collector so nested provider lookups or parallel
        # getters under one opt-in cannot overwrite the returning row's rank.
        # Ordinary callers remain unobserved; no selector is invoked twice.
        with capture_selection(enabled=selection_active()):
            key, row = await self._resolve(
                provider,
                session_id,
                force_refresh=force_refresh,
                read_only=read_only,
                model_id=model_id,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
                persisted_kinds=persisted_kinds,
                local_oauth_only=local_oauth_only,
            )
            # Refresh may skip a candidate and re-read the successful row. Bind
            # its creation stamp, not a mutable pointer or a fresh ranking read.
            reason = selected_reason(row)
        if key is None:
            return None
        selection = (
            SelectionExplanation(credential_identity(row) if row is not None else None, reason)
            if reason is not None
            else None
        )
        if row is not None and row.credential_type == "oauth":
            data = row.data
            return OAuthAccess(
                access_token=key,
                credential_id=row.id,
                account_id=data.get("account_id"),
                email=data.get("email"),
                org_id=data.get("org_id"),
                api_endpoint=data.get("api_endpoint"),
                kind="oauth",
                raw=data,
                account_created_at=row.created_at,
                account_ref=self._account_ref_for_row(row),
                selection=selection,
            )
        from local_operator.providers.local import LOCAL_PROVIDER_IDS

        # Carry the endpoint with the selected key. Re-reading configuration at
        # dispatch alone cannot detect a change between selection and dispatch.
        endpoint = (
            row.data.get("endpoint") if row is not None and provider in LOCAL_PROVIDER_IDS else None
        )
        return OAuthAccess(
            access_token=key,
            credential_id=row.id if row is not None else 0,
            kind="api_key",
            api_endpoint=endpoint if isinstance(endpoint, str) else None,
            account_created_at=row.created_at if row is not None else 0,
            account_ref=self._account_ref_for_row(row) if row is not None else None,
            selection=selection,
        )

    async def get_catalogue_access(
        self, provider: str, *, eligible_credential_ids: Collection[int] | None = None
    ) -> OAuthAccess | None:
        """A credential for READING a provider catalogue, not routing inference.

        Inference selection deliberately excludes quota-depleted accounts. Model
        discovery must not inherit that decision: an exhausted account can still
        have a valid OAuth grant and a provider-published model list. Hiding that
        list made a signed-in provider look completely empty.

        Keep the cascade's credential precedence (runtime/config override, OAuth,
        login key, environment, other stored key), but do not read usage, rank or
        repoint accounts, clear demotions, or block a credential on failure. A
        transient refresh error degrades to the next eligible credential; a
        provider-declared dead grant is never sent. Successful token rotation is
        still persisted because discarding a single-use refresh token would break
        the account, not protect it.

        ``eligible_credential_ids`` is a restrictive owner-row allowlist for
        metadata-only mesh catalogue reads. It is applied before any refresh and
        disables ambient/unscoped fallback tiers; None preserves local behavior.
        It must never be used to return a bearer to a remote catalogue requester.
        """
        provider = self._storage_id(provider)
        if provider == "google-ai-ultra":
            return None  # Its fixed catalogue does not need or return a grant.
        # A mesh catalogue is read with already-approved OWNER row identities.
        # Filter before refresh, not after bearer selection: a denied login must
        # never incur an IdP request. Ambient keys cannot satisfy a row-scoped
        # request. None retains the ordinary local catalogue cascade unchanged.
        eligible = (
            frozenset(eligible_credential_ids) if eligible_credential_ids is not None else None
        )
        override = self._runtime_overrides.get(provider) or self._config_overrides.get(provider)
        if override and eligible is None:
            return OAuthAccess(access_token=override, credential_id=0, kind="api_key")

        key_fn = self._oauth_key_fn(provider)
        oauth_rows = [
            row
            for row in self.list_credentials(provider)
            if row.credential_type == "oauth" and (eligible is None or row.id in eligible)
        ]
        for row in oauth_rows:
            try:
                creds = await self._ensure_oauth_fresh(row)
            except AuthStoreError:
                continue
            key = key_fn(creds) if key_fn else creds.get("access")
            if key:
                current = self.get_credential(row.id) or row
                data = current.data
                return OAuthAccess(
                    access_token=key,
                    credential_id=current.id,
                    account_id=data.get("account_id"),
                    email=data.get("email"),
                    org_id=data.get("org_id"),
                    api_endpoint=data.get("api_endpoint"),
                    kind="oauth",
                    raw=data,
                    account_created_at=current.created_at,
                    account_ref=self._account_ref_for_row(current),
                )

        # Preserve the ordinary cascade's API-key tiers and environment fallback.
        # Iterating stored rows directly is intentional: `_usable_key_rows` also
        # applies inference blocks, which are unrelated to catalogue authorization.
        for source in ("login", None):
            for row in self.list_credentials(provider):
                if row.credential_type != "api_key" or (
                    eligible is not None and row.id not in eligible
                ):
                    continue
                if (source == "login") != (row.data.get("source") == "login"):
                    continue
                key = row.data.get("key")
                if key:
                    return OAuthAccess(
                        access_token=key,
                        credential_id=row.id,
                        kind="api_key",
                        account_created_at=row.created_at,
                        account_ref=self._account_ref_for_row(row),
                    )
            if source == "login" and eligible is None:
                env_key = self._env_api_key(provider)
                if env_key:
                    return OAuthAccess(access_token=env_key, credential_id=0, kind="api_key")

        if eligible is not None:
            return None
        resolver = self._fallback_resolvers.get(provider)
        fallback = resolver(provider) if resolver is not None else None
        if fallback:
            return OAuthAccess(access_token=fallback, credential_id=0, kind="api_key")
        return None

    async def list_oauth_accesses(self, provider: str) -> list[OAuthAccess]:
        """EVERY logged-in OAuth account for ``provider``, each one refreshed.

        :meth:`get_oauth_access` answers "which account will the next request
        run as", and that is the right question for the wire. It is the wrong
        question for a usage report: quota is per account, so a user with two
        accounts on one provider has two answers and the cascade can only ever
        return one of them. Worse, with no ``session_id`` the cascade's
        selection order ROUND-ROBINS, so the single account that got reported
        was not even stable between refreshes.

        Four differences from the cascade, all deliberate, and all the same
        principle: routing decisions must not become reporting decisions.

        - **Blocked credentials are INCLUDED.** ``_usable_key_rows`` drops rows
          under a backoff, which is right for "where do I send this request"
          and exactly wrong here — the commonest reason a credential is blocked
          is that it ran out of quota, so the account a user most needs to see
          on a usage screen was the one guaranteed to be missing from it. Its
          exhausted window IS the explanation for the block.
        - **Stable order, by row id.** Enumeration must not depend on which
          request happened last, or a list of accounts reshuffles itself while
          the user is reading it.
        - **No stickiness.** ``_set_sticky`` pins which credential a SESSION
          transacts on. Reading a quota must not repoint the session's account
          as a side effect.
        - **No blocking on refresh failure.** A routing resolve blocks a row that
          fails to refresh so it can rotate to a sibling for the request in
          hand. Here the row is simply omitted: taking a credential out of
          service is a routing decision, and a read is not entitled to make it.
          The last two are the same principle ``_resolve``'s ``read_only`` mode
          applies to a decorative REQUEST, which needs a bearer but is likewise
          not entitled to route the session.
        - **A PERMANENTLY dead grant is reported, not omitted.** Omission is
          right for a transient miss -- the caller keeps last-good numbers and
          retries -- and wrong for a grant the IdP has refused for good, which
          is a fact about the account the operator has to act on. Such a row
          comes back with ``credential_invalid=True`` and an EMPTY
          ``access_token``, so a caller that wanted a bearer still skips it
          (there is none) while a caller that wants the account's state can
          see why. This does not weaken the invariant above: reporting that a
          grant is dead is still not disabling, blocking or deleting the row.
          The verdict is taken from the row's own persisted tombstone first
          (:data:`GRANT_DEAD_AT_KEY`), so the state is reported at all — a
          live attempt can only report it while the access token is stale
          enough to need refreshing, and a dead grant whose token has not
          expired yet was exactly what used to render as a healthy login.

        Logged-out rows are still excluded — ``list_credentials`` filters on
        ``disabled_cause``, and an account the user signed out of is genuinely
        not theirs to report on.

        Overrides short-circuit for the same reason they do in
        :meth:`get_oauth_access` — they aim at a gateway, where stored identity
        does not apply.
        """
        if self._runtime_overrides.get(provider) or self._config_overrides.get(provider):
            return []
        key_fn = self._oauth_key_fn(provider)
        rows = [r for r in self.list_credentials(provider) if r.credential_type == "oauth"]
        accesses: list[OAuthAccess] = []
        for row in sorted(rows, key=lambda r: r.id):
            data = row.data if isinstance(row.data, dict) else {}
            if self._grant_dead_at(data) is not None:
                # The refusal is ALREADY on the row, so this read does not have
                # to re-earn it with a POST: a dead grant is a fact about the
                # account, and re-deriving it would be both a wasted round trip
                # and a second chance to present a revoked family's token. It is
                # also the case a live attempt cannot cover — a row whose access
                # token has not expired yet, which the old code reported as a
                # perfectly healthy login while every refresh was being refused.
                logger.info(
                    "usage: credential %s for %s has a dead grant (recorded); re-login " "required",
                    row.id,
                    provider,
                )
                accesses.append(
                    OAuthAccess(
                        access_token="",
                        credential_id=row.id,
                        account_id=data.get("account_id"),
                        email=data.get("email"),
                        org_id=data.get("org_id"),
                        api_endpoint=data.get("api_endpoint"),
                        kind="oauth",
                        raw=data,
                        credential_invalid=True,
                        account_ref=self._account_ref_for_row(row),
                    )
                )
                continue
            try:
                creds = await self._ensure_oauth_fresh(row)
            except CredentialInvalidError:
                # Terminal, so it earns a real log line rather than the debug
                # one a retryable miss gets: this state never clears on its
                # own and the user has to be told to sign in again.
                logger.info(
                    "usage: credential %s for %s has a dead grant; re-login required",
                    row.id,
                    provider,
                )
                # Re-read the row so ``access.raw`` reflects the tombstone,
                # ``grant_dead_reason``, and ``grant_dead_org_name`` that
                # ``_ensure_oauth_fresh`` just persisted on refusal.
                refreshed_row = self.get_credential(row.id)
                dead_data = (
                    refreshed_row.data
                    if refreshed_row is not None and isinstance(refreshed_row.data, dict)
                    else data
                )
                accesses.append(
                    OAuthAccess(
                        access_token="",
                        credential_id=row.id,
                        account_id=dead_data.get("account_id"),
                        email=dead_data.get("email"),
                        org_id=dead_data.get("org_id"),
                        api_endpoint=dead_data.get("api_endpoint"),
                        kind="oauth",
                        raw=dead_data,
                        credential_invalid=True,
                        account_ref=self._account_ref_for_row(row),
                    )
                )
                continue
            except RefreshUnconfirmedError as error:
                # R5: the marker state is the one the operator hits after a lost
                # response, and it was invisible here — a bare ``AuthStoreError``
                # is a debug line and an OMITTED row, so the panel said nothing
                # about an account that needs a sign-in or a moment's patience.
                # Logged at INFO with the store's own sentence, which names both
                # remedies. NOT reported as ``credential_invalid``: that flag means
                # "only a re-login clears it" and this state clears itself at the
                # marker's expiry, so publishing it as a dead grant would put
                # wrong copy in front of the user (and make the model picker drop
                # a credential that is about to work again).
                logger.info(
                    "usage: credential %s for %s has a deferred refresh; omitting (%s)",
                    row.id,
                    provider,
                    error,
                )
                continue
            except AuthStoreError:
                logger.debug(
                    "usage: credential %s for %s failed to refresh; omitting",
                    row.id,
                    provider,
                    exc_info=True,
                )
                continue
            key = key_fn(creds) if key_fn else creds.get("access")
            if not key:
                continue
            accesses.append(
                OAuthAccess(
                    access_token=key,
                    credential_id=row.id,
                    account_id=creds.get("account_id"),
                    email=creds.get("email"),
                    org_id=creds.get("org_id"),
                    api_endpoint=creds.get("api_endpoint"),
                    kind="oauth",
                    raw=creds,
                    account_ref=self._account_ref_for_row(row),
                )
            )
        return accesses

    def list_oauth_identities(self, provider: str) -> list[OAuthAccess]:
        """Stored OAuth identities for ``provider``, without minting a bearer.

        :meth:`list_oauth_accesses` is the right enumerator when a live usage
        probe needs a token, and it still omits a row whose refresh raises —
        taking a credential out of service is a routing decision, and a read
        is not entitled to make it. ``/usage`` still has to *name* that
        account: the operator is logged in, the email is on the row, and
        dropping the block is how a refresh-failed login vanished from the
        panel. This sibling never calls ``_ensure_oauth_fresh`` and never
        blocks a row. The token field is empty; callers that need a bearer
        still go through :meth:`list_oauth_accesses`.

        Identity is taken from the stored payload first (email / account_id /
        org_id) and falls back to ``identity_key`` so a row whose token blob
        is unreadable still has a label. Logged-out rows stay excluded —
        ``list_credentials`` already filters ``disabled_cause``.
        """
        if self._runtime_overrides.get(provider) or self._config_overrides.get(provider):
            return []
        rows = [r for r in self.list_credentials(provider) if r.credential_type == "oauth"]
        identities: list[OAuthAccess] = []
        for row in sorted(rows, key=lambda r: r.id):
            data = row.data if isinstance(row.data, dict) else {}
            email = data.get("email")
            account_id = data.get("account_id")
            org_id = data.get("org_id")
            if not email and not account_id:
                # identity_key is the same field upsert already computed; it
                # is what the cache fingerprint names the account by when the
                # payload has no email.
                fallback = row.identity_key
                if fallback and not str(fallback).startswith("oauth:"):
                    email = fallback
            identities.append(
                OAuthAccess(
                    access_token="",
                    credential_id=row.id,
                    account_id=str(account_id) if account_id else None,
                    email=str(email) if email else None,
                    org_id=str(org_id) if org_id else None,
                    api_endpoint=data.get("api_endpoint"),
                    kind="oauth",
                    raw=data or None,
                    account_ref=self._account_ref_for_row(row),
                )
            )
        return identities

    def observe_desktop_login(self, provider: str, bearer: str, account_id: str) -> None:
        """Bind a successful /me to its actual OAuth row, never to request fields."""
        for row in self.list_credentials(provider):
            if (
                row.credential_type == "oauth"
                and row.data.get("account_id") == account_id
                and self._row_matches_key(row, bearer)
            ):
                self._desktop_login[provider] = row.id, row.created_at
                return
        self._desktop_login.pop(provider, None)

    def displayed_oauth_account(self, provider: str) -> str | None:
        """Only a verified /me row still selected by live routing, never its fallback."""
        shown = self._desktop_login.get(provider)
        if shown is None:
            return None
        row = self.current_local_oauth_credential(provider, allow_refresh=True)
        if row is None or (row.id, row.created_at) != shown:
            return None
        account = row.data.get("account_id")
        return account if isinstance(account, str) and account else None

    def current_local_oauth_credential(
        self, provider: str, *, allow_refresh: bool = False
    ) -> StoredCredential | None:
        """Recheck the live person without rotating, refreshing or dialing a broker.

        A new store starts in database order. The desktop may already have
        displayed another eligible row. Neither case can override demotion,
        deletion, blocks or a terminal grant. A candidate needing refresh must
        not be skipped in favour of a different person during a locked check.
        """
        if (self._read_only and self.read_only_sidecar_present()) or self.override_keys(provider):
            return None
        rows = self._usable_key_rows(provider, "oauth", source=None)
        # Same eligibility as _base_selection_order, without spending the
        # anonymous round-robin cursor on a person-scoped operation.
        allowed = {
            c.account_id
            for c in self._reset_candidates(rows, provider, "")
            if c.state != "depleted"
        }
        shown = self._desktop_login.get(provider)
        for row in sorted(rows, key=lambda r: (r.id, r.created_at) != shown):
            if row.id not in allowed:
                continue
            if self.get_credential(row.id) != row:
                return None  # the candidate changed during selection
            creds = row.data
            if self._grant_dead_at(creds) is not None or self._family_moved_at(creds) is not None:
                continue  # the normal resolver cannot serve this row, even with network
            if self._needs_refresh(creds):
                return row if allow_refresh else None
            key_fn = self._oauth_key_fn(provider)
            key = key_fn(creds) if key_fn else creds.get("access")
            if key:
                return row
        return None

    def current_local_oauth_account(self, provider: str) -> str | None:
        row = self.current_local_oauth_credential(provider)
        account = row.data.get("account_id") if row is not None else None
        return account if isinstance(account, str) and account else None

    def _fresh_local_oauth(
        self,
        provider: str,
        session_id: str | None,
        *,
        model_id: str,
        force_refresh: bool,
        exclude_keys: Collection[str] | None,
        exclude_credential_ids: Collection[int] | None,
    ) -> tuple[str | None, StoredCredential | None]:
        rows = self._usable_key_rows(
            provider,
            "oauth",
            source=None,
            model_id=model_id,
            session_id=session_id,
            exclude_keys=exclude_keys,
            exclude_credential_ids=exclude_credential_ids,
        )
        local = [
            row
            for row in rows
            if "mesh_origin" not in row.data and REFRESH_DELEGATE_KEY not in row.data
        ]
        for row in self._selection_order(
            local, provider, session_id, read_only=True, model_id=model_id
        ):
            # Ranking can race a writeback. Read the current row without ever
            # taking the refresh lock, invoking refresh, or changing affinity.
            current = self.get_credential(row.id)
            if current is None or current.disabled_cause is not None:
                continue
            data = current.data
            if (
                "mesh_origin" in data
                or REFRESH_DELEGATE_KEY in data
                or data.get(AWAITING_WRITEBACK_KEY)
                or self._grant_dead_at(data) is not None
                or self._family_moved_at(data) is not None
                or self._needs_refresh(data, force=force_refresh)
            ):
                continue
            key_fn = self._oauth_key_fn(provider)
            key = key_fn(data) if key_fn else data.get("access")
            if key:
                return key, current
        return None, None

    async def _rows_in_selection_order(
        self,
        provider: str,
        credential_type: str,
        *,
        source: str | None,
        ignore_demotions: bool,
        model_id: str,
        session_id: str | None,
        read_only: bool,
        exclude_keys: Collection[str] | None,
        exclude_credential_ids: Collection[int] | None,
        exclude_source: str | None = None,
    ) -> tuple[list[StoredCredential], list[StoredCredential]]:
        """The usable rows AND their selection order, read off the event loop.

        Both halves are one synchronous SQLite read: ``_usable_key_rows`` lists
        and filters the rows, ``_selection_order`` ranks them by cached usage
        evidence (opening, querying and closing ``usage_cache.db``). Run on the
        loop -- as the tiers of ``_resolve`` used to run them -- every caller
        held the whole server for the duration, and a readiness probe asks the
        question once per rung (the serve-stall dump of 2026-12-25 caught the
        loop thread inside ``usage_cache.close`` from the voice probe's
        ``has_persisted_credential``). A worker thread is safe for both: the
        store's connection is ``check_same_thread=False`` behind the mutex
        ``_SerializedConnection`` holds, and the usage cache's read-only routing
        reader is opened with ``check_same_thread=False`` too
        (``usage_cache._SHARE_ACROSS_THREADS``) and every use of that handle --
        the lane worker's ranking read, a request path's ``get``, and any
        ``close()`` -- is serialized by the store's own mutex
        (``usage_cache._serialized``). The flag is only sound because of that
        mutex: the handle IS shared beyond the lane (``_cached_quota_health``
        runs from the loop and io lanes on the same shared store), and a
        ``close()`` racing a statement segfaulted ``serve`` on 2026-12-27.
        Both rest on sqlite's serialized build: under ``threadsafety < 3`` the
        handles stay thread-bound, the lane's single worker keeps its own reads
        and per-tier closes on one thread, and the cross-thread closes such a
        build can raise on (``AuthStore.close``; ``_reset_candidates``' finally
        when a loop-thread caller closes a handle a worker opened) swallow the
        ``ProgrammingError``. The caller gets the unfiltered rows too, because
        the tiers branch on whether their tier held anything.
        """

        def read() -> tuple[list[StoredCredential], list[StoredCredential]]:
            # One critical section for the whole selection: the row filter and
            # the order it produces must see the same demotion marks, and the
            # round-robin cursor / mark sweep inside are shared with the loop.
            with self._selection_lock:
                rows = self._usable_key_rows(
                    provider,
                    credential_type,
                    source,
                    ignore_demotions=ignore_demotions,
                    model_id=model_id,
                    session_id=session_id,
                    exclude_keys=exclude_keys,
                    exclude_credential_ids=exclude_credential_ids,
                )
                if exclude_source is not None:
                    rows = [row for row in rows if row.data.get("source") != exclude_source]
                ordered = self._selection_order(
                    rows, provider, session_id, read_only=read_only, model_id=model_id
                )
            return rows, ordered

        return await asyncio.get_running_loop().run_in_executor(
            _selection_lane(), functools.partial(contextvars.copy_context().run, read)
        )

    async def _resolve(
        self,
        provider: str,
        session_id: str | None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        ignore_demotions: bool = False,
        model_id: str = "",
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
        persisted_kinds: frozenset[str] | None = None,
        local_oauth_only: bool = False,
        offload_static_key: bool = False,
    ) -> tuple[str | None, StoredCredential | None]:
        """The 7-step cascade; returns ``(key, winning row or None)``.

        ``persisted_kinds`` (``None`` = the ordinary cascade) runs ONLY the tiers
        that read stored rows -- 3 OAuth, 4 login api_key, 6 stored api_key -- and
        skips the four that do not: the runtime override (1), the config override
        (2), the env tier (5) and the fallback resolver (7). The set names which
        ROW KINDS may answer (``{"oauth", "api_key"}``): a caller that needs an API
        key (the OpenAI speech rung, whose audio endpoint rejects a ChatGPT OAuth
        token) passes ``{"api_key"}`` and tier 3 is skipped. It exists for one
        question -- "is this provider LOGGED IN" -- which
        :meth:`has_persisted_credential` answers; an availability probe that let
        an ambient ``OPENAI_API_KEY`` or a ``--api-key`` flag answer it would
        advertise a speech rung the user never signed in to. Every other caller
        leaves it ``None`` and sees the cascade unchanged.

        ``ignore_demotions`` runs the cascade as if no credential were demoted.
        It is set only by this method's own second pass (see the tail), where
        demotions have been found to be the sole reason the cascade came back
        empty. Because the second pass sets it, the tail's branch cannot re-arm
        and the recursion terminates at depth two.

        ``read_only`` resolves WITHOUT making any routing decision: no
        credential blocked when its refresh fails, no session stickiness
        written and none cleared. It exists for a request that runs beside a
        user's turn and must not be able to move that turn's account — see
        :attr:`~local_operator.harness.types.ChatRequest.isolated`. The cascade
        still READS stickiness, so a read-only resolve lands on the same
        credential the turn is transacting on, which is the point. A successful
        OAuth refresh still persists the rotated token: that is the same
        account's own bookkeeping, not a decision about where requests go, and
        dropping it would throw away a single-use refresh token.

        ``exclude_keys`` and ``exclude_credential_ids`` hide the rows they name
        from this ONE resolve — a read-only way to ask for a SIBLING after a
        bearer was rejected, leaving every block, demotion and the sticky
        pointer exactly as they were. Threaded only by the failover driver's
        isolated auth re-resolve; the ordinary rotation path hides the failing
        row by blocking it instead (``rotate_sibling``), which a decorative call
        must not do. The id form is the load-bearing one for OAuth, whose bearer
        string changes under a refresh — see :meth:`_usable_key_rows`.
        """

        def pin(credential_id: int | None) -> None:
            """Write (or, with ``None``, clear) session stickiness — unless this
            resolve is read-only, in which case it is not ours to move."""
            if not read_only:
                self._set_sticky(provider, session_id, credential_id)

        if self._storage_id(provider) == "google-ai-ultra":
            # The subscription is one explicitly chosen account. Another row,
            # command-line key, project, or endpoint cannot inherit its turn.
            if persisted_kinds is not None and "oauth" not in persisted_kinds:
                return None, None
            return await self._resolve_google_ai_ultra(
                session_id,
                force_refresh=force_refresh,
                read_only=read_only,
                local_oauth_only=local_oauth_only,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
            )

        # 1. Runtime override
        runtime = self._runtime_overrides.get(provider)
        if runtime and persisted_kinds is None:
            return runtime, None

        # 2. Config override
        config = self._config_overrides.get(provider)
        if config and persisted_kinds is None:
            return config, None

        if local_oauth_only:
            # This path performs no refresh or routing writes. SQLite and secret
            # resolution can block, so run the entire local selection off-loop.
            return await asyncio.to_thread(
                self._fresh_local_oauth,
                provider,
                session_id,
                model_id=model_id,
                force_refresh=force_refresh,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
            )

        # 3. OAuth credential (skipped when the caller wants API-key rows only)
        oauth_rows, oauth_ordered = (
            ([], [])
            if persisted_kinds is not None and "oauth" not in persisted_kinds
            else await self._rows_in_selection_order(
                provider,
                "oauth",
                source=None,
                ignore_demotions=ignore_demotions,
                model_id=model_id,
                session_id=session_id,
                read_only=read_only,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
            )
        )
        for row in oauth_ordered:
            try:
                creds = await self._ensure_oauth_fresh(row, force=force_refresh)
            except LendClaimPendingError:
                # A question in flight, not a bad login (#3955 Q2): no backoff, so the
                # first request after the node's answer gets the key.
                continue
            except AuthStoreError:
                if not read_only:
                    self.block_credential(row.id, provider)  # try a sibling
                continue
            key_fn = self._oauth_key_fn(provider)
            key = key_fn(creds) if key_fn else creds.get("access")
            if key:
                pin(row.id)
                return key, self.get_credential(row.id) or row
        if oauth_rows and force_refresh:
            # Every sibling failed its refresh — surface the failure so the
            # failover layer can block/back off instead of silently looping.
            raise AuthStoreError(f"All OAuth credentials for '{provider}' failed to refresh")
        # PR-15: with NO oauth rows, force_refresh falls through to tiers 4-7.

        # 4. API key persisted by interactive login
        api_key_tiers = persisted_kinds is None or "api_key" in persisted_kinds
        login_rows, login_ordered = (
            await self._rows_in_selection_order(
                provider,
                "api_key",
                source="login",
                ignore_demotions=ignore_demotions,
                model_id=model_id,
                session_id=session_id,
                read_only=read_only,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
            )
            if api_key_tiers
            else ([], [])
        )
        for row in login_ordered:
            key = row.data.get("key")
            if key:
                pin(row.id)
                return key, row

        # Leaving the OAuth tier: clear session stickiness so identity
        # attribution stops for non-OAuth requests (PR-16; cleared before
        # step 5, regardless of which later tier ends up winning).
        pin(None)

        # 5. Env var tier (the process environment; the plaintext credentials.env
        # file is no longer read here, PR2a).
        env_key = None
        if persisted_kinds is None:
            env_key = (
                await asyncio.to_thread(self._env_api_key, provider)
                if offload_static_key
                else self._env_api_key(provider)
            )
        if env_key:
            return env_key, None

        # 6. Stored api_key without source="login" (e.g. broker migration)
        stored_rows, stored_ordered = (
            await self._rows_in_selection_order(
                provider,
                "api_key",
                source=None,
                ignore_demotions=ignore_demotions,
                model_id=model_id,
                session_id=session_id,
                read_only=read_only,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
                exclude_source="login",
            )
            if api_key_tiers
            else ([], [])
        )
        for row in stored_ordered:
            key = row.data.get("key")
            if key:
                pin(row.id)
                return key, row
        # 7. Fallback resolver
        resolver = self._fallback_resolvers.get(provider) if persisted_kinds is None else None
        if resolver is not None:
            return resolver(provider), None

        # Nothing in the whole cascade -- but demotions are a ROUTING
        # preference, never a statement that a credential is unusable. If they
        # are the only reason this came back empty, they have outlived their
        # purpose (there is nowhere else to route to), so clear them and resolve
        # once more. Without this a sole demoted credential resolved to None and
        # the caller was told no credential was configured, which is exactly the
        # misdiagnosis this change set out to remove.
        #
        # A ``read_only`` resolve takes this pass too. It must: dropping a
        # demoted row from its tier is the destructive half of demotion, and a
        # resolve that is forbidden from deciding anything about routing cannot
        # be handed that half alone -- it would report "no credential" for a
        # credential that is merely deprioritised, which is the misdiagnosis at
        # issue. What it does NOT do is clear the marks: that is the routing
        # decision, and it stays reserved for the caller who owns the turn.
        # ``ignore_demotions`` gives the same answer without touching state.
        if not ignore_demotions and self._active_demotions(provider):
            if not read_only:
                self.clear_deprioritized(provider)
            return await self._resolve(
                provider,
                session_id,
                force_refresh=force_refresh,
                read_only=read_only,
                ignore_demotions=True,
                model_id=model_id,
                exclude_keys=exclude_keys,
                exclude_credential_ids=exclude_credential_ids,
                persisted_kinds=persisted_kinds,
                offload_static_key=offload_static_key,
            )

        return None, None

    async def _resolve_google_ai_ultra(
        self,
        session_id: str | None,
        *,
        force_refresh: bool,
        read_only: bool,
        local_oauth_only: bool,
        exclude_keys: Collection[str] | None,
        exclude_credential_ids: Collection[int] | None,
    ) -> tuple[str | None, StoredCredential | None]:
        from local_operator.providers.google_ai_ultra_credentials import load_key
        from local_operator.providers.oauth.callback_server import ConfigurationError
        from local_operator.providers.oauth.google_ai_ultra import DesktopClient

        provider = "google-ai-ultra"
        rows = [row for row in self.list_credentials(provider) if row.credential_type == "oauth"]
        boundary = getattr(self, "_account_request_boundaries", {}).get(session_id)
        pinned = boundary.picks.get(provider) if boundary is not None else None
        # Remember the initial decision across the whole request, even if an
        # account-control action arrives during streaming or a refresh awaits.
        row = (
            next((entry for entry in rows if entry.id == pinned), None)
            if pinned is not None
            else self.google_ai_ultra_account(rows)
        )
        if row is None or row.id in (exclude_credential_ids or ()):
            return None, None
        if not read_only:
            self._set_sticky(provider, session_id, row.id)
        try:
            configured = DesktopClient.configured().client_id
        except ConfigurationError:
            return None, row
        if row.data.get("client_id") != configured:
            return None, row
        if local_oauth_only and (force_refresh or self._needs_refresh(row.data)):
            return None, row
        if (
            await asyncio.to_thread(load_key, row.data, self._config_dir or self._db_path.parent)
            is None
        ):
            return None, row
        try:
            creds = await self._ensure_oauth_fresh(row, force=force_refresh)
        except AuthStoreError:
            if force_refresh:
                raise
            return None, row
        key = creds.get("access")
        stored = self.get_credential(row.id)
        if (
            not isinstance(key, str)
            or not key
            or key in (exclude_keys or ())
            or stored is None
            or stored.disabled_cause is not None
            or stored.data.get("dpop_secret_ref") != creds.get("dpop_secret_ref")
        ):
            return None, row
        return key, stored

    async def get_persisted_api_key(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        kinds: Collection[str] | None = None,
    ) -> str | None:
        """The bearer a PERSISTED row of ``provider`` would authenticate with, or ``None``.

        The value behind :meth:`has_persisted_credential`, exposed so a caller
        whose AVAILABILITY and CALL-TIME key must agree on one credential class
        can ask the same question twice instead of two different ones (the OpenAI
        speech rung: the probe and the request both want an API key, and a probe
        that counted a ChatGPT OAuth row while the request sent it to the audio
        endpoint is the defect this shape prevents). Same rules as the probe,
        same failure contract: never raises, ``None`` on any failure.

        Reads stored rows only -- never the runtime/config override, the process
        environment or the fallback resolver -- so unlike :meth:`get_api_key` it
        is NOT the right call for "what should this request authenticate with"
        in general; callers use it where "stored login" is the whole requirement.

        ``kinds`` narrows which ROW KINDS may answer (``{"api_key"}`` skips OAuth
        rows); ``None`` lets either. After the credential rows, the provider-class
        STORE row (the encrypted ``lop credential`` namespace) is tried under the
        names derived from the STORAGE id's registry entry: its ``env_keys`` and,
        for a row that declares none on purpose (``openai-key``), its
        ``legacy_store_keys``. That row is an encrypted persisted secret, not the
        process environment, and counts as an ``api_key`` -- so it only answers
        when ``kinds`` allows one.
        """
        wanted = frozenset(kinds) if kinds is not None else frozenset({"oauth", "api_key"})
        try:
            key, _row = await self._resolve(
                provider, session_id, read_only=True, persisted_kinds=wanted
            )
            if key:
                return key
            if "api_key" not in wanted:
                return None
            from local_operator.providers.registry import (
                credential_provider_id,
                env_key_names,
                env_key_value_accepted,
                get_provider_definition,
                provider_secret_value,
            )

            storage = credential_provider_id(provider)
            definition = get_provider_definition(storage)
            names = (
                env_key_names(provider)
                or env_key_names(storage)
                or (definition.legacy_store_keys if definition is not None else ())
            )

            def stored_value() -> str | None:
                for name in names:
                    value = provider_secret_value(name, base=self._config_dir)
                    # The same per-name gate the environment leg applies
                    # (``ProviderDefinition.env_key_gates``).
                    if value and env_key_value_accepted(provider, name, value):
                        return value
                return None

            # OFF THE LOOP: this reaches the secret broker over a blocking socket
            # (liveness ping, possibly a spawn, then the read) and shares one
            # budget of many seconds when the broker is busy or rolling. Awaited
            # on the server's loop it froze every other request for that long.
            # The caller's identity carries over: the broker keys on this PROCESS
            # and the session id is read from its environment, and ``to_thread``
            # copies the context besides.
            return await asyncio.to_thread(stored_value) if names else None
        except Exception:  # noqa: BLE001 - a probe must never take its caller down
            logger.warning("persisted-credential read for %s failed; reporting none", provider)
            return None

    async def has_persisted_credential(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        kinds: Collection[str] | None = None,
    ) -> bool:
        """Whether ``provider`` is LOGGED IN, judged from persisted rows alone.

        The ONE availability probe for features that must advertise a rung only
        when the user actually signed in (the STT and TTS cascades). It answers
        from the encrypted store's rows -- OAuth rows, stored ``api_key`` rows
        (login-written or not) and the provider-class store row ``lop credential``
        writes -- and from nothing else: not the runtime override, not the config
        override, not the process environment (nor the plaintext
        ``credentials.env`` the env tier once read), and not the fallback
        resolver. An exported ``OPENAI_API_KEY`` therefore never lights
        a rung, which is the mobile contract's "never advertised from ambient
        state" rule. ``kinds`` is documented on :meth:`get_persisted_api_key`.

        Why this is a separate method and not ``bool(await get_api_key(...))``:
        ``get_api_key`` is the CALL-time resolver, and its tiers 1, 2 and 5 are
        correct THERE (an operator's export should run a request). Reusing it for
        availability is what made the STT probe light on an env-only key. The
        call-time fetch keeps the full cascade; only the question "is this a
        login" is narrowed.

        MESH BORROW-ONLY DEVICES read UNAVAILABLE here, deliberately. A grant
        borrowed from an owner device (``MeshAwareAuthStore``'s last rung) is not a
        persisted row on THIS device: the wrapper forwards this method to the
        local store, which has none. That follows the rule as written ("persisted
        rows only"), and the call-time path is untouched -- the borrow still
        works wherever a call runs. It is a user-visible difference on a device
        whose only Radient credential is borrowed (its rung is not advertised);
        whether brokered logins should advertise is a decision for the mesh
        owners, pinned by ``test_a_borrow_only_device_reads_unavailable``.

        ``read_only`` is fixed on: a probe must not move session stickiness or
        block a row whose refresh it could not confirm. It is NOT side-effect-free:
        an EXPIRED OAuth row still gets its refresh attempted, and a successful
        refresh persists the rotated token (single-use refresh tokens must not be
        thrown away), so a probe can make one network round trip and one write.

        FAIL-CLOSED and NEVER RAISES. A locked or unreadable store, a refresh the
        row cannot complete, or any other failure is "not available right now",
        which is exactly what the caller advertises; an exception from a probe
        would take the mic or the voice picker down with it. Logged at WARNING
        without the exception text (a store error can quote row data).
        """
        key = await self.get_persisted_api_key(provider, session_id, kinds=kinds)
        return bool(key)

    def _env_api_key(self, provider: str) -> str | None:
        # The env leg resolves through the SHARED store-first reader
        # (``registry.provider_env_key``), which is alias-aware (a flavour
        # authenticates with its base provider's var) so the cascade,
        # ``is_usable`` and the catalogue enrichment cannot disagree about
        # whether a key runs a flavour. It reads the provider-class store row
        # first and the process environment second; the legacy ``credentials.env``
        # file leg is GONE (PR2a).
        #
        # The cascade ORDER is untouched: this is still step 5, still one value,
        # still before the stored-api_key and fallback-resolver rungs.
        #
        # ``base`` is the manager's own config root, so a store the caller
        # configured elsewhere is the one consulted; unset means the
        # HOME-derived default, which is what a CLI invocation wants.
        return provider_env_key(provider, base=self._config_dir)

    # -- failover support --------------------------------------------------------

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: BaseException,
        api_key: str | None = None,
        block_ms: int = DEFAULT_BLOCK_MS,
        *,
        model_id: str = "",
    ) -> bool:
        """a/b/c tier-1 step (c): drop the failing credential, keep a sibling.

        Usage-limit errors only get a temporary block (sticky preserved — the
        sibling rotation happens outside the backoff window). Invalidated
        tokens are soft-deleted. Returns whether another enabled credential
        of the same type remains.
        """
        from local_operator.providers.failover import (
            is_invalidated_credential_error,
            is_server_side_failure,
            is_usage_limit_error,
            retry_after_ms_from_error,
        )

        rows = self.list_credentials(provider)
        if api_key is not None:
            failing = next((r for r in rows if self._row_matches_key(r, api_key)), None)
        elif session_id:
            # Stickiness is written under the storage id (`_set_sticky`), so the
            # lookup must ask with the same spelling or a flavour id would never
            # find the failing row it is sticky to.
            failing = next(
                (
                    r
                    for r in rows
                    if r.id == self._sticky.get((self._storage_id(provider), session_id))
                ),
                None,
            )
        else:
            failing = None

        if session_id and failing is not None:
            # Own failure ends the successful lease. Another session's advisory
            # demotion alone must not discard this conversation's warm account.
            self._account_affinity_store().invalidate(session_id, self._storage_id(provider))
        usage_limited = is_usage_limit_error(error)
        # A provider-wide fault (5xx/529 overload, timeout) is not evidence
        # against the CREDENTIAL. Blocking it would take a healthy account out
        # of the pool for a minute because the provider had a bad second, and
        # under a sustained outage that walks the whole pool into the blocked
        # state until the session has nothing left to try -- while every one of
        # those accounts would have served the very next request. So the row is
        # left usable and only the sticky pointer moves, which is enough to send
        # THIS attempt to a sibling.
        server_side = is_server_side_failure(error)
        # Same reasoning for a failure the error itself declares row-neutral
        # (``ProviderError.block_on_rotate=False``: a Bedrock credential chain
        # that did not resolve, re-read every attempt). Move the sticky pointer
        # so a sibling serves this attempt, but write no block that would
        # outlive the user's fix (R3-1 / Q8).
        row_neutral = server_side or getattr(error, "block_on_rotate", True) is False
        if failing is not None:
            if row_neutral:
                self.deprioritize_credential(provider, failing.id)
            else:
                retry_after = retry_after_ms_from_error(error)
                # A usage-limit 429 names the family the request ran on, not
                # the window that spent: an opus request can be refused by the
                # shared 5-hour window as surely as a fable one by its scoped
                # weekly. Scoping the block to the family is the under-block
                # side of that ambiguity, and it is the side that heals — the
                # next 429 on another family writes its own scope, and the
                # preflight's usage probe upgrades to an account-wide block
                # the moment a shared window is the one binding. The
                # over-block (account-wide on a family verdict) is the side
                # that strands spendable quota behind "all credentials
                # unusable", so it is never written from a family-named
                # rotation. The family comes from the model the request ran,
                # via the same parser the usage layer's tier rows key on.
                scope, window_ms = failure_block_window(
                    retry_after,
                    usage_limited=usage_limited,
                    model_id=model_id,
                    floor_ms=block_ms,
                )
                self.block_credential(
                    failing.id,
                    provider,
                    block_scope=scope,
                    block_ms=window_ms,
                )
            if usage_limited:
                # Sticky preserved: same account stays first after backoff.
                pass
            else:
                self._set_sticky(provider, session_id, None)
                if is_invalidated_credential_error(error):
                    self.disable_credential(failing.id, cause="invalidated-token")

        credential_type = failing.credential_type if failing else None
        siblings = [
            r
            for r in self.list_credentials(provider)
            if r.id != (failing.id if failing else None)
            and not self.is_blocked(r.id, provider)
            and (credential_type is None or r.credential_type == credential_type)
        ]
        if siblings:
            return True
        # No untried sibling of the SAME TYPE remains -- which is not the same
        # as "nothing else is reachable". The cascade has other tiers: another
        # credential type, the env var, the fallback resolver. Clearing the
        # demotion here erased the mark in the very call that set it whenever
        # the failing row had no same-type sibling (an OAuth account beside a
        # pasted key -- precisely the shape a Z.AI sign-in creates), so tier 3
        # re-served the identical failing row and the healthy credential one
        # tier down was never asked.
        #
        # So the mark STANDS. It is not permanent: it expires on its TTL, it is
        # cleared when the credential next serves a request, and
        # `_selection_order` drops the whole set as stale once every row it sees
        # is demoted. Any of those returns this credential to service; none of
        # them requires pretending here that the fault never happened.
        return False

    def _row_matches_key(self, row: StoredCredential, api_key: str) -> bool:
        if row.credential_type == "api_key":
            return row.data.get("key") == api_key
        # Compare against the SAME extractor the cascade used to produce the
        # wire key, not ``data["access"]`` directly: a QwenCloud row holds a
        # management token in ``access`` and the ``sk-sp-…`` inference key in
        # ``api_key``, so the failing bearer failover reports is the extractor's
        # output and a raw-field compare would find no row — no block, no
        # demotion, no sticky clear for a credential that just failed.
        # A malformed row (neither ``access`` nor ``api_key``) must not raise
        # here: this runs inside failover's failure path, where an exception
        # would replace "rotate away from the failing credential" with a crash.
        # The extractor reads fields directly, so fall back to the raw compare
        # when it cannot produce a key.
        key_fn = self._oauth_key_fn(row.provider)
        if key_fn is not None:
            try:
                return key_fn(row.data) == api_key
            except KeyError:
                return False
        return row.data.get("access") == api_key

    def credential_id_for_key(self, provider: str, api_key: str) -> int | None:
        """Reverse lookup used by failover to block the exact bearer."""
        for row in self.list_credentials(provider):
            if self._row_matches_key(row, api_key):
                return row.id
        return None
