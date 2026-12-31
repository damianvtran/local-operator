"""MCP OAuth support on the official SDK's ``OAuthClientProvider``.

Flow (official SDK PKCE + RFC 7591 DCR under the hood):

- ``build_oauth_provider(server_url, cfg)`` is the entry point: it wires the
  provider AND primes it with the stored token's expiry, which is what makes a
  restart spend the refresh token instead of re-running a browser grant.
- ``ensure_mcp_oauth_fresh(server_url, cfg)`` refreshes an expired access
  token BEFORE connecting, against the token endpoint resolved from the
  server's OAuth metadata (PRM + ASM discovery). This is what stops a day-old
  token from forcing a browser grant on startup for providers whose token
  endpoint is not ``<server_base>/token`` (the SDK's fallback guess 404s for
  e.g. Datadog). The refresh is serialized across processes with a file lock,
  and the exchange task OWNS that lock from its acquire to its store write —
  the connect only passes the handle over — so a cancelled or over-budget
  connect cannot free it while the POST is still on the wire, and the token is
  re-read under it, so concurrently starting sessions cannot spend a rotating
  refresh token twice.
- ``wire_oauth_auth(server_url, cfg)`` returns the ``OAuthClientProvider``
  kwargs: client metadata with a loopback redirect URI, a token storage bound
  to the shared credential store, and a :class:`LoopbackAuthFlow` that
  actually LISTENS on that redirect URI (with a pasted-URL race for browsers
  that cannot reach this machine).
- ``McpTokenStorage`` is the SDK ``TokenStorage``: one row per server URL in
  the real ``providers.auth_store.AuthStore``, keyed ``mcp_oauth:<url>``, with
  the token's issue time recorded so its lifetime survives the process.

Non-interactive connects (ordinary startup and auto-reconnect) pass
``interactive=False``: when the stored grant cannot be refreshed the flow
raises :class:`McpAuthRequiredError` instead of opening a browser, and the
manager surfaces that as an actionable "run /mcp login <name>" failure. Only
an explicit login (``/mcp login`` / ``local-operator mcp login``) runs
interactive and may open a browser.

Credential mapping onto the REAL AuthStore API (MCP-03): the store is keyed
by integer row id + ``provider`` column + ``identity_key``, so the logical
credential id ``mcp_oauth:<server_url>`` maps to ``provider='mcp-oauth'`` +
``identity_key=<server_url>`` (carried through the payload's ``project_id``
field, which the store's dedupe logic picks up). Reads filter
``list_credentials('mcp-oauth')`` by ``identity_key``; writes go through
``upsert_credential``, which updates the row in place on re-auth.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import datetime
import functools
import ipaddress
import json
import logging
import math
import os
import re
import sys
import threading
import time
import unicodedata
import uuid
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, runtime_checkable
from urllib.parse import parse_qs, urlparse, urlsplit

from pydantic import AnyUrl, PrivateAttr

from local_operator.ansi import strip_control_sequences
from local_operator.callback_page import callback_response
from local_operator.mcp.connection_failure import CONNECT_OBSERVATION, ConnectionFailure
from local_operator.procstate import O_BINARY

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    # The SDK is an optional extra: these names are needed for annotations
    # only, so importing them here keeps this module importable without it.
    from mcp.shared.auth import (
        AuthorizationCodeResult,
        OAuthClientInformationFull,
        OAuthMetadata,
        OAuthToken,
        ProtectedResourceMetadata,
    )

    from local_operator.mcp.config import MCPServerConfig
    from local_operator.providers.auth_store import StoredCredential

logger = logging.getLogger(__name__)

#: Who, if anyone, is watching the interactive grant this task started.
#:
#: The desktop's sessionless sign-in runs the grant in a server task with no
#: terminal: the authorization URL and "did a browser actually open" were only
#: ever PRINTED (``LoopbackAuthFlow._notify``), which under a daemon lands in a
#: log nobody reads. A settings page that cannot say "we opened your browser" or
#: offer the link when no browser opened leaves the user staring at a spinner.
#: A context variable rather than a constructor argument because the flow is
#: built deep inside the manager's connect path; the operation task sets it and
#: every task the SDK spawns beneath it inherits the value. Called with
#: ``(authorization_url, browser_opened)``; it must not raise.
AUTHORIZATION_OBSERVER: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "mcp_authorization_observer", default=None
)

# Only the SDK's successful authorization-code response may attribute a new
# native grant. set_tokens is also a public import/seed seam, and interactive=True
# alone does not distinguish a refresh from a new authorization. The task-local
# receipt is URL-bound and never contains token material or account assertions.
_NATIVE_GRANT_RESPONSE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "mcp_native_grant_response", default=None
)
# Per-task active OAuth trigger bound to the specific ``client_metadata``
# instance being driven by ``_RefreshCoordinatingOAuthProvider.async_auth_flow``.
# Isolating trigger state per asyncio task (instead of an instance attribute on
# the provider) stops a concurrent request cancelled while waiting on
# ``context.lock`` from wiping another task's ``403 insufficient_scope``
# step-up union, and lets ``_ScopePinnedClientMetadata`` keep explicit
# ``auth.scope`` pinned across SDK 2.3.0 Step 3, Step 4 DCR, and Step 5.
_ACTIVE_AUTH_TRIGGER: contextvars.ContextVar[tuple[Any, Literal["401", "step_up"]] | None] = (
    contextvars.ContextVar("mcp_active_auth_trigger", default=None)
)
# Per-task tracking for an in-memory ``lop-mcp`` promotion during an interactive
# ``401`` re-authorization over a legacy non-``lop-mcp`` row. Value is
# ``(server_url, promoted_client_info, persisted_flag_box)``; disk is NEVER
# mutated unless ``_handle_token_response`` succeeds with that exact client, at
# which point ``_PENDING_PROMOTED_CLIENT_INFO`` lets ``set_tokens`` write both
# the new tokens and ``client_info`` atomically in one store upsert.
_ACTIVE_PROMOTED_CLIENT_INFO: contextvars.ContextVar[tuple[str, Any, list[bool]] | None] = (
    contextvars.ContextVar("mcp_active_promoted_client_info", default=None)
)
_PENDING_PROMOTED_CLIENT_INFO: contextvars.ContextVar[tuple[str, dict[str, Any]] | None] = (
    contextvars.ContextVar("mcp_pending_promoted_client_info", default=None)
)
GRANT_PROVENANCE_KEY = "grant_provenance"

# Logical credential id prefix for managed MCP OAuth credentials (URL-keyed).
MCP_OAUTH_CREDENTIAL_PREFIX = "mcp_oauth:"

# Provider column value in the shared auth_credentials table.
MCP_OAUTH_PROVIDER = "mcp-oauth"

#: Loopback port for OAuth callbacks when a server does not pin its own.
#: 33441 is deliberately rare (sibling of Codex's 33418): :3000 collides with
#: local dev servers often enough that the listener bind routinely failed and
#: the grant fell back to the manual paste flow. Servers that registered a
#: redirect URI against the old default must pin ``callback_port: 3000`` in
#: their config oauth block to keep working.
DEFAULT_CALLBACK_PORT = 33441
DEFAULT_CALLBACK_PATH = "/callback"

#: Canonical Radient Hosted MCP endpoint, its RFC 8414/SEP-2352 issuer, and its
#: pre-registered public PKCE client ID. Pre-seeding ``lop-mcp`` skips Dynamic
#: Client Registration (which otherwise creates a fresh ``mcp_dcr_*`` client on
#: every install) while binding the registration to Radient's issuer so SEP-2352
#: rejects any foreign authorization server.
RADIENT_HOSTED_MCP_URL = "https://api.radienthq.com/mcp"
RADIENT_HOSTED_MCP_ISSUER = "https://api.radienthq.com"
RADIENT_HOSTED_MCP_CLIENT_ID = "lop-mcp"

#: Payload key holding the wall-clock time (epoch seconds) the stored access
#: token was issued. Not part of the SDK's ``OAuthToken`` — see
#: :meth:`McpTokenStorage.stored_token_expiry` for why we have to record it.
TOKENS_OBTAINED_AT_KEY = "tokens_obtained_at"

#: Payload key that gives the stored grant an IDENTITY, as distinct from the
#: timestamps that only say when something was written. Value is
#: ``{"issued_at": <float>, "attested_at": <float>}``.
#:
#: Why a second field is needed at all: ``tokens_obtained_at`` is moved by BOTH
#: writers that can produce a grant — an interactive login (a NEW chain) and our
#: own refresh rotation (the SAME chain) — so "the row got newer" cannot tell a
#: peer's ``/mcp reauth`` from a rotation this process performed itself. The
#: retry decision needs that distinction in BOTH directions: a peer's new grant
#: must lift an auth block (a block taken against a grant we never presented is
#: unfalsifiable, and the server then stays dead on a perfectly good
#: credential), while our own rotation must not (an attempt that re-arms its own
#: block spends a refresh token per tick, in every process, against a provider
#: where re-presenting a rotated token can revoke the whole family — see
#: :data:`GRANT_DEAD_AT_KEY`). Measured before this key existed, two real
#: processes over one ``auth.db``: 31 rotations per process over 30 polls.
#:
#: The stamp is CARRIED, never minted. :meth:`McpTokenStorage.store_refresh_result`
#: copies the row's previous chain stamp forward, so a rotation continues the
#: chain it came from; :meth:`McpTokenStorage.set_tokens` POPS the key, because an
#: interactive grant is a new chain by definition and nothing else may remove it.
#:
#: Why a PAIR rather than just ``issued_at``: the write that mints the stamp also
#: records ``attested_at``, the ``tokens_obtained_at`` that same write produced.
#: It is what makes a pair self-describing ("this chain was the row's chain when
#: the row said this") and what a future rule about stale pairs would need. The
#: READ does not consult it — see the F rule below, and
#: :func:`_chain_stamp_of` — deliberately: any rule input a chain-unaware writer
#: can move is a rule input a chain-unaware writer can storm on.
#:
#: THE F RULE, and why attestation is not a rule input. The stamp is
#: ``issued_at`` whenever the row carries a readable pair, and the raw
#: ``tokens_obtained_at`` ONLY when the pair is ABSENT (a legacy row, or our own
#: :meth:`McpTokenStorage.set_tokens` pop). A STALE pair is deliberately not read
#: as a chain change. The previous revision did read it that way, on the claim
#: that such a write "costs ONE unearned retry and never a storm" — that claim
#: is FALSE, and the reason is that a chain-unaware writer is a PROCESS, not one
#: write. A real old build moves ``tokens_obtained_at`` on every rotation and
#: leaves the pair behind; the new side then read each of its rotations as a new
#: grant and retried, and the old side read each of the new side's rotations as
#: movement in turn, so the two fed each other. Measured, two real processes over
#: one ``auth.db``, 30 polls each, rotations per process — **main+main: 2/1**;
#: **main+head: 26/26** (independently reproduced by the reviewer at 27/27,
#: 21/21, 14/14 and by QA at 14/14, 12/11); **head+head: 1/1**; and with this
#: rule **main+this tree: 1/1**. At the production 60 s poll that is one refresh
#: POST per minute per process for every server blocked in BOTH versions, for the
#: whole rollout window, on every release.
#:
#: The price of the F rule is one cell, recorded rather than argued away: a grant
#: replaced IN PLACE by an old build's ``/mcp login`` is invisible to a new-build
#: peer, because that writer leaves the pair as it found it and the stamp
#: therefore does not move. It is narrow and it is mixed-fleet only — an old
#: build's ``/mcp reauth`` CLEARS the row (the pair goes with it, so the stamp
#: moves to ``0.0`` and the heal happens), a new-build login or reauth heals, and
#: an old build's rotation proves nothing either way — and it ends when the last
#: old process restarts. The alternative (a retry on any ``tokens_obtained_at``
#: movement, rate-limited or not) keeps the reciprocal loop alive at a lower rate,
#: spending a rotation per window per blocked server against a credential that
#: may be dead, which is worse than 0.
#:
#: Not secret-derived, deliberately: both floats are copies of a wall-clock stamp
#: the row already holds, in the same ``data`` column of the same row, under the
#: same readers. Nothing here is a token, a digest or anything derived from one
#: (unlike :data:`GRANT_UNCONFIRMED_SEND_KEY`'s digest).
#:
#: Contract — only these two writers may touch it, and adding a third is how
#: this whole mechanism breaks: ``mark_grant_dead``,
#: ``mark_send_unconfirmed``, ``clear_send_unconfirmed``, ``set_client_info``,
#: ``seed_client_info``, ``clear`` and ``_write`` must NOT write, move or remove
#: this key. Each of them can run during a rotation-free write (``wire_oauth_auth``
#: re-seeds ``client_info`` on EVERY connect, the send marker is armed around
#: one POST), so a write there would move the marker without a new grant,
#: re-arming a block nobody earned a retry on. The ``set_tokens`` pop is not
#: optional either — see that method, where it is the only thing that stops a new
#: interactive grant from inheriting the failed chain's stamp.
GRANT_CHAIN_KEY = "grant_chain"

#: Payload key holding POSITIVE evidence that a connect STOOD UP on the grant
#: this row holds. Value is ``{"at": <epoch seconds>, "chain": <float>}``, where
#: ``chain`` is the chain stamp the successful connect ran on and ``at`` is when
#: the witness was written.
#:
#: Why positive evidence is needed on top of a chain stamp, which cannot
#: substitute for it: :data:`GRANT_CHAIN_KEY` can only ever say the grant was
#: REPLACED, and a refresh rotation — including a sibling process's, and
#: including one performed while a temporary provider-side rejection is on —
#: CARRIES the chain forward. So a session blocked by a transient 401 sees a chain
#: that never moves while the credential demonstrably works elsewhere. Measured
#: (QA round 1, Q1; real processes, a real authorization server and a real
#: ``AuthStore``): the blocked session stayed ``auth-required`` through 60 polls
#: while its sibling connected and served a request. ``main`` healed that case,
#: and it healed it only because EVERY blocked session retried on every tick —
#: which is the family-revoking storm this subsystem exists to prevent (measured
#: on ``main``, two real processes: 17/17 and 8/8 rotations per process over 30
#: polls). The heal therefore has to rest on a fact about the chain WORKING, not
#: on the row changing.
#:
#: Why that cannot decay into a timer, which is the objection any retry must
#: answer: a witness VALUE exists only because some connect succeeded, and a
#: successful connect clears that session's own block
#: (``_register_connection`` → ``_clear_auth_block``). The retry rule is "a
#: witness NEWER than the one this attempt consumed", so a session woken by a
#: witness either heals and stops polling, or fails and writes no witness of its
#: own; retries are bounded by EVENTS, not by ticks. Measured: 6 witness values
#: bought 6 retries over 60 polls rather than 60, a stale or already-consumed
#: value buys nothing, and two blocked sessions plus one success cost one extra
#: attempt each with no ping-pong.
#:
#: NOT secret-derived, exactly like the chain stamp: two wall-clock floats on the
#: same row, in the same ``data`` column, under the same readers. Nothing here is
#: a token, a digest, or anything derived from one, so this key cannot leak
#: anything the row does not already hold.
#:
#: Only :meth:`McpTokenStorage.record_grant_ok` writes it, and that write happens
#: ONLY after a connect stood up end to end (the transport entered, the session
#: initialized, the tools listed) and is conditioned on the row not having moved
#: underneath it — a whole-payload read-modify-write that skipped that compare
#: would put a SPENT refresh token back. A failure writes nothing, because a
#: failed connect is evidence about nothing.
#:
#: Residual loss, stated here rather than discovered later: if EVERY session is
#: blocked, nobody connects, so nobody writes a witness and the block stands until
#: a session stands up or the operator re-auths. That is not a regression against
#: this feature's own head (which behaved identically) but it is not what ``main``
#: did; the fix would be a periodic resource-side probe, which puts a network
#: request on a timer in every blocked session and needs a never-refresh mode in
#: the auth flow, and it is deliberately not in this change.
GRANT_OK_KEY = "grant_ok"

#: Payload key marking THIS row's refresh token as one the authorization server
#: has already rejected with ``invalid_grant``. Set only by the parsed-body
#: branch in :func:`_refresh_oauth_token_locked`; absence means "no such
#: observation", never "known good".
#:
#: Why this exists: nothing used to record the rejection, so every process boot
#: re-spent the same dead token (measured: 39 POSTs for one server, 87 for
#: another, across 26 boots). For a provider running refresh-token REUSE
#: DETECTION (Notion) that is not merely waste — re-presenting an already-rotated
#: token revokes the ENTIRE token family, so a burst of session spawns turns one
#: stale row into a fleet-wide logout.
#:
#: Why NO ttl: a dead grant is a CORRECTNESS fact that stays true until an
#: interactive login replaces the grant, not a cost backoff. This is also why it
#: is not stored in ``auth_credential_blocks``: ``block_credential`` clamps every
#: block to ``MAX_CREDENTIAL_BLOCK_MS`` (1h), a ceiling that is load-bearing for
#: provider quota backoff, so reusing that table would resume the storm — and the
#: family revocation — every hour. That table is also keyed by integer
#: ``credential_id`` plus a ``provider:type`` composite, where an MCP grant's
#: identity is its ``server_url``. Wrong lifetime, wrong key.
#:
#: Living in the row payload makes it atomic with the grant it describes:
#: :meth:`McpTokenStorage.clear` deletes it with the row, and
#: :meth:`McpTokenStorage.set_tokens` clears it on an INTERACTIVE token write, so
#: there is no way to leave a tombstone pointing at a token that no longer
#: exists. It needs no migration — the payload already round-trips unknown keys.
#:
#: :meth:`McpTokenStorage.store_refresh_result` deliberately does NOT clear it.
#: Only an interactive grant (login/reauth) may un-dead a grant: a token minted
#: by a refresh belongs to the family the marker says the authorization server
#: revoked, so a late refresh response landing after a tombstone must leave the
#: grant reading DEAD rather than resurrect it.
GRANT_DEAD_AT_KEY = "grant_dead_at"

#: Payload key recording that THIS row's refresh token was PRESENTED by an
#: exchange whose outcome never arrived — the request may have been written and
#: the token spent, and re-presenting a spent token is the reuse-detection POST
#: that revokes the whole family. Value is
#: ``{"digest": <short digest of the presented token>, "at": <epoch seconds>}``.
#:
#: Why a DIGEST rather than the token: the marker only ever answers "is the
#: token in this row the one an exchange is unsure about?", and a digest keeps
#: the payload from carrying the same live credential twice. It is not a
#: confidentiality measure — the token itself lives in the same row.
#:
#: Why it is ARMED BEFORE THE POST: a process that dies mid-request takes its
#: in-memory knowledge with it, and the next boot would present a token that may
#: already be spent. The write-ahead marker is the only channel that survives
#: that death. The price is a false positive in the narrow window between the
#: arm and the wire, which is why the marker EXPIRES
#: (:data:`UNCONFIRMED_SEND_TTL_S`) and why a connect-phase failure clears it.
GRANT_UNCONFIRMED_SEND_KEY = "grant_refresh_unconfirmed"

#: Outcome of one refresh attempt. Multi-valued rather than ``bool`` because each
#: refusal has its OWN truthful user-visible message (lock contention, a budget
#: overrun, a server that answered without a token, a token endpoint that could
#: not be reached, a token that was never sent because the row held nothing to
#: present, a possibly-spent token needing a fresh sign-in) and because the
#: coordinator must tell a DEAD grant (never present this token again) from a
#: merely FAILED one (transient; today's behaviour is correct).
#: CAUTION: every member is a truthy string — every call site must compare
#: against a member explicitly, never test truthiness.
RefreshOutcome = Literal[
    "refreshed",
    "failed",
    "dead",
    "contended",
    "overran",
    "unacknowledged",
    "unreachable",
    "unsent",
    "unattributed",
]


@dataclass
class RefreshSendState:
    """What one exchange knows about ITS OWN request's progress.

    ``send_started`` flips in the httpx request EVENT HOOK that arms the
    write-ahead send marker. That hook runs in ``_send_handling_redirects``
    BEFORE ``_send_single_request`` reaches the transport (httpx 0.28.1:
    ``_client.py:1691`` against ``:1717``/``:1728``), so the flag means exactly
    one thing: httpx was HANDED this request and began sending it.

    It is NOT evidence that a byte reached the wire. Everything httpx does
    between that hook and the socket — the pool queue, DNS, TCP, TLS — happens
    after the flag flips, so a cancellation in any of them leaves it ``True``
    and the marker armed, identically to the arm this replaced (reviewer round
    1, R1-2, measured on this tree). The first revision of this change claimed
    otherwise; the claim is withdrawn rather than the behaviour being faked,
    because httpx exposes no observable "the bytes are on the wire" seam short
    of socket-level surgery.

    The two readings are deliberately asymmetric, and that asymmetry is the
    whole value:

    * ``False`` is CONCLUSIVE, and it is the direction the refusal policy needs:
      no request was ever handed to the client, so this exchange cannot have
      spent the token and cannot have lost a rotation in flight. Nothing gets
      quarantined for a request that was never built.
    * ``True`` is CONSERVATIVE, never optimistic: it covers both "on the wire"
      and "cancelled in the connect phase", which is the distinction the
      14-hour incident could not make from its logs (design audit Q1). An arm a
      tick too early costs a browser sign-in; one a tick too late risks
      re-presenting a spent token, the reuse-detection POST that revokes the
      family.

    What the move to the hook bought is therefore narrow and is stated as such
    here: the marker is never armed LATER than the request hook (safety-neutral),
    and the log says what is observable instead of overstating it. It does NOT
    remove the connect-phase cancellation class, and no test or comment in this
    module may claim that it does.

    Deliberately NOT persisted: it describes a live task, and the row already
    carries the durable half (the marker itself). One instance per exchange,
    created by :func:`_refresh_oauth_token_locked`, handed to
    :func:`_perform_refresh_exchange` and kept by
    :func:`_detach_refresh_exchange` so the exchange's own settle line can name
    the state after the connect that started it has gone.
    """

    send_started: bool = False


#: Refresh this far BEFORE the stored access token's deadline. A connect that
#: starts with a token dying in ten seconds would otherwise open with a 401 and
#: lean on the in-flow refresh at the worst possible moment; spending the
#: refresh grant proactively keeps the first request authenticated.
REFRESH_SKEW_S = 60.0

#: Bound on one proactive refresh's HTTP round trips (metadata discovery plus
#: the token POST). A slow authorization server must not park the connect —
#: the startup gate defers us, and the breaker bounds retries.
REFRESH_HTTP_TIMEOUT_S = 10.0

#: How long PAST the refresh budget a token response is still accepted and
#: persisted. What it bounds, precisely: the response READ of the exchange task
#: once the connect that started it has given up waiting. It is not a connect
#: budget. The exchange still OWNS the refresh lock while this grace runs (the
#: lock is acquired and released INSIDE the exchange task — see
#: :func:`_perform_refresh_exchange` — precisely so a waiter's cancellation or
#: timeout cannot free it mid-POST), so a holder's critical section is bounded by
#: ``REFRESH_HTTP_TIMEOUT_S + REFRESH_LATE_RESPONSE_GRACE_S``; that is longer
#: than ``LOCK_ACQUIRE_TIMEOUT_S``, deliberately, and the derivation comment
#: there states why giving up instead of waiting is safe. A CANCELLED connect
#: detaches immediately and never waits for this grace, so teardown latency is
#: not paid out of the budget any more.
#:
#: Finite on purpose: a server that never answers must not leave a task reading
#: a socket for the life of the process.
REFRESH_LATE_RESPONSE_GRACE_S = 30.0

#: How long a teardown waits for DETACHED refresh exchanges to persist their
#: rotation (see :func:`drain_refresh_exchanges`).
#:
#: Why this number is small, and why the wait is a CUT rather than a join: the
#: exchange's own budget is ``REFRESH_HTTP_TIMEOUT_S`` plus
#: ``REFRESH_LATE_RESPONSE_GRACE_S`` (40 s), and the exit paths that pay this
#: wait are quiescent (idle-exit, a signal drain, a quit) where a couple of
#: seconds is invisible — but a TUI or CLI quit must never visibly hang on an
#: authorization server that has stopped answering. So the bound is chosen to
#: cover the ordinary case (a rotation already on its way back, measured in
#: tens of milliseconds against a local endpoint and a second or two against a
#: remote issuer) and to give up loudly on the rest: hitting the bound is LOGGED
#: rather than silently tolerated, because a rotation that outlives it is the
#: loss this drain exists to remove.
REFRESH_DRAIN_TIMEOUT_S = 2.5

#: Every refresh exchange currently running DETACHED from the connect that
#: started it, i.e. one whose awaiter has cancelled or timed out while the POST
#: stayed on the wire (``_detach_refresh_exchange`` adds, the exchange's own done
#: callback discards). Process-wide rather than per-session on purpose: the task
#: is created inside the exchange, which knows nothing about sessions, and a
#: teardown that waits a moment too long for a sibling's exchange is harmless
#: while a rotation lost to a store closing under it is not. It is the ONLY
#: handle on such a task — the connect that would have awaited it is gone — so
#: :func:`drain_refresh_exchanges` reads it to keep the credential store open
#: until the rotations still in flight have landed.
_DETACHED_REFRESH_EXCHANGES: set["asyncio.Task[RefreshOutcome]"] = set()

#: For each in-flight refresh exchange (still attached OR already detached):
#: the server it is rotating and the loop time by which it has persisted or
#: given up (its lock-retention bound,
#: ``REFRESH_HTTP_TIMEOUT_S + REFRESH_LATE_RESPONSE_GRACE_S`` from the start).
#: Registered when the exchange task is created in
#: :func:`_refresh_oauth_token_locked` (and removed by its own done callback,
#: plus scrubbed on lookup for done/closed-loop tasks) so that 401 recovery
#: (:func:`_await_detached_persist`) waits for BOTH attached and detached
#: exchanges on this loop: against an issuer that revokes the old access token
#: at rotation, a request sent with the old token gets its 401 while the
#: exchange still holds the lock, and ``LOCK_ACQUIRE_TIMEOUT_S`` expiring first
#: turned a healthy, still-landing rotation into an authorization prompt (#3337,
#: #3425 R1-1). Kept separate from ``_DETACHED_REFRESH_EXCHANGES`` so attached
#: exchanges never join the teardown drain set unless they actually detach.
#: Weak keys stay as defence-in-depth so an abandoned task without strong refs
#: can never leak.
_DETACHED_REFRESH_PERSIST: (
    "weakref.WeakKeyDictionary[asyncio.Task[RefreshOutcome], tuple[str, float]]"
) = weakref.WeakKeyDictionary()

#: How long a "presented but unacknowledged" send marker stays live (see
#: :data:`GRANT_UNCONFIRMED_SEND_KEY`).
#:
#: The marker exists to stop us re-presenting a token an exchange may already
#: have spent, and the price of believing it is one interactive sign-in, so it
#: must be BOUNDED. A marker armed in the window between the marker write and
#: the request reaching the wire (a crash, a refused connection) describes a
#: token nothing ever presented, and a marker that never expired would suppress
#: that server's refresh until the user happened to re-auth — the "bricked
#: server" failure mode. An hour covers a restart, a slow session or a user who
#: stepped away, and after it lapses we present the stored token again, which is
#: exactly the behaviour every boot had BEFORE this marker existed. So the
#: expiry can only degrade to the status quo ante, never to something worse.
UNCONFIRMED_SEND_TTL_S = 3600.0

# Diagnostics never change the durable marker. A later refusal only knows why
# the original POST failed if THIS process saw that exact send (timestamp and
# token fingerprint, already on the marker). An ambiguous marker alone proves
# nothing about the provider; a replacement grant or new send cannot inherit it.
_SendKey = tuple[float, str, int]
_UNCONFIRMED_FAILURES: dict[_SendKey, ConnectionFailure] = {}


def _observe_refresh(failure: ConnectionFailure | None, sent: _SendKey | None = None) -> None:
    observation = CONNECT_OBSERVATION.get()
    if observation is not None:
        observation.refresh = failure
    if sent is not None and failure is not None:
        now = time.time()
        for key in tuple(_UNCONFIRMED_FAILURES):
            if not 0 <= now - key[0] <= UNCONFIRMED_SEND_TTL_S:
                _UNCONFIRMED_FAILURES.pop(key, None)
        _UNCONFIRMED_FAILURES[sent] = failure


#: The WIRE CONTRACT by which an issuer asserts that a failed refresh did not
#: consume the presented token. Value on the wire is
#: :data:`ROTATION_NOT_COMMITTED`; any other value, and any answer without the
#: header, is treated as ambiguous and keeps the send marker armed.
#:
#: Deliberately a header this product owns rather than a status code or an
#: RFC 6749 error code: a standard code describes what the SERVER could not do,
#: and cannot promise anything about a rotating token that a proxy, a load
#: balancer, or a provider that commits-then-fails would not also "satisfy".
#: See :func:`_non_consumption_assertion` for the reasoning and the counter-case.
ROTATION_ASSERTION_HEADER = "X-MCP-Refresh-Rotation"

#: The header carrying the CLIENT's nonce for one refresh attempt. The issuer
#: echoes it beside the assertion so the promise binds to this specific request
#: rather than to "a" refresh: a captured or replayed header cannot then be
#: attributed to another attempt, and a bare boolean would have been.
ROTATION_ATTEMPT_HEADER = "X-MCP-Refresh-Attempt"

#: The capability field an authorization server publishes in its own metadata
#: document to OPT IN to the assertion above. Absent, False, or unparseable
#: metadata means the endpoint does not qualify and any assertion header it
#: sends is ignored — see ``DiscoveredOAuthEndpoints.rotation_assertion_supported``
#: for why a capability is required at all. Name chosen to be unmistakably ours:
#: no third party publishes this by accident, and nothing in the OAuth standards
#: grants it meaning.
ROTATION_CAPABILITY_FIELD = "mcp_refresh_rotation_assertion"

#: The one value of :data:`ROTATION_ASSERTION_HEADER` that proves the presented
#: refresh token was not consumed. The companion auth-svc change emits it from
#: ``authorityUnavailable``, whose call sites all precede the rotation
#: compare-and-set. **It does not exist on the wire yet**: until that change
#: ships, no real answer carries the header, so this predicate returns False and
#: today's behaviour is preserved exactly — the marker still costs up to
#: :data:`UNCONFIRMED_SEND_TTL_S` per unknown answer. Recorded plainly because a
#: comment that claimed the server already sent it would be the same class of
#: overclaim this ticket is about.
ROTATION_NOT_COMMITTED = "not-committed"

#: Why a refresh was refused — ONE STABLE CODE per truthfully different
#: situation. This block is the SEAM the user-visible wording hangs off: the auth
#: layer carries the code on the exception (:attr:`McpRefreshContendedError`'s
#: ``reason_code`` / :attr:`McpAuthRequiredError.reason_code`) and the manager —
#: the only layer that knows the server's NAME — composes the short rendered
#: text from it (:meth:`McpManager._auth_failure_text`). Nothing here is copy.
#:
#: The split exists because one sentence covered all of these and was therefore
#: untrue on most of them. A first attempt at splitting reworded the verbose
#: sentence instead, which does not work at any terminal width: that sentence
#: opens with ``MCP OAuth token refresh for <full server URL>``, which is ~55 of
#: a 58-cell toast card, so the distinguishing clause was always the part
#: tail-truncated away and all three refusals rendered byte-identically at 100
#: columns and below (design review D1/D2). A CODE travels independently of the
#: sentence, so the rendered text can be short while the sentence stays verbose
#: where verbose is right — ``str(exc)`` and the logs.
#:
#: The set is closed and short: the manager re-voices a transport-mangled
#: cancellation from these and the tests assert the mapped copy verbatim.
#:
#: * ``REFRESH_REFUSAL_LOCK`` — no exclusivity, so nothing was presented; another
#:   session is refreshing this grant right now.
#: * ``REFRESH_REFUSAL_INFLIGHT`` — the exchange outran the connect's budget and
#:   is still running; a late rotation will still be persisted.
#: * ``REFRESH_REFUSAL_ENDPOINT`` — the exchange ran and the authorization
#:   server's answer carried no usable token.
#: * ``REFRESH_REFUSAL_UNREACHABLE`` — the request never reached the wire (httpx's
#:   own pre-send taxonomy, see :func:`_refresh_request_never_sent`), so nothing
#:   was presented and there is no rotation to keep. Split out of
#:   ``REFRESH_REFUSAL_ENDPOINT`` deliberately: an unreachable endpoint is not a
#:   server that rejected us, and saying it was (review round 2, minor 1) tells
#:   the user the grant was refused when the request never left the machine.
#: * ``REFRESH_REFUSAL_UNCONFIRMED`` — a token may already be spent (it was
#:   presented, or an earlier presentation was never acknowledged), so nothing
#:   may be presented until an interactive grant replaces it.
#: * ``REFRESH_REFUSAL_UNSENT`` — the exchange ran and found nothing it could
#:   present (no stored refresh token, or no client registration to authenticate
#:   with), so NO request was made. It has its own code because the
#:   ``REFRESH_REFUSAL_ENDPOINT`` text ("the server returned no token") is false
#:   about both the wire and the server for a request that never left the
#:   machine (review round 3, M2).
#: * ``REFRESH_REFUSAL_UNATTRIBUTED`` — a failure of our OWN coordination (a
#:   re-read that raised, a lock that could never be taken, the post-condition
#:   finding nothing usable) which cannot be attributed to a server answer at
#:   all. Same reason as ``UNSENT`` for existing: the honest statement names no
#:   server, so no server may be blamed for it.
REFRESH_REFUSAL_LOCK = "lock"
REFRESH_REFUSAL_INFLIGHT = "inflight"
REFRESH_REFUSAL_ENDPOINT = "endpoint"
REFRESH_REFUSAL_UNREACHABLE = "unreachable"
REFRESH_REFUSAL_UNCONFIRMED = "unconfirmed"
REFRESH_REFUSAL_UNSENT = "unsent"
REFRESH_REFUSAL_UNATTRIBUTED = "unattributed"

#: Bound on ACQUIRING the cross-process refresh lock. The critical section it
#: guards is one token POST, the response read that may outlive it, and a couple
#: of SQLite reads — and since the exchange task owns the lock for all of that,
#: its worst case is ``REFRESH_HTTP_TIMEOUT_S + REFRESH_LATE_RESPONSE_GRACE_S``
#: (40s), which EXCEEDS this bound. That inversion is deliberate and safe, and
#: it is why this constant can no longer be derived as "longer than the work".
#: A waiter that gives up here does not proceed unlocked: it takes the contended
#: path (strip the in-memory refresh token, raise
#: :class:`McpRefreshContendedError`), which the manager retries on its backoff
#: ladder, and the holder's rotation still reaches the store. Presenting a
#: rotating token without exclusivity is the family-revoking POST, so waiting is
#: never the safe option; bounding the wait is.
#:
#: The POST is still capped in TOTAL wall time (``asyncio.timeout`` in
#: :func:`_refresh_oauth_token_locked`, which bounds how long the caller waits)
#: — ``httpx.Timeout(REFRESH_HTTP_TIMEOUT_S)`` alone does NOT bound a request:
#: it is per operation, and its read timeout is per socket read, so a dribbling
#: server measured 140.7s inside a nominal 10s timeout.
#:
#: Overrunning this bound therefore means the holder is either doing the one
#: thing it may legitimately do for longer than we will wait (a late response
#: read) or is not working at all — a leaked lock from a killed process, or a
#: peer wedged on something that is not our problem. Both are answered the same
#: way: give up and degrade (see :func:`_oauth_refresh_lock`, which yields a
#: FALSY handle rather than raising), because a hung connect is worse than a
#: retried one.
LOCK_ACQUIRE_TIMEOUT_S = 15.0

#: FIRST gap between non-blocking lock attempts, and the cancellation
#: granularity: a cancelled acquire abandons the retry loop within one sleep,
#: so this also bounds how long an abandoned worker lingers. Small, because the
#: overwhelmingly common contended case is a peer finishing in a moment and
#: pickup latency is what the user feels.
_LOCK_RETRY_SLEEP_S = 0.05

#: Ceiling for the backoff below. A fixed 50 ms gap would cost ~300 wakeups per
#: contended acquire per server, and six OAuth servers connecting together would
#: run six worker threads ticking for up to the full bound against a default
#: executor of 18. Backing off to a quarter second cuts that by most while
#: leaving the fast case untouched, since a lock still free after a few seconds
#: is a leaked one we are going to abandon anyway.
_LOCK_RETRY_SLEEP_MAX_S = 0.25


#: Longest a request waits on the refresh coordination (cross-process lock,
#: store re-read, exchange) while its access token is still valid inside the
#: pre-expiry lead. Past it the request deliberately sends the still-valid old
#: token rather than burn validity it could use (see
#: ``_coordinate_inflight_refresh``). A named module constant, not an inline
#: literal, so tests can pin or widen the bound instead of racing real lock
#: timing.
_EARLY_REFRESH_WAIT_BUDGET_S = 0.25


class McpAuthRequiredError(RuntimeError):
    """An MCP server needs an interactive OAuth grant this run cannot open.

    Raised instead of opening a browser when the connect is NON-interactive
    (ordinary session startup and auto-reconnects): a background connect that
    pops a login tab is an interruption the user never asked for, and several
    sessions starting at once would each pop one. The connect fails with an
    actionable message instead; ``/mcp login <name>`` (or
    ``local-operator mcp login <name>``) runs the same grant deliberately.

    ``detail`` names WHY the grant is unusable when the reason is specific
    enough to be worth telling the user — today only a token refresh that was
    SENT but never confirmed (:class:`McpRefreshUnconfirmedError`). The
    manager's ``_auth_required_text`` renders it as the tail of the actionable
    line, so the command still comes first. ``None`` (the default) keeps the
    app's house wording for a dead credential (``sign-in expired``), which is
    the truthful summary for every other route into this error: the stored grant
    could not be refreshed.

    ``log_detail`` is the SEPARATE sentence for ``str(self)`` when the rendered
    tail has to be shorter than the technical fact (review round 3, N3).
    ``detail`` is what a user reads on a card that clamps it twice; ``str()``
    feeds the logs, where the mechanism is the thing support needs. The two
    audiences were separated deliberately by the reason-code seam, and collapsing
    them back into one string is what made a shortened tail also shorten the log
    line.

    ``reason_code`` is the STABLE CODE for why (:data:`REFRESH_REFUSAL_LOCK` and
    friends), and it is the seam user-visible copy is composed from: the manager
    maps the code to short rendered text, while ``str(self)`` keeps the verbose
    technical sentence for the logs. ``None`` means "no more specific reason than
    an unusable grant". See the ``REFRESH_REFUSAL_*`` block for why the copy is
    not carried here as prose.
    """

    #: See :attr:`reason_code` in the class docstring; class-level so the
    #: subclasses that know their reason set it without touching ``__init__``.
    reason_code: str | None = None

    def __init__(
        self,
        server_url: str,
        *,
        detail: str | None = None,
        log_detail: str | None = None,
        reason_code: str | None = None,
    ) -> None:
        message = f"MCP OAuth authorization required for {server_url}"
        # ``log_detail`` when given, so a tail trimmed for the card does not trim
        # the sentence the log keeps — see the class docstring.
        sentence = log_detail if log_detail is not None else detail
        if sentence is not None:
            message = f"{message}: {sentence}"
        super().__init__(message)
        self.server_url = server_url
        self.detail = detail
        if reason_code is not None:
            self.reason_code = reason_code


class McpRefreshContendedError(RuntimeError):
    """A refresh was NOT performed this time, and why.

    Raised instead of falling through to the SDK's own UNLOCKED refresh, which
    reads the in-memory token directly and would present a possibly-already-
    rotated refresh token — the family-revoking request this subsystem exists to
    prevent. Deliberately NOT a subclass of :class:`McpAuthRequiredError` and
    deliberately never raised for a grant that is known dead: this is a
    transient outcome, so the manager's generic reconnect arm retries it with
    backoff and never takes an auth block on it. The in-memory refresh token is
    stripped before the raise (see
    ``_RefreshCoordinatingOAuthProvider._refuse_unlocked_refresh``) so the
    suppressed SDK refresh cannot run either way.

    One verbose SENTENCE per reason, and one stable CODE: the code is what the
    manager turns into user-visible text (this string opens with the server's
    full URL and is ~55 cells before it says anything distinguishing, so it can
    never be the rendered copy — see the ``REFRESH_REFUSAL_*`` block), while the
    sentence below stays for ``str(exc)`` and the logs, where the URL and the
    wording are exactly what a maintainer wants. The sentences also deliberately
    do NOT promise a retry: the mid-session reconnect path does retry with
    backoff, but the startup gate schedules none, so the log sentence may not
    claim one either.

    This type reaches the manager INDIRECTLY. The MCP streamable-HTTP transport
    runs the request inside anyio cancel scopes, so an exception raised out of
    the auth flow is not delivered — it arrives at ``_connect_server`` as a bare
    ``CancelledError('Cancelled via cancel scope …')``. The provider therefore
    arms :data:`REFRESH_CONTENTION` immediately before raising, and the manager
    re-voices exactly that cancellation as this error. Callers that drive
    ``async_auth_flow`` without the transport (tests, and any future in-process
    caller) see the raise itself.
    """

    def __init__(self, server_url: str, *, reason_code: str = REFRESH_REFUSAL_LOCK) -> None:
        if reason_code == REFRESH_REFUSAL_INFLIGHT:
            message = (
                f"MCP OAuth token refresh for {server_url} did not finish in time; "
                "a rotation is kept if the response lands"
            )
        elif reason_code == REFRESH_REFUSAL_ENDPOINT:
            message = (
                f"MCP OAuth token refresh for {server_url} was answered without a " "usable token"
            )
        elif reason_code == REFRESH_REFUSAL_UNREACHABLE:
            message = (
                f"MCP OAuth token refresh for {server_url} could not be sent: the "
                "token endpoint was unreachable, so no token was presented"
            )
        # The two LOCAL codes get their own sentence rather than falling through
        # to the lock's (review round 4, N4.1's sibling; QA round 3, Q2). The
        # fall-through was untrue in the log for both: neither ran into another
        # session's lock — ``unsent`` never had anything to present, and
        # ``unattributed`` is our own coordination failing without any answer to
        # blame. This is the LOG sentence only; the rendered copy is composed
        # from the code by ``McpManager._auth_failure_text`` and is unchanged.
        elif reason_code == REFRESH_REFUSAL_UNSENT:
            message = (
                f"MCP OAuth token refresh for {server_url} was not sent: the stored grant "
                "held nothing to present (no refresh token, or no client registration)"
            )
        elif reason_code == REFRESH_REFUSAL_UNATTRIBUTED:
            message = (
                f"MCP OAuth token refresh for {server_url} did not complete, and the "
                "outcome cannot be attributed to an answer from the authorization server"
            )
        else:
            message = (
                f"MCP OAuth token refresh for {server_url} was skipped: another "
                "session holds the refresh lock"
            )
        super().__init__(message)
        self.server_url = server_url
        self.reason_code = reason_code


class McpRefreshUnconfirmedError(McpAuthRequiredError):
    """A refresh token was PRESENTED by an exchange whose outcome never arrived.

    The one thing a rotating provider must never see again is a token that may
    already have been spent: re-presenting it is the reuse-detection POST that
    revokes the entire family, every session included. So the refresh path
    refuses to POST while its row still holds a token an unacknowledged exchange
    presented (see :data:`GRANT_UNCONFIRMED_SEND_KEY`), and this error is the
    honest alternative to a retry: a transient retry would spend the token
    again, so the recovery is one interactive sign-in.

    Subclassing :class:`McpAuthRequiredError` rather than standing alone is the
    point, not a shortcut: the disposition IS "this server needs an interactive
    grant", so it takes the auth block, the actionable toast and the abandoned
    auto-reconnect that every other auth requirement takes. ``detail`` is what
    keeps the toast truthful — a refresh that was SENT but never confirmed is not
    an expired authorization — and it is kept SHORT because it is the tail of a
    line the startup toast then clamps (`refresh unconfirmed`, where the previous
    sentence-length wording was itself truncated off the card). ``log_detail``
    carries the mechanism that tail used to carry, for ``str(self)`` and the logs
    only: a truncated copy string is not a reason to lose the fact from an
    incident log (review round 3, N3).
    """

    def __init__(self, server_url: str) -> None:
        super().__init__(
            server_url,
            detail="refresh unconfirmed",
            # The technical fact the card cannot fit: the marker was armed before
            # the POST, so a token WAS presented by an exchange whose answer
            # never arrived. Restored here rather than in ``detail`` (N3) because
            # the log is where support reads the mechanism.
            log_detail=(
                "a token refresh was sent but never confirmed, so the presented "
                "refresh token may already be spent and will not be presented again"
            ),
            reason_code=REFRESH_REFUSAL_UNCONFIRMED,
        )
        # We necessarily HOLD a grant for this server (the refusal exists because
        # its stored refresh token may have been spent), so the user-visible
        # command is ``reauth`` — replace the credential — not ``login``, which
        # would leave the stale one in place. Carried on the error rather than
        # left to ``_auth_required_text``'s store lookup for the reason that
        # helper documents: the lookup answers about the DEFAULT store, while
        # this fact was established against the store this connect is actually
        # using (F4).
        self.has_stored_grant = True


class McpAuthChallengeError(RuntimeError):
    """An HTTP MCP server refused the connect with 401/403.

    Distinct from :class:`McpAuthRequiredError`, which means "we HAVE an OAuth
    config and the grant needs a browser". This one means "the transport was
    rejected as unauthorized", and it exists because the SDK erases that fact:
    a 401 the provider cannot resolve surfaces from ``session.initialize()`` as
    a generic ``MCPError(-32603, 'Server returned an error response')`` (or
    ``-32001, 'unauthorized access'``) with **no status code anywhere on the
    exception** — verified against the live GitLab, LaunchDarkly, Datadog and
    Minerva QA endpoints. Those two strings are exactly what the user
    screenshotted, and neither says what to do.

    ``oauth_available`` records whether RFC 9728 / RFC 8414 discovery actually
    found an authorization server for this URL. It drives the WORDING and must
    never be guessed: a server can 401 with no ``WWW-Authenticate`` header at
    all (Datadog does), and promising ``/mcp login`` when we found no endpoint
    would send the user at a command that cannot work.

    ``has_stored_grant`` is what makes ``login`` vs ``reauth`` truthful: a
    server we have never held a credential for needs a first grant, while one
    whose stored grant just got rejected needs it replaced. The manager reads
    the credential store to set this rather than inferring it from the error.
    """

    def __init__(
        self,
        server_url: str,
        *,
        status_code: int,
        oauth_available: bool,
        has_stored_grant: bool,
    ) -> None:
        super().__init__(f"MCP server at {server_url} refused the connection ({status_code})")
        self.server_url = server_url
        self.status_code = status_code
        self.oauth_available = oauth_available
        self.has_stored_grant = has_stored_grant


class McpLoginCancelledError(RuntimeError):
    """An interactive MCP OAuth grant ended with no authorization arriving.

    Two routes land here: the human route (the browser tab was closed or the
    consent screen abandoned, surfaced once the idle guard fires) and the
    structural one (the login task was cancelled — an exclusive re-login, the
    TUI's stop-ladder, or a Ctrl+C at the CLI). The point of the dedicated
    type is the MESSAGE: the login flows catch the SDK's ``OAuthFlowError``
    and report ``str(exc)``, so the explanation has to live on the innermost
    raise or it is lost. A bare ``CancelledError`` would surface either as an
    empty ``MCP login failed for 'x':`` line or — worse inside the TUI — as
    silence, because a Textual worker cancelled by its exclusive group never
    runs the worker's exception handler at all.
    """


class AbandonedGrantError(Exception):
    """The browser round trip ended with no authorization — the human walked away.

    Distinct from :class:`McpLoginCancelledError` on purpose: THAT one is the
    user-facing receipt the login surfaces report; this one is the flow's
    internal record of WHY the grant died. The separation matters because of
    how the two endings have to travel. An abandoned grant is raised out of
    ``callback_handler`` as a raw ``asyncio.CancelledError``: the streamable-HTTP
    transport's SDK ``post_writer`` swallows any ordinary exception an auth
    handler raises (it logs and moves on), while a cancellation unwinds the
    transport's task group exactly the way a grant REQUIREMENT does — that is
    the channel the message cannot be eaten on. The flow records itself in
    :data:`ABANDONED_GRANTS` first, and the manager converts the arriving
    cancellation back into :class:`McpLoginCancelledError`.
    """


class McpCredentialDeleteError(RuntimeError):
    """A stored MCP credential was found and its deletion FAILED — the row lives.

    The distinction this type exists to make is between the two ways a removal
    can decline to remove anything, which are opposite facts about the store:

    * there was no row, so there is nothing to delete and the caller's
      "no credential is stored here" precondition is already satisfied;
    * there WAS a row, the delete was attempted, and it failed — so the old
      grant and its client registration are still on disk.

    Collapsing both into a falsey return (which :meth:`McpTokenStorage.clear`
    used to do, swallowing the store's exception into a ``logger.debug``) let
    ``mcp reauth`` treat a failed delete as "nothing was stored" and proceed
    into the login still holding the old credential: the SDK reused the
    surviving token and ``client_info``, no consent screen came back up, and
    reauth exited 0 for the account switch or scope change that silently did
    not happen. This is reachable rather than theoretical — a sibling session
    holding an EXCLUSIVE sqlite transaction is enough to make
    ``delete_credential`` raise ``OperationalError: database is locked``.

    Raised rather than returned so a caller CANNOT accidentally read it as the
    benign outcome: the two shapes no longer share a channel, and no caller has
    to string-match a human-readable message to make a security-relevant
    control-flow decision.
    """


def mcp_oauth_credential_id(server_url: str) -> str:
    """Stable logical credential id for one MCP server's OAuth grant."""
    return f"{MCP_OAUTH_CREDENTIAL_PREFIX}{server_url}"


#: The callback port every local-operator shipped with before 33441. Stored
#: client registrations pinned to it are dropped once on sight (see
#: :meth:`McpTokenStorage.get_client_info`) so they re-register / re-seed
#: against the new default instead of dead-ending at the provider with
#: ``redirect_uri_mismatch``.
LEGACY_CALLBACK_PORT = 3000

#: How long to wait for the browser launcher before assuming the page opened.
#: The stdlib's ``GenericBrowser`` WAITS on a foreground browser, so a launcher
#: still running after this is the normal case for one, not a failure.
BROWSER_OPEN_TIMEOUT_S = 5.0

#: What the launcher child runs. ``webbrowser.open``'s own return value is the
#: exit status, so the parent still learns whether a browser was found.
_BROWSER_OPEN_SNIPPET = "import sys, webbrowser; sys.exit(0 if webbrowser.open(sys.argv[1]) else 1)"


class McpAuthorizationUrlError(ValueError):
    """A sanitized refusal for an untrusted MCP authorization URL.

    The discovered URL is deliberately not an exception argument: it can carry
    userinfo or other sensitive query data into logs and desktop failures.
    """

    def __init__(self) -> None:
        super().__init__("MCP OAuth authorization URL refused by Local Operator safety policy")


_AUTHORIZATION_HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_IPV4_MAX = 0xFFFFFFFF


def _ascii_digits(value: str) -> bool:
    return bool(value) and all("0" <= char <= "9" for char in value)


def _ends_in_number(host: str) -> bool:
    """Whether host parsing must use the numeric IPv4 rules.

    Keep every ``0x``-prefixed final label in this lane, even when its digits
    are invalid: otherwise a malformed numeric authority could fall back to
    DNS-label validation and be accepted under a different interpretation.
    """
    last = host.rsplit(".", 1)[-1]
    return _ascii_digits(last) or last.lower().startswith("0x")


def _parse_ipv4_number(part: str) -> int | None:
    """Parse one WHATWG IPv4 number without sockets or platform variation."""
    if not part:
        return None
    radix = 10
    digits = part
    if len(part) >= 2 and part[:2].lower() == "0x":
        radix = 16
        digits = part[2:]
        # WHATWG records a validation error for a bare prefix. Local Operator
        # deliberately refuses it as a malformed numeric authority.
        if not digits:
            return None
    elif len(part) >= 2 and part[0] == "0":
        radix = 8
        digits = part[1:]

    allowed = (
        "0123456789abcdefABCDEF" if radix == 16 else ("01234567" if radix == 8 else "0123456789")
    )
    if not digits or any(char not in allowed for char in digits):
        return None

    # Do not use int(part, 0): its accepted spelling differs from browsers,
    # and its integer-string digit limit is interpreter-dependent. Manual
    # ASCII/radix parsing is deterministic and bounds every intermediate.
    value = 0
    for char in digits:
        digit = int(char, 16) if radix == 16 else ord(char) - ord("0")
        value = value * radix + digit
        if value > _IPV4_MAX:
            return None
    return value


def _parse_whatwg_ipv4(host: str) -> int | None:
    """Return the value of a valid WHATWG IPv4 spelling, otherwise ``None``.

    One through four parts and the spec's shortened-form range checks are
    supported. The value is for validation only: callers must retain the
    original URL and query rather than canonicalizing the host.
    """
    parts = host.split(".")
    if not host or len(parts) > 4 or any(not part for part in parts):
        return None
    numbers: list[int] = []
    for part in parts:
        number = _parse_ipv4_number(part)
        if number is None:
            return None
        numbers.append(number)
    if not numbers or any(number > 255 for number in numbers[:-1]):
        return None
    if numbers[-1] >= 256 ** (5 - len(numbers)):
        return None

    value = numbers[-1]
    for index, number in enumerate(numbers[:-1]):
        value += number * 256 ** (3 - index)
    return value


def validate_authorization_url(url: str) -> str:
    """Return ``url`` only when it is safe to launch and publish for MCP OAuth.

    Discovery metadata is untrusted. HTTPS is allowed; plain HTTP is limited to
    the literal loopback hosts used by the existing callback fixtures. Userinfo
    (including an empty username/password), malformed authorities and ports,
    control characters, and non-HTTP schemes are refused without echoing the
    input. This function must run before *both* the browser launcher and the
    authorization observer; keeping it here also protects non-desktop callers.
    """
    try:
        if (
            not isinstance(url, str)
            or not url
            or "\\" in url
            or any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in url)
        ):
            raise ValueError
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower()
        port = parsed.port  # Access validates numeric syntax and the port range.
        has_userinfo = (
            parsed.username is not None or parsed.password is not None or "@" in parsed.netloc
        )
    except Exception:
        # Parser exceptions can quote the supplied URL; never chain them into
        # the public failure or a log record.
        raise McpAuthorizationUrlError() from None

    # The literal HTTP allowlist check deliberately precedes numeric parsing:
    # browser canonicalization must never turn an alternate HTTP spelling into
    # an allowed loopback destination.
    if (
        scheme not in {"http", "https"}
        or not host
        or has_userinfo
        or port == 0
        or parsed.netloc.endswith(":")
        or "://" in parsed.netloc
        or any(not label for label in host.split("."))
        or (scheme == "http" and host not in LOOPBACK_HOSTS)
    ):
        raise McpAuthorizationUrlError()

    # Validate numeric hosts with the explicit WHATWG-style parser above;
    # it never rewrites the URL. DNS labels and IPv6 are checked without
    # resolving the host. LOOPBACK_HOSTS is defined with the callback constants
    # below; the module is fully initialized before any SDK handler calls this.
    if ":" in host:
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            raise McpAuthorizationUrlError() from None
    elif _ends_in_number(host):
        try:
            numeric_host = _parse_whatwg_ipv4(host)
        except Exception:
            # Keep even an unexpected parser failure on the same sanitized
            # refusal path as an ordinary malformed numeric authority.
            raise McpAuthorizationUrlError() from None
        if numeric_host is None:
            raise McpAuthorizationUrlError()
    elif host in {"http", "https"} or any(
        not _AUTHORIZATION_HOSTNAME_LABEL_RE.fullmatch(label) for label in host.split(".")
    ):
        raise McpAuthorizationUrlError()
    return url


async def open_browser_quietly(url: str, *, force_quiet: bool = False) -> bool:
    """Open ``url`` in a browser without letting it print over the frame.

    ``webbrowser.open`` spawns the browser with fd 1 and fd 2 INHERITED — the
    stdlib's ``GenericBrowser`` and ``BackgroundBrowser`` pass neither
    ``stdout`` nor ``stderr`` to ``Popen`` (verified in CPython 3.13's
    ``webbrowser``) — so ``xdg-open: no method available`` or a browser's
    ``Gtk-Message:`` chatter lands straight on the Textual frame. Same defect
    as an MCP server's startup banner, arriving through the login flow.

    Redirecting our OWN descriptors is not available as a fix: Textual is
    writing to fd 1 from this very process, so replacing it even briefly
    corrupts the display we are trying to protect. Instead the call is
    delegated to a short-lived Python child whose stdout and stderr are pipes
    this process owns and logs.

    Only while the console is silenced. With the terminal ours — ``local-
    operator mcp login`` — a browser's complaint on stderr is exactly what the
    user should see, and paying for an interpreter start to hide it would be
    backwards. A running tool may opt in regardless of terminal logging so
    a foreground browser launcher cannot block its session's event loop.

    This helper applies NO URL policy: it launches whatever it is given. It is
    shared by callers whose URLs are not MCP authorization requests — the TUI
    link opener (which admits any http(s) host a user can click) and the
    native-plugin launcher (a service-supplied loopback ``/launch`` alias) — so
    a policy here would refuse their legitimate links. A URL that came from MCP
    discovery metadata must be launched through
    :func:`open_authorization_url_quietly` instead.
    """
    from local_operator.logger import console_is_silenced

    if not force_quiet and not console_is_silenced():
        import webbrowser

        try:
            return webbrowser.open(url)
        except Exception:  # noqa: BLE001 — headless: the paste fallback carries it
            logger.debug("webbrowser.open failed", exc_info=True)
            return False

    try:
        from local_operator import procname, procstate
        from local_operator.interpreter import SAFE_PATH_FLAG

        # Named like every other process this product spawns: a user's OAuth
        # login is exactly the moment an EDR is watching, and the child opens a
        # browser at an arbitrary URL. `spawn_identity` supplies both axes as a
        # pair — the label is argv[0] (a label with no `executable=` would be
        # EXECUTED as a path on POSIX) when the branded interpreter was planted,
        # and the bare interpreter with no label when it was not, so that an
        # argv[0] label never costs the child its `sys.executable` on Linux.
        argv0, image = procname.spawn_identity(procname.LABEL_OPEN_BROWSER)
        process = await asyncio.create_subprocess_exec(
            # ``SAFE_PATH_FLAG``, which is what ``python_argv`` contributes here:
            # ``-c`` puts the cwd on ``sys.path`` too, so a
            # file named ``webbrowser.py`` sitting in the session's directory
            # shadows the stdlib module this snippet depends on (verified: the
            # child raises out of the stray file instead of opening a browser).
            # A user's OAuth login is not the place to execute whatever happens
            # to share a name with a stdlib module. The flag stays immediately
            # before ``-c``: interpreter options are recognised only there.
            argv0,
            SAFE_PATH_FLAG,
            "-c",
            _BROWSER_OPEN_SNIPPET,
            url,
            executable=image,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            # Merged: the two streams are one diagnostic here, and a single
            # pipe cannot deadlock against itself the way two unread ones can.
            stderr=asyncio.subprocess.STDOUT,
            # Detachment is platform-spelled, and `start_new_session=True` —
            # which this passed unconditionally — is SILENTLY IGNORED on
            # Windows (subprocess documents it "(POSIX only)"), so a login
            # launched from a console this process is about to lose would have
            # gone down with it.
            **procstate.detached_popen_kwargs(),
        )
    except Exception:  # noqa: BLE001 — no browser is a degraded login, not a crash
        logger.debug("browser launcher failed to start", exc_info=True)
        return False

    async def _drain(prefix: str) -> str:
        assert process.stdout is not None
        raw = await process.stdout.read()
        text = strip_control_sequences(raw.decode("utf-8", "replace")).strip()
        if text:
            logger.info("%s%s", prefix, text)
        return text

    drain = asyncio.ensure_future(_drain("browser launcher: "))
    try:
        await asyncio.wait_for(asyncio.shield(drain), timeout=BROWSER_OPEN_TIMEOUT_S)
    except asyncio.TimeoutError:
        # A foreground browser keeps the launcher alive for as long as its
        # window is open. Let the drain task run on so the pipe never fills and
        # blocks that browser; the page IS open, which is what the caller asks.
        return True
    await process.wait()
    return process.returncode == 0


async def open_authorization_url_quietly(url: str, *, force_quiet: bool = False) -> bool:
    """Open an MCP authorization ``url`` in a browser, if the safety policy admits it.

    The one launch entry point for URLs taken from MCP discovery metadata, which
    is untrusted input. It runs :func:`validate_authorization_url` and only then
    delegates to :func:`open_browser_quietly`; a refusal logs one fixed warning
    (never the URL, which can carry userinfo or query data) and returns
    ``False`` without reaching either launcher arm.

    The policy lives HERE and not in :func:`open_browser_quietly` because that
    helper is shared with callers whose URLs are not authorization requests (see
    its docstring); gating it would refuse a plain ``http://`` link in the TUI.

    ``False`` is ambiguous between "refused" and "no browser was found", so a
    caller that publishes the URL when this returns ``False`` must validate it
    first and refuse to continue, as :meth:`LoopbackAuthFlow.redirect_handler`
    does before it starts a listener, a notice, or an observer.
    """
    try:
        url = validate_authorization_url(url)
    except McpAuthorizationUrlError:
        logger.warning("Browser launch refused by URL safety policy")
        return False
    # ``force_quiet`` is forwarded only when set so the default call keeps the
    # exact ``open_browser_quietly(url)`` shape that every test seam replacing the
    # launcher already mimics.
    if force_quiet:
        return await open_browser_quietly(url, force_quiet=True)
    return await open_browser_quietly(url)


@runtime_checkable
class StructuralAuthStore(Protocol):
    """The slice of ``providers.auth_store.AuthStore`` this module consumes.

    Redefined to the REAL store's methods (MCP-03) so a test fake mirrors
    reality: integer-keyed rows, ``provider`` column, ``identity_key`` dedupe.
    """

    def upsert_credential(self, provider: str, credential: dict[str, Any]) -> StoredCredential:
        """Insert, or update the row for the same identity; returns the row."""
        ...

    def list_credentials(
        self, provider: str | None = None, include_disabled: bool = False
    ) -> list[StoredCredential]:
        """Enabled credential rows (all providers or one), oldest first."""
        ...

    def get_credential(self, credential_id: int) -> StoredCredential | None:
        """Return one row by integer id, or ``None``."""
        ...

    def delete_credential(self, credential_id: int) -> None:
        """Remove one row entirely (``/mcp logout`` / ``mcp logout``)."""
        ...


@runtime_checkable
class ManagedAuthStore(StructuralAuthStore, Protocol):
    """A store whose lifetime the MCP manager may own, and therefore close.

    ``McpManager`` constructs its own store when none is injected; that one
    has to be released on ``disconnect_all``, so the closing surface belongs
    in the type rather than being discovered at teardown.
    """

    def close(self) -> None:
        """Release the underlying database handle."""
        ...


def _resolve_store(store: StructuralAuthStore | None) -> StructuralAuthStore | None:
    """Return ``store`` or lazily construct the real ``AuthStore``.

    The providers import is deferred: the MCP package must stay importable in
    environments where the providers stream's dependencies are unavailable.
    """
    if store is not None:
        return store
    try:
        from local_operator.providers.auth_store import AuthStore

        return AuthStore()
    except Exception:  # pragma: no cover - environment dependent
        logger.debug(
            "providers.auth_store unavailable; MCP OAuth storage disabled",
            exc_info=True,
        )
        return None


class GrantMarker(NamedTuple):
    """The identity of the grant in one ``mcp-oauth`` row, as one atomic read.

    ``stamp`` is the CHAIN stamp (:func:`_chain_stamp_of`) and ``is_dead`` is the
    row's tombstone: the two halves :meth:`McpTokenStorage.grant_marker` has
    always returned together, from ONE fetch, because a marker assembled out of
    two reads could straddle a write and describe no instant that ever existed.

    ``witness_at`` is the third half, added for QA round 1's Q1: the ``at`` of
    :data:`GRANT_OK_KEY`, or ``None`` when the row carries no witness. It rides in
    the same tuple — and therefore in the same fetch — for exactly the reason
    ``is_dead`` does, and it is what lets a session that blocked over a TEMPORARY
    provider rejection see a sibling's successful connect, which moves no stamp at
    all because a sibling's rotation continues the chain.

    A NamedTuple rather than a bare tuple so each position has a NAME at every
    use site: three positional fields of which two are floats and one is a bool
    would otherwise make ``marker[2]`` read as ``is_dead`` to the next person to
    touch a comparison, which is the silent-swap class of defect this subsystem
    has already paid for twice. It still compares equal to an equal plain tuple,
    so a caller that builds one by hand — tests do — keeps working.
    """

    stamp: float
    is_dead: bool
    witness_at: float | None


class McpTokenStorage:
    """SDK ``TokenStorage`` over the shared credential store.

    One instance per server URL: the SDK calls ``get_tokens`` / ``set_tokens``
    (and the client-info pair for dynamic registration) against this object,
    and we round-trip the pydantic models through one credential row under
    provider ``mcp-oauth`` with ``identity_key = server_url``. All reads
    tolerate a missing store or missing row by returning ``None`` (the SDK
    then starts a fresh flow).
    """

    def __init__(self, server_url: str, store: StructuralAuthStore | None = None) -> None:
        self.server_url = server_url
        self.credential_id = mcp_oauth_credential_id(server_url)
        self._store = _resolve_store(store)
        # Snapshot ``updated_at`` NOW, before anything this process does can
        # move it. The store stamps that column on every write, including the
        # client-info writes that ``wire_oauth_auth`` makes moments after
        # constructing us — so reading it later would report this process's own
        # seed as the token's issue time. See :meth:`stored_token_expiry`.
        row = self._read_row()
        self._row_updated_at_at_open: int = row.updated_at if row is not None else 0

    def _read_row(self) -> StoredCredential | None:
        """The credential row for this server URL, or ``None`` (no store/no row)."""
        store = self._store
        if store is None:
            return None
        try:
            rows = store.list_credentials(MCP_OAUTH_PROVIDER)
        except Exception:
            logger.debug("MCP token read failed for %s", self.credential_id, exc_info=True)
            return None
        for row in rows:
            if row.identity_key == self.server_url:
                return row
        return None

    def has_stored_row(self) -> bool | None:
        """Whether ANY credential row exists for this server URL.

        Three-valued on purpose, and ``None`` ("the store could not be read")
        is deliberately NOT folded into ``False`` the way :meth:`_read` folds
        it — same reasoning as :func:`mcp_logged_out_servers` and
        :meth:`grant_marker`. The caller is :func:`clear_for_reauth`, which
        uses this to decide whether a fresh grant could silently reuse
        something still on disk; for that question an unreadable store means
        "cannot rule it out", which must not read as "nothing is there".

        Asks about the ROW, not about a grant: a ``client_info``-only row is
        not a grant (see :func:`payload_carries_grant`) but it is exactly what
        short-circuits DCR on the next login, so reauth has to count it.

        No store at all is a definite ``False``: nothing can be persisted in
        that environment, so nothing can be reused either — consistent with
        :meth:`clear` reporting ``False`` there.
        """
        store = self._store
        if store is None:
            return False
        try:
            rows = store.list_credentials(MCP_OAUTH_PROVIDER)
        except Exception:
            logger.debug("MCP row lookup failed for %s", self.credential_id, exc_info=True)
            return None
        return any(row.identity_key == self.server_url for row in rows)

    def holds_grant(self) -> bool | None:
        """Whether this device was ever ISSUED a grant for the URL it still holds.

        The three-valued twin of :meth:`has_stored_row` for the OWNER-side
        questions — the share verb's refusal, the join-time admission re-check
        and readiness's "this device holds a login" — which asked
        :meth:`has_stored_row` and so counted a registration-only row (the
        ``client_info`` the SDK writes on discovery). That let a device share,
        and readiness tell it to share, a login nobody ever signed into; the
        peer then borrowed and failed (F-READY-1 round 1, M1).

        :func:`payload_carries_grant`, NOT :func:`payload_has_usable_grant`, on
        purpose: a tombstoned grant is still the owner's login, and placing it is
        deliberate — the holder's borrow then answers ``interactive_required`` and
        says "sign in again on <owner>", the one remedy that works
        (``test_repair_grants_a_dead_owner_grant_on_purpose``). Whether the
        RUNTIME would use the row locally is the other question, answered by
        :func:`server_has_stored_grant`. ``None`` = the store could not be read.
        """
        store = self._store
        if store is None:
            return False
        try:
            rows = store.list_credentials(MCP_OAUTH_PROVIDER)
        except Exception:
            logger.debug("MCP grant lookup failed for %s", self.credential_id, exc_info=True)
            return None
        for row in rows:
            if row.identity_key == self.server_url:
                data = getattr(row, "data", None)
                return payload_carries_grant(data if isinstance(data, dict) else None)
        return False

    def _read(self) -> dict[str, Any] | None:
        """Row payload for this server URL, or ``None`` (no store/no row)."""
        row = self._read_row()
        if row is None:
            return None
        data = row.data
        return dict(data) if isinstance(data, dict) else None

    def stored_access_token(self) -> str:
        """The stored access token for this server, or ``""`` (sync, never raises).

        The one synchronous read for callers outside the SDK's async token methods
        (the mesh offer builder and the share verb): the value is a bearer, so it
        never becomes a field of any evidence record and only the limited-token
        check may send it onward.
        """
        try:
            creds = self._read()
        except Exception:  # noqa: BLE001 — an unreadable row is no token
            return ""
        tokens = creds.get("tokens") if isinstance(creds, dict) else None
        if not isinstance(tokens, dict):
            return ""
        return str(tokens.get("access_token") or "")

    def _row_was_removed(self) -> bool:
        """Whether this server's credential row is DEFINITIVELY gone (a logout).

        The one question every writer that MUTATES an existing row has to answer
        the same way, which is why it lives here rather than being open-coded at
        each call site (review round 3, M1: a third writer was answering it with
        ``self._read() or {}``, so a ``/mcp logout`` racing the refresh path was
        silently undone by a marker write that re-created the row it had just
        deleted).

        The two-valued answer is deliberate, and ``has_stored_row`` is three-
        valued for the same reason: ``None`` means the store could not be read,
        which is NOT evidence of removal, so an unreadable store keeps writing.
        Dropping a rotation costs at most one interactive sign-in while keeping a
        spent token risks the whole family — this predicate only ever fires on a
        removal we actually observed.

        Only the MUTATORS ask: ``set_tokens``, ``set_client_info`` and
        ``seed_client_info`` are the CREATION funnel (a completed interactive
        grant, a dynamic registration, a pinned-client seed), where absence is
        the normal state of a server being logged into for the first time and
        refusing to write would break every first login.
        """
        return self._read() is None and self.has_stored_row() is False

    def _write(self, creds: dict[str, Any]) -> bool:
        """Persist this server's row, and REPORT whether it landed.

        Returns ``True`` when the payload was handed to the store without
        raising, ``False`` when the write was DROPPED — no store bound, or the
        store refused it.

        The return value exists because a dropped write was previously
        invisible: every failure was logged at DEBUG and the caller carried on
        as though the row had been updated. That is tolerable for the
        best-effort writers (the marker, the client-info seeds), where losing
        the write degrades to the behaviour before the feature existed, but it
        is NOT tolerable for :meth:`store_refresh_result`, where the payload is
        the ONLY copy of a rotation the authorization server has already
        performed — a rotation this codebase has measured being lost to a
        store closed during teardown, and then reported as success. So the
        failure is signalled here and the one caller that cannot afford to
        swallow it logs and returns it upward.

        The exception itself still goes to DEBUG (uncallable callers, and the
        marker writes, should not have to look at a return value to find the
        cause); a caller that needs the reason in a readable record says so in
        its own line.
        """
        store = self._store
        if store is None:
            return False
        payload = dict(creds)
        # The store stamps ``type`` into the data it persists; carrying it
        # back on the next write would make _identity_key_for short-circuit
        # to None (api_key rows get no identity key) and INSERT a duplicate
        # row instead of updating in place.
        payload.pop("type", None)
        # The store dedupes by identity_key derived from the payload's
        # project_id (first non-empty of org_id/account_id/email/project_id);
        # pinning it to the server URL gives one row per server, upserted in
        # place on re-auth.
        payload["project_id"] = self.server_url
        try:
            store.upsert_credential(MCP_OAUTH_PROVIDER, payload)
        except Exception:
            logger.debug("MCP token write failed for %s", self.credential_id, exc_info=True)
            return False
        return True

    # --- SDK TokenStorage protocol ---------------------------------------

    def clear(self) -> bool:
        """Delete this server's credential row entirely (logout). Returns
        ``True`` when a row existed and was removed, ``False`` when there was
        nothing to remove, and RAISES :class:`McpCredentialDeleteError` when a
        row was found and the delete failed.

        Those are three outcomes, not two, and the third must not be reported
        as the second: a caller that reads "the delete failed" as "nothing was
        stored" concludes the credential is gone while it is still on disk.
        See :class:`McpCredentialDeleteError` for what that cost ``mcp reauth``.
        This method is ours alone — the SDK's ``TokenStorage`` protocol does
        not declare it — so the contract is free to say so.

        The row carries BOTH the OAuth grant and any client registration
        (``seed_client_info`` pins it via ``project_id``, DCR writes it via
        ``set_client_info``), so removal is what makes the next login run a
        genuinely fresh grant — new consent, new registration — instead of
        silently reusing the stored client info. A pinned ``client_id`` from
        config is re-seeded by ``wire_oauth_auth`` on the next connect, so
        losing the row never strands a pinned-client server.
        """
        store = self._store
        if store is None:
            return False
        row = self._read_row()
        if row is None:
            return False
        try:
            store.delete_credential(row.id)
        except Exception as exc:
            logger.debug("MCP credential delete failed for %s", self.credential_id, exc_info=True)
            raise McpCredentialDeleteError(
                f"could not delete the stored credential for {self.server_url} ({exc}) — "
                "it is still in place, so a fresh grant would silently reuse it"
            ) from exc
        return True

    async def get_tokens(self) -> OAuthToken | None:
        """Stored access/refresh tokens as an ``OAuthToken``, or ``None``."""
        creds = self._read()
        tokens = creds.get("tokens") if creds is not None else None
        if not isinstance(tokens, dict):
            return None
        try:
            from mcp.shared.auth import OAuthToken

            return OAuthToken.model_validate(tokens)
        except Exception:
            logger.debug("Stored MCP tokens invalid for %s", self.credential_id, exc_info=True)
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        """Persist fresh/refreshed tokens (access + refresh together).

        This is the SDK's ``TokenStorage`` write, and after this PR it is the
        INTERACTIVE funnel: a completed browser grant, a pinned-client seed, and
        the SDK's own in-flow refresh (which the coordinating provider suppresses
        — see :class:`McpRefreshContendedError`). It stays UNCONDITIONAL because
        none of those has a rotation to compare against, and clearing the
        dead-grant tombstone is correct for all of them: they all mean "a working
        grant was obtained", which is the one thing that may un-dead a server.

        The refresh path does NOT come through here: it calls
        :meth:`store_refresh_result`, which conditions its write on the grant it
        was computed from and never clears the tombstone. Routing a refresh
        response through this method is what let a detached exchange's late HTTP
        200 resurrect a family the authorization server had already revoked.

        The issuing WALL-CLOCK time is written alongside them. ``OAuthToken``
        carries only the relative ``expires_in`` the server quoted, which is
        meaningless once the process that received it has exited — and the SDK
        reloads tokens without reloading any notion of when they die (see
        :func:`stored_token_expiry`). Recording the moment of issue is what
        turns that relative number back into an absolute deadline on the next
        launch.
        """
        creds = self._read() or {}
        creds["tokens"] = tokens.model_dump(mode="json")
        creds[TOKENS_OBTAINED_AT_KEY] = time.time()
        # Clearing the dead-grant tombstone belongs HERE rather than in the
        # ``/mcp login`` / ``/mcp reauth`` commands: this is the one funnel every
        # path that obtains a working token already goes through (a completed
        # browser grant, and a refresh that unexpectedly succeeds), so a login
        # path added later cannot forget to un-stick a suppressed server.
        creds.pop(GRANT_DEAD_AT_KEY, None)
        # A new interactive grant also answers any outstanding "was that token
        # spent?" question, so the send marker goes with it. Keeping it would
        # suppress the FIRST refresh of the brand-new grant — a false positive
        # the user pays for with another browser visit.
        creds.pop(GRANT_UNCONFIRMED_SEND_KEY, None)
        # An interactive grant is a NEW chain by definition, so the carried stamp
        # goes with the rest of the old grant's state. Removing this line is NOT
        # a tidiness question — the pop is LOAD-BEARING: the read rule honours a
        # present pair's ``issued_at`` unconditionally (see
        # :data:`GRANT_CHAIN_KEY`'s F rule), so a pair left behind here would be
        # read as THIS brand-new grant's stamp, the row's next rotation would
        # carry the PREVIOUS chain forward, and the key's whole contract (a peer's
        # new grant lifts a block, a rotation does not) would invert. Guarded by
        # ``test_a_new_interactive_grant_is_a_new_chain``. Popped rather than
        # recomputed because that is what keeps one rule: the read then falls back
        # to the ``tokens_obtained_at`` written above, which is this chain's own
        # stamp.
        creds.pop(GRANT_CHAIN_KEY, None)
        # Replacement, not merge: a fresh grant must not inherit old account
        # evidence. Use the existing chain timestamp as its event, not a second
        # login identity. Unattributed imports remain unknown even after refresh.
        creds[GRANT_PROVENANCE_KEY] = {"kind": "unknown"}
        receipt = _NATIVE_GRANT_RESPONSE.get()
        if receipt is not None and receipt.get("resource_url") == self.server_url:
            creds[GRANT_PROVENANCE_KEY] = {
                **receipt,
                "native_event_at": creds[TOKENS_OBTAINED_AT_KEY],
            }
            creds.pop("mesh_origin", None)
        promoted = _PENDING_PROMOTED_CLIENT_INFO.get()
        if promoted is not None and promoted[0] == self.server_url:
            creds["client_info"] = dict(promoted[1])
        self._write(creds)

    def apply_handback_material(self, material: Mapping[str, Any]) -> bool:
        """Rewrite this row from refresh-custody handback material (design §4.6.4).

        While Radient Cloud holds custody of this credential's refresh token the
        lease service is the ONE refresher, and the row on disk is stale. On
        handback the server returns the rotated material; the laptop must adopt
        it BEFORE it may resume local refresh, otherwise it presents the spent
        refresh token and a reuse-detecting provider logs the user out.

        One atomic row upsert (the store's own write path), clears the dead-grant
        tombstone and the unconfirmed-send marker because the material is fresh
        and authoritative, and merges a rotated client registration when present.
        Returns ``False`` when the material carries no token at all.
        """
        creds = self._read() or {}
        stored_tokens = creds.get("tokens")
        new_tokens: dict[str, Any] = (
            dict(stored_tokens) if isinstance(stored_tokens, Mapping) else {}
        )
        access = str(material.get("access_token") or "").strip()
        refresh = str(material.get("refresh_token") or "").strip()
        if not access and not refresh:
            return False
        if access:
            new_tokens["access_token"] = access
        if refresh:
            new_tokens["refresh_token"] = refresh
        if not new_tokens.get("token_type"):
            new_tokens["token_type"] = "Bearer"
        expires_at = material.get("expires_at")
        if isinstance(expires_at, str) and expires_at.strip():
            stamp = expires_at.strip()
            new_tokens["expires_at"] = stamp
            try:
                moment = datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=datetime.timezone.utc)
                new_tokens["expires_in"] = max(0, int(moment.timestamp() - time.time()))
            except ValueError:
                pass
        client = material.get("client")
        client_map = dict(client) if isinstance(client, Mapping) else {}
        scope = material.get("scope") or client_map.get("scope")
        if isinstance(scope, str) and scope.strip():
            new_tokens["scope"] = scope.strip()
        creds["tokens"] = new_tokens
        creds[TOKENS_OBTAINED_AT_KEY] = time.time()
        stored_client = creds.get("client_info")
        client_info: dict[str, Any] = (
            dict(stored_client) if isinstance(stored_client, Mapping) else {}
        )
        changed_client = False
        if isinstance(client_map.get("id"), str) and client_map["id"].strip():
            client_info["client_id"] = client_map["id"].strip()
            changed_client = True
        if isinstance(client_map.get("secret"), str) and client_map["secret"].strip():
            client_info["client_secret"] = client_map["secret"].strip()
            changed_client = True

        def _trusted_endpoint(value: Any, existing: Any) -> str | None:
            """Only an https endpoint on this server's own origin (or the already
            stored one) is adopted from handback material (S-7)."""
            if not isinstance(value, str) or not value.strip():
                return None
            endpoint = value.strip()
            if isinstance(existing, str) and existing and endpoint == existing:
                return endpoint
            try:
                candidate = urlsplit(endpoint)
                base = urlsplit(self.server_url)
            except ValueError:
                return None
            if (
                candidate.scheme == "https"
                and base.scheme == "https"
                and candidate.netloc
                and candidate.netloc.lower() == base.netloc.lower()
            ):
                return endpoint
            return None

        endpoint = _trusted_endpoint(
            client_map.get("token_endpoint"), client_info.get("token_endpoint")
        )
        if endpoint:
            client_info["token_endpoint"] = endpoint
            changed_client = True
        if isinstance(client_map.get("scope"), str) and client_map["scope"].strip():
            client_info["scope"] = client_map["scope"].strip()
            changed_client = True
        revocation = _trusted_endpoint(
            client_map.get("revocation_endpoint"), client_info.get("revocation_endpoint")
        )
        if revocation:
            client_info["revocation_endpoint"] = revocation
            changed_client = True
        if changed_client:
            creds["client_info"] = client_info
        creds.pop(GRANT_DEAD_AT_KEY, None)
        creds.pop(GRANT_UNCONFIRMED_SEND_KEY, None)
        return self._write(creds)

    def store_refresh_result(self, tokens: OAuthToken, *, presented_refresh_token: str) -> bool:
        """Persist a refresh response, but only into the grant it was computed from.

        The refresh path used to write through :meth:`set_tokens`, which is
        unconditional, so a response that landed after a later, better-informed
        verdict overwrote it. Two measured consequences, both the reuse-storm
        this module exists to prevent: a detached exchange's late HTTP 200
        cleared a tombstone another exchange had just written (a revoked family
        reading ALIVE, so every later boot re-POSTed it), and the same late write
        erased a rotation a peer had persisted in between. An error BEFORE this
        path could not fix it either: with two slow exchanges the tombstone's own
        compare-and-skip saw the row moved and never wrote the marker at all,
        because the row it inspected had itself been moved by an exchange the
        revocation invalidated.

        So the write re-reads the row immediately before writing and persists
        only while the payload still holds the refresh token THIS exchange
        presented.

        A row that is gone ENTIRELY is treated as the same fact, not as licence
        to re-create: an explicitly removed row stays removed, so a `/mcp logout`
        or a `/mcp reauth` that lands while our exchange is in flight is never
        silently undone by a refresh that was already on the wire (QA round 2,
        Q6). This used to re-create the row on the stated reasoning that
        "absence is not evidence that somebody replaced the grant" — and that
        half is still true, which is why the three-valued
        :meth:`has_stored_row` decides it: a DEFINITE absence is an act by
        another writer and this write is dropped with an INFO line naming the
        writer and the reason, while an UNREADABLE store
        (:meth:`has_stored_row` returns ``None``) is not evidence of removal
        either and keeps the old behaviour, the rotation is still written. That
        direction is deliberate and is the one the family's safety rests on: a
        rotation we drop while the spent token stays in the row is re-presented
        by the next refresh, which is the reuse-detecting POST that revokes
        every session. Dropping a rotation costs at most one interactive
        sign-in; keeping a spent token costs the whole family.

        This is now symmetric with :meth:`mark_grant_dead`, which declines to
        write on a payload that no longer holds the token it rejected. Two
        writers racing a removal must give the same answer, and before this fix
        they gave opposite ones.

        Two disciplines separate this from :meth:`set_tokens`:

        * the dead-grant marker is NEVER cleared here. Only an interactive grant
          may un-dead a grant; a refresh-derived token is exactly the thing the
          marker says the authorization server revoked, so clearing it would
          resurrect a family it has already killed. The write still happens —
          the rotation is real and worth keeping for support — and the marker
          keeps it from ever being presented.
        * a dropped write is logged at INFO, naming this writer and the reason.
          A lost rotation is what support has to be able to read out of the log
          after an incident; it is never a debug detail.

        The first-grant path is unaffected: ``set_tokens`` still creates the row
        for a completed interactive grant. A refresh can only ever run against a
        row that already held the token it presented, so absence here always
        means a REMOVAL that raced us, never a first grant.

        A NEW CHAIN MUST GO THROUGH :meth:`set_tokens`, never through here. This
        method is the only writer that CARRIES a chain stamp forward
        (:data:`GRANT_CHAIN_KEY`), so an interactive grant routed through it
        would be classified as a continuation of the chain the session failed
        on. The cost is a missed heal (the block stays, no storm) — it fails
        safe, which is why the funnel split is documented here rather than
        enforced.

        The return value is NOT acted on by its only caller,
        (:func:`_perform_refresh_exchange` discards it and reports
        ``"refreshed"`` either way — see the comment at that call), so what a
        dropped write buys the operator is the INFO line above and nothing more.
        That is still a real gain: the row keeps the presented (spent) token with
        the write-ahead marker armed, so the next refresh refuses on it exactly as
        the refusal policy always did, instead of a drop being indistinguishable
        from a success. Turning the drop into its own ``RefreshOutcome`` would
        change what every caller of the exchange switches on — the refusal and
        marker path — which is deliberately out of this change's scope (reviewer
        round 1, R1-3). No caller consumes it: the only call site discards it,
        and this module's tests pin the INFO line rather than the return value.

        Caller: :func:`_perform_refresh_exchange`, which holds the refresh lock
        across this call, so the only writers it races are the ones that
        deliberately do not take the lock (a completed interactive login, the
        SDK's client-info writes, a `/mcp logout`).

        Returns ``True`` when the response was written, and ``False`` when the
        write was DROPPED — a case the previous contract could not express at
        all, because ``_write`` swallowed the failure while this method returned
        ``True`` unconditionally. That return is what d3 fixes; the paragraph
        above is the honest account of WHO reads it, and the answer is that the
        caller does not branch on it, so a drop reaches the operator through
        this method's own INFO line rather than through the caller's control
        flow.
        """
        creds = self._read()
        if self._row_was_removed():
            logger.info(
                "MCP token refresh for %s was NOT persisted: the credential row was "
                "removed while this exchange was in flight (a logout or reauth), so "
                "the removal is honoured rather than re-created "
                "[writer: McpTokenStorage.store_refresh_result]",
                self.server_url,
            )
            return False
        if creds is not None and not _payload_holds_refresh_token(creds, presented_refresh_token):
            logger.info(
                "MCP token refresh for %s was NOT persisted: the stored grant moved on "
                "(another writer rotated it first), so the newer state is left "
                "untouched [writer: McpTokenStorage.store_refresh_result]",
                self.server_url,
            )
            return False
        creds = creds or {}
        # The chain stamp is READ BEFORE the write that consumes both of the
        # values it is derived from. A rotation CONTINUES the chain it came
        # from, so the new stamp is {issued_at: <the stamp this row already
        # carried>, attested_at: <the tokens_obtained_at written just below>} —
        # see :data:`GRANT_CHAIN_KEY`. Computing it after this write would mint
        # a fresh stamp on every rotation, which is exactly the self-write storm
        # the key exists to stop — and it is now the ONLY thing that keeps our own
        # rotation from reading as a new chain, because the read no longer has an
        # attestation check to fall back on: a rotation that minted instead of
        # carrying would re-arm every block on every tick (measured on the tree
        # before the carry existed: 30 connects over 30 polls).
        #
        # The dropped-write cases above (a removed row, a grant that moved on)
        # never reach here and are correct as they stand: the row still holds the
        # token we presented, i.e. the same chain, with the same stamp.
        previous_chain = _chain_stamp_of(creds)
        creds["tokens"] = tokens.model_dump(mode="json")
        obtained_at = time.time()
        creds[TOKENS_OBTAINED_AT_KEY] = obtained_at
        creds[GRANT_CHAIN_KEY] = {
            "issued_at": previous_chain,
            "attested_at": obtained_at,
        }
        # The exchange DID get an answer, so any write-ahead send marker is
        # resolved by construction: the response is the acknowledgement.
        creds.pop(GRANT_UNCONFIRMED_SEND_KEY, None)
        if GRANT_DEAD_AT_KEY in creds:
            logger.info(
                "MCP token refresh for %s persisted a rotation while its grant is marked "
                "dead; the dead-grant marker is KEPT so the token is never presented "
                "[writer: McpTokenStorage.store_refresh_result]",
                self.server_url,
            )
        if not self._write(creds):
            logger.info(
                "MCP token refresh for %s was NOT persisted: the credential store "
                "refused the write (a store closed by teardown, or a failed upsert), "
                "so the rotation this exchange received is LOST and the row still "
                "holds the refresh token the exchange presented "
                "[writer: McpTokenStorage.store_refresh_result]",
                self.server_url,
            )
            return False
        return True

    def mark_send_unconfirmed(self, presented_refresh_token: str) -> _SendKey | None:
        """Arm the write-ahead marker for a token an exchange is about to present.

        Called BEFORE the POST is written, while the refresh lock is held: that
        ordering is the whole point. A process that dies between the write and
        the response takes all in-memory knowledge with it, and the next boot
        would present a token the server may already have spent — the
        reuse-detection POST that revokes the family. The marker is the only
        channel that survives that death.

        Best-effort like every other write here: a store failure must not stop
        the POST, and losing the marker just restores the pre-marker behaviour.

        A row removed underneath us (a ``/mcp logout`` racing this exchange) is
        NOT re-created, which is the symmetry ``store_refresh_result`` and
        ``mark_grant_dead`` already keep: an explicitly removed credential stays
        removed, and a marker arming a presentation for a row that no longer
        exists protects nothing. The refusal is logged at INFO rather than
        silently swallowed, because a refresh running against a deleted row is
        something support has to be able to read out of the log.
        """
        if self._row_was_removed():
            logger.info(
                "MCP send marker for %s was NOT armed: the credential row was removed "
                "while this exchange was being set up (a logout or reauth), so the "
                "removal is honoured rather than re-created "
                "[writer: McpTokenStorage.mark_send_unconfirmed]",
                self.server_url,
            )
            return None
        creds = self._read() or {}
        digest, at = _refresh_token_digest(presented_refresh_token), time.time()
        creds[GRANT_UNCONFIRMED_SEND_KEY] = {"digest": digest, "at": at}
        self._write(creds)
        # Partition the in-memory lookup by server without retaining its URL.
        return at, digest, hash(self.server_url)

    def clear_send_unconfirmed(self) -> None:
        """Resolve the send marker: the exchange reached a DEFINITIVE answer.

        Called only for an answer that proves our presented token was not left
        spent (see :func:`_answer_resolves_send_marker`), and for a connect-phase
        failure (the token never reached the wire, so nothing was spent).
        Deliberately NOT called for the two other shapes, which is the whole
        point of the marker:

        * the request was written and no answer arrived — the state the marker
          describes;
        * an answer that does not prove anything about our token, such as a
          ``5xx`` or a ``429``. A provider that commits a rotation and THEN
          fails the response leaves the row holding a spent token, so clearing
          the marker there would let the next connect re-present it: the
          reuse-detection POST that revokes the whole family (review round 2,
          minor 2). Keeping it costs at most one interactive sign-in — and since
          a marked token is never presented again, it can also never be
          double-spent, which is the property that matters more.
        """
        creds = self._read()
        if creds is None or GRANT_UNCONFIRMED_SEND_KEY not in creds:
            return
        creds.pop(GRANT_UNCONFIRMED_SEND_KEY, None)
        self._write(creds)

    def send_unconfirmed(self, refresh_token: str | None = None) -> bool:
        """Whether a LIVE marker says ``refresh_token`` may already be spent.

        ``refresh_token`` defaults to the stored one, which is the question the
        refresh path asks before it POSTs. A marker whose digest does not match
        is STALE — a peer has rotated the row since — and is cleared on the way
        past rather than believed: suppressing a healthy, newly rotated token
        because of an unrelated send is a false positive the user pays for with a
        browser visit. Expiry is applied the same way, so a marker that never
        resolved cannot suppress a server's refresh indefinitely (see
        :data:`UNCONFIRMED_SEND_TTL_S`).

        Read-modify-write, like :meth:`mark_grant_dead` and for the same reason:
        clearing a stale marker is part of answering the question, and a stale
        marker left in place would be re-evaluated (and re-cleared) forever.
        """
        creds = self._read()
        if creds is None:
            return False
        marker = creds.get(GRANT_UNCONFIRMED_SEND_KEY)
        if not isinstance(marker, dict):
            if marker is not None:
                # A malformed marker cannot be compared against anything, so it
                # can never be believed; drop it rather than keep consulting it.
                self.clear_send_unconfirmed()
            return False
        target = refresh_token
        if target is None:
            stored = creds.get("tokens")
            target = stored.get("refresh_token") if isinstance(stored, dict) else None
        if _live_unconfirmed_send(marker, target):
            key = marker["at"], marker["digest"], hash(self.server_url)
            _observe_refresh(_UNCONFIRMED_FAILURES.get(key))
            return True
        self.clear_send_unconfirmed()
        return False

    def grant_marker(self) -> GrantMarker | None:
        """``(chain_stamp, grant_is_dead, witness_at)``, or ``None`` if unreadable.

        The identity of the grant currently stored for this server, read in ONE
        row fetch. Callers use it to answer "has somebody obtained a different
        grant since I last looked?" without caring what the grant is.

        The float is the CHAIN stamp (:func:`_chain_stamp_of`), not the row's
        raw ``tokens_obtained_at``: a refresh rotation carries its chain's stamp
        forward, so only a NEW grant — an interactive login, a logout, or a row
        removal — moves it. The distinction is what lets an auth block mean "the
        grant I failed on was replaced" instead of "the row got newer", which is
        the difference between a session that heals on a peer's ``/mcp reauth``
        and a fleet that re-arms its own block on every rotation it performs.

        ``witness_at`` is the THIRD element and it was added on purpose rather
        than bolted on: a chain stamp can only report a REPLACED grant, and a
        sibling's refresh continues the chain, so a session blocked by a
        temporary provider rejection needs positive evidence that the chain WORKS
        (:data:`GRANT_OK_KEY`). It is read from the SAME fetch as the other two,
        which is the property that matters — a witness read separately could
        describe a different instant than the stamp it is compared against, and
        the rule that consumes it compares exactly those two. ``None`` means the
        row carries no witness, which is every row written before this key
        existed and every row whose only activity has been failures; the retry
        rule may not move from it or to it.

        ``None`` means the store could not be read, and is deliberately NOT a
        tuple: a sentinel VALUE would compare unequal to the real marker either
        side of a transient failure, so an unreadable store would look exactly
        like a peer's re-auth. For a caller that retries on movement that turns
        a broken store into a refresh-token retry storm — which, against a
        provider running reuse detection, revokes the whole token family (see
        :data:`GRANT_DEAD_AT_KEY`). Unknown has to be representable as unknown.

        Read-only, and the single row read is the point: deriving both fields
        from one fetch costs a third of what calling ``_read_row`` and
        :meth:`grant_is_dead` separately does, and it means the two halves
        describe the SAME instant rather than two reads a write may fall
        between. The chain stamp is derived from that same fetch's payload for
        the same reason — a stamp read separately from the deadline it attests
        could straddle a rotation.

        It reads the store directly rather than through :meth:`_read_row`, which
        cannot serve this caller: ``_read_row`` deliberately converts a store
        FAILURE into the same ``None`` it returns for a row that is simply
        ABSENT, and every other caller wants that (a missing grant and an
        unreadable one both mean "start a fresh flow"). Here the two must stay
        distinguishable — absent is the stable, knowable marker ``(0.0, False)``
        that moves when a peer writes a grant, while unreadable is no
        information at all. Collapsing them is what turns a broken store into a
        retry storm.
        """
        store = self._store
        if store is None:
            # No store configured is a KNOWN state, not a failed read: there is
            # no grant, and there never will be one until a store appears.
            # Every return is a GrantMarker, never a bare tuple: the manager's
            # retry rule reads the fields by NAME, so a two-element tuple here
            # raised AttributeError in the poll the first time it was compared.
            return GrantMarker(0.0, False, None)
        try:
            rows = store.list_credentials(MCP_OAUTH_PROVIDER)
        except Exception:  # noqa: BLE001 — an unreadable store is "unknown", never a value
            logger.debug("MCP grant marker read failed for %s", self.credential_id, exc_info=True)
            return None
        row = next((r for r in rows if r.identity_key == self.server_url), None)
        data = row.data if row is not None and isinstance(row.data, dict) else {}
        if not isinstance(data, dict):
            return GrantMarker(0.0, False, None)
        dead = data.get(GRANT_DEAD_AT_KEY)
        is_dead = isinstance(dead, (int, float)) and not isinstance(dead, bool) and dead > 0
        return GrantMarker(_chain_stamp_of(data), is_dead, _grant_witness_at(data))

    def grant_is_dead(self) -> bool:
        """Whether this row's refresh token is a known-dead grant.

        ``True`` only when :meth:`mark_grant_dead` recorded an ``invalid_grant``
        rejection that no later :meth:`set_tokens` has cleared. Tolerates a
        missing store, row, or key by returning ``False``, like every other read
        here: an unreadable store must never suppress a refresh that might work.
        """
        creds = self._read()
        if creds is None:
            return False
        marker = creds.get(GRANT_DEAD_AT_KEY)
        return isinstance(marker, (int, float)) and not isinstance(marker, bool) and marker > 0

    def mark_grant_dead(self, *, rejected_refresh_token: str | None = None) -> bool:
        """Record that this row's refresh token was rejected as ``invalid_grant``.

        Best-effort: a store failure here must not break the connect that is
        already failing over a dead grant, so it degrades to writing nothing
        rather than raising. See :data:`GRANT_DEAD_AT_KEY` for why this carries
        no expiry.

        ``rejected_refresh_token`` makes the FRESHNESS RE-READ a
        compare-and-skip, and it exists because the marker is a whole-payload
        read-modify-write: a sibling that persisted a fresh rotation between
        our read and our write otherwise had a live token rewritten as dead (or
        its token erased by our pre-rotation snapshot) and stayed suppressed
        until an interactive login. Re-reading here and writing only when the
        row still holds the token the server rejected keeps the write inside
        the window it was computed in. It mirrors the check-then-write
        convention ``providers.auth_store.AuthStore`` already uses, rather than
        introducing a second write primitive.

        Returns ``True`` when the marker was written, ``False`` when it was
        skipped or the write failed. A row removed underneath us (a racing
        ``/mcp logout``) is the ``False`` case, whatever the token argument: the
        removal is honoured, which is the answer its two sibling mutators give
        too (review round 3, M1).

        Its caller :func:`_perform_refresh_exchange` holds
        :func:`_oauth_refresh_lock` for the whole call, and writes through the
        same lock the FRESHNESS-conditioned sibling write uses
        (:meth:`store_refresh_result`), so the two can never disagree about
        which writer owns the grant; the remaining gap is against writers that
        deliberately do NOT take the lock — the interactive-login completion and
        the client-info writes that go through the SDK — so this narrows the
        window to the microseconds between the compare and the write instead of
        the whole exchange. The gap used to be bounded by
        :data:`REFRESH_LATE_RESPONSE_GRACE_S`, not by microseconds, because the
        detached exchange wrote with no lock at all; it does not any more.

        Deliberately does NOT touch :data:`GRANT_CHAIN_KEY`. A tombstone is a
        verdict about the chain the row already holds, not a new chain, so
        moving the chain stamp here would make a rejected grant look like a
        replacement and buy a retry nobody earned. See that key's contract for
        the full list of writers that must leave it alone.
        """
        try:
            if self._row_was_removed():
                # Same answer as its two siblings, for the same reason (review
                # round 3, M1): a tombstone on a row the user just deleted is
                # re-creating the credential the removal asked us to forget. The
                # freshness compare below only covers the case where a token IS
                # given; without this guard the no-token call re-created the row.
                logger.info(
                    "MCP dead-grant marker for %s was NOT written: the credential row "
                    "was removed (a logout or reauth), so the removal is honoured "
                    "rather than re-created [writer: McpTokenStorage.mark_grant_dead]",
                    self.server_url,
                )
                return False
            creds = self._read() or {}
            if rejected_refresh_token is not None and not _payload_holds_refresh_token(
                creds, rejected_refresh_token
            ):
                return False
            creds[GRANT_DEAD_AT_KEY] = time.time()
            self._write(creds)
            return True
        except Exception:  # noqa: BLE001 — marking is an optimisation, never a gate
            logger.debug(
                "MCP dead-grant marker write failed for %s", self.credential_id, exc_info=True
            )
            return False

    def record_grant_ok(self) -> bool:
        """Record that a connect STOOD UP on the grant this row holds.

        The only writer of :data:`GRANT_OK_KEY`, and the only POSITIVE signal
        this subsystem has: every other persisted fact about a grant is a verdict
        about its failure (a tombstone, a send marker) or a statement that it was
        replaced (the chain stamp). A session blocked over a temporary
        provider-side rejection has neither — a sibling's rotation carries the
        chain, so the stamp never moves, and measured with real processes the
        blocked session stayed ``auth-required`` through 60 polls while its
        sibling served a request on that very row (QA round 1, Q1).

        Returns ``True`` when the witness was written and ``False`` when it was
        skipped — no row, no grant in the row, or the row moved under us — or
        when the write was refused.

        Why the write is CONDITIONED on ``tokens_obtained_at``: this is a
        whole-payload read-modify-write, like every other writer here, so a
        rotation landing between our read and our write would be undone by our
        snapshot. For a witness that means putting the SPENT refresh token back —
        the one thing a rotation is never allowed to lose, because the next
        refresh then re-presents it and a reuse-detecting provider revokes the
        whole family (see :data:`GRANT_DEAD_AT_KEY`). Re-reading and writing only
        when the timestamp is unchanged is the same check-then-write convention
        :meth:`mark_grant_dead` already uses, rather than a second write
        primitive. Skipping costs one witness, which buys nobody a retry and
        costs nobody a rotation. Guarded by
        ``test_the_success_witness_never_clobbers_a_racing_rotation``.

        Why it never raises: the witness exists for OTHER processes, and every
        caller is a connect that has already succeeded. A store failure here must
        not turn a working server into a failed connect, so it degrades to
        writing nothing — the same best-effort contract as the marker writes.
        """
        try:
            creds = self._read()
            if creds is None or not payload_carries_grant(creds):
                # Nothing to attest: no row, or a registration-only row. Unlike
                # the tombstone this cannot re-create a row the user just deleted
                # — the payload written below is the one we READ, so a racing
                # removal leaves us with nothing to write.
                return False
            stamp = _chain_stamp_of(creds)
            obtained = _as_float(creds.get(TOKENS_OBTAINED_AT_KEY))
            fresh = self._read()
            if fresh is None or not payload_carries_grant(fresh):
                return False
            if _as_float(fresh.get(TOKENS_OBTAINED_AT_KEY)) != obtained:
                logger.debug(
                    "MCP success witness for %s was NOT written: the row rotated between "
                    "the read and the write, and our payload is older than the rotation "
                    "[writer: McpTokenStorage.record_grant_ok]",
                    self.server_url,
                )
                return False
            fresh[GRANT_OK_KEY] = {"at": time.time(), "chain": stamp}
            return self._write(fresh)
        except Exception:  # noqa: BLE001 — a witness is never worth failing a live connect
            logger.debug(
                "MCP success witness write failed for %s", self.credential_id, exc_info=True
            )
            return False

    def stored_token_expiry(self) -> float | None:
        """Epoch seconds at which the stored access token expires, if knowable.

        ``None`` means "no opinion" — no row, no token, or a token the server
        quoted no lifetime for — and callers must then leave the SDK's own
        default (treat as valid) alone: a provider that issues non-expiring
        tokens and no refresh token would otherwise be forced through a full
        re-authorization on every launch.

        Legacy rows written before :meth:`set_tokens` recorded the issue time
        fall back to the ``updated_at`` this instance snapshotted when it opened
        (milliseconds). That is an UPPER BOUND on the issue time, not the issue
        time: the store stamps the column on every write to the row, and
        client-info writes touch the same row without touching the tokens. So
        the fallback can read a genuinely expired token as live — never the
        reverse — and the cost of being wrong is the one browser grant that used
        to happen every launch. It is self-healing: that grant writes
        ``tokens_obtained_at``, and the row never takes the fallback again.

        Using the snapshot rather than a fresh read is what keeps THIS process's
        own ``seed_client_info`` from resetting the bound to "now" before we can
        read it, which would make the migration a guaranteed no-op for exactly
        the pinned-client servers that seed exists to serve.
        """
        row = self._read_row()
        if row is None:
            return None
        data = row.data if isinstance(row.data, dict) else {}
        tokens = data.get("tokens")
        if not isinstance(tokens, dict):
            return None
        expires_in = tokens.get("expires_in")
        if not isinstance(expires_in, (int, float)) or expires_in <= 0:
            return None
        obtained_at = data.get(TOKENS_OBTAINED_AT_KEY)
        if not isinstance(obtained_at, (int, float)) or obtained_at <= 0:
            if self._row_updated_at_at_open <= 0:
                return None
            obtained_at = self._row_updated_at_at_open / 1000.0
        return float(obtained_at) + float(expires_in)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        """Stored client registration (DCR result or pinned config), or ``None``.

        A stored registration whose redirect URIs still point at the legacy
        :data:`LEGACY_CALLBACK_PORT` is stale by definition — the runtime now
        advertises a different loopback port, so that registration can never
        complete a grant (the provider rejects the authorization redirect with
        ``redirect_uri_mismatch``, and because ``client_info`` is present the
        SDK never re-runs DCR — a dead-end with no in-app recovery). Dropping
        it here, before the SDK reads it, lets the flow re-register (DCR
        servers) or re-seed (pinned ``client_id`` servers, which
        :meth:`seed_client_info` rewrites on the next login) against the new
        redirect URI.
        """
        creds = self._read()
        info = creds.get("client_info") if creds is not None else None
        if not isinstance(info, dict):
            return None
        if self._redirect_uris_use_legacy_port(info):
            logger.info(
                "Discarding MCP client registration for %s: its redirect URIs "
                "still target the legacy :%d callback, which can no longer "
                "complete a grant; it will re-register on this login.",
                self.credential_id,
                LEGACY_CALLBACK_PORT,
            )
            if creds is not None:
                creds.pop("client_info", None)
                self._write(creds)
            return None
        try:
            from mcp.shared.auth import OAuthClientInformationFull

            return OAuthClientInformationFull.model_validate(info)
        except Exception:
            logger.debug(
                "Stored MCP client info invalid for %s",
                self.credential_id,
                exc_info=True,
            )
            return None

    @staticmethod
    def _redirect_uris_use_legacy_port(info: dict[str, Any]) -> bool:
        """True when any stored redirect URI targets the legacy callback port."""
        uris = info.get("redirect_uris") or []
        if not isinstance(uris, list):
            return False
        for uri in uris:
            if not isinstance(uri, str):
                continue
            try:
                port = urlparse(uri).port
            except ValueError:
                continue
            if port == LEGACY_CALLBACK_PORT:
                return True
        return False

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        """Persist a dynamic-client registration (RFC 7591)."""
        creds = self._read() or {}
        creds["client_info"] = client_info.model_dump(mode="json")
        self._write(creds)

    def has_grant_for_other_client(self, target_client_id: str) -> bool:
        """Whether this row holds stored tokens paired with a different ``client_id``.

        Used by :func:`wire_oauth_auth` so auto-selecting a pre-registered
        client (such as Radient's ``lop-mcp``) never clobbers a live grant's
        ``client_info`` on disk and leaves a split-brain
        ``(client_id, refresh_token)`` pair.
        """
        creds = self._read()
        if not payload_carries_grant(creds):
            return False
        info = creds.get("client_info") if creds is not None else None
        if not isinstance(info, dict):
            return False
        existing_client_id = info.get("client_id")
        return (
            isinstance(existing_client_id, str)
            and bool(existing_client_id)
            and existing_client_id != target_client_id
        )

    def replace_dead_grant_with_client_info(
        self,
        client_id: str,
        client_secret: str | None = None,
        *,
        issuer: str | None = None,
    ) -> bool:
        """Atomically clear a known-dead grant and seed ``client_info``.

        Used when an interactive login migrates a tombstoned grant (such as a
        revoked ``mcp_dcr_*`` grant) to a pre-registered public client like
        ``lop-mcp``: writing ``client_info`` alone while leaving the old
        client's dead ``tokens`` behind would create a mismatched
        ``(client_id, refresh_token)`` pair on disk. Re-verifies
        :data:`GRANT_DEAD_AT_KEY` on the same read so a concurrent live
        replacement is never discarded.
        """
        from mcp.shared.auth import OAuthClientInformationFull

        creds = self._read()
        if not isinstance(creds, dict):
            return False
        dead = creds.get(GRANT_DEAD_AT_KEY)
        if not (isinstance(dead, (int, float)) and not isinstance(dead, bool) and dead > 0):
            return False
        info = OAuthClientInformationFull(
            client_id=client_id,
            client_secret=client_secret,
            token_endpoint_auth_method="client_secret_post" if client_secret else "none",
            issuer=issuer,
        )
        for key in (
            "tokens",
            TOKENS_OBTAINED_AT_KEY,
            GRANT_DEAD_AT_KEY,
            GRANT_UNCONFIRMED_SEND_KEY,
            GRANT_CHAIN_KEY,
            GRANT_OK_KEY,
            GRANT_PROVENANCE_KEY,
        ):
            creds.pop(key, None)
        creds["client_info"] = info.model_dump(mode="json")
        return self._write(creds)

    def seed_client_info(
        self,
        client_id: str,
        client_secret: str | None = None,
        *,
        issuer: str | None = None,
    ) -> None:
        """Synchronously pre-seed a pinned client registration (MCP-11).

        Same persistence path as :meth:`set_client_info` but callable from
        sync wiring code: when the config supplies a ``client_id`` the SDK
        finds it via ``get_client_info`` and skips dynamic client
        registration entirely — required for providers whose redirect URI was
        registered against a fixed loopback port (pinned-redirect providers).

        ``token_endpoint_auth_method`` must be stamped here, not left at its
        ``None`` default: the SDK's ``prepare_token_auth`` only sends the
        ``client_secret`` when the method names a secret-based scheme, so a
        seed that omits it reaches the token endpoint with no secret at all
        and the provider rejects the exchange (HubSpot: ``BAD_CLIENT_SECRET``).
        Because :func:`wire_oauth_auth` re-seeds on EVERY login, a value
        hand-patched into the store is overwritten before it can be used —
        the method has to be correct at the source. ``client_secret_post``
        matches the providers that pin a client (and HubSpot's advertised
        ``token_endpoint_auth_methods_supported``); with no secret the method
        is ``none``.

        ``issuer`` stamps the SEP-2352 issuer binding on pre-registered
        registrations (e.g. Radient's ``lop-mcp`` -> ``https://api.radienthq.com``)
        so the SDK's ``credentials_match_issuer`` check accepts the genuine
        authorization server without re-registering and discards the credentials
        if discovery ever points at a different issuer. Only ``client_info`` is
        updated; ``GRANT_CHAIN_KEY`` and all other stored fields stay untouched.
        """
        from mcp.shared.auth import OAuthClientInformationFull

        info = OAuthClientInformationFull(
            client_id=client_id,
            client_secret=client_secret,
            token_endpoint_auth_method="client_secret_post" if client_secret else "none",
            issuer=issuer,
        )
        creds = self._read() or {}
        creds["client_info"] = info.model_dump(mode="json")
        self._write(creds)


#: Server URLs OBSERVED to answer an MCP request with 401/403 during this
#: process's lifetime, mapped to whether OAuth metadata discovery then found an
#: authorization server for them.
#:
#: Why this exists: a config imported from a foreign tool (Codex's
#: ``config.toml``, issue #367) carries only a ``url`` and no ``auth`` block,
#: because that tool holds its OAuth grants elsewhere. Nothing in the static
#: config says the server needs OAuth, so the auth-capable paths
#: (``_build_oauth_auth``, ``_ensure_oauth_fresh``, ``/mcp login``) all declined
#: it and the connect went out unauthenticated. The server's own 401 challenge
#: is the authoritative signal, so we record it when we see it and let the
#: gates consult it. This is deliberately TRANSPORT-level and names no config
#: source: any config that omits an auth block benefits identically.
#:
#: Per-process and observation-only by design. It is not a cache that has to be
#: invalidated: the durable cross-process signal that a server uses OAuth is a
#: stored credential row (see :func:`server_has_stored_grant`), which is what
#: makes a RESTART re-authenticate rather than re-observe a 401 first.
OAUTH_CHALLENGES: dict[str, bool] = {}


def record_oauth_challenge(server_url: str, *, oauth_available: bool) -> None:
    """Remember that ``server_url`` answered with an authorization challenge.

    ``oauth_available`` is whether discovery found an authorization server.
    A True observation is never downgraded by a later False: discovery is a
    network call that can fail transiently, and forgetting that a server is
    OAuth-capable would put the user back on the dead-end message.
    """
    if oauth_available or server_url not in OAUTH_CHALLENGES:
        OAUTH_CHALLENGES[server_url] = oauth_available


def forget_refused_challenge(server_url: str) -> None:
    """Drop a "401/403 with no OAuth" observation once it stops being true.

    The desktop catalog reads a ``False`` entry as "this server needs a key it
    has nowhere to put" (``catalog._needs_unbound_key``) and says so on the row
    (``signed_in: false`` + ``add_key``). Nothing else ever removes the entry,
    so after a later connect SUCCEEDED — a transient WAF or rate-limit 403 that
    cleared — the row kept claiming it for the life of the daemon (review
    round 3, R3-m2). Only a ``False`` entry is dropped: a ``True`` one is
    evidence an authorization server exists, which a success does not disprove
    and :func:`record_oauth_challenge` deliberately never downgrades.
    """
    if OAUTH_CHALLENGES.get(server_url) is False:
        del OAUTH_CHALLENGES[server_url]


def server_has_stored_grant(server_url: str, store: StructuralAuthStore | None = None) -> bool:
    """True when an OAuth credential row already exists for ``server_url``.

    This is the honest basis for choosing between ``/mcp login`` (we have
    never held a grant here) and ``/mcp reauth`` (we hold one and the server
    just rejected it), and it is also the DURABLE signal that a server without
    an explicit ``auth`` block authenticates over OAuth — the observed-challenge
    ledger above is per-process, so without this a restart would connect
    unauthenticated again and ignore a perfectly good stored token.

    A row is NOT enough: the same row also carries ``client_info``, the dynamic
    client registration the SDK writes when it merely DISCOVERS a server, well
    before any user authorizes. Counting that as a grant made a server nobody
    had ever logged into report "authorization expired — run /mcp reauth",
    sending the user to replace a credential that was never issued. Only an
    actual token payload counts.

    Never raises: an unreadable store degrades to "no stored grant", which
    costs a wording nuance rather than a connect.
    """
    try:
        payload = McpTokenStorage(server_url, store)._read()
    except Exception:  # noqa: BLE001 — the store is best-effort here
        logger.debug("stored-grant lookup failed for %s", server_url, exc_info=True)
        return False
    return payload_has_usable_grant(payload if isinstance(payload, dict) else None)


def payload_has_usable_grant(payload: dict[str, Any] | None) -> bool:
    """Whether a row payload holds a grant the runtime would USE before borrowing.

    THE ONE RULE behind :func:`server_has_stored_grant` and the value-free
    ``usable_grant`` boolean :func:`mcp_grant_diagnostics` exports to readiness.
    Readiness must answer the same question the runtime does: when it counted any
    row as a login, a registration-only row (the ``client_info`` the SDK writes on
    first discovery) told a non-technical operator to "sign in again on <node>"
    while that node's sessions were quietly borrowing a working share (F-READY-1).
    Two copies of this test are how the two answers drift apart again.

    Deliberately NOT the diagnostics' wider ``fenced`` test: a live
    unconfirmed-send marker does not stop the runtime choosing the local grant,
    so it must not stop readiness from calling the row local either.
    """
    if not isinstance(payload, dict) or not payload_carries_grant(payload):
        return False
    # A ROW IS NOT A USABLE CREDENTIAL (real-node QA). A registration-only row,
    # an emptied row left by a failed write, or a row whose refresh token the
    # provider already rejected all HAVE a row and none of them can serve a
    # bearer. Counting them as a local grant made the local path win over the
    # broker and produced a bare 401 with no borrow attempted — the server a peer
    # could have served stayed dead. A dead marker is the row's own tombstone and
    # outranks the token fields: it is only cleared by a NEW interactive grant.
    dead = payload.get(GRANT_DEAD_AT_KEY)
    if isinstance(dead, (int, float)) and not isinstance(dead, bool) and dead > 0:
        return False
    tokens = payload.get("tokens")
    if not isinstance(tokens, dict):
        return False
    for field in ("access_token", "refresh_token"):
        value = tokens.get(field)
        if isinstance(value, str) and value.strip():
            return True
    return False


def _live_unconfirmed_send(marker: Any, target: Any) -> bool:
    """Read-only half of send_unconfirmed, also used by grant diagnostics."""
    if not isinstance(marker, dict):
        return False
    at = marker.get("at")
    live = (
        isinstance(at, (int, float))
        and not isinstance(at, bool)
        and 0 <= time.time() - at <= UNCONFIRMED_SEND_TTL_S
    )
    return bool(
        live
        and isinstance(target, str)
        and target
        and marker.get("digest") == _refresh_token_digest(target)
    )


def mcp_grant_diagnostics(
    server_url: str, store: StructuralAuthStore | None, *, unreadable: bool = False
) -> dict[str, Any]:
    """One URL-row snapshot, with no material, network request or authority claim.

    finite_only names the EXISTING explicit URL placement/broker path, not
    permission to share or a new lifetime bound on that placement: existing URL
    holders may persist through reauthentication. A short-lived minted access
    grant is not the holder permission's TTL. Identity has no authoritative
    producer in this slice, so even native provenance cannot assert automatic
    account-scoped inheritance.
    Missing timing is UNKNOWN, never inferred from JWTs or mutable updated_at.
    refresh_presence is stored refresh-credential presence, NOT a promise that
    the issuer supports refresh or that it will succeed. access_state=present
    means material exists without a known expiry/fence, NOT request-verified
    usability. scopes_known requires a server-returned scope on the native
    response; the SDK's fallback to requested scopes cannot establish it. No
    identity, token, digest or account label is exported by this observation.
    """
    unknown: dict[str, Any] = {
        "has_row": None,
        # ``has_row`` is ANY row (registration included); ``usable_grant`` is the
        # runtime's own answer (:func:`payload_has_usable_grant`). Readiness reads
        # the latter so it never sends an operator to repair a login nobody holds.
        "usable_grant": None,
        "provenance": "unknown",
        "identity_verified": False,
        "identity_state": "scope_unknown",
        "sharing_mode": "unavailable",
        "refresh_presence": "unknown",
        "expiry_known": False,
        "grant_chain_at": None,
        "scopes_known": False,
        "access_state": "unknown",
    }
    if unreadable:
        return unknown
    try:
        row = (
            next(
                (
                    r
                    for r in store.list_credentials(MCP_OAUTH_PROVIDER)
                    if r.identity_key == server_url
                ),
                None,
            )
            if store is not None
            else None
        )
        payload = getattr(row, "data", None)
        data = payload if isinstance(payload, dict) else {}
    except Exception:  # noqa: BLE001 — unreadable is not a missing user login
        return unknown
    tokens = data.get("tokens")
    tokens = tokens if isinstance(tokens, dict) else {}
    has_grant = payload_carries_grant(data)
    refresh = bool(tokens.get("refresh_token"))
    obtained = _as_float(data.get(TOKENS_OBTAINED_AT_KEY))
    lifetime = _as_float(tokens.get("expires_in"))
    expiry = (
        obtained + lifetime
        if obtained is not None
        and math.isfinite(obtained)
        and obtained > 0
        and lifetime is not None
        and math.isfinite(lifetime)
        and lifetime >= 0
        else None
    )
    metadata = data.get(GRANT_PROVENANCE_KEY)
    metadata = metadata if isinstance(metadata, dict) else {}
    # Refresh rotations CONTINUE this chain; a new local grant moves it. Export
    # the value-free stamp so readiness can tell a newer local login from older
    # broker evidence without inferring either fact from a mutable row timestamp.
    chain_stamp = _chain_stamp_of(data)
    bound_native = (
        metadata.get("kind") == "native"
        and metadata.get("resource_url") == server_url
        and metadata.get("native_event_at") == chain_stamp
    )
    provenance = (
        "copied"
        if "mesh_origin" in data
        else "native" if bound_native else "legacy" if has_grant and not metadata else "unknown"
    )
    # Share the runtime's marker predicate without its stale-marker cleanup:
    # diagnostics must not write, and a stale send is not an unavailable grant.
    fenced = (_as_float(data.get(GRANT_DEAD_AT_KEY)) or 0) > 0 or _live_unconfirmed_send(
        data.get(GRANT_UNCONFIRMED_SEND_KEY), tokens.get("refresh_token")
    )
    access = (
        "dead"
        if fenced
        else (
            "absent"
            if not tokens.get("access_token")
            else "expired" if expiry is not None and expiry <= time.time() else "present"
        )
    )
    return {
        **unknown,
        "has_row": row is not None,
        "usable_grant": row is not None and payload_has_usable_grant(data),
        "provenance": provenance,
        "sharing_mode": (
            "finite_only"
            if has_grant and not fenced and (access == "present" or refresh)
            else "unavailable"
        ),
        "refresh_presence": "present" if refresh else "absent",
        "expiry_known": expiry is not None,
        "grant_chain_at": chain_stamp if math.isfinite(chain_stamp) and chain_stamp > 0 else None,
        "scopes_known": bound_native and metadata.get("scopes_known") is True,
        "access_state": access,
    }


def payload_carries_grant(payload: dict[str, Any] | None) -> bool:
    """Whether a credential row payload holds an actual OAuth grant.

    Split out of :func:`server_has_stored_grant` so the grant-vs-registration
    distinction it documents lives in ONE place. ``mcp_logout_server`` needs
    the same answer about a row it has already opened a storage for, and
    re-deriving the test there would put this rule in two places — the drift
    risk that matters most for a predicate whose whole point is that a
    ``client_info``-only row is not a grant.
    """
    if not payload:
        return False
    tokens = payload.get("tokens")
    if not isinstance(tokens, dict):
        return False
    return bool(tokens.get("access_token") or tokens.get("refresh_token"))


def _as_float(value: Any) -> float | None:
    """``value`` as a float, or ``None`` when it is not a usable number.

    ``bool`` is excluded on purpose: it is an ``int`` in Python, so a stray
    ``True`` would otherwise read as the timestamp ``1.0`` and be accepted as a
    marker — the one shape where a malformed row would silently look valid.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _chain_stamp_of(data: dict[str, Any] | None) -> float:
    """The CHAIN stamp of a row payload: carried by a rotation, moved by a new grant.

    The single place the read rule for :data:`GRANT_CHAIN_KEY` lives, kept next
    to :func:`payload_carries_grant` for the same reason that predicate is kept
    in one place: it is a rule about what a payload MEANS, and a second copy of
    it is how the write in :meth:`McpTokenStorage.store_refresh_result` and the
    read in :meth:`McpTokenStorage.grant_marker` drift apart.

    THE F RULE. Returns the pair's ``issued_at`` whenever the payload carries a
    grant AND the pair holds a readable ``issued_at``; returns
    ``tokens_obtained_at`` when the pair is ABSENT (a legacy row, or the pop in
    :meth:`McpTokenStorage.set_tokens`) or unreadable. A pair that is PRESENT but
    STALE — one a chain-unaware writer moved ``tokens_obtained_at`` out from
    under — is deliberately NOT a chain change, and ``attested_at`` is
    deliberately not consulted: see :data:`GRANT_CHAIN_KEY` for the measured
    mixed-fleet storm that rule produced (main+head 26/26 rotations per process
    over 30 polls, against 1/1 with this rule), and for the one cell this rule
    gives up (an old build's in-place login).

    The failure direction is still chosen, just moved to the case that can still
    be told apart: a NEW chain misread as a continuation leaves an auth block
    that only an interactive grant lifts, whereas a continuation misread as a new
    chain spends a refresh token per tick in every process — and a chain-unaware
    writer makes that second reading MUTUAL, which is why the old rule's
    "bounded-and-extra beats dead-until-restart" arithmetic does not hold against
    an old build. The stuck case has a positive-evidence answer in
    :data:`GRANT_OK_KEY` and an operator remedy; the storm has neither.

    Never raises: a caller comparing markers is deciding whether to spend a
    refresh token, and a malformed row must degrade to "treat it as its own
    chain" rather than propagate into a poller.
    """
    if not payload_carries_grant(data):
        # No grant at all: the stable "absent" marker, and the same value the
        # pre-chain read returned for an empty row — so an empty row keeps never
        # moving a marker rather than appearing to change on every write.
        return 0.0
    assert data is not None  # narrowed by the predicate above
    obtained = _as_float(data.get(TOKENS_OBTAINED_AT_KEY)) or 0.0
    raw = data.get(GRANT_CHAIN_KEY)
    if isinstance(raw, dict):
        issued = _as_float(raw.get("issued_at"))
        if issued is not None:
            return issued
    return obtained


def _grant_witness_at(data: dict[str, Any] | None) -> float | None:
    """The ``grant_ok.at`` a row carries, or ``None`` when it carries none.

    Kept next to :func:`_chain_stamp_of` for the same reason that function is
    kept in one place: it is the read half of a rule about what a payload MEANS,
    and its writer (:meth:`McpTokenStorage.record_grant_ok`) must not be able to
    drift away from it.

    ``None`` is deliberately not a value the retry rule may move from or to. It
    means "this row has never had a recorded success", which is the state of
    every row written before this key existed, of every row whose only activity
    has been failures, and of the row a version of this code that predates the
    key would write. A witness of ``0.0`` would compare equal to the payload of a
    row that never had one, so absence has to be its own value rather than a
    default.
    """
    if not isinstance(data, dict):
        return None
    raw = data.get(GRANT_OK_KEY)
    if not isinstance(raw, dict):
        return None
    return _as_float(raw.get("at"))


def _payload_holds_refresh_token(payload: dict[str, Any] | None, refresh_token: str) -> bool:
    """Whether a payload's stored grant still carries ``refresh_token``.

    The predicate behind :meth:`McpTokenStorage.mark_grant_dead`'s
    compare-and-skip, kept next to :func:`payload_carries_grant` because it is
    the same question asked about a specific token rather than any token: has
    the grant this write was computed from been replaced since?

    False for a payload whose grant was removed entirely (a logout or a
    ``/mcp reauth`` that deleted the row). That is deliberate: the writers that
    remove a grant do NOT take :func:`_oauth_refresh_lock`, so a tombstone
    written after one would re-create a row the user just asked us to forget.
    """
    if not isinstance(payload, dict):
        return False
    tokens = payload.get("tokens")
    if not isinstance(tokens, dict):
        return False
    return tokens.get("refresh_token") == refresh_token


def _refresh_token_digest(refresh_token: str) -> str:
    """Short stable digest of one refresh token, for the send marker.

    Never a credential in its own right: it only ever answers "is the token in
    this row the one an exchange presented?", so keeping the digest rather than a
    second copy of the token keeps the payload from carrying the same live secret
    twice. Truncated, because the question compares a handful of our own tokens
    rather than searching an adversarial keyspace.
    """
    import hashlib

    return hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()[:16]


def _refresh_request_never_sent(exc: BaseException) -> bool:
    """Whether an httpx failure happened BEFORE the request reached the wire.

    The distinction is load-bearing and httpx's own, not a guess: a refresh
    token presented to a rotating provider is spent by the REQUEST, so a failure
    that happened before the request was written leaves the token untouched and
    is an ordinary transient retry, while one that happened after may have spent
    it and must not be retried without an interactive sign-in.

    Pre-send, per httpx's taxonomy: ``ConnectError`` (refused, DNS, TLS
    handshake), ``ConnectTimeout`` / ``PoolTimeout`` (waiting for a connection
    or a pool slot), ``UnsupportedProtocol`` and ``LocalProtocolError`` (the
    request was never even formatted for a socket). Everything else —
    ``ReadTimeout``, ``ReadError``, ``WriteError``, ``WriteTimeout``,
    ``RemoteProtocolError`` — can have been written, so it is treated as suspect.
    That asymmetry is deliberate: a wrongly-suspect failure costs one interactive
    sign-in, a wrongly-trusted one costs the whole token family.

    The annotation is ``BaseException`` because the predicate is TOTAL over
    exceptions by construction: it answers "was this demonstrably pre-send?"
    and anything it does not recognise — including ``asyncio.CancelledError`` —
    answers ``False``, i.e. suspect. That is the conservative answer, and it is
    why the caller needs no special case for cancellation: the caller's ``except
    (httpx.HTTPError, TimeoutError)`` cannot catch a ``CancelledError``, so a
    cancelled send keeps the marker by PROPAGATION, while this predicate — were
    it ever asked — would keep it too. This docstring must not claim a
    classification the caller never requests (review round 2, nit).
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


def _answer_resolves_send_marker(
    status_code: int, *, invalid_grant: bool, rotation_not_committed: bool = False
) -> bool:
    """Whether a token-endpoint ANSWER proves our presented token is not spent.

    The ONE place the marker's clearing rule lives, so no future status-code
    tweak can quietly re-open the family-revoking POST (review round 2, minor
    2). Clearing the marker says "the next connect may present this token
    again", so it is allowed only for an answer that settles the question:

    * ``200`` with a body already parsed into a usable token — the exchange ran,
      so the presented token is consumed and the row holds its replacement.
      :func:`_perform_refresh_exchange` asks only after the body parsed; the
      unreadable-200 shape is ``unacknowledged`` by definition and never reaches
      here;
    * ``400`` whose body names ``invalid_grant`` — the authorization server
      answered that this token is not acceptable (spent, revoked, or already
      rotated away), and the caller records the tombstone that is the outcome.
      There is nothing left for the marker to protect;
    * a ``5xx`` answer that ALSO carries this server's ``X-MCP-Refresh-Rotation:
      not-committed`` assertion (``rotation_not_committed``) — the request did
      not reach the step that consumes the token, so the token is still
      presentable. The status is necessary but never sufficient: a bare 5xx
      without the assertion keeps the marker. Keeping the marker for it costs the user up to
      :data:`UNCONFIRMED_SEND_TTL_S` of refused refreshes and, on a one-hour
      access token, the very sign-in the operator reported. The flag is
      produced by :func:`_non_consumption_assertion` from the HEADER alone:
      no status code and no RFC 6749 error code is accepted as proof, because
      a standard code describes what the server could not do and cannot say
      anything about a token that was already rotated.

    Everything else is an UNKNOWN answer and keeps the marker: ``5xx`` and
    ``429`` (a provider that commits the rotation and THEN fails the response
    would otherwise leave a spent token re-presentable), and any other 4xx that
    is not an ``invalid_grant`` (a refusal that is not readable as a statement
    about our token). The cost is bounded and stated: the marker expires
    (:data:`UNCONFIRMED_SEND_TTL_S`), so an authorization-server outage can cost
    the affected grant ONE interactive sign-in rather than risking a fleet-wide
    revocation. That is the trade this module takes on purpose.

    Rejected alternative, recorded so it is not re-proposed: keying on the 5xx
    STATUS, or on an OAuth error code such as ``temporarily_unavailable``. RFC
    6749 §5.2 does not promise that either implies no rotation, the fixture
    models a provider that rotates and then fails with exactly that status, and
    the cost of being wrong is the family.
    """
    if status_code == 200:
        return True
    return (status_code == 400 and invalid_grant) or (status_code >= 500 and rotation_not_committed)


def _token_is_fresh(tokens: Any, expiry: float | None) -> bool:
    """One refresh-lead predicate for stored and connected access tokens.

    Keep actual expiry separate: the SDK must still send an unexpired access
    token when an EARLY refresh fails, rather than turning an optimisation into
    a dropped request or reauthorization prompt. No lifetime means no guess.
    """
    if tokens is None or not getattr(tokens, "access_token", None):
        return False
    # A fixed lead longer than a short-lived grant would refresh on every
    # request. Reserve at least half its advertised lifetime for normal use;
    # startup and connected sessions must make this identical decision.
    lifetime = getattr(tokens, "expires_in", None)
    lead = min(REFRESH_SKEW_S, lifetime / 2) if lifetime is not None else REFRESH_SKEW_S
    return expiry is None or time.time() < expiry - lead


def _stored_token_is_fresh(storage: "McpTokenStorage", tokens: Any) -> bool:
    """Whether the STORED access token is still comfortably usable.

    The stored-token adapter to :func:`_token_is_fresh`, shared by startup,
    connected sessions and the exchange inside its lock. The exchange uses it
    to notice a peer's rotation while waiting; startup uses it to skip the lock
    in the common case. The connected provider supplies its in-memory deadline.

    An expiry of ``None`` means "no opinion" (see
    :meth:`McpTokenStorage.stored_token_expiry`) and reads as fresh, because a
    provider that quotes no lifetime must not be re-authorized on a guess.
    """
    return _token_is_fresh(tokens, storage.stored_token_expiry())


def server_rejects_oauth(cfg: MCPServerConfig) -> bool:
    """True when this config can NEVER use an OAuth grant — a static fact.

    Two shapes qualify, and both are decidable without touching the network:
    a stdio server (no transport that can carry a bearer token) and a server
    whose config explicitly declares some OTHER auth type. An ``apikey`` entry
    is a statement by the user about how this server authenticates, and
    starting an OAuth flow on it would answer a question they already
    answered — the login must stay a hard refusal there (F3).
    """
    auth = getattr(cfg, "auth", None)
    auth_type = getattr(auth, "type", None) if auth is not None else None
    if auth_type is not None and auth_type != "oauth":
        return True
    return not getattr(cfg, "url", None)


def server_is_oauth_capable(
    cfg: MCPServerConfig,
    store: StructuralAuthStore | None = None,
) -> bool:
    """Whether this server should be connected through the OAuth provider.

    Three ways to qualify, in order of authority:

    1. an explicit ``auth.type == "oauth"`` block — the local-operator format's
       own signal, and the only one that existed before;
    2. a stored OAuth credential for its URL — durable proof across restarts
       that this server authenticates with a grant we already hold;
    3. an observed 401/403 challenge whose discovery found an authorization
       server — the live signal that rescues a config which simply does not
       carry an auth block.

    A server matching none of the three stays unauthenticated, with no
    discovery and no added latency: that is what keeps a genuinely public MCP
    server (``developers.openai.com/mcp``) connecting exactly as it does today,
    and what stops us attaching an OAuth provider to every remote server on
    boot. There is deliberately no "assume yes" mode — an explicit login that
    needs an answer this cannot give asks the network for one instead, via
    :func:`probe_oauth_capability`.
    """
    if server_rejects_oauth(cfg):
        return False
    auth = getattr(cfg, "auth", None)
    if auth is not None and getattr(auth, "type", None) == "oauth":
        return True
    url = getattr(cfg, "url", None)
    if not url:
        return False
    if OAUTH_CHALLENGES.get(url):
        return True
    return server_has_stored_grant(url, store)


async def probe_oauth_capability(
    cfg: MCPServerConfig, store: StructuralAuthStore | None = None
) -> bool:
    """Answer "can this server take an OAuth grant?", asking the network if needed.

    The gate an explicit ``/mcp login`` runs. Whether a server without an auth
    block uses OAuth is not knowable from the config — that is the whole
    problem a foreign-tool import creates — so when the static evidence is
    silent this performs the one RFC 9728/8414 discovery that settles it, and
    records the result for later connects.

    This replaces an earlier "a deliberate login accepts any remote server"
    shortcut, which enabled the command for known-public and API-key servers
    (F3). Paying one metadata round trip is the honest way to keep the first
    login on a fresh import working WITHOUT claiming every URL is
    authenticable: a server that advertises no authorization server is now
    refused with the same message a stdio server gets, instead of being sent
    into a grant that cannot complete.

    The discovery here is FORCED past the process cache. This is the human's
    explicit "ask the network" action, so an answer some connect attempt
    recorded seconds earlier must not be substituted for it — and the cost is
    the same single round trip this gate has always paid.
    """
    if server_is_oauth_capable(cfg, store):
        return True
    if server_rejects_oauth(cfg):
        return False
    url = getattr(cfg, "url", None)
    if not url:
        return False
    try:
        discovered = await discover_oauth_endpoints(url, force=True) is not None
    except Exception:  # noqa: BLE001 — a probe failure must not crash the command
        logger.debug("OAuth capability probe failed for %s", url, exc_info=True)
        return False
    if discovered:
        record_oauth_challenge(url, oauth_available=True)
    return discovered


def oauth_server_names(cwd: str | os.PathLike[str]) -> list[str]:
    """Names of configured OAuth-enabled servers, in config order.

    The ``/mcp login|reauth|logout`` argument lists are filled from this, so
    they offer exactly the servers those commands can act on — a stdio server
    has no OAuth grant to log into or out of, and offering it would be a row
    whose only outcome is a warning notice.

    A server with no explicit ``auth`` block is offered once there is EVIDENCE
    it authenticates — a stored grant, or an observed OAuth challenge — which
    is how a foreign-tool import (Codex, issue #367) reaches this list: its
    connect fails first and records the challenge, so the picker then offers
    exactly the server the user just watched fail.

    Deliberately the STRICT test, unlike the gate that executes a login: a
    suggestion list is a claim that these servers have something to log into,
    and speculatively listing every remote server would fill the picker with
    rows whose only outcome is a warning notice. Typing an unlisted name still
    works (see the TUI's ``_resolve_mcp_server``), so nothing is unreachable.
    """
    from local_operator.mcp.config import load_all_mcp_configs

    configs, _sources = load_all_mcp_configs(cwd)
    return [name for name, cfg in configs.items() if server_is_oauth_capable(cfg)]


def mcp_logout_server(
    name: str,
    cwd: str | os.PathLike[str],
    store: StructuralAuthStore | None = None,
) -> str | None:
    """Remove the stored OAuth credential for one configured server.

    Returns an error string on failure, ``None`` on success — the two callers
    (CLI and TUI) phrase their own output, so the helper reports outcomes,
    not prose. All three failure shapes — unknown name, non-OAuth config,
    nothing stored — are reported as errors, but they are DIFFERENT errors:
    a name the config does not know is a typo the user wants told about,
    while a known OAuth server holding no credential is a no-op worth
    distinguishing from a successful removal (the caller's message says
    which).

    A FAILED delete is none of those three and does not come back as a string
    at all: it raises :class:`McpCredentialDeleteError`, because the row is
    still on disk and a caller must not be able to mistake that for the benign
    "nothing was stored" outcome.

    That raise is part of the contract, so every call site handles it. Named
    rather than asserted, because "all callers handle this" is a claim that
    silently decays the moment somebody adds the next caller — and it already
    did once: ``mcp logout`` was left bare when the raise was introduced, and
    a locked store printed a stack trace where it used to print one line.

    * :func:`clear_for_reauth` catches it explicitly in both of its arms and
      converts it into the refusal that stops the login;
    * ``cli.mcp_command``'s ``logout`` branch catches it and prints one error
      line, because reaching ``main``'s generic handler means a traceback;
    * :func:`~local_operator.mcp.grants.logout_server` and
      :func:`~local_operator.mcp.grants.clear_for_reauth_server` funnel it
      through their ``except Exception`` into a notice body;
    * the TUI's ``_mcp_logout`` wraps both verbs in one ``except Exception``
      that becomes a system notice.

    The deletion goes through the REAL store (``_resolve_store(None)``), not
    the session manager's possibly-injected one: logout must remove the
    persisted row every future process will read, which is the shared
    ``auth.db`` regardless of what one session was handed.
    """
    from local_operator.mcp.config import load_all_mcp_configs

    configs, _sources = load_all_mcp_configs(cwd)
    cfg = configs.get(name)
    if cfg is None:
        return f"MCP server {name!r} is not configured"
    # Strict, like the picker: logging out is only meaningful for a server we
    # actually hold — or have observed the need for — a grant on. A stored
    # grant satisfies this on its own, which is the case that matters here.
    if not server_is_oauth_capable(cfg, store):
        return f"MCP server {name!r} does not use OAuth login"
    # Only remote configs carry ``url``; a stdio config reaching here would
    # have already failed the OAuth check above, so the getattr is a type
    # narrowing rather than a guess.
    url = getattr(cfg, "url", "")
    storage = McpTokenStorage(url, store)
    # Read the durable evidence BEFORE destroying it — see the transfer below.
    # Derived from THIS storage rather than via ``server_has_stored_grant``,
    # which would open a second ``AuthStore`` (and a second sqlite connection)
    # for a row we are about to open one for anyway.
    #
    # An unreadable store makes this False, so the transfer is skipped in
    # exactly the case where the evidence is most likely to be lost for good.
    # That is the deliberate direction and not an oversight: recording a
    # challenge we could not substantiate would write a fact we never observed
    # into an observation-only ledger, and the two reads here hit the same
    # store microseconds apart, so a read that fails while the delete below
    # succeeds is a very narrow window. Silence is the conservative error.
    had_stored_grant = payload_carries_grant(storage._read())
    if not storage.clear():
        return f"no stored credential for MCP server {name!r} — nothing to log out of"
    if had_stored_grant:
        # EVIDENCE TRANSFER, not a guess — for the three kinds of evidence and
        # why a url-only Codex import (issue #367) has only this one, see
        # :func:`server_is_oauth_capable`. The delete above is what erases it.
        #
        # That erasure is what broke ``/mcp reauth`` on those servers. Reauth
        # is a delete followed by a reconnect, and the reconnect re-asks
        # ``server_is_oauth_capable`` (via ``_build_oauth_auth``): with the row
        # gone and the ledger cold, it answered False, attached no OAuth
        # provider, and the connect went out unauthenticated and took a 401.
        # The gate that authorised the reauth had already short-circuited on
        # the very row being deleted, so nothing re-established the fact. It
        # was intermittent only because the ledger is per-process: a session
        # that had already watched this server 401 was warm and worked.
        #
        # Holding a token for ``url`` is STRONGER proof than the discovery
        # probe that normally populates this ledger — an authorization server
        # did not merely advertise itself, it issued us a grant — so recording
        # it as an observed challenge asserts only what we just read. The
        # record is deliberately made HERE, at the single point that destroys
        # the row, so no caller can delete a credential without preserving
        # what it proved (``/mcp reauth``, the CLI's ``mcp reauth``, and the
        # desktop grant runner all funnel through this function).
        #
        # Scoped to ``had_stored_grant`` on purpose: a server that qualified
        # only through a declared ``auth.type: oauth`` block keeps qualifying
        # without the ledger, and claiming a discovery result we never ran
        # would put an unverified fact in a ledger whose entries are supposed
        # to be observations.
        record_oauth_challenge(url, oauth_available=True)
    return None


def clear_for_reauth(
    name: str,
    cwd: str | os.PathLike[str],
    store: StructuralAuthStore | None = None,
    removed: list[str] | None = None,
) -> str | None:
    """Remove ``name``'s credential for a REAUTH. ``None`` when the login may
    proceed, an error string when it must not.

    ``removed`` is an out-parameter appended to only when a row was genuinely
    deleted, mirroring ``run_grant``'s ``forgotten``. It exists because this
    function now returns ``None`` for TWO outcomes — a real deletion and a
    no-op on a server holding nothing — and a caller that warns "your
    credential is gone" after a cancelled grant must not say so for the second.

    Reauth's contract is "end up authenticated having genuinely re-granted",
    which needs a weaker precondition than logout's: logout must actually
    delete something, while reauth only needs to KNOW that nothing is left for
    the coming grant to reuse. A no-op delete satisfies that; a failed one does
    not. :func:`mcp_logout_server` reports both as an error string, so a caller
    branching on ``error is not None`` refuses the first case (the bug this PR
    fixes) and a caller branching on nothing at all accepts the second (a
    successful-looking reauth over a live credential).

    This function is the ONE place that distinction is made, so the CLI's
    ``mcp reauth`` and the TUI's ``/mcp reauth`` cannot answer it differently —
    two gates disagreeing about one question is the defect this PR exists to
    remove, and shipping it in a new place would only move it.

    The decision is structural at every step, never a string match on
    :func:`mcp_logout_server`'s human-readable message: that message is prose
    for a user, and reading control flow — security-relevant control flow — out
    of it would break silently the first time somebody rewords it.

    Three refusals survive, and each is re-made here rather than inherited:

    * an unknown name (``cfg is None``) is a typo, which must never turn into
      a browser tab;
    * a statically ineligible server (stdio, or a declared non-OAuth
      ``auth.type``) can never take a grant — the F3 protection;
    * a row that is STILL THERE after everything below has tried to remove it,
      because the next login would reuse it.

    The last case needs one extra step rather than only a check. A
    ``client_info``-only row is not a grant (:func:`payload_carries_grant`), so
    on a cold ledger it does not make the server ``server_is_oauth_capable``
    and :func:`mcp_logout_server` declines to touch it — yet it is exactly what
    short-circuits DCR and denies the user the fresh registration they ran
    reauth for. Reauth therefore removes it directly here: "delete what would
    be reused" IS reauth's contract, where logout's stricter "only remove a
    server we demonstrably hold something on" correctly protects the picker.
    No evidence is lost by that directness — this path is reachable only when
    the capability test was False, which for a readable row means it carried no
    grant, so :func:`mcp_logout_server` would have had nothing to transfer.
    """
    from local_operator.mcp.config import load_all_mcp_configs

    try:
        error = mcp_logout_server(name, cwd, store)
    except McpCredentialDeleteError as exc:
        # The row was found and the delete failed, so it is still on disk.
        # Loud and terminal: this is the case that used to masquerade as
        # "nothing was stored" and let the grant reuse the old credential.
        return str(exc)
    if error is None:
        if removed is not None:
            removed.append(name)
        return None

    configs, _sources = load_all_mcp_configs(cwd)
    cfg = configs.get(name)
    if cfg is None or server_rejects_oauth(cfg):
        return error

    # Only remote configs carry ``url``; a stdio config was refused one line
    # above, so this is type narrowing rather than a guess.
    url = getattr(cfg, "url", "")
    stored = McpTokenStorage(url, store).has_stored_row()
    if stored is None:
        # Unreadable store. "Cannot rule out a surviving credential" is not
        # "there is none" — refusing costs the user a retry, while proceeding
        # costs them a reauth that silently did nothing.
        return (
            f"could not read the credential store for MCP server {name!r}, so it is "
            "unknown whether a fresh grant would reuse an existing credential"
        )
    if stored:
        storage = McpTokenStorage(url, store)
        try:
            deleted = storage.clear()
        except McpCredentialDeleteError as exc:
            return str(exc)
        if deleted and removed is not None:
            removed.append(name)
        # Re-read rather than trusting the return: the point of this gate is
        # the state of the store, not the outcome of one call, and a racing
        # writer between the two is the whole reason this refusal exists.
        if McpTokenStorage(url, store).has_stored_row() is not False:
            return (
                f"the stored credential for MCP server {name!r} is still in place after the "
                "removal, so a fresh grant would silently reuse it"
            )
    # Nothing is stored: the delete was a no-op and reauth's precondition is
    # already satisfied. This is the url-only Codex import the PR is about.
    return None


def mcp_logged_out_servers(store: StructuralAuthStore | None = None) -> set[str] | None:
    """Server URLs that still hold an ``mcp-oauth`` credential row, or
    ``None`` when the store could not be read.

    Read-only companion to :func:`mcp_logout_server` so the ``/mcp logout``
    picker can offer only servers that actually have something to remove
    (mirroring how ``/logout`` offers only providers holding a credential).
    ``None`` rather than the empty set on failure: an unreadable store is not
    the same answer as "no credentials anywhere", and the picker needs the
    difference to say so instead of rendering a bare empty list.
    """
    store = _resolve_store(store)
    if store is None:
        return None
    try:
        rows = store.list_credentials(MCP_OAUTH_PROVIDER)
    except Exception:
        logger.debug("MCP credential listing failed", exc_info=True)
        return None
    return {row.identity_key for row in rows if row.identity_key}


def parse_oauth_callback_input(raw: str) -> tuple[str, str | None, str | None]:
    """Parse the pasted callback input into ``(code, state, iss)`` (MCP-02).

    Accepts either the FULL redirect URL (``...?code=X&state=Y&iss=Z``) or a
    bare ``code state`` pair separated by whitespace. ``state`` (and ``iss``
    when present) MUST be handed back to the SDK: it validates ``state``
    against the value it generated (oauth2.py:421) and rejects the flow when
    the handler returns ``state=None``.
    """
    text = (raw or "").strip()
    if not text:
        raise RuntimeError("No authorization input provided")
    if "://" in text or text.startswith("http"):
        query = parse_qs(urlparse(text).query)
        code = (query.get("code") or [""])[0]
        state = (query.get("state") or [None])[0]
        iss = (query.get("iss") or [None])[0]
        if not code:
            raise RuntimeError(f"No authorization code found in redirect URL: {text!r}")
        return code, state, iss
    parts = text.split()
    if len(parts) == 1:
        raise RuntimeError("Bare input needs 'code state' (paste the full redirect URL instead)")
    code, state = parts[0], parts[1]
    iss = parts[2] if len(parts) > 2 else None
    return code, state, iss


#: How long the whole grant may sit waiting for the human: the browser round
#: trip and, where it is offered, the paste. A connect that reaches this path
#: on an unattended host must fail eventually, not park the connect task
#: forever.
PASTE_INPUT_TIMEOUT_S = 300.0

#: Idle bound on an INTERACTIVE grant: the longest a login waits for a browser
#: round trip that will never complete. The usual reason nothing arrives is
#: that the tab was closed or the consent screen abandoned — indistinguishable
#: from a slow human at the protocol level, so the flow has to give up on a
#: clock and say so. Sized to match the 10-minute budget both login callers
#: already allow the whole connect (``/mcp login`` and ``local-operator mcp
#: login``), so the grant now ends with an explicit "cancelled" receipt inside
#: that window instead of outliving it as a silent "logging in…" line.
INTERACTIVE_GRANT_TIMEOUT_S = 600.0

#: Hosts a redirect URI can name that THIS process is able to answer.
#:
#: A redirect URI may legitimately point anywhere; only a loopback address is
#: something we can bind. Anything else — a hosted callback, a tunnel — has to
#: fall through to the paste path, because listening would not intercept it.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

#: Bound on the request head we will read from the browser before giving up.
#: A callback is a GET with a short query string; anything larger is not the
#: browser we asked for, and an unbounded read on a public-ish port is a
#: memory-exhaustion invitation.
_MAX_REQUEST_HEAD_BYTES = 16 * 1024
_MAX_REQUEST_HEADERS = 64

#: How long one connection may take to send its request head.
#: A browser sends it in one packet; anything slower is a probe holding a
#: handler open, and a held handler is what makes ``wait_closed()`` hang.
_REQUEST_READ_TIMEOUT_S = 10.0

#: How long teardown may wait for in-flight handlers before abandoning them.
#: The authorization code is already in hand at that point; a lingering socket
#: is not worth stalling the connect for.
_SERVER_CLOSE_TIMEOUT_S = 1.0


#: Flows whose grant the human abandoned (idle guard fired), keyed by the
#: flow object with the abandonment time as value. This is the side channel
#: that survives the transport: ``callback_handler`` raises a raw
#: ``CancelledError`` for an abandoned grant because the SDK's ``post_writer``
#: eats ordinary exceptions, and the manager consults this registry to tell
#: "the grant died of neglect" apart from "the login task was cancelled".
#: Entries are pruned on every write; a flow object whose grant never
#: abandoned never appears here, and one that did is dropped from the map
#: when its entry is consumed or when it ages past the prune horizon.
#: How long an abandonment record may sit unread. The manager consumes it
#: within seconds of the raise; the horizon only bounds a leak for flows
#: whose connect never got as far as consulting the registry.
_ABANDONED_GRANT_TTL_S = 120.0


class AbandonedGrantLedger:
    """Flows whose grant the human abandoned (idle guard fired).

    This is the side channel that survives the transport: ``callback_handler``
    raises a raw ``CancelledError`` for an abandoned grant because the SDK's
    ``post_writer`` eats ordinary exceptions, and the manager consults the
    ledger to tell "the grant died of neglect" apart from "the login task
    was cancelled". Records are consumed by the manager (``pop``) or age out
    on the next write; keys are weak so a flow nobody consults cannot be kept
    alive by its own record.
    """

    def __init__(self) -> None:
        self._records: weakref.WeakKeyDictionary[LoopbackAuthFlow, float] = (
            weakref.WeakKeyDictionary()
        )

    def record(self, flow: LoopbackAuthFlow) -> None:
        now = time.monotonic()
        for old, at in list(self._records.items()):
            if now - at > _ABANDONED_GRANT_TTL_S:
                self._records.pop(old, None)
        self._records[flow] = now

    def pop(self, flow: LoopbackAuthFlow) -> bool:
        """Consume one flow's abandonment record; ``True`` when one was there."""
        return self._records.pop(flow, None) is not None


ABANDONED_GRANTS = AbandonedGrantLedger()

#: How long a refusal-to-refresh record may sit unread. The manager consumes it
#: within microseconds of the raise (it is popped in the very same
#: ``_connect_server`` that armed it), so the horizon only bounds a LEAK for a
#: refusal whose CancelledError was swallowed somewhere before classification —
#: and a leaked record would otherwise be attributed to the next, unrelated
#: cancellation of that server and turn a teardown into a retry.
_REFRESH_CONTENTION_TTL_S = 5.0


class RefreshContentionLedger:
    """Servers whose coordinator refused to spend a refresh token, and WHY.

    The side channel that survives the transport, and it exists for exactly the
    reason :class:`AbandonedGrantLedger` does: an ordinary exception raised out
    of ``async_auth_flow`` is NOT delivered to ``_connect_server``. The MCP
    streamable-HTTP transport runs the request inside anyio cancel scopes, so
    anything raised out of the auth flow cancels that scope and reaches the
    caller as a bare ``CancelledError('Cancelled via cancel scope …')`` with no
    trace of the original error — verified for this exact raise, and for a plain
    ``RuntimeError`` raised from the same place, so it is a transport property
    rather than anything about :class:`McpRefreshContendedError`.

    The manager consults this ledger to tell "we refused to refresh without
    exclusivity" apart from "this connect was disposed", because the two need
    opposite treatment: the first is contention and must be retried with
    backoff, the second must never be converted into a retry. It also carries the
    REASON, because the alternative is one string that is untrue on two of the
    three paths (see :class:`McpRefreshContendedError`) and one that promises a
    fresh sign-in without saying why.

    Keyed by server URL. Each record is SINGLE-USE (``pop`` semantics: one
    refusal re-voices at most one cancellation, never two), but a server may hold
    SEVERAL live records at once — two concurrent connects for the same URL can
    both refuse, and a single slot let the second one's refusal vanish, which
    reaches ``_reconnect`` as a bare ``CancelledError``, is not an ``Exception``,
    and therefore kills the reconnect task silently instead of retrying it.
    Records also age out, so a record whose cancellation never reached the
    manager cannot be attributed to an unrelated cancellation later.
    """

    def __init__(self) -> None:
        #: url -> oldest-first ``(monotonic armed-at, refusal reason)``.
        self._records: dict[str, list[tuple[float, str]]] = {}

    def record(self, server_url: str, reason: str = REFRESH_REFUSAL_LOCK) -> None:
        """Append one server's record, pruning anything past the horizon."""
        now = time.monotonic()
        for old_url, entries in list(self._records.items()):
            kept = [entry for entry in entries if now - entry[0] <= _REFRESH_CONTENTION_TTL_S]
            if kept:
                self._records[old_url] = kept
            else:
                self._records.pop(old_url, None)
        self._records.setdefault(server_url, []).append((now, reason))

    def pop(self, server_url: str) -> str | None:
        """Consume one server's OLDEST record; its reason when FRESH, else ``None``.

        Stale records are dropped rather than returned: a record older than the
        horizon belongs to a cancellation that was swallowed somewhere else, and
        believing it would turn an unrelated teardown into a retry. Consuming
        one record leaves any later ones in place, which is what lets a second
        concurrent refusal for the same server still be re-voiced.
        """
        now = time.monotonic()
        entries = [
            entry
            for entry in self._records.get(server_url, [])
            if now - entry[0] <= _REFRESH_CONTENTION_TTL_S
        ]
        if not entries:
            self._records.pop(server_url, None)
            return None
        _, reason = entries.pop(0)
        if entries:
            self._records[server_url] = entries
        else:
            self._records.pop(server_url, None)
        return reason

    def clear(self) -> None:
        """Drop every record. Used by test isolation; no production caller.

        Nothing in the running system wants to forget a live refusal — the
        manager consumes records as it classifies, and stale ones age out — but
        a record is process-global state, and a test that armed one must not be
        able to change what the NEXT test observes.
        """
        self._records.clear()


REFRESH_CONTENTION = RefreshContentionLedger()


class LoopbackAuthFlow:
    """The redirect/callback pair for one authorization, over a real listener.

    The SDK drives an authorization in two steps: it hands us the URL to open
    (:meth:`redirect_handler`), then blocks on us to produce the code the
    provider redirected back with (:meth:`callback_handler`). We advertise
    ``http://127.0.0.1:<port>/callback`` as the redirect URI, so the ONLY way
    that promise is kept is by listening on it — without a listener the user
    signs in, the provider redirects, and the browser lands on
    ``ERR_CONNECTION_REFUSED`` with the code stranded in the address bar.

    The listener is opened in :meth:`redirect_handler`, BEFORE the browser is
    launched, because the provider can redirect the instant the user's session
    is already authorized — binding afterwards is a race the fast path loses.

    Paste is a strict FALLBACK, never a race: it is offered only when there is
    no listener to wait on. A thread parked in ``input()`` cannot be cancelled,
    so racing it would leave a reader on the tty and a thread that
    ``asyncio.run`` joins at shutdown — the browser path would succeed and the
    process would hang anyway. Paste is additionally gated on the terminal
    being ours: under the TUI it belongs to Textual's input driver, and a
    second reader on the same file descriptor does not queue behind it — the
    two split the user's keystrokes, which reads as an app randomly ignoring
    what is typed. :func:`~local_operator.logger.console_is_silenced` is the
    signal for that, and it also decides whether our progress notices go to
    stderr or to the log file.
    """

    def __init__(
        self,
        redirect_uri: str,
        server_url: str | None = None,
        *,
        interactive: bool = True,
    ) -> None:
        parsed = urlparse(redirect_uri)
        self.redirect_uri = redirect_uri
        #: Named on the callback page. Someone with several MCP servers
        #: configured has no other way to tell which tab belongs to which
        #: authorization, and "Authorized" without a subject is a page that
        #: could be about anything.
        self.server_url = server_url
        #: Whether this flow may open a browser. Ordinary session startup and
        #: auto-reconnects pass ``False``: when the stored grant cannot be
        #: refreshed they must fail with :class:`McpAuthRequiredError` instead
        #: of popping a login tab the user never asked for. Only an explicit
        #: ``/mcp login`` / ``local-operator mcp login`` runs interactive.
        self.interactive = interactive
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._path = parsed.path or "/"
        self._servable = parsed.scheme == "http" and self._host in LOOPBACK_HOSTS
        self._server: asyncio.AbstractServer | None = None
        self._result: asyncio.Future[tuple[str, str | None, str | None]] | None = None
        #: Why the bind failed, when it did. "Could not listen" and "could not
        #: have listened" need different advice, so the two are kept apart.
        self._bind_error: str | None = None
        self.notify_authorization = True

    # --- notices ---------------------------------------------------------

    def _notify(self, *lines: str) -> None:
        """Tell the user what is happening, without painting over a frame."""
        from local_operator.logger import console_is_silenced

        if console_is_silenced():
            for line in lines:
                logger.info("%s", line.strip())
            return
        for line in lines:
            print(line, file=sys.stderr)

    def _paste_allowed(self) -> bool:
        """Whether stdin is ours to read (see the class docstring)."""
        from local_operator.logger import console_is_silenced

        return sys.stdin.isatty() and not console_is_silenced()

    # --- SDK handlers ----------------------------------------------------

    async def redirect_handler(self, authorization_url: str) -> None:
        """Start listening, then send the user to the authorization URL.

        The URL is hard-wrapped in brackets so trailing OAuth params can never
        be silently lost on copy (a real production paste bug).

        Non-interactive flows RAISE here instead of opening a browser: the SDK
        only reaches this handler once the stored grant could not be refreshed,
        and a background connect must surface that as an actionable failure
        ("run /mcp login <name>"), never as a login tab popping up over the
        user's work. The exception propagates out of the connect cleanly — the
        SDK re-raises whatever the handler raises.
        """
        if not self.interactive:
            raise McpAuthRequiredError(self.server_url or self.redirect_uri)
        # Validate before the listener, launcher, notification, and observer.
        # The observer is a second publication path, so checking only
        # webbrowser.open would leave the discovered URL exposed there.
        authorization_url = validate_authorization_url(authorization_url)
        await self._start_server()
        lines = [
            "\nMCP OAuth authorization required. Open this URL in a browser:",
            f"  <{authorization_url}>",
        ]
        # The validated entry point, never the generic helper: the policy then
        # travels with the launcher instead of depending on the check above.
        opened = await open_authorization_url_quietly(authorization_url)
        if opened:
            lines.append("(opened in your default browser)")
        observer = AUTHORIZATION_OBSERVER.get()
        if observer is not None:
            try:
                observer(authorization_url, opened)
            except Exception:  # noqa: BLE001 — an observer must never break a grant
                logger.debug("MCP authorization observer raised", exc_info=True)
        if self._server is not None:
            lines.append(f"Waiting for the redirect to {self.redirect_uri} …")
        if self.notify_authorization:
            self._notify(*lines)

    async def callback_handler(self) -> AuthorizationCodeResult:
        """Wait for the provider's redirect (or a pasted URL) and return the code.

        The transport cannot be trusted to deliver an exception raised here:
        the SDK's ``post_writer`` swallows ordinary auth-flow exceptions, so
        an ABANDONED grant (idle guard fired — the browser went away) is
        recorded in :data:`ABANDONED_GRANTS` and then raised as a RAW
        ``CancelledError``, the one exception shape that unwinds the
        transport's anyio task group intact. The manager recognises the
        pairing and re-voices it as :class:`McpLoginCancelledError`; raising
        the named error here directly would leave it stranded in a log line
        while the connect surfaced an unlabelled cancellation.
        """
        from mcp.shared.auth import AuthorizationCodeResult

        try:
            code, state, iss = await self._await_authorization()
        except AbandonedGrantError:
            ABANDONED_GRANTS.record(self)
            raise asyncio.CancelledError() from None
        finally:
            await self._stop_server()
        return AuthorizationCodeResult(code=code, state=state, iss=iss)

    async def _await_authorization(self) -> tuple[str, str | None, str | None]:
        if self._result is None:
            # No listener: paste is the only route left, and reading stdin is
            # safe precisely because nothing else is going to.
            return await self._await_pasted()
        try:
            # The inner clock is the 300 s redirect bound with its
            # port-forwarding advice for the genuinely slow case; the outer
            # coroutine adds the interactive idle guard AROUND it. They stay
            # separate because ``wait_for`` makes a timeout indistinguishable
            # from an outer one once nested — each clock must convert its own
            # expiry before the next layer can see it.
            # Captured once: a closure read of ``self._result`` types as
            # optional (``_stop_server`` resets it), and it cannot change
            # underneath the wait anyway — only ``_stop_server`` clears it,
            # and that runs after the wait resolves.
            result = self._result

            async def _within_idle_guard() -> tuple[str, str | None, str | None]:
                try:
                    return await asyncio.wait_for(result, timeout=PASTE_INPUT_TIMEOUT_S)
                except asyncio.TimeoutError as exc:
                    raise RuntimeError(
                        f"Timed out after {PASTE_INPUT_TIMEOUT_S:.0f}s waiting for the "
                        f"OAuth redirect to {self.redirect_uri}. If you authorized in a "
                        "browser on another machine it cannot reach this port — "
                        f"forward it (ssh -L {self._port}:127.0.0.1:{self._port} …) "
                        "and try again."
                    ) from exc

            return await asyncio.wait_for(_within_idle_guard(), timeout=INTERACTIVE_GRANT_TIMEOUT_S)
        except asyncio.CancelledError:
            # The login task itself was cancelled (an exclusive re-login, the
            # TUI's stop-ladder, Ctrl+C at the CLI). The underlying result
            # future is cancelled by the wait_for on the way out, and
            # ``callback_handler``'s ``finally`` stops the listener — but only
            # if we CO-OPERATE: shielding the teardown lets one stop-ladder
            # escalation turn a cancelled login into a wedged listener holding
            # the redirect port into the next grant.
            # The interrupt that arrives while we are still WAITING for the
            # redirect is unambiguous: the browser never answered, so this is
            # the task being cancelled, never the abandonment channel (that
            # one only fires from the idle-guard arm). Report it directly.
            with contextlib.suppress(Exception):
                await asyncio.shield(self._stop_server())
            raise McpLoginCancelledError("interrupted before the browser completed it") from None
        except asyncio.TimeoutError as exc:
            # The idle guard, not the redirect clock: nothing arrived for the
            # whole interactive budget, which in practice means the browser
            # went away — tab closed, consent abandoned.
            raise AbandonedGrantError(
                f"no redirect arrived within {INTERACTIVE_GRANT_TIMEOUT_S / 60:.0f} "
                "minutes — the login was probably cancelled (browser tab closed, "
                "or the authorization left unfinished)"
            ) from exc

    async def _await_pasted(self) -> tuple[str, str | None, str | None]:
        """Read the redirect URL from stdin. NEVER raced against the listener.

        A thread parked in ``input()`` cannot be cancelled: ``asyncio.to_thread``
        hands the call to the default executor, whose future refuses
        cancellation once running, and the thread then sits on stdin until a
        newline that — on the happy path, where the browser finished the grant —
        never comes. Two things break as a result: ``asyncio.run`` never returns
        (``Runner.close`` joins the default executor), so ``local-operator mcp
        login`` hangs AFTER succeeding; and the parked reader is a second
        consumer on the tty, which is the same keystroke-splitting bug this
        class exists to avoid, moved outside the TUI.

        So paste is a genuine FALLBACK, reached only when there is no listener
        to wait on, and the thread it starts is one the flow is committed to.
        """
        if not self._paste_allowed():
            raise RuntimeError(f"MCP OAuth cannot complete here: {self._no_route_reason()}")
        prompt = "Paste the full redirect URL (or 'code state' separated by a space): "
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(lambda: input(prompt).strip()),
                timeout=PASTE_INPUT_TIMEOUT_S,
            )
        except asyncio.CancelledError:
            # Same receipt as the listener path: an interrupted CLI login must
            # not surface as a bare "MCP login failed for 'x':" with no reason.
            # The to_thread reader itself cannot be cancelled (that is why
            # paste is never raced), so no teardown is owed here.
            raise McpLoginCancelledError("interrupted before the redirect URL was pasted") from None
        except asyncio.TimeoutError as exc:
            # TRANSLATE IT. Since 3.11 `asyncio.TimeoutError` IS `TimeoutError`
            # and `str(TimeoutError())` is the empty string, so letting it
            # propagate makes the CLI print "MCP login failed for 'x': " with no
            # reason at all — on exactly the paths (unservable redirect URI, a
            # bind lost to a squatter) that `_no_route_reason` exists to explain.
            raise RuntimeError(
                f"Timed out after {PASTE_INPUT_TIMEOUT_S:.0f}s waiting for the pasted "
                f"redirect URL. Reading from stdin because {self._no_listener_reason()}."
            ) from exc
        return parse_oauth_callback_input(raw)

    def _no_listener_reason(self) -> str:
        """Why the browser redirect is not being captured, in the user's terms.

        A bind failure and an unservable redirect URI are different problems
        with different fixes, and conflating them sends someone to audit their
        OAuth configuration when the real answer is that a dev server is
        squatting the port. Phrased as a clause so both callers — "no route at
        all" and "falling back to a paste" — can finish the sentence their own
        way.
        """
        if self._bind_error is not None:
            return (
                f"nothing could listen on {self.redirect_uri} ({self._bind_error}) "
                "— free that port, or set a different `oauth.callback_port` for "
                "this server"
            )
        if not self._servable:
            return (
                f"the redirect URI {self.redirect_uri} is not a loopback address "
                "this process can serve"
            )
        return "the callback listener is not running"

    def _no_route_reason(self) -> str:
        """Why NEITHER route is available: no listener, and no stdin either.

        The listener clause is ended with a full stop rather than spliced in on
        a comma: the bind branch carries an em-dash aside, and coordinating
        "and stdin is not available" onto it reads as a third item in that
        clause's remedy list rather than as a second problem.
        """
        return (
            f"{self._no_listener_reason()}. Stdin is not available for a paste "
            "either. Run `local-operator mcp login <server>` from a terminal, "
            "or configure the server with a token."
        )

    # --- the listener ----------------------------------------------------

    async def _start_server(self) -> None:
        """Bind the redirect URI, or leave ``_server`` None and record why."""
        if self._server is not None or not self._servable:
            return
        loop = asyncio.get_running_loop()
        self._result = loop.create_future()
        try:
            self._server = await asyncio.start_server(self._serve, self._host, self._port)
        except OSError as exc:
            # Almost always "address already in use": another local-operator, or
            # a dev server squatting the port. Not fatal — the paste path still
            # completes the grant — but the user has to be told, because from
            # the browser's side this looks like the login simply not working.
            self._result = None
            self._bind_error = str(exc)
            self._notify(
                f"Could not listen on {self.redirect_uri} ({exc}); "
                "the browser redirect will not be captured automatically."
            )

    async def _stop_server(self) -> None:
        server, self._server = self._server, None
        self._result = None
        if server is None:
            return
        server.close()
        # BOUNDED. Since 3.12.1 ``wait_closed()`` also waits for every accepted
        # connection's handler to finish, so one peer that opened a socket and
        # sent nothing — a browser preconnect, a security scanner — would park
        # this forever. It runs in ``callback_handler``'s ``finally``, so an
        # unbounded wait here would swallow the authorization we already have
        # and turn every timeout into a hang.
        with contextlib.suppress(Exception):
            await asyncio.wait_for(server.wait_closed(), timeout=_SERVER_CLOSE_TIMEOUT_S)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Answer one browser request; resolve the flow when it is the callback."""
        try:
            target = await self._read_request_target(reader)
            if target is None:
                writer.write(
                    callback_response(
                        "Bad request",
                        "That was not a request this page knows how to answer.",
                        closable=False,
                        status="400 Bad Request",
                    )
                )
                return
            parsed = urlparse(target)
            if parsed.path != self._path:
                # Browsers ask for /favicon.ico off their own bat; answering a
                # real 404 rather than resolving the flow keeps those from
                # being mistaken for the redirect.
                writer.write(
                    callback_response(
                        "Nothing here",
                        "This address only answers the authorization redirect.",
                        closable=False,
                        status="404 Not Found",
                    )
                )
                return
            query = parse_qs(parsed.query)
            error = (query.get("error") or [""])[0]
            if error:
                # The provider's own words go in their own labelled trough, not
                # spliced into a sentence spoken in our voice. `error_description`
                # is arbitrary text from a query string rendered inside a card
                # carrying our mark; escaping stops it being an injection, but
                # only a visible seam stops a hostile provider borrowing our
                # voice. It is also where a bare `access_denied` reads correctly
                # rather than being presented as English.
                # Stripped BEFORE the `or`, so a whitespace-only description
                # falls back to the code instead of satisfying the truthiness
                # test and blanking it. `?error=access_denied&error_description=
                # %20%20%20` otherwise raises "OAuth authorization failed:    ",
                # dropping the one word that says what went wrong.
                detail = (query.get("error_description") or [""])[0].strip() or error
                writer.write(
                    callback_response(
                        "Authorization failed",
                        "The provider did not grant this authorization, so nothing "
                        "was connected. You can start the connection again from "
                        "Local Operator.",
                        tone="danger",
                        server=self.server_url,
                        provider_message=detail,
                    )
                )
                self._settle_error(RuntimeError(f"OAuth authorization failed: {detail}"))
                return
            code = (query.get("code") or [""])[0]
            if not code:
                writer.write(
                    callback_response(
                        "No authorization code",
                        "The redirect arrived without an authorization code, so "
                        "there is nothing to hand back. You can start the "
                        "connection again from Local Operator.",
                        tone="danger",
                        server=self.server_url,
                    )
                )
                # SETTLE, do not just report. Without this the page says the tab
                # can be closed while the flow sits waiting out its full timeout
                # on a redirect that can never carry a code — the one call site
                # that made `closable` a lie.
                self._settle_error(RuntimeError("OAuth redirect carried no authorization code"))
                return
            writer.write(
                callback_response(
                    "Authorized",
                    "Local Operator has the authorization code and is finishing the connection.",
                    tone="success",
                    server=self.server_url,
                )
            )
            self._settle(
                code,
                (query.get("state") or [None])[0],
                (query.get("iss") or [None])[0],
            )
        except Exception:  # noqa: BLE001 — one bad request must not kill the flow
            logger.debug("MCP OAuth callback request failed", exc_info=True)
        finally:
            # The last unbounded awaits in a handler whose every other wait is
            # explicit. A peer that sends a valid GET and then stops reading
            # blocks `drain()` for as long as it likes, holding a task and an fd
            # for the life of the PROCESS — which under the TUI is the whole
            # session, not the flow. Today the page fits in a default send
            # buffer on macOS, but that is an accident of one platform's
            # defaults and a page size capped three functions away.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.drain(), timeout=_SERVER_CLOSE_TIMEOUT_S)
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=_SERVER_CLOSE_TIMEOUT_S)

    async def _read_request_target(self, reader: asyncio.StreamReader) -> str | None:
        """The request target of a GET, with the head read and discarded.

        Bounded in BOTH directions — bytes and time. A peer that connects and
        says nothing must not hold a handler open (see :meth:`_stop_server`),
        and a peer that talks forever must not be allowed to.
        """
        try:
            return await asyncio.wait_for(self._read_head(reader), timeout=_REQUEST_READ_TIMEOUT_S)
        except asyncio.TimeoutError:
            return None

    @staticmethod
    async def _read_head(reader: asyncio.StreamReader) -> str | None:
        line = await reader.readline()
        budget = _MAX_REQUEST_HEAD_BYTES - len(line)
        if not line or budget < 0:
            return None
        parts = line.decode("latin-1").split()
        if len(parts) < 2 or parts[0].upper() != "GET":
            return None
        # Drain the headers so the browser sees a well-formed exchange rather
        # than a reset mid-request (which some render as a failed navigation).
        # The byte budget spans the WHOLE head: bounding each `readline` alone
        # leaves 64 headers x StreamReader's own 64 KiB limit, which is 4 MB.
        for _ in range(_MAX_REQUEST_HEADERS):
            header = await reader.readline()
            if header in (b"\r\n", b"\n", b""):
                break
            budget -= len(header)
            if budget < 0:
                return None
        return parts[1]

    def _settle(self, code: str, state: str | None, iss: str | None) -> None:
        if self._result is not None and not self._result.done():
            self._result.set_result((code, state, iss))

    def _settle_error(self, exc: Exception) -> None:
        if self._result is not None and not self._result.done():
            self._result.set_exception(exc)


# --- proactive OAuth refresh -------------------------------------------------
#
# Why this block exists: the SDK only refreshes a token INSIDE its 401 handler,
# and it derives the token endpoint from ``oauth_metadata`` — which a fresh
# process has not discovered yet, so the refresh falls back to
# ``urljoin(server_base, "/token")``. For providers whose token endpoint lives
# elsewhere (Datadog: ``https://us3.datadoghq.com/api/v2/oauth2/token``) that
# guess 404s, the refresh fails, and the SDK escalates to a FULL browser grant
# — the login tab popping up on every startup even though a valid refresh token
# sat in auth.db. The fix is to discover the real endpoints and spend the
# refresh token ourselves BEFORE the provider is built, race-free across the
# several sessions that start together.


@dataclass
class DiscoveredOAuthEndpoints:
    """What PRM/ASM discovery learned about one server's OAuth setup.

    ``oauth_metadata`` carries the real ``token_endpoint`` the refresh must
    target. ``protected_resource_metadata`` (when the server publishes it) is
    what makes the refresh include the RFC 8707 ``resource`` parameter, which
    some providers (Datadog) require. Both are also handed to the provider so a
    later in-flow refresh — e.g. a token that dies mid-session — targets the
    same endpoints instead of re-deriving the wrong guess.
    """

    oauth_metadata: "OAuthMetadata"
    protected_resource_metadata: "ProtectedResourceMetadata | None" = None
    auth_server_url: str | None = None
    #: OPT-IN capability: the authorization server we discovered advertises
    #: support for the per-attempt non-consumption assertion
    #: (:data:`ROTATION_ASSERTION_HEADER` plus the
    #: :data:`ROTATION_ATTEMPT_HEADER` echo).
    #:
    #: It defaults to False so every construction site that does not explicitly
    #: prove the capability — including :func:`_fallback_endpoints_for` and any
    #: server whose metadata could not be parsed — is fail-closed: without the
    #: opt-in, an assertion header from that endpoint is IGNORED and the send
    #: marker stays armed.
    #:
    #: Why a capability and not just the header: the nonce and URL checks bind a
    #: RESPONSE to an attempt, but they cannot establish that the endpoint is an
    #: issuer that honours this private contract at all. A third-party IdP, or a
    #: proxy in front of one, can emit the same header names and echo the nonce
    #: — deliberately or by accident. The opt-in is asserted by the issuer in
    #: the authorization-server metadata document this client discovers, and it
    #: is only accepted when that metadata answer carried NO redirect (discovery
    #: follows redirects, so without that check a cross-origin hop could supply
    #: the capability for an issuer that never published it). An unrelated
    #: issuer therefore never qualifies unless it publishes the same field at the
    #: URL the client asked. A hostile on-path intermediary is out of scope for
    #: this flag: TLS and issuer identity are the boundary there, and no header
    #: scheme can fix a compromised transport.
    rotation_assertion_supported: bool = False


@dataclass(frozen=True)
class _OAuthProbe:
    """What ONE uncached PRM/ASM probe learned, with its verdict kept apart.

    The distinction this type exists for: ``endpoints is None`` has two very
    different meanings, and only one of them may be remembered.

    * ``answered_negative=True`` — the server SPOKE and its answer is "there is
      no authorization-server metadata here": every RFC 8414 discovery URL it
      was asked about replied 4xx. That is a stable fact about the deployment
      for a short while, so it is cached and the next reconnect costs nothing.
    * ``endpoints is None`` and ``answered_negative=False`` — the probe FAILED
      (DNS, connect, TLS, timeout, a 5xx, a body that will not validate).
      Nothing was learned about the server, so nothing is cached and the next
      connect retries, exactly as every version before this cache did.
    """

    endpoints: DiscoveredOAuthEndpoints | None = None
    answered_negative: bool = False


#: How long an ANSWERED "no OAuth metadata here" is trusted, in seconds.
#:
#: A TTL rather than invalidation-on-config-change, deliberately. The
#: reconfiguration that actually matters — a server edited to a different URL —
#: already invalidates itself, because the URL is the cache key. What a config
#: edit cannot tell us is the other direction: the SAME url starting to publish
#: metadata (a deploy, a WAF rule lifted, a proxy fixed), which is not a config
#: change at all and has no hook to hang invalidation on. So the entry expires
#: on its own instead. 300 s is chosen against the cost of being wrong: a stale
#: negative only postpones a proactive refresh (which then degrades to the
#: SDK's pre-fix default for one connect) and one explicit login gate answers
#: from the cache — while the win is per-connect, and a cold prompt reaches
#: this once per connect attempt, so any TTL above a few seconds removes the
#: storm. Nothing about metadata publication moves faster than minutes.
OAUTH_DISCOVERY_NEGATIVE_TTL_S = 300.0

#: Hard cap on EACH discovery cache, in entries; the oldest insertion is evicted
#: when a new key arrives at the cap. Both caches are keyed by a server URL from
#: config, so the real population is the configured server count (the operator's
#: is 8) — but the key is a string a caller supplies, and a long-lived daemon
#: outlives many configs, so the bound is stated rather than assumed.
OAUTH_DISCOVERY_CACHE_MAX_ENTRIES = 64


async def discover_oauth_endpoints(
    server_url: str, *, force: bool = False, resource_metadata_url: str | None = None
) -> DiscoveredOAuthEndpoints | None:
    """Resolve a server's OAuth metadata via SEP-985 PRM then RFC 8414 ASM.

    Returns ``None`` when authorization-server metadata cannot be discovered;
    the caller then degrades to the SDK's own defaults (the pre-fix behavior)
    rather than failing the connect. Discovery is two unauthenticated GETs and
    only runs for OAuth servers, which are already the slow, deferred connects.

    Caching, and why a negative needed its own entry. Successful results were
    already cached per process. The ANSWERED NEGATIVE is now cached too, and
    that is the substantive half: ``_ensure_oauth_fresh`` reaches this once per
    CONNECT, and the connect path retries (backoff rungs, call-site retries,
    every session build in a fleet of children), so a server whose metadata
    discovery answers "I publish none" was re-probed on every attempt forever.
    Measured on the operator's real 8-server ``mcp.json``: 70 discovery calls
    during one cold prompt against 3 warm, ~184 ms cumulative CPU — for a
    question whose answer cannot change between two attempts milliseconds
    apart. The operator's own servers are mostly this case.

    A FAILED probe is still never cached. That is the distinction the cache
    turns on, and it is why :class:`_OAuthProbe` carries the verdict instead of
    both cases collapsing into ``None`` as they did: a transient failure must
    retry on the next connect, as it always has.

    ``force`` skips BOTH caches for one call. It exists for the explicit
    ``/mcp login`` gate (:func:`probe_oauth_capability`), where a human is
    deliberately asking the network a question: an answer a connect attempt
    recorded seconds earlier must not be silently substituted for it, and the
    cost is one round trip per deliberate login.

    Scope and bounds. Both caches are per PROCESS, keyed by server URL and
    capped at :data:`OAUTH_DISCOVERY_CACHE_MAX_ENTRIES` entries; the negative
    one additionally expires after :data:`OAUTH_DISCOVERY_NEGATIVE_TTL_S`
    (positives are stable metadata and stay for the process, as before). What
    that means per process shape: a long-lived ``lop serve`` pays one probe per
    non-OAuth server per TTL window for its whole life, however many sessions,
    reconnects and resumes run through it; a runtime child (each ``lop exec``,
    each subagent build) starts empty and pays ONE probe per server — the floor
    a process-local cache cannot go below. Sharing it across processes is
    deliberately not done: it would need a new on-disk artifact with its own
    staleness and isolation questions (see AGENTS.md on cache roots) to save
    the daemon's own children a round trip each.
    """
    if not force:
        cached = _DISCOVERED_ENDPOINTS_CACHE.get(server_url)
        if cached is not None:
            return cached
        if not resource_metadata_url and _oauth_discovery_negative_is_fresh(server_url):
            return None
    probe = (
        await _discover_oauth_endpoints_uncached(server_url, resource_metadata_url)
        if resource_metadata_url
        else await _discover_oauth_endpoints_uncached(server_url)
    )
    if probe.endpoints is not None:
        _remember_discovered_endpoints(server_url, probe.endpoints)
    elif probe.answered_negative:
        _remember_answered_negative(server_url)
    return probe.endpoints


#: Per-process cache of successful endpoint discoveries, keyed by server URL.
_DISCOVERED_ENDPOINTS_CACHE: dict[str, DiscoveredOAuthEndpoints] = {}

#: Per-process "this URL answered: no OAuth metadata here", mapping server URL
#: to the monotonic instant at which the answer stops being trusted.
_DISCOVERED_ENDPOINTS_NEGATIVE_CACHE: dict[str, float] = {}


def _oauth_discovery_now() -> float:
    """The clock the negative cache reads.

    Monotonic (a wall-clock step must not extend or collapse a TTL), and a named
    seam so a test can move time instead of sleeping — the TTL test drives this
    directly, which is the only way to assert an expiry deterministically on a
    host this loaded.
    """
    return time.monotonic()


def _evict_oldest_at_cap(cache: dict[Any, Any]) -> None:
    """Make room for one new key by dropping the oldest insertion.

    ``dict`` iteration is insertion-ordered, so ``next(iter(cache))`` is the
    entry that has been there longest. Re-inserting an EXISTING key keeps its
    position, so a hot URL is not pushed out by churn around it.
    """
    while len(cache) >= OAUTH_DISCOVERY_CACHE_MAX_ENTRIES:
        cache.pop(next(iter(cache)), None)


def _remember_discovered_endpoints(server_url: str, endpoints: DiscoveredOAuthEndpoints) -> None:
    if server_url not in _DISCOVERED_ENDPOINTS_CACHE:
        _evict_oldest_at_cap(_DISCOVERED_ENDPOINTS_CACHE)
    _DISCOVERED_ENDPOINTS_CACHE[server_url] = endpoints


def _remember_answered_negative(server_url: str) -> None:
    if server_url not in _DISCOVERED_ENDPOINTS_NEGATIVE_CACHE:
        _evict_oldest_at_cap(_DISCOVERED_ENDPOINTS_NEGATIVE_CACHE)
    _DISCOVERED_ENDPOINTS_NEGATIVE_CACHE[server_url] = (
        _oauth_discovery_now() + OAUTH_DISCOVERY_NEGATIVE_TTL_S
    )


def _oauth_discovery_negative_is_fresh(server_url: str) -> bool:
    """Whether a cached "no metadata" answer is still within its TTL."""
    deadline = _DISCOVERED_ENDPOINTS_NEGATIVE_CACHE.get(server_url)
    if deadline is None:
        return False
    if _oauth_discovery_now() >= deadline:
        # Expired: evict on read so a URL nobody asks about again does not keep
        # a slot, and so the next call re-probes (which is the whole point).
        _DISCOVERED_ENDPOINTS_NEGATIVE_CACHE.pop(server_url, None)
        return False
    return True


#: Statuses that mean "ask again", NOT "the answer is no". A 429 is the server
#: rate-limiting us and a 408 is its own timeout; both say nothing about whether
#: this deployment publishes metadata, so neither may be folded into the
#: "refused" count that a definitive negative is built from. Without this, a
#: PRM-429 followed by an honest ASM-404 cached an answered negative for the full
#: TTL — the same false-negative class as review R1-1, reached through a status
#: code rather than the transport. Reported as review R2-2.
#: ``425`` is in the set by the same argument and was added by review R3-2: RFC
#: 8470 defines it as "the server is unwilling to risk processing a replayed
#: request — try again later", which is a transient refusal to ANSWER rather than
#: an answer of "no".
_RETRYABLE_DISCOVERY_STATUSES = frozenset({408, 425, 429})


def _refuses_metadata(status_code: int) -> bool:
    """Does ``status_code`` say "no metadata HERE", as opposed to "ask again"?

    A 4xx means "not at this URL". That is this module's OWN rule, and it is NOT
    a mirror of the SDK — an earlier revision of this docstring claimed one, and
    review R3-3 showed the claim is false in a way that matters: the SDK's ASM
    bucket is ``300 <= status < 500`` and its PRM handler raises on anything
    other than 200 or 404, so following that "mirror" would move 3xx into
    ``refused`` and WEAKEN R1-1's fix. The rule stands on its own reasoning: only
    a status that says "there is no metadata at this URL" may count, and a 3xx we
    did not follow says nothing (it is handled as unusable above).

    The RETRYABLE members are carved out because they refuse to ANSWER rather
    than answering "no", and folding them into a definitive negative is what
    R2-2 found.
    """
    return 400 <= status_code < 500 and status_code not in _RETRYABLE_DISCOVERY_STATUSES


async def _discover_oauth_endpoints_uncached(
    server_url: str, resource_metadata_url: str | None = None
) -> _OAuthProbe:
    """The actual PRM/ASM fetch; :func:`discover_oauth_endpoints` caches it.

    Returns a :class:`_OAuthProbe`, not ``None``: a 4xx from every
    authorization-server-metadata candidate is the peer ANSWERING "nothing
    here" (cacheable), while a transport failure — and any status that is not a
    4xx, including a 5xx and a 200 whose body will not validate — is a FAILURE
    (never cached, retried next connect). Keeping the two apart is the point of
    this function's return type; collapsing them is what made one answered "no"
    cost a probe per reconnect.
    """
    import httpx
    from mcp.client.auth.utils import (
        build_oauth_authorization_server_metadata_discovery_urls,
        build_protected_resource_metadata_discovery_urls,
    )
    from mcp.shared.auth import OAuthMetadata, ProtectedResourceMetadata

    prm: ProtectedResourceMetadata | None = None
    auth_server_url: str | None = None
    #: A transport error while fetching PRM leaves the ASM candidate list
    #: possibly INCOMPLETE — the PRM document is what names a non-same-origin
    #: authorization server — so no ASM answer may then be called definitive.
    prm_unreachable = False
    #: The PRM leg ASKED its question and did not get an answer: a non-4xx,
    #: non-200 status (a 5xx, a 3xx we did not follow), or a 200 whose body will
    #: not validate. Distinct from ``prm_unreachable`` — that is "we could not
    #: ask", this is "the server declined to answer" — and tracked separately
    #: because it has to veto a definitive negative the same way ``asm_unusable``
    #: does. Without it, a 503 on PRM followed by an honest 404 on ASM read as
    #: "this deployment publishes no OAuth metadata" and was cached as an
    #: ANSWERED NEGATIVE for the whole TTL — the exact case the rule above calls
    #: a FAILURE ("a 5xx … is a FAILURE (never cached, retried next connect)").
    #: Reported as review R1-1.
    prm_unusable = False
    #: ASM candidates that answered 4xx ("not here") and ones that did not
    #: answer usably. A definitive negative needs at least one of the first and
    #: none of the second.
    asm_refused = 0
    asm_unusable = False
    timeout = httpx.Timeout(REFRESH_HTTP_TIMEOUT_S)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            for url in build_protected_resource_metadata_discovery_urls(
                resource_metadata_url, server_url
            ):
                try:
                    response = await client.get(url)
                except httpx.HTTPError:
                    prm_unreachable = True
                    continue
                # Mirror the ASM leg's split, for the same reason. A 4xx means
                # "not at this URL, try the next"; anything else non-200 means
                # the server declined to answer the metadata question, so the
                # probe is not definitive however the ASM leg goes on to answer.
                if _refuses_metadata(response.status_code):
                    continue
                if response.status_code != 200:
                    # Includes the RETRYABLE statuses: a 429 or 408 is the server
                    # declining to answer right now, so the probe is not
                    # definitive and the next connect must ask again.
                    prm_unusable = True
                    continue
                try:
                    prm = ProtectedResourceMetadata.model_validate_json(response.content)
                except Exception:  # noqa: BLE001 — malformed metadata: try the next URL
                    # A 200 this content type cannot be read out of is the same
                    # state as a 5xx: the question went unanswered.
                    prm_unusable = True
                    continue
                if prm.authorization_servers:
                    auth_server_url = str(prm.authorization_servers[0])
                break

            asm: OAuthMetadata | None = None
            # Bound before the loop: the populated return reads this, and a
            # capability must never be inferred from an assignment that did not
            # happen. The outer best-effort handler would catch an unbound read,
            # but it would then discard a probe whose metadata was valid.
            asm_assertion_opt_in = False
            for url in build_oauth_authorization_server_metadata_discovery_urls(
                auth_server_url, server_url
            ):
                try:
                    response = await client.get(url)
                except httpx.HTTPError:
                    asm_unusable = True
                    continue
                # Mirror the SDK's fallback semantics: a 4xx means "try the next
                # discovery URL"; anything else non-200 means "stop looking".
                if _refuses_metadata(response.status_code):
                    asm_refused += 1
                    continue
                if response.status_code != 200:
                    # "Stop looking" is not "there is nothing here": a 5xx (or a
                    # 3xx we did not follow) is the server declining to answer
                    # the metadata question, so this stays retryable.
                    asm_unusable = True
                    break
                try:
                    asm = OAuthMetadata.model_validate_json(response.content)
                except Exception:  # noqa: BLE001 — a body we cannot use is not an answer
                    asm = None
                    asm_unusable = True
                else:
                    # The opt-in capability is read from the RAW document rather
                    # than from the validated model: the SDK's ``OAuthMetadata``
                    # may drop unknown fields, and a capability that silently
                    # reads False because of a pydantic default would make this
                    # branch inert forever without anyone noticing. Parsing the
                    # bytes we already hold is the honest read; any failure to
                    # parse leaves it False, which fails closed.
                    #
                    # A REDIRECTED metadata answer does not establish the
                    # capability: this client follows redirects during
                    # discovery, so without this check a cross-origin hop could
                    # supply the opt-in for an issuer that never published it.
                    # No history ⇒ the document came from the URL we asked
                    # (review SEC-4: the previous comment claimed this property
                    # without enforcing it).
                    try:
                        _asm_doc = json.loads(response.content)
                    except (ValueError, TypeError):
                        _asm_doc = None
                    asm_assertion_opt_in = bool(
                        not getattr(response, "history", None)
                        and isinstance(_asm_doc, dict)
                        and _asm_doc.get(ROTATION_CAPABILITY_FIELD) is True
                    )
                break
            if asm is None:
                return _OAuthProbe(
                    endpoints=None,
                    # Both halves are required: an answer from the ASM phase,
                    # and no unanswered question anywhere in the probe.
                    answered_negative=(
                        asm_refused > 0
                        and not asm_unusable
                        and not prm_unreachable
                        and not prm_unusable
                    ),
                )
            return _OAuthProbe(
                endpoints=DiscoveredOAuthEndpoints(
                    oauth_metadata=asm,
                    protected_resource_metadata=prm,
                    auth_server_url=auth_server_url,
                    rotation_assertion_supported=asm_assertion_opt_in,
                )
            )
    except Exception:  # noqa: BLE001 — discovery is best-effort; degrade, don't fail
        logger.debug("OAuth metadata discovery failed for %s", server_url, exc_info=True)
        return _OAuthProbe()


def _try_lock_exclusive(fd: int) -> bool:
    """ONE non-blocking attempt at the exclusive lock. True when taken.

    Deliberately non-blocking on BOTH platforms. A blocking acquire parks a
    worker thread inside the kernel on a descriptor the calling coroutine may
    be about to close, and on macOS/BSD ``os.close()`` of a descriptor with a
    sibling thread parked in ``flock()`` blocks until that ``flock()`` returns —
    which, with the lock held by another process, is never. Called from the
    event-loop thread's ``finally`` that is exactly the whole TUI freezing:
    no repaint, no input. See :func:`_oauth_refresh_lock` for the full story.
    Retrying a non-blocking attempt is strictly weaker than blocking and is the
    only shape that stays cancellable, so do not "simplify" this back into
    ``fcntl.flock(fd, fcntl.LOCK_EX)``.

    Contention is the expected outcome and returns False; anything else is a
    real fault (EBADF, EINVAL, an unsupported filesystem) that retrying cannot
    fix, so it is raised for the caller to degrade on.
    """
    if os.name == "nt":  # pragma: no cover - platform specific
        import errno as _errno
        import msvcrt

        try:
            # ``msvcrt.locking`` locks a byte RANGE, so the file needs at least
            # one byte to lock — an empty lock file would fail with EINVAL
            # forever. Mirrors ``session_lease``'s handling of the same API.
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as lock_err:
            if lock_err.errno in (_errno.EDEADLOCK, _errno.EACCES, _errno.EAGAIN):
                return False
            raise
    else:
        import errno as _errno
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as lock_err:
            if lock_err.errno in (_errno.EAGAIN, _errno.EACCES, _errno.EWOULDBLOCK):
                return False
            raise


def _acquire_locked_fd(path: str, cancelled: threading.Event) -> int | None:
    """Open ``path`` and take the exclusive lock on it, or give up. Worker-side.

    Runs entirely on a worker thread and OWNS the descriptor for its whole life:
    it opens the fd, retries the non-blocking acquire until the deadline, and on
    any outcome other than success closes the fd ITSELF, in this same thread,
    after the last lock syscall has returned. That ownership rule is the fix for
    the deadlock — the event loop never closes a descriptor another thread might
    still be inside a lock call on, because by construction no such moment
    exists. Returns the locked fd on success (ownership passes to the caller,
    which must unlock and close it) or ``None`` on timeout/cancellation.

    ``cancelled`` is set by the coroutine when its await is cancelled, so an
    abandoned acquire abandons the retry loop within one ``_LOCK_RETRY_SLEEP_S``
    tick instead of holding a thread for the full bound.
    """
    deadline = time.monotonic() + LOCK_ACQUIRE_TIMEOUT_S
    fd = os.open(path, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    sleep_s = _LOCK_RETRY_SLEEP_S
    try:
        while True:
            if cancelled.is_set():
                break
            if _try_lock_exclusive(fd):
                if cancelled.is_set():
                    _unlock(fd)
                    break
                return fd
            if cancelled.is_set() or time.monotonic() >= deadline:
                break
            if cancelled.wait(sleep_s):
                break
            # Gentle geometric backoff: keeps pickup fast for the common
            # released-in-a-moment case, then stops burning wakeups once the
            # holder is evidently not finishing soon.
            sleep_s = min(sleep_s * 1.5, _LOCK_RETRY_SLEEP_MAX_S)
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


def _unlock(fd: int) -> None:
    if os.name == "nt":  # pragma: no cover - platform specific
        import msvcrt

        with contextlib.suppress(OSError):
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


def _oauth_refresh_lock_path(server_url: str) -> Path:
    """The lock file for ONE server's refresh exchange, in ``config_dir()``.

    Keyed per server, because the race this lock exists to prevent is per
    server: two processes spending the SAME server's rotating refresh token.
    A single global lock file also serialised servers that can never race each
    other, so one slow or unreachable provider parked every other server's
    connect behind it — with six OAuth servers and several concurrent sessions
    that is a queue nothing drains, and the observable symptom was two servers
    connecting and the rest sitting on "connecting" forever.

    The name is a SHA-256 digest of the URL rather than the URL itself: server
    URLs contain ``/``, ``:`` and query strings that are not filename-safe, and
    a digest is stable across runs and machines without any escaping scheme to
    keep in step. Truncated to 16 hex chars — this namespaces a handful of
    configured servers, not an adversarial keyspace.

    The pre-fix global ``mcp_oauth_refresh.lock`` is deliberately left in place
    and never cleaned up: another local-operator process running an older build
    may still be using it, and deleting a file that a live peer holds an flock
    on would silently drop that peer's mutual exclusion (its lock survives on
    the unlinked inode while a new process creates a fresh file and takes an
    uncontended lock). It is a zero-byte file; leaving it costs nothing.
    """
    import hashlib

    from local_operator.paths import config_dir

    lock_dir = config_dir()
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(server_url.encode("utf-8")).hexdigest()[:16]
    return lock_dir / f"mcp_oauth_refresh_{digest}.lock"


@contextlib.asynccontextmanager
async def _oauth_refresh_lock(server_url: str) -> AsyncIterator["_OAuthRefreshLock"]:
    """Serialize the refresh exchange across processes for one server.

    Rotating refresh tokens make concurrent refreshes destructive: whichever
    process spends the current token second gets an error — or invalidates the
    first process's brand-new token. Holding an exclusive file lock around the
    exchange, and RE-READING the stored token after acquiring it, guarantees
    exactly one process performs the refresh no matter how many sessions start
    at once. The lock file lives next to ``auth.db``, is per server (see
    :func:`_oauth_refresh_lock_path`), and carries no state: it is only ever
    flocked, never read or written for content (on Windows it holds a single
    padding byte, which ``msvcrt.locking`` requires to have a range to lock).

    Yields a HANDLE that is truthy when the lock was taken and falsy when the
    bounded acquire gave up (see :class:`_OAuthRefreshLock`). A falsy body must
    still be SAFE to run, and that is now a narrower promise than "best-effort":
    it may NOT perform the refresh exchange, because an unexclusive exchange is
    the family-revoking double-spend this lock exists to prevent.
    :func:`ensure_mcp_oauth_fresh` can afford to skip the refresh on a falsy
    handle (its caller still connects and will re-read under the lock on the
    next attempt), and
    ``_RefreshCoordinatingOAuthProvider._coordinate_inflight_refresh`` must not
    fall through to the SDK's unlocked refresh either — it refuses with
    :class:`McpRefreshContendedError` instead. Blocking the connect while
    waiting for exclusivity is still not an option: it would trade a rare
    double-spend for a guaranteed hang, which is the freeze this function was
    rewritten to remove.

    The handle exists (rather than a plain ``bool``) because the ownership of
    the RELEASE has to be transferable: an exchange that outlives its connect
    keeps this lock until it has persisted its rotation
    (``_OAuthRefreshLock.transfer``), so neither a waiter's cancellation nor a
    budget overrun can free it while the POST is still on the wire — the window
    that let a sibling re-present the spent token and revoke the family.

    Two rules this function exists to enforce, both learned from a freeze that
    took the whole TUI down:

    1. **The acquire is bounded and non-blocking.** A bare
       ``fcntl.flock(fd, LOCK_EX)`` waits forever, so a lock leaked by a killed
       process parks a connect eternally.
    2. **The event loop never closes a descriptor a thread may be parked on.**
       The acquiring thread owns its fd end to end (:func:`_acquire_locked_fd`
       closes it itself on every non-success path), and the fd only ever
       reaches this coroutine once no lock syscall is outstanding on it. This
       matters because cancellation is routine here — ``/resume`` disposes the
       manager, which cancels in-flight connect tasks mid-acquire — and on
       macOS/BSD ``os.close()`` of a descriptor with a sibling thread inside
       ``flock()`` blocks until that ``flock()`` returns. Called from a
       ``finally`` on the event-loop thread, that stops the loop dead: the
       screen freezes and never repaints. Do not reintroduce a blocking acquire
       or an event-loop-side close of a possibly-in-use fd.
    """
    lock_path = _oauth_refresh_lock_path(server_url)
    # Signals the worker to abandon its retry loop when our await is cancelled,
    # so a cancelled acquire never leaves a thread running to the full bound.
    cancelled = threading.Event()
    # Acquire off the event loop: a contended lock must not stall other
    # servers' connects. The lock is on the fd, so it survives the await.
    acquire = asyncio.create_task(asyncio.to_thread(_acquire_locked_fd, str(lock_path), cancelled))
    try:
        fd = await asyncio.shield(acquire)
    except asyncio.CancelledError:
        # Hand the fd's fate entirely to the worker: tell it to stop, and let
        # the (shielded, so still-running) task close whatever it opened once
        # its last lock syscall has returned. We return immediately — nothing
        # here touches the descriptor, which is what keeps the loop alive.
        cancelled.set()
        acquire.add_done_callback(_close_abandoned_lock_fd)
        raise
    if fd is None:
        # INFO, not debug: this is a refusal that costs a connect its proactive
        # refresh, and the caller's next step (contention refusal or a skipped
        # optimisation) is easier to read next to its cause.
        logger.info(
            "MCP OAuth refresh lock not acquired within %.0fs for %s; no token " "was presented",
            LOCK_ACQUIRE_TIMEOUT_S,
            server_url,
        )
        handle = _OAuthRefreshLock(None)
        try:
            yield handle
        finally:
            handle.release_in_scope()
        return
    handle = _OAuthRefreshLock(fd)
    try:
        yield handle
    finally:
        handle.release_in_scope()


class _OAuthRefreshLock:
    """One held refresh lock whose RELEASE can be handed to another task.

    A plain ``async with`` would release the lock when the COROUTINE holding it
    returns, and the exchange task outlives that coroutine by design: it is
    detached at the budget and keeps reading a response for up to
    :data:`REFRESH_LATE_RESPONSE_GRACE_S`. Releasing there meant a sibling could
    acquire the lock, re-read the store (still holding the token this exchange
    had already presented) and POST it again — the reuse-detection request that
    revokes the whole family, measured against the real fixture.

    So the lock has an owner rather than a scope. The connect acquires it,
    decides, hands the POST to a task, and TRANSFERS the release to that task
    before its first cancellable await: from then on the exchange owns it and
    frees it only in its own ``finally``, after the store write. Nothing about
    the acquire changes — a waiter still either takes the lock within
    ``LOCK_ACQUIRE_TIMEOUT_S`` or gives up and takes the contended path.

    ``release`` is idempotent and safe to call from the event loop: the fd was
    handed over by the worker thread only after its last lock syscall completed
    (see :func:`_oauth_refresh_lock`).
    """

    __slots__ = ("_fd", "_deferred")

    def __init__(self, fd: int | None) -> None:
        self._fd = fd
        #: Set by :meth:`transfer`: the ``async with`` that produced this handle
        #: must NOT release it, because the exchange task owns the release now.
        self._deferred = False

    def __bool__(self) -> bool:
        """Whether the lock is HELD — by anyone, including a transferred owner.

        Truthiness is the caller's only signal (``if not lock: take the
        contended path``), and after :meth:`transfer` the honest answer is still
        "held": the exchange is holding it, and a second POST would be the
        double-spend the lock exists to prevent.
        """
        return self._fd is not None

    def transfer(self) -> None:
        """Hand the release to whoever owns this handle next.

        Called by the connect once the exchange task has been created and
        before it awaits: after this, the ``async with`` block it was created in
        releases nothing, and the task's own ``finally`` does.
        """
        self._deferred = True

    def release_in_scope(self) -> None:
        """Release on behalf of the ``async with`` that created this handle.

        A no-op when the release was transferred to an exchange task — which is
        the difference between this and a plain ``__exit__``: releasing here
        after a transfer would free the lock while the POST it guards is still
        on the wire.
        """
        if self._deferred:
            return
        self.release()

    def release(self) -> None:
        """Drop the lock. No-op once released, and safe to call twice."""
        fd, self._fd = self._fd, None
        if fd is None:
            return
        with contextlib.suppress(Exception):
            _unlock(fd)
        # Safe to close on this thread: the worker returned the fd only after
        # its lock call completed, so no thread is parked on it.
        with contextlib.suppress(OSError):
            os.close(fd)


def _close_abandoned_lock_fd(task: asyncio.Task[int | None]) -> None:
    """Close a lock fd whose waiter was cancelled before it could take it.

    Runs on the event loop when the shielded acquire finally settles, which is
    AFTER the worker thread's last lock syscall — so this close can never block
    the loop. Without it a lock acquired just as its waiter was cancelled would
    leak the descriptor and, worse, keep the lock held for the process's life.
    """
    # On both of these paths the WORKER has already closed the fd itself, so
    # there is nothing here to clean up: a cancelled task never returns one,
    # and an exception unwinds through :func:`_acquire_locked_fd`'s
    # ``except BaseException``, which closes before re-raising. That coupling is
    # what makes the early returns safe — an edit that moves the ``os.open``
    # into the ``try``, or adds a ``return fd`` ahead of the loop, would leak
    # both the descriptor AND the lock here with no diagnostic.
    if task.cancelled():
        return
    if task.exception() is not None:
        return
    fd = task.result()
    if fd is None:
        return
    with contextlib.suppress(Exception):
        _unlock(fd)
    with contextlib.suppress(OSError):
        os.close(fd)


def _refresh_user_agent() -> str:
    """A stable ``local-operator/<version>`` identifier for the refresh POST.

    See the header comment in :func:`_refresh_oauth_token_locked`: Cloudflare
    blocks a no-UA refresh to mcp.notion.com. The version is looked up from the
    installed distribution metadata and degrades to a bare product token when
    running from a source checkout with no metadata, so this can never raise
    into a refresh.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return f"local-operator/{version('local-operator')}"
        except PackageNotFoundError:
            return "local-operator"
    except Exception:  # noqa: BLE001 — a UA lookup must never break a refresh
        return "local-operator"


def _oauth_error_code(body: bytes) -> str | None:
    """Read the structured OAuth error code, never the provider's prose (RFC 6749).

    A revoked or reused refresh token comes back as HTTP 400 with a JSON body
    ``{\"error\": \"invalid_grant\", ...}``. Distinguishing it from a generic
    400 is what lets the caller log the actionable \"run /mcp login\" meaning
    (and never treat it as retriable). Any parse failure returns False so an
    unexpected body is handled as an ordinary rejection, never crashes.
    """
    import json

    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return None
    code = payload.get("error") if isinstance(payload, dict) else None
    return code if isinstance(code, str) else None


def _non_consumption_assertion(
    response: Any, *, endpoint_url: str, attempt_id: str, capability: bool
) -> bool:
    """Whether the answer CARRIES this server's assertion that nothing was spent.

    Fail-closed by construction: absent the header, the answer is ambiguous and
    the marker stays armed. Nothing here infers non-consumption from a status
    code or from an OAuth error code.

    Why that matters, and why the first draft of this change was wrong: RFC 6749
    §5.2 defines ``temporarily_unavailable`` as "currently unable to handle the
    request", which READS like "nothing was spent" — but that is a description
    of intent, not a guarantee about a rotating token. A provider (or a proxy in
    front of one) that commits the rotation and then answers 503 is a real shape
    — the test fixture models it with ``commit_then_fail_status`` — and a client
    that treated the code as proof would clear the marker and re-present a spent
    token, which is the reuse-detecting POST that revokes the whole family. A
    standard error code cannot carry a per-token guarantee; only a statement
    made by the issuer that owns the token can.

    So the contract is explicit and ours: ``X-MCP-Refresh-Rotation: not-committed``
    on a failure response means "the request did not reach the step that consumes
    the presented refresh token". Any other value, and any answer without the
    header, is ambiguous and keeps the marker. auth-svc is the only issuer that
    will send it, and the companion change emits it from the pre-CAS failure
    path alone; a third party cannot satisfy it by accident, which is the
    property a status code or a shared RFC error code could never have.

    Scope note, from a source audit of the server: auth-svc answers
    ``temporarily_unavailable`` from more than one place (the refresh authority
    path, the authorize rate limiter, consent). That is exactly why the
    assertion cannot be the code — and why, when the server side lands, the
    header must be emitted from the pre-CAS refresh failure only, or the
    assertion means nothing.

    Header name and value are a wire contract: see the companion auth-svc change
    (assertion emitted from ``authorityUnavailable``). Until that ships, this
    returns False for every real answer, i.e. today's behaviour is preserved
    exactly and the marker still costs up to
    :data:`UNCONFIRMED_SEND_TTL_S` per unknown answer.
    """
    headers = getattr(response, "headers", None)
    if headers is None or not attempt_id:
        return False
    # (0) The endpoint must have OPTED IN. Without this, a third-party issuer —
    # or a proxy in front of one — that emits the same header names and echoes
    # our nonce would clear the marker for a token it knows nothing about. The
    # capability is asserted by the issuer in its own metadata document, so an
    # unrelated server does not qualify by accident; a hostile on-path
    # intermediary is out of scope, because TLS is the boundary there and no
    # header scheme can repair a compromised transport.
    if not capability:
        return False
    # (1) The answer must come from the endpoint we actually asked. A followed
    # redirect means some other host produced this response, and its header is
    # not the configured issuer's promise. This is not a hostname allow-list:
    # it compares against the URL this exchange posted to, whatever that is.
    try:
        if getattr(response, "history", None):
            return False
        final_url = str(getattr(response, "url", "") or "")
        # EXACT comparison, including any trailing slash: ``/token`` and
        # ``/token/`` can be distinct resources, so normalising them away would
        # accept an answer attributed to a different one (review SEC-3).
        if final_url != str(endpoint_url):
            return False
    except Exception:  # noqa: BLE001 — a URL check must never break a refresh
        return False

    def _single(name: str) -> str | None:
        """The header's ONLY value, or None when absent/repeated/unreadable.

        Duplicates are rejected rather than merged: two conflicting
        ``X-MCP-Refresh-Rotation`` values are an ambiguous answer, and an
        ambiguous answer must keep the marker. This REQUIRES a
        duplicate-preserving header interface (``get_list``, as httpx provides);
        a mapping without it is refused outright rather than assumed
        single-valued, because a plain mapping can hold both
        ``X-MCP-Refresh-Rotation: not-committed`` and
        ``x-mcp-refresh-rotation: committed`` and a first-wins lookup would
        silently pick one. Fail closed on an interface that cannot answer the
        question (review SEC-2).
        """
        try:
            getter = getattr(headers, "get_list", None)
        except Exception:  # noqa: BLE001
            return None
        if not callable(getter):
            return None
        try:
            values = getter(name)
        except Exception:  # noqa: BLE001
            return None
        # ``getattr`` erases the return type to ``object``, so the shape is
        # checked rather than assumed: anything that is not a list or tuple is
        # an answer we cannot attribute to this attempt, and failing closed is
        # the only safe reading.
        if not isinstance(values, (list, tuple)) or len(values) != 1:
            return None
        return str(values[0]).strip().lower()

    # (2) The assertion itself, and (3) the binding to THIS attempt: the issuer
    # echoes the nonce we sent, so a captured or replayed header cannot be
    # attributed to a different refresh.
    if _single(ROTATION_ASSERTION_HEADER) != ROTATION_NOT_COMMITTED:
        return False
    return _single(ROTATION_ATTEMPT_HEADER) == str(attempt_id).strip().lower()


def _fallback_endpoints_for(server_url: str) -> "DiscoveredOAuthEndpoints":
    """Synthesize the endpoint the SDK itself would refresh against.

    When metadata discovery failed at startup (``endpoints is None``), the SDK's
    ``_refresh_token`` falls back to ``urljoin(<scheme>://<netloc>, \"/token\")``
    — the authorization base URL with its path stripped (see
    ``OAuthContext.get_authorization_base_url``). Building a minimal
    :class:`DiscoveredOAuthEndpoints` that targets exactly that URL lets the
    coordinating provider perform the refresh UNDER THE LOCK with a fresh
    re-read even without discovery, instead of falling through to the SDK's own
    UNLOCKED refresh. That closes the residual reuse window: the SDK's unlocked
    path spends whatever refresh token ``_initialize`` loaded at boot, which a
    sibling may have already rotated away — presenting it a second time is the
    reuse-detection trigger that revokes the whole family.

    ``protected_resource_metadata`` is left None: with no discovery we have no
    PRM, so the refresh omits the RFC 8707 ``resource`` parameter — matching the
    SDK's own fallback path, whose ``should_include_resource_param`` is likewise
    False without PRM (barring a 2025-06-18 protocol header, which the proactive
    refresh does not carry).
    """
    from urllib.parse import urljoin, urlparse

    from mcp.shared.auth import OAuthMetadata

    parsed = urlparse(server_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    token_url = urljoin(base, "/token")
    return DiscoveredOAuthEndpoints(
        oauth_metadata=OAuthMetadata.model_validate(
            {
                "issuer": base,
                # authorization_endpoint is a required field on OAuthMetadata
                # but is unused by the refresh path (refresh only reads
                # token_endpoint); the SDK's own fallback derives it the same
                # way, so a synthesized value keeps the model valid without
                # affecting behaviour.
                "authorization_endpoint": urljoin(base, "/authorize"),
                "token_endpoint": token_url,
            }
        ),
        protected_resource_metadata=None,
        auth_server_url=base,
    )


async def _refresh_oauth_token_locked(
    server_url: str,
    storage: McpTokenStorage,
    endpoints: DiscoveredOAuthEndpoints,
    *,
    lock: _OAuthRefreshLock | None = None,
    peer_refresh_is_success: bool = False,
) -> RefreshOutcome:
    """Spend the stored refresh token against the DISCOVERED token endpoint.

    Outcome is the whole result, and each member has its own caller treatment:
    ``"refreshed"`` (a fresh access token is in the store), ``"dead"`` (the
    authorization server rejected the grant with ``invalid_grant``; a tombstone
    is written and the token must never be presented again), ``"contended"``
    (no exclusivity, so NOTHING was presented), ``"overran"`` (the budget was
    spent with the exchange still running; a rotation that still lands is
    persisted), ``"unreachable"`` (the request never reached the wire, so
    nothing was presented and there is nothing to keep — a pre-send transport
    failure, which is NOT a server rejection), ``"unsent"`` (the row held
    nothing this exchange could present, so no request was made — its own member
    because a server may not be blamed for an answer it was never asked for),
    ``"unacknowledged"`` (a token may already be spent, so nothing was or may be
    presented until an interactive grant), and ``"failed"`` for an exchange the
    server ANSWERED without a usable token. Callers MUST compare against a
    member: every member is a truthy string.

    The caller holds the cross-process refresh lock and passes its HANDLE, which
    this function hands to the exchange task before its first cancellable await.
    That transfer is the point of the whole shape: the task owns the lock until
    it has persisted, so neither a cancellation of this connect nor the budget
    expiring can free it while the POST is still on the wire. Releasing it there
    let a sibling acquire the lock, re-read the store (still holding the token
    this exchange had already presented) and POST it a second time — the
    reuse-detection request that revokes the whole family.

    ``peer_refresh_is_success`` is for the PROACTIVE site, whose re-read under
    the lock exists to notice that a peer already refreshed while it waited: with
    it set, an already-fresh store is reported as ``"refreshed"`` without a
    POST. It is deliberately off for the other two callers, where a locally fresh
    token is exactly the state that needs spending (a session holding a
    locally-valid access token the server has since revoked).
    """
    # The exchange runs in its OWN task, and the await below is a SHIELD around
    # it: neither a cancellation of this connect nor the total timeout can abort
    # the POST. For a rotating provider the response is the only copy of the new
    # refresh token, so an aborted request does not just fail a refresh — the
    # server has already spent the token we presented, and the store is left
    # holding a spent one whose next presentation is a reuse-detection
    # double-spend that logs out the whole fleet. The task persists its own
    # result and releases the lock itself, so the rotation survives whichever of
    # the three ways this ends: completed in time, cancelled mid-flight, or
    # landed after the bound.
    # One state object per exchange, handed down so BOTH halves can use it: the
    # event hook inside ``_perform_refresh_exchange`` flips ``send_started`` when
    # httpx is handed the request, and the settle line attached below reads it
    # after the connect that started the exchange is long gone. It is
    # created here rather than inside the exchange because the detaching side
    # needs it too, and only a value passed to both can describe the same
    # request.
    send_state = RefreshSendState()
    # The exchange's own lock-retention bound, fixed at its START: a 401 that
    # waits for this exchange waits no longer than the exchange itself may run.
    # Contended calls (``lock is not None and not lock``) hold no lock and never
    # send a POST, so they must not advertise a persist deadline.
    persist_deadline: float | None = (
        asyncio.get_running_loop().time() + REFRESH_HTTP_TIMEOUT_S + REFRESH_LATE_RESPONSE_GRACE_S
        if lock is None or lock
        else None
    )
    exchange: asyncio.Task[RefreshOutcome] = asyncio.ensure_future(
        _perform_refresh_exchange(
            server_url,
            storage,
            endpoints,
            lock=lock,
            peer_refresh_is_success=peer_refresh_is_success,
            send_state=send_state,
        )
    )
    if lock is not None:
        # BEFORE the first await: from here the exchange owns the release, so
        # whichever way this coroutine leaves — return, timeout, cancellation —
        # the lock stays held until the rotation is in the store. ``getattr``
        # because the test doubles for ``_oauth_refresh_lock`` are plain bools.
        transfer = getattr(lock, "transfer", None)
        if transfer is not None:
            transfer()
    if persist_deadline is not None:
        # BEFORE the first await: make BOTH attached and detached exchanges
        # visible to 401 persistence waits (#3425 R1-1), without adding an
        # attached exchange to ``_DETACHED_REFRESH_EXCHANGES``.
        _register_refresh_persist(exchange, server_url, persist_deadline)
    try:
        async with asyncio.timeout(REFRESH_HTTP_TIMEOUT_S):
            return await asyncio.shield(exchange)
    except TimeoutError:
        # The budget is spent, so this connect is done with it; the exchange is
        # not, and its persistence is the whole point of detaching it.
        logger.info(
            "MCP token refresh for %s overran its %.0fs budget; the exchange still "
            "holds the refresh lock and a rotation that lands will be persisted "
            "[writer: detached refresh exchange]",
            server_url,
            REFRESH_HTTP_TIMEOUT_S,
        )
        _detach_refresh_exchange(
            exchange, server_url, send_state, persist_deadline=persist_deadline
        )
        return "overran"
    except asyncio.CancelledError:
        # Routine teardown: every sidebar switch disposes a manager and cancels
        # its in-flight connects. Nothing is waited for here, deliberately — the
        # exchange owns the lock and persists its own result, so this coroutine
        # has nothing left to do but leave. Waiting out the remainder of the
        # budget used to be the only thing keeping a sibling from acquiring the
        # lock mid-POST, and it did not do that anyway (measured: the flock was
        # already free at the instant of the cancel, because the response read
        # outlived the remainder); the ownership transfer replaces it, and
        # teardown is now immediate instead of blocked for up to
        # ``REFRESH_HTTP_TIMEOUT_S``.
        _detach_refresh_exchange(
            exchange, server_url, send_state, persist_deadline=persist_deadline
        )
        raise


def _discard_refresh_persist(finished: "asyncio.Task[RefreshOutcome]") -> None:
    _DETACHED_REFRESH_PERSIST.pop(finished, None)


def _register_refresh_persist(
    exchange: "asyncio.Task[RefreshOutcome]",
    server_url: str,
    persist_deadline: float,
) -> None:
    """Record an in-flight exchange (attached or detached) for 401 persist waits.

    Attached exchanges are registered here when created in
    :func:`_refresh_oauth_token_locked` and removed by their done callback on
    completion, without entering ``_DETACHED_REFRESH_EXCHANGES`` unless their
    starter actually detaches. Idempotent when ``_detach_refresh_exchange`` is
    later called for an already-registered exchange.
    """
    if exchange.done():
        return
    already_registered = exchange in _DETACHED_REFRESH_PERSIST
    _DETACHED_REFRESH_PERSIST[exchange] = (server_url, persist_deadline)
    if not already_registered:
        exchange.add_done_callback(_discard_refresh_persist)


def _detach_refresh_exchange(
    exchange: "asyncio.Task[RefreshOutcome]",
    server_url: str,
    send_state: RefreshSendState | None = None,
    *,
    persist_deadline: float | None = None,
) -> None:
    """Make a refresh exchange that outlived its connect safe to leave running.

    The task persists its own result (see :func:`_perform_refresh_exchange`),
    so nothing here consumes a value: this exists so a task nobody awaits is
    not reported as "exception was never retrieved" when the loop closes, so a
    failure inside it is logged against the server it belongs to, and — the
    load-bearing half — so TEARDOWN CAN WAIT FOR IT (see
    :func:`drain_refresh_exchanges`).

    The exchange joins ``_DETACHED_REFRESH_EXCHANGES`` for exactly as long as it
    is running: registered here, discarded from the done callback below. That
    registry is the only handle anything has on a detached exchange, because the
    connect that started it is gone by definition — and without it a runtime
    exit closes the credential store underneath a rotation that is still on its
    way back, which is the defect this whole module's marker exists to survive.

    INFO, not debug, for the same reason the write paths say so: an exchange
    nobody awaited is exactly the state whose rotation support has to be able to
    read out of a log after the fact. ``send_state`` is what makes that log line
    say what is OBSERVABLE — whether httpx was handed the request at all — and
    is optional only so the module's own tests can drive an exchange directly.
    The line never claims the request reached the wire: nothing short of
    socket-level instrumentation can establish that, and an overstated support
    line is worse than a narrow one (see :class:`RefreshSendState`).
    """

    _DETACHED_REFRESH_EXCHANGES.add(exchange)
    if persist_deadline is not None:
        _register_refresh_persist(exchange, server_url, persist_deadline)

    def _settle(finished: "asyncio.Task[RefreshOutcome]") -> None:
        _DETACHED_REFRESH_EXCHANGES.discard(finished)
        _DETACHED_REFRESH_PERSIST.pop(finished, None)
        if finished.cancelled():
            # The loop is going down and cancelled the task mid-flight (a
            # runtime exit reaches here through ``asyncio.run``'s own
            # cancellation of everything still pending). This used to return
            # SILENTLY, and that silence is why a measured 14-hour window with
            # 36 user-visible connect failures contained ZERO exchange-outcome
            # lines: the armings that matter were invisible by construction, so
            # the loss could not be counted, attributed or even noticed. One
            # line per lost exchange, naming the only thing that CAN be named
            # after the fact — whether httpx was handed the request — and the
            # consequence that follows from it: an armed marker stays armed, and
            # a rotation the issuer performed for a request that did go out is
            # unread. Whether that request reached the wire is deliberately NOT
            # claimed: the hook fires before the transport, so this state covers
            # the connect phase too (see :class:`RefreshSendState`).
            logger.info(
                "detached MCP token refresh for %s was CANCELLED before any answer "
                "arrived; its request had %s entered the sending pipeline (which is "
                "not evidence it reached the wire), so any armed send marker stays "
                "armed and a rotation the authorization server performed for that "
                "request is unread and lost [writer: detached refresh exchange]",
                server_url,
                "already" if (send_state is not None and send_state.send_started) else "never",
            )
            return
        with contextlib.suppress(BaseException):
            exc = finished.exception()
            if exc is not None:
                logger.info(
                    "detached MCP token refresh for %s failed"
                    " [writer: detached refresh exchange]",
                    server_url,
                    exc_info=exc,
                )
                return
            outcome = finished.result()
            if outcome != "refreshed":
                logger.info(
                    "detached MCP token refresh for %s ended %r without persisting"
                    " (its request had %s entered the sending pipeline)"
                    " [writer: detached refresh exchange]",
                    server_url,
                    outcome,
                    "already" if (send_state is not None and send_state.send_started) else "never",
                )

    exchange.add_done_callback(_settle)


def _waitable_detached_exchanges(
    loop: asyncio.AbstractEventLoop,
) -> list["asyncio.Task[RefreshOutcome]"]:
    """The detached exchanges THIS loop can actually wait for.

    Two kinds of registry entry are not waitable, and waiting on them is worse
    than ignoring them:

    * one whose task belongs to a CLOSED loop. It was abandoned by a loop that
      went down without cancelling its pending tasks, so it can never run again:
      waiting for it pays the FULL bound and then logs a loss no exchange is
      carrying, on every later teardown in this process (reviewer round 1,
      R1-4, reproduced). Discarded here, which is the only place such an entry
      can be recognised — its own done callback has not run and never will.
    * one whose task belongs to a DIFFERENT, still-open loop (the hand-driven
      loops in ``session/runtime``). It is not this loop's to drain and
      ``asyncio.wait`` cannot wait on a future from another loop, so it stays in
      the registry for whoever owns it.

    A DONE task is discarded here too. Normally the exchange's own done callback
    does that the tick after it resolves; when the loop closes first the callback
    never runs, and this is the same act arriving late. It is bookkeeping, not a
    loss: the exchange resolved, so whatever it was going to persist it has.

    The real overrun is deliberately NOT filtered out anywhere: a task that is
    live, not done and ours stays in the returned list, however long it takes.
    """
    waitable: list["asyncio.Task[RefreshOutcome]"] = []
    for task in list(_DETACHED_REFRESH_EXCHANGES):
        if task.done():
            _DETACHED_REFRESH_EXCHANGES.discard(task)
            _DETACHED_REFRESH_PERSIST.pop(task, None)
            continue
        owner = task.get_loop()
        if owner.is_closed():
            _DETACHED_REFRESH_EXCHANGES.discard(task)
            _DETACHED_REFRESH_PERSIST.pop(task, None)
            logger.info(
                "dropped a detached MCP token refresh exchange abandoned by a closed "
                "event loop; it can never complete, so it is not waitable and any "
                "rotation it was carrying will not be persisted "
                "[writer: refresh teardown drain]",
            )
            continue
        if owner is not loop:
            continue
        waitable.append(task)
    return waitable


def _waitable_persist_exchanges(
    loop: asyncio.AbstractEventLoop,
    server_url: str,
) -> tuple[list["asyncio.Task[RefreshOutcome]"], float]:
    """In-flight refresh exchanges (attached or detached) THIS loop can wait for.

    Mirrors :func:`_waitable_detached_exchanges`'s loop-safety rules directly on
    ``_DETACHED_REFRESH_PERSIST`` so attached exchanges (deliberately absent
    from ``_DETACHED_REFRESH_EXCHANGES``) are scrubbed with the same discipline:
    done tasks and tasks abandoned by a closed loop are discarded immediately,
    while tasks owned by another still-open loop are ignored without disturbing
    their owner's entry.
    """
    pending: list["asyncio.Task[RefreshOutcome]"] = []
    deadline = 0.0
    for task, (entry_server_url, entry_deadline) in list(_DETACHED_REFRESH_PERSIST.items()):
        if task.done():
            _DETACHED_REFRESH_PERSIST.pop(task, None)
            continue
        owner = task.get_loop()
        if owner.is_closed():
            _DETACHED_REFRESH_PERSIST.pop(task, None)
            continue
        if owner is not loop:
            continue
        if entry_server_url != server_url:
            continue
        pending.append(task)
        deadline = max(deadline, entry_deadline)
    return pending, deadline


async def _await_detached_persist(server_url: str) -> None:
    """Wait for THIS server's in-flight exchanges, within their persist deadline.

    The 401 recovery calls this before it takes the refresh lock. An in-flight
    exchange — whether still attached to the connect that started it or already
    detached — owns that lock until it has persisted, for up to its own bound
    (``REFRESH_HTTP_TIMEOUT_S + REFRESH_LATE_RESPONSE_GRACE_S``), and the
    recovery's lock wait (``LOCK_ACQUIRE_TIMEOUT_S``) can be shorter than the
    remaining exchange time: against an issuer that revokes the old access token
    at rotation, the lock wait expired while the rotation was still landing and
    the 401 reached the SDK's authorization branch on a healthy grant (#3337,
    #3425 R1-1).

    The wait stops ``LOCK_ACQUIRE_TIMEOUT_S`` short of the exchange's deadline,
    and the caller's ordinary lock acquire covers the rest. That keeps the
    recovery's TOTAL wait at ``max(persist deadline, now + LOCK_ACQUIRE_TIMEOUT_S)``
    — never the sum — and leaves every outcome to the code that already decides
    it: an exchange that lands in time releases the lock and the locked re-read
    adopts its rotation (or reads its tombstone or armed marker); one that
    outlives its deadline still holds the lock, so the acquire fails and the
    contended refusal follows exactly as before. Only exchanges THIS loop can see
    are waited for; another process's exchange is bounded by the lock wait alone.

    Nothing is cancelled here: ``asyncio.wait`` leaves the exchange running when
    this waiter is cancelled, and the exchange keeps its lock until it persists.
    """
    loop = asyncio.get_running_loop()
    pending, deadline = _waitable_persist_exchanges(loop, server_url)
    if not pending:
        return
    wait_s = deadline - LOCK_ACQUIRE_TIMEOUT_S - loop.time()
    if wait_s <= 0:
        # The ordinary lock wait already covers the remainder of this exchange's
        # persist deadline, so there is nothing extra to wait or log (#3425 R1-4).
        return
    logger.info(
        "MCP 401 for %s: waiting up to %.1fs for its in-flight token refresh to "
        "persist, then up to %.0fs for the refresh lock, before re-reading the "
        "store [writer: 401 recovery]",
        server_url,
        wait_s,
        LOCK_ACQUIRE_TIMEOUT_S,
    )
    await asyncio.wait(pending, timeout=wait_s)


async def drain_refresh_exchanges(timeout_s: float | None = None) -> bool:
    """Wait, BOUNDED, for detached refresh exchanges to persist their rotation.

    Called by the MCP teardown after it has cancelled every connect and while
    the credential store is still OPEN (see ``attach_auth_dispose``'s
    ``last=True`` and ``McpManager.disconnect_all``). Returns ``True`` when the
    registry emptied inside the bound and ``False`` when it did not — in which
    case the rotation of whatever was still running is lost, so the bound being
    hit is logged rather than tolerated silently.

    Three properties are deliberate:

    * **A cut, not a join.** The exchange's own budget is
      ``REFRESH_HTTP_TIMEOUT_S`` plus ``REFRESH_LATE_RESPONSE_GRACE_S`` and this
      process is on its way out, so the wait is capped at ``timeout_s`` (see
      ``REFRESH_DRAIN_TIMEOUT_S``). A wedged authorization server must cost a
      quit a couple of seconds, never a hang.
    * **The lock is not touched.** The exchange acquired and will release the
      cross-process refresh lock itself; waiting on the lock here would be
      waiting on the thing this function is waiting for.
    * **Nothing is cancelled.** A task that outlives the bound is left running:
      it may still land its rotation before the process really ends, and
      killing it here would be this module choosing to lose it.

    The loop re-reads the registry after each wait, because a cancellation
    delivered by the teardown itself can still be unwinding: a connect that has
    not yet reached its ``CancelledError`` arm has not registered its exchange
    yet, and a single snapshot taken before that would silently drain nothing.

    THE FIRST SNAPSHOT IS THEREFORE NEVER TAKEN BEFORE THIS COROUTINE HAS
    YIELDED. The re-read above only rescues the NON-EMPTY case, and the empty
    one is exactly the shape the caller creates: ``disconnect_all`` cancels the
    reconnects and reaches this function with no ``await`` between the cancels
    and the call whenever ``self._connections`` is empty, so a cancellation it
    has just delivered has not even been scheduled yet. Measured on this tree
    (reviewer R1-1 and QA Q5, independently): a cancel issued in the same
    synchronous stretch, then this call, returned ``True`` — read by every
    caller as "nothing in flight" — while a detached exchange registered one
    tick later, and closing the store on that verdict left the row holding the
    spent token with its marker armed, which is the incident this drain exists
    to remove. So the empty verdict is conclusive only after a yield, which the
    first pass below always gives it.
    """
    loop = asyncio.get_running_loop()
    if timeout_s is None:
        # Read HERE rather than as a default argument, which Python evaluates once
        # at import: the bound is a knob the tests lower, and a default would make
        # ``REFRESH_DRAIN_TIMEOUT_S`` unpatched code that looks patched.
        timeout_s = REFRESH_DRAIN_TIMEOUT_S
    deadline = loop.time() + timeout_s
    #: Whether this coroutine has given the loop a turn since it was called. The
    #: empty verdict is only conclusive once it has — see the docstring.
    yielded = False
    while True:
        pending = _waitable_detached_exchanges(loop)
        if not pending:
            if yielded:
                return True
            await asyncio.sleep(0)
            yielded = True
            continue
        remaining = deadline - loop.time()
        if remaining <= 0:
            logger.warning(
                "%d detached MCP token refresh exchange(s) outlived the %.1fs teardown "
                "drain; any rotation they were carrying is lost if this process exits "
                "before it lands [writer: refresh teardown drain]",
                len(pending),
                timeout_s,
            )
            return False
        await asyncio.wait(pending, timeout=remaining)
        yielded = True


async def _perform_refresh_exchange(
    server_url: str,
    storage: McpTokenStorage,
    endpoints: DiscoveredOAuthEndpoints,
    *,
    lock: _OAuthRefreshLock | None = None,
    peer_refresh_is_success: bool = False,
    send_state: RefreshSendState | None = None,
) -> RefreshOutcome:
    """POST one refresh grant and persist whatever the server decided.

    Owns the whole exchange — the locked re-read, the request, the
    classification, the persistence AND the release of ``lock`` — so it can be
    detached from the connect that started it with no part of the result
    depending on a listener. Split out of :func:`_refresh_oauth_token_locked`
    for exactly that reason: the response is the only copy of a rotated refresh
    token, and every path that used to drop it (cancellation, the total timeout)
    did so by cancelling the request rather than by deciding against it.

    Holding the lock to the very END is what the reviewer's M2 was about. The
    caller-releases-it variant let a sibling in during the response read, where
    the store still holds the token this exchange has already spent — the
    reuse-detection POST that revokes the family.

    The request is also WRITE-AHEAD MARKED
    (:meth:`McpTokenStorage.mark_send_unconfirmed`) from an httpx REQUEST EVENT
    HOOK, i.e. at the point httpx is HANDED the request and starts sending it —
    still strictly before any answer can exist, because the hook runs before the
    transport — because the token is spent by the REQUEST and a process that dies
    mid-flight takes all in-memory knowledge with it. A failure BEFORE the
    request was written clears the marker again (the token was never presented,
    so that is an ordinary transient retry); anything later leaves it armed, and
    the refresh path then refuses to present that token until an interactive
    grant replaces it (see :data:`GRANT_UNCONFIRMED_SEND_KEY`).

    What that move IS and is NOT, stated at length because the first revision of
    this change claimed more than it delivers (reviewer round 1, R1-2, measured
    on httpx 0.28.1): the arm used to sit before ``httpx.AsyncClient`` was even
    constructed and now sits at the hook. That is SAFETY-NEUTRAL — the marker is
    never armed LATER than the request hook, so no request can go out unmarked — and
    it keeps the arm off the window before any request exists at all (a kill
    between the pre-flight reads and the client is no longer a quarantined
    grant). It does NOT narrow the CONNECT phase, and this docstring used to say
    it did: httpx runs request hooks in ``_send_handling_redirects``
    (``_client.py:1691``) and enters the transport — pool, DNS, TCP, TLS —
    afterwards in ``_send_single_request`` (``:1717``/``:1728``), so a
    cancellation during any of that still finds the marker armed, exactly as
    before. Nothing here removes that class: httpx offers no observable "the
    bytes are on the wire" seam short of socket-level surgery, and a hook that
    pretended otherwise would have to guess. The honest summary is that this
    change reports better and arms no earlier than it must — not that it spares
    the connect phase.

    ``send_state`` is the caller's record of that hand-off, used by the settle
    line on a detached exchange; a direct caller may leave it out. See
    :class:`RefreshSendState` for what it does and does not establish.

    ``lock=None`` means the CALLER owns exclusivity (the direct-call path used
    by the unit tests and by nothing else); a caller that hands over a handle it
    could not acquire gets a refusal instead of a POST.
    """
    import base64
    from urllib.parse import quote

    if lock is not None and not lock:
        # Defence in depth for the one mistake that costs a token family: an
        # exchange must never run against a handle that says "no exclusivity".
        # The callers refuse earlier so this is not the path a user sees, but a
        # future call site that forgets the check fails closed here. Note the
        # test doubles for ``_oauth_refresh_lock`` are plain bools, so this reads
        # truthiness rather than an attribute.
        logger.info(
            "MCP token refresh for %s refused: no refresh lock was held, so nothing "
            "was presented [writer: locked refresh exchange]",
            server_url,
        )
        return "contended"

    import httpx
    from mcp.shared.auth import OAuthToken
    from mcp.shared.auth_utils import (
        check_resource_allowed,
        resource_url_from_server_url,
    )

    if send_state is None:
        send_state = RefreshSendState()

    try:
        # Re-read UNDER the lock, inside the task that owns it: whatever we
        # spend must be what the store holds NOW, not what it held when the
        # connect decided to refresh.
        tokens = await storage.get_tokens()
        client_info = await storage.get_client_info()
        if tokens is None or not tokens.refresh_token or client_info is None:
            # Nothing to spend — a missing token is not evidence that the grant
            # is dead, so this must never tombstone. Its OWN outcome rather than
            # "failed": no request is made on this path at all, and "failed" is
            # composed for the user as the endpoint code, whose text blames the
            # server for an answer it never gave (review round 3, M2).
            return "unsent"

        if storage.grant_is_dead():
            # A grant the authorization server already rejected must cost no
            # POST at all. The callers check this before taking the lock; this
            # is the same question asked again under it, for the case where a
            # sibling tombstoned the grant while we waited for exclusivity.
            return "dead"

        if peer_refresh_is_success and _stored_token_is_fresh(storage, tokens):
            # Somebody rotated the grant while we waited for the lock. Spending
            # the token we read before the lock would present a spent one; the
            # caller re-reads the store and uses what the peer persisted.
            return "refreshed"

        if storage.send_unconfirmed(tokens.refresh_token):
            # The token in this row was presented by an exchange whose answer
            # never arrived, so it MAY already be spent, and re-presenting a
            # spent token is the reuse-detection POST that revokes the whole
            # family. Refuse, and say so at INFO: this state costs the user an
            # interactive sign-in, and that has to be readable in a log rather
            # than inferred from an unexplained failure.
            logger.info(
                "MCP token refresh for %s refused: this refresh token was already "
                "presented by an exchange that was never acknowledged, and presenting "
                "it again may revoke the whole token family — run /mcp reauth to sign "
                "in again [writer: locked refresh exchange]",
                server_url,
            )
            return "unacknowledged"

        token_endpoint = str(endpoints.oauth_metadata.token_endpoint)
        data: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": tokens.refresh_token,
            "client_id": client_info.client_id,
        }
        # Match OAuthContext.get_resource_url at consent: a validated parent
        # resource can differ in path, trailing slash or query. Never use it
        # as the storage or refresh-lock identity, or trust arbitrary metadata.
        prm = endpoints.protected_resource_metadata
        if prm is not None:
            resource = resource_url_from_server_url(server_url)
            if prm.resource and check_resource_allowed(resource, str(prm.resource)):
                resource = str(prm.resource)
            data["resource"] = resource

        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            # Explicit UA, not httpx's default. mcp.notion.com sits behind
            # Cloudflare, whose bot heuristics return HTTP 403 "error code 1010"
            # to a refresh POST carrying NO User-Agent (observed live this cycle:
            # httpx's built-in UA slips through, a missing one is blocked).
            # Pinning our own identifier means a future httpx default change or a
            # stricter Cloudflare rule cannot silently turn every refresh into a
            # 403 and force a browser grant on the whole fleet.
            "User-Agent": _refresh_user_agent(),
        }
        # The attempt id, sent with the request so the issuer's assertion can be
        # BOUND to this specific refresh rather than to "a" refresh. A bare
        # boolean header is replayable and could be attributed to the wrong
        # attempt by an intermediary; an echo of our own nonce is not.
        #
        # Sent ONLY to issuers that advertise the capability. An issuer that
        # never opted in must see the same request bytes it saw before this
        # change: an extra header on a Cloudflare-fronted token endpoint is
        # precisely the kind of difference a bot rule can react to, and the
        # nonce is meaningless to an issuer that will not echo it.
        attempt_id = uuid.uuid4().hex
        if endpoints.rotation_assertion_supported:
            headers[ROTATION_ATTEMPT_HEADER] = attempt_id

        auth_method = client_info.token_endpoint_auth_method
        if auth_method == "client_secret_post" and client_info.client_secret:
            data["client_secret"] = client_info.client_secret
        elif auth_method == "client_secret_basic" and client_info.client_secret:
            cid = quote(client_info.client_id, safe="")
            csecret = quote(client_info.client_secret, safe="")
            encoded = base64.b64encode(f"{cid}:{csecret}".encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"

        # WRITE-AHEAD by REQUEST EVENT HOOK, not here: the marker must exist
        # before the request can be on the wire, and must NOT exist before the
        # request is even handed over — the window between the pre-flight reads
        # and the client is where a kill used to quarantine a grant for an hour
        # over a request that was never built. See this function's docstring for
        # what the hook does NOT do: it fires BEFORE the transport, so a
        # cancellation in the pool wait, DNS, TCP or TLS still finds the marker
        # armed and the connect-phase class is unchanged (reviewer round 1,
        # R1-2). What the hook adds is the record for the log — the only thing
        # that can distinguish "httpx was handed the request" from "no request
        # was ever built" after the fact — and it fires exactly once per attempt.
        #
        # Bound to a local because the guard above is what proves the token is
        # there, and a closure does not inherit that narrowing.
        presented_refresh_token = tokens.refresh_token

        # A subsequent in-flight exchange supersedes a best-effort proactive
        # one, even if this new attempt fails locally before sending anything.
        _observe_refresh(None)
        sent: _SendKey | None = None

        async def _arm_send_marker(request: httpx.Request) -> None:
            nonlocal sent
            sent = storage.mark_send_unconfirmed(presented_refresh_token)
            send_state.send_started = True

        try:
            # ``read`` is the LATE GRACE, not the budget: a response that lands
            # after the awaiting connect has given up is still a rotation we
            # must not throw away. Connect/write/pool keep the budget, so a
            # server that never accepts the request still fails fast.
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(REFRESH_HTTP_TIMEOUT_S, read=REFRESH_LATE_RESPONSE_GRACE_S),
                event_hooks={"request": [_arm_send_marker]},
            ) as client:
                response = await client.post(token_endpoint, data=data, headers=headers)
        except (httpx.HTTPError, TimeoutError) as exc:
            # ``asyncio.timeout`` raises TimeoutError, which ``httpx.HTTPError``
            # does not cover; an exchange that overran its budget inside the
            # httpx call is handled exactly like a transport error. httpx's own
            # taxonomy decides whether the request ever reached the wire, which
            # is the difference between "no harm done" and "this token may be
            # gone" (see :func:`_refresh_request_never_sent`): guessing either
            # way is guessing about the family.
            never_sent = _refresh_request_never_sent(exc)
            # A local protocol error or a wait for a pool slot isn't evidence
            # that the provider was unreachable.
            if isinstance(
                exc,
                (
                    httpx.NetworkError,
                    httpx.RemoteProtocolError,
                    httpx.TimeoutException,
                    TimeoutError,
                ),
            ) and not isinstance(exc, httpx.PoolTimeout):
                _observe_refresh(ConnectionFailure("network"), None if never_sent else sent)
            if never_sent:
                storage.clear_send_unconfirmed()
                logger.info(
                    "MCP token refresh for %s could not reach the authorization server "
                    "(%s); the refresh token was never presented "
                    "[writer: locked refresh exchange]",
                    server_url,
                    type(exc).__name__,
                )
                # Its OWN outcome, not "failed": nothing was presented, so
                # nothing was refused. The user-visible text says "could not
                # be reached" instead of claiming an authorization server
                # rejected a request it never received (review round 2, minor
                # 1), and the manager composes that text from the code.
                return "unreachable"
            # SENT and never answered: the token may already be spent, so a
            # retry is exactly the reuse-detection POST. The request already
            # armed the marker, and this outcome is what makes the caller take
            # the honest non-POST path — strip the in-memory token and raise the
            # auth error that names the fresh sign-in, rather than pretending
            # this was a transient failure the manager can retry.
            logger.info(
                "MCP token refresh for %s got no answer after the request was sent "
                "(%s); this refresh token may already be spent, so it will not be "
                "presented again and the server needs a fresh sign-in "
                "[writer: locked refresh exchange]",
                server_url,
                type(exc).__name__,
            )
            return "unacknowledged"

        if response.status_code != 200:
            # Whether this answer resolves the send marker is a decision, not a
            # reflex: it is cleared only when the response is DEFINITIVE about
            # our token (a 200 we could parse, a parsed ``invalid_grant``, or a
            # failure that carries this server's explicit
            # ``X-MCP-Refresh-Rotation: not-committed`` assertion), and kept for
            # every answer that leaves the outcome unknown — every bare
            # ``5xx``/``429``, every 4xx that is not an ``invalid_grant``, and
            # every 503 whose body merely names ``temporarily_unavailable``.
            # Clearing it on any of those would let the next connect re-present
            # a token a provider may have spent before failing the response:
            # the reuse-detection POST that revokes the family this whole
            # mechanism exists to protect. See :func:`_answer_resolves_send_marker`
            # and :func:`_non_consumption_assertion`.
            code = _oauth_error_code(response.content) if response.status_code == 400 else None
            invalid_grant = code == "invalid_grant"
            failure = (
                ConnectionFailure("provider")
                if code == "temporarily_unavailable"
                else ConnectionFailure.from_http(response.status_code)
            )
            rotation_not_committed = _non_consumption_assertion(
                response,
                endpoint_url=token_endpoint,
                attempt_id=attempt_id,
                capability=bool(endpoints.rotation_assertion_supported),
            )
            if _answer_resolves_send_marker(
                response.status_code,
                invalid_grant=invalid_grant,
                rotation_not_committed=rotation_not_committed,
            ):
                storage.clear_send_unconfirmed()
                _observe_refresh(failure)
            else:
                _observe_refresh(failure, sent)
                logger.info(
                    "MCP token refresh for %s got HTTP %s, which does not prove the "
                    "presented refresh token was not consumed; the token will not be "
                    "presented again, so this server may need one fresh sign-in "
                    "[writer: locked refresh exchange]",
                    server_url,
                    response.status_code,
                )
            # A revoked-grant rejection is qualitatively different from a
            # transient one and must be logged as such: for a rotating provider
            # that runs refresh-token REUSE DETECTION (Notion), presenting an
            # already-rotated refresh token returns HTTP 400
            # {"error":"invalid_grant"} and revokes the ENTIRE token family,
            # logging out every session at once. When that happens the only
            # recovery is an interactive login, so the log names that action
            # instead of implying a retry will heal it. We never auto-retry here
            # regardless: returning "dead" lets the connect surface
            # McpAuthRequiredError, which the manager turns into a suspended
            # reconnect (see manager._reconnect's McpAuthRequiredError arm)
            # rather than hammering a dead grant.
            if invalid_grant:
                logger.info(
                    "MCP OAuth grant revoked for %s (invalid_grant); run /mcp login to "
                    "restore it",
                    server_url,
                )
                # Tombstone from HERE and nowhere else: this is the only site
                # that has proof (a PARSED ``invalid_grant`` body, never a bare
                # HTTP 400) that the grant itself is gone rather than the server
                # having a bad minute. Misclassifying a transient 400 would
                # permanently suppress refresh on a live grant until the user ran
                # an interactive login. The rejected token travels with the
                # marker so the write can check the grant has not moved on
                # without us — see :meth:`McpTokenStorage.mark_grant_dead`. The
                # lock is held here for all of it, which is what keeps that
                # compare-then-write window at the microseconds between the two
                # calls.
                storage.mark_grant_dead(rejected_refresh_token=tokens.refresh_token)
                return "dead"
            # Informational, not debug: a rejected refresh is the thing that
            # turns into a login prompt, so its cause belongs in the readable
            # log.
            logger.info(
                "MCP token refresh rejected for %s: HTTP %s", server_url, response.status_code
            )
            return "failed"
        try:
            new_tokens = OAuthToken.model_validate_json(response.content)
        except Exception:  # noqa: BLE001 — an unparseable token is a failed refresh
            # HTTP 200 with a body we cannot read is NOT a clean failure: the
            # server processed the exchange and rotated, and the new token is
            # unreadable, so the token in the store IS spent. The marker stays
            # armed rather than being cleared, because presenting that token
            # again is a definite double-spend — this is the one case the
            # "presented but never acknowledged" state describes exactly.
            logger.info(
                "MCP token refresh for %s returned HTTP 200 with an unusable body; the "
                "presented token is spent and will not be presented again — run "
                "/mcp reauth [writer: locked refresh exchange]",
                server_url,
            )
            return "unacknowledged"
        storage.clear_send_unconfirmed()

        # RFC 6749 §6: a refresh response may omit ``scope`` (unchanged) and
        # ``refresh_token`` (not rotated). Carry both forward so the persisted
        # row stays self-describing and can refresh again next time.
        if new_tokens.scope is None and tokens.scope is not None:
            new_tokens.scope = tokens.scope
        if new_tokens.refresh_token is None:
            new_tokens.refresh_token = tokens.refresh_token
        # The refresh path's OWN write, never ``set_tokens``: it is conditioned
        # on the grant this exchange was computed from and it never clears the
        # dead-grant marker (see :meth:`McpTokenStorage.store_refresh_result`).
        #
        # Its ``False`` is deliberately NOT branched on here. The exchange still
        # reports ``"refreshed"`` because the rotation was really obtained —
        # what did not land is our write of it — and giving the drop its own
        # outcome would change what every caller of this function switches on,
        # i.e. the refusal and marker path, which this change does not touch.
        # Instead the store's own INFO line carries the drop, and the row's
        # state stays honest on its own: it holds the presented (spent) token
        # with the write-ahead marker armed, so the next refresh refuses exactly
        # as it always did (reviewer round 1, R1-3).
        storage.store_refresh_result(new_tokens, presented_refresh_token=tokens.refresh_token)
        return "refreshed"
    finally:
        # The lock is released HERE, after the persist, whatever the outcome.
        # This is the ownership the connect transferred before its first await.
        if lock is not None:
            lock.release()


async def ensure_mcp_oauth_fresh(
    server_url: str,
    cfg: MCPServerConfig,
    store: StructuralAuthStore | None = None,
    *,
    resource_metadata_url: str | None = None,
) -> DiscoveredOAuthEndpoints | None:
    """Refresh a stored OAuth grant before connecting, race-free. Best-effort.

    Returns the discovered endpoints so the provider can be primed with them
    (``None`` when discovery failed and the SDK should fall back to its own
    defaults). This never opens a browser, and a failed REFRESH never raises:
    the stored token is simply left as-is, and the provider's non-interactive
    redirect handler is what converts the resulting grant attempt into an
    actionable :class:`McpAuthRequiredError` instead of a login tab. Lock
    ACQUISITION can still raise ``OSError`` (unwritable config dir, exhausted
    fds, the bounded Windows retry) — the manager's caller wraps this in a
    broad catch, and any new caller must do the same or accept the raise.

    ``cfg`` is checked via :func:`server_rejects_oauth`, so both Streamable
    HTTP (:class:`~local_operator.mcp.config.MCPHttpServerConfig`) and legacy
    SSE (:class:`~local_operator.mcp.config.MCPSseServerConfig`) remote
    transports participate in proactive refresh, while stdio and explicit
    non-OAuth configs return ``None`` immediately.

    The refresh is wrapped in a cross-process lock with a re-read after
    acquiring it, so only one of several concurrently STARTING sessions spends
    a rotating refresh token. Scope honestly stated: this function is one of
    three ways a refresh can start, and the other two — the in-flight
    coordinator an ``async_auth_flow`` runs before every request, and the
    401-recovery refresh — also take this lock and re-read under it. What is
    NOT covered is another PROCESS that never takes it: a completed interactive
    login persists its tokens through the SDK's own ``set_tokens``, which does
    not lock, so a writer racing one of these refreshes can still lose its
    rotation on the narrow window between our read and our write.

    A grant previously rejected with ``invalid_grant`` short-circuits before the
    lock is taken: see :data:`GRANT_DEAD_AT_KEY`.
    """
    if server_rejects_oauth(cfg):
        return None
    storage = McpTokenStorage(server_url, store)
    # A fixed client may already know the challenge's resource_metadata URL.
    # Carry it through cold-start refresh: the SDK only sees a 401 *after*
    # this point, and its default discovery URLs intentionally drop queries.
    endpoints = (
        await discover_oauth_endpoints(server_url, resource_metadata_url=resource_metadata_url)
        if resource_metadata_url
        else await discover_oauth_endpoints(server_url)
    )

    # Radient Cloud refresh custody (design §4.6.2, S3): while an active
    # refresh_custody lease exists for this server, the lease service is the ONE
    # refresher. The local refresh path must not spend the refresh token here;
    # `_build_oauth_auth` wires a custody bearer instead (the /bearer route).
    from local_operator.remote_compute.credential_lease_custody import (
        custody_active_for_key,
    )

    if custody_active_for_key(f"mcp:{server_url}"):
        return endpoints

    if _stored_token_is_fresh(storage, await storage.get_tokens()):
        return endpoints

    if storage.grant_is_dead():
        # Suppress BEFORE the lock: a grant the server already rejected must
        # cost neither a lock acquire nor a token POST. Re-spending it is what
        # revokes the whole token family on a reuse-detecting provider (see
        # GRANT_DEAD_AT_KEY). Endpoints are still returned so the connect
        # proceeds to the point where it raises McpAuthRequiredError, which the
        # manager renders as the actionable "run /mcp reauth" toast.
        #
        # Logged at INFO once per CONNECT, not once per process: this is reached
        # from _connect_server, which also serves auto-reconnect and /mcp login,
        # so a server that reconnects logs it again. That is bounded rather than
        # a storm — _reconnect's McpAuthRequiredError arm abandons auto-reconnect
        # instead of retrying — and INFO is deliberate: silence would read as
        # "fixed" when it means "suppressed", and the operator still owes an
        # interactive login. Plain logger.info also means it reaches CLI and
        # headless hosts, not only the TUI's toast surface.
        logger.info(
            "MCP OAuth grant for %s is known-dead (invalid_grant); skipping refresh "
            "-- run /mcp reauth to restore it",
            server_url,
        )
        return endpoints

    tokens = await storage.get_tokens()
    if (
        endpoints is None
        or await storage.get_client_info() is None
        or tokens is None
        or not tokens.refresh_token
    ):
        return endpoints

    async with _oauth_refresh_lock(server_url) as lock:
        if not lock:
            # The bounded acquire gave up, so we cannot claim exclusivity and
            # must not spend the rotating refresh token on a guess. Skip the
            # PROACTIVE refresh and connect anyway: this function does not leak
            # an unlocked POST on its own, because the provider's
            # ``async_auth_flow`` always runs the in-flight coordinator before
            # it delegates to the SDK — and that coordinator refuses to fall
            # through to the SDK's unlocked ``_refresh_token``
            # (:class:`McpRefreshContendedError`). A skipped optimisation costs
            # a round trip; blocking the connect costs the whole session.
            return endpoints
        # The exchange re-reads the store UNDER this lock (and takes the release
        # over: see :func:`_refresh_oauth_token_locked`). Handing it the lock we
        # already hold is what keeps a cancelled or over-budget connect from
        # freeing it while the POST is still on the wire.
        outcome = await _refresh_oauth_token_locked(
            server_url, storage, endpoints, lock=lock, peer_refresh_is_success=True
        )
        if outcome in (
            "contended",
            "overran",
            "failed",
            "unreachable",
            "unacknowledged",
            "unsent",
        ):
            # Best-effort by contract: the connect proceeds and re-reads under
            # the lock on its next attempt. Each refusal already logged its own
            # reason at INFO, naming that writer — no second line here, because
            # a duplicate would read as a second failure.
            logger.debug("MCP proactive refresh for %s ended %r", server_url, outcome)
    return endpoints


def _is_canonical_radient_hosted_mcp_url(server_url: str) -> bool:
    """Whether ``server_url`` is the exact canonical Radient Hosted MCP endpoint.

    Auto-selecting ``lop-mcp`` must only fire on the exact canonical HTTPS
    endpoint (``https://api.radienthq.com/mcp`` or explicit ``:443``), never on
    non-HTTPS URLs, lookalike hosts, userinfo tricks, non-443 or zero-padded
    ports, subpaths (``/mcp/``, ``/mcp/guard``), or URLs carrying queries,
    fragments, whitespace, non-ASCII, or control characters that ``urlsplit``
    silently strips.
    """
    if not isinstance(server_url, str) or not server_url:
        return False
    if any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in server_url):
        return False
    if "?" in server_url or "#" in server_url:
        return False
    try:
        parsed = urlsplit(server_url)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.hostname is None or parsed.hostname.lower() != "api.radienthq.com":
        return False
    if port not in (None, 443):
        return False
    # Exact canonical netloc rejects empty ports (``:``), leading-zero ports
    # (``:0443``), underscore-separated ints (``:4_43``), and userinfo forms.
    if parsed.netloc.lower() not in ("api.radienthq.com", "api.radienthq.com:443"):
        return False
    if parsed.path != "/mcp":
        return False
    return parsed.query == "" and parsed.fragment == ""


def _is_lop_mcp_compatible_redirect(redirect_uri: str) -> bool:
    """Whether ``redirect_uri`` matches the loopback callback shape ``lop-mcp`` allows.

    Radient's pre-registered ``lop-mcp`` public client accepts HTTP loopback
    callbacks on ``127.0.0.1`` or ``[::1]`` with an explicit canonical port and
    exact path ``/callback``. Any custom host (including ``localhost``), custom
    path, missing/zero/zero-padded port, userinfo, query, fragment, whitespace,
    non-ASCII, or control character falls back to standard DCR.
    """
    if not isinstance(redirect_uri, str) or not redirect_uri:
        return False
    if any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in redirect_uri):
        return False
    if "?" in redirect_uri or "#" in redirect_uri:
        return False
    try:
        parsed = urlsplit(redirect_uri)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.hostname not in ("127.0.0.1", "::1"):
        return False
    if port is None or not (1 <= port <= 65535):
        return False
    # Exact canonical netloc rejects leading-zero ports (``:033441``),
    # non-canonical IPv6 literals, empty ports, and userinfo forms.
    if parsed.netloc not in (f"127.0.0.1:{port}", f"[::1]:{port}"):
        return False
    if parsed.path != "/callback":
        return False
    return parsed.query == "" and parsed.fragment == ""


def _should_auto_pin_lop_mcp(
    server_url: str,
    cfg: MCPServerConfig,
    redirect_uri: str,
) -> bool:
    """Whether ``cfg`` at ``server_url`` is eligible to auto-select ``lop-mcp``."""
    auth = cfg.auth
    oauth = cfg.oauth
    client_secret = (auth.client_secret if auth is not None else None) or (
        oauth.client_secret if oauth is not None else None
    )
    if client_secret:
        return False
    if not (
        _is_canonical_radient_hosted_mcp_url(server_url)
        and _is_lop_mcp_compatible_redirect(redirect_uri)
    ):
        return False
    configured_client_id = (auth.client_id if auth is not None else None) or (
        oauth.client_id if oauth is not None else None
    )
    return not configured_client_id or configured_client_id.startswith("mcp_dcr_")


@functools.lru_cache(maxsize=1)
def _scope_pinned_client_metadata_cls() -> type[Any]:
    """Cached ``OAuthClientMetadata`` subclass pinning explicit ``auth.scope`` on 401.

    In ``mcp`` SDK 2.3.0, ``OAuthClientProvider._auth_flow`` Step 3
    unconditionally runs ``self.context.client_metadata.scope = challenged_scope``
    on ``401`` BEFORE Step 4 serializes ``client_metadata`` into RFC 7591
    ``POST /register`` (DCR) and Step 5 builds ``GET /authorize``. Intercepting
    the ``scope`` attribute write here preserves the operator's explicit
    ``auth.scope`` across Step 3, Step 4 DCR, Step 5 authorization, and any
    failure unwind, while still allowing SEP-2350 ``403 insufficient_scope``
    step-up scope unions whenever :data:`_ACTIVE_AUTH_TRIGGER` marks
    ``"step_up"`` for this metadata object.
    """
    from mcp.shared.auth import OAuthClientMetadata

    class _ScopePinnedClientMetadata(OAuthClientMetadata):
        _pinned_scope: str | None = PrivateAttr(default=None)

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "scope":
                private = object.__getattribute__(self, "__pydantic_private__")
                pinned = private.get("_pinned_scope") if private else None
                if pinned is not None:
                    active = _ACTIVE_AUTH_TRIGGER.get()
                    is_step_up = active is not None and active[0] is self and active[1] == "step_up"
                    if not is_step_up:
                        super().__setattr__(name, pinned)
                        return
            super().__setattr__(name, value)

    return _ScopePinnedClientMetadata


def _build_client_metadata(
    *,
    redirect_uri: str,
    scope: str | None,
    client_secret: str | None,
) -> Any:
    """Build ``OAuthClientMetadata`` (scope-pinned when explicit ``scope`` is set)."""
    from mcp.shared.auth import OAuthClientMetadata

    common_kwargs: dict[str, Any] = {
        "client_name": "local-operator",
        "redirect_uris": [AnyUrl(redirect_uri)],
        "scope": scope,
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "client_secret_post" if client_secret else "none",
    }
    if scope is None:
        return OAuthClientMetadata(**common_kwargs)
    pinned_cls = _scope_pinned_client_metadata_cls()
    metadata = pinned_cls(**common_kwargs)
    metadata._pinned_scope = scope
    return metadata


def _configured_oauth_scope(cfg: MCPServerConfig) -> str | None:
    """Explicitly configured ``auth.scope`` string (trimmed), or ``None`` if unset/blank.

    ``scope`` is an extra-allowed field on ``auth``, so it lives in
    ``model_extra`` rather than a declared attribute. Blank or non-string values
    read as ``None`` so standard PRM scope discovery runs unchanged.
    """
    auth = cfg.auth
    if auth is None or not auth.model_extra:
        return None
    raw_scope = auth.model_extra.get("scope")
    if not isinstance(raw_scope, str):
        return None
    trimmed = raw_scope.strip()
    return trimmed or None


def _resolve_redirect_uri(cfg: MCPServerConfig) -> str:
    """The loopback redirect URI a config's ``oauth`` block resolves to.

    Shared by :func:`wire_oauth_auth` (which advertises it in the client
    metadata) and :func:`build_oauth_provider` (which binds the flow's
    listener to it): the two MUST agree, or the provider redirects the
    browser to an address nothing is serving.
    """
    oauth = cfg.oauth
    callback_port = (oauth.callback_port if oauth is not None else None) or DEFAULT_CALLBACK_PORT
    callback_path = (oauth.callback_path if oauth is not None else None) or DEFAULT_CALLBACK_PATH
    if not callback_path.startswith("/"):
        callback_path = f"/{callback_path}"
    return (oauth.redirect_uri if oauth is not None else None) or (
        f"http://127.0.0.1:{callback_port}{callback_path}"
    )


def wire_oauth_auth(
    server_url: str,
    cfg: MCPServerConfig,
    store: StructuralAuthStore | None = None,
    *,
    interactive: bool = True,
    flow: LoopbackAuthFlow | None = None,
) -> dict[str, Any]:
    """Build ``OAuthClientProvider`` kwargs for one server.

    ``cfg`` is the server's :class:`~local_operator.mcp.config.MCPServerConfig`
    (its ``auth`` / ``oauth`` blocks supply client identity and callback
    knobs). Returns a dict suitable for ``OAuthClientProvider(**kwargs)``:

    - ``server_url``: the MCP server URL (resource indicator base);
    - ``client_metadata``: PKCE authorization-code client, redirect URI
      ``http://127.0.0.1:{callback_port or DEFAULT_CALLBACK_PORT}``
      ``{callback_path or /callback}`` (PKCE itself is automatic inside the
      SDK);
    - ``storage``: a :class:`McpTokenStorage` bound to ``store``; a config
      ``client_id`` pre-seeds the client registration so DCR is skipped
      (MCP-11);
    - ``redirect_handler`` / ``callback_handler``: the two halves of one
      :class:`LoopbackAuthFlow`, which listens on that redirect URI for the
      duration of the grant (see the module docstring). Callers that need
      the flow itself — :func:`build_oauth_provider` does, for the manager's
      abandoned-grant check — pass their own via ``flow``; the dict returned
      here stays exactly the SDK's kwargs so it can be splatted straight
      into ``OAuthClientProvider``.

    ``interactive`` controls whether the flow may open a browser. Ordinary
    session startup and auto-reconnects pass ``False`` so an unrefreshable
    grant surfaces as :class:`McpAuthRequiredError` instead of popping a login
    tab; only an explicit ``/mcp login`` runs interactive.

    The returned dict is constructed eagerly but imports ``mcp`` lazily inside
    so config-only code paths never touch the SDK.
    """
    auth = cfg.auth
    oauth = cfg.oauth

    redirect_uri = _resolve_redirect_uri(cfg)

    # Scopes: explicit `scope` on the auth block — an extra-allowed field, so
    # it lives in ``model_extra`` rather than being declared — else none (the
    # server advertises them via protected-resource metadata).
    scope = _configured_oauth_scope(cfg)

    client_secret = (auth.client_secret if auth is not None else None) or (
        oauth.client_secret if oauth is not None else None
    )

    client_metadata = _build_client_metadata(
        redirect_uri=redirect_uri,
        scope=scope,
        client_secret=client_secret,
    )

    storage = McpTokenStorage(server_url, store)

    # A configured client_id is pinned: pre-seed it so the SDK skips dynamic
    # client registration (MCP-11). DCR would mint a fresh client whose
    # redirect URI need not match what the provider registered, which breaks
    # pinned-redirect providers outright.
    configured_client_id = (auth.client_id if auth is not None else None) or (
        oauth.client_id if oauth is not None else None
    )
    if (
        _is_canonical_radient_hosted_mcp_url(server_url)
        and _is_lop_mcp_compatible_redirect(redirect_uri)
        and not client_secret
    ):
        if configured_client_id == RADIENT_HOSTED_MCP_CLIENT_ID:
            storage.seed_client_info(
                RADIENT_HOSTED_MCP_CLIENT_ID,
                None,
                issuer=RADIENT_HOSTED_MCP_ISSUER,
            )
        elif not configured_client_id or configured_client_id.startswith("mcp_dcr_"):
            # Never overwrite client_info to lop-mcp while a live grant for
            # another client (e.g. an active mcp_dcr_* grant) exists on disk,
            # on BOTH interactive=False and interactive=True — doing so creates
            # a split-brain (client_id=lop-mcp, tokens=mcp_dcr_*) row whose
            # refresh is rejected with invalid_grant. On interactive=True with
            # an already-dead grant, atomically clear the dead tokens/markers
            # alongside seeding lop-mcp; live grants that later fail refresh
            # migrate in-memory during interactive 401 re-authorization.
            if storage.has_grant_for_other_client(RADIENT_HOSTED_MCP_CLIENT_ID):
                if interactive and storage.grant_is_dead():
                    storage.replace_dead_grant_with_client_info(
                        RADIENT_HOSTED_MCP_CLIENT_ID,
                        None,
                        issuer=RADIENT_HOSTED_MCP_ISSUER,
                    )
            else:
                storage.seed_client_info(
                    RADIENT_HOSTED_MCP_CLIENT_ID,
                    None,
                    issuer=RADIENT_HOSTED_MCP_ISSUER,
                )
        else:
            storage.seed_client_info(configured_client_id, client_secret)
    elif configured_client_id:
        storage.seed_client_info(configured_client_id, client_secret)

    if flow is None:
        flow = LoopbackAuthFlow(redirect_uri, server_url=server_url, interactive=interactive)
    return {
        "server_url": server_url,
        "client_metadata": client_metadata,
        "storage": storage,
        "redirect_handler": flow.redirect_handler,
        "callback_handler": flow.callback_handler,
    }


def _make_refresh_coordinating_provider(
    kwargs: dict[str, Any],
    *,
    server_url: str,
    storage: "McpTokenStorage",
    endpoints: DiscoveredOAuthEndpoints | None,
    leaving: Callable[[], bool] | None = None,
    auto_pin_lop_mcp: bool = False,
    interactive: bool = True,
) -> Any:
    """An ``OAuthClientProvider`` whose in-flow refresh is race-free across processes.

    Why this subclass exists: the SDK loads the stored tokens ONCE in
    ``_initialize`` and never re-reads storage afterwards, and its in-flow
    refresh (``async_auth_flow`` -> ``_refresh_token``) spends whatever refresh
    token that first read put in memory, under NO cross-process lock. That is
    fine for a token that expires and is refreshed once. It is destructive for a
    provider that ROTATES its refresh token on every use (Notion: an 8-hour
    access token plus a rotating refresh token) the moment more than one
    local-operator process is alive: this harness runs one process per cmux
    workspace, so several long-lived sessions cross the same 8-hour boundary
    still holding the same in-memory refresh token from when they booted. They
    each POST it; the authorization server rotates; the first wins and every
    other session's brand-new token is already dead. The SDK then
    ``clear_tokens()`` and the next request opens a FULL browser grant — the
    "Notion logged out again" the user sees, several times a day.

    :func:`ensure_mcp_oauth_fresh` already closes this race for the STARTUP
    refresh with a cross-process file lock and a re-read under it; its own
    docstring notes that the SDK's in-flow refresh is the remaining unlocked
    path. This subclass extends the same guard to that path: before the SDK
    would refresh, it re-reads the persisted token under
    :func:`_oauth_refresh_lock` and, if a sibling process already rotated it,
    ADOPTS the fresh token into the context and skips the refresh entirely.
    Only when the store still holds an expiring token does exactly one process
    perform the exchange — against the discovered endpoint, so a provider whose
    token endpoint is not ``<server_base>/token`` (Datadog) refreshes rather
    than 404-ing into a browser grant.

    The invariant, enforced on EVERY path: the SDK's own (unlocked)
    ``_refresh_token`` must never run with an in-memory refresh token older than
    what storage holds. With no discovered ``endpoints`` (metadata discovery
    failed at startup) the coordinator no longer falls through to that unlocked
    refresh — it synthesizes the SDK's own fallback token endpoint
    (``<scheme>://<netloc>/token``) and performs the exchange UNDER THE LOCK
    with a fresh re-read, so even without discovery a stale boot-time refresh
    token is never presented a second time. Presenting one to a reuse-detecting
    provider (Notion) is what returns ``invalid_grant`` and revokes the whole
    token family. If the coordinated refresh itself raises, a final under-lock
    re-read still adopts the freshest persisted token before the SDK runs, so
    the invariant survives the exception fall-through too.

    The subclass additionally intercepts the FIRST 401 the resource server
    returns for the original request. The coordination step above only fires
    when the loaded token is within the refresh lead, but a rotating provider
    (Notion) revokes every previously issued access token when a sibling
    refreshes — so a session can hold a locally-valid, server-side-revoked token
    that sails past coordination and gets a 401. Before that 401 reaches the
    SDK's full browser-authorization branch, the flow re-reads under the lock
    and, if a peer's different token is already there, adopts it and re-sends
    the request once. See ``async_auth_flow`` for the bound and the pass-through
    rule for genuinely dead grants.
    """
    from mcp.client.auth import OAuthClientProvider
    from mcp.client.auth.utils import extract_field_from_www_auth

    class _RefreshCoordinatingOAuthProvider(OAuthClientProvider):
        # Bound on the re-read/refresh interception: a stuck lock acquisition or
        # a hung endpoint must not park an authenticated request forever. The
        # file lock is only ever held for one token POST plus the SQLite read,
        # and that POST is bounded in TOTAL wall time by the ``asyncio.timeout``
        # in ``_refresh_oauth_token_locked`` (httpx's own per-operation timeout
        # does not bound a dribbling response), so a peer that legitimately
        # holds it clears well inside this bound. Overrunning it means a leaked
        # lock, and degrading to the SDK's own refresh is strictly better than
        # blocking the request.
        _refresh_coord_server_url = server_url
        _refresh_coord_storage = storage
        _refresh_coord_endpoints = endpoints
        _auto_pin_lop_mcp = auto_pin_lop_mcp
        _interactive = interactive

        #: The teardown gate, consulted before ANY exchange this provider could
        #: start (see :meth:`_is_leaving`), so a session on its way out cannot
        #: become the party that spends a rotating refresh token. Set on the
        #: INSTANCE below rather than as a class attribute like its siblings
        #: above: a plain function in a class body is a descriptor, so reading it
        #: back through ``self`` would bind it as a method and call it with
        #: ``self`` — a TypeError inside the auth flow, which httpx2 reports as
        #: a connection failure rather than as the bug it is. ``httpx2`` is not a
        #: typo: this is the SDK's auth flow, and the SDK runs its transports and
        #: its OAuth flow on that own-name distribution (``mcp`` declares
        #: ``Requires-Dist: httpx2>=2.5.0``), whereas this module's own token POST
        #: uses the ``httpx`` it imports for itself. See ``_CHATTY_WIRE_CLIENTS``
        #: in ``local_operator/logger.py``, which pins both for the same reason.
        _refresh_coord_leaving: "Callable[[], bool] | None"

        @staticmethod
        def _classify_auth_trigger(response: Any) -> Literal["401", "step_up"] | None:
            """Classify a response entering SDK auth handling as ``401`` or ``step_up``."""
            if response is None:
                return None
            if response.status_code == 401:
                return "401"
            if (
                response.status_code == 403
                and extract_field_from_www_auth(response, "error") == "insufficient_scope"
            ):
                return "step_up"
            return None

        async def _handle_token_response(self, response: Any) -> None:
            # This SDK method is the authorization-code token response, NOT its
            # _refresh_token path. Let the SDK validate status/body before its
            # normal storage callback can persist a receipt. Read raw scope
            # first: the SDK fills omitted scope from requested scopes, which is
            # not independent evidence of a server-returned grant scope.
            await response.aread()
            try:
                body = response.json()
            except ValueError:
                body = {}
            scope = body.get("scope") if isinstance(body, dict) else None
            # Fence by the actual exchange too: if a future SDK routes another
            # grant type here, or loses the request binding, attribution stays
            # unknown rather than guessing from a private method's name.
            try:
                grant_type = parse_qs(response.request.content.decode()).get("grant_type", [])
            except (AttributeError, RuntimeError, UnicodeDecodeError, ValueError):
                grant_type = []
            receipt = _NATIVE_GRANT_RESPONSE.set(
                {
                    "resource_url": server_url,
                    "kind": "native",
                    "scopes_known": isinstance(scope, str),
                }
                if grant_type == ["authorization_code"]
                else None
            )
            active_promoted = _ACTIVE_PROMOTED_CLIENT_INFO.get()
            persist_promoted = (
                grant_type == ["authorization_code"]
                and active_promoted is not None
                and active_promoted[0] == server_url
                and self.context.client_info is active_promoted[1]
            )
            promoted_write_token = (
                _PENDING_PROMOTED_CLIENT_INFO.set(
                    (server_url, active_promoted[1].model_dump(mode="json"))
                )
                if persist_promoted and active_promoted is not None
                else None
            )
            try:
                await super()._handle_token_response(response)
                if persist_promoted and active_promoted is not None:
                    active_promoted[2][0] = True
            finally:
                if promoted_write_token is not None:
                    _PENDING_PROMOTED_CLIENT_INFO.reset(promoted_write_token)
                _NATIVE_GRANT_RESPONSE.reset(receipt)

        def _is_leaving(self) -> bool:
            """Whether the owner of this provider is tearing down.

            A per-provider predicate rather than a module global on purpose: the
            server facade hosts several sessions in ONE process, and a global
            would let the first session's teardown suppress every other
            session's refreshes. The predicate is supplied by whoever created
            the provider and lives exactly as long as the provider does.
            """
            predicate = self._refresh_coord_leaving
            return bool(predicate()) if predicate is not None else False

        def _custody_holds_refresh(self) -> bool:
            """Whether Radient Cloud holds refresh custody for this MCP grant (S3).

            The registry is written by a separate CLI process, so a provider built
            before custody was activated must consult it on EVERY refresh path —
            the lease service is the single refresher while custody is active.
            """
            try:
                from local_operator.remote_compute.credential_lease_custody import (
                    custody_active_for_key,
                )

                return custody_active_for_key(f"mcp:{self._refresh_coord_server_url}")
            except Exception:  # noqa: BLE001 — a missing seam keeps the local path
                return False

        async def _coordinate_inflight_refresh(self) -> None:
            """Refresh within the shared lead window, before sending the request.

            Outside the lead, do not even acquire the lock or read storage:
            connected requests must not pay an extra round trip for fresh tokens.
            Actual expiry still governs refusals if an early attempt fails.
            """
            ctx = self.context
            if (
                _token_is_fresh(ctx.current_tokens, ctx.token_expiry_time)
                or not ctx.can_refresh_token()
            ):
                return
            # Capture before ANY await: another request shares this context and
            # can adopt a rotation while we wait for the cross-process lock.
            previous_access = getattr(ctx.current_tokens, "access_token", None)
            if ctx.is_token_valid() and ctx.token_expiry_time is not None:
                # Early refresh must not consume the remaining access validity.
                # Bound ALL waits (including exception-path lock reacquisition)
                # to 250ms or half the remaining validity, whichever is less.
                # Cancellation already detaches an on-wire exchange, retaining
                # its lock until persistence; only this request stops waiting.
                remaining = ctx.token_expiry_time - time.time()
                if remaining <= 0:
                    return
                try:
                    async with asyncio.timeout(min(_EARLY_REFRESH_WAIT_BUDGET_S, remaining / 2)):
                        await self._coordinate_refresh_attempt(previous_access)
                except TimeoutError:
                    return
            else:
                await self._coordinate_refresh_attempt(previous_access)

        async def _coordinate_refresh_attempt(self, previous_access: str | None) -> None:
            """Coordinate under the caller's early-validity budget, if any."""
            ctx = self.context
            if self._custody_holds_refresh():
                # Single refresher (design §4.6.2, S-2): Radient Cloud holds the
                # refresh token, so this provider must not spend it. Stripping the
                # in-memory refresh token is load-bearing — the SDK's own unlocked
                # refresh would otherwise POST it.
                logger.info(
                    "MCP in-flight refresh suppressed for %s: Radient Cloud holds refresh "
                    "custody [writer: custody gate]",
                    self._refresh_coord_server_url,
                )
                self._strip_in_memory_refresh_token(ctx)
                return
            if self._is_leaving():
                # THE TEARDOWN GATE, and the reason the credential store can now
                # outlive the MCP teardown. The SDK runs this same auth flow for
                # its session-terminate DELETE, so teardown itself enters here
                # whenever the in-memory token is expired — which is exactly the
                # state the short-token servers are in at most boots. Before this
                # change that POST failed closed only by ACCIDENT — a closed store
                # made the exchange report "unsent" (the "held nothing to present"
                # line in the fleet log) — and once the store stays open past the
                # teardown, leaving this ungated turns a process that is already
                # exiting into the one party that spends the refresh token: a
                # rotation whose response nothing will be alive to persist. So:
                # strip the token (the SDK's own unlocked refresh must not run
                # either — same load-bearing strip as the dead-grant arm below) and
                # return, which sends a non-interactive flow to its actionable auth
                # error instead of the wire. Inside the early-refresh lead an
                # actually valid token must still go out, unchanged: teardown
                # wins over proactive rotation, not over authenticated requests.
                logger.info(
                    "MCP in-flight refresh suppressed for %s: this session is "
                    "tearing down, so no token POST is made and no send marker is "
                    "armed [writer: refresh leaving gate]",
                    self._refresh_coord_server_url,
                )
                if not ctx.is_token_valid():
                    self._strip_in_memory_refresh_token(ctx)
                return
            if self._refresh_coord_storage.grant_is_dead():
                # Same suppression as ensure_mcp_oauth_fresh, before the lock.
                # Debug rather than info: the startup path already logged the
                # actionable reauth line for this connect, and this site can run
                # per request.
                logger.debug(
                    "MCP in-flight refresh skipped for %s: grant is known-dead",
                    self._refresh_coord_server_url,
                )
                # STRIPPING HERE IS LOAD-BEARING, not a tidy-up: returning from
                # this coroutine falls through to the SDK's own UNLOCKED
                # _refresh_token, which reads ctx.current_tokens directly and
                # would POST the very token the authorization server already
                # rejected — the family-revoking request this whole subsystem
                # exists to prevent. Suppressing OUR refresh without dropping
                # the token therefore removes the harmless POSTs and keeps the
                # harmful one, which is strictly worse than not suppressing at
                # all, because it also looks fixed.
                #
                # This branch is the STEADY STATE: boot 1 writes the tombstone
                # and takes the "dead" arm below (which strips for the same
                # reason); every boot after it arrives here instead. Measured at
                # the wire before this strip existed: 1 SDK POST on every one of
                # 5 already-tombstoned boots.
                #
                # Dropping the in-memory refresh token makes can_refresh_token()
                # read False, so the SDK skips its refresh branch and goes to
                # the authorization branch, which our non-interactive redirect
                # handler turns into an actionable McpAuthRequiredError.
                # A dead refresh grant does not itself expire the access token;
                # retain usable access until its actual deadline, as on failures.
                if not ctx.is_token_valid():
                    self._strip_in_memory_refresh_token(ctx)
                return
            outcome: RefreshOutcome | None = None
            try:
                async with _oauth_refresh_lock(self._refresh_coord_server_url) as lock:
                    # Re-read under the lock: a sibling process may have rotated
                    # the token while we waited. Adopting its result is what
                    # turns a double-spend into a no-op.
                    await self._resync_from_store(ctx)
                    if _token_is_fresh(ctx.current_tokens, ctx.token_expiry_time) or (
                        ctx.is_token_valid()
                        and ctx.current_tokens is not None
                        and ctx.current_tokens.access_token != previous_access
                    ):
                        # A peer's rotation is authoritative even if its new
                        # access token is itself inside the lead (short-lived
                        # grants): adopt it without immediately spending again.
                        return
                    if not lock:
                        # No exclusivity, so nothing may be presented — not even
                        # by the exchange, whose whole contract is that the
                        # caller hands it a HELD lock. The refusal below decides
                        # what the user sees; the exchange is never entered, so a
                        # refusal costs zero POSTs.
                        outcome = "contended"
                    else:
                        # The invariant this whole block exists to guarantee: the
                        # SDK's own ``_refresh_token`` must NEVER run with an
                        # in-memory refresh token older than the one in storage.
                        # The SDK loads the token once at ``_initialize`` and
                        # spends it unlocked; a sibling that rotated it in
                        # between leaves us holding a stale refresh token, and
                        # presenting that to a reuse-detecting provider (Notion)
                        # returns ``invalid_grant`` and revokes the ENTIRE token
                        # family — logging out every session at once. So we
                        # always perform the refresh ourselves, UNDER THE LOCK,
                        # with a fresh re-read; the SDK's unlocked path is never
                        # reached with a stale token.
                        endpoints = self._refresh_coord_endpoints
                        if endpoints is None:
                            # Discovery failed at startup, but we must still
                            # refresh under the lock rather than fall through to
                            # the SDK's UNLOCKED refresh (which would spend the
                            # possibly-stale boot-time token and risk the family
                            # revocation above). Synthesize the exact endpoint the
                            # SDK itself would fall back to
                            # (``<scheme>://<netloc>/token``) so the locked,
                            # re-reading refresh targets the same URL the unlocked
                            # path would have.
                            endpoints = _fallback_endpoints_for(self._refresh_coord_server_url)
                        # The exchange re-reads the store UNDER this lock and
                        # takes the release over before its first await, so the
                        # token it spends is the one on disk at the moment of the
                        # POST — not the one this read saw — and no waiter's
                        # cancellation or timeout can free the lock while that
                        # POST is on the wire.
                        outcome = await _refresh_oauth_token_locked(
                            self._refresh_coord_server_url,
                            self._refresh_coord_storage,
                            endpoints,
                            lock=lock,
                        )
            except Exception:  # noqa: BLE001 — coordination is best-effort
                # A failed re-read/refresh must never break the request. But we
                # must NOT let the SDK's unlocked refresh then spend a stale
                # boot-time token: re-read storage one final time and overwrite
                # the in-memory token with whatever is persisted, so whatever the
                # SDK spends next is at least the freshest stored refresh token,
                # never an older one a sibling already rotated away. This upholds
                # the same invariant on the exception fall-through path (a
                # transient store error, an unexpected raise) as the success path
                # does.
                logger.debug(
                    "MCP in-flight refresh coordination failed for %s",
                    self._refresh_coord_server_url,
                    exc_info=True,
                )
                await self._adopt_freshest_stored_token(ctx)
                # NOT "failed". This arm is a LOCAL failure — a re-read that
                # raised, a lock that could never be taken, an unexpected raise —
                # so nothing here knows what a server did or did not answer, and
                # the endpoint copy would blame one for a request that may never
                # have gone out (review round 3, M2).
                outcome = "unattributed"
            # The OUTCOMES are decided out here, deliberately: a refusal is a
            # DECISION, not a failure, and raising it inside the ``try`` above
            # would let the ``except Exception`` arm swallow it — which would put
            # the SDK's unlocked refresh back on the wire, the one thing this
            # method exists to prevent.
            #
            # Compare explicitly: every member is a truthy string, so a
            # ``if outcome:`` here would invert these branches silently and
            # pyright would not catch it.
            if outcome == "refreshed":
                await self._resync_from_store(ctx)
            elif outcome == "dead":
                # The one POST that actually revokes the token family is the
                # replay; returning here still falls through to the SDK's own
                # UNLOCKED _refresh_token, which would spend the token the
                # authorization server just rejected. Dropping the in-memory
                # refresh token makes the SDK's can_refresh_token() read False,
                # so it skips its refresh branch entirely and goes to the
                # authorization branch — which our non-interactive redirect
                # handler already turns into an actionable McpAuthRequiredError.
                # Same user-visible outcome, one fewer family-revoking POST.
                if not ctx.is_token_valid():
                    self._strip_in_memory_refresh_token(ctx)
            elif outcome == "unacknowledged":
                # A token that was presented (or may have been) and never
                # acknowledged must not be presented again: that is the
                # reuse-detection POST. Its marker quarantines the refresh
                # token, NOT a still-valid access token: an early failure must
                # leave the resource request usable without a reauth prompt.
                # Keep the marker intact; the locked exchange will refuse any
                # later refresh POST of that protected token as before.
                if not ctx.is_token_valid():
                    self._refuse_unconfirmed_exchange(ctx)
            elif outcome in ("contended", "overran", "failed", "unreachable", "unsent"):
                self._refuse_unlocked_refresh(ctx, outcome)
            # POST-CONDITION, in ONE place so no exit path can miss it: we are
            # about to return into ``async_auth_flow``, whose very next act is to
            # hand the context to the SDK's ``async_auth_flow``. If the token is
            # still invalid AND still refreshable at that point, the SDK will
            # POST its in-memory refresh token with no lock and no re-read — the
            # unlocked spend this whole method exists to prevent. Refuse instead.
            #
            # ``"unattributed"`` is the default reason rather than the endpoint
            # code: this arm is reached when the exchange ran (or could not be
            # attributed to a single cause) and left nothing usable, and NOTHING
            # here establishes that a server answered us — the endpoint code's
            # "the server returned no token" is a claim about a request that may
            # never have gone out (review round 3, M2). The endpoint code is
            # carried EXPLICITLY by the one outcome that did get an answer.
            self._refuse_unlocked_refresh(ctx, "unattributed")

        def _refuse_unlocked_refresh(self, ctx: Any, outcome: str = "unattributed") -> None:
            """Never hand the SDK an in-memory refresh token we failed to refresh.

            The post-condition of :meth:`_coordinate_inflight_refresh`, called
            once at the end so no exit path can skip it. Reaching here with an
            invalid-but-refreshable context means coordination did not produce
            a working token this time (the lock was unavailable, the exchange
            overran the connect's budget, the row held nothing it could present,
            the server answered without a usable token, or our own re-read/lock
            handling raised). The parameter DEFAULTS to the unattributed reason
            for the last of those: a caller that forgets to pass one gets the
            honest generic rather than the endpoint wording, which asserts
            something about a server it has not established.
            ``async_auth_flow`` returns straight into the SDK's own flow at that
            point, and the SDK's ``_refresh_token`` POSTs
            ``ctx.current_tokens.refresh_token`` DIRECTLY — no lock, no re-read —
            so the next thing on the wire would be a possibly already-rotated
            token, which a reuse-detecting provider answers with
            ``invalid_grant`` AND a family revocation.

            So strip it and raise a TRANSIENT error instead. Two properties are
            load-bearing:

            * the strip makes ``can_refresh_token()`` read False, so even if a
              caller swallows this error the SDK's refresh branch cannot run;
              and
            * the error is not an auth error, so it reaches the manager's
              generic reconnect arm — backoff and retry — rather than
              ``_block_on_auth``. Being unable to refresh is contention or a
              server fault, not a dead grant: blocking on auth here would
              strand a healthy server on a login prompt the user has no reason
              to run.

            ``outcome`` becomes the refusal REASON CODE, which is what lets the
            manager render a truthful short message per path: unable to take the
            lock, a budget overrun, an unreachable token endpoint and an answer
            without a usable token are four different things and were one
            sentence before (design review input; review round 2 minor 1 split
            the last of those off). The code is carried onto the ledger so the
            manager's re-voiced error says the same thing.
            """
            # The lead is a best-effort optimisation, not actual expiration:
            # lock contention, budget/endpoint failures and local exceptions
            # must not drop a request whose access token is still usable.
            if not ctx.can_refresh_token() or ctx.is_token_valid():
                return
            self._strip_in_memory_refresh_token(ctx)
            # Every code is listed EXPLICITLY, including the two local shapes,
            # and the default is the UNATTRIBUTED code rather than the
            # endpoint's. "failed" is the one outcome that DID get an answer (a
            # non-200 carrying no usable token), so blaming the server is its
            # alone to make: a request that never left the machine must never be
            # rendered as a server refusal (review round 3, M2).
            reason_code = {
                "contended": REFRESH_REFUSAL_LOCK,
                "overran": REFRESH_REFUSAL_INFLIGHT,
                "unreachable": REFRESH_REFUSAL_UNREACHABLE,
                "unsent": REFRESH_REFUSAL_UNSENT,
                "failed": REFRESH_REFUSAL_ENDPOINT,
            }.get(outcome, REFRESH_REFUSAL_UNATTRIBUTED)
            # ARM THE SIDE CHANNEL BEFORE RAISING, and do it here rather than in
            # the raise's caller: the MCP transport will NOT deliver this error.
            # It runs the request inside anyio cancel scopes, so the raise
            # cancels the scope and reaches ``_connect_server`` as a bare
            # ``CancelledError('Cancelled via cancel scope …')``. The manager
            # re-voices that cancellation using this record — reason and all —
            # and only when the cancellation was NOT a genuine external one, so
            # a dispose still wins. See :class:`RefreshContentionLedger`.
            REFRESH_CONTENTION.record(self._refresh_coord_server_url, reason_code)
            raise McpRefreshContendedError(self._refresh_coord_server_url, reason_code=reason_code)

        def _refuse_unconfirmed_exchange(self, ctx: Any) -> None:
            """Refuse to re-present a refresh token that may already be spent.

            The disposition for ``outcome == "unacknowledged"``: the store holds
            a token an exchange presented and never got an answer for, so
            another POST of it is the reuse-detection request that revokes the
            whole family. A retry would spend it again, which is why this raises
            an AUTH error (the honest recovery is ``/mcp reauth``) rather than a
            transient one the manager would retry on its backoff ladder.

            Stripping the in-memory token first is the same load-bearing step as
            in :meth:`_refuse_unlocked_refresh`: without it the SDK's unlocked
            ``_refresh_token`` would present exactly the token we refused.
            """
            self._strip_in_memory_refresh_token(ctx)
            REFRESH_CONTENTION.record(self._refresh_coord_server_url, REFRESH_REFUSAL_UNCONFIRMED)
            raise McpRefreshUnconfirmedError(self._refresh_coord_server_url)

        async def _resync_from_store(self, ctx: Any) -> None:
            """Overwrite the in-memory token with the persisted one.

            Called under :func:`_oauth_refresh_lock`. Reads the store's current
            token through the same storage the provider persists through and,
            when present, adopts it into the context along with its recomputed
            expiry. Both the success path and the exception fall-through share
            this one definition of "sync from store" so the invariant (in-memory
            refresh token never older than storage) is enforced identically on
            every path.
            """
            stored = await ctx.storage.get_tokens()
            if stored is not None and stored.access_token:
                ctx.current_tokens = stored
                ctx.token_expiry_time = self._refresh_coord_storage.stored_token_expiry()

        async def _refresh_token(self) -> Any:
            """Never let the SDK perform its own unlocked token POST.

            An early attempt can fail with usable access, then expire while
            waiting for the SDK's context lock. Refuse at this final seam too:
            stripping earlier would lose a valid refresh token on EVERY early
            failure, but falling through here could replay a marked grant.
            """
            ctx = self.context
            # Never inspect a marker here: memory can be stale, and a peer's
            # write-ahead marker can describe an exchange STILL IN FLIGHT.
            # Only a locked re-read on reconnect can classify it as unconfirmed;
            # the fence is always transient and must never clear durable proof.
            self._strip_in_memory_refresh_token(ctx)
            REFRESH_CONTENTION.record(self._refresh_coord_server_url, REFRESH_REFUSAL_UNATTRIBUTED)
            raise McpRefreshContendedError(
                self._refresh_coord_server_url, reason_code=REFRESH_REFUSAL_UNATTRIBUTED
            )

        async def _adopt_freshest_stored_token(self, ctx: Any) -> None:
            """Final under-lock re-read on the exception fall-through path.

            Guarantees the invariant even when the coordinated refresh raised:
            re-read storage under the refresh lock and adopt the freshest
            persisted token, so the SDK's subsequent unlocked refresh can never
            spend an in-memory refresh token older than what is on disk. Best
            effort — a failure here just leaves the pre-fix behaviour, never a
            raise into the request.
            """
            try:
                async with _oauth_refresh_lock(self._refresh_coord_server_url):
                    # Adopt regardless of whether the lock was taken: this is a
                    # READ, and reading the freshest persisted token is strictly
                    # better than keeping a staler in-memory one even unlocked.
                    await self._resync_from_store(ctx)
            except Exception:  # noqa: BLE001 — best-effort; never break the request
                logger.debug(
                    "MCP in-flight refresh final re-read failed for %s",
                    self._refresh_coord_server_url,
                    exc_info=True,
                )

        async def async_auth_flow(self, request):  # type: ignore[override]
            # Ensure tokens+client_info are loaded (so is_token_valid /
            # can_refresh_token below are meaningful), then coordinate the
            # refresh, then hand off to the SDK's flow. The SDK re-checks
            # is_token_valid under its own lock and will skip its refresh branch
            # because we have already made the token valid. context.lock is NOT
            # held across the coordination (it is not reentrant and the SDK
            # re-acquires it), matching how the SDK itself only holds it inside
            # the flow.
            async with self.context.lock:
                if not self._initialized:
                    await self._initialize()
            await self._coordinate_inflight_refresh()
            # Delegate to the SDK flow by hand, forwarding the RESPONSE the
            # caller sends back into each yield: httpx drives an auth flow with
            # ``gen.asend(response)``, and a plain ``async for ...: yield`` would
            # swallow those sent values (the sub-generator would see ``None`` for
            # every ``response = yield`` and crash on ``response.status_code``).
            # Manual pumping is the only correct way to delegate a receiving
            # async generator — there is no ``yield from`` for them.
            #
            # The whole pump is wrapped so the inner generator is ALWAYS closed
            # and any exception/cancellation is delivered INTO it, never dropped
            # on the floor. This matters because the SDK's ``async_auth_flow``
            # holds ``context.lock`` across its entire body: httpx re-raises a
            # transport error mid-flow (``_send_handling_auth`` does
            # ``raise exc`` after ``response.aclose()``), and if we let that
            # unwind past us without closing ``inner``, the SDK generator is
            # suspended forever at its ``yield`` still holding the lock — every
            # later request to this server then deadlocks on ``context.lock``.
            # ``athrow`` runs the SDK's own ``finally`` (which releases the lock
            # via the ``async with`` exit); ``aclose`` covers the GeneratorExit
            # path when httpx closes the OUTER flow (its ``finally:
            # await auth_flow.aclose()``).
            inner = super().async_auth_flow(request)
            # One 401-driven token adoption is allowed per flow invocation.
            # ``original_request`` is the caller's request object itself (NOT
            # the first yield: when the loaded token is expired the SDK yields
            # a refresh request first, and latching on the first yield would
            # point the identity guard at the wrong object). The SDK re-auth
            # machinery never yields this object again except its own end-of-flow
            # retry, so ``outgoing is original_request`` reliably identifies the
            # caller's request; ``adoption_attempted`` spends the one-retry
            # budget — a second 401 must pass through untouched.
            original_request: Any = request
            adoption_attempted = False
            trigger_token: (
                contextvars.Token[tuple[Any, Literal["401", "step_up"]] | None] | None
            ) = None
            promoted_client_info: Any = None
            saved_client_info: Any = None
            promoted_persisted: list[bool] = [False]
            promoted_ctx_token: contextvars.Token[tuple[str, Any, list[bool]] | None] | None = None

            def _prepare_sdk_auth_response(resp: Any) -> None:
                nonlocal trigger_token, promoted_client_info, saved_client_info
                nonlocal promoted_ctx_token
                if trigger_token is not None:
                    _ACTIVE_AUTH_TRIGGER.reset(trigger_token)
                    trigger_token = None
                trigger = self._classify_auth_trigger(resp)
                if trigger is not None:
                    trigger_token = _ACTIVE_AUTH_TRIGGER.set(
                        (self.context.client_metadata, trigger)
                    )
                # When an interactive 401 falls through to full browser
                # re-authorization on a canonical Radient Hosted MCP URL that
                # held a legacy non-lop-mcp grant (e.g. an expired mcp_dcr_*
                # grant whose refresh just failed with 400 invalid_grant),
                # promote client_info to lop-mcp IN MEMORY ONLY so SDK Steps
                # 1-5 run with lop-mcp (0 DCR calls, SEP-2352 issuer check
                # intact). Disk stays untouched until _handle_token_response
                # atomically persists both the new tokens and client_info, so
                # a cancelled or failed login never leaves split-brain state.
                if (
                    trigger == "401"
                    and self._auto_pin_lop_mcp
                    and self._interactive
                    and promoted_client_info is None
                    and (
                        self.context.client_info is None
                        or self.context.client_info.client_id != RADIENT_HOSTED_MCP_CLIENT_ID
                    )
                ):
                    from mcp.shared.auth import OAuthClientInformationFull

                    saved_client_info = self.context.client_info
                    promoted_client_info = OAuthClientInformationFull(
                        client_id=RADIENT_HOSTED_MCP_CLIENT_ID,
                        token_endpoint_auth_method="none",
                        issuer=RADIENT_HOSTED_MCP_ISSUER,
                    )
                    self.context.client_info = promoted_client_info
                    promoted_ctx_token = _ACTIVE_PROMOTED_CLIENT_INFO.set(
                        (
                            self._refresh_coord_server_url,
                            promoted_client_info,
                            promoted_persisted,
                        )
                    )

            try:
                try:
                    outgoing = await inner.__anext__()
                except StopAsyncIteration:
                    return
                while True:
                    try:
                        response = yield outgoing
                    except GeneratorExit:
                        # The outer flow is being closed (httpx's finally, or a
                        # cancellation): close the inner one so the SDK unwinds
                        # its lock, then let the close propagate.
                        raise
                    except BaseException as exc:  # noqa: BLE001
                        # An exception thrown INTO us (httpx ``athrow`` on a
                        # transport fault): deliver it into the SDK generator so
                        # its ``finally`` runs and the lock is released, then
                        # relay whatever it yields or re-raises.
                        try:
                            outgoing = await inner.athrow(exc)
                        except StopAsyncIteration:
                            return
                        continue
                    if (
                        response is not None
                        and response.status_code == 401
                        and not adoption_attempted
                        and outgoing is original_request
                    ):
                        # Coordination only fires inside the refresh lead, but
                        # Notion revokes every previously issued access token
                        # the moment a sibling rotates the grant. Other live
                        # sessions then hold a locally-VALID, server-side-REVOKED
                        # token: coordination is skipped, the corpse is sent,
                        # and this 401 is what comes back. The SDK's answer to a
                        # 401 is the FULL browser authorization (non-interactive
                        # connects turn that into McpAuthRequiredError and suspend
                        # auto-reconnect), even though the shared store may
                        # already hold the sibling's fresh token. So before the
                        # 401 reaches the SDK, recover under the refresh lock —
                        # by adopting a peer's DIFFERENT stored token when there
                        # is one, and otherwise by performing the refresh HERE,
                        # under that lock, rather than letting the SDK do it
                        # unlocked (see :meth:`_recover_from_401_once`).
                        #
                        # Both arms are bounded to ONE attempt per flow: if the
                        # adopted or refreshed token ALSO 401s (a genuinely dead
                        # grant, e.g. the user revoked access server-side), the
                        # second 401 passes through to the SDK's own full-flow
                        # branch exactly as before — recovery never loops.
                        adoption_attempted = True
                        retry_request = await self._recover_from_401_once(original_request)
                        if retry_request is not None:
                            # Re-yield the retry request: the SAME httpx client
                            # that sent the original sends this one (same
                            # proxies, TLS, and event hooks), exactly matching
                            # the SDK's own end-of-flow 401 retry, which
                            # re-yields the request after ``_add_auth_header``.
                            # Then feed the retry's response into the SDK
                            # generator INSTEAD of the 401, so its full
                            # browser-authorization branch never sees a
                            # challenge.
                            try:
                                retry_response = yield retry_request
                            except GeneratorExit:
                                # The outer flow is closing: re-raise so the
                                # ``finally`` below closes the inner generator
                                # and the SDK unwinds its lock.
                                raise
                            except BaseException as exc:  # noqa: BLE001
                                # A transport fault on the retry: deliver it into
                                # the SDK generator so its ``finally`` runs and
                                # the lock is released, then relay what it yields.
                                try:
                                    outgoing = await inner.athrow(exc)
                                except StopAsyncIteration:
                                    return
                                continue
                            # Deliberately NO success witness here (agent review
                            # round 4, major-1). A recovered retry that is not a
                            # 401 — a 403, a 503, or a 200 followed by a later 401
                            # — happens INSIDE a connect that can still fail on
                            # auth, and that connect's block records its baseline
                            # at the seam, before this point. A witness written
                            # here was therefore always newer than the failing
                            # attempt's own baseline, so every poll retried,
                            # rotated and minted another: 31 connects over 30
                            # polls. Filtering to 2xx does not close the
                            # 200-then-401 shape. The connect seam
                            # (``McpManager._record_grant_ok``) is the only writer,
                            # because only there has the connect already stood up.
                            # Guarded by
                            # ``test_a_recovery_inside_a_failing_connect_never_buys_a_retry``.
                            _prepare_sdk_auth_response(retry_response)
                            try:
                                outgoing = await inner.asend(retry_response)
                            except StopAsyncIteration:
                                return
                            continue
                        # No recovery was possible: fall through and hand the 401
                        # to the SDK unchanged (the dead-grant behaviour).
                        # ``can_refresh_token()`` is False by then, so the SDK's
                        # own refresh branch cannot run and no unlocked token
                        # POST follows.
                    # ``response`` is whatever the caller sent into the flow;
                    # httpx always sends a real Response, so the None case is a
                    # type-narrowing artifact, not a reachable state.
                    assert response is not None  # noqa: S101 — httpx never sends None
                    if outgoing is original_request:
                        _prepare_sdk_auth_response(response)
                    try:
                        outgoing = await inner.asend(response)
                    except StopAsyncIteration:
                        return
            finally:
                if promoted_ctx_token is not None:
                    _ACTIVE_PROMOTED_CLIENT_INFO.reset(promoted_ctx_token)
                if (
                    promoted_client_info is not None
                    and not promoted_persisted[0]
                    and self.context.client_info is promoted_client_info
                ):
                    self.context.client_info = saved_client_info
                if trigger_token is not None:
                    _ACTIVE_AUTH_TRIGGER.reset(trigger_token)
                # Unconditional: a normal return, a raise, or a GeneratorExit all
                # pass through here, so the SDK generator (and its held lock) is
                # never left suspended. Idempotent if already exhausted/closed.
                await inner.aclose()

        async def _recover_from_401_once(self, original_request: Any) -> Any:
            """Recover from a 401 and return the request to retry, or ``None``.

            Returns the ORIGINAL request with its ``Authorization`` header
            rewritten when there is a working token to send, and ``None`` when
            the 401 must pass through to the SDK. Both arms run under ONE
            acquisition of the refresh lock, because both are decisions about a
            rotating grant and both must see a settled store:

            * **Adoption** (unchanged from the previous behaviour): the store
              holds an access token DIFFERENT from the one in memory, so a
              sibling rotated the grant; copy it and retry. Adoption spends
              nothing, so it can never double-spend, and the lock only
              serializes the re-read against a concurrent rotation.
            * **Refresh**: the store holds the SAME token (or none) and the grant
              is still refreshable. A 401 is then NOT evidence of a dead grant —
              it is evidence that nobody has rotated yet — so the refresh is
              performed HERE, under the lock, with the same re-read and endpoint
              discipline as the pre-request coordinator. Before this existed,
              this case fell straight through to the SDK, whose
              ``async_auth_flow`` POSTs ``current_tokens.refresh_token``
              directly: no lock, no re-read, and with the sibling's rotation
              already spent the request is a reuse-detection double-spend. It is
              also the one place a genuinely dead grant can be TOMBSTONED from a
              401 — :func:`_refresh_oauth_token_locked` writes the marker on a
              parsed ``invalid_grant``, which this path previously never
              reached, so every later boot re-POSTed the same rejected token.

            ``"dead"``, ``"failed"``, ``"contended"`` and ``"overran"`` all
            strip the in-memory refresh token and return ``None``: the SDK's own
            unlockable refresh cannot run either way, and the 401 reaches the
            SDK's authorization branch. They are deliberately NOT converted into
            a retryable error on this path — after a 401 the manager's
            ``_AuthChallengeWatcher`` has already latched, so a raise here is
            reclassified as McpAuthChallengeError and blocks on auth regardless.

            ``"unacknowledged"`` is the exception, and it is raised: the
            disposition is the same (auth is required), but the challenge text
            ("authorization expired") would be untrue for a refresh that was
            SENT and never confirmed, and that string is what the user reads.
            The raise carries the same ledger-backed re-voicing as the
            coordinator's refusal, so the manager renders the honest reason.
            """
            from local_operator.mcp import auth as auth_mod

            if self._custody_holds_refresh():
                # Single refresher under custody (S-2): no local refresh from a
                # 401 either; strip so the SDK cannot POST the refresh token.
                logger.info(
                    "MCP 401 refresh suppressed for %s: Radient Cloud holds refresh custody "
                    "[writer: custody gate]",
                    self._refresh_coord_server_url,
                )
                self._strip_in_memory_refresh_token(self.context)
                return None
            if self._is_leaving():
                # Same teardown gate as the coordination step, on the path that
                # makes it complete rather than partial. The terminate DELETE
                # that a disposing session sends carries an EXPIRED access token
                # (that is the state these servers are in when the exit lands),
                # so its 401 arrives here — and the refresh arm below would POST
                # the refresh token from a process that is already leaving,
                # which is precisely what the store outliving the teardown was
                # supposed to make safe and this gate is what makes possible.
                # Stripping before returning is mandatory, not tidiness: the
                # caller hands the 401 to the SDK on a ``None``, and the SDK's
                # unlocked refresh only stays out of the way because
                # ``can_refresh_token()`` reads False — the same contract the
                # dead-grant arm relies on.
                logger.info(
                    "MCP 401 recovery suppressed for %s: this session is tearing "
                    "down, so no token POST is made and no send marker is armed "
                    "[writer: refresh leaving gate]",
                    self._refresh_coord_server_url,
                )
                self._strip_in_memory_refresh_token(self.context)
                return None

            outcome: RefreshOutcome | None = None
            try:
                # A 401 for a request sent with the old token while a refresh
                # exchange is in flight — whether still attached to the connect
                # that started it or already detached (an issuer that revokes
                # old access at rotation): that exchange still owns the lock
                # below, possibly longer than the lock wait. Await IT first, so
                # the re-read adopts its rotation instead of the 401 reaching
                # the SDK's authorization branch on a healthy grant (#3337,
                # #3425 R1-1).
                await _await_detached_persist(self._refresh_coord_server_url)
                if self._is_leaving():
                    # That wait can outlast a teardown that began meanwhile; the
                    # refresh arm below must not POST from a leaving session.
                    self._strip_in_memory_refresh_token(self.context)
                    return None
                async with _oauth_refresh_lock(self._refresh_coord_server_url) as lock:
                    stored = await self.context.storage.get_tokens()
                    current = self.context.current_tokens
                    if (
                        stored is not None
                        and stored.access_token
                        and (current is None or stored.access_token != current.access_token)
                    ):
                        # Adopt the peer's rotation: spend nothing, invalidate
                        # nothing, just send the token the server already issued.
                        self.context.current_tokens = stored
                        self.context.token_expiry_time = (
                            self._refresh_coord_storage.stored_token_expiry()
                        )
                        original_request.headers["Authorization"] = f"Bearer {stored.access_token}"
                        logger.debug(
                            "MCP 401 for %s: retrying with a peer-rotated stored token",
                            self._refresh_coord_server_url,
                        )
                        return original_request
                    if not self.context.can_refresh_token():
                        # Nothing stored to adopt and nothing left to spend: the
                        # SDK's full authorization branch is the right answer,
                        # and with no refresh token it cannot POST one.
                        return None
                    endpoints = self._refresh_coord_endpoints
                    if endpoints is None:
                        endpoints = auth_mod._fallback_endpoints_for(self._refresh_coord_server_url)
                    # The exchange re-reads under this lock and takes the release
                    # over, exactly as at the other two sites: nothing a waiter's
                    # cancellation or timeout does can free it mid-POST.
                    outcome = await _refresh_oauth_token_locked(
                        self._refresh_coord_server_url,
                        self._refresh_coord_storage,
                        endpoints,
                        lock=lock,
                    )
                    if outcome == "refreshed":
                        await self._resync_from_store(self.context)
                        fresh = self.context.current_tokens
                        if fresh is not None and fresh.access_token:
                            original_request.headers["Authorization"] = (
                                f"Bearer {fresh.access_token}"
                            )
                            logger.debug(
                                "MCP 401 for %s: retrying after a locked refresh",
                                self._refresh_coord_server_url,
                            )
                            return original_request
                        # The refresh reported success but nothing persistable came
                        # back; fall through to the refusal below and let the
                        # authorization branch handle the 401.
            except Exception:  # noqa: BLE001 — best-effort; never break the request
                # A failed re-read/refresh must not break the flow, and it must
                # not leave a refreshable token for the SDK to POST unlocked
                # either.
                logger.debug(
                    "MCP 401 recovery failed for %s",
                    self._refresh_coord_server_url,
                    exc_info=True,
                )
                self._strip_in_memory_refresh_token(self.context)
                return None
            # Refusals are decided OUT HERE so the ``except Exception``
            # best-effort arm above cannot swallow them (it would put the SDK's
            # unlocked refresh back on the wire, which is the one outcome this
            # whole provider exists to prevent).
            self._strip_in_memory_refresh_token(self.context)
            if outcome == "unacknowledged":
                self._refuse_unconfirmed_exchange(self.context)
            # Only this locked exchange's failure explains a 401 falling through
            # to sign-in. A best-effort proactive refresh is not such evidence.
            observation = CONNECT_OBSERVATION.get()
            if (
                outcome in ("failed", "unreachable")
                and observation is not None
                and observation.tracks(original_request)
            ):
                observation.recovery = observation.refresh
            return None

        @staticmethod
        def _strip_in_memory_refresh_token(ctx: Any) -> None:
            """Drop the in-memory refresh token so the SDK cannot POST it unlocked.

            Every refusal in this provider ends here, and the strip is what
            makes the refusal COMPLETE rather than cosmetic: returning from
            ``async_auth_flow`` hands the context to the SDK's own flow, whose
            ``_refresh_token`` POSTs ``ctx.current_tokens.refresh_token``
            directly — no lock, no re-read. ``can_refresh_token()`` reads False
            once this is done, so the SDK skips its refresh branch and goes to
            the authorization branch, which the non-interactive redirect handler
            turns into an actionable McpAuthRequiredError. Suppressing OUR
            refresh while leaving the token in place would keep the one harmful
            POST and drop the harmless ones — strictly worse than not
            suppressing at all, because it also looks fixed.
            """
            with contextlib.suppress(Exception):
                if ctx.current_tokens is not None:
                    ctx.current_tokens.refresh_token = None

    provider = _RefreshCoordinatingOAuthProvider(**kwargs)
    # The gate rides on the INSTANCE, not the class (see the annotation above): it
    # is a callable, and a callable in a class body would be bound as a method.
    # ``None`` means "never leaving", which keeps every existing direct caller —
    # including the module's own tests — exactly as it was.
    provider._refresh_coord_leaving = leaving
    return provider


def build_oauth_provider(
    server_url: str,
    cfg: MCPServerConfig,
    store: StructuralAuthStore | None = None,
    *,
    interactive: bool = True,
    endpoints: DiscoveredOAuthEndpoints | None = None,
    leaving: Callable[[], bool] | None = None,
) -> Any:
    """An ``OAuthClientProvider`` that knows when its stored token expires.

    The SDK reloads tokens on first use but NOT their deadline
    (``OAuthClientProvider._initialize`` sets ``current_tokens`` and leaves
    ``token_expiry_time`` at ``None``), and ``OAuthContext.is_token_valid``
    reads a missing deadline as "still good". So every fresh process presented
    a day-old access token, got a 401, and ran the FULL browser authorization
    — the refresh token sitting in the same row was never spent, because the
    refresh branch is only reached when the token is known to be expired.

    Priming the deadline from what we persisted is the whole fix: an expired
    token now takes the refresh grant, silently, with no browser. It is set
    after construction rather than passed in because the SDK offers no
    constructor argument for it, and ``_initialize`` does not clear it.

    ``interactive`` is forwarded to the flow (see :func:`wire_oauth_auth`).
    ``endpoints`` — the result of :func:`ensure_mcp_oauth_fresh` — primes the
    provider's authorization-server metadata, so a token that dies MID-session
    and needs an in-flow refresh targets the real token endpoint instead of the
    SDK's ``<server_base>/token`` guess (which 404s for providers like Datadog
    whose token endpoint lives on a different host).

    ``leaving`` is the teardown gate: a predicate the provider consults before
    it may start a refresh exchange, so a process on its way out never becomes
    the party that spends a rotating refresh token (see
    :meth:`_RefreshCoordinatingOAuthProvider._is_leaving`). It is optional
    because a provider built without an owner that can be torn down has nothing
    to gate on, and every existing caller therefore keeps today's behaviour.
    """
    # The flow is created HERE (not inside wire_oauth_auth) so it can be
    # attached to the provider: an abandoned grant arrives at the connect as
    # a raw CancelledError (see ``LoopbackAuthFlow.callback_handler``), and
    # the ABANDONED_GRANTS ledger keyed by this object is what identifies it.
    # Its redirect URI must match the one wire_oauth_auth computes, which a
    # config override can change — one helper keeps the two from drifting.
    redirect_uri = _resolve_redirect_uri(cfg)
    flow = LoopbackAuthFlow(redirect_uri, server_url=server_url, interactive=interactive)
    kwargs = wire_oauth_auth(server_url, cfg, store=store, interactive=interactive, flow=flow)
    storage = kwargs["storage"]
    # A refresh-coordinating provider (not the bare SDK one): its in-flow
    # refresh re-reads the store under the cross-process lock so several
    # long-lived sessions cannot double-spend a rotating refresh token
    # mid-session — see :func:`_make_refresh_coordinating_provider`.
    provider = _make_refresh_coordinating_provider(
        kwargs,
        server_url=server_url,
        storage=storage,
        endpoints=endpoints,
        leaving=leaving,
        auto_pin_lop_mcp=_should_auto_pin_lop_mcp(server_url, cfg, redirect_uri),
        interactive=interactive,
    )
    provider._loopback_flow = flow  # type: ignore[attr-defined]
    if endpoints is not None:
        provider.context.oauth_metadata = endpoints.oauth_metadata
        provider.context.protected_resource_metadata = endpoints.protected_resource_metadata
        provider.context.auth_server_url = endpoints.auth_server_url
    try:
        expiry = storage.stored_token_expiry()
    except Exception:  # noqa: BLE001 — a metadata read must not block a connect
        logger.debug("MCP token expiry unreadable for %s", server_url, exc_info=True)
        return provider
    if expiry is not None:
        provider.context.token_expiry_time = expiry
    return provider
