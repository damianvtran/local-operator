"""Supervise the loopback gateway and one cloudflared connector as one unit.

A terminal session never owns their lifetime. launchd/systemd supervises this
process; stopping it withdraws remote access without terminating agent sessions.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import os
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, NamedTuple
from urllib.parse import quote

import httpcore
import httpx

from local_operator.async_http import tls_options
from local_operator.mobile.auth import load_password
from local_operator.procstate import install_loop_signal_handlers
from local_operator.providers.auth_store import (
    AuthStoreBusyError,
    CredentialInvalidError,
    RefreshUnconfirmedError,
)
from local_operator.tunnels import config, install, state
from local_operator.tunnels.api import RadientTunnels
from local_operator.tunnels.errors import (
    LocalPrerequisite,
    LoginRequired,
    ReenrolmentRequired,
    RequestFailed,
    TunnelInactive,
)
from local_operator.tunnels.gateway import (
    AUTHORIZATION_DEFERRED,
    AUTHORIZATION_UNAVAILABLE,
    BILLING_INACTIVE,
    BILLING_LAPSED,
    CONTROL_PLANE_TIMEOUT,
    CREDENTIAL_STORE_BUSY,
    LOCAL_PREREQUISITE,
    LOGIN_REQUIRED,
    REENROLMENT_REQUIRED,
    REFUSED,
    SERVER_UNAVAILABLE,
    TERMINAL_DETAIL,
    TRANSIENT_REASONS,
    TUNNEL_DISABLED,
    TUNNEL_INACTIVE,
    UNREACHABLE,
    Gateway,
    terminal_detail,
)
from local_operator.tunnels.relay.connector import (
    RelayConnector,
    RelayGrant,
    parse_grant,
)
from local_operator.tunnels.request_log import REQUEST_LOG_NAME, RequestLog

POLL_SECONDS = 10
#: The longest the poller waits between checks while Radient gives no definitive
#: answer. It equals the edge WAF's own window and hint ("retry in 300
#: seconds", `rate-backend-edge` 2000 requests / 5 min per IP), so a block is
#: waited out in about one request instead of thirty, and every blocked request
#: the WAF would count against this computer's IP is one not sent.
TRANSIENT_BACKOFF_CAP_S = 300.0
#: The cap for transient causes where Radient did NOT answer (no network, a
#: timeout, this computer's own store busy). Those requests never reach the WAF,
#: so backing off to its 300 s window protects nothing, and after the grace has
#: run out the cap IS the worst-case delay between the network returning and the
#: relay reopening: 60 s keeps that within one minute (it was ~10 s before the
#: backoff existed) while still not re-asking every 10 s through a long outage.
#: PR #4168 review R3.
UNANSWERED_BACKOFF_CAP_S = 60.0
#: The transient causes where Radient (or its edge) did answer, with "not now":
#: only these get the WAF-sized backoff above.
_ANSWERED_TRANSIENT_REASONS = frozenset({AUTHORIZATION_UNAVAILABLE, SERVER_UNAVAILABLE})


def transient_poll_delay(
    failures: int, retry_after: float | None, *, grace_left: float, reason: str
) -> float:
    """How long the poller waits after its ``failures``-th transient failure in a row.

    Radient's own hint wins when it gave one (`RequestFailed.retry_after`);
    otherwise exponential from the 10 s cadence, capped by ``reason``: 300 s
    when Radient answered "not now", 60 s when it was not reached at all
    (`UNANSWERED_BACKOFF_CAP_S`). Two further bounds, both deliberate:
    never below `POLL_SECONDS` (a hint of 1 s must not make the poller faster
    than it is when healthy), and never so long that the grace runs out before
    the next check — one cadence before its end, so a recovery inside the grace
    is seen before the relay would close.
    """
    if retry_after is not None:
        delay = retry_after
    else:
        delay = POLL_SECONDS * 2 ** max(0, failures - 1)
    cap = (
        TRANSIENT_BACKOFF_CAP_S
        if reason in _ANSWERED_TRANSIENT_REASONS
        else UNANSWERED_BACKOFF_CAP_S
    )
    delay = min(delay, cap)
    if grace_left > 0:
        delay = min(delay, grace_left - POLL_SECONDS)
    return max(float(POLL_SECONDS), delay)


def _retry_after(failure: BaseException) -> float | None:
    """The wait Radient asked for anywhere in the failure's chain, or ``None``."""
    for link in _failure_chain(failure):
        if isinstance(link, RequestFailed) and link.retry_after is not None:
            return link.retry_after
    return None


#: cloudflared's own origin idle timeout (`originRequest.keepAliveTimeout`,
#: default 1m30s): the dual-run's other client of this gateway.
CLOUDFLARED_IDLE_CONN_TIMEOUT = 90.0
#: How long the gateway keeps an idle keep-alive connection open.
#:
#: WHY IT MUST OUTLAST EVERY CLIENT'S IDLE POOL. Both clients of the gateway pool
#: idle connections: the relay keeps up to 4 idle yamux streams per session for
#: 30 s (C1.3, ``relay.connector.RELAY_IDLE_CONN_TIMEOUT``) and cloudflared keeps origin
#: connections for 90 s. uvicorn's default is 5 s. With that default the
#: GATEWAY closed a pooled connection the client still considered reusable, and
#: a request the client had already sent on it raced the close: the connector
#: found the loopback socket closed (ECONNRESET / ENOTCONN), reset the stream,
#: and the relay answered 502 ``relay_upstream_reset``. Go retries an idempotent
#: request on a reused connection, so only POST/PUT/PATCH/DELETE reached the
#: phone — but every one of them in the window failed at once.
#:
#: The race window is the gap between uvicorn's close and the relay reading the
#: device's FIN: one WAN RTT plus however long this process's event loop is
#: stalled. On a machine at load average ~100 that stall reaches hundreds of
#: milliseconds (measured: the relay rig in PR evidence reproduces a 4-of-4 POST
#: failure under a 300 ms stall with the 5 s default and none with this value).
#: The fix is the standard rule for HTTP keep-alive: the server's idle timeout
#: must exceed the client's, so the client (which knows no request is in
#: flight) is always the side that closes an idle connection. Bounded rather
#: than unlimited so a client that never closes cannot pin sockets forever.
GATEWAY_KEEP_ALIVE_SECONDS = 120

#: The kinds a supervisor must never retry, because nothing the process can do
#: changes them: each one needs an act by the operator.
PARKING_KINDS = frozenset({"terminal_login", "terminal_remote", "terminal_config"})


class Failure(NamedTuple):
    """What a failure means for the supervisor, not what it said.

    ``reason`` and ``detail`` come from `gateway`'s vocabulary wherever it has
    an entry, because the same cause reaches a phone's 503, `lop tunnel
    status` and this service log, and one cause must not become three wordings.

    Four kinds, not the five the design sketched: its ``crash`` and this
    module's ``transient`` default are the same outcome (retry, exit 1), and a
    literal member nothing can return is a claim the code does not make.
    """

    kind: Literal["transient", "terminal_login", "terminal_remote", "terminal_config"]
    reason: str
    detail: str


def _announce(message: str) -> None:
    """One timestamped, self-describing line: this log's only shape.

    launchd and systemd capture this process's stdout verbatim, so these lines
    are read beside every other unit's and by an operator who was not watching
    when they were written. Until this existed they carried neither a time nor
    which process authored them: the incident's 870 restarts left 870 identical
    sentences with no way to tell a dead grant from a first attempt.

    Local time with an explicit offset, not UTC: the question a line answers is
    "when did this happen on this machine".
    """
    stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} local_operator.tunnels.service: {message}", flush=True)


#: How long cloudflared keeps running after this process first sees the tunnel's
#: `transport` read "relay" (C2.2 requires at least 15 min; the program brief
#: asks for a 30-minute overlap, which satisfies both). The overlap covers
#: resolvers still caching the old proxied CNAME after the per-hostname DNS
#: flip: until they expire, some phones still reach the device via Cloudflare.
#: Counted from first observation in THIS process because the flip time is not
#: on the record; a restart therefore re-runs cloudflared for one more window,
#: which costs a child process and never a request.
RELAY_OVERLAP_SECONDS = 30 * 60


class CloudflaredOverlap:
    """Decide, poll by poll, whether cloudflared must still run beside the relay."""

    def __init__(self, window: float | None = None) -> None:
        self.window = RELAY_OVERLAP_SECONDS if window is None else window
        self.relay_since: float | None = None

    def keep(self, transport: object, now: float) -> bool:
        if transport != config.TRANSPORT_RELAY:
            # Not flipped, or flipped back: Cloudflare is the public path.
            self.relay_since = None
            return True
        if self.relay_since is None:
            self.relay_since = now
        return now - self.relay_since < self.window


def connector_name() -> str:
    """`hello.connector` and the WS User-Agent: ``local-operator/<version>`` (C1.1)."""
    import importlib.metadata

    try:
        version = importlib.metadata.version("local-operator")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return f"local-operator/{version}"[:64]


async def refresh_relay(
    api: RadientTunnels, value: dict[str, Any], connection: dict[str, Any]
) -> RelayGrant | None:
    """A fresh connector token from `/connect`, or ``None`` to leave relay mode.

    ``None`` when the answer no longer matches what this process verified at
    start (inactive, another version, relay withdrawn): the session's hello
    must equal the token's claims (C1.4), and a different version means a new
    origin-proof context anyway, so the right move is the restart that
    re-runs every start-up check.
    """
    fresh = config.validate_connection(await api.request("POST", tunnel_path(value) + "/connect"))
    tunnel = fresh["tunnel"]
    if not active(tunnel) or tunnel.get("version") != connection["tunnel"]["version"]:
        return None
    return parse_grant(fresh.get("relay"))


async def _spawn_cloudflared(
    binary: str, *, ready_file: Path, token_file: Path, env: dict[str, str]
) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        binary,
        "tunnel",
        "--no-autoupdate",
        "--loglevel",
        "error",
        "--grace-period",
        "1s",
        "--pidfile",
        str(ready_file),
        "run",
        "--token-file",
        str(token_file),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def _terminate(child: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        child.terminate()
    try:
        await asyncio.wait_for(child.wait(), timeout=5)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            child.kill()
        await child.wait()


def cloudflared_binary(configured: str | None = None) -> str:
    binary = configured or shutil.which("cloudflared")
    if not binary:
        # LocalPrerequisite, not ValueError: the supervisor must stop retrying
        # (see `classify_failure`), and the remedy is a local install that
        # re-arms the connector.
        raise LocalPrerequisite(
            "Install cloudflared 2025.4.0 or newer, then run lop tunnel install."
        )
    try:
        result = subprocess.run(
            [binary, "tunnel", "run", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as failure:
        # A saved `cloudflared_path` that no longer exists (the operator removed
        # cloudflared, the program's end state) or a hung probe is the same
        # local prerequisite as "not installed": callers that make cloudflared
        # optional when the relay is offered catch only LocalPrerequisite, and
        # an OSError here would crash-loop a device the relay could serve.
        raise LocalPrerequisite(
            "Install cloudflared 2025.4.0 or newer, then run lop tunnel install."
        ) from failure
    if result.returncode or "--token-file" not in result.stdout:
        raise LocalPrerequisite(
            "Update cloudflared to 2025.4.0 or newer (token-file support required)."
        )
    return binary


def tunnel_path(value: dict[str, Any]) -> str:
    identifier = value.get("tunnel_id")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Missing configured tunnel ID.")
    return "/" + quote(identifier, safe="")


def pinned_harness_ports(value: dict[str, Any]) -> tuple[dict[str, int] | None, str]:
    """The harness ports the operator last approved from this device.

    `lop tunnel create/connect/configure` persist the whole cloud record
    locally, so `record.harnesses` is the device's own copy of the port map an
    operator ran a local command to accept. Returns `(None, reason)` — meaning
    "no usable pin" — for a record written before the field existed or
    hand-edited into a shape we cannot trust, so callers can fall back rather
    than strand a device whose config predates this check.

    One unusable entry disables the pin for the whole record, so the reason
    names that entry: without it an operator reading the fallback warning knows
    the pin is off but not which line of config.json to repair.
    """
    record = value.get("record")
    harnesses = record.get("harnesses") if isinstance(record, dict) else None
    if not isinstance(harnesses, list) or not harnesses:
        return None, "this tunnel configuration predates it"
    pinned: dict[str, int] = {}
    for position, harness in enumerate(harnesses, start=1):
        if not isinstance(harness, dict) or not isinstance(harness.get("id"), str):
            return None, f"stored harness entry {position} has no usable id"
        if harness["id"] in pinned:
            # The same silent last-wins ambiguity the JWKS loader refuses on a
            # repeated kid (gateway.OriginVerifier): two entries claiming one
            # id leave the approved port decided by serialization order rather
            # than by the operator, and this file is hand-editable. Fall back
            # and name it instead of picking a winner. Falling back rather than
            # raising keeps the untrustworthy-shape contract above: a bad local
            # record must never strand a device that the cloud still serves.
            return None, f"stored harness {harness['id']} is listed twice"
        try:
            pinned[harness["id"]] = config.port(harness.get("port"))
        except ValueError:
            return None, f"stored harness {harness['id']} has an unusable port"
    return pinned, ""


def enforce_harness_ports(connection: dict[str, Any], value: dict[str, Any]) -> None:
    """Refuse a /connect that repoints a harness at an unapproved local port.

    The cloud validates a harness port only as 1024-65535 and != gateway_port,
    and replaces the harness list wholesale on PATCH, so anyone holding the
    owner's console session can aim a harness at any other loopback service.
    The gateway then attaches this device's mobile-relay cookie or OpenCode
    Basic credential to whatever answers there (gateway.headers), handing a
    live relay credential to an unrelated local service. Pinning against the
    locally stored record makes changing a harness port require an act on this
    machine, exactly as the cloud already treats gateway_port.

    Fail-closed but recoverable: the console PATCH that legitimately changes a
    port bumps the tunnel version, the poller restarts, and this refusal then
    names the local command that re-approves it. Refreshing the pin is left to
    those commands (they are what write `record`); re-pinning from the polled
    record here would restore exactly the silent repointing this prevents.
    """
    pinned, unpinnable = pinned_harness_ports(value)
    if pinned is None:
        print(
            f"Warning: harness port pinning is inactive ({unpinnable}), so console port "
            "changes are not verified locally. Run lop tunnel connect to pin them.",
            flush=True,
        )
        return
    for harness in connection["tunnel"]["harnesses"]:
        # A disabled harness is never dialed (Gateway.harness filters on it),
        # so its port cannot carry a credential and is not worth an outage.
        if not harness["enabled"]:
            continue
        approved = pinned.get(harness["id"])
        if approved is None:
            # A harness the console ADDED since the last local command. The
            # remedy is the same, but reporting it as a port change describes
            # an event that did not happen and sends the operator hunting for
            # a port they never set.
            raise ReenrolmentRequired(
                f"Harness {harness['id']} is not approved on this device. "
                "Run lop tunnel connect again."
            )
        if approved != harness["port"]:
            raise ReenrolmentRequired(
                f"Harness port for {harness['id']} changed in the console. "
                "Run lop tunnel connect again."
            )


def _failure_chain(failure: BaseException) -> Iterator[BaseException]:
    """The failure and everything it was chained from, each visited once.

    Both links are followed, deliberately, including a context Python would
    otherwise suppress: the questions asked of the chain (did we reach the
    control plane at all? did the store judge the grant dead?) are about what
    happened, not about which link the raise site chose to publish. The walk is
    depth-first and the order does not matter, because every question is a
    boolean; the `seen` set is what makes a self-referential chain terminate.
    """
    seen: set[int] = set()
    pending: list[BaseException] = [failure]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(link for link in (current.__cause__, current.__context__) if link)


def _could_not_reach_control_plane(failure: BaseException) -> bool:
    """True when the failure, or anything it was chained from, is a transport error.

    Reading the chain is load-bearing, not defensive: `RadientTunnels.request`
    raises httpx errors directly for its own request, but a failure to reach the
    *token endpoint* while refreshing the login arrives wrapped — AuthStore wraps
    the refresh exception in an `AuthStoreError` with the transport error on
    `__cause__`. A long outage reaches that path by definition, because the
    access token always falls inside its refresh skew eventually, and flattening
    it to "the login expired" is exactly the misdirection this classification
    exists to remove.
    """
    return any(isinstance(link, httpx.TransportError) for link in _failure_chain(failure))


def _local_cause(failure: BaseException) -> str | None:
    """`CREDENTIAL_STORE_BUSY` or `CONTROL_PLANE_TIMEOUT` when either explains the failure.

    Checked BEFORE `_could_not_reach_control_plane`, because both used to land
    there and both are a different claim. A busy store means nothing was sent,
    so no answer from Radient was ever possible. An httpx timeout is a
    `TransportError` subclass, yet "no answer in time" is not "could not
    connect" (a connect timeout stays unreachable, below): on 2026-11-11 a
    machine at load ~50 showed "control plane unreachable" while the API
    answered every other caller. The builtin
    `TimeoutError` counts too — `asyncio.wait_for` and socket timeouts raise it,
    and its empty message is why the connector's log line used to read
    `relay token refresh failed: ` with nothing after the colon.
    """
    chain = list(_failure_chain(failure))
    if any(isinstance(link, AuthStoreBusyError) for link in chain):
        return CREDENTIAL_STORE_BUSY
    # A failed or timed-out CONNECT made no connection at all, which IS the
    # unreachable claim — and it must be ruled out before the TimeoutError walk
    # below, because httpcore raises its `ConnectTimeout` from the socket's
    # builtin `TimeoutError`, so every real connect timeout carries one in its
    # chain (round 1, R1-1: `httpx.ConnectTimeout <- httpcore.ConnectTimeout <-
    # TimeoutError` read as "timed out"). Read/write timeouts mean the request
    # went out and no answer came back in time; a pool timeout is the local
    # client's own queue.
    connect_failures = (
        httpx.ConnectTimeout,
        httpx.ConnectError,
        httpcore.ConnectTimeout,
        httpcore.ConnectError,
    )
    if any(isinstance(link, connect_failures) for link in chain):
        return None
    if any(
        isinstance(link, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout, TimeoutError))
        for link in chain
    ):
        return CONTROL_PLANE_TIMEOUT
    return None


def _is_a_dead_login(failure: BaseException) -> bool:
    """Whether the credential store judged the tunnel's grant unusable.

    Two signals, and the chain is what unifies them. `LoginRequired` is what the
    tunnel client raises for the login cases it can name without echoing a
    provider body; `CredentialInvalidError` is the store's own verdict, the same
    one `/usage` and the routing cascade read. Reading the chain rather than the
    outermost type is what keeps this correct if either wrapper changes: the
    verdict belongs to the store, and the client is only its reporter.
    """
    return any(
        isinstance(link, (LoginRequired, CredentialInvalidError))
        for link in _failure_chain(failure)
    )


def _is_a_deferred_refresh(failure: BaseException) -> bool:
    """Whether the credential store DEFERRED the refresh instead of failing it.

    Read off the chain, like `_is_a_dead_login` and for the same reason: the
    store's verdict belongs to the store, and the client is only its reporter.
    `RadientTunnels.request` raises one `ValueError` for every refresh failure it
    cannot name itself, with the store's exception as its cause, so the
    distinction survives only in the chain.

    The state is TRANSIENT and the connector must keep retrying it: the store is
    holding the refresh off because the token's last exchange is unsettled, which
    clears by itself (120 s at the longest), and parking the connector for it
    would withdraw remote access until a person acted on a state that needed
    nobody. It is still an `AuthStoreError`, so without this arm it would reach
    `authorization_failure_reason`'s `REFUSED` fallback and every surface would
    blame the login — which is exactly the misreport the phone read as "the
    authentication expired".
    """
    return any(isinstance(link, RefreshUnconfirmedError) for link in _failure_chain(failure))


def _is_a_server_error(failure: BaseException) -> bool:
    """Whether Radient answered with a 5xx anywhere in the failure's chain.

    A 5xx is the control plane failing on ITS side: it says nothing about the
    login, so it must never fall through to the `REFUSED` fallback (a field
    report: a 503 from `/v1/tunnels` printed "authorization refused" and sent the
    operator to sign in again). Read off the chain for the same reason as
    `_is_a_dead_login`: a raise site may wrap `RequestFailed`, and the status the
    client recorded is the fact, not the wrapper's prose.
    """
    return any(
        isinstance(link, RequestFailed) and link.status >= 500 for link in _failure_chain(failure)
    )


#: Radient answered, and the answer is "not now": 429 (rate limited — the edge
#: WAF's `rate-backend-edge` among others) or 408 (it timed the request out).
RATE_LIMIT_STATUSES = frozenset({408, 429})


def _is_a_rate_limit(failure: BaseException) -> bool:
    """Whether Radient answered 429/408 anywhere in the failure's chain.

    Read off the chain for the same reason as `_is_a_server_error`.
    """
    return any(
        isinstance(link, RequestFailed) and link.status in RATE_LIMIT_STATUSES
        for link in _failure_chain(failure)
    )


def _inactive_reason(failure: BaseException) -> str | None:
    """The inactive-tunnel reason Radient's answer carries, or ``None``.

    Radient ANSWERED, and declined to serve this tunnel: `/connect` returns 403
    for any tunnel whose status is not `active`, and 402 is reserved for billing.
    Before this arm both fell through to the `REFUSED` fallback, whose remedy is
    a sign-in that can never clear a billing or console state (the field report
    this exists for: a freshly signed-in phone saying the tunnel "isn't active").

    ONLY a `TunnelInactive` counts, and only the `/connect` raise site in `run()`
    makes one (#3945 round 1, R2). A bare 402/403 anywhere else is NOT this:
    the poller's `GET <tunnel>` answers 200 with a non-active record for a
    suspended tunnel (its `else` branch restarts on that), so a 403 there is an
    authorization refusal and keeps `REFUSED`; mapping it here sent a refused
    grant to a "billing is in order — reconnect" sentence. Read off the chain
    like `_is_a_server_error`, because a raise site may wrap the error.
    """
    for link in _failure_chain(failure):
        if isinstance(link, TunnelInactive):
            return link.reason
    return None


#: The refined inactive cause, cached per tunnel (`tunnels/inactive-cause.json`).
#:
#: WHY: the connector retries forever at the supervisor's 10 s floor while a
#: tunnel stays inactive, and every cold start used to add `GET /billing` and
#: `GET <tunnel>` to its `/connect` — ~3 Radient calls per 10 s instead of 1,
#: indefinitely (#3945 round 1, R3). The cause changes on a human timescale (a
#: top-up, a console toggle), so one refinement per 5 minutes is enough.
#:
#: INVARIANT: the cache only ever NAMES a cause; it never decides whether to
#: connect. `/connect` itself is still called on every attempt, so a tunnel that
#: becomes active is picked up on the very next try whatever the cache says, and
#: the cache is invalidated on that successful connect and when a setup run
#: claims `setup.lock` (`invalidate_refinement`). The key includes the trigger
#: (402, 403 or an inactive record), so a different refusal re-refines at once.
#: Worst case: a cause that changes WHILE the tunnel stays inactive (lapsed ->
#: switched off) is reported up to `REFINE_TTL_S` late.
REFINE_CACHE = "inactive-cause.json"
REFINE_TTL_S = 300


def _refine_key(value: dict[str, Any], default: str, from_record: bool) -> str:
    return f"{tunnel_path(value)}|{default}|{'record' if from_record else 'status'}"


def _cached_refinement(key: str, *, now: float | None = None) -> str | None:
    import json

    try:
        cached = json.loads((config.directory() / REFINE_CACHE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cached, dict) or cached.get("key") != key:
        return None
    at = cached.get("at")
    reason = cached.get("reason")
    current = time.time() if now is None else now
    if not isinstance(at, (int, float)) or not 0 <= current - at < REFINE_TTL_S:
        return None
    # Only this package's own vocabulary is ever returned from disk.
    return reason if reason in _REFINABLE else None


def _store_refinement(key: str, reason: str) -> None:
    import json

    with contextlib.suppress(OSError):
        config.private_write(
            config.directory() / REFINE_CACHE,
            json.dumps({"key": key, "reason": reason, "at": int(time.time())}) + "\n",
        )


def invalidate_refinement() -> None:
    """Forget the cached inactive cause (a connect succeeded, or setup ran)."""
    with contextlib.suppress(OSError):
        (config.directory() / REFINE_CACHE).unlink(missing_ok=True)


_REFINABLE = frozenset({TUNNEL_INACTIVE, TUNNEL_DISABLED, BILLING_INACTIVE, BILLING_LAPSED})


async def refine_inactive_cached(
    api: RadientTunnels,
    value: dict[str, Any],
    *,
    default: str,
    record: dict[str, Any] | None = None,
) -> str:
    """`refine_inactive`, read through the per-tunnel cache above."""
    key = _refine_key(value, default, record is not None)
    cached = _cached_refinement(key)
    if cached is not None:
        return cached
    reason = await _refine(api, value, record=record)
    if reason is None:
        # Not cached: the reads failed, and a blip must not pin the bare
        # status's reason for five minutes.
        return default
    _store_refinement(key, reason)
    return reason


async def refine_inactive(
    api: RadientTunnels,
    value: dict[str, Any],
    *,
    default: str,
    record: dict[str, Any] | None = None,
) -> str:
    """Name WHY Radient will not serve this tunnel, from fresh owner-pinned reads.

    The status code alone cannot tell "credit ran out" from "switched off in the
    console" from "billing never activated", and each has a different fix, so the
    connector asks the same two endpoints `setup.observe` reads: the tunnel
    record (`enabled`) and `/billing` (`active` = ever activated, `eligible` =
    currently paid up, `balance_usd`).

    ONE PRECEDENCE with `setup.observe` (#3945 round 1, Q3): a console
    switch-off wins over any billing state, because it is the owner's explicit
    choice and adding credit would not bring the tunnel back while it stands.
    Lapsed needs all three facts `observe` checks (R4): billing active, not
    eligible, and a balance that is not positive. Active-but-ineligible WITH
    credit is a re-acceptance (e.g. a price change), which is the quote step,
    so it reads as `BILLING_INACTIVE` (accept the price), not "add credit".

    READ-ONLY and best-effort: any failure to read keeps ``default`` (the bare
    status's reason), because a refinement that could not run must not turn a
    known refusal into an unknown one. Never activates anything — the only
    billing write in this package is `cli._ensure_billing`, behind an exact
    accepted price.
    """
    return await _refine(api, value, record=record) or default


async def _refine(
    api: RadientTunnels, value: dict[str, Any], *, record: dict[str, Any] | None
) -> str | None:
    """`refine_inactive`'s reads; ``None`` when `/billing` could not be read."""
    # Lazy: `tunnels.cli` imports this module.
    from local_operator.tunnels.cli import _positive_balance

    if record is None:
        try:
            fetched = await api.request("GET", tunnel_path(value))
        except (ValueError, httpx.HTTPError):
            fetched = None
        record = fetched if isinstance(fetched, dict) else None
    if isinstance(record, dict) and record.get("enabled") is False:
        return TUNNEL_DISABLED
    try:
        quote = await api.request("GET", "/billing")
    except (ValueError, httpx.HTTPError):
        quote = None
    if not isinstance(quote, dict):
        return None
    if quote.get("active") is False:
        return BILLING_INACTIVE
    if quote.get("eligible") is not True:
        if quote.get("active") is True and not _positive_balance(quote):
            return BILLING_LAPSED
        return BILLING_INACTIVE
    # Billing is in order and the console has not switched it off: the tunnel
    # is merely suspended, which a reconnect (no spend) clears.
    return TUNNEL_INACTIVE


def _requires_client_update(failure: BaseException) -> bool:
    # Read typed status across wrappers, never prose/provider data. An older API
    # wrapper may retain 426 without the dedicated new exception type.
    return any(
        isinstance(link, RequestFailed) and link.status == 426 for link in _failure_chain(failure)
    )


def authorization_failure_reason(failure: BaseException) -> str:
    """Name why the poller could not renew the relay authorization lease.

    Only the poller sees the control plane's answer, and swallowing it is what
    made every cause indistinguishable: the gateway serves one flat 503 once the
    lease lapses, so a computer that had merely lost its network looked exactly
    like a revoked tunnel or a lapsed plan and sent the operator to re-enroll a
    tunnel that was healthy.

    So the question is only ever *did we reach Radient?*. `RadientTunnels.request`
    raises httpx errors for transport trouble and a ValueError for everything the
    control plane answered — a >=400 status, an unusable login, a malformed
    envelope — and AuthStore, per `_could_not_reach_control_plane`, preserves the
    transport error it hit while refreshing. The wording each reason produces
    lives with the gateway, so one cause cannot drift into two sentences.
    """
    if _requires_client_update(failure):
        from local_operator.tunnels.upgrade import REASON

        return REASON
    local = _local_cause(failure)
    if local is not None:
        return local
    if _could_not_reach_control_plane(failure):
        return UNREACHABLE
    if isinstance(failure, httpx.HTTPError):
        # An httpx failure that is not a transport error still means no answer
        # came back from Radient.
        return UNREACHABLE
    if _is_a_deferred_refresh(failure):
        # The store answered; it simply will not present the token yet. AFTER the
        # transport arms, because a failure that never reached Radient is a network
        # fault whatever it is chained to, and BEFORE the `REFUSED` fallback, which
        # would blame the login for a wait.
        return AUTHORIZATION_DEFERRED
    if _is_a_server_error(failure):
        return SERVER_UNAVAILABLE
    if _is_a_rate_limit(failure):
        # BEFORE the `REFUSED` fallback: a 429 is Radient (here, its edge WAF's
        # per-IP limit) asking this computer to slow down, which says nothing
        # about the login or the plan (field report 2026-11-17).
        return AUTHORIZATION_UNAVAILABLE
    inactive = _inactive_reason(failure)
    if inactive is not None:
        return inactive
    return REFUSED


def classify_failure(failure: BaseException) -> Failure:
    """Decide whether the supervisor should retry this failure, or stop.

    `run()` used to end every cold-start failure the same way: one sentence, exit
    1, and a supervisor that restarts the unit forever (launchd
    `KeepAlive{SuccessfulExit:false}` + `ThrottleInterval 10`). That is correct
    for a fault that clears itself and catastrophic for one that cannot: the
    incident this exists for logged 870 identical sentences over a dead login,
    and the phone was unusable throughout.

    So each failure is placed on one side of a single question — *can a retry
    change the outcome?* — and an unclear answer stays on the retrying side. That
    default is deliberate and asymmetric: parking WITHDRAWS remote access until a
    person acts, so only a failure this function can name earns it, and a bug or a
    cloud-side change we do not recognise keeps today's behaviour.

    ``transient`` — a transport fault, or anything unclassified. Unchanged: exit
    1, and the supervisor's 10-second floor is the documented backoff.

    ``terminal_login`` — the store judged the grant dead (a token-endpoint
    refusal, prose or code, or a row that no longer holds a usable credential).
    Parked, and re-armed by the login that fixes it.

    ``terminal_remote`` — the cloud's answer invalidates this device's enrolment
    (a console harness or gateway-port change): the same local command that
    renews the record is what clears the park.

    ``terminal_config`` — a local prerequisite is missing. Parked; installing it
    re-arms the connector.

    Anything else — including a failure this module did not author — is
    ``transient``: `main` deliberately keeps propagating exceptions outside the
    two families it catches (fail closed, with a traceback) rather than parking
    on a shape it cannot describe.
    """
    if _requires_client_update(failure):
        from local_operator.tunnels import upgrade

        return Failure("terminal_config", upgrade.REASON, upgrade.detail())
    local = _local_cause(failure)
    if local is not None:
        # Transient: both clear by themselves (see `_local_cause`).
        return Failure("transient", local, TERMINAL_DETAIL[local])
    if _could_not_reach_control_plane(failure):
        return Failure("transient", UNREACHABLE, TERMINAL_DETAIL[UNREACHABLE])
    if _is_a_dead_login(failure):
        return Failure("terminal_login", LOGIN_REQUIRED, TERMINAL_DETAIL[LOGIN_REQUIRED])
    if _is_a_deferred_refresh(failure):
        # TRANSIENT, deliberately: the store is waiting out an exchange whose
        # outcome is unsettled and the state clears by itself, so a park here would
        # withdraw remote access until a person acted — against this function's own
        # asymmetry. It is named all the same, because "transient" without a cause
        # is the flat refusal that sent a working machine to a sign-in page.
        return Failure("transient", AUTHORIZATION_DEFERRED, TERMINAL_DETAIL[AUTHORIZATION_DEFERRED])
    if _is_a_server_error(failure) and not isinstance(
        failure, (LocalPrerequisite, ReenrolmentRequired)
    ):
        # Transient, on the supervisor's existing 10 s floor: Radient's own outage
        # clears without anyone on this machine acting, and naming it keeps the
        # retry line from blaming the login (see `_is_a_server_error`).
        return Failure("transient", SERVER_UNAVAILABLE, terminal_detail(SERVER_UNAVAILABLE, ""))
    if isinstance(failure, LocalPrerequisite):
        # The sentence is the failure's own, and that is safe: every ValueError
        # this package raises is a fixed module literal (see `main`), and these
        # two kinds describe local state rather than anything a provider said.
        return Failure("terminal_config", LOCAL_PREREQUISITE, str(failure))
    if isinstance(failure, ReenrolmentRequired):
        return Failure("terminal_remote", REENROLMENT_REQUIRED, str(failure))
    if _is_a_rate_limit(failure) and not isinstance(
        failure, (LocalPrerequisite, ReenrolmentRequired)
    ):
        # Same as the 5xx arm: transient, named, never the login's fault.
        return Failure(
            "transient",
            AUTHORIZATION_UNAVAILABLE,
            terminal_detail(AUTHORIZATION_UNAVAILABLE, ""),
        )
    inactive = _inactive_reason(failure)
    if inactive is not None:
        # Transient for the reason the fallback below gives: each of these clears
        # from OUTSIDE this process (a top-up, a console toggle, Radient lifting a
        # suspension), and the next attempt at the 10 s floor picks it up. Named,
        # so the retry line and the status surfaces point at the real fix.
        return Failure("transient", inactive, terminal_detail(inactive, ""))
    # Everything else keeps today's behaviour, including a tunnel the cloud says
    # is suspended or disabled: that one RESUMES by itself at the 10-second floor
    # once the operator tops up credit or reactivates it (see the poller below),
    # so parking it would delete a self-heal rather than remove a retry loop.
    return Failure("transient", REFUSED, TERMINAL_DETAIL[REFUSED])


def _retry_detail(verdict: Failure, failure: BaseException) -> str:
    """The trailing sentence of the retrying-exit line.

    `failure`'s own text is ``RadientTunnels.request``'s deliberately SHARED literal
    for every refresh failure it cannot name itself, so a deferral arrives here
    saying "The tunnel's Radient login could not be refreshed." — the login blamed
    for a wait, on the one line a support thread reads, a few rows under a sentence
    that says nothing about the login changed (QA round 1, Q2). The verdict that has
    its own vocabulary entry says that entry instead. Every other kind keeps the
    failure's own text: it is what carries the transport detail an operator debugs
    with, and for those the shared literal is not a misreport.
    """
    # The two local causes join it: a timeout's own text is often EMPTY (the
    # builtin TimeoutError, httpcore's timeouts), which left this line ending
    # in nothing, and the busy store's text is a shared literal too.
    if verdict.reason in (
        AUTHORIZATION_DEFERRED,
        CONTROL_PLANE_TIMEOUT,
        CREDENTIAL_STORE_BUSY,
        # `TunnelInactive`'s own text is a shared literal; the verdict names it.
        TUNNEL_INACTIVE,
        TUNNEL_DISABLED,
        BILLING_INACTIVE,
        BILLING_LAPSED,
    ):
        return verdict.detail
    return str(failure)


def _park(verdict: Failure) -> None:
    """Record the park and say so once, on a transition.

    Exit 0, which is this module's documented "the supervisor must not retry"
    idiom (`run`'s stopped branch) and the only one that works on both launchd
    and systemd: neither can exempt a code under a successful-exit rule.
    """
    announce = state.mark_parked(
        reason=verdict.reason, detail=verdict.detail, credential_id=_parked_credential_id()
    )
    if not announce:
        # Rate-limited while unchanged, and the limit lives in the state file
        # because the process is what a restart loop throws away. Silence here is
        # the point: a second identical park is not news, and 870 repetitions of
        # one sentence is what made the incident's log unreadable.
        return
    record = state.parked() or {}
    remedy = record.get("remedy", {}).get("command", "")
    _announce(
        f"connector parked reason={verdict.reason} attempts={record.get('attempts', 1)}"
        f"{f' — run {remedy}' if remedy else ''}: {verdict.detail}"
    )


def _parked_credential_id() -> int | None:
    """The credential this device's tunnel owns, or None if that is unreadable.

    Read here rather than threaded through `run` because the park is written by
    `main`, which sees the failure and not the configuration, and because a
    tunnel whose config cannot be read is exactly one of the failures that must
    still record a reason.
    """
    try:
        value = config.load()
    except (OSError, ValueError):
        return None
    identifier = value.get("credential_id")
    return identifier if isinstance(identifier, int) and not isinstance(identifier, bool) else None


def _withdraw_park(*, because: str) -> None:
    """Withdraw a park, saying once why it no longer describes this connector.

    Every surface reads the state file as the truth about a process none of them
    can see, so a park that outlived its condition would have the terminal, `lop
    tunnel status` and the desktop route all describing a connector that is
    running without it. Both callers pass the fact that made it false: the
    connector is serving, or the connector is retrying (a transient fault means
    it is NOT waiting for a person, whatever it was parked for before).
    """
    previous = state.parked()
    state.clear()
    if previous is not None:
        _announce(f"park withdrawn ({because}); was reason={previous.get('reason')}")


def active(record: Any) -> bool:
    return (
        isinstance(record, dict)
        and record.get("enabled") is True
        and record.get("status") == "active"
        and (
            "billing" not in record
            or (isinstance(record["billing"], dict) and record["billing"].get("eligible") is True)
        )
    )


def gateway_server_config(app: Any, port: int) -> Any:
    """The uvicorn ``Config`` the loopback gateway is served with.

    One function so the keep-alive invariant (see ``GATEWAY_KEEP_ALIVE_SECONDS``)
    is testable against the exact server the service runs, not a copy of it.
    """
    import uvicorn

    return uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
        proxy_headers=False,
        timeout_graceful_shutdown=2,
        timeout_keep_alive=GATEWAY_KEEP_ALIVE_SECONDS,
    )


async def run() -> int:
    import uvicorn

    try:
        value = config.load()
    except ValueError as failure:
        # No tunnel configured on this device, or a config.json nothing can
        # parse. No retry produces either, and every remedy (`lop tunnel create`,
        # repairing the file) runs through `lop tunnel install`, which re-arms a
        # parked connector.
        raise LocalPrerequisite(str(failure)) from failure
    if value.get("stopped"):
        # A user-level service may run again at the next login. A persisted
        # explicit stop is successful, so supervisors must not keep retrying it.
        #
        # A park is withdrawn here too: a connector the operator stopped is not
        # "waiting for a person" behind that stop, and a stale park would have
        # the TUI and `lop tunnel status` describe a tunnel this file says is not
        # in use at all.
        state.clear()
        return 0
    # START-TIME RECONCILE, before anything reads the pin (2026-11-06): a
    # same-account sign-in that landed on a new row while no heal was running
    # (an older build, or a login that never reached the hook) leaves this pin
    # naming a gone or dead row, and the login hook will not run again without
    # a person signing in once more. The proof declines for a live pin, so this
    # is a no-op on every healthy start. When it re-points, carry on IN-PROCESS
    # with the healed configuration: this process is the connector, and the
    # park an older build left is withdrawn below once it serves.
    if await asyncio.to_thread(install.heal_pin_at_start) is not None:
        healed = config.load()
        _announce(f"pin re-pointed at start to credential {healed.get('credential_id')}")
        value = healed
    override = config.transport_override()
    missing_binary: LocalPrerequisite | None = None
    binary: str | None
    try:
        binary = cloudflared_binary(value.get("cloudflared_path"))
    except LocalPrerequisite as failure:
        if override == config.TRANSPORT_CLOUDFLARE:
            raise
        # Deferred, not dropped: only `/connect` can say whether this server
        # offers the relay, and a relay-capable device needs no cloudflared at
        # all. Without a relay the same LocalPrerequisite is raised right after
        # `/connect`, so an old server parks exactly as before (one /connect
        # later).
        binary, missing_binary = None, failure
    # Bind before contacting the cloud or starting cloudflared: a conflicting
    # listener must never receive an enabled public route even momentarily.
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", config.port(value["gateway_port"])))
        listener.listen(128)
        listener.setblocking(False)
    except BaseException:
        listener.close()
        raise
    token_file = config.directory() / "cloudflared.token"
    ready_file = config.directory() / "cloudflared.pid"
    child: asyncio.subprocess.Process | None = None
    scanner: asyncio.Task[None] | None = None
    server: Any = None
    serve_task: asyncio.Task[Any] | None = None
    gateway: Gateway | None = None
    relay: RelayConnector | None = None
    relay_task: asyncio.Task[None] | None = None
    request_log: RequestLog | None = None
    restart = False
    try:
        # Proxy configuration and environment credentials are not forwarded to
        # either Radient or loopback harnesses. Both use explicit destinations.
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(15, read=None),
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=32,
                keepalive_expiry=60.0,
            ),
            **tls_options(),
        ) as client:
            api = RadientTunnels(int(value["credential_id"]), client)
            try:
                connection = config.validate_connection(
                    await api.request("POST", tunnel_path(value) + "/connect")
                )
            except RequestFailed as failure:
                if failure.status not in (402, 403):
                    raise
                # Radient refuses `/connect` for any non-active tunnel. Name the
                # actual blocker (billing never activated, lapsed, switched off,
                # or merely suspended) so every surface offers the fix that
                # clears it instead of a sign-in (see `refine_inactive`).
                default = BILLING_INACTIVE if failure.status == 402 else TUNNEL_INACTIVE
                raise TunnelInactive(
                    await refine_inactive_cached(api, value, default=default)
                ) from failure
            if not active(connection["tunnel"]):
                # Deliberately NOT parked. A suspended or disabled tunnel resumes
                # by itself — the operator tops up credit or reactivates it in the
                # console and the next attempt (the supervisor's 10-second floor)
                # picks it up, which is what this same branch documents in the
                # poller below. Parking would trade retry noise for a device that
                # does not come back until someone runs a local command, and no
                # local command is the remedy here. Refined from the same reads
                # the 403 arm above uses, so both paths speak one vocabulary.
                raise TunnelInactive(
                    await refine_inactive_cached(
                        api, value, default=TUNNEL_INACTIVE, record=connection["tunnel"]
                    )
                )
            # Served: a cached inactive cause is stale from here on (R3 invariant).
            invalidate_refinement()
            if connection["gateway_port"] != value["gateway_port"]:
                # ReenrolmentRequired: retrying re-sends a /connect the cloud will
                # keep answering the same way, and the remedy (lop tunnel connect)
                # re-arms a parked connector.
                raise ReenrolmentRequired(
                    "Gateway port changed in the console. Run lop tunnel connect again."
                )
            enforce_harness_ports(connection, value)
            offered = parse_grant(connection.get("relay"))
            # Recorded whatever the kill switch says, so setup surfaces know what
            # the server offers; `config.relay_offered` applies the switch.
            await asyncio.to_thread(config.record_relay_offer, offered is not None)
            grant = None if override == config.TRANSPORT_CLOUDFLARE else offered
            if grant is None and missing_binary is not None:
                raise missing_binary
            needs_mobile = any(
                h["enabled"] and h["id"] == "local-operator"
                for h in connection["tunnel"]["harnesses"]
            )
            password = await asyncio.to_thread(load_password) if needs_mobile else None
            if needs_mobile and password is None:
                password = value.get("mobile_password")
            if needs_mobile and not password:
                raise LocalPrerequisite("Install the mobile relay with lop mobile install first.")

            def cloudflared_ready() -> bool:
                return ready_file.exists() and child is not None and child.returncode is None

            gateway = Gateway(
                connection,
                client,
                mobile_password=password,
                opencode_basic=value.get("opencode_basic"),
                connector_ready=lambda: (
                    (relay is not None and relay.connected) or cloudflared_ready()
                ),
                connector_transport=lambda: (
                    config.TRANSPORT_RELAY if relay is not None else config.TRANSPORT_CLOUDFLARE
                ),
                cloudflared_running=cloudflared_ready,
            )

            token = connection.get("cloudflared_token")
            token_usable = isinstance(token, str) and bool(token) and "\n" not in token
            if grant is None and not token_usable:
                raise ValueError("Radient did not return a connector token.")

            async def start_cloudflared() -> None:
                nonlocal child
                assert binary is not None and isinstance(token, str)
                config.private_write(token_file, token)
                ready_file.unlink(missing_ok=True)
                # No credentials in argv, inherited environment, or logs. A
                # per-tunnel token authorizes only its connector, never Cloudflare
                # account administration. cloudflared debug logging is forbidden.
                child_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k in {"PATH", "HOME", "SYSTEMROOT", "SSL_CERT_FILE", "SSL_CERT_DIR"}
                }
                child = await _spawn_cloudflared(
                    binary, ready_file=ready_file, token_file=token_file, env=child_env
                )

            if grant is None:
                await start_cloudflared()
            elif binary is not None and token_usable:
                # Dual-run (C2.2): until the hostname's DNS has flipped to the
                # relay, public traffic still arrives through Cloudflare, so the
                # relay session alone would serve nobody.
                await start_cloudflared()
            else:
                _announce("relay offered and cloudflared unavailable; running relay-only")
            if grant is not None:
                relay = RelayConnector(
                    grant,
                    tunnel_id=connection["tunnel"]["id"],
                    version=connection["tunnel"]["version"],
                    gateway_port=value["gateway_port"],
                    refresh=lambda: refresh_relay(api, value, connection),
                    name=connector_name(),
                    announce=_announce,
                )
            overlap = CloudflaredOverlap()

            async def reconcile_cloudflared(record: dict[str, Any]) -> None:
                """Keep cloudflared exactly as long as public DNS may still use it."""
                if binary is None or not token_usable:
                    return
                running = child is not None and child.returncode is None
                if overlap.keep(record.get("transport"), time.monotonic()):
                    if not running:
                        # Crashed, or retired before an unflip: Cloudflare is
                        # the public path again, so it must come back.
                        _announce(
                            "cloudflared not running while Cloudflare still routes; starting it"
                        )
                        await start_cloudflared()
                elif running:
                    assert child is not None
                    _announce(
                        f"transport is relay for {RELAY_OVERLAP_SECONDS // 60} min; "
                        "stopping cloudflared"
                    )
                    await _terminate(child)
                    ready_file.unlink(missing_ok=True)
                    token_file.unlink(missing_ok=True)

            # Every relayed request, bounded and redacted, beside service.log, so
            # "the phone says Not answering" can be checked against what reached
            # this computer (`tunnels/request_log.py`; read by `lop tunnel status`).
            request_log = RequestLog(config.directory() / REQUEST_LOG_NAME)
            server = uvicorn.Server(
                gateway_server_config(gateway.logged_app(request_log), value["gateway_port"])
            )
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            # ONE helper for every server boot path: `add_signal_handler` is
            # Unix-only and the Windows Proactor loop's inherited stub raises
            # NotImplementedError, so this block existed here, in the mobile
            # relay and in the session runtime — three copies of one platform
            # fact, two of which were missing the guard. See
            # procstate.install_loop_signal_handlers.
            install_loop_signal_handlers(loop, {signal.SIGTERM: stop.set, signal.SIGINT: stop.set})

            async def poll() -> None:
                nonlocal restart
                assert gateway is not None
                # Consecutive transient failures, for the backoff; any answer
                # that is not transient resets it.
                transient_failures = 0
                while not stop.is_set():
                    delay: float = POLL_SECONDS
                    # Read outside the try: this is this device's own file, not
                    # Radient's answer, and an unreadable one must not be
                    # recorded as a refusal. It ends the poll task, which the
                    # supervisor treats as a restartable crash below.
                    if config.load().get("stopped"):
                        gateway.revoked = True
                        stop.set()
                        return
                    try:
                        record = await api.request("GET", tunnel_path(value))
                    except (ValueError, httpx.HTTPError) as failure:
                        # The gateway's short authorization lease closes even
                        # when the control-plane network is unavailable, so the
                        # failure is recorded rather than discarded: the phone's
                        # 503 and `lop tunnel status` both report which cause it
                        # was. authorize() clears it on the next success.
                        #
                        # A TRANSIENT cause (no definitive answer about this
                        # tunnel) keeps the gateway serving on its last positive
                        # check for a bounded grace, and the next check waits for
                        # Radient's own hint or backs off: re-asking a WAF every
                        # 10 s only keeps this IP over its limit (2026-11-17).
                        reason = authorization_failure_reason(failure)
                        if reason in TRANSIENT_REASONS:
                            transient_failures += 1
                            delay = transient_poll_delay(
                                transient_failures,
                                _retry_after(failure),
                                grace_left=gateway.grace_remaining(),
                                reason=reason,
                            )
                        else:
                            transient_failures = 0
                        gateway.note_authorization_failure(reason, retry_after=delay)
                    else:
                        # Configuration changes invalidate all signed requests
                        # from the old version. Restart for a new proof context,
                        # without ever guessing how to merge trust boundaries.
                        if (
                            not active(record)
                            or record.get("version") != connection["tunnel"]["version"]
                        ):
                            # Resume after console reactivation or a credit
                            # top-up. User services retry at their 10s floor;
                            # /connect refuses publication while suspended.
                            #
                            # Deliberately still a restart rather than a park, for
                            # both conditions: a suspended tunnel clears at that
                            # floor once the operator tops up, and a console change
                            # makes the next /connect mint a fresh proof context. The
                            # cold-start re-enrolment case is the one that cannot,
                            # and that is where the park belongs.
                            restart = True
                            gateway.revoked = True
                            stop.set()
                            return
                        gateway.authorize()
                        transient_failures = 0
                        if relay is not None:
                            await reconcile_cloudflared(record)
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=delay)
                    except TimeoutError:
                        pass

            scanner = asyncio.create_task(poll())
            serve_task = asyncio.create_task(server.serve(sockets=[listener]))
            # Serving, so the park is over: this is the only point at which the
            # connector is genuinely back, and every surface reads the state file
            # as the truth about a process none of them can see.
            _withdraw_park(because="the connector is serving")
            stopping = asyncio.create_task(stop.wait())
            if relay is not None:
                # In relay mode the relay task is the connector whose end stops
                # the unit; cloudflared is a dual-run helper the poller restarts
                # or retires (`reconcile_cloudflared`), never a reason to exit.
                relay_task = asyncio.create_task(relay.run())
                exited = relay_task
            else:
                assert child is not None
                exited = asyncio.create_task(child.wait())
            crash: BaseException | None = None
            try:
                # `scanner` belongs in this set: a poller that dies of a failure
                # this loop does not classify must stop the unit rather than
                # leave a gateway serving with a lapsed lease and nothing left to
                # renew it. Fail closed, then restart.
                await asyncio.wait(
                    {scanner, serve_task, stopping, exited},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                stopping.cancel()
                if relay_task is not None and relay_task.done():
                    # Revoked, or `/connect` stopped offering the relay: both
                    # are answered by a fresh `/connect`, i.e. a restart — the
                    # same remedy the poller applies to a version change.
                    restart = True
                    crash = None if relay_task.cancelled() else relay_task.exception()
                    if (
                        crash is not None
                        and relay is not None
                        and not (relay.revoked.is_set() or relay.withdrawn.is_set())
                        and not _requires_client_update(crash)
                    ):
                        # A connector bug must not become a silent restart loop:
                        # name the exception type (never its args, which could
                        # carry request bytes) so the service log says why.
                        _announce(f"relay connector crashed: {type(crash).__name__}; restarting")
                elif relay_task is None:
                    exited.cancel()
                await asyncio.gather(stopping, return_exceptions=True)
                if relay_task is None:
                    await asyncio.gather(exited, return_exceptions=True)
                # Consume the poller's own failure when that is what ended the
                # unit, and bound it: teardown must not wait on a poller parked
                # inside a control-plane request.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        asyncio.gather(scanner, return_exceptions=True), timeout=5
                    )
            if crash is not None and _requires_client_update(crash):
                # Preserve a renewal-time protocol refusal through connector task
                # teardown; main owns the permanent park and safe local guidance.
                raise crash
            # Crashes, a dead poller and remote suspension are restartable. Only
            # an explicit local stop exits successfully and stays stopped under
            # supervision.
            return 1 if restart or not stop.is_set() else 0
    finally:
        if gateway is not None:
            gateway.revoked = True
        if scanner is not None:
            scanner.cancel()
            await asyncio.gather(scanner, return_exceptions=True)
        if relay is not None:
            await relay.close()
        if relay_task is not None:
            relay_task.cancel()
            await asyncio.gather(relay_task, return_exceptions=True)
        if server is not None:
            server.should_exit = True
        if serve_task is not None:
            await serve_task
        if child is not None and child.returncode is None:
            await _terminate(child)
        if request_log is not None:
            request_log.close()
        listener.close()
        token_file.unlink(missing_ok=True)
        ready_file.unlink(missing_ok=True)


def main() -> int:
    try:
        return asyncio.run(run())
    except ValueError as failure:
        verdict = classify_failure(failure)
        # Service logs contain operational state, never upstream bodies,
        # request URLs, or a traceback containing credential arguments, and
        # printing a ValueError's text keeps that property: every ValueError
        # this package raises is a fixed literal carrying at most a harness id,
        # a tunnel status, or an HTTP status code (api.py deliberately refuses
        # to echo provider bodies). The only ValueErrors run() does not author
        # are json.JSONDecodeError on a corrupt config.json or /connect body,
        # whose message is a byte offset and never the document, and int() on a
        # hand-edited credential_id, which is a local row id and not a secret.
        # This is the only place the remedy is written down: suppressing it is
        # what left the harness-port refusal telling the operator to check a
        # Radient login that is fine, with nothing naming lop tunnel connect.
        if verdict.kind in PARKING_KINDS:
            # Exit 0 IS the report: this module's contract is that launchd and
            # systemd supervise it, and a successful exit is the one idiom both
            # honour as "do not restart me". Parking is therefore how the crash
            # loop ends -- not a longer sleep, not a distinct exit code, both of
            # which were evaluated and neither of which can exempt a code under
            # launchd's `KeepAlive{SuccessfulExit:false}`.
            _park(verdict)
            return 0
        # RETRYING, which is not parked. A park says "stopped, waiting for a
        # person"; exiting 1 says the supervisor should try again in 10 seconds,
        # and a stale park left beside a retrying connector would have the
        # terminal nagging about a login for a machine already trying on its own.
        _withdraw_park(because="the connector is retrying")
        _announce(f"connector stopped reason={verdict.reason}: {_retry_detail(verdict, failure)}")
        return 1
    except (OSError, httpx.HTTPError) as failure:
        # These carry text this module did not author: httpx echoes the full
        # request URL (query string included) and OSError echoes filesystem
        # paths, so only the generic line is safe here. The reason code is this
        # module's own vocabulary and stays: without it an outage and a bug read
        # as the same line, which is the property this log was rebuilt for.
        _withdraw_park(because="the connector is retrying")
        _announce(
            f"connector stopped reason={classify_failure(failure).reason}; "
            "check lop tunnel status and your Radient login."
        )
        return 1


if __name__ == "__main__":
    # Linux comm axis: this service's unit names the IMAGE on macOS, and where
    # there is no such image the process names itself (see
    # :func:`procname.brand_this_process`; a no-op on macOS).
    from local_operator import procname

    procname.brand_this_process()
    raise SystemExit(main())
